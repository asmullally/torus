"""TORUS Zero-SDK HuggingFace / GQA Inference & Quantization Engine (Phase 1).

Loads real pretrained `Qwen2` / `Qwen2.5` / `Llama` `.safetensors` checkpoints
streaming layer-by-layer (zero PyTorch, zero `nvcc`) directly onto the RTX 5080
via Clang NVPTX + `libcuda.so.1`, supporting:
  - `mode="bf16"`               : Native BF16 weights (exact reference)
  - `mode="rtn_row_int4"`       : Symmetric per-row INT4 (FP32 scales, 0 outliers)
  - `mode="grouped_int4"`       : Symmetric or asymmetric grouped INT4 (`g=16/32/64/128`, BF16 scales)
  - `mode="split_lattice_int4"` : Current `uint32`-CSR Split-Lattice INT4 + `2^q K`

Provides:
  - Fast chunked **BF16 Tensor Core prefill** (on-the-fly dequant into a single
    reusable BF16 scratch buffer + tiled GQA FlashAttention forward).
  - Static **C / CUDA-Graph single-token decode** (`torus_hf_decode.c`) with
    optional zero-sync greedy bursts.
  - Exact on-GPU per-token NLL / perplexity evaluation (no `(T, V)` PCIe copy).
  - Full binary-MiB tensor accounting **and** `cuMemGetInfo_v2` peak VRAM tracking.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from torus._paths import get_cache_dir, get_runtime_dir
from torus.compiler import _pick_c_compiler
from torus.gpu import GpuBuffer, TorusGpuBackend, get_gpu
from torus.hf_loader import SafetensorsReader, bf16_to_f32, f32_to_bf16
from torus.infer import PackedSplitLatticeWeight, pack_split_lattice_int4

_HF_DECODE_LIB: ctypes.CDLL | None = None
_QUANT_LIB: ctypes.CDLL | None = None
_QUANT_LIB_TRIED: bool = False
_MSE_SHRINKS = np.array([1.00, 0.92, 0.84, 0.76, 0.66, 0.56], dtype=np.float32)
_VALID_EMBED_MODES = ("bf16", "q8_0", "q6_0", "grouped_int4", "grouped_int4_asym")
_VALID_KV_MODES = ("bf16", "kivi_int4", "kivi_4_2", "kivi_int2", "sl_kv_factored")
_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_PROJ_ALIASES = {
    "q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj",
    "gate": "gate_proj", "up": "up_proj", "down": "down_proj",
    **{n: n for n in _PROJ_NAMES},
}


def normalize_proj_map(raw: dict[str, int] | dict[str, float] | None, name: str) -> dict[str, float]:
    """Canonicalize projection keys (`q`/`q_proj`, ..., `down`/`down_proj`)."""
    if not raw:
        return {}
    out: dict[str, float] = {}
    for k, v in raw.items():
        ck = _PROJ_ALIASES.get(k.strip())
        if ck is None:
            raise ValueError(f"Unknown projection key {k!r} in {name}; expected one of {sorted(_PROJ_ALIASES)}")
        out[ck] = v
    return out


class _CHfWeightDesc(ctypes.Structure):
    _fields_ = [
        ("w_ptr", ctypes.c_uint64),
        ("scales_ptr", ctypes.c_uint64),
        ("aux1_ptr", ctypes.c_uint64),
        ("aux2_ptr", ctypes.c_uint64),
        ("aux3_ptr", ctypes.c_uint64),
        ("aux4_ptr", ctypes.c_uint64),
        ("aux5_ptr", ctypes.c_uint64),
        ("hot_ptr", ctypes.c_uint64),
        ("bias_ptr", ctypes.c_uint64),
        ("q_phys", ctypes.c_float),
        ("flag", ctypes.c_int32),
        ("M", ctypes.c_int32),
        ("K", ctypes.c_int32),
        ("group_size", ctypes.c_int32),
        ("mode", ctypes.c_int32),
        ("n_hot_tiles", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


class _CHfLayerDesc(ctypes.Structure):
    _fields_ = [
        ("norm1_w", ctypes.c_uint64),
        ("norm2_w", ctypes.c_uint64),
        ("wq", _CHfWeightDesc),
        ("wk", _CHfWeightDesc),
        ("wv", _CHfWeightDesc),
        ("wo", _CHfWeightDesc),
        ("w_gate", _CHfWeightDesc),
        ("w_up", _CHfWeightDesc),
        ("w_down", _CHfWeightDesc),
        ("k_cache", ctypes.c_uint64),
        ("v_cache", ctypes.c_uint64),
        ("k_tail", ctypes.c_uint64),
        ("v_tail", ctypes.c_uint64),
        ("kv_ptrs", ctypes.c_uint64 * 12),
        ("hot_swiglu_rows", ctypes.c_uint64),
        ("n_hot_swiglu_rows", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


def _get_hf_decode_lib() -> ctypes.CDLL | None:
    global _HF_DECODE_LIB
    if _HF_DECODE_LIB is not None:
        return _HF_DECODE_LIB
    src_path = get_runtime_dir() / "torus_hf_decode.c"
    if not src_path.exists():
        return None
    h = hashlib.sha256(src_path.read_bytes()).hexdigest()[:16]
    so_path = get_cache_dir() / f"libtorus_hf_decode_{h}.so"
    if not so_path.exists():
        cc, _ = _pick_c_compiler()
        tmp_so = get_cache_dir() / f".libtorus_hf_decode_{h}.{os.getpid()}.so"
        proc = subprocess.run(
            [cc, "-O3", "-shared", "-fPIC", str(src_path), "-o", str(tmp_so), "-ldl", "-lm"],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            tmp_so.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to compile torus_hf_decode.c:\n{proc.stderr}")
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.hf_decode_create.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
    ]
    lib.hf_decode_create.restype = ctypes.c_void_p
    lib.hf_decode_using_graph.argtypes = [ctypes.c_void_p]
    lib.hf_decode_using_graph.restype = ctypes.c_int32
    lib.hf_decode_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p]
    lib.hf_decode_step.restype = ctypes.c_int32
    lib.hf_decode_greedy_burst.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p
    ]
    lib.hf_decode_greedy_burst.restype = ctypes.c_int32
    lib.hf_decode_destroy.argtypes = [ctypes.c_void_p]
    lib.hf_decode_destroy.restype = None
    _HF_DECODE_LIB = lib
    return lib


def _get_quant_lib() -> ctypes.CDLL | None:
    """Compile and load `torus_quant.c` (OpenMP preferred, single-threaded fallback)."""
    global _QUANT_LIB, _QUANT_LIB_TRIED
    if _QUANT_LIB_TRIED:
        return _QUANT_LIB
    _QUANT_LIB_TRIED = True
    src_path = get_runtime_dir() / "torus_quant.c"
    if not src_path.exists():
        return None
    import shutil
    h = hashlib.sha256(src_path.read_bytes()).hexdigest()[:16]
    so_path = get_cache_dir() / f"libtorus_quant_{h}.so"
    if not so_path.exists():
        tmp_so = get_cache_dir() / f".libtorus_quant_{h}.{os.getpid()}.so"
        candidates: list[list[str]] = []
        if shutil.which("gcc"):
            candidates.append(["gcc", "-O3", "-fopenmp", "-march=native", "-shared", "-fPIC", str(src_path), "-o", str(tmp_so), "-lm"])
            candidates.append(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(src_path), "-o", str(tmp_so), "-lm"])
        if shutil.which("clang"):
            candidates.append(["clang", "-O3", "-march=native", "-shared", "-fPIC", str(src_path), "-o", str(tmp_so), "-lm"])
        compiled = False
        for cmd in candidates:
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0:
                compiled = True
                break
        if not compiled:
            tmp_so.unlink(missing_ok=True)
            return None
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    vp, i32, i64, u64, f32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_uint64, ctypes.c_float
    lib.tq_grouped_sym.argtypes = [vp, vp, vp, i32, i32, i32, i32, i32, vp, i32, vp, vp, vp]
    lib.tq_grouped_asym.argtypes = [vp, vp, vp, i32, i32, i32, i32, i32, vp, i32, vp, vp, vp, vp]
    lib.tq_hess_score.argtypes = [vp, vp, vp, vp, i32, i32]
    lib.tq_dyadic_u16k8_init.argtypes = [vp, vp, vp, f32, i32, i32, f32, vp, vp, vp]
    lib.tq_dyadic_u16k8_count.argtypes = [vp, vp, vp, vp, i32, i32, vp, vp, vp]
    lib.tq_dyadic_u16k8_count.restype = u64
    lib.tq_dyadic_u16k8_fill.argtypes = [vp, vp, vp, vp, vp, i32, i32, vp]
    lib.tq_f32_to_bf16.argtypes = [vp, vp, i64]
    _QUANT_LIB = lib
    return lib


@dataclass
class HfModelConfig:
    n_layers: int
    dim: int
    hidden_dim: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    model_type: str = "qwen2"

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> HfModelConfig:
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        dim = int(cfg["hidden_size"])
        n_heads = int(cfg["num_attention_heads"])
        n_kv_heads = int(cfg.get("num_key_value_heads", n_heads))
        head_dim = int(cfg.get("head_dim", dim // n_heads))
        return cls(
            n_layers=int(cfg["num_hidden_layers"]),
            dim=dim,
            hidden_dim=int(cfg["intermediate_size"]),
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            vocab_size=int(cfg["vocab_size"]),
            rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=float(cfg.get("rope_theta", 10000.0)),
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            model_type=str(cfg.get("model_type", "qwen2")),
        )


@dataclass
class PackedGroupedInt4Weight:
    """Conventional grouped INT4 weight (symmetric [-8..+7] or asymmetric [0..15], FP16 scales)."""

    M: int
    K: int
    group_size: int
    asymmetric: bool
    w_packed: GpuBuffer           # (M, K // 2) uint8
    scales_fp16: GpuBuffer        # (M, K // group_size) uint16 (IEEE float16 bits)
    zeros_fp16: GpuBuffer | None  # (M, K // group_size) uint16 (IEEE float16 bits)

    # Back-compat aliases
    @property
    def scales_bf16(self) -> GpuBuffer:
        return self.scales_fp16

    @property
    def zeros_bf16(self) -> GpuBuffer | None:
        return self.zeros_fp16

    @property
    def nbytes(self) -> int:
        tot = self.w_packed.nbytes + self.scales_fp16.nbytes
        if self.zeros_fp16 is not None:
            tot += self.zeros_fp16.nbytes
        return tot


def _safe_fp16_scales(sc_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sc_fp16 = sc_f32.astype(np.float16)
    sc_q = sc_fp16.astype(np.float32)
    zero_mask = np.abs(sc_q) == 0.0
    if np.any(zero_mask):
        sc_fp16 = np.where(zero_mask, np.float16(1.0), sc_fp16)
        sc_q = sc_fp16.astype(np.float32)
    return np.ascontiguousarray(sc_fp16.view(np.uint16)), sc_q


def pack_grouped_int4(
    w_f32: np.ndarray,
    gpu: TorusGpuBackend,
    group_size: int = 32,
    asymmetric: bool = False,
    h2: np.ndarray | None = None,
    mse_clip: bool = False,
) -> PackedGroupedInt4Weight:
    """Pack `(M, K)` FP32 weights into grouped INT4 nibbles + IEEE FP16 per-group scales.

    Symmetric mode uses the full 16-level `[-8..+7]` sign-preserving `Q4_0` scheme
    (`scale = -w_max_signed / 8.0`), with optional Hessian-weighted MSE clipping.
    """
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    M, K = w.shape
    if (K % group_size) != 0 or (K % 2) != 0:
        raise ValueError(f"pack_grouped_int4 requires K divisible by group_size={group_size} and 2, got K={K}")
    ng = K // group_size
    qlib = _get_quant_lib()
    if qlib is not None:
        hc = np.ascontiguousarray(h2, dtype=np.float32) if h2 is not None else None
        sc_u16 = np.empty((M, ng), dtype=np.uint16)
        if not asymmetric:
            qs = np.empty((M, K), dtype=np.int8)
            qlib.tq_grouped_sym(
                w.ctypes.data, hc.ctypes.data if hc is not None else None, None,
                M, K, 4, group_size, 1 if mse_clip else 0,
                _MSE_SHRINKS.ctypes.data, _MSE_SHRINKS.size,
                None, qs.ctypes.data, sc_u16.ctypes.data,
            )
            q2 = (qs.astype(np.int16) + 8).astype(np.uint8)
            z_buf: GpuBuffer | None = None
        else:
            q2 = np.empty((M, K), dtype=np.uint8)
            zp_u16 = np.empty((M, ng), dtype=np.uint16)
            qlib.tq_grouped_asym(
                w.ctypes.data, hc.ctypes.data if hc is not None else None, None,
                M, K, 4, group_size, 1 if mse_clip else 0,
                _MSE_SHRINKS.ctypes.data, _MSE_SHRINKS.size,
                None, q2.ctypes.data, sc_u16.ctypes.data, zp_u16.ctypes.data,
            )
            z_buf = gpu.from_numpy(zp_u16, np.uint16)
    else:
        wg = w.reshape(M, ng, group_size)
        if not asymmetric:
            idx_max = np.argmax(np.abs(wg), axis=-1, keepdims=True)
            w_max_s = np.take_along_axis(wg, idx_max, axis=-1)[..., 0]
            sc_f32 = np.where(np.abs(w_max_s) > 1e-12, -w_max_s / 8.0, 1.0).astype(np.float32)
            sc_u16, sc_q = _safe_fp16_scales(sc_f32)
            q2 = (np.clip(np.rint(wg / sc_q[..., None]), -8.0, 7.0).astype(np.int16) + 8).astype(np.uint8).reshape(M, K)
            z_buf = None
        else:
            wmin = np.min(wg, axis=-1)
            wmax = np.max(wg, axis=-1)
            span = wmax - wmin
            sc_f32 = np.where(span > 1e-12, span / 15.0, 1.0).astype(np.float32)
            sc_u16, sc_q = _safe_fp16_scales(sc_f32)
            zp_f32 = np.clip(-wmin / sc_q, 0.0, 15.0).astype(np.float32)
            zp_fp16 = zp_f32.astype(np.float16)
            zp_q = zp_fp16.astype(np.float32)
            q2 = np.clip(np.rint(wg / sc_q[..., None] + zp_q[..., None]), 0.0, 15.0).astype(np.uint8).reshape(M, K)
            z_buf = gpu.from_numpy(np.ascontiguousarray(zp_fp16.view(np.uint16)), np.uint16)

    w_packed = np.ascontiguousarray(q2[:, 0::2] | (q2[:, 1::2] << 4), dtype=np.uint8)
    return PackedGroupedInt4Weight(
        M=M, K=K, group_size=group_size, asymmetric=asymmetric,
        w_packed=gpu.from_numpy(w_packed, np.uint8),
        scales_fp16=gpu.from_numpy(sc_u16, np.uint16),
        zeros_fp16=z_buf,
    )


@dataclass
class PackedQ8Weight:
    """Symmetric `Q8_0` (`int8` [-127..+127], FP16 per-group scale, `8.5 bpw` at g=32)."""

    M: int
    K: int
    group_size: int
    w_q8: GpuBuffer         # (M, K) int8
    scales_fp16: GpuBuffer  # (M, K // group_size) uint16 (IEEE float16 bits)

    @property
    def nbytes(self) -> int:
        return self.w_q8.nbytes + self.scales_fp16.nbytes


def pack_q8_0(w_f32: np.ndarray, gpu: TorusGpuBackend, group_size: int = 32) -> PackedQ8Weight:
    """Pack `(M, K)` FP32 weights into `Q8_0` (`int8` + FP16 per-group scales)."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    M, K = w.shape
    if (K % group_size) != 0:
        raise ValueError(f"pack_q8_0 requires K divisible by group_size={group_size}, got K={K}")
    ng = K // group_size
    wg = w.reshape(M, ng, group_size)
    gmax = np.max(np.abs(wg), axis=-1)
    sc_f32 = np.where(gmax > 1e-12, gmax / 127.0, 1.0).astype(np.float32)
    sc_u16, sc_q = _safe_fp16_scales(sc_f32)
    q = np.clip(np.rint(wg / sc_q[..., None]), -127.0, 127.0).astype(np.int8).reshape(M, K)
    return PackedQ8Weight(
        M=M, K=K, group_size=group_size,
        w_q8=gpu.from_numpy(np.ascontiguousarray(q), np.int8),
        scales_fp16=gpu.from_numpy(sc_u16, np.uint16),
    )


@dataclass
class PackedQ6Weight:
    """Plane-split symmetric `Q6_0` (`w_lo4` K/2 + `w_hi2` K/4, FP16 scales, `6.50 bpw` at g=32)."""

    M: int
    K: int
    group_size: int
    w_lo4: GpuBuffer
    w_hi2: GpuBuffer
    scales_fp16: GpuBuffer

    @property
    def nbytes(self) -> int:
        return self.w_lo4.nbytes + self.w_hi2.nbytes + self.scales_fp16.nbytes


def pack_q6_0(w_f32: np.ndarray, gpu: TorusGpuBackend, group_size: int = 32) -> PackedQ6Weight:
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    M, K = w.shape
    if (K % group_size) != 0 or (K % 4) != 0:
        raise ValueError(f"pack_q6_0 requires K divisible by group_size={group_size} and 4, got K={K}")
    ng = K // group_size
    qlib = _get_quant_lib()
    if qlib is not None:
        qs = np.empty((M, K), dtype=np.int8)
        sc_u16 = np.empty((M, ng), dtype=np.uint16)
        qlib.tq_grouped_sym(
            w.ctypes.data, None, None, M, K, 6, group_size, 0,
            _MSE_SHRINKS.ctypes.data, _MSE_SHRINKS.size,
            None, qs.ctypes.data, sc_u16.ctypes.data,
        )
        u = (qs.astype(np.int16) + 32).astype(np.uint8)
    else:
        wg = w.reshape(M, ng, group_size)
        idx_max = np.argmax(np.abs(wg), axis=-1, keepdims=True)
        w_max_s = np.take_along_axis(wg, idx_max, axis=-1)[..., 0]
        sc_u16, sc_q = _safe_fp16_scales(np.where(np.abs(w_max_s) > 1e-12, -w_max_s / 32.0, 1.0).astype(np.float32))
        u = (np.clip(np.rint(wg / sc_q[..., None]), -32.0, 31.0).astype(np.int16) + 32).astype(np.uint8).reshape(M, K)
    lo = u & 0x0F
    hi = (u >> 4) & 0x03
    w_lo4 = np.ascontiguousarray(lo[:, 0::2] | (lo[:, 1::2] << 4), dtype=np.uint8)
    w_hi2 = np.ascontiguousarray(hi[:, 0::4] | (hi[:, 1::4] << 2) | (hi[:, 2::4] << 4) | (hi[:, 3::4] << 6), dtype=np.uint8)
    return PackedQ6Weight(
        M=M, K=K, group_size=group_size,
        w_lo4=gpu.from_numpy(w_lo4, np.uint8),
        w_hi2=gpu.from_numpy(w_hi2, np.uint8),
        scales_fp16=gpu.from_numpy(sc_u16, np.uint16),
    )


@dataclass
class PackedSplitLatticeV2Weight:
    """Split-Lattice v2 (`INT{2,3,4}` grouped `Z` + 256-col tiled `uint16` `(col8|int8)` `2^q K`)."""

    M: int
    K: int
    bits: int
    group_size: int
    asymmetric: bool
    tile_u16: bool
    k_nnz: int
    w_packed: GpuBuffer             # INT4: K/2, INT3 lo2: K/4, INT2: K/4
    w_aux: GpuBuffer | None         # INT3 hi1: K/8 uint8, INT2 asym: zeros_fp16 uint16
    scales_fp16: GpuBuffer          # (M, K // group_size) uint16
    k_row_ptr: GpuBuffer | None     # (M + 1,) uint32
    k_tile_cnt: GpuBuffer | None    # (M, ceil(K/256)) uint8 (or uint16 if tile_u16)
    k_entries: GpuBuffer | None     # (k_nnz,) uint16
    k_q_exp: GpuBuffer | None       # (M,) int8
    hot_thresh: int = 0
    hot_tiles: GpuBuffer | None = None  # (n_hot_tiles, 4) uint32 = [row, tile, p_start, cnt]
    n_hot_tiles: int = 0
    hot_row_ids: np.ndarray | None = None

    @property
    def flag(self) -> int:
        hk = 1 if (self.k_nnz > 0 and self.k_entries is not None) else 0
        hz = 1 if (self.bits == 2 and self.asymmetric and self.w_aux is not None) else 0
        ht = (self.hot_thresh & 0xFFFF) if (self.n_hot_tiles > 0 and self.hot_tiles is not None) else 0
        return (self.bits & 0xF) | ((1 if self.tile_u16 else 0) << 4) | (hk << 8) | (hz << 12) | (ht << 16)

    @property
    def nbytes(self) -> int:
        tot = self.w_packed.nbytes + self.scales_fp16.nbytes
        for b in (self.w_aux, self.k_row_ptr, self.k_tile_cnt, self.k_entries, self.k_q_exp, self.hot_tiles):
            if b is not None:
                tot += b.nbytes
        return tot


def pack_split_lattice_v2(
    w_f32: np.ndarray,
    gpu: TorusGpuBackend,
    bits: int = 4,
    group_size: int = 64,
    outlier_pct: float = 0.01,
    asymmetric: bool = False,
    h2: np.ndarray | None = None,
    mse_clip: bool = True,
    pct_ref: float = 95.0,
    hot_thresh: int | None = None,
) -> PackedSplitLatticeV2Weight:
    """Pack `(M, K)` FP32 weights into Split-Lattice v2 (`INT{2,3,4}` + `u16k8` CSR `2^q K`)."""
    if bits not in (2, 3, 4):
        raise ValueError(f"pack_split_lattice_v2 supports bits in (2,3,4), got {bits}")
    if bits in (3, 4) and asymmetric:
        raise ValueError("pack_split_lattice_v2 uses symmetric Z for 3-bit and 4-bit (asymmetric supported for bits=2)")
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    M, K = w.shape
    if (K % group_size) != 0 or (K % 8) != 0:
        raise ValueError(f"pack_split_lattice_v2 requires K divisible by group_size={group_size} and 8, got K={K}")
    qlib = _get_quant_lib()
    if qlib is None:
        raise RuntimeError("torus_quant.c C compiler unavailable for pack_split_lattice_v2")
    ng = K // group_size
    hc = np.ascontiguousarray(h2, dtype=np.float32) if h2 is not None else None
    hptr = hc.ctypes.data if hc is not None else None

    z_dq = np.empty_like(w)
    sc_u16 = np.empty((M, ng), dtype=np.uint16)
    zp_u16 = np.empty((M, ng), dtype=np.uint16) if asymmetric else None
    qs_buf = np.empty((M, K), dtype=np.int8) if not asymmetric else None
    qu_buf = np.empty((M, K), dtype=np.uint8) if asymmetric else None

    def _fit_dense(src: np.ndarray, want_q: bool) -> None:
        if not asymmetric:
            assert qs_buf is not None
            qlib.tq_grouped_sym(
                src.ctypes.data, hptr, None, M, K, bits, group_size,
                1 if mse_clip else 0, _MSE_SHRINKS.ctypes.data, _MSE_SHRINKS.size,
                z_dq.ctypes.data, qs_buf.ctypes.data if want_q else None, sc_u16.ctypes.data,
            )
        else:
            assert qu_buf is not None and zp_u16 is not None
            qlib.tq_grouped_asym(
                src.ctypes.data, hptr, None, M, K, bits, group_size,
                1 if mse_clip else 0, _MSE_SHRINKS.ctypes.data, _MSE_SHRINKS.size,
                z_dq.ctypes.data, qu_buf.ctypes.data if want_q else None, sc_u16.ctypes.data, zp_u16.ctypes.data,
            )

    n_tot = M * K
    k_budget = max(0, int(round(n_tot * outlier_pct)))
    if hot_thresh is None:
        # Keep >= 99.8% of rows inline; offload rare extreme straggler rows (> max(256, 2.5*mean))
        hot_thresh = max(256, min(1024, int(round(max(outlier_pct, 0.0) * K * 2.5))))
    ht_g: GpuBuffer | None = None
    n_hot_tiles = 0
    hot_row_ids: np.ndarray | None = None
    if k_budget == 0:
        _fit_dense(w, want_q=True)
        k_nnz = 0
        tile_u16 = False
        rp_g = tc_g = ent_g = qe_g = None
    else:
        _fit_dense(w, want_q=False)
        score = np.empty_like(w)
        qlib.tq_hess_score(w.ctypes.data, z_dq.ctypes.data, hptr, score.ctypes.data, M, K)
        flat = score.ravel()
        thresh = float(np.partition(flat, n_tot - k_budget)[n_tot - k_budget])
        q_exp = np.empty((M,), dtype=np.int8)
        mask = np.empty((M, K), dtype=np.uint8)
        rem = np.empty_like(w)
        qlib.tq_dyadic_u16k8_init(
            w.ctypes.data, z_dq.ctypes.data, score.ctypes.data, ctypes.c_float(thresh),
            M, K, ctypes.c_float(pct_ref), q_exp.ctypes.data, mask.ctypes.data, rem.ctypes.data,
        )
        # Refit dense Z on outlier-removed residual `w - 2^q k`
        _fit_dense(rem, want_q=True)
        n_tiles = (K + 255) >> 8
        tc16 = np.empty((M, n_tiles), dtype=np.uint16)
        row_cnt = np.empty((M,), dtype=np.uint32)
        max_tc = ctypes.c_int32(0)
        k_nnz = int(qlib.tq_dyadic_u16k8_count(
            w.ctypes.data, z_dq.ctypes.data, mask.ctypes.data, q_exp.ctypes.data,
            M, K, tc16.ctypes.data, row_cnt.ctypes.data, ctypes.byref(max_tc),
        ))
        if k_nnz == 0:
            tile_u16 = False
            rp_g = tc_g = ent_g = qe_g = None
        else:
            row_ptr = np.empty((M + 1,), dtype=np.uint32)
            row_ptr[0] = 0
            np.cumsum(row_cnt, dtype=np.uint32, out=row_ptr[1:])
            entries = np.empty((k_nnz,), dtype=np.uint16)
            qlib.tq_dyadic_u16k8_fill(
                w.ctypes.data, z_dq.ctypes.data, mask.ctypes.data, q_exp.ctypes.data,
                row_ptr.ctypes.data, M, K, entries.ctypes.data,
            )
            tile_u16 = max_tc.value > 255
            tc_arr = np.ascontiguousarray(tc16 if tile_u16 else tc16.astype(np.uint8))
            rp_g = gpu.from_numpy(row_ptr, np.uint32)
            tc_g = gpu.from_numpy(tc_arr, np.uint16 if tile_u16 else np.uint8)
            ent_g = gpu.from_numpy(entries, np.uint16)
            qe_g = gpu.from_numpy(q_exp, np.int8)
            if hot_thresh > 0:
                hot_rows = np.nonzero(row_cnt > hot_thresh)[0]
                if hot_rows.size > 0:
                    hot_row_ids = hot_rows.astype(np.uint32)
                    tiles_list: list[tuple[int, int, int, int]] = []
                    for r_idx in hot_rows.tolist():
                        cur = int(row_ptr[r_idx])
                        trow = tc16[r_idx]
                        nz_t = np.nonzero(trow)[0]
                        offs = np.cumsum(trow, dtype=np.int64) - trow
                        for ti in nz_t.tolist():
                            tiles_list.append((r_idx, ti, cur + int(offs[ti]), int(trow[ti])))
                    if tiles_list:
                        ht_arr = np.ascontiguousarray(tiles_list, dtype=np.uint32)
                        n_hot_tiles = int(ht_arr.shape[0])
                        ht_g = gpu.from_numpy(ht_arr, np.uint32)

    if bits == 4:
        assert qs_buf is not None
        u = (qs_buf.astype(np.int16) + 8).astype(np.uint8)
        w_pk = np.ascontiguousarray(u[:, 0::2] | (u[:, 1::2] << 4), dtype=np.uint8)
        w_aux_g: GpuBuffer | None = None
    elif bits == 3:
        assert qs_buf is not None
        u = (qs_buf.astype(np.int16) + 4).astype(np.uint8)
        lo = u & 0x03
        hi = (u >> 2) & 0x01
        w_pk = np.ascontiguousarray(lo[:, 0::4] | (lo[:, 1::4] << 2) | (lo[:, 2::4] << 4) | (lo[:, 3::4] << 6), dtype=np.uint8)
        w_hi = np.ascontiguousarray(
            hi[:, 0::8] | (hi[:, 1::8] << 1) | (hi[:, 2::8] << 2) | (hi[:, 3::8] << 3)
            | (hi[:, 4::8] << 4) | (hi[:, 5::8] << 5) | (hi[:, 6::8] << 6) | (hi[:, 7::8] << 7),
            dtype=np.uint8,
        )
        w_aux_g = gpu.from_numpy(w_hi, np.uint8)
    else:
        u = qu_buf if asymmetric else (qs_buf.astype(np.int16) + 2).astype(np.uint8)  # type: ignore[union-attr]
        assert u is not None
        w_pk = np.ascontiguousarray(u[:, 0::4] | (u[:, 1::4] << 2) | (u[:, 2::4] << 4) | (u[:, 3::4] << 6), dtype=np.uint8)
        w_aux_g = gpu.from_numpy(zp_u16, np.uint16) if (asymmetric and zp_u16 is not None) else None

    return PackedSplitLatticeV2Weight(
        M=M, K=K, bits=bits, group_size=group_size, asymmetric=asymmetric,
        tile_u16=tile_u16, k_nnz=k_nnz,
        w_packed=gpu.from_numpy(w_pk, np.uint8),
        w_aux=w_aux_g,
        scales_fp16=gpu.from_numpy(sc_u16, np.uint16),
        k_row_ptr=rp_g, k_tile_cnt=tc_g, k_entries=ent_g, k_q_exp=qe_g,
        hot_thresh=hot_thresh, hot_tiles=ht_g, n_hot_tiles=n_hot_tiles, hot_row_ids=hot_row_ids,
    )


@dataclass
class HfLinear:
    weight: GpuBuffer | PackedSplitLatticeWeight | PackedGroupedInt4Weight | PackedQ8Weight | PackedQ6Weight | PackedSplitLatticeV2Weight
    bias: GpuBuffer | None
    M: int
    K: int
    mode_id: int  # 0=bf16, 1=sl_int4, 2=grouped_int4, 3=q8_0, 4=sl_v2, 5=q6_0

    @property
    def nbytes(self) -> int:
        return self.weight.nbytes + (self.bias.nbytes if self.bias is not None else 0)

    def to_c_desc(self) -> _CHfWeightDesc:
        bp = self.bias.ptr.value if self.bias is not None else 0
        if self.mode_id == 0:
            assert isinstance(self.weight, GpuBuffer)
            return _CHfWeightDesc(self.weight.ptr.value, 0, 0, 0, 0, 0, 0, 0, bp, 0.0, 0, self.M, self.K, 0, 0, 0, 0)
        if self.mode_id == 1:
            assert isinstance(self.weight, PackedSplitLatticeWeight)
            w = self.weight
            hk = 1 if (w.k_row_ptr is not None and w.k_col_val is not None and w.k_nnz > 0) else 0
            rp = w.k_row_ptr.ptr.value if hk and w.k_row_ptr is not None else 0
            cv = w.k_col_val.ptr.value if hk and w.k_col_val is not None else 0
            return _CHfWeightDesc(w.w_packed.ptr.value, w.scales.ptr.value, rp, cv, 0, 0, 0, 0, bp, float(w.q_phys), hk, self.M, self.K, 0, 1, 0, 0)
        if self.mode_id == 2:
            assert isinstance(self.weight, PackedGroupedInt4Weight)
            g = self.weight
            hz = 1 if g.zeros_fp16 is not None else 0
            zp = g.zeros_fp16.ptr.value if g.zeros_fp16 is not None else 0
            return _CHfWeightDesc(g.w_packed.ptr.value, g.scales_fp16.ptr.value, zp, 0, 0, 0, 0, 0, bp, 0.0, hz, self.M, self.K, g.group_size, 2, 0, 0)
        if self.mode_id == 3:
            assert isinstance(self.weight, PackedQ8Weight)
            q8 = self.weight
            return _CHfWeightDesc(q8.w_q8.ptr.value, q8.scales_fp16.ptr.value, 0, 0, 0, 0, 0, 0, bp, 0.0, 0, self.M, self.K, q8.group_size, 3, 0, 0)
        if self.mode_id == 5:
            assert isinstance(self.weight, PackedQ6Weight)
            q6 = self.weight
            return _CHfWeightDesc(q6.w_lo4.ptr.value, q6.scales_fp16.ptr.value, q6.w_hi2.ptr.value, 0, 0, 0, 0, 0, bp, 0.0, 0, self.M, self.K, q6.group_size, 5, 0, 0)
        assert isinstance(self.weight, PackedSplitLatticeV2Weight)
        sv = self.weight
        return _CHfWeightDesc(
            sv.w_packed.ptr.value,
            sv.scales_fp16.ptr.value,
            sv.w_aux.ptr.value if sv.w_aux is not None else 0,
            sv.k_row_ptr.ptr.value if sv.k_row_ptr is not None else 0,
            sv.k_tile_cnt.ptr.value if sv.k_tile_cnt is not None else 0,
            sv.k_entries.ptr.value if sv.k_entries is not None else 0,
            sv.k_q_exp.ptr.value if sv.k_q_exp is not None else 0,
            sv.hot_tiles.ptr.value if sv.hot_tiles is not None else 0,
            bp, 0.0, sv.flag, self.M, self.K, sv.group_size, 4, sv.n_hot_tiles, 0,
        )


@dataclass
class _HfLayer:
    norm1_w: GpuBuffer
    norm2_w: GpuBuffer
    wq: HfLinear
    wk: HfLinear
    wv: HfLinear
    wo: HfLinear
    w_gate: HfLinear
    w_up: HfLinear
    w_down: HfLinear
    k_cache: GpuBuffer
    v_cache: GpuBuffer
    k_tail: GpuBuffer | None = None
    v_tail: GpuBuffer | None = None
    kv_bufs: list[GpuBuffer | None] = field(default_factory=list)
    hot_swiglu_rows: GpuBuffer | None = None
    n_hot_swiglu_rows: int = 0

    @property
    def kv_bytes(self) -> int:
        tot = self.k_cache.nbytes + self.v_cache.nbytes
        if self.k_tail is not None:
            tot += self.k_tail.nbytes
        if self.v_tail is not None:
            tot += self.v_tail.nbytes
        for b in self.kv_bufs:
            if b is not None:
                tot += b.nbytes
        return tot

    @property
    def weight_bytes(self) -> int:
        return (
            self.norm1_w.nbytes + self.norm2_w.nbytes
            + self.wq.nbytes + self.wk.nbytes + self.wv.nbytes + self.wo.nbytes
            + self.w_gate.nbytes + self.w_up.nbytes + self.w_down.nbytes
            + (self.hot_swiglu_rows.nbytes if self.hot_swiglu_rows is not None else 0)
        )

    @property
    def k_nnz_total(self) -> int:
        tot = 0
        for lin in (self.wq, self.wk, self.wv, self.wo, self.w_gate, self.w_up, self.w_down):
            if isinstance(lin.weight, (PackedSplitLatticeWeight, PackedSplitLatticeV2Weight)):
                tot += int(lin.weight.k_nnz)
        return tot


def _precompute_rope_tables(max_T: int, head_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    half = head_dim // 2
    inv_freq = 1.0 / (float(theta) ** (np.arange(0, half, dtype=np.float64) * 2.0 / float(head_dim)))
    pos = np.arange(max_T, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]
    return np.ascontiguousarray(np.cos(freqs), dtype=np.float32), np.ascontiguousarray(np.sin(freqs), dtype=np.float32)


class HfInferenceEngine:
    """Zero-SDK Blackwell inference & benchmarking engine for HF Qwen2/Llama models."""

    def __init__(
        self,
        model_dir: str | Path,
        mode: str = "bf16",
        max_seq_len: int = 2048,
        prefill_chunk: int = 512,
        lm_chunk: int = 128,
        group_size: int = 32,
        asymmetric: bool = False,
        deadzone: float = 0.65,
        outlier_pct: float = 0.01,
        mse_clip: bool = False,
        hess_npz: str | Path | None = None,
        embed_mode: str = "bf16",
        head_mode: str | None = None,
        quantize_lm_head: bool = False,
        group_size_map: dict[str, int] | None = None,
        outlier_pct_map: dict[str, float] | None = None,
        bits_map: dict[str, int] | None = None,
        kv_mode: str = "bf16",
        kv_k_gs: int | None = None,
        kv_v_gs: int | None = None,
        kv_rank: int = 16,
        kv_sp_max: int = 328,
        num_kv_splits: int = 32,
        use_cuda_graph: bool = True,
        gpu: TorusGpuBackend | None = None,
    ) -> None:
        if mode not in ("bf16", "rtn_row_int4", "grouped_int4", "split_lattice_int4", "sl_v2_int4", "sl_v2_int3", "sl_v2_int2"):
            raise ValueError(f"Unsupported mode: {mode}")
        if kv_mode not in _VALID_KV_MODES:
            raise ValueError(f"Unsupported kv_mode: {kv_mode}; expected one of {_VALID_KV_MODES}")
        if quantize_lm_head and embed_mode == "bf16":
            embed_mode = "grouped_int4"
        if embed_mode not in _VALID_EMBED_MODES:
            raise ValueError(f"Unsupported embed_mode: {embed_mode}")
        eff_head_mode = embed_mode if head_mode is None else head_mode
        if eff_head_mode not in _VALID_EMBED_MODES:
            raise ValueError(f"Unsupported head_mode: {eff_head_mode}")
        gs_map = {k: int(v) for k, v in normalize_proj_map(group_size_map, "group_size_map").items()}
        k_map = {k: float(v) for k, v in normalize_proj_map(outlier_pct_map, "outlier_pct_map").items()}
        b_map = {k: int(v) for k, v in normalize_proj_map(bits_map, "bits_map").items()}
        if b_map and not mode.startswith("sl_v2_"):
            raise ValueError("bits_map is only supported for sl_v2_int{2,3,4} modes")
        if k_map and any(v != 0.0 for v in k_map.values()) and not mode.startswith("sl_v2_"):
            raise ValueError("outlier_pct_map is only supported for sl_v2_int{2,3,4} modes")
        if gs_map.get("gate_proj", int(group_size)) != gs_map.get("up_proj", int(group_size)):
            raise ValueError("gate_proj and up_proj must share the same group_size for fused SwiGLU decode")
        default_bits = int(mode[-1]) if mode.startswith("sl_v2_") else 0
        if b_map:
            for pk, bv in b_map.items():
                if bv not in (2, 3, 4):
                    raise ValueError(f"Unsupported bit-width {bv} for {pk}; expected 2, 3, or 4")
            if b_map.get("gate_proj", default_bits) != b_map.get("up_proj", default_bits):
                raise ValueError("gate_proj and up_proj must share the same bit-width for fused SwiGLU decode")
        self.gpu = gpu if gpu is not None else get_gpu()
        if self.gpu is None:
            raise RuntimeError("No NVIDIA GPU available for HfInferenceEngine")
        g = self.gpu
        g.empty_cache()
        self.vram_before_load_bytes = g.vram_used_bytes()
        g.reset_peak_memory()

        self.model_dir = Path(model_dir)
        self.cfg = HfModelConfig.from_dir(self.model_dir)
        self.mode = mode
        self.embed_mode = embed_mode
        self.head_mode = eff_head_mode
        self.max_seq_len = int(max_seq_len)
        self.prefill_chunk = int(min(prefill_chunk, max_seq_len))
        self.lm_chunk = int(min(lm_chunk, self.prefill_chunk))
        self.group_size = int(group_size)
        self.group_size_map = gs_map
        self.asymmetric = bool(asymmetric)
        self.deadzone = float(deadzone)
        self.outlier_pct = float(outlier_pct)
        self.outlier_pct_map = k_map
        self.bits_map = b_map
        self.mse_clip = bool(mse_clip)
        self.hess_map: dict[str, np.ndarray] = {}
        if hess_npz is not None:
            with np.load(hess_npz) as hz_f:
                for k in hz_f.files:
                    if k.endswith(".h2"):
                        self.hess_map[k] = np.ascontiguousarray(hz_f[k], dtype=np.float32)
        self.quantize_lm_head = bool(eff_head_mode != "bf16")
        self.kv_mode = kv_mode
        if kv_mode == "bf16":
            self.kv_mode_id, self.kv_k_bits, self.kv_v_bits = 0, 16, 16
            self.kv_k_gs, self.kv_v_gs = 128, 128
        elif kv_mode in ("kivi_int4", "kivi_4_2", "kivi_int2"):
            self.kv_mode_id = 1
            self.kv_k_bits = 4 if kv_mode in ("kivi_int4", "kivi_4_2") else 2
            self.kv_v_bits = 4 if kv_mode == "kivi_int4" else 2
            self.kv_k_gs = int(128 if kv_k_gs is None else kv_k_gs)
            self.kv_v_gs = int((32 if kv_mode == "kivi_4_2" else 128) if kv_v_gs is None else kv_v_gs)
            if self.kv_k_gs not in (32, 64, 128) or self.kv_v_gs not in (32, 64, 128):
                raise ValueError(f"KIVI kv_k_gs/kv_v_gs must be in (32, 64, 128), got {self.kv_k_gs}/{self.kv_v_gs}")
        else:
            self.kv_mode_id, self.kv_k_bits, self.kv_v_bits = 2, 8, 8
            self.kv_k_gs, self.kv_v_gs = 128, 128
            if not (1 <= int(kv_rank) <= 32):
                raise ValueError(f"sl_kv_factored requires 1 <= kv_rank <= 32, got {kv_rank}")
            if not (0 <= int(kv_sp_max) <= 4096):
                raise ValueError(f"sl_kv_factored requires 0 <= kv_sp_max <= 4096, got {kv_sp_max}")
        self.kv_rank = int(kv_rank)
        self.kv_sp_max = int(kv_sp_max)
        self.kv_max_blocks = max(1, (self.max_seq_len - 4 + 127) // 128) if self.max_seq_len > 4 else 1
        self.num_kv_splits = int(max(1, min(64, num_kv_splits)))
        self.lm_v_tile = 16384
        self.cur_pos = 0
        self._c_lib: ctypes.CDLL | None = None
        self._c_ctx: ctypes.c_void_p | None = None
        self.using_cuda_graph = False

        c = self.cfg
        if c.head_dim > 128 or (c.head_dim % 2) != 0:
            raise ValueError(f"HfInferenceEngine supports even head_dim <= 128, got {c.head_dim}")
        if self.kv_mode_id > 0:
            if (c.head_dim % 4) != 0:
                raise ValueError(f"Compressed KV-cache requires head_dim divisible by 4, got {c.head_dim}")
            if self.kv_mode_id == 1:
                self.kv_v_gs = min(self.kv_v_gs, c.head_dim)
                if (c.head_dim % self.kv_v_gs) != 0:
                    raise ValueError(f"head_dim={c.head_dim} must be divisible by kv_v_gs={self.kv_v_gs}")

        t0 = time.perf_counter()
        self.block_params = 0
        self.embed_tied_with_head = False

        def _load_linear(reader: SafetensorsReader, w_name: str, b_name: str | None, force_bf16: bool = False, h2_key: str | None = None, is_accum: bool = False, proj: str = "") -> HfLinear:
            info = reader.tensors[w_name]
            M, K = info.shape
            bias_buf = g.from_numpy(reader.get_f32(b_name), np.float32) if (b_name and b_name in reader) else None
            use_mode = "bf16" if force_bf16 else mode
            if use_mode.startswith("sl_v2_") and proj in self.bits_map:
                use_mode = f"sl_v2_int{self.bits_map[proj]}"
            if use_mode == "bf16":
                wb = g.from_numpy(reader.get_raw_bf16(w_name), np.uint16)
                return HfLinear(wb, bias_buf, M, K, 0)
            wf = reader.get_f32(w_name)
            h2 = self.hess_map.get(h2_key) if h2_key is not None else None
            p_gs = self.group_size_map.get(proj, self.group_size)
            p_k = self.outlier_pct_map.get(proj, self.outlier_pct)
            if use_mode == "rtn_row_int4":
                pw = pack_split_lattice_int4(wf, g, deadzone=1e9)
                return HfLinear(pw, bias_buf, M, K, 1)
            if use_mode == "split_lattice_int4":
                pw = pack_split_lattice_int4(wf, g, deadzone=deadzone)
                return HfLinear(pw, bias_buf, M, K, 1)
            if use_mode == "grouped_int4":
                gw = pack_grouped_int4(wf, g, group_size=p_gs, asymmetric=asymmetric, h2=h2, mse_clip=mse_clip)
                return HfLinear(gw, bias_buf, M, K, 2)
            bits = int(use_mode[-1])
            # accum=1 (o_proj, down_proj) runs hot tiles in the SAME grid (zero extra kernel launch!);
            # accum=0 / SwiGLU only offloads extreme stragglers (> 1024) to avoid 3us launch overhead.
            ht = max(192, min(1024, int(round(p_k * K * 1.8)))) if is_accum else max(1024, min(2048, int(round(p_k * K * 4.0))))
            sv = pack_split_lattice_v2(
                wf, g, bits=bits, group_size=p_gs, outlier_pct=p_k,
                asymmetric=(asymmetric and bits == 2), h2=h2, mse_clip=(mse_clip or True),
                hot_thresh=ht,
            )
            return HfLinear(sv, bias_buf, M, K, 4)

        def _load_embed_or_head(reader: SafetensorsReader, w_name: str, emode: str) -> HfLinear:
            info = reader.tensors[w_name]
            M, K = info.shape
            if emode == "bf16":
                return HfLinear(g.from_numpy(reader.get_raw_bf16(w_name), np.uint16), None, M, K, 0)
            wf = reader.get_f32(w_name)
            if emode == "q8_0":
                return HfLinear(pack_q8_0(wf, g, group_size=32), None, M, K, 3)
            if emode == "q6_0":
                return HfLinear(pack_q6_0(wf, g, group_size=32), None, M, K, 5)
            return HfLinear(
                pack_grouped_int4(wf, g, group_size=32, asymmetric=(emode == "grouped_int4_asym")),
                None, M, K, 2,
            )

        with SafetensorsReader(self.model_dir) as reader:
            self.tok_emb = _load_embed_or_head(reader, "model.embed_tokens.weight", embed_mode)
            self.norm_f_w = g.from_numpy(reader.get_f32("model.norm.weight"), np.float32)
            has_sep_head = "lm_head.weight" in reader and not c.tie_word_embeddings
            if has_sep_head:
                self.lm_head = _load_embed_or_head(reader, "lm_head.weight", self.head_mode)
            else:
                if head_mode is not None and head_mode != embed_mode:
                    raise ValueError(f"head_mode={head_mode!r} cannot differ from embed_mode={embed_mode!r} on a tied-embedding model")
                self.lm_head = self.tok_emb
                self.embed_tied_with_head = True

            self.layers: list[_HfLayer] = []
            for i in range(c.n_layers):
                p = f"model.layers.{i}"
                wq = _load_linear(reader, f"{p}.self_attn.q_proj.weight", f"{p}.self_attn.q_proj.bias", h2_key=f"L{i}.qkv.h2", proj="q_proj")
                wk = _load_linear(reader, f"{p}.self_attn.k_proj.weight", f"{p}.self_attn.k_proj.bias", h2_key=f"L{i}.qkv.h2", proj="k_proj")
                wv = _load_linear(reader, f"{p}.self_attn.v_proj.weight", f"{p}.self_attn.v_proj.bias", h2_key=f"L{i}.qkv.h2", proj="v_proj")
                wo = _load_linear(reader, f"{p}.self_attn.o_proj.weight", f"{p}.self_attn.o_proj.bias", h2_key=f"L{i}.o.h2", is_accum=True, proj="o_proj")
                wg = _load_linear(reader, f"{p}.mlp.gate_proj.weight", None, h2_key=f"L{i}.gateup.h2", proj="gate_proj")
                wu = _load_linear(reader, f"{p}.mlp.up_proj.weight", None, h2_key=f"L{i}.gateup.h2", proj="up_proj")
                wd = _load_linear(reader, f"{p}.mlp.down_proj.weight", None, h2_key=f"L{i}.down.h2", is_accum=True, proj="down_proj")
                for lin in (wq, wk, wv, wo, wg, wu, wd):
                    self.block_params += lin.M * lin.K
                k_tail: GpuBuffer | None = None
                v_tail: GpuBuffer | None = None
                kv_bufs: list[GpuBuffer | None] = []
                if self.kv_mode_id == 0:
                    kc = g.alloc((c.n_kv_heads, self.max_seq_len, c.head_dim), np.uint16, zero=False)
                    vc = g.alloc((c.n_kv_heads, self.max_seq_len, c.head_dim), np.uint16, zero=False)
                else:
                    # True VRAM-resident layout: tiny 4-token sink + 128-token active tail (NO dense max_T buffer!)
                    kc = g.alloc((c.n_kv_heads, 4, c.head_dim), np.uint16, zero=False)
                    vc = g.alloc((c.n_kv_heads, 4, c.head_dim), np.uint16, zero=False)
                    k_tail = g.alloc((c.n_kv_heads, 128, c.head_dim), np.uint16, zero=False)
                    v_tail = g.alloc((c.n_kv_heads, 128, c.head_dim), np.uint16, zero=False)
                    mb = self.kv_max_blocks
                    if self.kv_mode_id == 1:
                        k_rb = c.head_dim // 2 if self.kv_k_bits == 4 else c.head_dim // 4
                        v_rb = c.head_dim // 2 if self.kv_v_bits == 4 else c.head_dim // 4
                        ng_k = 128 // self.kv_k_gs
                        ng_v = c.head_dim // self.kv_v_gs
                        kv_bufs = [
                            g.alloc((mb, c.n_kv_heads, 128, k_rb), np.uint8, zero=False),
                            g.alloc((mb, c.n_kv_heads, ng_k, c.head_dim), np.uint32, zero=False),
                            g.alloc((mb, c.n_kv_heads, 128, v_rb), np.uint8, zero=False),
                            g.alloc((mb, c.n_kv_heads, 128, ng_v), np.uint32, zero=False),
                        ]
                    else:
                        r = self.kv_rank
                        sp = self.kv_sp_max
                        kv_bufs = [
                            g.alloc((mb, c.n_kv_heads, r, 128), np.int8, zero=False),
                            g.alloc((mb, c.n_kv_heads, r, c.head_dim), np.int8, zero=False),
                            g.alloc((mb, c.n_kv_heads, r), np.float32, zero=False),
                            g.alloc((mb, c.n_kv_heads, 128), np.uint8, zero=False) if sp > 0 else None,
                            g.alloc((mb, c.n_kv_heads, sp), np.uint16, zero=False) if sp > 0 else None,
                            g.alloc((mb, c.n_kv_heads), np.int8, zero=False) if sp > 0 else None,
                            g.alloc((mb, c.n_kv_heads, r, 128), np.int8, zero=False),
                            g.alloc((mb, c.n_kv_heads, r, c.head_dim), np.int8, zero=False),
                            g.alloc((mb, c.n_kv_heads, r), np.float32, zero=False),
                            g.alloc((mb, c.n_kv_heads, 128), np.uint8, zero=False) if sp > 0 else None,
                            g.alloc((mb, c.n_kv_heads, sp), np.uint16, zero=False) if sp > 0 else None,
                            g.alloc((mb, c.n_kv_heads), np.int8, zero=False) if sp > 0 else None,
                        ]
                hs_buf: GpuBuffer | None = None
                hs_n = 0
                if isinstance(wg.weight, PackedSplitLatticeV2Weight) and isinstance(wu.weight, PackedSplitLatticeV2Weight):
                    r_g = wg.weight.hot_row_ids
                    r_u = wu.weight.hot_row_ids
                    if r_g is not None or r_u is not None:
                        parts = [a for a in (r_g, r_u) if a is not None]
                        u_rows = np.ascontiguousarray(np.union1d(parts[0], parts[1]) if len(parts) == 2 else parts[0], dtype=np.uint32)
                        hs_n = int(u_rows.size)
                        if hs_n > 0:
                            hs_buf = g.from_numpy(u_rows, np.uint32)
                self.layers.append(_HfLayer(
                    norm1_w=g.from_numpy(reader.get_f32(f"{p}.input_layernorm.weight"), np.float32),
                    norm2_w=g.from_numpy(reader.get_f32(f"{p}.post_attention_layernorm.weight"), np.float32),
                    wq=wq, wk=wk, wv=wv, wo=wo, w_gate=wg, w_up=wu, w_down=wd,
                    k_cache=kc, v_cache=vc, k_tail=k_tail, v_tail=v_tail, kv_bufs=kv_bufs,
                    hot_swiglu_rows=hs_buf, n_hot_swiglu_rows=hs_n,
                ))

        self.load_seconds = time.perf_counter() - t0
        cos_np, sin_np = _precompute_rope_tables(self.max_seq_len, c.head_dim, c.rope_theta)
        self.cos_tab = g.from_numpy(cos_np, np.float32)
        self.sin_tab = g.from_numpy(sin_np, np.float32)

        # Split-KV decode attention partials (< 0.5 MiB total)
        self._partial_m = g.alloc((c.n_heads, self.num_kv_splits), np.float32)
        self._partial_l = g.alloc((c.n_heads, self.num_kv_splits), np.float32)
        self._partial_o = g.alloc((c.n_heads, self.num_kv_splits, c.head_dim), np.float32)

        # Single-token decode scratch buffers (used by CUDA-Graph C driver)
        Dq = c.n_heads * c.head_dim
        Dkv = c.n_kv_heads * c.head_dim
        self._x = g.alloc((c.dim,), np.float32)
        self._h = g.alloc((c.dim,), np.float32)
        self._q = g.alloc((Dq,), np.float32)
        self._k = g.alloc((Dkv,), np.float32)
        self._v = g.alloc((Dkv,), np.float32)
        self._attn = g.alloc((Dq,), np.float32)
        self._act = g.alloc((c.hidden_dim,), np.float32)
        self._hot_gu: GpuBuffer | None = g.alloc((2 * c.hidden_dim,), np.float32) if any(lay.n_hot_swiglu_rows > 0 for lay in self.layers) else None
        self._logits = g.alloc((c.vocab_size,), np.float32)
        self._inv_rms1 = g.alloc((1,), np.float32)
        self._d_state = g.alloc((4,), np.int32, zero=True)
        self._d_out_toks = g.alloc((self.max_seq_len,), np.int32, zero=True)
        self._logits_host = np.empty((c.vocab_size,), dtype=np.float32)

        # Reusable batched prefill scratch (allocated on first prefill or upfront)
        self._prefill_bufs: dict[str, GpuBuffer] | None = None
        self._init_c_driver(enable_graph=use_cuda_graph)

        g.synchronize()
        self.vram_after_load_bytes = g.vram_used_bytes()
        self.vram_peak_bytes = self.vram_after_load_bytes

    def _sample_vram(self) -> None:
        used = self.gpu.vram_used_bytes()
        if used > self.vram_peak_bytes:
            self.vram_peak_bytes = used

    def _ensure_prefill_bufs(self) -> dict[str, GpuBuffer]:
        if self._prefill_bufs is not None:
            return self._prefill_bufs
        g = self.gpu
        c = self.cfg
        Tc = self.prefill_chunk
        Dq = c.n_heads * c.head_dim
        Dkv = c.n_kv_heads * c.head_dim
        max_w_elems = max(
            c.hidden_dim * c.dim,
            Dq * c.dim,
            min(c.vocab_size, self.lm_v_tile) * c.dim if self.lm_head.mode_id != 0 else 1,
        )
        max_act_elems = Tc * max(c.dim, c.hidden_dim, Dq)
        need_w16 = (self.mode != "bf16") or bool(self.bits_map) or (self.lm_head.mode_id != 0)
        self._prefill_bufs = {
            "toks": g.alloc((Tc,), np.int32),
            "tgts": g.alloc((self.lm_chunk,), np.int32),
            "nll": g.alloc((self.lm_chunk,), np.float32),
            "x": g.alloc((Tc, c.dim), np.float32),
            "h": g.alloc((Tc, c.dim), np.float32),
            "q": g.alloc((Tc, Dq), np.float32),
            "k": g.alloc((Tc, Dkv), np.float32),
            "v": g.alloc((Tc, Dkv), np.float32),
            "attn": g.alloc((Tc, Dq), np.float32),
            "gate": g.alloc((Tc, c.hidden_dim), np.float32),
            "up": g.alloc((Tc, c.hidden_dim), np.float32),
            "act": g.alloc((Tc, c.hidden_dim), np.float32),
            "inv_rms": g.alloc((Tc,), np.float32),
            "a16": g.alloc((max_act_elems,), np.uint16),
            "w16": g.alloc((max_w_elems,), np.uint16) if need_w16 else g.alloc((4,), np.uint16),
            "logits_c": g.alloc((self.lm_chunk, c.vocab_size), np.float32),
            "logits_tile": g.alloc((self.lm_chunk, min(c.vocab_size, self.lm_v_tile)), np.float32) if self.lm_head.mode_id != 0 else g.alloc((4,), np.float32),
        }
        self._sample_vram()
        return self._prefill_bufs

    def _init_c_driver(self, enable_graph: bool) -> None:
        lib = _get_hf_decode_lib()
        if lib is None:
            return
        g = self.gpu
        c = self.cfg
        fn_names = (
            "gpu_embed_tok_bf16",
            "gpu_embed_tok_grouped_int4",
            "gpu_embed_tok_q8_0",
            "gpu_embed_tok_q6_0",
            "gpu_rmsnorm_fwd",
            "gpu_add_bias_rows_f32",
            "gpu_bf16_gemv_f32",
            "gpu_bf16_swiglu_gemv_f32",
            "gpu_packed_split_lattice_gemv_f32",
            "gpu_packed_swiglu_gemv_f32",
            "gpu_grouped_int4_gemv_f32",
            "gpu_grouped_int4_swiglu_gemv_f32",
            "gpu_q8_0_gemv_f32",
            "gpu_q6_0_gemv_f32",
            "gpu_sl_v2_int4_gemv_f32",
            "gpu_sl_v2_int4_swiglu_gemv_f32",
            "gpu_sl_v2_int3_gemv_f32",
            "gpu_sl_v2_int3_swiglu_gemv_f32",
            "gpu_sl_v2_int2_gemv_f32",
            "gpu_sl_v2_int2_swiglu_gemv_f32",
            "gpu_sl_v2_hot_tile_add_f32",
            "gpu_sl_v2_hot_swiglu_finish_f32",
            "gpu_rope_half_kv_write_gqa_indirect",
            "gpu_gqa_decode_split_s1_indirect",
            "gpu_gqa_decode_split_s2_indirect",
            "gpu_argmax_and_advance",
            "gpu_rope_half_kv_write_sinktail_gqa_indirect",
            "gpu_gqa_decode_split_s1_kivi_indirect",
            "gpu_kv_kivi_retire",
            "gpu_gqa_decode_split_s1_factored_indirect",
            "gpu_kv_factored_retire",
        )
        fn_arr = (ctypes.c_void_p * 31)(*(g.fns[nm].value for nm in fn_names))
        dims_arr = (ctypes.c_int32 * 16)(
            c.n_layers, c.dim, c.hidden_dim, c.n_heads, c.n_kv_heads, c.head_dim,
            c.vocab_size, self.max_seq_len, self.num_kv_splits,
            self.kv_mode_id, self.kv_k_bits, self.kv_k_gs, self.kv_v_bits, self.kv_v_gs,
            self.kv_rank, self.kv_sp_max,
        )
        ptrs_arr = (ctypes.c_uint64 * 18)(
            self.norm_f_w.ptr.value,
            self.cos_tab.ptr.value, self.sin_tab.ptr.value,
            self._partial_m.ptr.value, self._partial_l.ptr.value, self._partial_o.ptr.value,
            self._x.ptr.value, self._h.ptr.value,
            self._q.ptr.value, self._k.ptr.value, self._v.ptr.value,
            self._attn.ptr.value, self._act.ptr.value, self._logits.ptr.value,
            self._inv_rms1.ptr.value, self._d_state.ptr.value, self._d_out_toks.ptr.value,
            self._hot_gu.ptr.value if self._hot_gu is not None else 0,
        )
        emb_desc = self.tok_emb.to_c_desc()
        lm_desc = self.lm_head.to_c_desc()
        lay_arr = (_CHfLayerDesc * c.n_layers)()
        for i, lay in enumerate(self.layers):
            kp_arr = (ctypes.c_uint64 * 12)(*([b.ptr.value if b is not None else 0 for b in lay.kv_bufs] + [0] * (12 - len(lay.kv_bufs))))
            lay_arr[i] = _CHfLayerDesc(
                lay.norm1_w.ptr.value, lay.norm2_w.ptr.value,
                lay.wq.to_c_desc(), lay.wk.to_c_desc(), lay.wv.to_c_desc(), lay.wo.to_c_desc(),
                lay.w_gate.to_c_desc(), lay.w_up.to_c_desc(), lay.w_down.to_c_desc(),
                lay.k_cache.ptr.value, lay.v_cache.ptr.value,
                lay.k_tail.ptr.value if lay.k_tail is not None else 0,
                lay.v_tail.ptr.value if lay.v_tail is not None else 0,
                kp_arr,
                lay.hot_swiglu_rows.ptr.value if lay.hot_swiglu_rows is not None else 0,
                lay.n_hot_swiglu_rows, 0,
            )
        ctx = lib.hf_decode_create(
            fn_arr, dims_arr, ctypes.c_float(c.rms_norm_eps),
            ptrs_arr, ctypes.byref(emb_desc), ctypes.byref(lm_desc), lay_arr,
            ctypes.c_int32(1 if enable_graph else 0),
        )
        if ctx:
            self._c_lib = lib
            self._c_ctx = ctypes.c_void_p(ctx)
            self.using_cuda_graph = bool(lib.hf_decode_using_graph(self._c_ctx))

    def _embed_batched(self, toks: GpuBuffer, out: GpuBuffer, T: int) -> None:
        g = self.gpu
        D = self.cfg.dim
        emb = self.tok_emb
        if emb.mode_id == 0:
            assert isinstance(emb.weight, GpuBuffer)
            g.embed_tok_bf16(emb.weight, toks, out, T, D)
        elif emb.mode_id == 2:
            assert isinstance(emb.weight, PackedGroupedInt4Weight)
            gw = emb.weight
            g.embed_tok_grouped_int4(gw.w_packed, gw.scales_fp16, gw.zeros_fp16, toks, out, T, D, gw.group_size)
        elif emb.mode_id == 3:
            assert isinstance(emb.weight, PackedQ8Weight)
            q8 = emb.weight
            g.embed_tok_q8_0(q8.w_q8, q8.scales_fp16, toks, out, T, D, q8.group_size)
        else:
            assert isinstance(emb.weight, PackedQ6Weight)
            q6 = emb.weight
            g.embed_tok_q6_0(q6.w_lo4, q6.w_hi2, q6.scales_fp16, toks, out, T, D, q6.group_size)

    def _lm_head_batched(self, x_f32: GpuBuffer, logits_f32: GpuBuffer, T: int, pb: dict[str, GpuBuffer]) -> None:
        g = self.gpu
        lin = self.lm_head
        if lin.mode_id == 0:
            self._linear_batched(lin, x_f32, logits_f32, T, pb, accum=0)
            return
        # Tiled dequant along V (v_tile=16384) so w16 scratch stays <= ~48-112 MiB instead of 445+ MiB!
        g.cast_f32_to_bf16(x_f32, pb["a16"], n_elems=T * lin.K)
        V, K = lin.M, lin.K
        vt = self.lm_v_tile
        for v0 in range(0, V, vt):
            vn = min(vt, V - v0)
            if lin.mode_id == 2:
                assert isinstance(lin.weight, PackedGroupedInt4Weight)
                gw = lin.weight
                ng = K // gw.group_size
                hz = 1 if gw.zeros_fp16 is not None else 0
                zp = (gw.zeros_fp16.ptr.value + v0 * ng * 2) if hz and gw.zeros_fp16 is not None else 0
                g.grouped_int4_dequant_bf16_ptr(
                    gw.w_packed.ptr.value + v0 * (K // 2),
                    gw.scales_fp16.ptr.value + v0 * ng * 2,
                    zp, hz, pb["w16"], vn, K, gw.group_size,
                )
            elif lin.mode_id == 3:
                assert isinstance(lin.weight, PackedQ8Weight)
                q8 = lin.weight
                ng = K // q8.group_size
                g.q8_0_dequant_bf16_ptr(
                    q8.w_q8.ptr.value + v0 * K,
                    q8.scales_fp16.ptr.value + v0 * ng * 2,
                    pb["w16"], vn, K, q8.group_size,
                )
            elif lin.mode_id == 5:
                assert isinstance(lin.weight, PackedQ6Weight)
                q6 = lin.weight
                ng = K // q6.group_size
                g.q6_0_dequant_bf16_ptr(
                    q6.w_lo4.ptr.value + v0 * (K // 2),
                    q6.w_hi2.ptr.value + v0 * (K // 4),
                    q6.scales_fp16.ptr.value + v0 * ng * 2,
                    pb["w16"], vn, K, q6.group_size,
                )
            else:
                raise RuntimeError(f"Unsupported lm_head mode_id={lin.mode_id}")
            g.gemm_bf16_raw(pb["a16"], pb["w16"], pb["logits_tile"], T, K, vn, transA=0, transB=1, accum=0)
            g.copy_cols_f32(pb["logits_tile"], logits_f32, T, vn, V, v0)

    def _linear_batched(self, lin: HfLinear, x_f32: GpuBuffer, y_f32: GpuBuffer, T: int, pb: dict[str, GpuBuffer], accum: int = 0) -> None:
        g = self.gpu
        g.cast_f32_to_bf16(x_f32, pb["a16"], n_elems=T * lin.K)
        if lin.mode_id == 0:
            assert isinstance(lin.weight, GpuBuffer)
            w16 = lin.weight
        elif lin.mode_id == 1:
            assert isinstance(lin.weight, PackedSplitLatticeWeight)
            w = lin.weight
            g.split_lattice_dequant_bf16(w.w_packed, w.scales, w.k_row_ptr, w.k_col_val, pb["w16"], lin.M, lin.K, w.q_phys)
            w16 = pb["w16"]
        elif lin.mode_id == 2:
            assert isinstance(lin.weight, PackedGroupedInt4Weight)
            gw = lin.weight
            g.grouped_int4_dequant_bf16(gw.w_packed, gw.scales_bf16, gw.zeros_bf16, pb["w16"], lin.M, lin.K, gw.group_size)
            w16 = pb["w16"]
        else:
            assert isinstance(lin.weight, PackedSplitLatticeV2Weight)
            sv = lin.weight
            g.sl_v2_dequant_bf16(
                sv.w_packed, sv.w_aux, sv.scales_fp16,
                sv.k_row_ptr, sv.k_tile_cnt, sv.k_entries, sv.k_q_exp,
                pb["w16"], lin.M, lin.K, sv.group_size, sv.flag,
            )
            w16 = pb["w16"]
        g.gemm_bf16_raw(pb["a16"], w16, y_f32, T, lin.K, lin.M, transA=0, transB=1, accum=accum)
        if lin.bias is not None:
            g.add_bias_rows(y_f32, lin.bias, T, lin.M)

    def _next_prefill_step(self, pos: int, remaining: int) -> int:
        if self.kv_mode_id == 0:
            return min(remaining, self.prefill_chunk)
        if pos < 4:
            return min(remaining, 4 - pos, self.prefill_chunk)
        return min(remaining, 128 - ((pos - 4) & 127), self.prefill_chunk)

    def _forward_chunk_hidden(self, chunk_ids: np.ndarray, start_pos: int, pb: dict[str, GpuBuffer]) -> GpuBuffer:
        g = self.gpu
        c = self.cfg
        T = int(chunk_ids.size)
        rc = g.cu.cuMemcpyHtoD_v2(pb["toks"].ptr, ctypes.c_void_p(chunk_ids.ctypes.data), ctypes.c_size_t(T * 4))
        if rc != 0:
            raise RuntimeError(f"cuMemcpyHtoD_v2 failed: {rc}")
        self._embed_batched(pb["toks"], pb["x"], T)
        do_retire = self.kv_mode_id > 0 and start_pos >= 4 and (((start_pos - 4 + T) & 127) == 0)
        last_pos = start_pos + T - 1
        for lay in self.layers:
            g.rmsnorm_fwd(pb["x"], lay.norm1_w, pb["h"], pb["inv_rms"], T, c.dim, c.rms_norm_eps)
            self._linear_batched(lay.wq, pb["h"], pb["q"], T, pb, accum=0)
            self._linear_batched(lay.wk, pb["h"], pb["k"], T, pb, accum=0)
            self._linear_batched(lay.wv, pb["h"], pb["v"], T, pb, accum=0)
            if self.kv_mode_id == 0:
                g.rope_half_kv_write_gqa(
                    pb["q"], pb["k"], pb["v"], lay.k_cache, lay.v_cache,
                    self.cos_tab, self.sin_tab, T, start_pos, c.n_heads, c.n_kv_heads, c.head_dim, self.max_seq_len,
                )
                g.gqa_causal_attn_fwd_bf16kv(
                    pb["q"], lay.k_cache, lay.v_cache, pb["attn"],
                    T, start_pos, c.n_heads, c.n_kv_heads, c.head_dim, self.max_seq_len,
                )
            else:
                assert lay.k_tail is not None and lay.v_tail is not None
                g.rope_half_kv_write_sinktail_gqa(
                    pb["q"], pb["k"], pb["v"], lay.k_cache, lay.v_cache, lay.k_tail, lay.v_tail,
                    self.cos_tab, self.sin_tab, T, start_pos, c.n_heads, c.n_kv_heads, c.head_dim, self.max_seq_len,
                )
                if self.kv_mode_id == 1:
                    kd, km, vd, vm = lay.kv_bufs[0], lay.kv_bufs[1], lay.kv_bufs[2], lay.kv_bufs[3]
                    assert kd is not None and km is not None and vd is not None and vm is not None
                    g.gqa_prefill_kv_kivi(
                        pb["q"], lay.k_cache, lay.v_cache, lay.k_tail, lay.v_tail, kd, km, vd, vm, pb["attn"],
                        T, start_pos, c.n_heads, c.n_kv_heads, c.head_dim,
                        self.kv_k_bits, self.kv_k_gs, self.kv_v_bits, self.kv_v_gs,
                    )
                    if do_retire:
                        g.kv_kivi_retire(
                            lay.k_tail, lay.v_tail, kd, km, vd, vm, last_pos, c.n_kv_heads, c.head_dim,
                            self.kv_k_bits, self.kv_k_gs, self.kv_v_bits, self.kv_v_gs, self.kv_max_blocks,
                        )
                else:
                    g.gqa_prefill_kv_factored(
                        pb["q"], lay.k_cache, lay.v_cache, lay.k_tail, lay.v_tail, lay.kv_bufs, pb["attn"],
                        T, start_pos, c.n_heads, c.n_kv_heads, c.head_dim, self.kv_rank, self.kv_sp_max,
                    )
                    if do_retire:
                        g.kv_factored_retire(
                            lay.k_tail, lay.v_tail, lay.kv_bufs, last_pos, c.n_kv_heads, c.head_dim,
                            self.kv_rank, self.kv_sp_max, self.kv_max_blocks,
                        )
            self._linear_batched(lay.wo, pb["attn"], pb["x"], T, pb, accum=1)
            g.rmsnorm_fwd(pb["x"], lay.norm2_w, pb["h"], pb["inv_rms"], T, c.dim, c.rms_norm_eps)
            self._linear_batched(lay.w_gate, pb["h"], pb["gate"], T, pb, accum=0)
            self._linear_batched(lay.w_up, pb["h"], pb["up"], T, pb, accum=0)
            g.swiglu_fwd(pb["gate"], pb["up"], pb["act"], T * c.hidden_dim)
            self._linear_batched(lay.w_down, pb["act"], pb["x"], T, pb, accum=1)
        g.rmsnorm_fwd(pb["x"], self.norm_f_w, pb["h"], pb["inv_rms"], T, c.dim, c.rms_norm_eps)
        return pb["h"]

    def reset_cache(self) -> None:
        self.cur_pos = 0

    def prefill(self, token_ids: list[int] | np.ndarray, return_last_logits: bool = True) -> np.ndarray | None:
        """Chunked Tensor-Core prefill populating KV-cache `0..len-1`."""
        ids = np.ascontiguousarray(token_ids, dtype=np.int32).reshape(-1)
        n = int(ids.size)
        if n <= 0:
            return None
        if self.cur_pos + n > self.max_seq_len:
            raise ValueError(f"prefill overflow: cur_pos={self.cur_pos} + n={n} > max_seq_len={self.max_seq_len}")
        pb = self._ensure_prefill_bufs()
        pos = self.cur_pos
        last_T = 0
        s = 0
        while s < n:
            step = self._next_prefill_step(pos, n - s)
            ch = ids[s : s + step]
            self._forward_chunk_hidden(ch, pos, pb)
            pos += step
            s += step
            last_T = step
        self.cur_pos = pos
        if not return_last_logits:
            self.gpu.synchronize()
            return None
        # Compute logits only for the very last hidden row (pb["h"][last_T - 1])
        c = self.cfg
        g = self.gpu
        last_ptr = ctypes.c_uint64(pb["h"].ptr.value + (last_T - 1) * c.dim * 4)
        g.cu.cuMemcpyDtoD_v2(self._h.ptr, last_ptr, ctypes.c_size_t(c.dim * 4))
        self._lm_head_single()
        g.synchronize()
        self._sample_vram()
        return self._logits.to_numpy()

    def _lm_head_single(self) -> None:
        g = self.gpu
        lin = self.lm_head
        if lin.mode_id == 0:
            assert isinstance(lin.weight, GpuBuffer)
            g.bf16_gemv(lin.weight, self._h, self._logits, lin.M, lin.K)
        elif lin.mode_id == 1:
            assert isinstance(lin.weight, PackedSplitLatticeWeight)
            w = lin.weight
            g.packed_split_lattice_gemv(w.w_packed, w.scales, w.k_row_ptr, w.k_col_val, self._h, self._logits, lin.M, lin.K, w.q_phys)
        elif lin.mode_id == 2:
            assert isinstance(lin.weight, PackedGroupedInt4Weight)
            gw = lin.weight
            g.grouped_int4_gemv(gw.w_packed, gw.scales_fp16, gw.zeros_fp16, self._h, self._logits, lin.M, lin.K, gw.group_size)
        elif lin.mode_id == 3:
            assert isinstance(lin.weight, PackedQ8Weight)
            q8 = lin.weight
            g.q8_0_gemv(q8.w_q8, q8.scales_fp16, self._h, self._logits, lin.M, lin.K, q8.group_size)
        else:
            assert isinstance(lin.weight, PackedQ6Weight)
            q6 = lin.weight
            g.q6_0_gemv(q6.w_lo4, q6.w_hi2, q6.scales_fp16, self._h, self._logits, lin.M, lin.K, q6.group_size)

    def decode_step(self, tok_id: int) -> np.ndarray:
        """Single-token CUDA-Graph decode step returning `(V,)` FP32 logits."""
        if self.cur_pos >= self.max_seq_len:
            raise ValueError("KV-cache full")
        assert self._c_lib is not None and self._c_ctx is not None
        rc = self._c_lib.hf_decode_step(
            self._c_ctx, ctypes.c_int32(int(tok_id)), ctypes.c_int32(self.cur_pos),
            ctypes.c_void_p(self._logits_host.ctypes.data),
        )
        if rc != 0:
            raise RuntimeError(f"hf_decode_step failed: {rc}")
        self.cur_pos += 1
        return self._logits_host.copy()

    def decode_greedy_burst(self, first_tok: int, n_steps: int) -> list[int]:
        """Generate `n_steps` greedy tokens on-GPU with zero intermediate PCIe syncs."""
        if self.cur_pos + n_steps > self.max_seq_len:
            n_steps = self.max_seq_len - self.cur_pos
        if n_steps <= 0:
            return []
        assert self._c_lib is not None and self._c_ctx is not None
        out = np.empty((n_steps,), dtype=np.int32)
        rc = self._c_lib.hf_decode_greedy_burst(
            self._c_ctx, ctypes.c_int32(int(first_tok)), ctypes.c_int32(self.cur_pos),
            ctypes.c_int32(n_steps), ctypes.c_void_p(out.ctypes.data),
        )
        if rc != 0:
            raise RuntimeError(f"hf_decode_greedy_burst failed: {rc}")
        self.cur_pos += n_steps
        self._sample_vram()
        return [int(x) for x in out]

    def eval_window_nll_both(self, token_ids: np.ndarray) -> tuple[float, int, float, int]:
        """Return `(nll_all, cnt_all, nll_half, cnt_half)` in one pass for a single window.

        - `all` scores `token_ids[1:]` (standard GPTQ/AWQ non-overlapping WikiText-2).
        - `half` scores `token_ids[len//2:]` (matches `llama-perplexity -c len` second-half protocol).
        """
        ids = np.ascontiguousarray(token_ids, dtype=np.int32).reshape(-1)
        L = int(ids.size)
        if L < 2:
            return 0.0, 0, 0.0, 0
        half_idx = L // 2
        self.reset_cache()
        pb = self._ensure_prefill_bufs()
        g = self.gpu
        c = self.cfg
        n_inp = L - 1
        nll_all = 0.0
        cnt_all = 0
        nll_half = 0.0
        cnt_half = 0
        pos = 0
        s = 0
        while s < n_inp:
            Tc = self._next_prefill_step(pos, n_inp - s)
            e = s + Tc
            self._forward_chunk_hidden(ids[s:e], pos, pb)
            for ls in range(0, Tc, self.lm_chunk):
                le = min(Tc, ls + self.lm_chunk)
                tl = le - ls
                tgts = ids[s + ls + 1 : s + le + 1].copy()
                src_ptr = ctypes.c_uint64(pb["h"].ptr.value + ls * c.dim * 4)
                g.cu.cuMemcpyDtoD_v2(pb["x"].ptr, src_ptr, ctypes.c_size_t(tl * c.dim * 4))
                self._lm_head_batched(pb["x"], pb["logits_c"], tl, pb)
                g.cu.cuMemcpyHtoD_v2(pb["tgts"].ptr, ctypes.c_void_p(tgts.ctypes.data), ctypes.c_size_t(tl * 4))
                g.nll_from_logits(pb["logits_c"], pb["tgts"], pb["nll"], tl, c.vocab_size)
                nll_host = np.empty((tl,), dtype=np.float32)
                g.cu.cuMemcpyDtoH_v2(ctypes.c_void_p(nll_host.ctypes.data), pb["nll"].ptr, ctypes.c_size_t(tl * 4))
                nll_all += float(np.sum(nll_host, dtype=np.float64))
                cnt_all += tl
                t_positions = np.arange(s + ls + 1, s + le + 1)
                h_mask = t_positions >= half_idx
                if np.any(h_mask):
                    nll_half += float(np.sum(nll_host[h_mask], dtype=np.float64))
                    cnt_half += int(np.count_nonzero(h_mask))
            pos += Tc
            s += Tc
        self.cur_pos = pos
        self._sample_vram()
        return nll_all, cnt_all, nll_half, cnt_half

    def eval_window_nll(self, token_ids: np.ndarray, score_start: int = 1) -> tuple[float, int]:
        """Evaluate exact sum-of-NLL and count on `token_ids[score_start:]` (sliding/strided or full)."""
        ids = np.ascontiguousarray(token_ids, dtype=np.int32).reshape(-1)
        L = int(ids.size)
        if L < 2 or score_start >= L:
            return 0.0, 0
        self.reset_cache()
        pb = self._ensure_prefill_bufs()
        g = self.gpu
        c = self.cfg
        n_inp = L - 1
        total_nll = 0.0
        total_cnt = 0
        pos = 0
        s = 0
        while s < n_inp:
            Tc = self._next_prefill_step(pos, n_inp - s)
            e = s + Tc
            self._forward_chunk_hidden(ids[s:e], pos, pb)
            # Score only positions t in [s, e) where target index (t + 1) >= score_start
            for ls in range(0, Tc, self.lm_chunk):
                le = min(Tc, ls + self.lm_chunk)
                if (s + le) <= score_start:
                    continue
                tl = le - ls
                tgts = ids[s + ls + 1 : s + le + 1].copy()
                if (s + ls + 1) < score_start:
                    mask_n = score_start - (s + ls + 1)
                    tgts[:mask_n] = -1
                valid_n = int(np.count_nonzero(tgts >= 0))
                if valid_n == 0:
                    continue
                # Copy slice into contiguous start of pb["x"] (safe: layer loop finished)
                src_ptr = ctypes.c_uint64(pb["h"].ptr.value + ls * c.dim * 4)
                g.cu.cuMemcpyDtoD_v2(pb["x"].ptr, src_ptr, ctypes.c_size_t(tl * c.dim * 4))
                self._lm_head_batched(pb["x"], pb["logits_c"], tl, pb)
                g.cu.cuMemcpyHtoD_v2(pb["tgts"].ptr, ctypes.c_void_p(tgts.ctypes.data), ctypes.c_size_t(tl * 4))
                g.nll_from_logits(pb["logits_c"], pb["tgts"], pb["nll"], tl, c.vocab_size)
                nll_host = np.empty((tl,), dtype=np.float32)
                g.cu.cuMemcpyDtoH_v2(ctypes.c_void_p(nll_host.ctypes.data), pb["nll"].ptr, ctypes.c_size_t(tl * 4))
                total_nll += float(np.sum(nll_host, dtype=np.float64))
                total_cnt += valid_n
            pos += Tc
            s += Tc
        self.cur_pos = pos
        self._sample_vram()
        return total_nll, total_cnt

    def memory_breakdown(self) -> dict[str, float | int | bool | str]:
        self._sample_vram()
        mib = 1024.0 * 1024.0
        block_b = sum(lay.weight_bytes for lay in self.layers)
        emb_b = self.tok_emb.nbytes + self.norm_f_w.nbytes
        head_b = 0 if self.embed_tied_with_head else self.lm_head.nbytes
        total_w_b = block_b + emb_b + head_b
        kv_b = sum(lay.kv_bytes for lay in self.layers)
        kv_equiv_b = 2 * self.cfg.n_layers * self.cfg.n_kv_heads * self.max_seq_len * self.cfg.head_dim * 2
        k_nnz = sum(lay.k_nnz_total for lay in self.layers)
        eff_block_bpw = (8.0 * block_b) / max(1, self.block_params)
        return {
            "mode": self.mode,
            "embed_mode": self.embed_mode,
            "head_mode": self.head_mode,
            "kv_mode": self.kv_mode,
            "group_size": self.group_size if self.mode in ("grouped_int4", "sl_v2_int4", "sl_v2_int3", "sl_v2_int2") else 0,
            "asymmetric": self.asymmetric if self.mode in ("grouped_int4", "sl_v2_int2") else False,
            "deadzone": self.deadzone if self.mode == "split_lattice_int4" else 0.0,
            "outlier_pct": self.outlier_pct if self.mode.startswith("sl_v2_") else 0.0,
            "embed_tied_with_head": self.embed_tied_with_head,
            "using_cuda_graph": self.using_cuda_graph,
            "block_params": self.block_params,
            "k_nnz": k_nnz,
            "k_pct": round(100.0 * k_nnz / max(1, self.block_params), 4),
            "effective_block_bpw": round(eff_block_bpw, 4),
            "block_weights_mib": round(block_b / mib, 2),
            "embed_and_norm_mib": round(emb_b / mib, 2),
            "lm_head_extra_mib": round(head_b / mib, 2),
            "total_weights_mib": round(total_w_b / mib, 2),
            "kv_cache_mib": round(kv_b / mib, 2),
            "kv_cache_bf16_mib": round(kv_b / mib, 2),
            "kv_cache_bf16_equiv_mib": round(kv_equiv_b / mib, 2),
            "kv_compression_ratio": round(kv_equiv_b / max(1, kv_b), 3),
            "peak_live_buffers_mib": round(self.gpu.peak_live_bytes / mib, 2),
            "cumem_delta_after_load_mib": round((self.vram_after_load_bytes - self.vram_before_load_bytes) / mib, 2),
            "cumem_delta_peak_mib": round((self.vram_peak_bytes - self.vram_before_load_bytes) / mib, 2),
            "cumem_total_used_peak_mib": round(self.vram_peak_bytes / mib, 2),
            "load_seconds": round(self.load_seconds, 2),
        }

    def close(self) -> None:
        if self._c_ctx is not None and self._c_lib is not None:
            if getattr(self.gpu, "alive", False):
                self._c_lib.hf_decode_destroy(self._c_ctx)
            self._c_ctx = None
        if self._prefill_bufs is not None:
            for b in self._prefill_bufs.values():
                b.free()
            self._prefill_bufs = None
        def _free_lin(lin: HfLinear) -> None:
            w = lin.weight
            if isinstance(w, GpuBuffer):
                w.free()
            elif isinstance(w, PackedSplitLatticeWeight):
                w.w_packed.free()
                w.scales.free()
                if w.k_row_ptr is not None: w.k_row_ptr.free()
                if w.k_col_val is not None: w.k_col_val.free()
            elif isinstance(w, PackedGroupedInt4Weight):
                w.w_packed.free()
                w.scales_fp16.free()
                if w.zeros_fp16 is not None: w.zeros_fp16.free()
            elif isinstance(w, PackedQ8Weight):
                w.w_q8.free()
                w.scales_fp16.free()
            elif isinstance(w, PackedQ6Weight):
                w.w_lo4.free()
                w.w_hi2.free()
                w.scales_fp16.free()
            elif isinstance(w, PackedSplitLatticeV2Weight):
                w.w_packed.free()
                w.scales_fp16.free()
                for b in (w.w_aux, w.k_row_ptr, w.k_tile_cnt, w.k_entries, w.k_q_exp, w.hot_tiles):
                    if b is not None:
                        b.free()
            if lin.bias is not None:
                lin.bias.free()

        if hasattr(self, "tok_emb"):
            _free_lin(self.tok_emb)
        if hasattr(self, "lm_head") and not getattr(self, "embed_tied_with_head", False):
            _free_lin(self.lm_head)
        for lay in getattr(self, "layers", []):
            lay.norm1_w.free()
            lay.norm2_w.free()
            for lin in (lay.wq, lay.wk, lay.wv, lay.wo, lay.w_gate, lay.w_up, lay.w_down):
                _free_lin(lin)
            lay.k_cache.free()
            lay.v_cache.free()
            if lay.k_tail is not None:
                lay.k_tail.free()
            if lay.v_tail is not None:
                lay.v_tail.free()
            for kb in lay.kv_bufs:
                if kb is not None:
                    kb.free()
            if lay.hot_swiglu_rows is not None:
                lay.hot_swiglu_rows.free()
        if getattr(self, "_hot_gu", None) is not None:
            self._hot_gu.free()
            self._hot_gu = None
        if getattr(self.gpu, "alive", False):
            self.gpu.empty_cache()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
