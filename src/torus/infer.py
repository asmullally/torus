"""TORUS v3 Stage 3 Hardware-Packed INT4 + Fused CSR 2^q K GPU Inference Engine.

Turns Split-Lattice INT4 (`Y = Z_int4 + 2^q K + L`) and `TwoErrorKVCache` from
training/compression algorithms into a true memory-compressed, zero-allocation
Blackwell stateful autoregressive decode engine:
  - `mode="fp32"`        : FP32 weights + coalesced warp GEMV + stateful FP32 VRAM KV-cache
  - `mode="packed_int4"` : True 4-bit nibble-packed `uint8` transformer block weights (2 weights/byte)
                           + per-row FP32 scales + fused CSR `2^q K` sparse outlier dot-product
                           in a single zero-atomic warp kernel (embeddings, LM head, norms, and
                           KV-cache remain FP32; see `memory_breakdown()` for full accounting)
  - Stateful incremental 8-warp Split-KV Flash-Decoding (`gpu_kv_decode_attn`)
  - Optional `compress_kv_prefix()`: *simulated* causal distortion evaluation (compresses and
    reconstructs accumulated prefixes back into full-size FP32 KV-cache buffers; does NOT
    reduce live VRAM footprint yet — a VRAM-resident factored KV kernel is planned).
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from torus._paths import get_cache_dir, get_runtime_dir
from torus.compiler import _pick_c_compiler
from torus.gpu import GpuBuffer, TorusGpuBackend, get_gpu
from torus.nn import SplitLatticeLinear, TorusTransformerLM, TwoErrorKVCache

RUNTIME_DIR = get_runtime_dir()
DECODE_DRIVER_C = RUNTIME_DIR / "torus_decode_driver.c"
_DECODE_LIB: ctypes.CDLL | None = None


class _CTorusWeightDesc(ctypes.Structure):
    _fields_ = [
        ("w_ptr", ctypes.c_uint64),
        ("scales_ptr", ctypes.c_uint64),
        ("k_row_ptr", ctypes.c_uint64),
        ("k_col_val", ctypes.c_uint64),
        ("q_phys", ctypes.c_float),
        ("has_k", ctypes.c_int32),
        ("M", ctypes.c_int32),
        ("K", ctypes.c_int32),
    ]


class _CTorusLayerDesc(ctypes.Structure):
    _fields_ = [
        ("norm1_w", ctypes.c_uint64),
        ("norm2_w", ctypes.c_uint64),
        ("q_norm_w", ctypes.c_uint64),
        ("k_norm_w", ctypes.c_uint64),
        ("qk_norm", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
        ("wq", _CTorusWeightDesc),
        ("wk", _CTorusWeightDesc),
        ("wv", _CTorusWeightDesc),
        ("wo", _CTorusWeightDesc),
        ("w_gate", _CTorusWeightDesc),
        ("w_up", _CTorusWeightDesc),
        ("w_down", _CTorusWeightDesc),
        ("k_cache", ctypes.c_uint64),
        ("v_cache", ctypes.c_uint64),
    ]


def _get_decode_driver_lib() -> ctypes.CDLL | None:
    global _DECODE_LIB
    if _DECODE_LIB is not None:
        return _DECODE_LIB
    if not DECODE_DRIVER_C.exists():
        return None
    src = DECODE_DRIVER_C.read_bytes()
    h = hashlib.sha256(src).hexdigest()[:16]
    cache_dir = get_cache_dir()
    so_path = cache_dir / f"libtorus_decode_{h}.so"
    if not so_path.exists():
        cc, _ = _pick_c_compiler()
        tmp_so = cache_dir / f".libtorus_decode_{h}.{os.getpid()}.so"
        proc = subprocess.run(
            [cc, "-O3", "-shared", "-fPIC", str(DECODE_DRIVER_C), "-o", str(tmp_so), "-ldl", "-lm"],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            tmp_so.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to compile torus_decode_driver.c:\n{proc.stderr}")
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.torus_decode_create.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32
    ]
    lib.torus_decode_create.restype = ctypes.c_void_p
    lib.torus_decode_using_graph.argtypes = [ctypes.c_void_p]
    lib.torus_decode_using_graph.restype = ctypes.c_int32
    lib.torus_decode_destroy.argtypes = [ctypes.c_void_p]
    lib.torus_decode_destroy.restype = None
    lib.torus_decode_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p]
    lib.torus_decode_step.restype = ctypes.c_int32
    lib.torus_decode_prefill.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p]
    lib.torus_decode_prefill.restype = ctypes.c_int32
    lib.torus_decode_greedy_burst.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p]
    lib.torus_decode_greedy_burst.restype = ctypes.c_int32
    _DECODE_LIB = lib
    return lib


@dataclass
class PackedSplitLatticeWeight:
    """True hardware-packed INT4 (`uint8`, 2 nibbles/byte) + CSR sparse `2^q K` on GPU VRAM."""

    M: int
    K: int
    q_phys: float
    k_nnz: int
    w_packed: GpuBuffer          # (M, K // 2) uint8
    scales: GpuBuffer            # (M,) float32
    k_row_ptr: GpuBuffer | None  # (M + 1,) int32
    k_col_val: GpuBuffer | None  # (k_nnz,) uint32: (col << 8) | (uint8_t)(int8_t)val

    @property
    def nbytes(self) -> int:
        tot = self.w_packed.nbytes + self.scales.nbytes
        if self.k_row_ptr is not None and self.k_col_val is not None:
            tot += self.k_row_ptr.nbytes + self.k_col_val.nbytes
        return tot


def pack_split_lattice_int4(
    w_f32: np.ndarray,
    gpu: TorusGpuBackend,
    deadzone: float = 0.65,
    q_phys: float | None = None,
) -> PackedSplitLatticeWeight:
    """Pack an FP32 weight matrix `(M, K)` into true 4-bit nibbles + CSR `2^q K` on GPU VRAM."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"pack_split_lattice_int4 expects 2D weight matrix, got shape {w.shape}")
    M, K = w.shape
    if M <= 0 or K <= 0 or (K % 2) != 0:
        raise ValueError(f"Packed INT4 requires positive M and positive even K, got ({M}, {K})")
    if deadzone < 0.0:
        raise ValueError(f"deadzone must be >= 0.0, got {deadzone}")

    if q_phys is None:
        flat = w.reshape(-1)
        if flat.size <= 4096:
            samp = flat
        else:
            stride = max(1, flat.size // 4096)
            samp = flat[::stride][:4096]
        med = float(np.median(np.abs(samp)))
        sigma = max(1.4826 * med, 1e-6)
        q_phys = math.ldexp(1.0, int(round(math.log2(sigma * 4.2))))

    inv_q = 1.0 / float(q_phys)
    scaled = w * inv_q
    k_mask = np.abs(scaled) >= float(deadzone)
    k_int = np.where(k_mask, np.clip(np.rint(scaled), -127.0, 127.0), 0.0).astype(np.int32)
    # Only keep non-zero integer lattice entries
    k_nz = k_int != 0
    rem = w - k_int.astype(np.float32) * float(q_phys)

    rmax = np.max(np.abs(rem), axis=1)
    scales = np.where(rmax > 1e-12, rmax / 7.0, 1.0).astype(np.float32)
    q_int = np.clip(np.rint(rem / scales[:, None]), -7.0, 7.0).astype(np.int8)
    biased = (q_int.astype(np.int16) + 8).astype(np.uint8)
    w_packed = np.ascontiguousarray(biased[:, 0::2] | (biased[:, 1::2] << 4), dtype=np.uint8)

    # Build compact CSR representation for sparse 2^q K outliers
    rows, cols = np.nonzero(k_nz)
    k_nnz = int(rows.size)
    if k_nnz > 0:
        counts = np.bincount(rows, minlength=M).astype(np.int32)
        row_ptr = np.zeros(M + 1, dtype=np.int32)
        np.cumsum(counts, out=row_ptr[1:])
        vals = (k_int[rows, cols].astype(np.int8).view(np.uint8)).astype(np.uint32)
        col_val = ((cols.astype(np.uint32) << 8) | vals).astype(np.uint32)
        rp_d: GpuBuffer | None = gpu.from_numpy(row_ptr, np.int32)
        cv_d: GpuBuffer | None = gpu.from_numpy(col_val, np.uint32)
    else:
        rp_d = None
        cv_d = None

    return PackedSplitLatticeWeight(
        M=M,
        K=K,
        q_phys=float(q_phys),
        k_nnz=k_nnz,
        w_packed=gpu.from_numpy(w_packed, np.uint8),
        scales=gpu.from_numpy(scales, np.float32),
        k_row_ptr=rp_d,
        k_col_val=cv_d,
    )


class _DecodeLayer:
    """Pre-packed GPU weights + stateful KV-cache for one Transformer block."""

    def __init__(
        self,
        blk,
        gpu: TorusGpuBackend,
        mode: str,
        max_seq_len: int,
        n_heads: int,
        head_dim: int,
        deadzone: float,
    ) -> None:
        self.mode = mode
        self.qk_norm = bool(blk.attn.qk_norm)
        self.norm1_w = gpu.from_numpy(blk.norm1.weight.numpy(), np.float32)
        self.norm2_w = gpu.from_numpy(blk.norm2.weight.numpy(), np.float32)
        self.q_norm_w = gpu.from_numpy(blk.attn.q_norm.weight.numpy(), np.float32) if self.qk_norm else None
        self.k_norm_w = gpu.from_numpy(blk.attn.k_norm.weight.numpy(), np.float32) if self.qk_norm else None

        def _pack_lin(lin):
            w_np = lin.weight.numpy()
            if mode == "packed_int4":
                dz = lin.deadzone if isinstance(lin, SplitLatticeLinear) else deadzone
                qp = (
                    lin.last_q_phys
                    if (isinstance(lin, SplitLatticeLinear) and lin.last_q_phys > 0.0 and getattr(lin, "_lattice_initialized", lin._step > 0))
                    else None
                )
                return pack_split_lattice_int4(w_np, gpu, deadzone=dz, q_phys=qp)
            return gpu.from_numpy(w_np, np.float32)

        self.wq = _pack_lin(blk.attn.wq)
        self.wk = _pack_lin(blk.attn.wk)
        self.wv = _pack_lin(blk.attn.wv)
        self.wo = _pack_lin(blk.attn.wo)
        self.w_gate = _pack_lin(blk.mlp.w_gate)
        self.w_up = _pack_lin(blk.mlp.w_up)
        self.w_down = _pack_lin(blk.mlp.w_down)

        # Stateful VRAM KV-cache: (H, max_seq_len, Dh)
        self.k_cache = gpu.alloc((n_heads, max_seq_len, head_dim), np.float32, zero=True)
        self.v_cache = gpu.alloc((n_heads, max_seq_len, head_dim), np.float32, zero=True)

    @property
    def weight_bytes(self) -> int:
        projs = (self.wq, self.wk, self.wv, self.wo, self.w_gate, self.w_up, self.w_down)
        tot = sum(p.nbytes for p in projs) + self.norm1_w.nbytes + self.norm2_w.nbytes
        if self.q_norm_w is not None:
            tot += self.q_norm_w.nbytes
        if self.k_norm_w is not None:
            tot += self.k_norm_w.nbytes
        return tot

    @property
    def k_nnz_total(self) -> int:
        if self.mode != "packed_int4":
            return 0
        projs = (self.wq, self.wk, self.wv, self.wo, self.w_gate, self.w_up, self.w_down)
        return sum(int(p.k_nnz) for p in projs)  # type: ignore[union-attr]


class TorusInferenceEngine:
    """Zero-Allocation Stateful Blackwell GPU Inference Engine (`fp32` vs. `packed_int4`, CUDA Graph!)."""

    def __init__(
        self,
        model: TorusTransformerLM,
        mode: str = "packed_int4",
        max_seq_len: int = 1024,
        deadzone: float = 0.65,
        use_c_driver: bool = True,
        use_cuda_graph: bool = True,
    ) -> None:
        if mode not in ("fp32", "packed_int4"):
            raise ValueError(f"Unsupported mode: {mode!r} (expected 'fp32' or 'packed_int4')")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be > 0, got {max_seq_len}")
        head_dim = model.dim // model.n_heads
        if head_dim <= 0 or head_dim > 128 or (head_dim % 2) != 0:
            raise ValueError(f"TorusInferenceEngine requires even head_dim in [2, 128], got {head_dim}")
        if mode == "packed_int4" and ((model.dim % 2) != 0 or (model.hidden_dim % 2) != 0):
            raise ValueError(f"packed_int4 requires even dim and hidden_dim, got dim={model.dim}, hidden_dim={model.hidden_dim}")
        gpu = get_gpu()
        if gpu is None:
            raise RuntimeError("Blackwell/CUDA GPU required for TorusInferenceEngine")
        self.gpu = gpu
        self.mode = mode
        self.vocab_size = model.vocab_size
        self.dim = model.dim
        self.n_layers = model.n_layers
        self.n_heads = model.n_heads
        self.head_dim = head_dim
        self.hidden_dim = model.hidden_dim
        self.max_seq_len = max_seq_len
        self.cur_pos = 0
        self._c_lib: ctypes.CDLL | None = None
        self._c_ctx: ctypes.c_void_p | None = None
        self.using_cuda_graph: bool = False

        # Embeddings & LM head stay FP32 (e.g. 2 MiB on 7M, 8 MiB on 43M, 24 MiB on 120M)
        self.tok_emb = model.tok_emb.numpy().astype(np.float32, copy=True)
        self.tok_emb_gpu = gpu.from_numpy(self.tok_emb, np.float32)
        self.norm_f_w = gpu.from_numpy(model.norm_f.weight.numpy(), np.float32)
        self.lm_head_w = gpu.from_numpy(model.lm_head.weight.numpy(), np.float32)

        self.layers = [
            _DecodeLayer(blk, gpu, mode, max_seq_len, self.n_heads, self.head_dim, deadzone)
            for blk in model.blocks
        ]

        # Preallocated core single-token VRAM scratch buffers used by C/CUDA-Graph driver
        D, Hid, V = self.dim, self.hidden_dim, self.vocab_size
        self._x = gpu.alloc((D,), np.float32)
        self._h = gpu.alloc((D,), np.float32)
        self._qkv = gpu.alloc((3 * D,), np.float32)
        self._q_rot = gpu.alloc((D,), np.float32)
        self._attn = gpu.alloc((D,), np.float32)
        self._act = gpu.alloc((Hid,), np.float32)
        self._logits = gpu.alloc((V,), np.float32)
        self._inv_rms1 = gpu.alloc((1,), np.float32)
        self._d_state = gpu.alloc((4,), np.int32, zero=True)
        self._d_out_toks = gpu.alloc((max_seq_len,), np.int32, zero=True)
        self._tok_host = np.empty((D,), dtype=np.float32)
        self._logits_host = np.empty((V,), dtype=np.float32)
        self._py_scratch_ready = False

        if use_c_driver:
            self._init_c_driver(enable_graph=use_cuda_graph)
        if self._c_ctx is None:
            self._ensure_py_scratch()

    def _ensure_py_scratch(self) -> None:
        if self._py_scratch_ready:
            return
        g = self.gpu
        D, Hid, H = self.dim, self.hidden_dim, self.n_heads
        self._q = g.alloc((D,), np.float32)
        self._k = g.alloc((D,), np.float32)
        self._v = g.alloc((D,), np.float32)
        self._q_norm = g.alloc((D,), np.float32)
        self._k_norm = g.alloc((D,), np.float32)
        self._k_rot = g.alloc((D,), np.float32)
        self._proj = g.alloc((D,), np.float32)
        self._gate = g.alloc((Hid,), np.float32)
        self._up = g.alloc((Hid,), np.float32)
        self._inv_rmsh = g.alloc((H,), np.float32)
        self._py_scratch_ready = True

    def _make_c_weight(self, w, M: int, K: int) -> _CTorusWeightDesc:
        if isinstance(w, PackedSplitLatticeWeight):
            has_k = 1 if (w.k_row_ptr is not None and w.k_col_val is not None and w.k_col_val.size > 0) else 0
            return _CTorusWeightDesc(
                w_ptr=w.w_packed.ptr.value,
                scales_ptr=w.scales.ptr.value,
                k_row_ptr=w.k_row_ptr.ptr.value if has_k and w.k_row_ptr is not None else 0,
                k_col_val=w.k_col_val.ptr.value if has_k and w.k_col_val is not None else 0,
                q_phys=float(w.q_phys),
                has_k=has_k,
                M=M,
                K=K,
            )
        return _CTorusWeightDesc(w_ptr=w.ptr.value, scales_ptr=0, k_row_ptr=0, k_col_val=0, q_phys=0.0, has_k=0, M=M, K=K)

    def _init_c_driver(self, enable_graph: bool = True) -> None:
        lib = _get_decode_driver_lib()
        if lib is None:
            return
        g = self.gpu
        D, Hid = self.dim, self.hidden_dim
        fn_names = (
            "gpu_embed_tok_indirect",
            "gpu_rmsnorm_fwd",
            "gpu_fp32_gemv_f32",
            "gpu_packed_split_lattice_gemv_f32",
            "gpu_fp32_qkv_gemv_f32",
            "gpu_packed_qkv_gemv_f32",
            "gpu_qk_norm_rope_kv_append_indirect",
            "gpu_kv_decode_attn_indirect",
            "gpu_fp32_swiglu_gemv_f32",
            "gpu_packed_swiglu_gemv_f32",
            "gpu_argmax_and_advance",
        )
        fn_arr = (ctypes.c_void_p * 11)(*(g.fns[nm].value for nm in fn_names))
        dims_arr = (ctypes.c_int32 * 8)(
            self.n_layers, D, Hid, self.n_heads, self.head_dim, self.vocab_size,
            self.max_seq_len, 1 if self.mode == "packed_int4" else 0,
        )
        scratch_arr = (ctypes.c_uint64 * 13)(
            self.tok_emb_gpu.ptr.value, self.norm_f_w.ptr.value, self.lm_head_w.ptr.value,
            self._x.ptr.value, self._h.ptr.value, self._qkv.ptr.value, self._q_rot.ptr.value,
            self._attn.ptr.value, self._act.ptr.value, self._logits.ptr.value,
            self._inv_rms1.ptr.value, self._d_state.ptr.value, self._d_out_toks.ptr.value,
        )
        c_layers = (_CTorusLayerDesc * self.n_layers)()
        for i, lay in enumerate(self.layers):
            c_layers[i] = _CTorusLayerDesc(
                norm1_w=lay.norm1_w.ptr.value,
                norm2_w=lay.norm2_w.ptr.value,
                q_norm_w=lay.q_norm_w.ptr.value if lay.q_norm_w is not None else 0,
                k_norm_w=lay.k_norm_w.ptr.value if lay.k_norm_w is not None else 0,
                qk_norm=1 if lay.qk_norm else 0,
                _pad=0,
                wq=self._make_c_weight(lay.wq, D, D),
                wk=self._make_c_weight(lay.wk, D, D),
                wv=self._make_c_weight(lay.wv, D, D),
                wo=self._make_c_weight(lay.wo, D, D),
                w_gate=self._make_c_weight(lay.w_gate, Hid, D),
                w_up=self._make_c_weight(lay.w_up, Hid, D),
                w_down=self._make_c_weight(lay.w_down, D, Hid),
                k_cache=lay.k_cache.ptr.value,
                v_cache=lay.v_cache.ptr.value,
            )
        ctx = lib.torus_decode_create(
            ctypes.byref(fn_arr), ctypes.byref(dims_arr), ctypes.byref(scratch_arr),
            ctypes.byref(c_layers), 1 if enable_graph else 0,
        )
        if ctx:
            self._c_lib = lib
            self._c_ctx = ctypes.c_void_p(ctx)
            self.using_cuda_graph = bool(lib.torus_decode_using_graph(self._c_ctx))

    def close(self) -> None:
        if self._c_ctx is not None and self._c_lib is not None:
            if getattr(self.gpu, "alive", False):
                self._c_lib.torus_decode_destroy(self._c_ctx)
            self._c_ctx = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset_cache(self) -> None:
        self.cur_pos = 0

    @property
    def transformer_weight_mb(self) -> float:
        """MiB of transformer block linear projections + layer norms only.

        Note: returns binary MiB (bytes / 2**20) and intentionally excludes FP32
        token embeddings, final RMSNorm, LM head, KV-cache, scratch buffers, and
        CUDA driver context overhead. Use `memory_breakdown()` for full totals.
        """
        return sum(lay.weight_bytes for lay in self.layers) / (1024.0 * 1024.0)

    @property
    def total_weight_mib(self) -> float:
        """Total MiB of all model weight tensors on GPU (blocks + norms + FP32 embed + LM head)."""
        nonblock = self.tok_emb_gpu.nbytes + self.norm_f_w.nbytes + self.lm_head_w.nbytes
        return (sum(lay.weight_bytes for lay in self.layers) + nonblock) / (1024.0 * 1024.0)

    @property
    def kv_cache_mib(self) -> float:
        """Total MiB allocated for the dense FP32 KV-cache at `max_seq_len`."""
        return sum(lay.k_cache.nbytes + lay.v_cache.nbytes for lay in self.layers) / (1024.0 * 1024.0)

    def memory_breakdown(self) -> dict[str, float]:
        """Explicit GPU tensor allocation breakdown in MiB (excludes CUDA driver context)."""
        block = self.transformer_weight_mb
        embed_head = (self.tok_emb_gpu.nbytes + self.norm_f_w.nbytes + self.lm_head_w.nbytes) / (1024.0 * 1024.0)
        kv = self.kv_cache_mib
        return {
            "transformer_block_weights_mib": round(block, 3),
            "fp32_embed_and_lm_head_mib": round(embed_head, 3),
            "total_model_weights_mib": round(block + embed_head, 3),
            "fp32_kv_cache_mib": round(kv, 3),
            "total_weights_plus_kv_mib": round(block + embed_head + kv, 3),
        }

    @property
    def total_k_nnz(self) -> int:
        return sum(lay.k_nnz_total for lay in self.layers)

    def _gemv(self, weight, x_buf: GpuBuffer, y_buf: GpuBuffer, M: int, K: int) -> None:
        if isinstance(weight, PackedSplitLatticeWeight):
            self.gpu.packed_split_lattice_gemv(
                weight.w_packed, weight.scales, weight.k_row_ptr, weight.k_col_val,
                x_buf, y_buf, M, K, weight.q_phys,
            )
        else:
            self.gpu.fp32_gemv(weight, x_buf, y_buf, M, K)

    def prefill(self, token_ids: list[int] | np.ndarray) -> np.ndarray:
        """Prefill a prompt sequence into VRAM KV-cache with zero inter-token host syncs!"""
        toks = np.ascontiguousarray(token_ids, dtype=np.int32).reshape(-1)
        n = int(toks.size)
        if n <= 0:
            raise ValueError("prefill requires at least 1 token")
        if int(np.min(toks)) < 0 or int(np.max(toks)) >= self.vocab_size:
            raise ValueError(f"prefill token_ids out of range [0, {self.vocab_size})")
        if self.cur_pos + n > self.max_seq_len:
            raise RuntimeError(f"KV-cache overflow: {self.cur_pos} + {n} > {self.max_seq_len}")
        if self._c_ctx is not None and self._c_lib is not None:
            rc = self._c_lib.torus_decode_prefill(
                self._c_ctx,
                ctypes.c_void_p(toks.ctypes.data),
                n,
                self.cur_pos,
                ctypes.c_void_p(self._logits_host.ctypes.data),
            )
            if rc != 0:
                raise RuntimeError(f"torus_decode_prefill failed with CUDA error {rc}")
            self.cur_pos += n
            return self._logits_host.copy()
        logits = None
        for tid in toks.tolist():
            logits = self.decode_token(tid)
        assert logits is not None
        return logits

    def decode_greedy_burst(self, start_token_id: int, n_tokens: int) -> list[int]:
        """Generate `n_tokens` greedily 100% on-GPU via static CUDA Graph with ZERO inter-token PCIe sync!"""
        if n_tokens <= 0:
            return []
        if start_token_id < 0 or start_token_id >= self.vocab_size:
            raise ValueError(f"start_token_id {start_token_id} out of range [0, {self.vocab_size})")
        n_run = min(n_tokens, self.max_seq_len - self.cur_pos)
        if n_run <= 0:
            return []
        if self._c_ctx is not None and self._c_lib is not None:
            out_arr = np.empty((n_run,), dtype=np.int32)
            rc = self._c_lib.torus_decode_greedy_burst(
                self._c_ctx,
                int(start_token_id),
                self.cur_pos,
                n_run,
                ctypes.c_void_p(out_arr.ctypes.data),
            )
            if rc != 0:
                raise RuntimeError(f"torus_decode_greedy_burst failed with CUDA error {rc}")
            self.cur_pos += n_run
            return out_arr.tolist()
        out: list[int] = []
        tok = int(start_token_id)
        for _ in range(n_run):
            lg = self.decode_token(tok)
            tok = int(np.argmax(lg))
            out.append(tok)
        return out

    def decode_token(self, token_id: int) -> np.ndarray:
        """Process 1 token at `self.cur_pos`, update stateful KV-cache, and return FP32 logits `(V,)`."""
        tid = int(token_id)
        if tid < 0 or tid >= self.vocab_size:
            raise ValueError(f"token_id {tid} out of range [0, {self.vocab_size})")
        pos = self.cur_pos
        if pos >= self.max_seq_len:
            raise RuntimeError(f"KV-cache full: pos={pos} >= max_seq_len={self.max_seq_len}")
        if self._c_ctx is not None and self._c_lib is not None:
            rc = self._c_lib.torus_decode_step(
                self._c_ctx, tid, pos, ctypes.c_void_p(self._logits_host.ctypes.data)
            )
            if rc != 0:
                raise RuntimeError(f"torus_decode_step failed with CUDA error {rc}")
            self.cur_pos += 1
            return self._logits_host.copy()
        self._ensure_py_scratch()
        g = self.gpu
        D, Hid, H, Dh = self.dim, self.hidden_dim, self.n_heads, self.head_dim

        # Copy single embedding row (2 KB!) to VRAM
        self._tok_host[:] = self.tok_emb[tid]
        self._x.copy_from_numpy(self._tok_host)

        for lay in self.layers:
            # 1. Pre-RMSNorm + Q/K/V projections
            g.rmsnorm_fwd(self._x, lay.norm1_w, self._h, self._inv_rms1, 1, D, 1e-6)
            self._gemv(lay.wq, self._h, self._q, D, D)
            self._gemv(lay.wk, self._h, self._k, D, D)
            self._gemv(lay.wv, self._h, self._v, D, D)

            # 2. Optional QK-RMSNorm per head + Single-Position RoPE
            q_in, k_in = self._q, self._k
            if lay.qk_norm and lay.q_norm_w is not None and lay.k_norm_w is not None:
                g.rmsnorm_fwd(self._q, lay.q_norm_w, self._q_norm, self._inv_rmsh, H, Dh, 1e-6)
                g.rmsnorm_fwd(self._k, lay.k_norm_w, self._k_norm, self._inv_rmsh, H, Dh, 1e-6)
                q_in, k_in = self._q_norm, self._k_norm
            g.rope_single_pos(q_in, self._q_rot, H, Dh, pos, 10000.0)
            g.rope_single_pos(k_in, self._k_rot, H, Dh, pos, 10000.0)

            # 3. Append K,V to VRAM KV-cache & run 8-Warp Split-KV Flash-Decoding!
            g.kv_cache_append(self._k_rot, self._v, lay.k_cache, lay.v_cache, H, self.max_seq_len, Dh, pos)
            g.kv_decode_attn(self._q_rot, lay.k_cache, lay.v_cache, self._attn, H, self.max_seq_len, pos + 1, Dh)

            # 4. Output proj + residual add
            self._gemv(lay.wo, self._attn, self._proj, D, D)
            g.add(self._x, self._proj, self._x)

            # 5. Pre-RMSNorm + SwiGLU MLP + residual add
            g.rmsnorm_fwd(self._x, lay.norm2_w, self._h, self._inv_rms1, 1, D, 1e-6)
            self._gemv(lay.w_gate, self._h, self._gate, Hid, D)
            self._gemv(lay.w_up, self._h, self._up, Hid, D)
            g.swiglu_fwd(self._gate, self._up, self._act, Hid)
            self._gemv(lay.w_down, self._act, self._proj, D, Hid)
            g.add(self._x, self._proj, self._x)

        # Final RMSNorm + FP32 LM Head
        g.rmsnorm_fwd(self._x, self.norm_f_w, self._h, self._inv_rms1, 1, D, 1e-6)
        g.fp32_gemv(self.lm_head_w, self._h, self._logits, self.vocab_size, D)
        self.cur_pos += 1
        return self._logits.to_numpy()

    def compress_kv_prefix(self, rank: int = 40, factor_bits: int = 8, deadzone: float = 0.85) -> dict[str, float]:
        """Simulate causal `TwoErrorKVCache` compression on prefix `0..cur_pos`.

        IMPORTANT: This routine downloads `0..cur_pos`, computes the theoretical
        compressed bitrate and distortion on CPU via `compress_and_reconstruct()`,
        and writes the *reconstructed* FP32 prefix back into the existing full-size
        GPU `k_cache` / `v_cache` buffers. It does **not** reduce allocated GPU VRAM;
        it measures causal compression quality and theoretical bitrate only. For true
        VRAM-resident GPU KV-cache compression (zero dense allocation), use
        `torus.hf_infer.HfInferenceEngine(..., kv_mode=...)`.
        """
        T_cur = self.cur_pos
        if T_cur < 8:
            return {"bpw": 32.0, "comp_x": 1.0, "avg_k_nnz": 0.0}
        kvc = TwoErrorKVCache(rank=min(rank, T_cur), factor_bits=factor_bits, deadzone=deadzone)
        bpws: list[float] = []
        nnzs: list[int] = []
        H, Dh = self.n_heads, self.head_dim
        for lay in self.layers:
            k_full = lay.k_cache.to_numpy()  # (H, max_T, Dh)
            v_full = lay.v_cache.to_numpy()
            # Reshape active prefix to (T_cur, H*Dh) -> compress -> restore!
            k_txd = np.ascontiguousarray(k_full[:, :T_cur, :].transpose(1, 0, 2).reshape(T_cur, H * Dh))
            v_txd = np.ascontiguousarray(v_full[:, :T_cur, :].transpose(1, 0, 2).reshape(T_cur, H * Dh))
            kr, nk, bk = kvc.compress_and_reconstruct(k_txd)
            vr, nv, bv = kvc.compress_and_reconstruct(v_txd)
            bpws.extend([bk, bv])
            nnzs.extend([nk, nv])
            k_full[:, :T_cur, :] = kr.reshape(T_cur, H, Dh).transpose(1, 0, 2)
            v_full[:, :T_cur, :] = vr.reshape(T_cur, H, Dh).transpose(1, 0, 2)
            lay.k_cache.copy_from_numpy(k_full)
            lay.v_cache.copy_from_numpy(v_full)
        avg_bpw = float(np.mean(bpws))
        return {
            "bpw": round(avg_bpw, 2),
            "comp_x": round(32.0 / max(1e-6, avg_bpw), 2),
            "avg_k_nnz": round(float(np.mean(nnzs)), 1),
        }

    def generate_stream(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_k: int = 24,
        rep_penalty: float = 1.0,
        compress_prefix_rank: int | None = None,
        reset: bool = True,
        rng: np.random.Generator | None = None,
    ):
        """Yield decoded token IDs one-by-one in real time using stateful VRAM KV-cache."""
        if max_new_tokens <= 0 or not prompt_ids:
            return
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}")
        if rep_penalty <= 0.0:
            raise ValueError(f"rep_penalty must be > 0.0, got {rep_penalty}")
        if reset:
            self.reset_cache()
        room = self.max_seq_len - self.cur_pos
        if room < 1 and not reset:
            self.reset_cache()
            room = self.max_seq_len
        if room < 1:
            return
        max_prompt = max(1, room - min(max_new_tokens, room - 1))
        pids = list(prompt_ids[-max_prompt:]) if len(prompt_ids) > max_prompt else list(prompt_ids)
        if not pids:
            return
        logits = self.prefill(pids)

        if compress_prefix_rank is not None and self.cur_pos >= 16:
            self.compress_kv_prefix(rank=compress_prefix_rank)

        r = rng if rng is not None else np.random.default_rng(0)
        recent_window = list(pids[-64:])
        for step_idx in range(max_new_tokens):
            scores = logits.astype(np.float64, copy=True)
            if rep_penalty > 1.0001:
                for tok in set(recent_window[-64:]):
                    if scores[tok] > 0.0:
                        scores[tok] /= rep_penalty
                    else:
                        scores[tok] *= rep_penalty
            if temperature <= 1e-6:
                nxt = int(np.argmax(scores))
            else:
                scores /= float(temperature)
                if 0 < top_k < scores.size:
                    top_idx = np.argpartition(scores, -top_k)[-top_k:]
                    sub = scores[top_idx] - np.max(scores[top_idx])
                    probs = np.exp(sub)
                    probs /= np.sum(probs)
                    nxt = int(r.choice(top_idx, p=probs))
                else:
                    sub = scores - np.max(scores)
                    probs = np.exp(sub)
                    probs /= np.sum(probs)
                    nxt = int(r.choice(scores.size, p=probs))
            recent_window.append(nxt)
            yield nxt
            if step_idx + 1 >= max_new_tokens or self.cur_pos >= self.max_seq_len:
                break
            logits = self.decode_token(nxt)

    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        top_k: int = 20,
        rep_penalty: float = 1.0,
        compress_prefix_rank: int | None = None,
        stop_fn=None,
        rng: np.random.Generator | None = None,
    ) -> list[int]:
        """Stateful KV-cache prefill + autoregressive generation."""
        new_ids: list[int] = []
        for nxt in self.generate_stream(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            rep_penalty=rep_penalty,
            compress_prefix_rank=compress_prefix_rank,
            reset=True,
            rng=rng,
        ):
            new_ids.append(nxt)
            if stop_fn is not None and stop_fn(new_ids):
                break
        return new_ids
