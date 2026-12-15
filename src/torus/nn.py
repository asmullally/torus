"""TORUS v3 Native AI Autodiff Engine, ATG Transformer Modules & Stateful Optimizers.

Runs the exact same model & reverse-mode autodiff graph on:
  - `device="cpu"` : Native compiled `ai_core_atg.tor` (Zen 5 AVX-512 + OpenMP FP32)
  - `device="gpu"` : Native Blackwell SM 120 GPU (`torus_gpu_kernels.cu` via `libcuda.so.1`,
                     hardware TF32 Tensor Cores `mma.sync.m16n8k8` + online FlashAttention)

Includes ATG-native modules:
  - `SplitLatticeLinear` (Y = Z_intb + 2^q K + L with STE backward & hysteresis refresh)
  - `TwoErrorKVCache` (low-rank U V^T + sparse 2^q K compressed KV attention cache)
  - `TorusTransformerLM` (Pre-RMSNorm + RoPE + FlashAttention + SwiGLU language model)
  - `AdamW` (on-device fused optimizer + cosine LR + grad-norm clipping)
  - Appendix A Lemma A.4 F_251 erasure-coded fault-tolerant checkpointing
"""

from __future__ import annotations

import ctypes
import io
import math
from pathlib import Path
from typing import Callable

import numpy as np

from torus._paths import get_programs_dir
from torus.compiler import load_compiled_lib
from torus.gpu import GpuBuffer, TorusGpuBackend, get_gpu

PROGRAMS_DIR = get_programs_dir()
F32P = ctypes.POINTER(ctypes.c_float)
I32P = ctypes.POINTER(ctypes.c_int32)
F64P = ctypes.POINTER(ctypes.c_double)
I64P = ctypes.POINTER(ctypes.c_int64)

_CPU_AI_LIB: ctypes.CDLL | None = None
_STORAGE_LIB: ctypes.CDLL | None = None
_LLM_LIB: ctypes.CDLL | None = None


def _get_cpu_ai_lib() -> ctypes.CDLL:
    global _CPU_AI_LIB
    if _CPU_AI_LIB is None:
        lib, _ = load_compiled_lib(PROGRAMS_DIR / "ai_core_atg.tor")
        lib.ai_gemm_f32.argtypes = [F32P, F32P, F32P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        lib.ai_rmsnorm_fwd.argtypes = [F32P, F32P, F32P, F32P, ctypes.c_int32, ctypes.c_int32, ctypes.c_float]
        lib.ai_rmsnorm_bwd.argtypes = [F32P, F32P, F32P, F32P, F32P, F32P, ctypes.c_int32, ctypes.c_int32]
        lib.ai_rope_apply.argtypes = [F32P, F32P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32]
        lib.ai_swiglu_fwd.argtypes = [F32P, F32P, F32P, ctypes.c_int64]
        lib.ai_swiglu_bwd.argtypes = [F32P, F32P, F32P, F32P, F32P, ctypes.c_int64]
        lib.ai_causal_attn_fwd.argtypes = [F32P, F32P, F32P, F32P, F32P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        lib.ai_causal_attn_bwd.argtypes = [F32P, F32P, F32P, F32P, F32P, F32P, F32P, F32P, F32P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        lib.ai_transpose_bthd_bhtd.argtypes = [F32P, F32P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        lib.ai_embedding_fwd.argtypes = [F32P, I32P, F32P, ctypes.c_int32, ctypes.c_int32]
        lib.ai_embedding_bwd.argtypes = [F32P, I32P, F32P, ctypes.c_int32, ctypes.c_int32]
        lib.ai_cross_entropy_fwd_bwd.argtypes = [F32P, I32P, F32P, ctypes.c_int32, ctypes.c_int32]
        lib.ai_cross_entropy_fwd_bwd.restype = ctypes.c_float
        lib.ai_adamw_step.argtypes = [F32P, F32P, F32P, F32P, ctypes.c_int64, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_float]
        lib.ai_split_lattice_ste_quant.argtypes = [F32P, F32P, F32P, F32P, I32P, I32P, I32P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_float]
        lib.ai_split_lattice_ste_quant.restype = ctypes.c_int32
        lib.ai_sparse_coo_linear_add.argtypes = [F32P, F32P, I32P, I32P, I32P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float]
        _CPU_AI_LIB = lib
    return _CPU_AI_LIB


def _get_storage_lib() -> ctypes.CDLL:
    global _STORAGE_LIB
    if _STORAGE_LIB is None:
        lib, _ = load_compiled_lib(PROGRAMS_DIR / "storage_atg.tor")
        lib.storage_encode_shards_fp.argtypes = [I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, I64P, ctypes.c_int64, I64P]
        lib.storage_repair_directional_fp.argtypes = [I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, F64P, F64P, ctypes.c_int64, I64P, ctypes.c_int64, I64P, I64P, F64P]
        lib.storage_repair_directional_fp.restype = ctypes.c_int32
        _STORAGE_LIB = lib
    return _STORAGE_LIB


def _get_llm_lib() -> ctypes.CDLL:
    global _LLM_LIB
    if _LLM_LIB is None:
        lib, _ = load_compiled_lib(PROGRAMS_DIR / "llm_atg.tor")
        lib.llm_kv_create.argtypes = [F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32]
        lib.llm_kv_create.restype = ctypes.c_void_p
        lib.llm_kv_reconstruct.argtypes = [ctypes.c_void_p, F64P]
        lib.llm_kv_k_nnz.argtypes = [ctypes.c_void_p]
        lib.llm_kv_k_nnz.restype = ctypes.c_int64
        lib.llm_kv_destroy.argtypes = [ctypes.c_void_p]
        _LLM_LIB = lib
    return _LLM_LIB


def _f32p(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_float):
    return arr.ctypes.data_as(F32P)


def _i32p(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_int32):
    return arr.ctypes.data_as(I32P)


def _require_gpu() -> TorusGpuBackend:
    g = get_gpu()
    if g is None:
        raise RuntimeError("No live TORUS GPU backend available")
    return g


# ============================================================================
# 1. Unified CPU/GPU Tensor & Reverse-Mode Autodiff Tape
# ============================================================================

class Tensor:
    """Differentiable FP32 Tensor living on TORUS CPU (`ai_core_atg.tor`) or RTX GPU (`GpuBuffer`)."""

    def __init__(
        self,
        data: np.ndarray | GpuBuffer,
        device: str = "cpu",
        requires_grad: bool = False,
        _children: tuple[Tensor, ...] = (),
        _backward: Callable[[], None] | None = None,
    ) -> None:
        self.device = device
        if device == "gpu":
            if isinstance(data, GpuBuffer):
                self.data: np.ndarray | GpuBuffer = data
            else:
                self.data = _require_gpu().from_numpy(np.ascontiguousarray(data, dtype=np.float32), np.float32)
            self.shape = self.data.shape
        else:
            if isinstance(data, GpuBuffer):
                self.data = data.to_numpy().astype(np.float32, copy=False)
            else:
                self.data = np.ascontiguousarray(data, dtype=np.float32)
            self.shape = self.data.shape
        self.requires_grad = requires_grad
        self.is_leaf = len(_children) == 0
        self.grad: np.ndarray | GpuBuffer | None = None
        self._children = _children
        self._backward = _backward

    @property
    def size(self) -> int:
        return int(np.prod(self.shape)) if self.shape else 1

    def numpy(self) -> np.ndarray:
        if self.device == "gpu":
            assert isinstance(self.data, GpuBuffer)
            return self.data.to_numpy()
        assert isinstance(self.data, np.ndarray)
        return self.data.copy()

    def grad_numpy(self) -> np.ndarray | None:
        if self.grad is None:
            return None
        if self.device == "gpu":
            assert isinstance(self.grad, GpuBuffer)
            return self.grad.to_numpy()
        assert isinstance(self.grad, np.ndarray)
        return self.grad.copy()

    def to(self, device: str) -> Tensor:
        if device == self.device:
            return self
        return Tensor(self.numpy(), device=device, requires_grad=self.requires_grad)

    def zero_grad(self) -> None:
        if self.grad is not None:
            if self.device == "gpu":
                assert isinstance(self.grad, GpuBuffer)
                self.grad.zero_()
            else:
                assert isinstance(self.grad, np.ndarray)
                self.grad.fill(0.0)

    def accum_grad(self, d: np.ndarray | GpuBuffer) -> None:
        if not self.requires_grad:
            return
        if self.device == "gpu":
            g = _require_gpu()
            assert isinstance(d, GpuBuffer)
            if self.grad is None:
                # Zero-copy ownership transfer when d is an owned buffer (halves VRAM & copies!)
                self.grad = d.clone() if isinstance(d, _GpuView) else d
            else:
                assert isinstance(self.grad, GpuBuffer)
                g.add(self.grad, d, self.grad)
        else:
            assert isinstance(d, np.ndarray)
            if self.grad is None:
                self.grad = np.ascontiguousarray(d, dtype=np.float32).copy()
            else:
                assert isinstance(self.grad, np.ndarray)
                self.grad += d

    def reshape(self, *new_shape: int) -> Tensor:
        raw = new_shape[0] if len(new_shape) == 1 and isinstance(new_shape[0], (tuple, list)) else new_shape
        shp_list = [int(s) for s in raw]
        neg_idx = [i for i, s in enumerate(shp_list) if s == -1]
        if len(neg_idx) > 1 or any(s < -1 for s in shp_list):
            raise ValueError(f"Invalid reshape target {tuple(shp_list)} for tensor of shape {self.shape}")
        if neg_idx:
            known = 1
            for s in shp_list:
                if s != -1:
                    known *= s
            if known <= 0 or self.size % known != 0:
                raise ValueError(f"Cannot reshape tensor of size {self.size} into {tuple(shp_list)}")
            shp_list[neg_idx[0]] = self.size // known
        shp = tuple(shp_list)
        if int(np.prod(shp) if shp else 1) != self.size:
            raise ValueError(f"Cannot reshape tensor of shape {self.shape} (size {self.size}) into {shp}")
        in_shape = self.shape
        if self.device == "gpu":
            buf = self.data
            assert isinstance(buf, GpuBuffer)
            out_buf = _GpuView(buf, shp)
        else:
            assert isinstance(self.data, np.ndarray)
            out_buf = self.data.reshape(shp)
        out = Tensor.__new__(Tensor)
        out.device = self.device
        out.data = out_buf
        out.shape = shp
        out.requires_grad = self.requires_grad
        out.is_leaf = False
        out.grad = None
        out._children = (self,) if self.requires_grad else ()

        def _bwd() -> None:
            if out.grad is None or not self.requires_grad:
                return
            if self.device == "gpu":
                assert isinstance(out.grad, GpuBuffer)
                self.accum_grad(_GpuView(out.grad, in_shape))
            else:
                assert isinstance(out.grad, np.ndarray)
                self.accum_grad(out.grad.reshape(in_shape))

        out._backward = _bwd if self.requires_grad else None
        return out

    def backward(self, grad_output: np.ndarray | GpuBuffer | None = None) -> None:
        if grad_output is not None:
            self.grad = grad_output
        elif self.grad is None:
            if self.device == "gpu":
                self.grad = _require_gpu().from_numpy(np.ones(self.shape, dtype=np.float32))
            else:
                self.grad = np.ones(self.shape, dtype=np.float32)

        topo: list[Tensor] = []
        visited: set[int] = set()

        def build(v: Tensor) -> None:
            vid = id(v)
            if vid not in visited:
                visited.add(vid)
                for ch in v._children:
                    build(ch)
                topo.append(v)

        build(self)
        for node in reversed(topo):
            if node._backward is not None:
                node._backward()
            # Immediately break closure reference cycles & release non-leaf activation VRAM!
            node._backward = None
            node._children = ()
            if not node.is_leaf:
                node.grad = None


class _GpuView(GpuBuffer):
    """Non-owning reshaped view over an existing GpuBuffer (zero copy, never frees parent!)."""

    __slots__ = ("_parent",)

    def __init__(self, parent: GpuBuffer, shape: tuple[int, ...]) -> None:
        parent._check_alive()
        self._backend = parent._backend
        self.ptr = parent.ptr
        self.dtype = parent.dtype
        self.shape = tuple(int(s) for s in shape)
        self.nbytes = parent.nbytes
        self._alloc_bytes = parent._alloc_bytes
        self._owns_mem = False
        self._freed = False
        self._parent = parent  # Keep parent alive!

    def _check_alive(self) -> None:
        self._parent._check_alive()


# ============================================================================
# 2. Differentiable Ops (Exact CPU `ai_core_atg.tor` + Blackwell RTX GPU)
# ============================================================================

def add(a: Tensor, b: Tensor) -> Tensor:
    assert a.device == b.device and a.shape == b.shape
    req = a.requires_grad or b.requires_grad
    if a.device == "gpu":
        g = _require_gpu()
        out_d = g.alloc(a.shape, np.float32)
        g.add(a.data, b.data, out_d)  # type: ignore[arg-type]
    else:
        out_d = np.ascontiguousarray(a.data + b.data, dtype=np.float32)  # type: ignore[operator]
    out = Tensor(out_d, device=a.device, requires_grad=req, _children=(a, b) if req else ())

    def _bwd() -> None:
        if out.grad is None:
            return
        if a.requires_grad and b.requires_grad:
            if a.device == "gpu":
                assert isinstance(out.grad, GpuBuffer)
                a.accum_grad(out.grad)
                b.accum_grad(out.grad.clone())
            else:
                a.accum_grad(out.grad)
                b.accum_grad(out.grad)
        elif a.requires_grad:
            a.accum_grad(out.grad)
        elif b.requires_grad:
            b.accum_grad(out.grad)

    out._backward = _bwd if req else None
    return out


def linear(x: Tensor, weight: Tensor, use_tc: bool = True, precision: str = "tf32") -> Tensor:
    """Linear projection Y = X @ W^T. X: (..., K), W: (M, K) -> Y: (..., M)."""
    assert x.device == weight.device
    orig_shape = x.shape
    K = orig_shape[-1]
    M = weight.shape[0]
    assert weight.shape == (M, K), f"Weight shape {weight.shape} != ({M}, {K})"
    B = x.size // K
    out_shape = orig_shape[:-1] + (M,)
    req = x.requires_grad or weight.requires_grad

    if x.device == "gpu":
        g = _require_gpu()
        out_d = g.alloc(out_shape, np.float32)
        g.gemm(x.data, weight.data, out_d, B, K, M, transA=0, transB=1, accum=0, use_tc=use_tc, precision=precision)  # type: ignore[arg-type]
    else:
        lib = _get_cpu_ai_lib()
        out_d = np.empty(out_shape, dtype=np.float32)
        lib.ai_gemm_f32(_f32p(x.data), _f32p(weight.data), _f32p(out_d), B, K, M, 0, 1, 0)  # type: ignore[arg-type]

    out = Tensor(out_d, device=x.device, requires_grad=req, _children=(x, weight) if req else ())

    def _bwd() -> None:
        if out.grad is None:
            return
        if x.device == "gpu":
            g = _require_gpu()
            if x.requires_grad:
                if x.grad is None:
                    x.grad = g.alloc(x.shape, np.float32, zero=True)
                g.gemm(out.grad, weight.data, x.grad, B, M, K, transA=0, transB=0, accum=1, use_tc=use_tc, precision=precision)  # type: ignore[arg-type]
            if weight.requires_grad:
                if weight.grad is None:
                    weight.grad = g.alloc(weight.shape, np.float32, zero=True)
                g.gemm(out.grad, x.data, weight.grad, M, B, K, transA=1, transB=0, accum=1, use_tc=use_tc, precision=precision)  # type: ignore[arg-type]
        else:
            lib = _get_cpu_ai_lib()
            if x.requires_grad:
                if x.grad is None:
                    x.grad = np.zeros(x.shape, dtype=np.float32)
                lib.ai_gemm_f32(_f32p(out.grad), _f32p(weight.data), _f32p(x.grad), B, M, K, 0, 0, 1)  # type: ignore[arg-type]
            if weight.requires_grad:
                if weight.grad is None:
                    weight.grad = np.zeros(weight.shape, dtype=np.float32)
                lib.ai_gemm_f32(_f32p(out.grad), _f32p(x.data), _f32p(weight.grad), M, B, K, 1, 0, 1)  # type: ignore[arg-type]

    out._backward = _bwd if req else None
    return out


def rmsnorm(x: Tensor, gamma: Tensor, eps: float = 1e-6) -> Tensor:
    assert x.device == gamma.device
    D = x.shape[-1]
    rows = x.size // D
    req = x.requires_grad or gamma.requires_grad

    if x.device == "gpu":
        g = _require_gpu()
        out_d = g.alloc(x.shape, np.float32)
        inv_rms = g.alloc((rows,), np.float32)
        g.rmsnorm_fwd(x.data, gamma.data, out_d, inv_rms, rows, D, eps)  # type: ignore[arg-type]
    else:
        lib = _get_cpu_ai_lib()
        out_d = np.empty(x.shape, dtype=np.float32)
        inv_rms = np.empty((rows,), dtype=np.float32)
        lib.ai_rmsnorm_fwd(_f32p(x.data), _f32p(gamma.data), _f32p(out_d), _f32p(inv_rms), rows, D, eps)  # type: ignore[arg-type]

    out = Tensor(out_d, device=x.device, requires_grad=req, _children=(x, gamma) if req else ())

    def _bwd() -> None:
        if out.grad is None:
            return
        if x.device == "gpu":
            g = _require_gpu()
            dx_tmp = g.alloc(x.shape, np.float32)
            dg_tmp = gamma.grad if gamma.grad is not None else g.alloc(gamma.shape, np.float32, zero=True)
            g.rmsnorm_bwd(out.grad, x.data, gamma.data, inv_rms, dx_tmp, dg_tmp, rows, D)  # type: ignore[arg-type]
            if x.requires_grad:
                x.accum_grad(dx_tmp)
            if gamma.requires_grad:
                gamma.grad = dg_tmp
        else:
            lib = _get_cpu_ai_lib()
            dx_tmp = np.empty(x.shape, dtype=np.float32)
            if gamma.requires_grad:
                if gamma.grad is None:
                    gamma.grad = np.zeros(gamma.shape, dtype=np.float32)
                dg_buf = gamma.grad
            else:
                dg_buf = np.zeros(gamma.shape, dtype=np.float32)
            lib.ai_rmsnorm_bwd(_f32p(out.grad), _f32p(x.data), _f32p(gamma.data), _f32p(inv_rms), _f32p(dx_tmp), _f32p(dg_buf), rows, D)  # type: ignore[arg-type]
            if x.requires_grad:
                x.accum_grad(dx_tmp)

    out._backward = _bwd if req else None
    return out


def rope(x: Tensor, base: float = 10000.0) -> Tensor:
    """Rotary Positional Embedding on (B, H, T, Dh) or (BH, T, Dh)."""
    Dh = x.shape[-1]
    T = x.shape[-2]
    BH = x.size // (T * Dh)
    req = x.requires_grad

    if x.device == "gpu":
        g = _require_gpu()
        out_d = g.alloc(x.shape, np.float32)
        g.rope_apply(x.data, out_d, BH, T, Dh, base, inverse=False)  # type: ignore[arg-type]
    else:
        lib = _get_cpu_ai_lib()
        out_d = np.empty(x.shape, dtype=np.float32)
        lib.ai_rope_apply(_f32p(x.data), _f32p(out_d), BH, T, Dh, base, 0)  # type: ignore[arg-type]

    out = Tensor(out_d, device=x.device, requires_grad=req, _children=(x,) if req else ())

    def _bwd() -> None:
        if out.grad is None or not x.requires_grad:
            return
        if x.device == "gpu":
            g = _require_gpu()
            dx_tmp = g.alloc(x.shape, np.float32)
            g.rope_apply(out.grad, dx_tmp, BH, T, Dh, base, inverse=True)  # type: ignore[arg-type]
            x.accum_grad(dx_tmp)
        else:
            lib = _get_cpu_ai_lib()
            dx_tmp = np.empty(x.shape, dtype=np.float32)
            lib.ai_rope_apply(_f32p(out.grad), _f32p(dx_tmp), BH, T, Dh, base, 1)  # type: ignore[arg-type]
            x.accum_grad(dx_tmp)

    out._backward = _bwd if req else None
    return out


def swiglu(gate: Tensor, up: Tensor) -> Tensor:
    assert gate.device == up.device and gate.shape == up.shape
    N = gate.size
    req = gate.requires_grad or up.requires_grad

    if gate.device == "gpu":
        g = _require_gpu()
        out_d = g.alloc(gate.shape, np.float32)
        g.swiglu_fwd(gate.data, up.data, out_d, N)  # type: ignore[arg-type]
    else:
        lib = _get_cpu_ai_lib()
        out_d = np.empty(gate.shape, dtype=np.float32)
        lib.ai_swiglu_fwd(_f32p(gate.data), _f32p(up.data), _f32p(out_d), N)  # type: ignore[arg-type]

    out = Tensor(out_d, device=gate.device, requires_grad=req, _children=(gate, up) if req else ())

    def _bwd() -> None:
        if out.grad is None:
            return
        if gate.device == "gpu":
            g = _require_gpu()
            dg = g.alloc(gate.shape, np.float32)
            du = g.alloc(up.shape, np.float32)
            g.swiglu_bwd(out.grad, gate.data, up.data, dg, du, N)  # type: ignore[arg-type]
            if gate.requires_grad:
                gate.accum_grad(dg)
            if up.requires_grad:
                up.accum_grad(du)
        else:
            lib = _get_cpu_ai_lib()
            dg = np.empty(gate.shape, dtype=np.float32)
            du = np.empty(up.shape, dtype=np.float32)
            lib.ai_swiglu_bwd(_f32p(out.grad), _f32p(gate.data), _f32p(up.data), _f32p(dg), _f32p(du), N)  # type: ignore[arg-type]
            if gate.requires_grad:
                gate.accum_grad(dg)
            if up.requires_grad:
                up.accum_grad(du)

    out._backward = _bwd if req else None
    return out


def transpose_bthd_bhtd(x: Tensor, inverse: bool = False) -> Tensor:
    if not inverse:
        B, T, H, Dh = x.shape
        out_shape = (B, H, T, Dh)
    else:
        B, H, T, Dh = x.shape
        out_shape = (B, T, H, Dh)
    req = x.requires_grad

    if x.device == "gpu":
        g = _require_gpu()
        out_d = g.alloc(out_shape, np.float32)
        g.transpose_bthd_bhtd(x.data, out_d, B, T, H, Dh, inverse=inverse)  # type: ignore[arg-type]
    else:
        lib = _get_cpu_ai_lib()
        out_d = np.empty(out_shape, dtype=np.float32)
        lib.ai_transpose_bthd_bhtd(_f32p(x.data), _f32p(out_d), B, T, H, Dh, 1 if inverse else 0)  # type: ignore[arg-type]

    out = Tensor(out_d, device=x.device, requires_grad=req, _children=(x,) if req else ())

    def _bwd() -> None:
        if out.grad is None or not x.requires_grad:
            return
        if x.device == "gpu":
            g = _require_gpu()
            dx = g.alloc(x.shape, np.float32)
            g.transpose_bthd_bhtd(out.grad, dx, B, T, H, Dh, inverse=not inverse)  # type: ignore[arg-type]
            x.accum_grad(dx)
        else:
            lib = _get_cpu_ai_lib()
            dx = np.empty(x.shape, dtype=np.float32)
            lib.ai_transpose_bthd_bhtd(_f32p(out.grad), _f32p(dx), B, T, H, Dh, 0 if inverse else 1)  # type: ignore[arg-type]
            x.accum_grad(dx)

    out._backward = _bwd if req else None
    return out


def causal_attention(q: Tensor, k: Tensor, v: Tensor, precision: str = "tf32") -> Tensor:
    """Online-Softmax Causal FlashAttention on Q, K, V: (B, H, T, Dh)."""
    assert q.device == k.device == v.device and q.shape == k.shape == v.shape
    B, H, T, Dh = q.shape
    BH = B * H
    req = q.requires_grad or k.requires_grad or v.requires_grad

    if q.device == "gpu":
        g = _require_gpu()
        out_d = g.alloc(q.shape, np.float32)
        lse = g.alloc((BH, T), np.float32)
        g.causal_attn_fwd(q.data, k.data, v.data, out_d, lse, BH, T, Dh, precision=precision)  # type: ignore[arg-type]
    else:
        lib = _get_cpu_ai_lib()
        out_d = np.empty(q.shape, dtype=np.float32)
        lse = np.empty((BH, T), dtype=np.float32)
        lib.ai_causal_attn_fwd(_f32p(q.data), _f32p(k.data), _f32p(v.data), _f32p(out_d), _f32p(lse), BH, T, Dh)  # type: ignore[arg-type]

    out = Tensor(out_d, device=q.device, requires_grad=req, _children=(q, k, v) if req else ())

    def _bwd() -> None:
        if out.grad is None:
            return
        if q.device == "gpu":
            g = _require_gpu()
            dq = g.alloc(q.shape, np.float32)
            dk = g.alloc(k.shape, np.float32, zero=True)
            dv = g.alloc(v.shape, np.float32, zero=True)
            g.causal_attn_bwd(out.grad, q.data, k.data, v.data, out.data, lse, dq, dk, dv, BH, T, Dh, precision=precision)  # type: ignore[arg-type]
            if q.requires_grad:
                q.accum_grad(dq)
            if k.requires_grad:
                k.accum_grad(dk)
            if v.requires_grad:
                v.accum_grad(dv)
        else:
            lib = _get_cpu_ai_lib()
            dq = np.empty(q.shape, dtype=np.float32)
            dk = np.zeros(k.shape, dtype=np.float32)
            dv = np.zeros(v.shape, dtype=np.float32)
            lib.ai_causal_attn_bwd(
                _f32p(out.grad), _f32p(q.data), _f32p(k.data), _f32p(v.data), _f32p(out.data),
                _f32p(lse), _f32p(dq), _f32p(dk), _f32p(dv), BH, T, Dh
            )  # type: ignore[arg-type]
            if q.requires_grad:
                q.accum_grad(dq)
            if k.requires_grad:
                k.accum_grad(dk)
            if v.requires_grad:
                v.accum_grad(dv)

    out._backward = _bwd if req else None
    return out


def embedding(weight: Tensor, token_ids: np.ndarray) -> Tensor:
    ids = np.ascontiguousarray(token_ids, dtype=np.int32)
    orig_shape = ids.shape
    N = int(ids.size)
    D = weight.shape[1]
    out_shape = orig_shape + (D,)
    req = weight.requires_grad

    if weight.device == "gpu":
        g = _require_gpu()
        ids_d = g.from_numpy(ids, np.int32)
        out_d = g.alloc(out_shape, np.float32)
        g.embedding_fwd(weight.data, ids_d, out_d, N, D)  # type: ignore[arg-type]
    else:
        lib = _get_cpu_ai_lib()
        ids_d = ids
        out_d = np.empty(out_shape, dtype=np.float32)
        lib.ai_embedding_fwd(_f32p(weight.data), _i32p(ids), _f32p(out_d), N, D)  # type: ignore[arg-type]

    out = Tensor(out_d, device=weight.device, requires_grad=req, _children=(weight,) if req else ())

    def _bwd() -> None:
        if out.grad is None or not weight.requires_grad:
            return
        if weight.device == "gpu":
            g = _require_gpu()
            if weight.grad is None:
                weight.grad = g.alloc(weight.shape, np.float32, zero=True)
            g.embedding_bwd(out.grad, ids_d, weight.grad, N, D)  # type: ignore[arg-type]
        else:
            lib = _get_cpu_ai_lib()
            if weight.grad is None:
                weight.grad = np.zeros(weight.shape, dtype=np.float32)
            lib.ai_embedding_bwd(_f32p(out.grad), _i32p(ids), _f32p(weight.grad), N, D)  # type: ignore[arg-type]

    out._backward = _bwd if req else None
    return out


def cross_entropy_loss(
    logits: Tensor, targets: np.ndarray, token_weights: np.ndarray | None = None
) -> tuple[float, Tensor]:
    """Fused numerically stable Cross-Entropy loss + exact dLogits (optional per-token weights)."""
    tgts = np.ascontiguousarray(targets, dtype=np.int32).reshape(-1)
    V = logits.shape[-1]
    N = logits.size // V
    if tgts.size != N:
        raise ValueError(f"targets size {tgts.size} != logits batch*seq {N}")
    if N == 0 or V <= 0:
        raise ValueError(f"cross_entropy_loss requires non-empty logits, got shape {logits.shape}")
    if int(np.min(tgts)) < 0 or int(np.max(tgts)) >= V:
        raise ValueError(f"target token IDs out of bounds for vocab size {V}")

    if logits.device == "gpu":
        g = _require_gpu()
        tgts_d = g.from_numpy(tgts, np.int32)
        loss_tok = g.alloc((N,), np.float32)
        dlogits = g.alloc(logits.shape, np.float32)
        loss_val = g.cross_entropy_fwd_bwd(logits.data, tgts_d, loss_tok, dlogits, N, V)  # type: ignore[arg-type]
        if token_weights is not None:
            w_flat = np.ascontiguousarray(token_weights, dtype=np.float32).reshape(N)
            w_sum = float(np.sum(w_flat))
            if w_sum > 0.0:
                w_norm = (w_flat * (float(N) / w_sum)).astype(np.float32, copy=False)
                w_d = g.from_numpy(w_norm, np.float32)
                g.scale_rows(dlogits, w_d, N, V)
                lt_np = loss_tok.to_numpy()
                loss_val = float(np.dot(lt_np.astype(np.float64), w_flat.astype(np.float64)) / w_sum)
            else:
                dlogits.zero_()
                loss_val = 0.0
    else:
        lib = _get_cpu_ai_lib()
        dlogits = np.empty(logits.shape, dtype=np.float32)
        loss_val = float(lib.ai_cross_entropy_fwd_bwd(_f32p(logits.data), _i32p(tgts), _f32p(dlogits), N, V))  # type: ignore[arg-type]
        if token_weights is not None:
            w_flat = np.ascontiguousarray(token_weights, dtype=np.float32).reshape(N)
            w_sum = float(np.sum(w_flat))
            if w_sum > 0.0:
                # Compute exact per-token weighted CE matching GPU semantics
                lg_2d = logits.data.reshape(N, V).astype(np.float64)  # type: ignore[union-attr]
                mx = np.max(lg_2d, axis=1, keepdims=True)
                lse = np.log(np.sum(np.exp(lg_2d - mx), axis=1)) + mx[:, 0]
                per_tok = lse - lg_2d[np.arange(N), tgts]
                loss_val = float(np.dot(per_tok, w_flat.astype(np.float64)) / w_sum)
                w_norm = (w_flat * (float(N) / w_sum)).reshape(logits.shape[:-1] + (1,))
                dlogits *= w_norm
            else:
                dlogits.fill(0.0)
                loss_val = 0.0

    loss_tensor = Tensor(np.array([loss_val], dtype=np.float32), device="cpu", requires_grad=logits.requires_grad, _children=(logits,) if logits.requires_grad else ())

    def _bwd() -> None:
        if logits.requires_grad:
            logits.accum_grad(dlogits)

    loss_tensor._backward = _bwd if logits.requires_grad else None
    return loss_val, loss_tensor


# ============================================================================
# 3. Composable Transformer & ATG-Native Modules
# ============================================================================

class Module:
    def all_parameters(self) -> list[Tensor]:
        """Return all leaf parameter Tensors regardless of `requires_grad`."""
        params: list[Tensor] = []
        seen: set[int] = set()
        for v in self.__dict__.values():
            if isinstance(v, Tensor) and id(v) not in seen:
                seen.add(id(v))
                params.append(v)
            elif isinstance(v, Module):
                for p in v.all_parameters():
                    if id(p) not in seen:
                        seen.add(id(p))
                        params.append(p)
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, Module):
                        for p in item.all_parameters():
                            if id(p) not in seen:
                                seen.add(id(p))
                                params.append(p)
        return params

    def parameters(self) -> list[Tensor]:
        return [p for p in self.all_parameters() if p.requires_grad]

    def zero_grad(self) -> None:
        for p in self.all_parameters():
            p.zero_grad()


class Linear(Module):
    def __init__(
        self, in_features: int, out_features: int, device: str = "cpu",
        use_tc: bool = True, precision: str = "tf32",
        rng: np.random.Generator | None = None, init_scale: float | None = None
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.use_tc = use_tc
        self.precision = precision
        r = rng if rng is not None else np.random.default_rng(42)
        std = init_scale if init_scale is not None else (1.0 / math.sqrt(float(in_features)))
        w = r.normal(0.0, std, size=(out_features, in_features)).astype(np.float32)
        self.weight = Tensor(w, device=device, requires_grad=True)

    def __call__(self, x: Tensor) -> Tensor:
        return linear(x, self.weight, use_tc=self.use_tc, precision=self.precision)


class SplitLatticeLinear(Module):
    """ATG-Native Split-Lattice INT4/INT3 Linear Layer (Y = Z_intb + 2^q K + L).

    Maintains FP32 master weights for smooth AdamW optimization while executing forward
    passes through the exact Split-Lattice INT-b + sparse 2^q K representation with
    Straight-Through Estimator (STE) gradients and configurable lattice hysteresis refresh!
    """

    @staticmethod
    def recommended_deadzone(bits: int) -> float:
        """Recommended sparse outlier deadzone calibrated via Stage 2/3 ablations."""
        return 0.45 if bits <= 2 else 0.65

    def __init__(
        self, in_features: int, out_features: int, bits: int = 4, deadzone: float = 0.55,
        refresh_every: int = 1, device: str = "cpu", use_tc: bool = True, precision: str = "tf32",
        rng: np.random.Generator | None = None, init_scale: float | None = None
    ) -> None:
        if in_features <= 0 or out_features <= 0:
            raise ValueError(f"in_features and out_features must be > 0, got ({in_features}, {out_features})")
        if bits < 2:
            raise ValueError(f"SplitLatticeLinear requires bits >= 2, got {bits}")
        if deadzone < 0.0:
            raise ValueError(f"deadzone must be >= 0.0, got {deadzone}")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.deadzone = deadzone
        self.refresh_every = max(1, refresh_every)
        self.device = device
        self.use_tc = use_tc
        self.precision = precision
        self._step = 0
        self._lattice_initialized = False
        self._nnz_synced = False
        self.last_k_nnz = 0
        self.last_q_phys = 1.0

        r = rng if rng is not None else np.random.default_rng(42)
        std = init_scale if init_scale is not None else (1.0 / math.sqrt(float(in_features)))
        w = r.normal(0.0, std, size=(out_features, in_features)).astype(np.float32)
        self.weight = Tensor(w, device=device, requires_grad=True)

        # Preallocate split-lattice scratch buffers
        max_k = max(64, (out_features * in_features) // 8)
        self._max_k = max_k
        if device == "gpu":
            g = _require_gpu()
            self._w_eff = g.alloc((out_features, in_features), np.float32)
            self._z_q = g.alloc((out_features, in_features), np.float32)
            self._scales = g.alloc((out_features,), np.float32)
            self._kr = g.alloc((max_k,), np.int32)
            self._kc = g.alloc((max_k,), np.int32)
            self._kv = g.alloc((max_k,), np.int32)
        else:
            self._w_eff = np.empty((out_features, in_features), dtype=np.float32)
            self._z_q = np.empty((out_features, in_features), dtype=np.float32)
            self._scales = np.empty((out_features,), dtype=np.float32)
            self._kr = np.empty((max_k,), dtype=np.int32)
            self._kc = np.empty((max_k,), dtype=np.int32)
            self._kv = np.empty((max_k,), dtype=np.int32)

    def _compute_q_phys(self) -> float:
        total = self.weight.size
        if self.device == "gpu":
            # Read 4 evenly distributed 1024-float chunks (16 KB total, ~10 us over PCIe) for uniform MAD!
            g = _require_gpu()
            base_ptr = self.weight.data.ptr.value  # type: ignore[union-attr]
            if total <= 4096:
                samp = np.empty((total,), dtype=np.float32)
                rc = g.cu.cuMemcpyDtoH_v2(
                    ctypes.c_void_p(samp.ctypes.data), ctypes.c_uint64(base_ptr), ctypes.c_size_t(total * 4)
                )
                if rc != 0:
                    raise RuntimeError(f"cuMemcpyDtoH_v2 failed in _compute_q_phys: {g._err_str(rc)}")
            else:
                chunk = 1024
                samp = np.empty((4 * chunk,), dtype=np.float32)
                offsets = (0, (total - chunk) // 3, (2 * (total - chunk)) // 3, total - chunk)
                for idx_c, off in enumerate(offsets):
                    dst = samp[idx_c * chunk : (idx_c + 1) * chunk]
                    rc = g.cu.cuMemcpyDtoH_v2(
                        ctypes.c_void_p(dst.ctypes.data),
                        ctypes.c_uint64(base_ptr + off * 4),
                        ctypes.c_size_t(chunk * 4),
                    )
                    if rc != 0:
                        raise RuntimeError(f"cuMemcpyDtoH_v2 failed in _compute_q_phys: {g._err_str(rc)}")
            med = float(np.median(np.abs(samp)))
        else:
            w_np = self.weight.numpy().reshape(-1)
            if w_np.size <= 4096:
                samp = w_np
            else:
                stride = max(1, w_np.size // 4096)
                samp = w_np[::stride][:4096]
            med = float(np.median(np.abs(samp)))
        sigma = max(1.4826 * med, 1e-6)
        # Centered round(log2) avoids 2x power-of-2 cliffs -> consistently extracts ~1-3% heavy-tail weights into 2^q K!
        q_exp = int(round(math.log2(sigma * 4.2)))
        return math.ldexp(1.0, q_exp)

    def refresh_lattice(self, recompute_q: bool = True, sync_nnz: bool = True) -> int:
        if recompute_q or not self._lattice_initialized:
            self.last_q_phys = self._compute_q_phys()
        q_phys = self.last_q_phys
        if self.device == "gpu":
            g = _require_gpu()
            nnz = g.split_lattice_quant(
                self.weight.data, self._w_eff, self._z_q, self._scales,  # type: ignore[arg-type]
                self._kr, self._kc, self._kv,  # type: ignore[arg-type]
                self.out_features, self.in_features, q_phys, self.bits, self.deadzone,
                sync_nnz=sync_nnz,
            )
            self._lattice_initialized = True
            if nnz >= 0:
                self.last_k_nnz = nnz
                self._nnz_synced = True
            else:
                self._nnz_synced = False
        else:
            lib = _get_cpu_ai_lib()
            nnz = int(lib.ai_split_lattice_ste_quant(
                _f32p(self.weight.data), _f32p(self._w_eff), _f32p(self._z_q), _f32p(self._scales),  # type: ignore[arg-type]
                _i32p(self._kr), _i32p(self._kc), _i32p(self._kv),  # type: ignore[arg-type]
                self._max_k, self.out_features, self.in_features, q_phys, self.bits, self.deadzone
            ))
            self._lattice_initialized = True
            self.last_k_nnz = nnz
            self._nnz_synced = True
        return self.last_k_nnz

    def __call__(self, x: Tensor) -> Tensor:
        req = x.requires_grad or self.weight.requires_grad
        if not self._lattice_initialized:
            self.refresh_lattice(recompute_q=True, sync_nnz=True)
        elif req and (self._step % self.refresh_every == 0):
            # Recompute coarse power-of-2 scale 2^q & sync nnz every 16 steps -> zero pipeline stalls on 15/16 steps!
            do_sync = (self._step % 16 == 0)
            self.refresh_lattice(recompute_q=do_sync, sync_nnz=do_sync)
        if req:
            self._step += 1

        orig_shape = x.shape
        K = self.in_features
        M = self.out_features
        B = x.size // K
        out_shape = orig_shape[:-1] + (M,)

        if self.device == "gpu":
            g = _require_gpu()
            out_d = g.alloc(out_shape, np.float32)
            g.gemm(x.data, self._w_eff, out_d, B, K, M, transA=0, transB=1, accum=0, use_tc=self.use_tc, precision=self.precision)  # type: ignore[arg-type]
        else:
            lib = _get_cpu_ai_lib()
            out_d = np.empty(out_shape, dtype=np.float32)
            lib.ai_gemm_f32(_f32p(x.data), _f32p(self._w_eff), _f32p(out_d), B, K, M, 0, 1, 0)  # type: ignore[arg-type]

        out = Tensor(out_d, device=self.device, requires_grad=req, _children=(x, self.weight) if req else ())

        def _bwd() -> None:
            if out.grad is None:
                return
            # STE backward: dx uses W_eff, dW accumulates straight-through into FP32 master weights!
            if self.device == "gpu":
                g = _require_gpu()
                if x.requires_grad:
                    if x.grad is None:
                        x.grad = g.alloc(x.shape, np.float32, zero=True)
                    g.gemm(out.grad, self._w_eff, x.grad, B, M, K, transA=0, transB=0, accum=1, use_tc=self.use_tc, precision=self.precision)  # type: ignore[arg-type]
                if self.weight.requires_grad:
                    if self.weight.grad is None:
                        self.weight.grad = g.alloc(self.weight.shape, np.float32, zero=True)
                    g.gemm(out.grad, x.data, self.weight.grad, M, B, K, transA=1, transB=0, accum=1, use_tc=self.use_tc, precision=self.precision)  # type: ignore[arg-type]
            else:
                lib = _get_cpu_ai_lib()
                if x.requires_grad:
                    if x.grad is None:
                        x.grad = np.zeros(x.shape, dtype=np.float32)
                    lib.ai_gemm_f32(_f32p(out.grad), _f32p(self._w_eff), _f32p(x.grad), B, M, K, 0, 0, 1)  # type: ignore[arg-type]
                if self.weight.requires_grad:
                    if self.weight.grad is None:
                        self.weight.grad = np.zeros(self.weight.shape, dtype=np.float32)
                    lib.ai_gemm_f32(_f32p(out.grad), _f32p(x.data), _f32p(self.weight.grad), M, B, K, 1, 0, 1)  # type: ignore[arg-type]

        out._backward = _bwd if req else None
        return out

    def forward_sparse_inference(self, x: Tensor) -> Tensor:
        """Pure inference path: dense Z_q_scaled GEMM + sparse COO 2^q K outlier add."""
        if not self._lattice_initialized or not self._nnz_synced:
            self.refresh_lattice(recompute_q=True, sync_nnz=True)
        orig_shape = x.shape
        K = self.in_features
        M = self.out_features
        B = x.size // K
        out_shape = orig_shape[:-1] + (M,)
        if self.device == "gpu":
            g = _require_gpu()
            out_d = g.alloc(out_shape, np.float32)
            g.gemm(x.data, self._z_q, out_d, B, K, M, transA=0, transB=1, accum=0, use_tc=self.use_tc, precision=self.precision)  # type: ignore[arg-type]
            g.sparse_coo_linear_add(x.data, out_d, self._kr, self._kc, self._kv, self.last_k_nnz, B, M, K, self.last_q_phys)  # type: ignore[arg-type]
            return Tensor(out_d, device="gpu", requires_grad=False)
        lib = _get_cpu_ai_lib()
        out_d = np.empty(out_shape, dtype=np.float32)
        lib.ai_gemm_f32(_f32p(x.data), _f32p(self._z_q), _f32p(out_d), B, K, M, 0, 1, 0)  # type: ignore[arg-type]
        lib.ai_sparse_coo_linear_add(_f32p(x.data), _f32p(out_d), _i32p(self._kr), _i32p(self._kc), _i32p(self._kv), self.last_k_nnz, B, M, K, self.last_q_phys)  # type: ignore[arg-type]
        return Tensor(out_d, device="cpu", requires_grad=False)


class RMSNorm(Module):
    def __init__(self, dim: int, eps: float = 1e-6, device: str = "cpu") -> None:
        self.dim = dim
        self.eps = eps
        self.device = device
        self.weight = Tensor(np.ones((dim,), dtype=np.float32), device=device, requires_grad=True)

    def __call__(self, x: Tensor) -> Tensor:
        return rmsnorm(x, self.weight, self.eps)


class TwoErrorKVCache:
    """ATG-Native Compressed KV-Cache (Y = U V^T + 2^q K + L) via `llm_atg.tor`.

    Compresses long-context (T, D) Key/Value histories while absorbing attention-sink
    outlier spikes into the sparse integer lattice 2^q K!
    """

    def __init__(self, rank: int = 16, factor_bits: int = 8, deadzone: float = 0.85) -> None:
        if rank < 0:
            raise ValueError(f"TwoErrorKVCache rank must be >= 0, got {rank}")
        if factor_bits < 2:
            raise ValueError(f"TwoErrorKVCache factor_bits must be >= 2, got {factor_bits}")
        if deadzone < 0.0:
            raise ValueError(f"TwoErrorKVCache deadzone must be >= 0.0, got {deadzone}")
        self.rank = rank
        self.factor_bits = factor_bits
        self.deadzone = deadzone
        self._lib = _get_llm_lib()

    def compress_and_reconstruct(self, kv_txd: np.ndarray) -> tuple[np.ndarray, int, float]:
        arr = np.ascontiguousarray(kv_txd, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"TwoErrorKVCache expects 2D (T, D) array, got shape {arr.shape}")
        seq_len, d = arr.shape
        if seq_len == 0 or d == 0:
            return np.zeros((seq_len, d), dtype=np.float32), 0, 0.0
        max_abs = float(np.max(np.abs(arr)))
        if max_abs <= 1e-15:
            return np.zeros((seq_len, d), dtype=np.float32), 0, 0.0
        r = min(self.rank, seq_len, d)
        # Compute robust scale so 2^q K captures true heavy-tail attention-sink outliers (~0.5-2% nnz)!
        med = float(np.median(np.abs(arr)))
        sigma = max(1.4826 * med, max_abs * 1e-3, 1e-6)
        q_exp = int(round(math.log2(sigma * 4.5)))
        op = self._lib.llm_kv_create(arr.ctypes.data_as(F64P), seq_len, d, r, self.factor_bits, q_exp, self.deadzone, 5)
        if not op:
            raise RuntimeError("llm_kv_create failed to allocate TwoErrorKVCache operator")
        try:
            nnz = int(self._lib.llm_kv_k_nnz(op))
            out = np.empty((seq_len, d), dtype=np.float64)
            self._lib.llm_kv_reconstruct(op, out.ctypes.data_as(F64P))
            eff_bpw = ((seq_len + d) * r * self.factor_bits + nnz * 32.0) / float(seq_len * d)
            return out.astype(np.float32), nnz, eff_bpw
        finally:
            self._lib.llm_kv_destroy(op)


class CausalBlockKVCompressor:
    """Strictly Causal Block-Wise KV-Cache Evaluator (zero future-token subspace leakage).

    Splits a `(T, D)` K/V sequence into blocks of size `block_size`. Each completed block
    `[b*B, (b+1)*B)` is compressed independently via `TwoErrorKVCache` using ONLY tokens inside
    that completed past block, while the currently active query block `[q*B, (q+1)*B)` attends
    causally to exact uncompressed local keys/values and compressed strictly-past blocks `0..q*B`.
    This matches streaming inference with a `block_size`-token local active buffer bit-for-bit!
    """

    def __init__(
        self,
        kvc: TwoErrorKVCache,
        block_size: int = 128,
        post_rope: bool = True,
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {block_size}")
        self.kvc = kvc
        self.block_size = block_size
        self.post_rope = post_rope
        self.past_bpws: list[float] = []
        self.total_bpws: list[float] = []
        self.nnz_counts: list[int] = []

    def reset_stats(self) -> None:
        self.past_bpws.clear()
        self.total_bpws.clear()
        self.nnz_counts.clear()

    def summary(self) -> dict[str, float]:
        past_bpw = float(np.mean(self.past_bpws)) if self.past_bpws else 32.0
        total_bpw = float(np.mean(self.total_bpws)) if self.total_bpws else 32.0
        return {
            "past_bpw": round(past_bpw, 3),
            "past_comp_x": round(32.0 / max(1e-6, past_bpw), 2),
            "total_bpw": round(total_bpw, 3),
            "total_comp_x": round(32.0 / max(1e-6, total_bpw), 2),
            "avg_k_nnz_per_block": round(float(np.mean(self.nnz_counts)) if self.nnz_counts else 0.0, 1),
        }

    def compress_past_blocks_txd(self, kv_txd: np.ndarray) -> np.ndarray:
        """Compress every completed past block `[b*B, (b+1)*B)` with `(b+1)*B < T`."""
        T, D = kv_txd.shape
        out = kv_txd.astype(np.float32, copy=True)
        B = self.block_size
        n_past = max(0, (T - 1) // B)
        if n_past == 0:
            self.total_bpws.append(32.0)
            return out
        blk_bpws: list[float] = []
        for bi in range(n_past):
            s0 = bi * B
            s1 = (bi + 1) * B
            rec, nnz, bpw = self.kvc.compress_and_reconstruct(kv_txd[s0:s1])
            out[s0:s1] = rec
            blk_bpws.append(bpw)
            self.past_bpws.append(bpw)
            self.nnz_counts.append(nnz)
        past_tokens = n_past * B
        local_tokens = T - past_tokens
        avg_past = float(np.mean(blk_bpws))
        tot_bpw = (past_tokens * avg_past + local_tokens * 32.0) / float(T)
        self.total_bpws.append(tot_bpw)
        return out

    def attend_causal(
        self,
        q_bhtd: np.ndarray,
        k_raw_bhtd: np.ndarray,
        v_raw_bhtd: np.ndarray,
        k_comp_bhtd: np.ndarray,
        v_comp_bhtd: np.ndarray,
    ) -> np.ndarray:
        """Strictly causal block attention: past blocks use compressed K/V, active block uses exact K/V."""
        B_sz, H, T, Dh = q_bhtd.shape
        blk = self.block_size
        inv_sqrt_d = 1.0 / math.sqrt(float(Dh))
        out = np.empty((B_sz, H, T, Dh), dtype=np.float32)
        for bi in range(B_sz):
            for q0 in range(0, T, blk):
                q1 = min(q0 + blk, T)
                Lq = q1 - q0
                Q_blk = q_bhtd[bi, :, q0:q1, :]  # (H, Lq, Dh)
                if q0 > 0:
                    K_all = np.concatenate([k_comp_bhtd[bi, :, :q0, :], k_raw_bhtd[bi, :, q0:q1, :]], axis=1)
                    V_all = np.concatenate([v_comp_bhtd[bi, :, :q0, :], v_raw_bhtd[bi, :, q0:q1, :]], axis=1)
                else:
                    K_all = k_raw_bhtd[bi, :, :q1, :]
                    V_all = v_raw_bhtd[bi, :, :q1, :]
                scores = np.einsum("hqd,hkd->hqk", Q_blk, K_all, optimize=True) * inv_sqrt_d
                # Strictly causal mask inside the current local block [q0, q1)
                tri = np.triu(np.ones((Lq, Lq), dtype=bool), k=1)
                scores[:, :, q0:q1][:, tri] = -1e30
                mx = np.max(scores, axis=-1, keepdims=True)
                ex = np.exp(scores - mx)
                probs = ex / np.sum(ex, axis=-1, keepdims=True)
                out[bi, :, q0:q1, :] = np.einsum("hqk,hkd->hqd", probs, V_all, optimize=True).astype(np.float32)
        return out


class CausalSelfAttention(Module):
    def __init__(
        self, dim: int, n_heads: int, split_lattice: bool = False, bits: int = 4,
        deadzone: float = 0.55, refresh_every: int = 4, qk_norm: bool = False,
        device: str = "cpu", use_tc: bool = True, precision: str = "tf32",
        rng: np.random.Generator | None = None
    ) -> None:
        if dim <= 0 or n_heads <= 0 or dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be positive and divisible by n_heads ({n_heads})")
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qk_norm = qk_norm
        self.device = device
        self.use_tc = use_tc
        self.precision = precision
        r = rng if rng is not None else np.random.default_rng(101)
        lin_cls = (
            (lambda i, o: SplitLatticeLinear(
                i, o, bits=bits, deadzone=deadzone, refresh_every=refresh_every,
                device=device, use_tc=use_tc, precision=precision, rng=r
            ))
            if split_lattice
            else (lambda i, o: Linear(i, o, device=device, use_tc=use_tc, precision=precision, rng=r))
        )
        self.wq = lin_cls(dim, dim)
        self.wk = lin_cls(dim, dim)
        self.wv = lin_cls(dim, dim)
        self.wo = lin_cls(dim, dim)
        self.q_norm = RMSNorm(self.head_dim, device=device) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, device=device) if qk_norm else None

    def __call__(
        self, x: Tensor, kv_compressor: Callable[[np.ndarray], np.ndarray] | CausalBlockKVCompressor | None = None
    ) -> Tensor:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        q_h = transpose_bthd_bhtd(self.wq(x).reshape(B, T, H, Dh), inverse=False)
        k_raw = self.wk(x)
        v_raw = self.wv(x)

        if isinstance(kv_compressor, CausalBlockKVCompressor):
            if kv_compressor.post_rope:
                k_h = transpose_bthd_bhtd(k_raw.reshape(B, T, H, Dh), inverse=False)
                v_h = transpose_bthd_bhtd(v_raw.reshape(B, T, H, Dh), inverse=False)
                if self.qk_norm and self.q_norm is not None and self.k_norm is not None:
                    q_h = self.q_norm(q_h)
                    k_h = self.k_norm(k_h)
                q = rope(q_h)
                k = rope(k_h)
                q_np = q.numpy()
                k_np = k.numpy()
                v_np = v_h.numpy()
                k_comp = np.empty_like(k_np)
                v_comp = np.empty_like(v_np)
                for b in range(B):
                    kt = np.ascontiguousarray(k_np[b].transpose(1, 0, 2).reshape(T, D))
                    vt = np.ascontiguousarray(v_np[b].transpose(1, 0, 2).reshape(T, D))
                    kc = kv_compressor.compress_past_blocks_txd(kt)
                    vc = kv_compressor.compress_past_blocks_txd(vt)
                    k_comp[b] = kc.reshape(T, H, Dh).transpose(1, 0, 2)
                    v_comp[b] = vc.reshape(T, H, Dh).transpose(1, 0, 2)
                attn_np = kv_compressor.attend_causal(q_np, k_np, v_np, k_comp, v_comp)
            else:
                # Pre-RoPE strictly causal block compression (applies QK-Norm & RoPE to both exact & compressed K!)
                k_raw_np = k_raw.numpy()
                v_raw_np = v_raw.numpy()
                k_c_np = np.empty_like(k_raw_np)
                v_c_np = np.empty_like(v_raw_np)
                for b in range(B):
                    k_c_np[b] = kv_compressor.compress_past_blocks_txd(k_raw_np[b])
                    v_c_np[b] = kv_compressor.compress_past_blocks_txd(v_raw_np[b])
                k_h_raw = transpose_bthd_bhtd(k_raw.reshape(B, T, H, Dh), inverse=False)
                k_h_cmp = transpose_bthd_bhtd(Tensor(k_c_np, device=self.device, requires_grad=False).reshape(B, T, H, Dh), inverse=False)
                v_h_raw = transpose_bthd_bhtd(v_raw.reshape(B, T, H, Dh), inverse=False)
                v_h_cmp = transpose_bthd_bhtd(Tensor(v_c_np, device=self.device, requires_grad=False).reshape(B, T, H, Dh), inverse=False)
                if self.qk_norm and self.q_norm is not None and self.k_norm is not None:
                    q_h = self.q_norm(q_h)
                    k_h_raw = self.k_norm(k_h_raw)
                    k_h_cmp = self.k_norm(k_h_cmp)
                q = rope(q_h)
                k_r = rope(k_h_raw)
                k_c = rope(k_h_cmp)
                attn_np = kv_compressor.attend_causal(q.numpy(), k_r.numpy(), v_h_raw.numpy(), k_c.numpy(), v_h_cmp.numpy())
            attn_out = Tensor(attn_np, device=self.device, requires_grad=False)
            merged = transpose_bthd_bhtd(attn_out, inverse=True).reshape(B, T, D)
            return self.wo(merged)

        if kv_compressor is not None:
            # Apply per-token causal compressor (e.g., RTN INT-b) or offline window compressor to (B, T, D).
            # NOTE: Multi-token full-window SVD compressors passed here see future tokens; use CausalBlockKVCompressor for strictly causal SVD eval.
            k_np = k_raw.numpy()
            v_np = v_raw.numpy()
            for b in range(B):
                k_np[b] = kv_compressor(k_np[b])
                v_np[b] = kv_compressor(v_np[b])
            k_raw = Tensor(k_np, device=self.device, requires_grad=False)
            v_raw = Tensor(v_np, device=self.device, requires_grad=False)
        k_h = transpose_bthd_bhtd(k_raw.reshape(B, T, H, Dh), inverse=False)
        v = transpose_bthd_bhtd(v_raw.reshape(B, T, H, Dh), inverse=False)
        if self.qk_norm and self.q_norm is not None and self.k_norm is not None:
            q_h = self.q_norm(q_h)
            k_h = self.k_norm(k_h)
        q = rope(q_h)
        k = rope(k_h)
        attn_out = causal_attention(q, k, v, precision=(self.precision if self.use_tc else "tf32"))
        merged = transpose_bthd_bhtd(attn_out, inverse=True).reshape(B, T, D)
        return self.wo(merged)


class SwiGLUMLP(Module):
    def __init__(
        self, dim: int, hidden_dim: int, split_lattice: bool = False, bits: int = 4,
        deadzone: float = 0.55, refresh_every: int = 4,
        device: str = "cpu", use_tc: bool = True, precision: str = "tf32",
        rng: np.random.Generator | None = None
    ) -> None:
        r = rng if rng is not None else np.random.default_rng(202)
        lin_cls = (
            (lambda i, o: SplitLatticeLinear(
                i, o, bits=bits, deadzone=deadzone, refresh_every=refresh_every,
                device=device, use_tc=use_tc, precision=precision, rng=r
            ))
            if split_lattice
            else (lambda i, o: Linear(i, o, device=device, use_tc=use_tc, precision=precision, rng=r))
        )
        self.w_gate = lin_cls(dim, hidden_dim)
        self.w_up = lin_cls(dim, hidden_dim)
        self.w_down = lin_cls(hidden_dim, dim)

    def __call__(self, x: Tensor) -> Tensor:
        return self.w_down(swiglu(self.w_gate(x), self.w_up(x)))


class TransformerBlock(Module):
    """Complete Pre-RMSNorm + (optional QK-Norm) RoPE FlashAttention + SwiGLU Transformer Block."""

    def __init__(
        self, dim: int, n_heads: int, hidden_dim: int, split_lattice: bool = False, bits: int = 4,
        deadzone: float = 0.55, refresh_every: int = 4, qk_norm: bool = False,
        device: str = "cpu", use_tc: bool = True, precision: str = "tf32",
        rng: np.random.Generator | None = None
    ) -> None:
        r = rng if rng is not None else np.random.default_rng(303)
        self.norm1 = RMSNorm(dim, device=device)
        self.attn = CausalSelfAttention(
            dim, n_heads, split_lattice=split_lattice, bits=bits,
            deadzone=deadzone, refresh_every=refresh_every, qk_norm=qk_norm,
            device=device, use_tc=use_tc, precision=precision, rng=r
        )
        self.norm2 = RMSNorm(dim, device=device)
        self.mlp = SwiGLUMLP(
            dim, hidden_dim, split_lattice=split_lattice, bits=bits,
            deadzone=deadzone, refresh_every=refresh_every,
            device=device, use_tc=use_tc, precision=precision, rng=r
        )

    def __call__(self, x: Tensor, kv_compressor: Callable[[np.ndarray], np.ndarray] | CausalBlockKVCompressor | None = None) -> Tensor:
        x = add(x, self.attn(self.norm1(x), kv_compressor=kv_compressor))
        x = add(x, self.mlp(self.norm2(x)))
        return x


class TorusTransformerLM(Module):
    """Native TORUS v3 Autoregressive Language Model (CPU AVX-512 or RTX 5080 Blackwell GPU)."""

    def __init__(
        self, vocab_size: int, dim: int, n_layers: int, n_heads: int, hidden_dim: int,
        split_lattice: bool = False, bits: int = 4, deadzone: float = 0.55, refresh_every: int = 4,
        qk_norm: bool = False, device: str = "cpu", use_tc: bool = True, precision: str = "tf32",
        seed: int = 42
    ) -> None:
        if vocab_size <= 0 or dim <= 0 or n_layers <= 0 or n_heads <= 0 or hidden_dim <= 0:
            raise ValueError("TorusTransformerLM dimensions must all be > 0")
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.hidden_dim = hidden_dim
        self.split_lattice = split_lattice
        self.bits = bits
        self.deadzone = deadzone
        self.qk_norm = qk_norm
        self.device = device
        self.use_tc = use_tc
        self.precision = precision
        rng = np.random.default_rng(seed)

        self.tok_emb = Tensor(rng.normal(0.0, 0.02, (vocab_size, dim)).astype(np.float32), device=device, requires_grad=True)
        self.blocks = [
            TransformerBlock(
                dim, n_heads, hidden_dim, split_lattice=split_lattice, bits=bits,
                deadzone=deadzone, refresh_every=refresh_every, qk_norm=qk_norm,
                device=device, use_tc=use_tc, precision=precision, rng=rng
            )
            for _ in range(n_layers)
        ]
        self.norm_f = RMSNorm(dim, device=device)
        self.lm_head = Linear(dim, vocab_size, device=device, use_tc=use_tc, precision=precision, rng=rng, init_scale=0.02)

    def _set_grad_enabled(self, enabled: bool) -> list[tuple[Tensor, bool]]:
        saved = []
        for p in self.all_parameters():
            saved.append((p, p.requires_grad))
            p.requires_grad = enabled
        return saved

    def _restore_grad(self, saved: list[tuple[Tensor, bool]]) -> None:
        for p, flg in saved:
            p.requires_grad = flg

    def forward(
        self, token_ids: np.ndarray, kv_compressor: Callable[[np.ndarray], np.ndarray] | CausalBlockKVCompressor | None = None
    ) -> Tensor:
        x = embedding(self.tok_emb, token_ids)
        for blk in self.blocks:
            x = blk(x, kv_compressor=kv_compressor)
        x = self.norm_f(x)
        return self.lm_head(x)

    def forward_loss(
        self, input_ids: np.ndarray, target_ids: np.ndarray, token_weights: np.ndarray | None = None
    ) -> tuple[float, Tensor]:
        logits = self.forward(input_ids)
        return cross_entropy_loss(logits, target_ids, token_weights=token_weights)

    def apply_scaled_residual_init(self, seed: int = 42, emb_std: float = 0.05) -> None:
        """Apply GPT-2/Llama scaled residual initialization (0.02 on projections, 0.02/sqrt(2L) on wo/w_down)."""
        rg = np.random.default_rng(seed)
        res_std = 0.02 / math.sqrt(2.0 * max(1, self.n_layers))
        emb = rg.normal(0.0, emb_std, self.tok_emb.shape).astype(np.float32)
        head = rg.normal(0.0, 0.02, self.lm_head.weight.shape).astype(np.float32)
        if self.device == "gpu":
            self.tok_emb.data.copy_from_numpy(emb)  # type: ignore[union-attr]
            self.lm_head.weight.data.copy_from_numpy(head)  # type: ignore[union-attr]
        else:
            self.tok_emb.data[:] = emb  # type: ignore[index]
            self.lm_head.weight.data[:] = head  # type: ignore[index]
        for blk in self.blocks:
            for lin in (blk.attn.wq, blk.attn.wk, blk.attn.wv, blk.mlp.w_gate, blk.mlp.w_up):
                w = rg.normal(0.0, 0.02, lin.weight.shape).astype(np.float32)
                if self.device == "gpu":
                    lin.weight.data.copy_from_numpy(w)  # type: ignore[union-attr]
                else:
                    lin.weight.data[:] = w  # type: ignore[index]
                if isinstance(lin, SplitLatticeLinear):
                    lin._step = 0
                    lin._lattice_initialized = False
            for lin in (blk.attn.wo, blk.mlp.w_down):
                w = rg.normal(0.0, res_std, lin.weight.shape).astype(np.float32)
                if self.device == "gpu":
                    lin.weight.data.copy_from_numpy(w)  # type: ignore[union-attr]
                else:
                    lin.weight.data[:] = w  # type: ignore[index]
                if isinstance(lin, SplitLatticeLinear):
                    lin._step = 0
                    lin._lattice_initialized = False
        _refresh_all_split_lattice(self)

    def eval_loss(
        self, input_ids: np.ndarray, target_ids: np.ndarray,
        kv_compressor: Callable[[np.ndarray], np.ndarray] | CausalBlockKVCompressor | None = None
    ) -> float:
        prev = self._set_grad_enabled(False)
        try:
            logits = self.forward(input_ids, kv_compressor=kv_compressor)
            lv, _ = cross_entropy_loss(logits, target_ids)
            return lv
        finally:
            self._restore_grad(prev)

    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 20,
        max_ctx: int = 288,
        kv_compressor: Callable[[np.ndarray], np.ndarray] | CausalBlockKVCompressor | None = None,
        rng: np.random.Generator | None = None,
    ) -> list[int]:
        """Autoregressive token generation (temperature=0.0 -> deterministic greedy argmax)."""
        if not prompt_ids:
            raise ValueError("generate() requires a non-empty prompt_ids sequence")
        if max_new_tokens <= 0:
            return []
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}")
        if max_ctx <= 0:
            raise ValueError(f"max_ctx must be > 0, got {max_ctx}")
        prev = self._set_grad_enabled(False)
        gen = list(prompt_ids)
        r = rng if rng is not None else np.random.default_rng(0)
        try:
            for _ in range(max_new_tokens):
                ctx = np.array([gen[-max_ctx:]], dtype=np.int32)
                logits_np = self.forward(ctx, kv_compressor=kv_compressor).numpy()[0, -1]
                if temperature <= 1e-6:
                    nxt = int(np.argmax(logits_np))
                else:
                    scaled = logits_np.astype(np.float64) / float(temperature)
                    if top_k > 0 and top_k < scaled.size:
                        top_idx = np.argpartition(scaled, -top_k)[-top_k:]
                        sub = scaled[top_idx] - np.max(scaled[top_idx])
                        probs = np.exp(sub)
                        probs /= np.sum(probs)
                        nxt = int(r.choice(top_idx, p=probs))
                    else:
                        sub = scaled - np.max(scaled)
                        probs = np.exp(sub)
                        probs /= np.sum(probs)
                        nxt = int(r.choice(scaled.size, p=probs))
                gen.append(nxt)
            return gen[len(prompt_ids) :]
        finally:
            self._restore_grad(prev)

    def weight_outlier_stats(self) -> dict[str, float]:
        max_ratio = 0.0
        kurt_list = []
        tot_nnz = 0
        tot_sl_elems = 0
        for blk in self.blocks:
            for lay in (blk.attn.wq, blk.attn.wk, blk.attn.wv, blk.attn.wo, blk.mlp.w_gate, blk.mlp.w_up, blk.mlp.w_down):
                w = lay.weight.numpy().astype(np.float64)
                std = float(np.std(w)) + 1e-12
                mr = float(np.max(np.abs(w))) / std
                if mr > max_ratio:
                    max_ratio = mr
                kurt_list.append(float(np.mean((w - np.mean(w)) ** 4) / (std ** 4)))
                if isinstance(lay, SplitLatticeLinear):
                    lay.refresh_lattice(recompute_q=True, sync_nnz=True)
                    tot_nnz += lay.last_k_nnz
                    tot_sl_elems += lay.weight.size
        return {
            "max_over_std": max_ratio,
            "mean_kurtosis": float(np.mean(kurt_list)) if kurt_list else 0.0,
            "k_nnz_total": float(tot_nnz),
            "k_nnz_pct": (100.0 * tot_nnz / tot_sl_elems) if tot_sl_elems > 0 else 0.0,
        }

    def param_count(self) -> int:
        return sum(p.size for p in self.all_parameters())


# ============================================================================
# 4. Stateful On-Device AdamW Optimizer, Cosine LR & Erasure-Coded Checkpoints
# ============================================================================

def cosine_lr(step: int, max_steps: int, max_lr: float, min_lr: float = 1e-5, warmup_steps: int = 10) -> float:
    if step < 0:
        step = 0
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= max_steps or max_steps <= warmup_steps:
        return min_lr
    prog = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def wsd_lr(
    step: int, max_steps: int, max_lr: float, min_lr: float = 1e-5,
    warmup_steps: int = 50, decay_frac: float = 0.20
) -> float:
    """Warmup-Stable-Decay (WSD) schedule used in modern frontier LLMs (Llama 3 / DeepSeek-V3 / MiniCPM)."""
    if step < 0:
        step = 0
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    decay_start = max(warmup_steps, int(max_steps * (1.0 - max(0.0, min(1.0, decay_frac)))))
    if step < decay_start:
        return max_lr
    if step >= max_steps or max_steps <= decay_start:
        return min_lr
    prog = float(step - decay_start) / float(max(1, max_steps - decay_start))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


class AdamW:
    """Fused On-Device Decoupled AdamW Optimizer with Global Grad-Norm Clipping & NaN Guard."""

    def __init__(
        self, params: list[Tensor], lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8, weight_decay: float = 0.01, max_grad_norm: float = 1.0
    ) -> None:
        self.params = params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.t = 0
        self.skipped_steps = 0
        self.m: list[np.ndarray | GpuBuffer] = []
        self.v: list[np.ndarray | GpuBuffer] = []
        for p in params:
            if p.device == "gpu":
                g = _require_gpu()
                self.m.append(g.alloc(p.shape, np.float32, zero=True))
                self.v.append(g.alloc(p.shape, np.float32, zero=True))
            else:
                self.m.append(np.zeros(p.shape, dtype=np.float32))
                self.v.append(np.zeros(p.shape, dtype=np.float32))

    def state_dict(self) -> dict[str, object]:
        return {
            "t": self.t,
            "m": [buf.to_numpy() if isinstance(buf, GpuBuffer) else buf.copy() for buf in self.m],
            "v": [buf.to_numpy() if isinstance(buf, GpuBuffer) else buf.copy() for buf in self.v],
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.t = int(state["t"])  # type: ignore[arg-type]
        ms = state["m"]  # type: ignore[assignment]
        vs = state["v"]  # type: ignore[assignment]
        if len(ms) != len(self.m) or len(vs) != len(self.v):  # type: ignore[arg-type]
            raise ValueError("Optimizer state_dict parameter count mismatch")
        for dst_m, src_m, dst_v, src_v in zip(self.m, ms, self.v, vs):  # type: ignore[arg-type]
            sm = np.ascontiguousarray(src_m, dtype=np.float32)
            sv = np.ascontiguousarray(src_v, dtype=np.float32)
            if isinstance(dst_m, GpuBuffer):
                dst_m.copy_from_numpy(sm)
                dst_v.copy_from_numpy(sv)  # type: ignore[union-attr]
            else:
                dst_m[:] = sm
                dst_v[:] = sv  # type: ignore[index]

    def step(self, lr: float | None = None) -> float:
        cur_lr = self.lr if lr is None else lr
        # Global L2 gradient norm clipping on-device + non-finite guard
        norm_sq = 0.0
        has_any_grad = False
        for p in self.params:
            if p.grad is None:
                continue
            has_any_grad = True
            if p.device == "gpu":
                norm_sq += _require_gpu().sum_sq(p.grad)  # type: ignore[arg-type]
            else:
                norm_sq += float(np.sum(p.grad * p.grad, dtype=np.float64))  # type: ignore[operator]
        if not has_any_grad:
            return 0.0
        if not math.isfinite(norm_sq):
            self.skipped_steps += 1
            return float("nan")
        self.t += 1
        gnorm = math.sqrt(norm_sq)
        gscale = 1.0
        if self.max_grad_norm > 0.0 and gnorm > self.max_grad_norm:
            gscale = self.max_grad_norm / (gnorm + 1e-12)

        for p, m_buf, v_buf in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            wd = self.weight_decay if len(p.shape) >= 2 else 0.0
            if p.device == "gpu":
                _require_gpu().adamw_step(
                    p.data, p.grad, m_buf, v_buf,  # type: ignore[arg-type]
                    cur_lr, self.beta1, self.beta2, self.eps, wd, self.t, gscale
                )
            else:
                _get_cpu_ai_lib().ai_adamw_step(
                    _f32p(p.data), _f32p(p.grad), _f32p(m_buf), _f32p(v_buf),  # type: ignore[arg-type]
                    p.size, cur_lr, self.beta1, self.beta2, self.eps, wd, self.t, gscale
                )
        return gnorm


def save_checkpoint(model: Module, path: str | Path) -> None:
    arrays = {f"p_{i}": p.numpy() for i, p in enumerate(model.all_parameters())}
    np.savez(path, **arrays)


def _refresh_all_split_lattice(model: Module) -> None:
    if isinstance(model, SplitLatticeLinear):
        model._step = 0
        model._lattice_initialized = False
        model.refresh_lattice(recompute_q=True, sync_nnz=True)
        return
    for v in model.__dict__.values():
        if isinstance(v, Module):
            _refresh_all_split_lattice(v)
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, Module):
                    _refresh_all_split_lattice(item)


def load_checkpoint(model: Module, path: str | Path) -> None:
    params = model.all_parameters()
    with np.load(path) as data:
        if len(data.files) < len(params):
            raise ValueError(f"Checkpoint {path} has {len(data.files)} arrays, expected at least {len(params)}")
        for i, p in enumerate(params):
            key = f"p_{i}"
            if key not in data:
                raise KeyError(f"Checkpoint {path} missing tensor key '{key}'")
            arr = np.ascontiguousarray(data[key], dtype=np.float32)
            if arr.shape != p.shape:
                raise ValueError(f"Shape mismatch for {key}: checkpoint has {arr.shape}, model expects {p.shape}")
            if p.device == "gpu":
                assert isinstance(p.data, GpuBuffer)
                p.data.copy_from_numpy(arr)
            else:
                p.data[:] = arr  # type: ignore[index]
    _refresh_all_split_lattice(model)


def _invert_mod_p(mat: np.ndarray, prime_p: int) -> np.ndarray:
    k = mat.shape[0]
    aug = [[int(mat[r, c]) % prime_p for c in range(k)] + [1 if r == c else 0 for c in range(k)] for r in range(k)]
    for col in range(k):
        piv = next((r for r in range(col, k) if aug[r][col] != 0), -1)
        if piv < 0:
            raise ValueError("Generator matrix sub-block is singular modulo p")
        aug[col], aug[piv] = aug[piv], aug[col]
        inv = pow(aug[col][col], prime_p - 2, prime_p)
        aug[col] = [(v * inv) % prime_p for v in aug[col]]
        for r in range(k):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [(aug[r][c] - f * aug[col][c]) % prime_p for c in range(2 * k)]
    return np.array([[aug[r][k + c] for c in range(k)] for r in range(k)], dtype=np.int64)


def save_erasure_coded_checkpoint(model: Module, k: int = 4, m: int = 6) -> tuple[np.ndarray, int, np.ndarray]:
    """Encode a TORUS model checkpoint into m F_251 erasure-coded shards via Appendix A (`storage_atg.tor`).

    Tolerates loss/corruption of ANY (m - k) shards and recovers bit-exact weights from any 3D direction!
    Returns `(shards_mxl, orig_nbytes, G_kxm)`. For checkpoints > 100 MB, prefer
    `save_erasure_coded_checkpoint_chunked()` for bounded RAM and uint8 shard storage.
    """
    if k <= 0 or m < k or m > 24:
        raise ValueError(f"Invalid erasure parameters k={k}, m={m} (require 1 <= k <= m <= 24)")
    buf = io.BytesIO()
    arrays = {f"p_{i}": p.numpy() for i, p in enumerate(model.all_parameters())}
    np.savez(buf, **arrays)
    raw = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    # Split each byte (0..255) into two base-16 nibbles (0..15 < 251) -> exact lossless encoding over F_251!
    nibbles = np.empty(raw.size * 2, dtype=np.int64)
    nibbles[0::2] = (raw >> 4).astype(np.int64)
    nibbles[1::2] = (raw & 0x0F).astype(np.int64)
    shard_len = (nibbles.size + k - 1) // k
    padded = np.zeros(k * shard_len, dtype=np.int64)
    padded[: nibbles.size] = nibbles
    msg = np.ascontiguousarray(padded.reshape(k, shard_len), dtype=np.int64)

    prime_p = 251
    G = np.ascontiguousarray([[pow(j + 1, a, prime_p) for j in range(m)] for a in range(k)], dtype=np.int64)
    shards = np.zeros((m, shard_len), dtype=np.int64)
    lib = _get_storage_lib()
    lib.storage_encode_shards_fp(G.ctypes.data_as(I64P), k, m, prime_p, msg.ctypes.data_as(I64P), shard_len, shards.ctypes.data_as(I64P))
    return shards, int(raw.size), G


def recover_erasure_coded_checkpoint(
    model: Module, shards_corrupt: np.ndarray, orig_nbytes: int, G: np.ndarray,
    alive_mask: int, coords_3d: np.ndarray | None = None, dir_3: np.ndarray | None = None
) -> None:
    """Recover model weights bit-exact from surviving erasure-coded shards via Lemma A.4."""
    k, m = G.shape
    shard_len = shards_corrupt.shape[1]
    prime_p = 251
    pts = np.ascontiguousarray(
        coords_3d if coords_3d is not None else np.arange(m * 3, dtype=np.float64).reshape(m, 3),
        dtype=np.float64,
    )
    dv = np.ascontiguousarray(dir_3 if dir_3 is not None else np.array([1.0, 0.5, 0.25]), dtype=np.float64)
    g_c = np.ascontiguousarray(G, dtype=np.int64)
    sc = np.ascontiguousarray(shards_corrupt, dtype=np.int64)
    rec = np.zeros_like(sc)
    used = np.zeros(k, dtype=np.int64)
    cost = np.zeros(2, dtype=np.float64)
    lib = _get_storage_lib()
    status = lib.storage_repair_directional_fp(
        g_c.ctypes.data_as(I64P), k, m, prime_p, pts.ctypes.data_as(F64P), dv.ctypes.data_as(F64P),
        alive_mask, sc.ctypes.data_as(I64P), shard_len, rec.ctypes.data_as(I64P),
        used.ctypes.data_as(I64P), cost.ctypes.data_as(F64P)
    )
    if status != 0:
        raise RuntimeError(f"Checkpoint erasure pattern unrecoverable (alive_mask={bin(alive_mask)})")
    B_inv = _invert_mod_p(G[:, :k].T % prime_p, prime_p)
    msg_rec = (B_inv @ rec[:k]) % prime_p
    nibbles = msg_rec.reshape(-1)[: orig_nbytes * 2]
    raw_bytes = ((nibbles[0::2] << 4) | nibbles[1::2]).astype(np.uint8).tobytes()
    params = model.all_parameters()
    with np.load(io.BytesIO(raw_bytes)) as data:
        for i, p in enumerate(params):
            arr = np.ascontiguousarray(data[f"p_{i}"], dtype=np.float32)
            if arr.shape != p.shape:
                raise ValueError(f"Recovered shape mismatch for p_{i}: {arr.shape} != {p.shape}")
            if p.device == "gpu":
                assert isinstance(p.data, GpuBuffer)
                p.data.copy_from_numpy(arr)
            else:
                p.data[:] = arr  # type: ignore[index]
    _refresh_all_split_lattice(model)


def save_erasure_coded_checkpoint_chunked(
    model: Module, k: int = 4, m: int = 6, chunk_bytes: int = 38 * 1024 * 1024
) -> tuple[list[np.ndarray], list[int], np.ndarray]:
    """Memory-bounded chunked Appendix A F_251 erasure encoding returning compact `uint8` shards."""
    if k <= 0 or m < k or m > 24:
        raise ValueError(f"Invalid erasure parameters k={k}, m={m} (require 1 <= k <= m <= 24)")
    if chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be > 0, got {chunk_bytes}")
    buf = io.BytesIO()
    arrays = {f"p_{i}": p.numpy() for i, p in enumerate(model.all_parameters())}
    np.savez(buf, **arrays)
    raw = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    prime_p = 251
    G = np.ascontiguousarray([[pow(j + 1, a, prime_p) for j in range(m)] for a in range(k)], dtype=np.int64)
    lib = _get_storage_lib()

    chunk_shards: list[np.ndarray] = []
    chunk_lens: list[int] = []
    for off in range(0, raw.size, chunk_bytes):
        sub = raw[off : off + chunk_bytes]
        nib = np.empty(sub.size * 2, dtype=np.int64)
        nib[0::2] = (sub >> 4).astype(np.int64)
        nib[1::2] = (sub & 0x0F).astype(np.int64)
        sl = (nib.size + k - 1) // k
        padded = np.zeros(k * sl, dtype=np.int64)
        padded[: nib.size] = nib
        msg = np.ascontiguousarray(padded.reshape(k, sl), dtype=np.int64)
        sh = np.zeros((m, sl), dtype=np.int64)
        lib.storage_encode_shards_fp(G.ctypes.data_as(I64P), k, m, prime_p, msg.ctypes.data_as(I64P), sl, sh.ctypes.data_as(I64P))
        chunk_shards.append(sh.astype(np.uint8))
        chunk_lens.append(int(sub.size))
    return chunk_shards, chunk_lens, G


def recover_erasure_coded_checkpoint_chunked(
    model: Module,
    chunk_shards_corrupt: list[np.ndarray],
    chunk_lens: list[int],
    G: np.ndarray,
    alive_mask: int,
    coords_3d: np.ndarray | None = None,
    dir_3: np.ndarray | None = None,
) -> None:
    """Bit-exact Lemma A.4 recovery from chunked `uint8` F_251 shards into `model`."""
    k, m = G.shape
    prime_p = 251
    pts = np.ascontiguousarray(
        coords_3d if coords_3d is not None else np.arange(m * 3, dtype=np.float64).reshape(m, 3),
        dtype=np.float64,
    )
    dv = np.ascontiguousarray(dir_3 if dir_3 is not None else np.array([1.0, 0.5, 0.25]), dtype=np.float64)
    g_c = np.ascontiguousarray(G, dtype=np.int64)
    B_inv = _invert_mod_p(G[:, :k].T % prime_p, prime_p)
    lib = _get_storage_lib()

    parts: list[bytes] = []
    used = np.zeros(k, dtype=np.int64)
    cost = np.zeros(2, dtype=np.float64)
    for sh_u8, n_b in zip(chunk_shards_corrupt, chunk_lens):
        sc = np.ascontiguousarray(sh_u8, dtype=np.int64)
        sl = sc.shape[1]
        rec = np.zeros_like(sc)
        status = lib.storage_repair_directional_fp(
            g_c.ctypes.data_as(I64P), k, m, prime_p, pts.ctypes.data_as(F64P), dv.ctypes.data_as(F64P),
            alive_mask, sc.ctypes.data_as(I64P), sl, rec.ctypes.data_as(I64P),
            used.ctypes.data_as(I64P), cost.ctypes.data_as(F64P)
        )
        if status != 0:
            raise RuntimeError(f"Chunked checkpoint erasure unrecoverable (alive_mask={bin(alive_mask)})")
        msg_rec = (B_inv @ rec[:k]) % prime_p
        nib = msg_rec.reshape(-1)[: n_b * 2]
        parts.append(((nib[0::2] << 4) | nib[1::2]).astype(np.uint8).tobytes())

    raw_bytes = b"".join(parts)
    params = model.all_parameters()
    with np.load(io.BytesIO(raw_bytes)) as data:
        for i, p in enumerate(params):
            arr = np.ascontiguousarray(data[f"p_{i}"], dtype=np.float32)
            if arr.shape != p.shape:
                raise ValueError(f"Recovered shape mismatch for p_{i}: {arr.shape} != {p.shape}")
            if p.device == "gpu":
                assert isinstance(p.data, GpuBuffer)
                p.data.copy_from_numpy(arr)
            else:
                p.data[:] = arr  # type: ignore[index]
    _refresh_all_split_lattice(model)
