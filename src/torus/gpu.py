"""TORUS v3 Native NVIDIA Blackwell/CUDA GPU Backend (`libcuda.so.1` + Clang NVPTX).

Zero `nvcc` and zero CUDA SDK dependencies:
  1. Auto-detects the host GPU compute capability via `libcuda.so.1` (e.g. RTX 5080 -> `sm_120`).
  2. Compiles `runtime/torus_gpu_kernels.cu` directly to native PTX via `clang++ -x cuda
     --cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=sm_XX -O3 -S`, caching PTX by
     SHA-256 content hash in `/tmp/torus_cache/`.
  3. JIT-loads the PTX into the NVIDIA Driver API (`cuModuleLoadData`) and exposes a clean
     `GpuBuffer` + `TorusGpuBackend` interface for Blackwell Tensor Core GEMMs, Transformer
     forward/backward layers, AdamW, Split-Lattice INT4/INT3, Sec. 8.2 vs. FWHT, and on-GPU
     `@verify(crt)` shadow checks!
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np

from torus._paths import get_cache_dir, get_runtime_dir

RUNTIME_DIR = get_runtime_dir()
GPU_KERNELS_CU = RUNTIME_DIR / "torus_gpu_kernels.cu"


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


class TorusGpuError(RuntimeError):
    """Raised when CUDA Driver API or Clang NVPTX compilation fails."""


class GpuBuffer:
    """Typed device-memory buffer living in GPU VRAM (`CUdeviceptr`)."""

    __slots__ = ("ptr", "nbytes", "_alloc_bytes", "shape", "dtype", "_backend", "_freed", "_owns_mem")

    def __init__(
        self,
        backend: TorusGpuBackend,
        shape: tuple[int, ...],
        dtype: np.dtype | type = np.float32,
        zero: bool = False,
    ) -> None:
        self._backend = backend
        self.shape = tuple(int(s) for s in shape)
        if any(s < 0 for s in self.shape):
            raise ValueError(f"GpuBuffer shape dimensions must be non-negative, got {self.shape}")
        self.dtype = np.dtype(dtype)
        self.nbytes = int(np.prod(self.shape)) * self.dtype.itemsize if self.shape else self.dtype.itemsize
        alloc_bytes = max(4, self.nbytes)
        self._alloc_bytes = alloc_bytes
        self.ptr = backend._alloc_raw(alloc_bytes)
        self._freed = False
        self._owns_mem = True
        if zero and self.nbytes > 0:
            self.zero_()

    def _check_alive(self) -> None:
        if self._freed:
            raise TorusGpuError("Operation on freed GpuBuffer")

    @property
    def size(self) -> int:
        return int(np.prod(self.shape)) if self.shape else 1

    def zero_(self) -> GpuBuffer:
        self._check_alive()
        if self.nbytes > 0:
            rc = self._backend.cu.cuMemsetD8_v2(self.ptr, ctypes.c_ubyte(0), ctypes.c_size_t(self.nbytes))
            if rc != 0:
                raise TorusGpuError(f"cuMemsetD8_v2 failed: {self._backend._err_str(rc)}")
        return self

    def copy_from_numpy(self, arr: np.ndarray) -> GpuBuffer:
        self._check_alive()
        c = np.ascontiguousarray(arr, dtype=self.dtype)
        if c.nbytes != self.nbytes:
            raise ValueError(f"Size mismatch: buffer {self.nbytes}B vs array {c.nbytes}B")
        if self.nbytes > 0:
            rc = self._backend.cu.cuMemcpyHtoD_v2(self.ptr, ctypes.c_void_p(c.ctypes.data), ctypes.c_size_t(self.nbytes))
            if rc != 0:
                raise TorusGpuError(f"cuMemcpyHtoD_v2 failed: {self._backend._err_str(rc)}")
        return self

    def to_numpy(self) -> np.ndarray:
        self._check_alive()
        out = np.empty(self.shape, dtype=self.dtype)
        if self.nbytes > 0:
            rc = self._backend.cu.cuMemcpyDtoH_v2(
                ctypes.c_void_p(out.ctypes.data), self.ptr, ctypes.c_size_t(self.nbytes)
            )
            if rc != 0:
                raise TorusGpuError(f"cuMemcpyDtoH_v2 failed: {self._backend._err_str(rc)}")
        return out

    def clone(self) -> GpuBuffer:
        self._check_alive()
        dst = GpuBuffer(self._backend, self.shape, self.dtype, zero=False)
        if self.nbytes > 0:
            rc = self._backend.cu.cuMemcpyDtoD_v2(dst.ptr, self.ptr, ctypes.c_size_t(self.nbytes))
            if rc != 0:
                raise TorusGpuError(f"cuMemcpyDtoD_v2 failed: {self._backend._err_str(rc)}")
        return dst

    def free(self) -> None:
        if self._owns_mem and not self._freed:
            if self._backend.alive and self.ptr.value != 0:
                self._backend._free_raw(self.ptr, self._alloc_bytes)
            self.ptr = ctypes.c_uint64(0)
            self._freed = True

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:
            pass


class TorusGpuBackend:
    """Self-contained Blackwell/CUDA GPU backend powered by Clang NVPTX + `libcuda.so.1`."""

    KERNEL_NAMES = (
        "gpu_gemm_tf32_tc",
        "gpu_f32_to_bf16",
        "gpu_gemm_bf16_128x128_tc",
        "gpu_gemm_bf16_64x64_tc",
        "gpu_gemm_f32_exact",
        "gpu_rmsnorm_fwd",
        "gpu_rmsnorm_bwd",
        "gpu_rope_apply",
        "gpu_swiglu_fwd",
        "gpu_swiglu_bwd",
        "gpu_causal_attn_fwd",
        "gpu_causal_attn_bwd",
        "gpu_causal_attn_fwd_tiled",
        "gpu_causal_attn_bwd_dq",
        "gpu_causal_attn_bwd_dkv",
        "gpu_causal_attn_fwd_tc",
        "gpu_causal_attn_bwd_dq_tc",
        "gpu_causal_attn_bwd_dkv_tc",
        "gpu_embedding_fwd",
        "gpu_embedding_bwd",
        "gpu_cross_entropy_fwd_bwd",
        "gpu_adamw_step",
        "gpu_add_f32",
        "gpu_scale_f32",
        "gpu_scale_rows_f32",
        "gpu_sum_sq_f32",
        "gpu_transpose_bthd_to_bhtd",
        "gpu_split_lattice_quant_f32",
        "gpu_sparse_coo_linear_add",
        "gpu_sec82_signed_perm_f32",
        "gpu_fwht_rows_f32",
        "gpu_crt_proj_ua",
        "gpu_crt_proj_right",
        "gpu_fp32_gemv_f32",
        "gpu_packed_split_lattice_gemv_f32",
        "gpu_fp32_swiglu_gemv_f32",
        "gpu_packed_swiglu_gemv_f32",
        "gpu_fp32_qkv_gemv_f32",
        "gpu_packed_qkv_gemv_f32",
        "gpu_rope_single_pos",
        "gpu_kv_cache_append",
        "gpu_kv_decode_attn",
        "gpu_embed_tok_indirect",
        "gpu_kv_decode_attn_indirect",
        "gpu_argmax_and_advance",
        "gpu_qk_norm_rope_kv_append_indirect",
        "gpu_add_bias_rows_f32",
        "gpu_embed_tok_bf16",
        "gpu_bf16_gemv_f32",
        "gpu_bf16_swiglu_gemv_f32",
        "gpu_grouped_int4_gemv_f32",
        "gpu_grouped_int4_swiglu_gemv_f32",
        "gpu_grouped_int4_dequant_bf16",
        "gpu_split_lattice_dequant_bf16",
        "gpu_rope_half_kv_write_gqa",
        "gpu_rope_half_kv_write_gqa_indirect",
        "gpu_gqa_causal_attn_fwd_bf16kv",
        "gpu_gqa_decode_attn_bf16kv_indirect",
        "gpu_nll_from_logits_f32",
        "gpu_gqa_decode_split_s1_indirect",
        "gpu_gqa_decode_split_s2_indirect",
        "gpu_embed_tok_grouped_int4",
        "gpu_embed_tok_q8_0",
        "gpu_q8_0_gemv_f32",
        "gpu_q8_0_dequant_bf16",
        "gpu_copy_cols_f32",
        "gpu_sl_v2_int4_gemv_f32",
        "gpu_sl_v2_int4_swiglu_gemv_f32",
        "gpu_sl_v2_int3_gemv_f32",
        "gpu_sl_v2_int3_swiglu_gemv_f32",
        "gpu_sl_v2_int2_gemv_f32",
        "gpu_sl_v2_int2_swiglu_gemv_f32",
        "gpu_sl_v2_hot_tile_add_f32",
        "gpu_sl_v2_hot_swiglu_finish_f32",
        "gpu_sl_v2_dequant_bf16",
        "gpu_embed_tok_q6_0",
        "gpu_q6_0_gemv_f32",
        "gpu_q6_0_dequant_bf16",
        "gpu_rope_half_kv_write_sinktail_gqa",
        "gpu_rope_half_kv_write_sinktail_gqa_indirect",
        "gpu_kv_kivi_retire",
        "gpu_kv_factored_retire",
        "gpu_gqa_decode_split_s1_kivi_indirect",
        "gpu_gqa_decode_split_s1_factored_indirect",
        "gpu_gqa_prefill_kv_kivi",
        "gpu_gqa_prefill_kv_factored",
    )

    def _err_str(self, rc: int) -> str:
        name_p = ctypes.c_char_p()
        try:
            if hasattr(self.cu, "cuGetErrorName") and self.cu.cuGetErrorName(rc, ctypes.byref(name_p)) == 0 and name_p.value:
                return f"{name_p.value.decode('utf-8', 'ignore')} ({rc})"
        except Exception:
            pass
        return f"CUDA error {rc}"

    def __init__(self, device_index: int = 0) -> None:
        self.alive = False
        self.cu = self._load_cuda_driver()
        if device_index < 0:
            raise TorusGpuError(f"device_index must be >= 0, got {device_index}")
        rc = self.cu.cuInit(0)
        if rc != 0:
            raise TorusGpuError(f"cuInit(0) failed: {self._err_str(rc)}")
        cnt = ctypes.c_int(0)
        rc = self.cu.cuDeviceGetCount(ctypes.byref(cnt))
        if rc != 0 or cnt.value <= device_index:
            raise TorusGpuError(f"CUDA device {device_index} not found (count={cnt.value}, rc={rc})")

        self.dev = ctypes.c_int(0)
        rc = self.cu.cuDeviceGet(ctypes.byref(self.dev), device_index)
        if rc != 0:
            raise TorusGpuError(f"cuDeviceGet failed: {self._err_str(rc)}")
        name_buf = ctypes.create_string_buffer(128)
        rc = self.cu.cuDeviceGetName(name_buf, 128, self.dev)
        if rc != 0:
            raise TorusGpuError(f"cuDeviceGetName failed: {self._err_str(rc)}")
        self.device_name = name_buf.value.decode("utf-8", "ignore")

        cc_maj = ctypes.c_int(0)
        cc_min = ctypes.c_int(0)
        sm_cnt = ctypes.c_int(0)
        for attr, target in ((75, cc_maj), (76, cc_min), (16, sm_cnt)):
            rc = self.cu.cuDeviceGetAttribute(ctypes.byref(target), attr, self.dev)
            if rc != 0:
                raise TorusGpuError(f"cuDeviceGetAttribute({attr}) failed: {self._err_str(rc)}")
        self.cc_major = cc_maj.value
        self.cc_minor = cc_min.value
        self.sm_count = sm_cnt.value
        self.arch = f"sm_{self.cc_major}{self.cc_minor}"

        self.ctx = ctypes.c_void_p()
        rc = self.cu.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, self.dev)
        if rc != 0:
            raise TorusGpuError(f"cuCtxCreate_v2 failed: {self._err_str(rc)}")
        self.alive = True
        self._mem_pool: dict[int, list[int]] = {}
        self._mem_pool_bytes: int = 0
        self._bf16_pool: dict[int, GpuBuffer] = {}
        self.cur_live_bytes: int = 0
        self.peak_live_bytes: int = 0
        try:
            _, total_vram = self.mem_info()
            self._mem_pool_limit = min(6 * 1024 * 1024 * 1024, max(512 * 1024 * 1024, total_vram // 2))
        except Exception:
            self._mem_pool_limit = 6 * 1024 * 1024 * 1024

        try:
            ptx_bytes, compiled_arch = self._compile_ptx(get_runtime_dir() / "torus_gpu_kernels.cu", self.arch)
            self.compiled_arch = compiled_arch
            self.mod = ctypes.c_void_p()
            ptx_buf = ctypes.create_string_buffer(ptx_bytes + b"\x00")
            rc = self.cu.cuModuleLoadData(ctypes.byref(self.mod), ptx_buf)
            if rc != 0:
                raise TorusGpuError(f"cuModuleLoadData failed for {compiled_arch}: {self._err_str(rc)}")

            self.fns: dict[str, ctypes.c_void_p] = {}
            for kname in self.KERNEL_NAMES:
                fn = ctypes.c_void_p()
                rc = self.cu.cuModuleGetFunction(ctypes.byref(fn), self.mod, kname.encode("utf-8"))
                if rc != 0:
                    raise TorusGpuError(f"cuModuleGetFunction('{kname}') failed: {self._err_str(rc)}")
                self.fns[kname] = fn
        except Exception:
            self._shutdown()
            raise
        atexit.register(self._shutdown)

    @staticmethod
    def _load_cuda_driver() -> ctypes.CDLL:
        cu = ctypes.CDLL("libcuda.so.1")
        cu.cuInit.argtypes = [ctypes.c_uint]
        cu.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cu.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        cu.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        cu.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
        cu.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
        cu.cuCtxSynchronize.argtypes = []
        cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        cu.cuMemGetInfo_v2.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        cu.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
        cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        cu.cuMemcpyDtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t]
        if hasattr(cu, "cuGetErrorName"):
            cu.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        return cu

    def mem_info(self) -> tuple[int, int]:
        """Return `(free_bytes, total_bytes)` of current GPU VRAM."""
        free_b = ctypes.c_size_t(0)
        tot_b = ctypes.c_size_t(0)
        rc = self.cu.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(tot_b))
        if rc != 0:
            raise TorusGpuError(f"cuMemGetInfo_v2 failed: {self._err_str(rc)}")
        return int(free_b.value), int(tot_b.value)

    def vram_used_bytes(self) -> int:
        """Return `total - free` GPU VRAM bytes via `cuMemGetInfo_v2` (device-wide)."""
        free_b, tot_b = self.mem_info()
        return tot_b - free_b

    def reset_peak_memory(self) -> None:
        """Reset `peak_live_bytes` (tracked live `GpuBuffer` allocations) to current usage."""
        self.peak_live_bytes = self.cur_live_bytes

    @staticmethod
    def _compile_ptx(cu_path: Path, arch: str) -> tuple[bytes, str]:
        clang = shutil.which("clang++") or shutil.which("clang")
        if not clang:
            raise TorusGpuError("clang++ not found for NVPTX compilation")
        ver_proc = subprocess.run([clang, "--version"], capture_output=True, text=True)
        ver_line = (ver_proc.stdout.splitlines()[0] if ver_proc.stdout else "").strip()
        src_bytes = cu_path.read_bytes()
        cache_dir = get_cache_dir()

        # Forward-compatible PTX fallback chain if host Clang is older than host GPU arch
        candidates = [arch]
        for fb in ("sm_90", "sm_89", "sm_80", "sm_75"):
            if fb not in candidates:
                candidates.append(fb)

        last_err = ""
        for cand in candidates:
            h = hashlib.sha256(src_bytes + f":{cand}:{clang}:{ver_line}".encode("utf-8")).hexdigest()[:16]
            ptx_path = cache_dir / f"torus_gpu_{cand}_{h}.ptx"
            if ptx_path.exists():
                return ptx_path.read_bytes(), cand
            tmp_ptx = cache_dir / f".torus_gpu_{cand}_{h}.{os.getpid()}.ptx"
            cmd = [
                clang, "-x", "cuda", "--cuda-device-only", "-nocudainc", "-nocudalib",
                f"--cuda-gpu-arch={cand}", "-O3", "-S", "-o", str(tmp_ptx), str(cu_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0:
                os.replace(tmp_ptx, ptx_path)
                return ptx_path.read_bytes(), cand
            tmp_ptx.unlink(missing_ok=True)
            last_err = proc.stderr
        raise TorusGpuError(f"Clang NVPTX compile failed for {arch}:\n{last_err}")

    def _alloc_raw(self, alloc_bytes: int) -> ctypes.c_uint64:
        bucket = self._mem_pool.get(alloc_bytes)
        if bucket:
            self._mem_pool_bytes -= alloc_bytes
            self.cur_live_bytes += alloc_bytes
            if self.cur_live_bytes > self.peak_live_bytes:
                self.peak_live_bytes = self.cur_live_bytes
            return ctypes.c_uint64(bucket.pop())
        dev_ptr = ctypes.c_uint64(0)
        rc = self.cu.cuMemAlloc_v2(ctypes.byref(dev_ptr), ctypes.c_size_t(alloc_bytes))
        if rc != 0:
            self.empty_cache()
            rc = self.cu.cuMemAlloc_v2(ctypes.byref(dev_ptr), ctypes.c_size_t(alloc_bytes))
            if rc != 0:
                raise TorusGpuError(f"cuMemAlloc_v2({alloc_bytes} bytes) failed with CUDA error {rc}")
        self.cur_live_bytes += alloc_bytes
        if self.cur_live_bytes > self.peak_live_bytes:
            self.peak_live_bytes = self.cur_live_bytes
        return dev_ptr

    def _free_raw(self, ptr: ctypes.c_uint64, alloc_bytes: int) -> None:
        if not self.alive:
            return
        self.cur_live_bytes = max(0, self.cur_live_bytes - alloc_bytes)
        if self._mem_pool_bytes + alloc_bytes <= self._mem_pool_limit:
            self._mem_pool.setdefault(alloc_bytes, []).append(int(ptr.value))
            self._mem_pool_bytes += alloc_bytes
        else:
            self.cu.cuMemFree_v2(ptr)

    def empty_cache(self) -> None:
        if not self.alive:
            self._mem_pool.clear()
            self._mem_pool_bytes = 0
            self._bf16_pool.clear()
            return
        self.cu.cuCtxSynchronize()
        # Also release cached BF16 cast scratch buffers!
        for buf in list(self._bf16_pool.values()):
            buf.free()
        self._bf16_pool.clear()
        for ptrs in self._mem_pool.values():
            for pval in ptrs:
                self.cu.cuMemFree_v2(ctypes.c_uint64(pval))
        self._mem_pool.clear()
        self._mem_pool_bytes = 0

    def _shutdown(self) -> None:
        if self.alive:
            try:
                self.empty_cache()
            except Exception:
                pass
            self.alive = False
            try:
                self.cu.cuCtxDestroy_v2(self.ctx)
            except Exception:
                pass

    def synchronize(self) -> None:
        rc = self.cu.cuCtxSynchronize()
        if rc != 0:
            raise TorusGpuError(f"cuCtxSynchronize failed with error {rc}")

    def alloc(self, shape: tuple[int, ...], dtype: np.dtype | type = np.float32, zero: bool = False) -> GpuBuffer:
        return GpuBuffer(self, shape, dtype, zero=zero)

    def from_numpy(self, arr: np.ndarray, dtype: np.dtype | type | None = None) -> GpuBuffer:
        dt = np.dtype(dtype) if dtype is not None else arr.dtype
        c = np.ascontiguousarray(arr, dtype=dt)
        buf = GpuBuffer(self, c.shape, dt, zero=False)
        buf.copy_from_numpy(c)
        return buf

    def _launch(
        self,
        name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        c_args: list[ctypes._SimpleCData],
        smem_bytes: int = 0,
    ) -> None:
        params = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
        rc = self.cu.cuLaunchKernel(
            self.fns[name],
            grid[0], grid[1], grid[2],
            block[0], block[1], block[2],
            smem_bytes, None, params, None,
        )
        if rc != 0:
            raise TorusGpuError(f"cuLaunchKernel('{name}') failed with error {rc}")

    # ------------------------------------------------------------------
    # 1. Blackwell BF16/TF32 Tensor Core GEMM & Exact FP32 GEMM
    # ------------------------------------------------------------------
    def _get_bf16_scratch(self, slot: int, n_elems: int) -> GpuBuffer:
        pool = getattr(self, "_bf16_pool", None)
        if pool is None:
            pool = {}
            self._bf16_pool = pool
        buf = pool.get(slot)
        if buf is None or buf.size < n_elems:
            buf = self.alloc((max(n_elems, 4096),), np.uint16, zero=False)
            pool[slot] = buf
        return buf

    def cast_f32_to_bf16(self, src: GpuBuffer, dst: GpuBuffer, n_elems: int | None = None) -> None:
        n = src.size if n_elems is None else int(n_elems)
        if n <= 0:
            return
        if n > src.size or n > dst.size:
            raise ValueError(f"cast_f32_to_bf16 n={n} exceeds buffer sizes ({src.size}, {dst.size})")
        self._launch(
            "gpu_f32_to_bf16", (_ceil_div(n, 1024), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(src.ptr.value), ctypes.c_uint64(dst.ptr.value), ctypes.c_int64(n)],
        )

    def gemm_bf16_raw(
        self, A16: GpuBuffer, B16: GpuBuffer, C: GpuBuffer,
        M: int, K: int, N: int, transA: int = 0, transB: int = 0, accum: int = 0
    ) -> None:
        args = [
            ctypes.c_uint64(A16.ptr.value), ctypes.c_uint64(B16.ptr.value), ctypes.c_uint64(C.ptr.value),
            ctypes.c_int32(M), ctypes.c_int32(K), ctypes.c_int32(N),
            ctypes.c_int32(transA), ctypes.c_int32(transB), ctypes.c_int32(accum),
        ]
        # Auto-select 128x128 tile for large matrices (55+ TFLOP/s) vs 64x64 tile to saturate 84 SMs!
        if _ceil_div(M, 128) * _ceil_div(N, 128) >= 72 and M >= 128 and N >= 128:
            self._launch("gpu_gemm_bf16_128x128_tc", (_ceil_div(N, 128), _ceil_div(M, 128), 1), (256, 1, 1), args)
        else:
            self._launch("gpu_gemm_bf16_64x64_tc", (_ceil_div(N, 64), _ceil_div(M, 64), 1), (128, 1, 1), args)

    def gemm(
        self,
        A: GpuBuffer,
        B: GpuBuffer,
        C: GpuBuffer,
        M: int,
        K: int,
        N: int,
        transA: int = 0,
        transB: int = 0,
        accum: int = 0,
        use_tc: bool = True,
        precision: str = "tf32",
    ) -> None:
        if M <= 0 or K <= 0 or N <= 0:
            return
        if use_tc and precision == "bf16" and self.cc_major >= 8:
            a16 = self._get_bf16_scratch(0, M * K)
            b16 = self._get_bf16_scratch(1, K * N)
            self.cast_f32_to_bf16(A, a16, n_elems=M * K)
            self.cast_f32_to_bf16(B, b16, n_elems=K * N)
            self.gemm_bf16_raw(a16, b16, C, M, K, N, transA=transA, transB=transB, accum=accum)
            return
        args = [
            ctypes.c_uint64(A.ptr.value),
            ctypes.c_uint64(B.ptr.value),
            ctypes.c_uint64(C.ptr.value),
            ctypes.c_int32(M),
            ctypes.c_int32(K),
            ctypes.c_int32(N),
            ctypes.c_int32(transA),
            ctypes.c_int32(transB),
            ctypes.c_int32(accum),
        ]
        if use_tc and self.cc_major >= 8:
            self._launch("gpu_gemm_tf32_tc", (_ceil_div(N, 64), _ceil_div(M, 64), 1), (256, 1, 1), args)
        else:
            self._launch("gpu_gemm_f32_exact", (_ceil_div(N, 32), _ceil_div(M, 32), 1), (16, 16, 1), args)

    # ------------------------------------------------------------------
    # 2. Transformer Forward & Backward Kernels
    # ------------------------------------------------------------------
    def rmsnorm_fwd(self, X: GpuBuffer, G: GpuBuffer, Y: GpuBuffer, inv_rms: GpuBuffer, rows: int, D: int, eps: float = 1e-6) -> None:
        self._launch(
            "gpu_rmsnorm_fwd", (rows, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(X.ptr.value), ctypes.c_uint64(G.ptr.value),
             ctypes.c_uint64(Y.ptr.value), ctypes.c_uint64(inv_rms.ptr.value),
             ctypes.c_int32(rows), ctypes.c_int32(D), ctypes.c_float(eps)],
        )

    def rmsnorm_bwd(self, dY: GpuBuffer, X: GpuBuffer, G: GpuBuffer, inv_rms: GpuBuffer, dX: GpuBuffer, dG: GpuBuffer, rows: int, D: int) -> None:
        self._launch(
            "gpu_rmsnorm_bwd", (rows, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(dY.ptr.value), ctypes.c_uint64(X.ptr.value),
             ctypes.c_uint64(G.ptr.value), ctypes.c_uint64(inv_rms.ptr.value),
             ctypes.c_uint64(dX.ptr.value), ctypes.c_uint64(dG.ptr.value),
             ctypes.c_int32(rows), ctypes.c_int32(D)],
        )

    def rope_apply(self, X: GpuBuffer, Y: GpuBuffer, BH: int, T: int, Dh: int, base: float = 10000.0, inverse: bool = False) -> None:
        total = BH * T * (Dh // 2)
        if total <= 0:
            return
        self._launch(
            "gpu_rope_apply", (_ceil_div(total, 256), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(X.ptr.value), ctypes.c_uint64(Y.ptr.value),
             ctypes.c_int32(BH), ctypes.c_int32(T), ctypes.c_int32(Dh),
             ctypes.c_float(base), ctypes.c_float(-1.0 if inverse else 1.0)],
        )

    def swiglu_fwd(self, gate: GpuBuffer, up: GpuBuffer, out: GpuBuffer, N: int) -> None:
        if N <= 0:
            return
        self._launch(
            "gpu_swiglu_fwd", (_ceil_div(N, 256), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(gate.ptr.value), ctypes.c_uint64(up.ptr.value),
             ctypes.c_uint64(out.ptr.value), ctypes.c_int64(N)],
        )

    def swiglu_bwd(self, dout: GpuBuffer, gate: GpuBuffer, up: GpuBuffer, dgate: GpuBuffer, dup: GpuBuffer, N: int) -> None:
        if N <= 0:
            return
        self._launch(
            "gpu_swiglu_bwd", (_ceil_div(N, 256), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(dout.ptr.value), ctypes.c_uint64(gate.ptr.value),
             ctypes.c_uint64(up.ptr.value), ctypes.c_uint64(dgate.ptr.value),
             ctypes.c_uint64(dup.ptr.value), ctypes.c_int64(N)],
        )

    def causal_attn_fwd(
        self, Q: GpuBuffer, K: GpuBuffer, V: GpuBuffer, O: GpuBuffer, lse: GpuBuffer,
        BH: int, T: int, Dh: int, precision: str = "tf32"
    ) -> None:
        if Dh <= 0 or Dh > 256:
            raise ValueError(f"GPU causal_attn_fwd supports 1 <= Dh <= 256, got Dh={Dh}")
        if BH <= 0 or T <= 0:
            return
        scale = 1.0 / math.sqrt(float(Dh))
        if precision == "bf16" and self.cc_major >= 8 and Dh == 64 and T >= 32:
            self._launch(
                "gpu_causal_attn_fwd_tc", (_ceil_div(T, 64), BH, 1), (128, 1, 1),
                [ctypes.c_uint64(Q.ptr.value), ctypes.c_uint64(K.ptr.value),
                 ctypes.c_uint64(V.ptr.value), ctypes.c_uint64(O.ptr.value),
                 ctypes.c_uint64(lse.ptr.value), ctypes.c_int32(BH),
                 ctypes.c_int32(T), ctypes.c_float(scale)],
            )
            return
        args = [ctypes.c_uint64(Q.ptr.value), ctypes.c_uint64(K.ptr.value),
                ctypes.c_uint64(V.ptr.value), ctypes.c_uint64(O.ptr.value),
                ctypes.c_uint64(lse.ptr.value), ctypes.c_int32(BH),
                ctypes.c_int32(T), ctypes.c_int32(Dh), ctypes.c_float(scale)]
        if Dh <= 64 and T >= 64:
            self._launch("gpu_causal_attn_fwd_tiled", (_ceil_div(T, 8), BH, 1), (256, 1, 1), args)
        else:
            self._launch("gpu_causal_attn_fwd", (_ceil_div(T, 4), BH, 1), (128, 1, 1), args)

    def causal_attn_bwd(
        self, dO: GpuBuffer, Q: GpuBuffer, K: GpuBuffer, V: GpuBuffer, O: GpuBuffer, lse: GpuBuffer,
        dQ: GpuBuffer, dK: GpuBuffer, dV: GpuBuffer, BH: int, T: int, Dh: int, precision: str = "tf32"
    ) -> None:
        if Dh <= 0 or Dh > 256:
            raise ValueError(f"GPU causal_attn_bwd supports 1 <= Dh <= 256, got Dh={Dh}")
        if BH <= 0 or T <= 0:
            return
        scale = 1.0 / math.sqrt(float(Dh))
        if precision == "bf16" and self.cc_major >= 8 and Dh == 64 and T >= 32:
            # Zero-atomic two-pass Blackwell BF16 Tensor Core FlashAttention-2 backward!
            d_buf = self.alloc((BH, T), np.float32)
            self._launch(
                "gpu_causal_attn_bwd_dq_tc", (_ceil_div(T, 64), BH, 1), (128, 1, 1),
                [ctypes.c_uint64(dO.ptr.value), ctypes.c_uint64(Q.ptr.value),
                 ctypes.c_uint64(K.ptr.value), ctypes.c_uint64(V.ptr.value),
                 ctypes.c_uint64(O.ptr.value), ctypes.c_uint64(lse.ptr.value),
                 ctypes.c_uint64(d_buf.ptr.value), ctypes.c_uint64(dQ.ptr.value),
                 ctypes.c_int32(BH), ctypes.c_int32(T), ctypes.c_float(scale)],
            )
            self._launch(
                "gpu_causal_attn_bwd_dkv_tc", (_ceil_div(T, 64), BH, 1), (128, 1, 1),
                [ctypes.c_uint64(dO.ptr.value), ctypes.c_uint64(Q.ptr.value),
                 ctypes.c_uint64(K.ptr.value), ctypes.c_uint64(V.ptr.value),
                 ctypes.c_uint64(lse.ptr.value), ctypes.c_uint64(d_buf.ptr.value),
                 ctypes.c_uint64(dK.ptr.value), ctypes.c_uint64(dV.ptr.value),
                 ctypes.c_int32(BH), ctypes.c_int32(T), ctypes.c_float(scale)],
            )
            return
        if Dh <= 64 and T >= 64:
            # Zero-atomic two-pass tiled FP32 FlashAttention-2 backward (exact & deterministic!)
            d_buf = self.alloc((BH, T), np.float32)
            self._launch(
                "gpu_causal_attn_bwd_dq", (_ceil_div(T, 8), BH, 1), (256, 1, 1),
                [ctypes.c_uint64(dO.ptr.value), ctypes.c_uint64(Q.ptr.value),
                 ctypes.c_uint64(K.ptr.value), ctypes.c_uint64(V.ptr.value),
                 ctypes.c_uint64(O.ptr.value), ctypes.c_uint64(lse.ptr.value),
                 ctypes.c_uint64(d_buf.ptr.value), ctypes.c_uint64(dQ.ptr.value),
                 ctypes.c_int32(BH), ctypes.c_int32(T), ctypes.c_int32(Dh), ctypes.c_float(scale)],
            )
            self._launch(
                "gpu_causal_attn_bwd_dkv", (_ceil_div(T, 8), BH, 1), (256, 1, 1),
                [ctypes.c_uint64(dO.ptr.value), ctypes.c_uint64(Q.ptr.value),
                 ctypes.c_uint64(K.ptr.value), ctypes.c_uint64(V.ptr.value),
                 ctypes.c_uint64(lse.ptr.value), ctypes.c_uint64(d_buf.ptr.value),
                 ctypes.c_uint64(dK.ptr.value), ctypes.c_uint64(dV.ptr.value),
                 ctypes.c_int32(BH), ctypes.c_int32(T), ctypes.c_int32(Dh), ctypes.c_float(scale)],
            )
            return
        args = [ctypes.c_uint64(dO.ptr.value), ctypes.c_uint64(Q.ptr.value),
                ctypes.c_uint64(K.ptr.value), ctypes.c_uint64(V.ptr.value),
                ctypes.c_uint64(O.ptr.value), ctypes.c_uint64(lse.ptr.value),
                ctypes.c_uint64(dQ.ptr.value), ctypes.c_uint64(dK.ptr.value),
                ctypes.c_uint64(dV.ptr.value), ctypes.c_int32(BH),
                ctypes.c_int32(T), ctypes.c_int32(Dh), ctypes.c_float(scale)]
        self._launch("gpu_causal_attn_bwd", (_ceil_div(T, 4), BH, 1), (128, 1, 1), args)

    def transpose_bthd_bhtd(self, src: GpuBuffer, dst: GpuBuffer, B: int, T: int, H: int, Dh: int, inverse: bool = False) -> None:
        total = B * T * H * Dh
        self._launch(
            "gpu_transpose_bthd_to_bhtd", (_ceil_div(total, 256), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(src.ptr.value), ctypes.c_uint64(dst.ptr.value),
             ctypes.c_int32(B), ctypes.c_int32(T), ctypes.c_int32(H),
             ctypes.c_int32(Dh), ctypes.c_int32(1 if inverse else 0)],
        )

    def embedding_fwd(self, W: GpuBuffer, ids: GpuBuffer, out: GpuBuffer, N: int, D: int) -> None:
        total = N * D
        self._launch(
            "gpu_embedding_fwd", (_ceil_div(total, 256), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(W.ptr.value), ctypes.c_uint64(ids.ptr.value),
             ctypes.c_uint64(out.ptr.value), ctypes.c_int32(N), ctypes.c_int32(D)],
        )

    def embedding_bwd(self, dout: GpuBuffer, ids: GpuBuffer, dW: GpuBuffer, N: int, D: int) -> None:
        total = N * D
        self._launch(
            "gpu_embedding_bwd", (_ceil_div(total, 256), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(dout.ptr.value), ctypes.c_uint64(ids.ptr.value),
             ctypes.c_uint64(dW.ptr.value), ctypes.c_int32(N), ctypes.c_int32(D)],
        )

    def cross_entropy_fwd_bwd(self, logits: GpuBuffer, targets: GpuBuffer, loss_tok: GpuBuffer, dlogits: GpuBuffer, N: int, V: int) -> float:
        self._launch(
            "gpu_cross_entropy_fwd_bwd", (N, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(logits.ptr.value), ctypes.c_uint64(targets.ptr.value),
             ctypes.c_uint64(loss_tok.ptr.value), ctypes.c_uint64(dlogits.ptr.value),
             ctypes.c_int32(N), ctypes.c_int32(V)],
        )
        return float(np.mean(loss_tok.to_numpy()))

    # ------------------------------------------------------------------
    # 3. Optimizers & Vector Utilities
    # ------------------------------------------------------------------
    def adamw_step(
        self, P: GpuBuffer, G: GpuBuffer, M: GpuBuffer, V: GpuBuffer,
        lr: float, beta1: float, beta2: float, eps: float, wd: float, step: int, grad_scale: float = 1.0
    ) -> None:
        n = P.size
        bc1_inv = 1.0 / (1.0 - beta1 ** step)
        bc2_inv = 1.0 / (1.0 - beta2 ** step)
        self._launch(
            "gpu_adamw_step", (_ceil_div(n, 256), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(P.ptr.value), ctypes.c_uint64(G.ptr.value),
             ctypes.c_uint64(M.ptr.value), ctypes.c_uint64(V.ptr.value),
             ctypes.c_int64(n), ctypes.c_float(lr), ctypes.c_float(beta1),
             ctypes.c_float(beta2), ctypes.c_float(eps), ctypes.c_float(wd),
             ctypes.c_float(bc1_inv), ctypes.c_float(bc2_inv), ctypes.c_float(grad_scale)],
        )

    def add(self, A: GpuBuffer, B: GpuBuffer, C: GpuBuffer) -> None:
        n = A.size
        if n <= 0:
            return
        self._launch(
            "gpu_add_f32", (_ceil_div(n, 256), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(A.ptr.value), ctypes.c_uint64(B.ptr.value),
             ctypes.c_uint64(C.ptr.value), ctypes.c_int64(n)],
        )

    def scale(self, X: GpuBuffer, alpha: float) -> None:
        n = X.size
        if n <= 0:
            return
        self._launch(
            "gpu_scale_f32", (_ceil_div(n, 256), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(X.ptr.value), ctypes.c_float(alpha), ctypes.c_int64(n)],
        )

    def scale_rows(self, X: GpuBuffer, row_w: GpuBuffer, N: int, V: int) -> None:
        total = N * V
        if total <= 0:
            return
        self._launch(
            "gpu_scale_rows_f32", (_ceil_div(total, 256), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(X.ptr.value), ctypes.c_uint64(row_w.ptr.value),
             ctypes.c_int32(N), ctypes.c_int32(V)],
        )

    def sum_sq(self, X: GpuBuffer) -> float:
        out = self.alloc((1,), np.float32, zero=True)
        n = X.size
        blocks = min(self.sm_count * 4, _ceil_div(n, 256))
        self._launch(
            "gpu_sum_sq_f32", (max(1, blocks), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(X.ptr.value), ctypes.c_uint64(out.ptr.value), ctypes.c_int64(n)],
        )
        return float(out.to_numpy()[0])

    # ------------------------------------------------------------------
    # 4. ATG-Native GPU Kernels (Split-Lattice, Sec 8.2 vs FWHT, CRT)
    # ------------------------------------------------------------------
    def split_lattice_quant(
        self, W: GpuBuffer, W_eff: GpuBuffer, Z_q_scaled: GpuBuffer, row_scales: GpuBuffer,
        k_rows: GpuBuffer, k_cols: GpuBuffer, k_vals: GpuBuffer,
        M: int, N: int, q_phys: float, bits: int = 4, deadzone: float = 0.55,
        sync_nnz: bool = True,
    ) -> int:
        qmax = float((1 << (bits - 1)) - 1)
        counter = self.alloc((1,), np.int32, zero=True)
        self._launch(
            "gpu_split_lattice_quant_f32", (M, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(W.ptr.value), ctypes.c_uint64(W_eff.ptr.value),
             ctypes.c_uint64(Z_q_scaled.ptr.value), ctypes.c_uint64(row_scales.ptr.value),
             ctypes.c_uint64(k_rows.ptr.value), ctypes.c_uint64(k_cols.ptr.value),
             ctypes.c_uint64(k_vals.ptr.value), ctypes.c_uint64(counter.ptr.value),
             ctypes.c_int32(k_rows.size), ctypes.c_int32(M), ctypes.c_int32(N),
             ctypes.c_float(q_phys), ctypes.c_float(deadzone), ctypes.c_float(qmax)],
        )
        if not sync_nnz:
            return -1
        return min(int(counter.to_numpy()[0]), k_rows.size)

    def sparse_coo_linear_add(
        self, X: GpuBuffer, Y: GpuBuffer, k_rows: GpuBuffer, k_cols: GpuBuffer, k_vals: GpuBuffer,
        k_nnz: int, B: int, M: int, N: int, q_phys: float
    ) -> None:
        if k_nnz <= 0:
            return
        self._launch(
            "gpu_sparse_coo_linear_add", (k_nnz, 1, 1), (64, 1, 1),
            [ctypes.c_uint64(X.ptr.value), ctypes.c_uint64(Y.ptr.value),
             ctypes.c_uint64(k_rows.ptr.value), ctypes.c_uint64(k_cols.ptr.value),
             ctypes.c_uint64(k_vals.ptr.value), ctypes.c_int32(k_nnz),
             ctypes.c_int32(B), ctypes.c_int32(M), ctypes.c_int32(N), ctypes.c_float(q_phys)],
        )

    def sec82_signed_perm(
        self, src: GpuBuffer, dst: GpuBuffer, pr: GpuBuffer, pc: GpuBuffer, sr: GpuBuffer, sc: GpuBuffer,
        M: int, N: int, inverse: bool = False
    ) -> None:
        self._launch(
            "gpu_sec82_signed_perm_f32", (M, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(src.ptr.value), ctypes.c_uint64(dst.ptr.value),
             ctypes.c_uint64(pr.ptr.value), ctypes.c_uint64(pc.ptr.value),
             ctypes.c_uint64(sr.ptr.value), ctypes.c_uint64(sc.ptr.value),
             ctypes.c_int32(M), ctypes.c_int32(N), ctypes.c_int32(1 if inverse else 0)],
        )

    def fwht_rows(self, src: GpuBuffer, dst: GpuBuffer, M: int, N: int) -> None:
        if N <= 0 or N > 2048 or (N & (N - 1)) != 0:
            raise ValueError(f"fwht_rows requires power-of-2 N in [1, 2048], got N={N}")
        if M <= 0:
            return
        self._launch(
            "gpu_fwht_rows_f32", (M, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(src.ptr.value), ctypes.c_uint64(dst.ptr.value),
             ctypes.c_int32(M), ctypes.c_int32(N)],
        )

    def crt_verify_matmul_gpu(
        self, A: GpuBuffer, B: GpuBuffer, C: GpuBuffer, M: int, D: int, N: int, n_probes: int = 6
    ) -> bool:
        """On-GPU Dual Odd-Prime CRT (@verify(crt)) SDC Shadow Verification (p1=1000003, p2=1000033).

        100% int64-overflow-safe via in-kernel modular reduction modulo each odd prime!
        """
        if n_probes < 1:
            raise ValueError(f"n_probes must be >= 1, got {n_probes}")
        if M <= 0 or D <= 0 or N <= 0:
            return True
        rng = np.random.default_rng(0xC4710003 ^ (M * 31 + D * 17 + N))
        U_h = rng.integers(1, 2048, size=(n_probes, M), dtype=np.int64)
        V_h = rng.integers(1, 2048, size=(N, n_probes), dtype=np.int64)
        U_d = self.from_numpy(U_h, np.int64)
        V_d = self.from_numpy(V_h, np.int64)
        UA_d = self.alloc((n_probes, D), np.int64)
        BV_d = self.alloc((D, n_probes), np.int64)
        CV_d = self.alloc((M, n_probes), np.int64)

        for prime in (1000003, 1000033):
            self._launch(
                "gpu_crt_proj_ua", (_ceil_div(D, 256), n_probes, 1), (256, 1, 1),
                [ctypes.c_uint64(U_d.ptr.value), ctypes.c_uint64(A.ptr.value),
                 ctypes.c_uint64(UA_d.ptr.value), ctypes.c_int32(n_probes),
                 ctypes.c_int32(M), ctypes.c_int32(D), ctypes.c_int64(prime)],
            )
            self._launch(
                "gpu_crt_proj_right", (_ceil_div(D * n_probes, 256), 1, 1), (256, 1, 1),
                [ctypes.c_uint64(B.ptr.value), ctypes.c_uint64(V_d.ptr.value),
                 ctypes.c_uint64(BV_d.ptr.value), ctypes.c_int32(D),
                 ctypes.c_int32(N), ctypes.c_int32(n_probes), ctypes.c_int64(prime)],
            )
            self._launch(
                "gpu_crt_proj_right", (_ceil_div(M * n_probes, 256), 1, 1), (256, 1, 1),
                [ctypes.c_uint64(C.ptr.value), ctypes.c_uint64(V_d.ptr.value),
                 ctypes.c_uint64(CV_d.ptr.value), ctypes.c_int32(M),
                 ctypes.c_int32(N), ctypes.c_int32(n_probes), ctypes.c_int64(prime)],
            )
            UA = UA_d.to_numpy()
            BV = BV_d.to_numpy()
            CV = CV_d.to_numpy()
            lhs = np.sum(((UA % prime) * (BV.T % prime)) % prime, axis=1) % prime
            rhs = np.sum(((U_h % prime) * (CV.T % prime)) % prime, axis=1) % prime
            if not np.array_equal(lhs, rhs):
                return False
        return True

    # ------------------------------------------------------------------
    # 5. Stage 3 Hardware-Packed INT4 + CSR 2^q K Decode & Flash-Decoding
    # ------------------------------------------------------------------
    def fp32_gemv(self, W: GpuBuffer, x: GpuBuffer, y: GpuBuffer, M: int, K: int, accum: int = 0) -> None:
        self._launch(
            "gpu_fp32_gemv_f32", (_ceil_div(M, 4), 1, 1), (128, 1, 1),
            [ctypes.c_uint64(W.ptr.value), ctypes.c_uint64(x.ptr.value),
             ctypes.c_uint64(y.ptr.value), ctypes.c_int32(M), ctypes.c_int32(K), ctypes.c_int32(accum)],
        )

    def packed_split_lattice_gemv(
        self, W_packed: GpuBuffer, scales: GpuBuffer,
        k_row_ptr: GpuBuffer | None, k_col_val: GpuBuffer | None,
        x: GpuBuffer, y: GpuBuffer, M: int, K: int, q_phys: float, accum: int = 0
    ) -> None:
        has_k = 1 if (k_row_ptr is not None and k_col_val is not None and k_col_val.size > 0) else 0
        rp_ptr = k_row_ptr.ptr.value if has_k and k_row_ptr is not None else 0
        cv_ptr = k_col_val.ptr.value if has_k and k_col_val is not None else 0
        self._launch(
            "gpu_packed_split_lattice_gemv_f32", (_ceil_div(M, 4), 1, 1), (128, 1, 1),
            [ctypes.c_uint64(W_packed.ptr.value), ctypes.c_uint64(scales.ptr.value),
             ctypes.c_uint64(rp_ptr), ctypes.c_uint64(cv_ptr),
             ctypes.c_uint64(x.ptr.value), ctypes.c_uint64(y.ptr.value),
             ctypes.c_int32(M), ctypes.c_int32(K), ctypes.c_float(q_phys), ctypes.c_int32(has_k), ctypes.c_int32(accum)],
        )

    def rope_single_pos(self, X: GpuBuffer, Y: GpuBuffer, H: int, Dh: int, pos: int, base: float = 10000.0) -> None:
        total = H * (Dh // 2)
        self._launch(
            "gpu_rope_single_pos", (_ceil_div(total, 64), 1, 1), (64, 1, 1),
            [ctypes.c_uint64(X.ptr.value), ctypes.c_uint64(Y.ptr.value),
             ctypes.c_int32(H), ctypes.c_int32(Dh), ctypes.c_int32(pos), ctypes.c_float(base)],
        )

    def kv_cache_append(
        self, k_tok: GpuBuffer, v_tok: GpuBuffer, K_cache: GpuBuffer, V_cache: GpuBuffer,
        H: int, max_T: int, Dh: int, pos: int
    ) -> None:
        if pos < 0 or pos >= max_T:
            raise ValueError(f"kv_cache_append pos={pos} out of range [0, {max_T})")
        total = H * Dh
        self._launch(
            "gpu_kv_cache_append", (_ceil_div(total, 64), 1, 1), (64, 1, 1),
            [ctypes.c_uint64(k_tok.ptr.value), ctypes.c_uint64(v_tok.ptr.value),
             ctypes.c_uint64(K_cache.ptr.value), ctypes.c_uint64(V_cache.ptr.value),
             ctypes.c_int32(H), ctypes.c_int32(max_T), ctypes.c_int32(Dh), ctypes.c_int32(pos)],
        )

    def kv_decode_attn(
        self, q_tok: GpuBuffer, K_cache: GpuBuffer, V_cache: GpuBuffer, out_tok: GpuBuffer,
        H: int, max_T: int, cur_len: int, Dh: int
    ) -> None:
        if Dh <= 0 or Dh > 128:
            raise ValueError(f"kv_decode_attn supports 1 <= Dh <= 128, got Dh={Dh}")
        scale = 1.0 / math.sqrt(float(Dh))
        self._launch(
            "gpu_kv_decode_attn", (H, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(q_tok.ptr.value), ctypes.c_uint64(K_cache.ptr.value),
             ctypes.c_uint64(V_cache.ptr.value), ctypes.c_uint64(out_tok.ptr.value),
             ctypes.c_int32(H), ctypes.c_int32(max_T), ctypes.c_int32(cur_len),
             ctypes.c_int32(Dh), ctypes.c_float(scale)],
        )


    def add_bias_rows(self, Y: GpuBuffer, bias: GpuBuffer, T: int, N: int) -> None:
        self._launch(
            "gpu_add_bias_rows_f32", (_ceil_div(N, 256), T, 1), (256, 1, 1),
            [ctypes.c_uint64(Y.ptr.value), ctypes.c_uint64(bias.ptr.value), ctypes.c_int32(T), ctypes.c_int32(N)],
        )

    def embed_tok_bf16(self, W_emb: GpuBuffer, toks: GpuBuffer, out: GpuBuffer, T: int, D: int) -> None:
        self._launch(
            "gpu_embed_tok_bf16", (_ceil_div(D, 256), T, 1), (256, 1, 1),
            [ctypes.c_uint64(W_emb.ptr.value), ctypes.c_uint64(toks.ptr.value),
             ctypes.c_uint64(out.ptr.value), ctypes.c_int32(T), ctypes.c_int32(D)],
        )

    def bf16_gemv(
        self, W_bf16: GpuBuffer, x: GpuBuffer, y: GpuBuffer, M: int, K: int,
        bias: GpuBuffer | None = None, accum: int = 0
    ) -> None:
        bp = bias.ptr.value if bias is not None else 0
        self._launch(
            "gpu_bf16_gemv_f32", (_ceil_div(M, 4), 1, 1), (128, 1, 1),
            [ctypes.c_uint64(W_bf16.ptr.value), ctypes.c_uint64(bp), ctypes.c_uint64(x.ptr.value),
             ctypes.c_uint64(y.ptr.value), ctypes.c_int32(M), ctypes.c_int32(K), ctypes.c_int32(accum)],
        )

    def grouped_int4_gemv(
        self, W_pk: GpuBuffer, scales_bf16: GpuBuffer, zeros_bf16: GpuBuffer | None,
        x: GpuBuffer, y: GpuBuffer, M: int, K: int, group_size: int,
        bias: GpuBuffer | None = None, accum: int = 0
    ) -> None:
        hz = 1 if zeros_bf16 is not None else 0
        zp = zeros_bf16.ptr.value if zeros_bf16 is not None else 0
        bp = bias.ptr.value if bias is not None else 0
        self._launch(
            "gpu_grouped_int4_gemv_f32", (_ceil_div(M, 4), 1, 1), (128, 1, 1),
            [ctypes.c_uint64(W_pk.ptr.value), ctypes.c_uint64(scales_bf16.ptr.value),
             ctypes.c_uint64(zp), ctypes.c_uint64(bp), ctypes.c_uint64(x.ptr.value),
             ctypes.c_uint64(y.ptr.value), ctypes.c_int32(M), ctypes.c_int32(K),
             ctypes.c_int32(group_size), ctypes.c_int32(hz), ctypes.c_int32(accum)],
        )

    def grouped_int4_dequant_bf16(
        self, W_pk: GpuBuffer, scales_bf16: GpuBuffer, zeros_bf16: GpuBuffer | None,
        W_out: GpuBuffer, M: int, K: int, group_size: int
    ) -> None:
        hz = 1 if zeros_bf16 is not None else 0
        zp = zeros_bf16.ptr.value if zeros_bf16 is not None else 0
        n_bytes = M * (K >> 1)
        self._launch(
            "gpu_grouped_int4_dequant_bf16", (_ceil_div(n_bytes, 256), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(W_pk.ptr.value), ctypes.c_uint64(scales_bf16.ptr.value),
             ctypes.c_uint64(zp), ctypes.c_uint64(W_out.ptr.value),
             ctypes.c_int32(M), ctypes.c_int32(K), ctypes.c_int32(group_size), ctypes.c_int32(hz)],
        )

    def split_lattice_dequant_bf16(
        self, W_pk: GpuBuffer, scales: GpuBuffer, k_row_ptr: GpuBuffer | None,
        k_col_val: GpuBuffer | None, W_out: GpuBuffer, M: int, K: int, q_phys: float
    ) -> None:
        hk = 1 if (k_row_ptr is not None and k_col_val is not None and k_col_val.size > 0) else 0
        rp = k_row_ptr.ptr.value if hk and k_row_ptr is not None else 0
        cv = k_col_val.ptr.value if hk and k_col_val is not None else 0
        self._launch(
            "gpu_split_lattice_dequant_bf16", (M, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(W_pk.ptr.value), ctypes.c_uint64(scales.ptr.value),
             ctypes.c_uint64(rp), ctypes.c_uint64(cv), ctypes.c_uint64(W_out.ptr.value),
             ctypes.c_int32(M), ctypes.c_int32(K), ctypes.c_float(q_phys), ctypes.c_int32(hk)],
        )

    def rope_half_kv_write_gqa(
        self, Q: GpuBuffer, K: GpuBuffer, V: GpuBuffer,
        K_cache: GpuBuffer, V_cache: GpuBuffer, cos_tab: GpuBuffer, sin_tab: GpuBuffer,
        T: int, start_pos: int, H: int, H_kv: int, Dh: int, max_T: int
    ) -> None:
        self._launch(
            "gpu_rope_half_kv_write_gqa", (T, H, 1), (64, 1, 1),
            [ctypes.c_uint64(Q.ptr.value), ctypes.c_uint64(K.ptr.value), ctypes.c_uint64(V.ptr.value),
             ctypes.c_uint64(K_cache.ptr.value), ctypes.c_uint64(V_cache.ptr.value),
             ctypes.c_uint64(cos_tab.ptr.value), ctypes.c_uint64(sin_tab.ptr.value),
             ctypes.c_int32(T), ctypes.c_int32(start_pos), ctypes.c_int32(H),
             ctypes.c_int32(H_kv), ctypes.c_int32(Dh), ctypes.c_int32(max_T)],
        )

    def gqa_causal_attn_fwd_bf16kv(
        self, Q: GpuBuffer, K_cache: GpuBuffer, V_cache: GpuBuffer, O: GpuBuffer,
        T_q: int, start_pos: int, H: int, H_kv: int, Dh: int, max_T: int
    ) -> None:
        scale = 1.0 / math.sqrt(float(Dh))
        self._launch(
            "gpu_gqa_causal_attn_fwd_bf16kv", (_ceil_div(T_q, 8), H, 1), (256, 1, 1),
            [ctypes.c_uint64(Q.ptr.value), ctypes.c_uint64(K_cache.ptr.value),
             ctypes.c_uint64(V_cache.ptr.value), ctypes.c_uint64(O.ptr.value),
             ctypes.c_int32(T_q), ctypes.c_int32(start_pos), ctypes.c_int32(H),
             ctypes.c_int32(H_kv), ctypes.c_int32(Dh), ctypes.c_int32(max_T), ctypes.c_float(scale)],
        )

    def embed_tok_grouped_int4(
        self, W_pk: GpuBuffer, scales_fp16: GpuBuffer, zeros_fp16: GpuBuffer | None,
        toks: GpuBuffer, out: GpuBuffer, T: int, D: int, group_size: int
    ) -> None:
        hz = 1 if zeros_fp16 is not None else 0
        zp = zeros_fp16.ptr.value if zeros_fp16 is not None else 0
        self._launch(
            "gpu_embed_tok_grouped_int4", (_ceil_div(D, 256), T, 1), (256, 1, 1),
            [ctypes.c_uint64(W_pk.ptr.value), ctypes.c_uint64(scales_fp16.ptr.value), ctypes.c_uint64(zp),
             ctypes.c_uint64(toks.ptr.value), ctypes.c_uint64(out.ptr.value),
             ctypes.c_int32(T), ctypes.c_int32(D), ctypes.c_int32(group_size), ctypes.c_int32(hz)],
        )

    def embed_tok_q8_0(
        self, W_q8: GpuBuffer, scales_fp16: GpuBuffer, toks: GpuBuffer, out: GpuBuffer,
        T: int, D: int, group_size: int
    ) -> None:
        self._launch(
            "gpu_embed_tok_q8_0", (_ceil_div(D, 256), T, 1), (256, 1, 1),
            [ctypes.c_uint64(W_q8.ptr.value), ctypes.c_uint64(scales_fp16.ptr.value),
             ctypes.c_uint64(toks.ptr.value), ctypes.c_uint64(out.ptr.value),
             ctypes.c_int32(T), ctypes.c_int32(D), ctypes.c_int32(group_size)],
        )

    def q8_0_gemv(
        self, W_q8: GpuBuffer, scales_fp16: GpuBuffer, x: GpuBuffer, y: GpuBuffer,
        M: int, K: int, group_size: int, bias: GpuBuffer | None = None, accum: int = 0
    ) -> None:
        bp = bias.ptr.value if bias is not None else 0
        self._launch(
            "gpu_q8_0_gemv_f32", (_ceil_div(M, 4), 1, 1), (128, 1, 1),
            [ctypes.c_uint64(W_q8.ptr.value), ctypes.c_uint64(scales_fp16.ptr.value),
             ctypes.c_uint64(bp), ctypes.c_uint64(x.ptr.value), ctypes.c_uint64(y.ptr.value),
             ctypes.c_int32(M), ctypes.c_int32(K), ctypes.c_int32(group_size), ctypes.c_int32(accum)],
        )

    def q8_0_dequant_bf16_ptr(
        self, w_ptr: int, s_ptr: int, W_out: GpuBuffer, M: int, K: int, group_size: int
    ) -> None:
        n_bytes = M * (K >> 1)
        self._launch(
            "gpu_q8_0_dequant_bf16", (_ceil_div(n_bytes, 256), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(w_ptr), ctypes.c_uint64(s_ptr), ctypes.c_uint64(W_out.ptr.value),
             ctypes.c_int32(M), ctypes.c_int32(K), ctypes.c_int32(group_size)],
        )

    def embed_tok_q6_0(
        self, W_lo4: GpuBuffer, W_hi2: GpuBuffer, scales_fp16: GpuBuffer,
        toks: GpuBuffer, out: GpuBuffer, T: int, D: int, group_size: int
    ) -> None:
        self._launch(
            "gpu_embed_tok_q6_0", (_ceil_div(D, 256), T, 1), (256, 1, 1),
            [ctypes.c_uint64(W_lo4.ptr.value), ctypes.c_uint64(W_hi2.ptr.value),
             ctypes.c_uint64(scales_fp16.ptr.value), ctypes.c_uint64(toks.ptr.value),
             ctypes.c_uint64(out.ptr.value), ctypes.c_int32(T), ctypes.c_int32(D),
             ctypes.c_int32(group_size)],
        )

    def q6_0_gemv(
        self, W_lo4: GpuBuffer, W_hi2: GpuBuffer, scales_fp16: GpuBuffer, x: GpuBuffer, y: GpuBuffer,
        M: int, K: int, group_size: int, bias: GpuBuffer | None = None, accum: int = 0
    ) -> None:
        bp = bias.ptr.value if bias is not None else 0
        self._launch(
            "gpu_q6_0_gemv_f32", (_ceil_div(M, 4), 1, 1), (128, 1, 1),
            [ctypes.c_uint64(W_lo4.ptr.value), ctypes.c_uint64(W_hi2.ptr.value),
             ctypes.c_uint64(scales_fp16.ptr.value), ctypes.c_uint64(bp),
             ctypes.c_uint64(x.ptr.value), ctypes.c_uint64(y.ptr.value),
             ctypes.c_int32(M), ctypes.c_int32(K), ctypes.c_int32(group_size), ctypes.c_int32(accum)],
        )

    def q6_0_dequant_bf16_ptr(
        self, lo_ptr: int, hi_ptr: int, s_ptr: int, W_out: GpuBuffer, M: int, K: int, group_size: int
    ) -> None:
        n_bytes = M * (K >> 1)
        self._launch(
            "gpu_q6_0_dequant_bf16", (_ceil_div(n_bytes, 256), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(lo_ptr), ctypes.c_uint64(hi_ptr), ctypes.c_uint64(s_ptr),
             ctypes.c_uint64(W_out.ptr.value), ctypes.c_int32(M), ctypes.c_int32(K),
             ctypes.c_int32(group_size)],
        )

    def sl_v2_dequant_bf16(
        self, w_pk: GpuBuffer, w_aux: GpuBuffer | None, scales_fp16: GpuBuffer,
        k_row_ptr: GpuBuffer | None, k_tile_cnt: GpuBuffer | None,
        k_entries: GpuBuffer | None, k_q_exp: GpuBuffer | None,
        W_out: GpuBuffer, M: int, K: int, group_size: int, flag: int
    ) -> None:
        self._launch(
            "gpu_sl_v2_dequant_bf16", (M, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(w_pk.ptr.value),
             ctypes.c_uint64(w_aux.ptr.value if w_aux is not None else 0),
             ctypes.c_uint64(scales_fp16.ptr.value),
             ctypes.c_uint64(k_row_ptr.ptr.value if k_row_ptr is not None else 0),
             ctypes.c_uint64(k_tile_cnt.ptr.value if k_tile_cnt is not None else 0),
             ctypes.c_uint64(k_entries.ptr.value if k_entries is not None else 0),
             ctypes.c_uint64(k_q_exp.ptr.value if k_q_exp is not None else 0),
             ctypes.c_uint64(W_out.ptr.value),
             ctypes.c_int32(M), ctypes.c_int32(K), ctypes.c_int32(group_size), ctypes.c_int32(flag)],
        )

    def grouped_int4_dequant_bf16_ptr(
        self, w_ptr: int, s_ptr: int, z_ptr: int, has_zero: int, W_out: GpuBuffer,
        M: int, K: int, group_size: int
    ) -> None:
        n_bytes = M * (K >> 1)
        self._launch(
            "gpu_grouped_int4_dequant_bf16", (_ceil_div(n_bytes, 256), 1, 1), (256, 1, 1),
            [ctypes.c_uint64(w_ptr), ctypes.c_uint64(s_ptr), ctypes.c_uint64(z_ptr),
             ctypes.c_uint64(W_out.ptr.value), ctypes.c_int32(M), ctypes.c_int32(K),
             ctypes.c_int32(group_size), ctypes.c_int32(has_zero)],
        )

    def copy_cols_f32(self, src: GpuBuffer, dst: GpuBuffer, T: int, vn: int, V: int, v0: int) -> None:
        self._launch(
            "gpu_copy_cols_f32", (_ceil_div(vn, 256), T, 1), (256, 1, 1),
            [ctypes.c_uint64(src.ptr.value), ctypes.c_uint64(dst.ptr.value),
             ctypes.c_int32(T), ctypes.c_int32(vn), ctypes.c_int32(V), ctypes.c_int32(v0)],
        )

    def nll_from_logits(
        self, logits: GpuBuffer, targets: GpuBuffer, nll_out: GpuBuffer, T: int, V: int
    ) -> None:
        self._launch(
            "gpu_nll_from_logits_f32", (T, 1, 1), (256, 1, 1),
            [ctypes.c_uint64(logits.ptr.value), ctypes.c_uint64(targets.ptr.value),
             ctypes.c_uint64(nll_out.ptr.value), ctypes.c_int32(T), ctypes.c_int32(V)],
        )

    def rope_half_kv_write_sinktail_gqa(
        self, Q: GpuBuffer, K: GpuBuffer, V: GpuBuffer,
        K_sink: GpuBuffer, V_sink: GpuBuffer, K_tail: GpuBuffer, V_tail: GpuBuffer,
        cos_tab: GpuBuffer, sin_tab: GpuBuffer,
        T: int, start_pos: int, H: int, H_kv: int, Dh: int, max_T: int,
    ) -> None:
        self._launch(
            "gpu_rope_half_kv_write_sinktail_gqa", (T, H, 1), (64, 1, 1),
            [ctypes.c_uint64(Q.ptr.value), ctypes.c_uint64(K.ptr.value), ctypes.c_uint64(V.ptr.value),
             ctypes.c_uint64(K_sink.ptr.value), ctypes.c_uint64(V_sink.ptr.value),
             ctypes.c_uint64(K_tail.ptr.value), ctypes.c_uint64(V_tail.ptr.value),
             ctypes.c_uint64(cos_tab.ptr.value), ctypes.c_uint64(sin_tab.ptr.value),
             ctypes.c_int32(T), ctypes.c_int32(start_pos), ctypes.c_int32(H),
             ctypes.c_int32(H_kv), ctypes.c_int32(Dh), ctypes.c_int32(max_T)],
        )

    def kv_kivi_retire(
        self, K_tail: GpuBuffer, V_tail: GpuBuffer,
        K_data: GpuBuffer, K_meta: GpuBuffer, V_data: GpuBuffer, V_meta: GpuBuffer,
        direct_pos: int, H_kv: int, Dh: int, k_bits: int, k_gs: int, v_bits: int, v_gs: int, max_blocks: int,
    ) -> None:
        self._launch(
            "gpu_kv_kivi_retire", (H_kv, 1, 1), (128, 1, 1),
            [ctypes.c_uint64(K_tail.ptr.value), ctypes.c_uint64(V_tail.ptr.value),
             ctypes.c_uint64(K_data.ptr.value), ctypes.c_uint64(K_meta.ptr.value),
             ctypes.c_uint64(V_data.ptr.value), ctypes.c_uint64(V_meta.ptr.value),
             ctypes.c_uint64(0), ctypes.c_int32(direct_pos), ctypes.c_int32(H_kv), ctypes.c_int32(Dh),
             ctypes.c_int32(k_bits), ctypes.c_int32(k_gs), ctypes.c_int32(v_bits), ctypes.c_int32(v_gs),
             ctypes.c_int32(max_blocks)],
        )

    def kv_factored_retire(
        self, K_tail: GpuBuffer, V_tail: GpuBuffer,
        kv_bufs: list[GpuBuffer | None], direct_pos: int, H_kv: int, Dh: int, r: int, sp_max: int, max_blocks: int,
    ) -> None:
        ptrs = [ctypes.c_uint64(b.ptr.value if b is not None else 0) for b in kv_bufs]
        self._launch(
            "gpu_kv_factored_retire", (H_kv, 2, 1), (128, 1, 1),
            [ctypes.c_uint64(K_tail.ptr.value), ctypes.c_uint64(V_tail.ptr.value), *ptrs,
             ctypes.c_uint64(0), ctypes.c_int32(direct_pos), ctypes.c_int32(H_kv), ctypes.c_int32(Dh),
             ctypes.c_int32(r), ctypes.c_int32(sp_max), ctypes.c_int32(max_blocks)],
        )

    def gqa_prefill_kv_kivi(
        self, Q: GpuBuffer, K_sink: GpuBuffer, V_sink: GpuBuffer, K_tail: GpuBuffer, V_tail: GpuBuffer,
        K_data: GpuBuffer, K_meta: GpuBuffer, V_data: GpuBuffer, V_meta: GpuBuffer, O: GpuBuffer,
        T_q: int, start_pos: int, H: int, H_kv: int, Dh: int, k_bits: int, k_gs: int, v_bits: int, v_gs: int,
    ) -> None:
        self._launch(
            "gpu_gqa_prefill_kv_kivi", (_ceil_div(T_q, 4), H, 1), (128, 1, 1),
            [ctypes.c_uint64(Q.ptr.value), ctypes.c_uint64(K_sink.ptr.value), ctypes.c_uint64(V_sink.ptr.value),
             ctypes.c_uint64(K_tail.ptr.value), ctypes.c_uint64(V_tail.ptr.value),
             ctypes.c_uint64(K_data.ptr.value), ctypes.c_uint64(K_meta.ptr.value),
             ctypes.c_uint64(V_data.ptr.value), ctypes.c_uint64(V_meta.ptr.value),
             ctypes.c_uint64(O.ptr.value), ctypes.c_int32(T_q), ctypes.c_int32(start_pos),
             ctypes.c_int32(H), ctypes.c_int32(H_kv), ctypes.c_int32(Dh),
             ctypes.c_int32(k_bits), ctypes.c_int32(k_gs), ctypes.c_int32(v_bits), ctypes.c_int32(v_gs),
             ctypes.c_float(float(Dh) ** -0.5)],
        )

    def gqa_prefill_kv_factored(
        self, Q: GpuBuffer, K_sink: GpuBuffer, V_sink: GpuBuffer, K_tail: GpuBuffer, V_tail: GpuBuffer,
        kv_bufs: list[GpuBuffer | None], O: GpuBuffer,
        T_q: int, start_pos: int, H: int, H_kv: int, Dh: int, r: int, sp_max: int,
    ) -> None:
        ptrs = [ctypes.c_uint64(b.ptr.value if b is not None else 0) for b in kv_bufs]
        self._launch(
            "gpu_gqa_prefill_kv_factored", (_ceil_div(T_q, 4), H, 1), (128, 1, 1),
            [ctypes.c_uint64(Q.ptr.value), ctypes.c_uint64(K_sink.ptr.value), ctypes.c_uint64(V_sink.ptr.value),
             ctypes.c_uint64(K_tail.ptr.value), ctypes.c_uint64(V_tail.ptr.value), *ptrs,
             ctypes.c_uint64(O.ptr.value), ctypes.c_int32(T_q), ctypes.c_int32(start_pos),
             ctypes.c_int32(H), ctypes.c_int32(H_kv), ctypes.c_int32(Dh),
             ctypes.c_int32(r), ctypes.c_int32(sp_max), ctypes.c_float(float(Dh) ** -0.5)],
        )


_GPU_SINGLETON: TorusGpuBackend | None = None
_GPU_CHECKED: bool = False
_GPU_INIT_ERROR: str | None = None
_GPU_LOCK = threading.Lock()


def gpu_available() -> bool:
    """Return True if an NVIDIA GPU + `libcuda.so.1` + Clang NVPTX backend is live."""
    try:
        return get_gpu() is not None
    except Exception:
        return False


def get_gpu_error() -> str | None:
    """Return the initialization error message if `get_gpu()` returned None."""
    return _GPU_INIT_ERROR


def get_gpu() -> TorusGpuBackend | None:
    """Return the process-wide TORUS GPU backend singleton (or None if unavailable)."""
    global _GPU_SINGLETON, _GPU_CHECKED, _GPU_INIT_ERROR
    if not _GPU_CHECKED:
        with _GPU_LOCK:
            if not _GPU_CHECKED:
                _GPU_CHECKED = True
                try:
                    _GPU_SINGLETON = TorusGpuBackend(0)
                    _GPU_INIT_ERROR = None
                except Exception as exc:
                    _GPU_SINGLETON = None
                    _GPU_INIT_ERROR = f"{type(exc).__name__}: {exc}"
    return _GPU_SINGLETON
