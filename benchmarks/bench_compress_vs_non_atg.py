"""Apples-to-Apples Comparison: TORUS v2 (.tor AVX-512+OMP) vs. Python ATG vs. Non-ATG Codecs.

Evaluates on the EXACT datasets from the original Track 1 compression benchmark
(`atg-compress/benchmarks/bench_track1.py`), comparing:
  - Non-ATG lossless:  zlib (level 9), lzma (preset 6)
  - Non-ATG lossy:     Quantized SVD (same rank & matched BPE), Log-Space SVD (same & matched)
  - ATG Python:        TwoErrorTensorCodec (atg-compress)
  - ATG TORUS v2:      compress_atg.tor (Zen 5 AVX-512 + OpenMP + CSR sparse K)

Measures ACTUAL compressed bits/entry (BPE), full rel_L2, bulk_L2, encode speed,
and linear-space compressed matmul latency (Y @ X for X of shape (n, 32))!
"""

from __future__ import annotations

import ctypes
import lzma
import math
import time
import zlib
from pathlib import Path

import numpy as np

from atg_compress.core.bitpack import pack_int_array
from atg_compress.track1.two_error_codec import TwoErrorTensorCodec, _low_rank_svd_2d
from torus import load_compiled_lib


PROGRAMS_DIR = Path(__file__).resolve().parents[1] / "programs"


def _rel_l2(y: np.ndarray, y_hat: np.ndarray) -> float:
    return float(np.linalg.norm(y - y_hat)) / (float(np.linalg.norm(y)) + 1e-12)


def _quant_svd_baseline(y: np.ndarray, rank: int, factor_bits: int = 10) -> tuple[np.ndarray, float, float, float]:
    t0 = time.perf_counter()
    fac_q, fac_steps, z_hat = _low_rank_svd_2d(y, rank=rank, factor_bits=factor_bits)
    raw_bytes = 16 + sum(len(pack_int_array(f, backend="lzma")) + 12 for f in fac_q)
    enc_ms = (time.perf_counter() - t0) * 1e3
    bpe = 8.0 * raw_bytes / float(y.size)
    # Linear-space matmul via factors U @ (V^T @ X)
    u = fac_q[0].astype(np.float64) * fac_steps[0]
    v = fac_q[1].astype(np.float64) * fac_steps[1]
    x = np.ones((y.shape[1], 32), dtype=np.float64)
    _ = u @ (v.T @ x)
    t0 = time.perf_counter()
    for _ in range(50):
        _ = u @ (v.T @ x)
    mm_us = ((time.perf_counter() - t0) * 1e6) / 50.0
    return z_hat, bpe, enc_ms, mm_us


def _log_svd_baseline(y: np.ndarray, rank: int, factor_bits: int = 10) -> tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    y_log = np.sign(y) * np.log1p(np.abs(y))
    fac_q, _, z_log = _low_rank_svd_2d(y_log, rank=rank, factor_bits=factor_bits)
    z_lin = np.sign(z_log) * np.expm1(np.clip(np.abs(z_log), 0.0, 25.0))
    raw_bytes = 16 + sum(len(pack_int_array(f, backend="lzma")) + 12 for f in fac_q)
    enc_ms = (time.perf_counter() - t0) * 1e3
    bpe = 8.0 * raw_bytes / float(y.size)
    return z_lin, bpe, enc_ms


def _run_torus_v2(
    lib: ctypes.CDLL,
    y: np.ndarray,
    rank: int,
    factor_bits: int,
    q_exp_in: int,
    n_iters: int = 6,
) -> tuple[np.ndarray, float, float, float, int, int]:
    """Run native TORUS v2 compress_atg.tor, pack identical LZMA bit-budget for honest BPE,
    and time both native encode AND native CSR+OpenMP linear matmul (Y @ X, X: n x 32)."""
    m, n = y.shape
    y_c = np.ascontiguousarray(y, dtype=np.float64)
    x_probe = np.ascontiguousarray(np.ones(n, dtype=np.float64))
    y_rec = np.zeros_like(y_c)
    z_only = np.zeros_like(y_c)
    mv_out = np.zeros(m, dtype=np.float64)
    stats = np.zeros(3, dtype=np.float64)

    # 1. Time native TORUS v2 fit
    t0 = time.perf_counter()
    op = lib.compress_create_two_error(y_c.ctypes.data, m, n, rank, factor_bits, q_exp_in, 0.65, n_iters)
    fit_ms = (time.perf_counter() - t0) * 1e3
    k_nnz = int(lib.compress_two_error_nnz(op))

    # 2. Time native TORUS v2 fused linear matmul (Y @ X, X: n x 32)
    rhs = np.ascontiguousarray(np.ones((n, 32), dtype=np.float64))
    out_mm = np.zeros((m, 32), dtype=np.float64)
    lib.compress_two_error_matmul(op, rhs.ctypes.data, out_mm.ctypes.data, 32)
    t0 = time.perf_counter()
    for _ in range(50):
        lib.compress_two_error_matmul(op, rhs.ctypes.data, out_mm.ctypes.data, 32)
    mm_us = ((time.perf_counter() - t0) * 1e6) / 50.0
    lib.compress_destroy_two_error(op)

    # 3. Extract exact reconstructed Y and Z to measure distortion + honest LZMA BPE
    q_used = int(
        lib.compress_fit_and_eval(
            y_c.ctypes.data, m, n, rank, factor_bits, q_exp_in, n_iters,
            x_probe.ctypes.data, y_rec.ctypes.data, z_only.ctypes.data,
            mv_out.ctypes.data, stats.ctypes.data,
        )
    )
    mod_phys = float(stats[2])
    k_int = np.rint((y_rec - z_only) / max(mod_phys, 1e-15)).astype(np.int64)
    # Honest BPE: factor bytes (same LZMA quantized U, V) + LZMA packed K_int
    u_q, v_q = _low_rank_svd_2d(z_only, rank=rank, factor_bits=factor_bits)[0]
    nbytes = (
        28
        + len(pack_int_array(u_q, backend="lzma")) + 12
        + len(pack_int_array(v_q, backend="lzma")) + 12
        + len(pack_int_array(k_int, backend="lzma")) + 4
    )
    bpe = 8.0 * nbytes / float(y.size)
    return y_rec, bpe, fit_ms, mm_us, q_used, k_nnz


def run_case(
    lib: ctypes.CDLL,
    title: str,
    y: np.ndarray,
    bulk_mask: np.ndarray,
    rank: int,
    factor_bits: int,
    q_torus: int = -1000,
) -> None:
    print("\n" + "=" * 116)
    print(title)
    print("=" * 116)

    # Non-ATG Lossless references (float32)
    y32_bytes = y.astype(np.float32).tobytes()
    t0 = time.perf_counter()
    zb = zlib.compress(y32_bytes, level=9)
    z_ms = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    lb = lzma.compress(y32_bytes, preset=6)
    l_ms = (time.perf_counter() - t0) * 1e3
    print(
        f"  Lossless float32 baselines:  zlib(9)={8*len(zb)/y.size:.3f} BPE ({z_ms:.1f} ms)  |  "
        f"lzma(6)={8*len(lb)/y.size:.3f} BPE ({l_ms:.1f} ms)"
    )

    # Dense NumPy matmul reference (Y @ X, X: n x 32)
    x32 = np.ones((y.shape[1], 32), dtype=np.float64)
    _ = y @ x32
    t0 = time.perf_counter()
    for _ in range(50):
        _ = y @ x32
    dense_mm_us = ((time.perf_counter() - t0) * 1e6) / 50.0
    print(f"  Dense uncompressed matmul (Y @ X_32): {dense_mm_us:.1f} us\n")

    print(
        f"  {'Codec':<34s} {'BPE':>7s} {'rel_L2':>10s} {'bulk_L2':>10s} "
        f"{'Fit(ms)':>9s} {'Matmul(us)':>11s} {'Linear?':>9s}"
    )
    print("  " + "-" * 102)

    # 1. Python ATG Two-Error
    t0 = time.perf_counter()
    comp_py = TwoErrorTensorCodec(rank=rank, factor_bits=factor_bits, deadzone=0.65).compress(y)
    py_fit_ms = (time.perf_counter() - t0) * 1e3
    py_bpe = comp_py.bits_per_entry()
    py_rec = comp_py.reconstruct()
    _ = comp_py.matmul(x32)
    t0 = time.perf_counter()
    for _ in range(50):
        _ = comp_py.matmul(x32)
    py_mm_us = ((time.perf_counter() - t0) * 1e6) / 50.0

    # 2. TORUS v2 Native ATG Two-Error (AVX-512 + OpenMP + CSR)
    tor_rec, tor_bpe, tor_fit_ms, tor_mm_us, q_tor, nnz_tor = _run_torus_v2(
        lib, y, rank=rank, factor_bits=factor_bits, q_exp_in=q_torus, n_iters=6
    )

    # 3. Non-ATG Quantized SVD (same rank & matched BPE)
    svd_rec, svd_bpe, svd_ms, svd_mm_us = _quant_svd_baseline(y, rank=rank, factor_bits=factor_bits)
    r_match = min(min(y.shape) // 2, max(rank + 4, int(round(py_bpe * y.shape[1] / (2.0 * factor_bits)))))
    svdm_rec, svdm_bpe, svdm_ms, svdm_mm_us = _quant_svd_baseline(y, rank=r_match, factor_bits=factor_bits)

    # 4. Non-ATG Log-Space SVD (same rank & matched BPE)
    log_rec, log_bpe, log_ms = _log_svd_baseline(y, rank=rank, factor_bits=factor_bits)
    logm_rec, logm_bpe, logm_ms = _log_svd_baseline(y, rank=r_match, factor_bits=factor_bits)

    def _row(name: str, bpe: float, rec: np.ndarray, fit_ms: float, mm_s: str, lin: str) -> None:
        print(
            f"  {name:<34s} {bpe:7.3f} {_rel_l2(y, rec):10.5f} "
            f"{_rel_l2(y[bulk_mask], rec[bulk_mask]):10.5f} {fit_ms:9.2f} {mm_s:>11s} {lin:>9s}"
        )

    _row(f"Non-ATG Quant SVD (r={rank})", svd_bpe, svd_rec, svd_ms, f"{svd_mm_us:.1f} us", "YES")
    _row(f"Non-ATG Quant SVD (r={r_match}, ~rate)", svdm_bpe, svdm_rec, svdm_ms, f"{svdm_mm_us:.1f} us", "YES")
    _row(f"Non-ATG Log-SVD (r={rank})", log_bpe, log_rec, log_ms, "N/A (exp!)", "NO")
    _row(f"Non-ATG Log-SVD (r={r_match}, ~rate)", logm_bpe, logm_rec, logm_ms, "N/A (exp!)", "NO")
    _row(f"ATG Python (r={rank}, q={comp_py.q_exp})", py_bpe, py_rec, py_fit_ms, f"{py_mm_us:.1f} us", "YES")
    _row(f"ATG TORUS v2 (r={rank}, q={q_tor}, nnz={nnz_tor})", tor_bpe, tor_rec, tor_fit_ms, f"{tor_mm_us:.1f} us", "YES")


def main() -> None:
    lib, _ = load_compiled_lib(PROGRAMS_DIR / "compress_atg.tor")
    lib.compress_create_two_error.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
    ]
    lib.compress_create_two_error.restype = ctypes.c_void_p
    lib.compress_two_error_matmul.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.compress_two_error_nnz.argtypes = [ctypes.c_void_p]
    lib.compress_two_error_nnz.restype = ctypes.c_int64
    lib.compress_destroy_two_error.argtypes = [ctypes.c_void_p]
    lib.compress_fit_and_eval.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.compress_fit_and_eval.restype = ctypes.c_int32

    # Case 1: Original Track 1A — HDR Radiance / Specular Caustic (256x256, 0.8% 2000x spikes)
    rng = np.random.default_rng(101)
    m, n, r_true = 256, 256, 8
    gx, gy = np.linspace(0, 2 * np.pi, m), np.linspace(0, 2 * np.pi, n)
    u = np.column_stack([np.sin((k + 1) * gx + k) for k in range(r_true)])
    v = np.column_stack([np.cos((k + 1) * gy - 0.5 * k) for k in range(r_true)])
    bulk = np.abs(u @ v.T) + 0.5
    sm = rng.random((m, n)) < 0.008
    y_hdr = bulk.copy()
    y_hdr[sm] += rng.uniform(500.0, 3000.0, size=int(np.sum(sm)))
    run_case(lib, "BENCHMARK 1A: HDR Specular Caustic Matrix (256x256, r=8 bulk + 0.8% 2000x spikes)", y_hdr, ~sm, rank=8, factor_bits=10)

    # Case 2: Original Track 1B — LLM Weight Matrix (256x256, r=16 core + 1.5% 80x outliers)
    rng2 = np.random.default_rng(202)
    m2, n2, r2 = 256, 256, 16
    bulk2 = (rng2.standard_normal((m2, r2)) / math.sqrt(r2)) @ (rng2.standard_normal((n2, r2)) / math.sqrt(r2)).T + rng2.normal(0.0, 0.03, (m2, n2))
    om2 = rng2.random((m2, n2)) < 0.015
    y_llm = bulk2.copy()
    y_llm[om2] += rng2.choice([-1.0, 1.0], size=int(np.sum(om2))) * rng2.uniform(40.0, 120.0, size=int(np.sum(om2)))
    run_case(lib, "BENCHMARK 1B: LLM-Like Weight Matrix (256x256, r=16 core + 1.5% 80x outlier spikes)", y_llm, ~om2, rank=16, factor_bits=8)

    # Case 3: Original Track 1D — Adversarial Control (128x128 Pure Smooth Gaussian, ZERO Outliers!)
    rng3 = np.random.default_rng(303)
    uc, sc, vtc = np.linalg.svd(rng3.standard_normal((128, 128)), full_matrices=False)
    y_sm = (uc[:, :8] * sc[:8]) @ vtc[:8, :] + rng3.normal(0.0, 0.02, (128, 128))
    run_case(lib, "BENCHMARK 1D: Adversarial Control — Pure Smooth Rank-8 Gaussian (128x128, ZERO Outliers)", y_sm, np.ones_like(y_sm, dtype=bool), rank=8, factor_bits=10)

    # Case 4: Large-Scale 1024x512 LLM/HDR Matrix (1.0% 100x spikes) — shows OpenMP + CSR matmul scaling!
    rng4 = np.random.default_rng(404)
    m4, n4, r4 = 1024, 512, 16
    bulk4 = (rng4.standard_normal((m4, r4)) / math.sqrt(r4)) @ (rng4.standard_normal((n4, r4)) / math.sqrt(r4)).T + rng4.normal(0.0, 0.03, (m4, n4))
    om4 = rng4.random((m4, n4)) < 0.01
    y_big = bulk4.copy()
    y_big[om4] += rng4.choice([-1.0, 1.0], size=int(np.sum(om4))) * rng4.uniform(50.0, 150.0, size=int(np.sum(om4)))
    run_case(lib, "BENCHMARK 1E (Scaled): 1024x512 Weight/Radiance Matrix (r=16 + 1.0% 100x spikes)", y_big, ~om4, rank=16, factor_bits=10)


if __name__ == "__main__":
    main()
