"""Comprehensive Unit & Mathematical-Parity Tests for the 4+1 New TORUS v2 Domains.

Covers:
  1. Phase Unwrapping & Modulo-ADC Sensing (`sensing_atg.tor`)
  2. Quantized LLM Inference, Sec 8.2 vs. QuaRot FWHT & Lemma 16.2 (`llm_atg.tor`)
  3. Geo-Distributed Erasure Coding & LEO Satellite Mesh Storage (`storage_atg.tor`)
  4. Fast Geometric Basis Selection: Appendix B vs. MMR (`basis_atg.tor`)
  5. Verifiable Quantized Compute / SDC Detection (`sdc_verify_atg.tor`)
"""

from __future__ import annotations

import ctypes
import math
import unittest
from pathlib import Path

import numpy as np

from torus import load_compiled_lib
from torus.ast_nodes import TorusError
from torus.compiler import compile_source

PROGRAMS_DIR = Path(__file__).resolve().parents[1] / "programs"
F64P = ctypes.POINTER(ctypes.c_double)
I64P = ctypes.POINTER(ctypes.c_int64)


def _as_f64(arr: np.ndarray) -> tuple[np.ndarray, ctypes.POINTER(ctypes.c_double)]:
    c = np.ascontiguousarray(arr, dtype=np.float64)
    return c, c.ctypes.data_as(F64P)


def _as_i64(arr: np.ndarray) -> tuple[np.ndarray, ctypes.POINTER(ctypes.c_int64)]:
    c = np.ascontiguousarray(arr, dtype=np.int64)
    return c, c.ctypes.data_as(I64P)


def _wrap_mod(x: np.ndarray, m: float) -> np.ndarray:
    return x - m * np.rint(x / m)


def _centered_rmse(a: np.ndarray, b: np.ndarray) -> float:
    d = b - a
    d = d - np.mean(d)
    return float(np.sqrt(np.mean(d * d)))


class TestNewDomainsTorus(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sensing_lib, _ = load_compiled_lib(PROGRAMS_DIR / "sensing_atg.tor")
        cls.llm_lib, _ = load_compiled_lib(PROGRAMS_DIR / "llm_atg.tor")
        cls.storage_lib, _ = load_compiled_lib(PROGRAMS_DIR / "storage_atg.tor")
        cls.basis_lib, _ = load_compiled_lib(PROGRAMS_DIR / "basis_atg.tor")
        cls.sdc_lib, _ = load_compiled_lib(PROGRAMS_DIR / "sdc_verify_atg.tor")
        cls.compress_lib, _ = load_compiled_lib(PROGRAMS_DIR / "compress_atg.tor")

        # Signatures: sensing_atg
        cls.sensing_lib.sensing_unwrap_phase_2pi.argtypes = [F64P, F64P, I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32]
        cls.sensing_lib.sensing_unwrap_phase_2pi.restype = ctypes.c_double
        cls.sensing_lib.sensing_modulo_adc_recover.argtypes = [F64P, F64P, I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int64, ctypes.c_int32]
        cls.sensing_lib.sensing_modulo_adc_recover.restype = ctypes.c_double
        cls.sensing_lib.sensing_poisson_baseline.argtypes = [F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_double]
        cls.sensing_lib.sensing_poisson_baseline.restype = None
        cls.sensing_lib.sensing_itoh_baseline.argtypes = [F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_double]
        cls.sensing_lib.sensing_itoh_baseline.restype = None
        cls.sensing_lib.sensing_centered_rmse.argtypes = [F64P, F64P, ctypes.c_int64]
        cls.sensing_lib.sensing_centered_rmse.restype = ctypes.c_double

        # Signatures: llm_atg
        cls.llm_lib.llm_kv_create.argtypes = [F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32]
        cls.llm_lib.llm_kv_create.restype = ctypes.c_void_p
        cls.llm_lib.llm_kv_contract_matmul.argtypes = [ctypes.c_void_p, F64P, F64P, ctypes.c_int64]
        cls.llm_lib.llm_kv_contract_matmul.restype = None
        cls.llm_lib.llm_kv_reconstruct.argtypes = [ctypes.c_void_p, F64P]
        cls.llm_lib.llm_kv_reconstruct.restype = None
        cls.llm_lib.llm_kv_k_nnz.argtypes = [ctypes.c_void_p]
        cls.llm_lib.llm_kv_k_nnz.restype = ctypes.c_int64
        cls.llm_lib.llm_kv_destroy.argtypes = [ctypes.c_void_p]
        cls.llm_lib.llm_kv_destroy.restype = None
        cls.llm_lib.llm_split_encode.argtypes = [F64P, F64P, F64P, I64P, I64P, I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_double, ctypes.c_int64]
        cls.llm_lib.llm_split_encode.restype = ctypes.c_int64
        cls.llm_lib.llm_split_reconstruct.argtypes = [F64P, F64P, I64P, I64P, I64P, F64P, ctypes.c_int64, ctypes.c_int64]
        cls.llm_lib.llm_split_reconstruct.restype = None
        cls.llm_lib.llm_split_matmul.argtypes = [F64P, F64P, I64P, I64P, I64P, F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
        cls.llm_lib.llm_split_matmul.restype = None
        cls.llm_lib.llm_sec82_signed_perm.argtypes = [F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32]
        cls.llm_lib.llm_sec82_signed_perm.restype = None
        cls.llm_lib.llm_quarot_fwht_both.argtypes = [F64P, F64P, ctypes.c_int64, ctypes.c_int64]
        cls.llm_lib.llm_quarot_fwht_both.restype = None
        cls.llm_lib.llm_baseline_rtn.argtypes = [F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32]
        cls.llm_lib.llm_baseline_rtn.restype = None
        cls.llm_lib.llm_baseline_quarot.argtypes = [F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32]
        cls.llm_lib.llm_baseline_quarot.restype = None
        cls.llm_lib.llm_laurent_truncate.argtypes = [F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, F64P, F64P, F64P]
        cls.llm_lib.llm_laurent_truncate.restype = ctypes.c_double

        # Signatures: storage_atg
        cls.storage_lib.storage_code_entropies_fp.argtypes = [I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, F64P]
        cls.storage_lib.storage_code_entropies_fp.restype = None
        cls.storage_lib.storage_gaussian_cut_3d.argtypes = [F64P, ctypes.c_int64, F64P, ctypes.c_int32, F64P]
        cls.storage_lib.storage_gaussian_cut_3d.restype = ctypes.c_double
        cls.storage_lib.storage_eval_code_3d.argtypes = [F64P, I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, F64P]
        cls.storage_lib.storage_eval_code_3d.restype = ctypes.c_double
        cls.storage_lib.storage_encode_shards_fp.argtypes = [I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, I64P, ctypes.c_int64, I64P]
        cls.storage_lib.storage_encode_shards_fp.restype = None
        cls.storage_lib.storage_repair_directional_fp.argtypes = [I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, F64P, F64P, ctypes.c_int64, I64P, ctypes.c_int64, I64P, I64P, F64P]
        cls.storage_lib.storage_repair_directional_fp.restype = ctypes.c_int32

        cls.compress_lib.compress_gaussian_cut_2d.argtypes = [F64P, ctypes.c_int64, F64P, F64P]
        cls.compress_lib.compress_gaussian_cut_2d.restype = ctypes.c_double

        # Signatures: basis_atg
        cls.basis_lib.basis_select_logistic_matroid.argtypes = [F64P, F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.c_int64, I64P]
        cls.basis_lib.basis_select_logistic_matroid.restype = ctypes.c_double
        cls.basis_lib.basis_select_mmr.argtypes = [F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, I64P]
        cls.basis_lib.basis_select_mmr.restype = ctypes.c_double
        cls.basis_lib.basis_eval_logdet.argtypes = [F64P, ctypes.c_int64, ctypes.c_int64, I64P, ctypes.c_int64]
        cls.basis_lib.basis_eval_logdet.restype = ctypes.c_double

        # Signatures: sdc_verify_atg
        cls.sdc_lib.sdc_verify_int_gemm.argtypes = [I64P, I64P, I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
        cls.sdc_lib.sdc_verify_int_gemm.restype = ctypes.c_int32
        cls.sdc_lib.sdc_verify_fp_gemm.argtypes = [F64P, F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
        cls.sdc_lib.sdc_verify_fp_gemm.restype = ctypes.c_int32
        cls.sdc_lib.sdc_run_quant_gemm.argtypes = [F64P, F64P, I64P, I64P, I64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, F64P]
        cls.sdc_lib.sdc_run_quant_gemm.restype = None
        cls.sdc_lib.sdc_inject_i64.argtypes = [I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int64]
        cls.sdc_lib.sdc_inject_i64.restype = ctypes.c_int64
        cls.sdc_lib.sdc_inject_f64.argtypes = [F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_double, ctypes.c_int64]
        cls.sdc_lib.sdc_inject_f64.restype = ctypes.c_int64

    # ------------------------------------------------------------------
    # 1. Phase Unwrapping & Modulo-ADC Sensing
    # ------------------------------------------------------------------
    def test_01_sensing_noisy_and_fault_unwrapping(self) -> None:
        rng = np.random.default_rng(11)
        m, n = 64, 64
        x = np.linspace(-1.0, 1.0, m)
        t = np.linspace(-1.0, 1.0, n)

        # (A) Heavy-noise smooth low-rank phase field (MRI / InSAR)
        true_phase = (
            14.0 * np.outer(x, np.ones(n))
            + 12.0 * np.outer(np.ones(m), t)
            + 8.0 * np.outer(np.sin(2.0 * x), np.cos(2.0 * t))
        )
        wrapped_noisy = _wrap_mod(true_phase + rng.normal(0.0, 0.65, size=(m, n)), 2.0 * math.pi)
        w_buf, w_p = _as_f64(wrapped_noisy)
        z_out, z_p = _as_f64(np.zeros((m, n)))
        k_out, k_p = _as_i64(np.zeros((m, n), dtype=np.int64))
        p_out, p_p = _as_f64(np.zeros((m, n)))
        i_out, i_p = _as_f64(np.zeros((m, n)))

        self.sensing_lib.sensing_poisson_baseline(w_p, p_p, m, n, 2.0 * math.pi)
        self.sensing_lib.sensing_itoh_baseline(w_p, i_p, m, n, 2.0 * math.pi)
        self.sensing_lib.sensing_unwrap_phase_2pi(w_p, z_p, k_p, m, n, 4, 20, 2)

        rmse_atg = _centered_rmse(true_phase, z_out)
        rmse_pois = _centered_rmse(true_phase, p_out)
        rmse_itoh = _centered_rmse(true_phase, i_out)
        # Oracle rank-4 SVD on 64x64 at sigma=0.65 is ~0.261 rad; verify near-oracle + 99.5%+ exact wraps!
        self.assertLess(rmse_atg, 0.28)
        self.assertLess(rmse_atg, rmse_pois * 0.4)
        self.assertLess(rmse_atg, rmse_itoh * 0.2)
        k_true = np.rint((true_phase - wrapped_noisy) / (2.0 * math.pi)).astype(np.int64)
        dk = k_out - k_true
        dk -= int(np.median(dk))
        self.assertGreater(float(np.mean(dk == 0)), 0.995)

        # Verify OpenMP centered_rmse helper matches NumPy
        t_buf, t_p = _as_f64(true_phase)
        c_rmse = self.sensing_lib.sensing_centered_rmse(t_p, z_p, m * n)
        self.assertAlmostEqual(c_rmse, rmse_atg, places=10)

        # (B) Sharp 3.5*pi tectonic shear fault (spatially modulated slip, breaking 2*pi gauge symmetry)
        fault_step = np.where(np.arange(m) >= m // 2, 3.5 * math.pi, 0.0) * (1.0 + 0.3 * np.sin(3.0 * x))
        time_ramp = np.linspace(0.05, 1.0, n)
        true_fault = (
            np.outer(fault_step, time_ramp)
            + 5.0 * np.outer(np.sin(2.5 * x), np.cos(1.5 * t))
            + 6.0 * np.outer(x, np.ones(n))
        )
        wrapped_fault = _wrap_mod(true_fault + rng.normal(0.0, 0.25, size=(m, n)), 2.0 * math.pi)
        wf_buf, wf_p = _as_f64(wrapped_fault)
        zf_out, zf_p = _as_f64(np.zeros((m, n)))
        kf_out, kf_p = _as_i64(np.zeros((m, n), dtype=np.int64))
        pf_out, pf_p = _as_f64(np.zeros((m, n)))

        self.sensing_lib.sensing_poisson_baseline(wf_p, pf_p, m, n, 2.0 * math.pi)
        self.sensing_lib.sensing_unwrap_phase_2pi(wf_p, zf_p, kf_p, m, n, 4, 20, 2)

        rmse_fault_atg = _centered_rmse(true_fault, zf_out)
        rmse_fault_pois = _centered_rmse(true_fault, pf_out)
        self.assertLess(rmse_fault_atg, 0.15)
        self.assertGreater(rmse_fault_pois, 1.5)  # Poisson breaks across the 3.5*pi fault!

    def test_02_sensing_modulo_adc_unlimited_dynamic_range(self) -> None:
        rng = np.random.default_rng(22)
        m, n = 48, 48
        u = np.linspace(-1.0, 1.0, m)
        v = np.linspace(-1.0, 1.0, n)
        # 60x dynamic range HDR signal measured modulo 2^0 = 1.0!
        hdr_true = 18.0 * np.outer(np.exp(-2.0 * u * u), np.cos(1.5 * v)) + 10.0 * np.outer(u, v)
        wrapped_adc = _wrap_mod(hdr_true + rng.normal(0.0, 0.04, size=(m, n)), 1.0)
        w_buf, w_p = _as_f64(wrapped_adc)
        z_out, z_p = _as_f64(np.zeros((m, n)))
        k_out, k_p = _as_i64(np.zeros((m, n), dtype=np.int64))

        self.sensing_lib.sensing_modulo_adc_recover(w_p, z_p, k_p, m, n, 0, 4, 20)
        self.assertLess(_centered_rmse(hdr_true, z_out), 0.03)
        self.assertGreater(int(np.max(np.abs(k_out))), 10)  # Multi-wrap > 10x ADC ceiling recovered!

    # ------------------------------------------------------------------
    # 2. Quantized LLM Inference, Sec 8.2 vs. QuaRot & Lemma 16.2
    # ------------------------------------------------------------------
    def test_03_llm_kv_and_split_lattice_quant(self) -> None:
        rng = np.random.default_rng(33)
        # (A) Low-rank KV-cache with 80x attention-sink / outlier spikes
        seq, d = 128, 128
        U = rng.normal(0.0, 0.35, size=(seq, 8))
        V = rng.normal(0.0, 0.35, size=(d, 8))
        kv = U @ V.T
        # Inject 1% extreme 80x attention-sink outliers
        n_out = int(0.01 * seq * d)
        oi = rng.integers(0, seq, size=n_out)
        oj = rng.integers(0, d, size=n_out)
        kv[oi, oj] += rng.choice([-1.0, 1.0], size=n_out) * 80.0

        kv_buf, kv_p = _as_f64(kv)
        op = self.llm_lib.llm_kv_create(kv_p, seq, d, 10, 8, -1, 0.65, 8)
        self.assertTrue(bool(op))
        try:
            nnz = self.llm_lib.llm_kv_k_nnz(op)
            self.assertGreater(nnz, int(n_out * 0.8))
            recon, r_p = _as_f64(np.zeros((seq, d)))
            self.llm_lib.llm_kv_reconstruct(op, r_p)
            rel_atg = float(np.linalg.norm(kv - recon) / np.linalg.norm(kv))

            # Compare fused matmul against reconstructed matmul
            X = rng.normal(0.0, 1.0, size=(d, 16))
            x_buf, x_p = _as_f64(X)
            y_fused, yf_p = _as_f64(np.zeros((seq, 16)))
            self.llm_lib.llm_kv_contract_matmul(op, x_p, yf_p, 16)
            self.assertLess(float(np.max(np.abs(y_fused - (recon @ X)))), 1e-10)

            # RTN INT4 baseline gets crushed by 80x outliers
            rtn_out, rtn_p = _as_f64(np.zeros((seq, d)))
            self.llm_lib.llm_baseline_rtn(kv_p, rtn_p, seq, d, 4, 1)
            rel_rtn = float(np.linalg.norm(kv - rtn_out) / np.linalg.norm(kv))
            self.assertLess(rel_atg, rel_rtn * 0.25)
        finally:
            self.llm_lib.llm_kv_destroy(op)

        # (B) Compile-time @theorem21 check rejects impossible rank R=4 for a shared-index tensor
        #     with source_rank=24, b=8, q=4 (requires explicit shared_index=true precondition).
        bad_src = """
@theorem21(source_rank=24, eps=0.05, shared_index=true)
export fn bad_kv(op: two_error<4, 8, 4>, x: f64[], out: f64[], k: i64) -> void {
    two_error_matmul(op, x, out, k);
}
"""
        with self.assertRaises(TorusError):
            compile_source(bad_src, shared=True)

        # (C) Full-Rank Two-Error Split-Lattice INT4 Weight Quantizer vs. RTN & QuaRot INT4!
        m, n = 256, 256
        W = rng.normal(0.0, 1.0, size=(m, n))
        # Inject 1% 60x outlier channels/entries into a FULL-RANK weight matrix
        mask_out = rng.random((m, n)) < 0.01
        W[mask_out] += rng.choice([-1.0, 1.0], size=int(mask_out.sum())) * 60.0

        w_buf, w_p = _as_f64(W)
        zq, zq_p = _as_f64(np.zeros((m, n)))
        scales, sc_p = _as_f64(np.zeros(m + 1))
        rp, rp_p = _as_i64(np.zeros(m + 1, dtype=np.int64))
        ci, ci_p = _as_i64(np.zeros(m * n // 4, dtype=np.int64))
        kv_arr, kv_arr_p = _as_i64(np.zeros(m * n // 4, dtype=np.int64))
        nnz = self.llm_lib.llm_split_encode(w_p, zq_p, sc_p, rp_p, ci_p, kv_arr_p, m, n, 4, 0.55, m * n // 4)
        self.assertGreater(nnz, 400)
        self.assertLess(nnz, int(m * n * 0.03))

        w_hat, wh_p = _as_f64(np.zeros((m, n)))
        self.llm_lib.llm_split_reconstruct(zq_p, sc_p, rp_p, ci_p, kv_arr_p, wh_p, m, n)
        rel_split = float(np.linalg.norm(W - w_hat) / np.linalg.norm(W))

        # Verify fused split-lattice GEMM matches reconstructed W_hat @ X
        X2 = rng.normal(0.0, 1.0, size=(n, 16))
        x2_buf, x2_p = _as_f64(X2)
        y_sp, ysp_p = _as_f64(np.zeros((m, 16)))
        self.llm_lib.llm_split_matmul(zq_p, sc_p, rp_p, ci_p, kv_arr_p, x2_p, ysp_p, m, n, 16)
        self.assertLess(float(np.max(np.abs(y_sp - (w_hat @ X2)))), 1e-10)

        w_rtn, wr_p = _as_f64(np.zeros((m, n)))
        w_qr, wq_p = _as_f64(np.zeros((m, n)))
        self.llm_lib.llm_baseline_rtn(w_p, wr_p, m, n, 4, 1)
        self.llm_lib.llm_baseline_quarot(w_p, wq_p, m, n, 4, 1)
        rel_rtn = float(np.linalg.norm(W - w_rtn) / np.linalg.norm(W))
        rel_qr = float(np.linalg.norm(W - w_qr) / np.linalg.norm(W))
        self.assertLess(rel_split, rel_rtn * 0.3)
        self.assertLess(rel_split, rel_qr * 0.35)

    def test_04_llm_sec82_fwht_and_laurent_lemma162(self) -> None:
        rng = np.random.default_rng(44)
        # (A) Sec 8.2 Signed Perm exact integer isometry & QuaRot FWHT exact orthogonal self-inverse
        m, n = 64, 64
        A_int = rng.integers(-100, 101, size=(m, n)).astype(np.float64)
        a_buf, a_p = _as_f64(A_int)
        p_out, p_p = _as_f64(np.zeros((m, n)))
        inv_out, inv_p = _as_f64(np.zeros((m, n)))
        self.llm_lib.llm_sec82_signed_perm(a_p, p_p, m, n, 777, 0)
        self.assertEqual(float(np.max(np.abs(p_out - np.rint(p_out)))), 0.0)  # Exact integers!
        self.llm_lib.llm_sec82_signed_perm(p_p, inv_p, m, n, 777, 1)
        self.assertEqual(float(np.max(np.abs(inv_out - A_int))), 0.0)  # Bit-exact inverse!

        fw1, fw1_p = _as_f64(np.zeros((m, n)))
        fw2, fw2_p = _as_f64(np.zeros((m, n)))
        self.llm_lib.llm_quarot_fwht_both(a_p, fw1_p, m, n)
        self.llm_lib.llm_quarot_fwht_both(fw1_p, fw2_p, m, n)
        self.assertLess(float(np.max(np.abs(fw2 - A_int))), 1e-11)

        # (B) Lemma 16.2 Exact Laurent-Polynomial Multi-Radix Truncation + Python Parity!
        U = rng.normal(0.0, 1.5, size=(24, 6))
        V = rng.normal(0.0, 1.5, size=(20, 6))
        u_buf, u_p = _as_f64(U)
        v_buf, v_p = _as_f64(V)
        zt, zt_p = _as_f64(np.zeros((24, 20)))
        zi, zi_p = _as_f64(np.zeros((24, 20)))
        zf, zf_p = _as_f64(np.zeros((24, 20)))

        interp_err = self.llm_lib.llm_laurent_truncate(u_p, v_p, 24, 20, 6, 4, 4, zt_p, zi_p, zf_p)
        self.assertLess(interp_err, 1e-11)
        # Verify Z_trunc lies EXACTLY on 2^-4 Z (zero denominator blowup!)
        scaled_zt = zt * 16.0
        self.assertLess(float(np.max(np.abs(scaled_zt - np.rint(scaled_zt)))), 1e-12)

        # Cross-check exact numerical parity against atg-compress Python reference!
        try:
            from atg_compress.track1.laurent_trunc import laurent_radix_truncate

            py_res = laurent_radix_truncate(U, V, frac_bits_s=4, trunc_bits_b=4)
            self.assertLess(float(np.max(np.abs(zt - py_res.z_truncated))), 1e-12)
            self.assertLess(float(np.max(np.abs(zi - py_res.z_interpolated))), 1e-11)
            self.assertLess(float(np.max(np.abs(zf - py_res.z_full_rounded))), 1e-12)
        except ImportError:
            pass

    # ------------------------------------------------------------------
    # 3. Geo-Distributed Erasure Coding & LEO Satellite Mesh Storage
    # ------------------------------------------------------------------
    def test_05_storage_appendix_a_and_lemma_a4(self) -> None:
        prime_p = 251
        k, m = 4, 6
        # (6, 4) Reed-Solomon Vandermonde MDS generator over F_251
        G = np.array([[pow(j + 1, a, prime_p) for j in range(m)] for a in range(k)], dtype=np.int64)
        g_buf, g_p = _as_i64(G)
        f_mask, f_p = _as_f64(np.zeros(1 << m))
        self.storage_lib.storage_code_entropies_fp(g_p, k, m, prime_p, f_p)

        log2p = math.log2(prime_p)
        for mask in range(1 << m):
            pop = bin(mask).count("1")
            expected = min(pop, k) * log2p
            self.assertAlmostEqual(float(f_mask[mask]), expected, places=10)

        # Verify 3D Gaussian-Cut exact match with 2D angular-chamber integral on planar points!
        pts_2d = np.array([[0.0, 0.0], [10.0, 2.0], [22.0, -4.0], [5.0, 15.0], [18.0, 12.0], [-6.0, 9.0]], dtype=np.float64)
        pts_3d = np.column_stack([pts_2d, np.zeros(m, dtype=np.float64)])
        p2_buf, p2_p = _as_f64(pts_2d)
        p3_buf, p3_p = _as_f64(pts_3d)
        g2_out, g2_p = _as_f64(np.zeros((m, 2)))
        g3_out, g3_p = _as_f64(np.zeros((m, 3)))

        h_2d = self.compress_lib.compress_gaussian_cut_2d(p2_p, m, f_p, g2_p)
        h_3d = self.storage_lib.storage_gaussian_cut_3d(p3_p, m, f_p, 8192, g3_p)
        self.assertLess(abs(h_3d - h_2d) / h_2d, 2e-3)

        # Verify exact zero-sum translation invariance of 3D Gaussian-Cut!
        self.assertLess(float(np.max(np.abs(np.sum(g3_out, axis=0)))), 1e-11)
        pts_shifted = pts_3d + np.array([1234.5, -567.8, 910.1])
        ps_buf, ps_p = _as_f64(pts_shifted)
        gs_out, gs_p = _as_f64(np.zeros((m, 3)))
        h_shifted = self.storage_lib.storage_gaussian_cut_3d(ps_p, m, f_p, 8192, gs_p)
        self.assertLess(abs(h_shifted - h_3d), 1e-10)

        # Verify Lemma A.4 direction-agnostic successive-digit shard recovery over F_251!
        rng = np.random.default_rng(55)
        shard_len = 2048
        msg = rng.integers(0, prime_p, size=(k, shard_len), dtype=np.int64)
        msg_buf, msg_p = _as_i64(msg)
        shards_true, st_p = _as_i64(np.zeros((m, shard_len), dtype=np.int64))
        self.storage_lib.storage_encode_shards_fp(g_p, k, m, prime_p, msg_p, shard_len, st_p)

        leo_3d = rng.normal(0.0, 50.0, size=(m, 3))
        l3_buf, l3_p = _as_f64(leo_3d)
        for trial in range(15):
            # Erase 2 random nodes (leaving 4 surviving out of 6) & pick arbitrary 3D sweep direction!
            erased = rng.choice(m, size=2, replace=False)
            alive_mask = ((1 << m) - 1) ^ (1 << int(erased[0])) ^ (1 << int(erased[1]))
            shards_corrupt = shards_true.copy()
            shards_corrupt[erased, :] = 0  # Completely wiped!
            sc_buf, sc_p = _as_i64(shards_corrupt)
            rec_out, rec_p = _as_i64(np.zeros((m, shard_len), dtype=np.int64))
            used_out, used_p = _as_i64(np.zeros(k, dtype=np.int64))
            cost_out, cost_p = _as_f64(np.zeros(2))
            dir_v, dir_p = _as_f64(rng.normal(0.0, 1.0, size=3))

            status = self.storage_lib.storage_repair_directional_fp(
                g_p, k, m, prime_p, l3_p, dir_p, alive_mask, sc_p, shard_len, rec_p, used_p, cost_p
            )
            self.assertEqual(status, 0)
            self.assertTrue(np.array_equal(rec_out, shards_true))  # Bit-exact!
            self.assertGreater(float(cost_out[0]), 0.0)

        # Rank-deficient erasure (only 3 nodes alive for k=4) must cleanly return -1!
        dir_v, dir_p = _as_f64(np.array([1.0, 0.0, 0.0]))
        sc_buf, sc_p = _as_i64(shards_true)
        rec_out, rec_p = _as_i64(np.zeros((m, shard_len), dtype=np.int64))
        used_out, used_p = _as_i64(np.zeros(k, dtype=np.int64))
        cost_out, cost_p = _as_f64(np.zeros(2))
        bad_status = self.storage_lib.storage_repair_directional_fp(
            g_p, k, m, prime_p, l3_p, dir_p, 0b000111, sc_p, shard_len, rec_p, used_p, cost_p
        )
        self.assertEqual(bad_status, -1)

    # ------------------------------------------------------------------
    # 4. Fast Geometric Basis Selection (Appendix B Theorem B.1 vs. MMR)
    # ------------------------------------------------------------------
    def test_06_basis_appendix_b_vs_mmr(self) -> None:
        rng = np.random.default_rng(66)
        r, s, k, dim = 16, 400, 12, 3
        # Build clustered embeddings (simulating redundant RAG chunks / sensor clusters)
        centers = rng.normal(0.0, 1.0, size=(r, 20))
        assign = rng.integers(0, 20, size=s)
        V = centers[:, assign] + rng.normal(0.0, 0.12, size=(r, s))
        V /= np.linalg.norm(V, axis=0, keepdims=True) + 1e-12
        pts = rng.normal(0.0, 1.0, size=(s, dim))
        # High relevance concentrated in a few redundant clusters + diverse items
        scores = np.where(assign < 4, 0.95, 0.70) + rng.normal(0.0, 0.04, size=s)

        v_buf, v_p = _as_f64(V)
        p_buf, p_p = _as_f64(pts)
        s_buf, s_p = _as_f64(scores)
        idx_atg, ia_p = _as_i64(np.zeros(k, dtype=np.int64))
        idx_atg2, ia2_p = _as_i64(np.zeros(k, dtype=np.int64))
        idx_mmr, im_p = _as_i64(np.zeros(k, dtype=np.int64))

        ld_atg = self.basis_lib.basis_select_logistic_matroid(v_p, p_p, s_p, r, s, dim, k, 0.25, 1.0, 16, 42, ia_p)
        ld_atg2 = self.basis_lib.basis_select_logistic_matroid(v_p, p_p, s_p, r, s, dim, k, 0.25, 1.0, 16, 42, ia2_p)
        ld_mmr = self.basis_lib.basis_select_mmr(v_p, s_p, r, s, k, 0.7, im_p)

        # Deterministic reproducibility & distinct valid indices
        self.assertTrue(np.array_equal(idx_atg, idx_atg2))
        self.assertAlmostEqual(ld_atg, ld_atg2, places=12)
        self.assertEqual(len(set(idx_atg.tolist())), k)
        # Exact logdet consistency
        ld_check = self.basis_lib.basis_eval_logdet(v_p, r, s, ia_p, k)
        self.assertAlmostEqual(ld_atg, ld_check, places=11)
        # Strictly superior exterior-power geometric diversity (volume) over pairwise MMR!
        self.assertGreater(ld_atg, ld_mmr)

    # ------------------------------------------------------------------
    # 5. Verifiable Quantized Compute / Silent Data Corruption (SDC)
    # ------------------------------------------------------------------
    def test_07_sdc_verifiable_quantized_compute(self) -> None:
        rng = np.random.default_rng(77)
        m, d, n = 128, 128, 128
        A_f = rng.normal(0.0, 1.0, size=(m, d))
        B_f = rng.normal(0.0, 1.0, size=(d, n))
        af_buf, af_p = _as_f64(A_f)
        bf_buf, bf_p = _as_f64(B_f)
        ai_buf, ai_p = _as_i64(np.zeros((m, d), dtype=np.int64))
        bi_buf, bi_p = _as_i64(np.zeros((d, n), dtype=np.int64))
        ci_buf, ci_p = _as_i64(np.zeros((m, n), dtype=np.int64))
        cf_buf, cf_p = _as_f64(np.zeros((m, n)))
        sc_buf, sc_p = _as_f64(np.zeros(2))

        self.sdc_lib.sdc_run_quant_gemm(af_p, bf_p, ai_p, bi_p, ci_p, cf_p, m, d, n, 8, sc_p)

        # (A) Clean INT8 GEMM passes @verify(crt, probes=6) and @verify(rademacher, probes=16)!
        self.assertEqual(self.sdc_lib.sdc_verify_int_gemm(ai_p, bi_p, ci_p, m, d, n), 1)
        self.assertEqual(self.sdc_lib.sdc_verify_fp_gemm(af_p, bf_p, cf_p, m, d, n), 1)

        # (B) ALL 4 hardware SDC fault types caught 100% by @verify(crt)!
        for fault_type in (1, 2, 3, 4):
            ci_bad = ci_buf.copy()
            cib_buf, cib_p = _as_i64(ci_bad)
            self.sdc_lib.sdc_inject_i64(cib_p, m, n, fault_type, 1000 + fault_type)
            self.assertEqual(
                self.sdc_lib.sdc_verify_int_gemm(ai_p, bi_p, cib_p, m, d, n),
                0,
                f"CRT failed to catch fault_type={fault_type}",
            )

        # (C) FP exponent bit-flip, warp dropout, and 6% drift caught by @verify(rademacher)!
        fp_scale = float(np.std(cf_buf))
        for fault_type in (1, 2, 3):
            cf_bad = cf_buf.copy()
            cfb_buf, cfb_p = _as_f64(cf_bad)
            self.sdc_lib.sdc_inject_f64(cfb_p, m, n, fault_type, fp_scale, 2000 + fault_type)
            self.assertEqual(
                self.sdc_lib.sdc_verify_fp_gemm(af_p, bf_p, cfb_p, m, d, n),
                0,
                f"Rademacher failed to catch FP fault_type={fault_type}",
            )


if __name__ == "__main__":
    unittest.main()
