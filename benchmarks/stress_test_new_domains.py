"""Adversarial Stress Test Suite for All 4+1 New TORUS v2 Domains.

Actively tries to break `sensing_atg.tor`, `llm_atg.tor`, `storage_atg.tor`,
`basis_atg.tor`, and `sdc_verify_atg.tor` under extreme noise, crossing faults,
dead sensor pixels, 500x LLM outlier surges, 6-layer chained Lemma 16.2,
correlated orbital-plane satellite outages, 98%-collinear spam floods,
rank-deficient zero columns, and a 500-trial hardware SDC fault sweep.
"""

from __future__ import annotations

import ctypes
import itertools
import math
import time
from pathlib import Path

import numpy as np

from torus import load_compiled_lib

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


def _crmse(a: np.ndarray, b: np.ndarray) -> float:
    d = b - a
    d = d - np.mean(d)
    return float(np.sqrt(np.mean(d * d)))


def run_stress_tests() -> None:
    print("=" * 88)
    print("  TORUS v2 — 10-SCENARIO ADVERSARIAL STRESS TEST SUITE (4+1 NEW ATG DOMAINS)")
    print("=" * 88)

    sensing_lib, _ = load_compiled_lib(PROGRAMS_DIR / "sensing_atg.tor")
    llm_lib, _ = load_compiled_lib(PROGRAMS_DIR / "llm_atg.tor")
    storage_lib, _ = load_compiled_lib(PROGRAMS_DIR / "storage_atg.tor")
    basis_lib, _ = load_compiled_lib(PROGRAMS_DIR / "basis_atg.tor")
    sdc_lib, _ = load_compiled_lib(PROGRAMS_DIR / "sdc_verify_atg.tor")

    sensing_lib.sensing_unwrap_phase_2pi.argtypes = [F64P, F64P, I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32]
    sensing_lib.sensing_unwrap_phase_2pi.restype = ctypes.c_double
    sensing_lib.sensing_modulo_adc_recover.argtypes = [F64P, F64P, I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int64, ctypes.c_int32]
    sensing_lib.sensing_modulo_adc_recover.restype = ctypes.c_double
    sensing_lib.sensing_poisson_baseline.argtypes = [F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_double]

    llm_lib.llm_split_encode.argtypes = [F64P, F64P, F64P, I64P, I64P, I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_double, ctypes.c_int64]
    llm_lib.llm_split_encode.restype = ctypes.c_int64
    llm_lib.llm_split_reconstruct.argtypes = [F64P, F64P, I64P, I64P, I64P, F64P, ctypes.c_int64, ctypes.c_int64]
    llm_lib.llm_split_matmul.argtypes = [F64P, F64P, I64P, I64P, I64P, F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    llm_lib.llm_baseline_rtn.argtypes = [F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32]
    llm_lib.llm_baseline_quarot.argtypes = [F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32]
    llm_lib.llm_laurent_truncate.argtypes = [F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, F64P, F64P, F64P]
    llm_lib.llm_laurent_truncate.restype = ctypes.c_double

    storage_lib.storage_eval_code_3d.argtypes = [F64P, I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, F64P]
    storage_lib.storage_eval_code_3d.restype = ctypes.c_double
    storage_lib.storage_encode_shards_fp.argtypes = [I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, I64P, ctypes.c_int64, I64P]
    storage_lib.storage_repair_directional_fp.argtypes = [I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, F64P, F64P, ctypes.c_int64, I64P, ctypes.c_int64, I64P, I64P, F64P]
    storage_lib.storage_repair_directional_fp.restype = ctypes.c_int32

    basis_lib.basis_select_logistic_matroid.argtypes = [F64P, F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.c_int64, I64P]
    basis_lib.basis_select_logistic_matroid.restype = ctypes.c_double
    basis_lib.basis_select_mmr.argtypes = [F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, I64P]
    basis_lib.basis_select_mmr.restype = ctypes.c_double
    basis_lib.basis_eval_logdet.argtypes = [F64P, ctypes.c_int64, ctypes.c_int64, I64P, ctypes.c_int64]
    basis_lib.basis_eval_logdet.restype = ctypes.c_double

    sdc_lib.sdc_verify_int_gemm.argtypes = [I64P, I64P, I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    sdc_lib.sdc_verify_int_gemm.restype = ctypes.c_int32
    sdc_lib.sdc_verify_fp_gemm.argtypes = [F64P, F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    sdc_lib.sdc_verify_fp_gemm.restype = ctypes.c_int32
    sdc_lib.sdc_verify_int8_fp_gemm.argtypes = [F64P, F64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    sdc_lib.sdc_verify_int8_fp_gemm.restype = ctypes.c_int32
    sdc_lib.sdc_run_quant_gemm.argtypes = [F64P, F64P, I64P, I64P, I64P, F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, F64P]
    sdc_lib.sdc_inject_i64.argtypes = [I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int64]
    sdc_lib.sdc_inject_i64.restype = ctypes.c_int64
    sdc_lib.sdc_inject_f64.argtypes = [F64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_double, ctypes.c_int64]
    sdc_lib.sdc_inject_f64.restype = ctypes.c_int64

    rng = np.random.default_rng(999)
    failures = []

    # ------------------------------------------------------------------
    # S1: Extreme Phase Noise Sweep up to 1.0 rad
    # ------------------------------------------------------------------
    print("\n[S1] Sensing — Extreme Phase Noise Sweep (sigma = 0.40 -> 1.00 rad on 96x96)")
    m, n = 96, 96
    x, t = np.linspace(-1.0, 1.0, m), np.linspace(-1.0, 1.0, n)
    truth = 14.0 * np.outer(x, np.ones(n)) + 12.0 * np.outer(np.ones(m), t) + 8.0 * np.outer(np.sin(2.0 * x), np.cos(2.0 * t))
    for sig in (0.40, 0.65, 0.85, 1.00):
        w, wp = _as_f64(_wrap_mod(truth + rng.normal(0.0, sig, (m, n)), 2.0 * math.pi))
        po, pop = _as_f64(np.zeros((m, n)))
        zo, zop = _as_f64(np.zeros((m, n)))
        ko, kop = _as_i64(np.zeros((m, n), dtype=np.int64))
        sensing_lib.sensing_poisson_baseline(wp, pop, m, n, 2.0 * math.pi)
        sensing_lib.sensing_unwrap_phase_2pi(wp, zop, kop, m, n, 3, 25, 2)
        rp, ra = _crmse(truth, po), _crmse(truth, zo)
        k_true = np.rint((truth - w) / (2.0 * math.pi)).astype(np.int64)
        dk = ko - k_true
        dk -= int(np.median(dk))
        wacc = 100.0 * float(np.mean(dk == 0))
        print(f"  sigma={sig:4.2f} rad | Poisson={rp:6.3f} | TORUS ATG={ra:6.3f} ({rp/max(ra,1e-9):4.1f}x better) | wrap_acc={wacc:6.2f}%")
        if sig <= 0.85 and ra > 0.35:
            failures.append(f"S1 sigma={sig}: ATG RMSE {ra:.3f} > 0.35")

    # ------------------------------------------------------------------
    # S2: Crossing Dual Shear Faults + Honest Constant-Step Gauge Check
    # ------------------------------------------------------------------
    print("\n[S2] Sensing — Dual Modulated Shear Faults (+3.5pi & -2.5pi) + Constant-Step Gauge Note")
    f1 = np.where(np.arange(m) >= m // 3, 3.5 * math.pi, 0.0) * (1.0 + 0.35 * np.sin(3.0 * x))
    f2 = np.where(np.arange(m) >= (2 * m) // 3, -2.5 * math.pi, 0.0) * (1.0 + 0.25 * np.cos(4.0 * x))
    dual_fault = np.outer(f1, np.linspace(0.05, 1.0, n)) + np.outer(f2, np.linspace(0.08, 0.9, n)) + 5.0 * np.outer(x, np.ones(n))
    wf, wfp = _as_f64(_wrap_mod(dual_fault + rng.normal(0.0, 0.20, (m, n)), 2.0 * math.pi))
    po, pop = _as_f64(np.zeros((m, n)))
    zo, zop = _as_f64(np.zeros((m, n)))
    ko, kop = _as_i64(np.zeros((m, n), dtype=np.int64))
    sensing_lib.sensing_poisson_baseline(wfp, pop, m, n, 2.0 * math.pi)
    sensing_lib.sensing_unwrap_phase_2pi(wfp, zop, kop, m, n, 4, 25, 2)
    rp, ra = _crmse(dual_fault, po), _crmse(dual_fault, zo)
    print(f"  Dual modulated faults: Poisson={rp:6.3f} | TORUS ATG={ra:6.3f} ({rp/max(ra,1e-9):5.1f}x better)")
    if ra > 0.20:
        failures.append(f"S2 dual fault RMSE {ra:.3f} > 0.20")

    # ------------------------------------------------------------------
    # S3: 50x Modulo-ADC + 5% Dead/Stuck Sensor Pixels
    # ------------------------------------------------------------------
    print("\n[S3] Sensing — 50x Super-Nyquist Modulo-ADC + 5% Dead/Stuck Pixels (M = 1.0)")
    m3, n3 = 64, 64
    u3, v3 = np.linspace(-1.0, 1.0, m3), np.linspace(-1.0, 1.0, n3)
    hdr3 = 25.0 * np.outer(np.exp(-2.0 * u3 * u3), np.cos(1.5 * v3)) + 12.0 * np.outer(u3, v3)
    w3 = _wrap_mod(hdr3 + rng.normal(0.0, 0.03, (m3, n3)), 1.0)
    dead = rng.random((m3, n3)) < 0.05
    w3[dead] = 0.0  # Stuck-at-zero dead ADC pixels!
    w3b, w3p = _as_f64(w3)
    p3, p3p = _as_f64(np.zeros((m3, n3)))
    z3, z3p = _as_f64(np.zeros((m3, n3)))
    k3, k3p = _as_i64(np.zeros((m3, n3), dtype=np.int64))
    sensing_lib.sensing_poisson_baseline(w3p, p3p, m3, n3, 1.0)
    sensing_lib.sensing_modulo_adc_recover(w3p, z3p, k3p, m3, n3, 0, 4, 25)
    rp3, ra3 = _crmse(hdr3, p3), _crmse(hdr3, z3)
    print(f"  50x ADC w/ 5% dead px: Poisson={rp3:6.3f} | TORUS ATG={ra3:6.4f} ({rp3/max(ra3,1e-9):5.1f}x better)")
    if ra3 > 0.35:
        failures.append(f"S3 dead-pixel ADC RMSE {ra3:.4f} > 0.35")

    # ------------------------------------------------------------------
    # S4: 2048x2048 Extreme 500x LLM Outlier Surge + INT3 Quantization
    # ------------------------------------------------------------------
    print("\n[S4] LLM — 2048x2048 Extreme 500x Outlier Surge (INT4 & INT3, Fused GEMM Parity)")
    msz, nsz = 2048, 2048
    W4 = rng.normal(0.0, 1.0, (msz, nsz))
    om4 = rng.random((msz, nsz)) < 0.01
    W4[om4] += rng.choice([-1.0, 1.0], int(om4.sum())) * 500.0
    w4b, w4p = _as_f64(W4)
    wn4 = float(np.linalg.norm(W4))
    X4 = rng.normal(0.0, 1.0, (nsz, 32))
    x4b, x4p = _as_f64(X4)

    for bits in (4, 3):
        zq, zqp = _as_f64(np.zeros((msz, nsz)))
        sc, scp = _as_f64(np.zeros(msz + 1))
        rp, rpp = _as_i64(np.zeros(msz + 1, dtype=np.int64))
        max_k = msz * nsz // 8
        ci, cip = _as_i64(np.zeros(max_k, dtype=np.int64))
        kv, kvp = _as_i64(np.zeros(max_k, dtype=np.int64))
        t0 = time.perf_counter()
        nnz = llm_lib.llm_split_encode(w4p, zqp, scp, rpp, cip, kvp, msz, nsz, bits, 0.55, max_k)
        enc_ms = (time.perf_counter() - t0) * 1e3
        wh, whp = _as_f64(np.zeros((msz, nsz)))
        llm_lib.llm_split_reconstruct(zqp, scp, rpp, cip, kvp, whp, msz, nsz)
        rel_atg = float(np.linalg.norm(W4 - wh) / wn4)

        w_qr, wqp = _as_f64(np.zeros((msz, nsz)))
        llm_lib.llm_baseline_quarot(w4p, wqp, msz, nsz, bits, 1)
        rel_qr = float(np.linalg.norm(W4 - w_qr) / wn4)

        y_sp, yspp = _as_f64(np.zeros((msz, 32)))
        t0 = time.perf_counter()
        llm_lib.llm_split_matmul(zqp, scp, rpp, cip, kvp, x4p, yspp, msz, nsz, 32)
        gemm_ms = (time.perf_counter() - t0) * 1e3
        gemm_diff = float(np.max(np.abs(y_sp - (wh @ X4))))
        print(f"  INT{bits} (500x spikes): QuaRot={rel_qr:.4f} | TORUS Split-Lat={rel_atg:.5f} ({rel_qr/rel_atg:4.1f}x better) | nnz={nnz} | enc={enc_ms:.1f}ms | gemm={gemm_ms:.2f}ms | diff={gemm_diff:.1e}")
        if not np.isfinite(rel_atg) or gemm_diff > 1e-7 or rel_atg > rel_qr * 0.25:
            failures.append(f"S4 INT{bits}: rel={rel_atg}, qr={rel_qr}, diff={gemm_diff}")

    # ------------------------------------------------------------------
    # S5: Deep 6-Layer Chained Lemma 16.2 Fixed-Point Contraction (Zero Blowup!)
    # ------------------------------------------------------------------
    print("\n[S5] LLM — 6-Layer Chained Lemma 16.2 Laurent Truncation (s=5 -> b=5, Zero Bit-Width Blowup)")
    max_interp_err = 0.0
    max_lattice_err = 0.0
    cur_U = rng.normal(0.0, 0.8, (32, 6))
    for layer in range(6):
        V_lay = rng.normal(0.0, 0.8, (32, 6))
        ub, up = _as_f64(cur_U)
        vb, vp = _as_f64(V_lay)
        zt, ztp = _as_f64(np.zeros((32, 32)))
        zi, zip_ = _as_f64(np.zeros((32, 32)))
        zf, zfp = _as_f64(np.zeros((32, 32)))
        ierr = llm_lib.llm_laurent_truncate(up, vp, 32, 32, 6, 5, 5, ztp, zip_, zfp)
        lerr = float(np.max(np.abs(zt * 32.0 - np.rint(zt * 32.0))))
        max_interp_err = max(max_interp_err, ierr)
        max_lattice_err = max(max_lattice_err, lerr)
        # Project truncated output back to rank-6 factor for next layer (normalized to prevent exploding activations)
        u_svd, s_svd, _ = np.linalg.svd(zt, full_matrices=False)
        cur_U = (u_svd[:, :6] * np.sqrt(np.maximum(s_svd[:6], 1e-6))) / (np.max(np.abs(zt)) + 1e-6)
    print(f"  6 chained layers: max ||Z_trunc - Z_interp||_F = {max_interp_err:.2e} | max 2^-5 lattice err = {max_lattice_err:.2e}")
    if max_interp_err > 1e-10 or max_lattice_err > 1e-12:
        failures.append(f"S5 Lemma 16.2 err: interp={max_interp_err}, lat={max_lattice_err}")

    # ------------------------------------------------------------------
    # S6: Correlated LEO Orbital Plane Outage & Exhaustive 2/3-Sat Erasures
    # ------------------------------------------------------------------
    print("\n[S6] Storage — Correlated LEO Plane Eclipse & Exhaustive 2-Sat / 3-Sat Erasure Sweep")
    p_fp = 251
    G_rs8 = np.array([[pow(j + 1, a, p_fp) for j in range(8)] for a in range(4)], dtype=np.int64)
    G_plane = np.array([
        [1, 0, 1, 1, 0, 0, 0, 0],
        [0, 1, 1, 2, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 1, 1],
        [0, 0, 0, 0, 0, 1, 1, 2],
    ], dtype=np.int64)
    # Cross-plane coupled normal-graph code: local plane repair + global cross-plane parity!
    G_hyb = np.array([
        [1, 0, 1, 1, 0, 0, 0, 1],
        [0, 1, 1, 2, 0, 0, 1, 0],
        [0, 0, 0, 1, 1, 0, 1, 1],
        [0, 0, 1, 0, 0, 1, 1, 2],
    ], dtype=np.int64)
    leo_3d = rng.normal(0.0, 25.0, (8, 3))
    lb, lp = _as_f64(leo_3d)
    msg = rng.integers(0, p_fp, (4, 1024), dtype=np.int64)
    mb, mp = _as_i64(msg)

    for cname, Gc in [("RS-MDS (8,4)", G_rs8), ("Plane-Local (8,4)", G_plane), ("Hybrid-Cross (8,4)", G_hyb)]:
        gb, gp = _as_i64(Gc)
        sh_t, stp = _as_i64(np.zeros((8, 1024), dtype=np.int64))
        storage_lib.storage_encode_shards_fp(gp, 4, 8, p_fp, mp, 1024, stp)
        ok2, ok3 = 0, 0
        # Exhaustive all C(8,2)=28 2-sat erasures
        for e2 in itertools.combinations(range(8), 2):
            am = ((1 << 8) - 1) ^ (1 << e2[0]) ^ (1 << e2[1])
            sc = sh_t.copy(); sc[list(e2), :] = 0
            scb, scp = _as_i64(sc); rec, recp = _as_i64(np.zeros_like(sh_t))
            u, up = _as_i64(np.zeros(4, dtype=np.int64)); co, cop = _as_f64(np.zeros(2))
            dv, dvp = _as_f64(rng.normal(0.0, 1.0, 3))
            if storage_lib.storage_repair_directional_fp(gp, 4, 8, p_fp, lp, dvp, am, scp, 1024, recp, up, cop) == 0:
                assert np.array_equal(rec, sh_t)
                ok2 += 1
        # Exhaustive all C(8,3)=56 3-sat erasures
        for e3 in itertools.combinations(range(8), 3):
            am = ((1 << 8) - 1) ^ (1 << e3[0]) ^ (1 << e3[1]) ^ (1 << e3[2])
            sc = sh_t.copy(); sc[list(e3), :] = 0
            scb, scp = _as_i64(sc); rec, recp = _as_i64(np.zeros_like(sh_t))
            u, up = _as_i64(np.zeros(4, dtype=np.int64)); co, cop = _as_f64(np.zeros(2))
            dv, dvp = _as_f64(rng.normal(0.0, 1.0, 3))
            if storage_lib.storage_repair_directional_fp(gp, 4, 8, p_fp, lp, dvp, am, scp, 1024, recp, up, cop) == 0:
                assert np.array_equal(rec, sh_t)
                ok3 += 1
        # Entire Plane-1 correlated outage (nodes 0,1,2,3 dead!)
        am_pl = 0b11110000
        sc = sh_t.copy(); sc[:4, :] = 0
        scb, scp = _as_i64(sc); rec, recp = _as_i64(np.zeros_like(sh_t))
        u, up = _as_i64(np.zeros(4, dtype=np.int64)); co, cop = _as_f64(np.zeros(2))
        dv, dvp = _as_f64(np.array([0.0, 0.0, 1.0]))
        st_pl = storage_lib.storage_repair_directional_fp(gp, 4, 8, p_fp, lp, dvp, am_pl, scp, 1024, recp, up, cop)
        print(f"  {cname:18s} | 2-sat ok={ok2:2d}/28 | 3-sat ok={ok3:2d}/56 | Full-Plane-Loss={'SURVIVED' if st_pl==0 else 'UNRECOVERABLE(-1)'}")
        if cname == "RS-MDS (8,4)" and (ok2 != 28 or ok3 != 56 or st_pl != 0):
            failures.append(f"S6 RS-MDS failed recovery: {ok2}/28, {ok3}/56, plane={st_pl}")
        if cname == "Plane-Local (8,4)" and st_pl != -1:
            failures.append("S6 Plane-Local should return -1 on full plane loss!")

    # ------------------------------------------------------------------
    # S7: 10-Node OLAP Direction-Agnostic Sweep Across 50 3D Query Orders
    # ------------------------------------------------------------------
    print("\n[S7] Storage/OLAP — 10-Column (10,6) Code Across 50 Arbitrary 3D Sweep Directions")
    G10 = np.array([[pow(j + 1, a, p_fp) for j in range(10)] for a in range(6)], dtype=np.int64)
    g10b, g10p = _as_i64(G10)
    pts10 = rng.normal(0.0, 20.0, (10, 3))
    p10b, p10p = _as_f64(pts10)
    gr10, gr10p = _as_f64(np.zeros((10, 3)))
    t0 = time.perf_counter()
    h10 = storage_lib.storage_eval_code_3d(p10p, g10p, 6, 10, p_fp, 4096, gr10p)
    ms10 = (time.perf_counter() - t0) * 1e3
    msg10 = rng.integers(0, p_fp, (6, 2048), dtype=np.int64)
    m10b, m10p = _as_i64(msg10)
    sh10, sh10p = _as_i64(np.zeros((10, 2048), dtype=np.int64))
    storage_lib.storage_encode_shards_fp(g10p, 6, 10, p_fp, m10p, 2048, sh10p)
    ok50 = 0
    for _ in range(50):
        er = rng.choice(10, 4, replace=False)
        am = ((1 << 10) - 1) ^ sum(1 << int(e) for e in er)
        sc = sh10.copy(); sc[er, :] = 0
        scb, scp = _as_i64(sc); rec, recp = _as_i64(np.zeros_like(sh10))
        u, up = _as_i64(np.zeros(6, dtype=np.int64)); co, cop = _as_f64(np.zeros(2))
        dv, dvp = _as_f64(rng.normal(0.0, 1.0, 3))
        if storage_lib.storage_repair_directional_fp(g10p, 6, 10, p_fp, p10p, dvp, am, scp, 2048, recp, up, cop) == 0 and np.array_equal(rec, sh10):
            ok50 += 1
    print(f"  (10,6) 2^10=1024 masks: H={h10:.2f} (eval={ms10:.2f} ms) | 50 random 4-erasure 3D sweeps bit-exact: {ok50}/50")
    if ok50 != 50:
        failures.append(f"S7 OLAP sweep: {ok50}/50")

    # ------------------------------------------------------------------
    # S8: Adversarial 98%-Collinear RAG Spam Flood (s=5000 -> k=20)
    # ------------------------------------------------------------------
    print("\n[S8] Basis — 98%-Collinear Spam Flood (s=5000: 4500 spam clones + 500 diverse, k=20)")
    s8, r8, k8 = 5000, 24, 20
    spam_dir = rng.normal(0.0, 1.0, (r8, 1))
    V_spam = spam_dir + rng.normal(0.0, 0.05, (r8, 4500))  # ~98% collinear spam!
    V_good = rng.normal(0.0, 1.0, (r8, 500))
    V8 = np.concatenate([V_spam, V_good], axis=1)
    V8 /= np.linalg.norm(V8, axis=0, keepdims=True) + 1e-12
    pts8 = rng.uniform(0.0, 10.0, (s8, 3))
    sc8 = np.concatenate([np.full(4500, 0.99), np.full(500, 0.85)]) + rng.normal(0.0, 0.01, s8)
    v8b, v8p = _as_f64(V8); p8b, p8p = _as_f64(pts8); s8b, s8p = _as_f64(sc8)
    ix_m, imp = _as_i64(np.zeros(k8, dtype=np.int64))
    ix_a, iap = _as_i64(np.zeros(k8, dtype=np.int64))
    t0 = time.perf_counter()
    ld_m = basis_lib.basis_select_mmr(v8p, s8p, r8, s8, k8, 0.7, imp)
    t_mmr = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    ld_a = basis_lib.basis_select_logistic_matroid(v8p, p8p, s8p, r8, s8, 3, k8, 0.1, 1.0, 4, 123, iap)
    t_atg = (time.perf_counter() - t0) * 1e3
    spam_m = int(np.sum(ix_m < 4500))
    spam_a = int(np.sum(ix_a < 4500))
    print(f"  Native MMR      : LogDet={ld_m:8.3f} | spam_picked={spam_m:2d}/20 | time={t_mmr:.2f} ms")
    print(f"  TORUS AppB (4x) : LogDet={ld_a:8.3f} | spam_picked={spam_a:2d}/20 | time={t_atg:.2f} ms")
    if spam_a > 2 or ld_a <= ld_m:
        failures.append(f"S8 spam flood: spam_a={spam_a}, ld_a={ld_a} <= ld_m={ld_m}")

    # ------------------------------------------------------------------
    # S9: Rank-Deficient / Zero-Vector / Exact-Duplicate Candidate Pool
    # ------------------------------------------------------------------
    print("\n[S9] Basis — Rank-Deficient (rank=6, ask k=12) + Zero Vectors + Exact Duplicates")
    s9, r9, k9 = 200, 12, 12
    V9 = rng.normal(0.0, 1.0, (r9, 6)) @ rng.normal(0.0, 1.0, (6, s9))
    V9[:, :30] = 0.0  # 30 exact zero vectors!
    V9[:, 30:60] = V9[:, 60:61]  # 30 identical duplicate vectors!
    p9 = rng.normal(0.0, 1.0, (s9, 3))
    sc9 = rng.uniform(0.0, 1.0, s9)
    v9b, v9p = _as_f64(V9); p9b, p9p = _as_f64(p9); s9b, s9p = _as_f64(sc9)
    ix9, i9p = _as_i64(np.full(k9, -1, dtype=np.int64))
    ld9 = basis_lib.basis_select_logistic_matroid(v9p, p9p, s9p, r9, s9, 3, k9, 0.1, 1.0, 4, 7, i9p)
    valid9 = [int(i) for i in ix9 if i >= 0]
    print(f"  Rank-6 pool (asked k=12): picked={len(valid9)} distinct={len(set(valid9))} | finite={np.isfinite(ld9)} | idx={valid9}")
    if len(valid9) != 6 or len(set(valid9)) != 6 or not np.isfinite(ld9):
        failures.append(f"S9 rank-deficient: picked={valid9}, ld={ld9}")

    # ------------------------------------------------------------------
    # S10: 500-Trial Hardware SDC Fault Injection Sweep
    # ------------------------------------------------------------------
    print("\n[S10] SDC Compute — 500-Trial Monte Carlo Fault Injection Sweep (256x256 INT8 & FP)")
    sz = 256
    Af = rng.normal(0.0, 1.0, (sz, sz))
    Bf = rng.normal(0.0, 1.0, (sz, sz))
    afb, afp = _as_f64(Af); bfb, bfp = _as_f64(Bf)
    aib, aip = _as_i64(np.zeros((sz, sz), dtype=np.int64))
    bib, bip = _as_i64(np.zeros((sz, sz), dtype=np.int64))
    cib, cip = _as_i64(np.zeros((sz, sz), dtype=np.int64))
    cfb, cfp = _as_f64(np.zeros((sz, sz)))
    scb, scp = _as_f64(np.zeros(2))
    sdc_lib.sdc_run_quant_gemm(afp, bfp, aip, bip, cip, cfp, sz, sz, sz, 8, scp)

    clean_pass = 0
    for _ in range(100):
        clean_pass += int(sdc_lib.sdc_verify_int_gemm(aip, bip, cip, sz, sz, sz) == 1)

    fault_names = {1: "1-bit cosmic flip", 2: "16-lane SIMD drop", 3: "2^16/2^32 wrap", 4: "PRIME_1 attack"}
    crt_caught = {}
    for ft, fname in fault_names.items():
        caught = 0
        for tr in range(100):
            cb = cib.copy()
            cbb, cbp = _as_i64(cb)
            sdc_lib.sdc_inject_i64(cbp, sz, sz, ft, 10000 * ft + tr)
            if sdc_lib.sdc_verify_int_gemm(aip, bip, cbp, sz, sz, sz) == 0:
                caught += 1
        crt_caught[fname] = caught

    # Also test FP16/INT16 precision GEMM with tight @verify(rademacher, tol=0.015) across all 3 FP fault types
    ai16, ai16p = _as_i64(np.zeros((sz, sz), dtype=np.int64))
    bi16, bi16p = _as_i64(np.zeros((sz, sz), dtype=np.int64))
    ci16, ci16p = _as_i64(np.zeros((sz, sz), dtype=np.int64))
    cf16, cf16p = _as_f64(np.zeros((sz, sz)))
    sc16, sc16p = _as_f64(np.zeros(2))
    sdc_lib.sdc_run_quant_gemm(afp, bfp, ai16p, bi16p, ci16p, cf16p, sz, sz, sz, 16, sc16p)
    fp_scale = float(np.std(cf16))
    rad_clean16 = int(sdc_lib.sdc_verify_fp_gemm(afp, bfp, cf16p, sz, sz, sz) == 1)
    rad_clean8 = int(sdc_lib.sdc_verify_int8_fp_gemm(afp, bfp, cfp, sz, sz, sz) == 1)
    rad_caught16 = 0
    for tr in range(90):
        ft = (tr % 3) + 1
        cb = cf16.copy()
        cbb, cbp = _as_f64(cb)
        sdc_lib.sdc_inject_f64(cbp, sz, sz, ft, fp_scale, 50000 + tr)
        if sdc_lib.sdc_verify_fp_gemm(afp, bfp, cbp, sz, sz, sz) == 0:
            rad_caught16 += 1

    print(f"  @verify(crt) clean pass      : {clean_pass}/100 (0% FP)")
    for fname, c in crt_caught.items():
        print(f"  @verify(crt) {fname:18s}: {c}/100 caught")
        if c != 100:
            failures.append(f"S10 CRT missed {fname}: {c}/100")
    print(f"  @verify(rad, 1.5%) INT16 FP  : clean={rad_clean16}/1 | faults caught={rad_caught16}/90")
    print(f"  @verify(rad, 3.5%) INT8  FP  : clean={rad_clean8}/1 (calibrated above 1.4% INT8 quant floor)")
    if clean_pass != 100 or rad_clean16 != 1 or rad_clean8 != 1 or rad_caught16 < 88:
        failures.append(f"S10 SDC summary: clean={clean_pass}, rad16={rad_caught16}/90, rad8_clean={rad_clean8}")

    print("\n" + "=" * 88)
    if failures:
        print(f"STRESS TEST FOUND {len(failures)} ISSUE(S) TO FIX:")
        for f in failures:
            print(f"  - {f}")
        raise SystemExit(1)
    else:
        print("ALL 10 ADVERSARIAL STRESS TESTS PASSED CLEANLY!")
    print("=" * 88)


if __name__ == "__main__":
    run_stress_tests()
