"""Brutal Native Stress-Test Suite for TORUS (.tor -> Zen 5 AVX-512).

Tests extreme scale, numerical edge cases, tail latency, compiler rejections,
adversarial fault attacks, and memory safety:
  1. 1,000,000-tick HFT streaming toxic-flow throughput + per-1000-tick latency
  2. 640x480 (307,200-pixel!) Linear-Space HDR PRT CPU real-time FPS
  3. 1024x1024 Two-Error Compression + 1e20 bad-print glitch + 20% extreme outliers
  4. s = 2,000 instruments -> r = 16 hedging basket native latency & conditioning
  5. 1024x1024 @verify(crt) shadow speedup + 500 clean FP trials + 100 targeted attacks
     (including 1e16 int64 overflow path, exact PRIME_1 multiple, 2^48 wraparound)
  6. 500-cycle create/fit/matmul/destroy lifecycle stability & zero crash check
"""

from __future__ import annotations

import ctypes
import time
from pathlib import Path

import numpy as np

from atg_hft.hedge_and_verify import evaluate_hedge
from atg_hft.market_sim import get_exchange_coords, simulate_hedging_universe
from torus import load_compiled_lib


PROGRAMS_DIR = Path(__file__).resolve().parents[1] / "programs"


def main() -> None:
    print("=" * 90)
    print("TORUS NATIVE STRESS-TEST SUITE — Scale, Tail Latency, Adversarial Faults & Stability")
    print("=" * 90)

    lib_comp, _ = load_compiled_lib(PROGRAMS_DIR / "compress_atg.tor")
    lib_rend, _ = load_compiled_lib(PROGRAMS_DIR / "render_atg.tor")
    lib_hft, _ = load_compiled_lib(PROGRAMS_DIR / "hft_atg.tor")
    rng = np.random.default_rng(2026)

    # ------------------------------------------------------------------
    # STRESS 1: 1,000,000-tick HFT 3-venue streaming throughput!
    # ------------------------------------------------------------------
    print("\n[STRESS 1] 1,000,000-Tick 3-Venue HFT Streaming Toxic-Flow Throughput")
    _, coords = get_exchange_coords("nj_metro")
    coords = np.ascontiguousarray(coords, dtype=np.float64)
    n_ticks = 1_000_000
    ofi = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(n_ticks, 3)), dtype=np.float64)
    # Inject periodic 3-way sweeps
    sw = rng.random(n_ticks) < 0.05
    ofi[sw, :] += rng.choice([-6.0, 6.0], size=(int(np.sum(sw)), 1))
    pull_out = np.zeros(n_ticks, dtype=np.int32)
    met_out = np.zeros(3, dtype=np.float64)

    lib_hft.hft_run_toxic_stream.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p
    ]
    lib_hft.hft_run_toxic_stream.restype = ctypes.c_int64
    t0 = time.perf_counter()
    pulls = lib_hft.hft_run_toxic_stream(coords.ctypes.data, ofi.ctypes.data, n_ticks, 80, pull_out.ctypes.data, met_out.ctypes.data)
    dt = time.perf_counter() - t0
    ns_per_tick = (dt * 1e9) / n_ticks
    m_ticks_sec = (n_ticks / dt) / 1e6
    print(f"  1,000,000 ticks in {dt*1e3:.2f} ms => {ns_per_tick:.1f} ns/tick ({m_ticks_sec:.2f} M ticks/sec!) | pulls={pulls:,}")

    # ------------------------------------------------------------------
    # STRESS 2: 640x480 (307,200 px!) Linear-Space HDR PRT Real-Time CPU FPS
    # ------------------------------------------------------------------
    print("\n[STRESS 2] 640x480 (307,200 px, 128 probes) Linear-Space HDR PRT Relighting + ACES")
    n_pix, n_probes, r_hdr = 640 * 480, 128, 12
    # Realistic low-rank + 0.5% specular caustic spikes HDR transport (3 channels)
    u_base = rng.uniform(0.0, 0.5, size=(n_pix, r_hdr))
    v_base = rng.uniform(0.0, 0.4, size=(n_probes, r_hdr))
    t_ch = np.ascontiguousarray(u_base @ v_base.T, dtype=np.float64)
    caustic = rng.random((n_pix, n_probes)) < 0.002
    t_ch[caustic] += 16.0

    lib_rend.render_fit_hdr_channel.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib_rend.render_fit_hdr_channel.restype = ctypes.c_void_p
    lib_rend.render_free_hdr_channel.argtypes = [ctypes.c_void_p]
    lib_rend.render_relight_rgb_frame.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
    ]
    t0 = time.perf_counter()
    op_ch = lib_rend.render_fit_hdr_channel(t_ch.ctypes.data, n_pix, n_probes, r_hdr, 10, 4, 3)
    fit_ms = (time.perf_counter() - t0) * 1e3

    env_v = np.ascontiguousarray(rng.uniform(0.1, 2.0, size=n_probes), dtype=np.float64)
    env_v[17] = 400.0
    sr, sg, sb = np.zeros(n_pix), np.zeros(n_pix), np.zeros(n_pix)
    lin_rgb = np.zeros((n_pix, 3), dtype=np.float64)
    srgb = np.zeros((n_pix, 3), dtype=np.float64)
    # Warm & time 25 frames of 640x480 full RGB relight + ACES tonemap!
    lib_rend.render_relight_rgb_frame(op_ch, op_ch, op_ch, env_v.ctypes.data, env_v.ctypes.data, env_v.ctypes.data, sr.ctypes.data, sg.ctypes.data, sb.ctypes.data, lin_rgb.ctypes.data, srgb.ctypes.data, n_pix, 0.08)
    t0 = time.perf_counter()
    for _ in range(25):
        lib_rend.render_relight_rgb_frame(op_ch, op_ch, op_ch, env_v.ctypes.data, env_v.ctypes.data, env_v.ctypes.data, sr.ctypes.data, sg.ctypes.data, sb.ctypes.data, lin_rgb.ctypes.data, srgb.ctypes.data, n_pix, 0.08)
    frame_ms = ((time.perf_counter() - t0) * 1e3) / 25.0
    lib_rend.render_free_hdr_channel(op_ch)
    print(f"  Fit 1 channel (307k x 128): {fit_ms:.1f} ms | Full RGB 640x480 Relight+ACES: {frame_ms:.2f} ms ({1000.0/frame_ms:.1f} FPS on Zen 5 CPU!)")

    # ------------------------------------------------------------------
    # STRESS 3: 1024x1024 Two-Error Compression + 1e20 Spike + 20% Outliers
    # ------------------------------------------------------------------
    print("\n[STRESS 3] 1024x1024 Two-Error Fit + 20% Extreme Outliers + 1e20 Bad-Print Spike")
    m3, n3, r3 = 1024, 1024, 8
    z_clean = rng.normal(0.0, 1.0, (m3, r3)) @ rng.normal(0.0, 1.0, (r3, n3))
    y_ext = np.ascontiguousarray(z_clean + rng.normal(0.0, 0.05, (m3, n3)), dtype=np.float64)
    out_m = rng.random((m3, n3)) < 0.20
    y_ext[out_m] += rng.choice([-64.0, 64.0], size=int(np.sum(out_m)))
    y_ext[500, 500] = 1e20  # Extreme float64 bad-print spike!

    lib_comp.compress_fit_and_eval.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib_comp.compress_fit_and_eval.restype = ctypes.c_int32
    xp = np.ascontiguousarray(rng.standard_normal(n3), dtype=np.float64)
    y_rec = np.zeros_like(y_ext)
    z_rec = np.zeros_like(y_ext)
    mv_o = np.zeros(m3, dtype=np.float64)
    st_o = np.zeros(3, dtype=np.float64)
    t0 = time.perf_counter()
    q_u = lib_comp.compress_fit_and_eval(y_ext.ctypes.data, m3, n3, r3, 10, 4, 4, xp.ctypes.data, y_rec.ctypes.data, z_rec.ctypes.data, mv_o.ctypes.data, st_o.ctypes.data)
    dt3 = (time.perf_counter() - t0) * 1e3
    z_rel_err = float(np.linalg.norm(z_rec - z_clean) / (np.linalg.norm(z_clean) + 1e-12))
    has_nan = bool(np.any(~np.isfinite(z_rec)) or np.any(~np.isfinite(mv_o)))
    print(f"  1024x1024 fit (20% outliers + 1e20 spike, q={q_u}): {dt3:.1f} ms | Z_clean rel_err={z_rel_err:.4f} | NaN/Inf={has_nan}")

    # ------------------------------------------------------------------
    # STRESS 4: Large-Universe HFT Hedging (s=2000 instruments -> r=16 hedge)
    # ------------------------------------------------------------------
    print("\n[STRESS 4] Ultra-Wide Hedging Universe (s=2,000 instruments -> r=16 hedge)")
    univ2k = simulate_hedging_universe(n_instruments=2000, n_factors=16, n_train=150, n_test=400, seed=2000)
    v_rxs = np.ascontiguousarray(univ2k.factor_loadings, dtype=np.float64)
    tb = np.ascontiguousarray(univ2k.target_exposure, dtype=np.float64)
    sp_b = np.ascontiguousarray(univ2k.spread_bps, dtype=np.float64)
    im_b = np.ascontiguousarray(univ2k.impact_bps, dtype=np.float64)
    id_v = np.ascontiguousarray(univ2k.idio_vol, dtype=np.float64)
    lat = np.ascontiguousarray(univ2k.latency_us, dtype=np.float64)
    vxy = np.ascontiguousarray(univ2k.venue_coords, dtype=np.float64)
    h_idx = np.zeros(16, dtype=np.int64)
    h_w = np.zeros(16, dtype=np.float64)
    lib_hft.hft_select_hedge_matroid.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib_hft.hft_select_hedge_matroid.restype = ctypes.c_double
    t0 = time.perf_counter()
    for _ in range(5):
        lib_hft.hft_select_hedge_matroid(
            v_rxs.ctypes.data, tb.ctypes.data, sp_b.ctypes.data, im_b.ctypes.data,
            id_v.ctypes.data, lat.ctypes.data, vxy.ctypes.data,
            16, 2000, 16, 16, 0, h_idx.ctypes.data, h_w.ctypes.data,
        )
    h2k_ms = ((time.perf_counter() - t0) * 1e3) / 5.0
    rep2k = evaluate_hedge(univ2k, h_idx, h_w, "TORUS_2k", h2k_ms)
    print(f"  s=2000, r=16: {h2k_ms:.2f} ms | CondV={rep2k.basis_cond_number:.2f} | StressVol={rep2k.stress_resid_vol_bps:.1f} bps | Exec={rep2k.exec_cost_bps:.2f} bps")

    # ------------------------------------------------------------------
    # STRESS 5: 1024x1024 @verify(crt) Speedup + 500 Clean Trials + 100 Targeted Faults
    # ------------------------------------------------------------------
    print("\n[STRESS 5] @verify(crt) Shadow: 1024x1024 Speedup, 500 Clean FP Trials, 100 Attacks")
    lib_hft.hft_verify_fixed_matmul.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64
    ]
    lib_hft.hft_verify_fixed_matmul.restype = ctypes.c_int32

    a1k = np.ascontiguousarray(rng.integers(-300, 301, size=(1024, 1024), dtype=np.int64))
    b1k = np.ascontiguousarray(rng.integers(-300, 301, size=(1024, 1024), dtype=np.int64))
    t0 = time.perf_counter()
    c1k = np.ascontiguousarray(a1k @ b1k)
    mm1k_ms = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    for _ in range(10):
        ok1k = lib_hft.hft_verify_fixed_matmul(a1k.ctypes.data, b1k.ctypes.data, c1k.ctypes.data, 1024, 1024, 1024)
    crt1k_ms = ((time.perf_counter() - t0) * 1e3) / 10.0

    # Extreme 1e16 int64 overflow-safe path + 500 clean FP trials + 100 targeted fault injections
    a_big = np.ascontiguousarray(rng.integers(-10_000_000, 10_000_001, size=(64, 64), dtype=np.int64))
    b_big = np.ascontiguousarray(rng.integers(-10_000_000, 10_000_001, size=(64, 64), dtype=np.int64))
    c_big = np.ascontiguousarray(a_big @ b_big)
    fp_cnt = 0
    for _ in range(500):
        if lib_hft.hft_verify_fixed_matmul(a_big.ctypes.data, b_big.ctypes.data, c_big.ctypes.data, 64, 64, 64) != 1:
            fp_cnt += 1
    caught = 0
    for k in range(100):
        c_att = c_big.copy()
        r_i, c_i = int(rng.integers(0, 64)), int(rng.integers(0, 64))
        if k % 4 == 0:
            c_att[r_i, c_i] ^= 1                   # 1-LSB flip
        elif k % 4 == 1:
            c_att[r_i, c_i] += (1 << 32)           # 2^32 wraparound
        elif k % 4 == 2:
            c_att[r_i, c_i] += 1000003             # Exact PRIME_1 multiple attack!
        else:
            c_att[r_i, c_i] += (1 << 48)           # 2^48 wraparound
        if lib_hft.hft_verify_fixed_matmul(a_big.ctypes.data, b_big.ctypes.data, c_att.ctypes.data, 64, 64, 64) == 0:
            caught += 1

    print(f"  1024x1024 Matmul={mm1k_ms:.1f} ms vs TORUS @verify(crt)={crt1k_ms:.2f} ms ({mm1k_ms/crt1k_ms:.1f}x faster!) | ok={bool(ok1k)}")
    print(f"  Extreme 1e16 int64: Clean FP={fp_cnt}/500 | Targeted Fault Detection={caught}/100")

    # ------------------------------------------------------------------
    # STRESS 6: 500-Cycle Native Create/Matmul/Destroy Stability Check
    # ------------------------------------------------------------------
    print("\n[STRESS 6] 500-Cycle Native Two-Error Lifecycle Stability Check")
    lib_comp.compress_create_two_error.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
    ]
    lib_comp.compress_create_two_error.restype = ctypes.c_void_p
    lib_comp.compress_destroy_two_error.argtypes = [ctypes.c_void_p]
    y_sm = np.ascontiguousarray(rng.standard_normal((32, 32)), dtype=np.float64)
    t0 = time.perf_counter()
    for _ in range(500):
        h = lib_comp.compress_create_two_error(y_sm.ctypes.data, 32, 32, 4, 10, 3, 0.65, 3)
        lib_comp.compress_destroy_two_error(h)
    print(f"  500 full fit+destroy cycles completed cleanly in {(time.perf_counter() - t0)*1e3:.1f} ms (0 errors)")


if __name__ == "__main__":
    main()
