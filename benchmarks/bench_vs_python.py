"""Head-to-Head Shootout: Native TORUS (.tor -> Zen 5 AVX-512) vs. Python/NumPy!

Runs ALL 9 core Arithmetic Tensor Geometry algorithms across Compression, Rendering,
and High-Frequency Trading on the EXACT SAME input tensors/streams and measures:
  - Python/NumPy wall-clock runtime,
  - Compiled TORUS native wall-clock runtime,
  - Real wall-clock speedup factor (Nx),
  - Numerical parity / accuracy match!
"""

from __future__ import annotations

import ctypes
import time
from pathlib import Path

import numpy as np

from atg_compress.track1.two_error_codec import TwoErrorTensorCodec
from atg_compress.track2.gaussian_cut import EmpiricalEntropyOracle, gaussian_cut_value_and_subgradient
from atg_hft.hedge_and_verify import (
    LogisticMatroidHedger,
    ModularShadowVerifier,
    evaluate_hedge,
)
from atg_hft.latency_router import TwoPhaseQuotingPipeline, optimize_relay_placement
from atg_hft.market_sim import (
    get_exchange_coords,
    simulate_cross_asset_book,
    simulate_hedging_universe,
    simulate_three_venue_lob,
)
from atg_hft.toxic_flow import FixedPointTwoErrorBookEngine, ThreeWayToxicFlowDetector
from atg_render.hdr_prt import TwoErrorHDRRelighter
from atg_render.matroid_vpl import LogisticMatroidSampler
from atg_render.scene import (
    LightStageScene,
    fibonacci_sphere_directions,
    make_hdr_environment,
    tonemap_aces_srgb,
)
from torus import load_compiled_lib


PROGRAMS_DIR = Path(__file__).resolve().parents[1] / "programs"


def main() -> None:
    print("=" * 96)
    print("TORUS (.tor -> Native Zen 5 AVX-512) vs. PYTHON/NUMPY — HEAD-TO-HEAD ATG BENCHMARK")
    print("=" * 96)

    t_c0 = time.perf_counter()
    lib_comp, _ = load_compiled_lib(PROGRAMS_DIR / "compress_atg.tor")
    lib_rend, _ = load_compiled_lib(PROGRAMS_DIR / "render_atg.tor")
    lib_hft, _ = load_compiled_lib(PROGRAMS_DIR / "hft_atg.tor")
    compile_ms = (time.perf_counter() - t_c0) * 1e3
    print(f"Compiled all 3 .tor domains to native Zen 5 shared libs in {compile_ms:.0f} ms\n")

    rows: list[tuple[str, str, str, str, float, str]] = []

    # ------------------------------------------------------------------
    # 1. COMPRESSION Track 1: Two-Error Fit + Compressed Linear Matmul (512x256, r=12)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(1)
    m, n, r = 512, 256, 12
    y_comp = np.ascontiguousarray(
        rng.normal(0.0, 1.0, (m, r)) @ rng.normal(0.0, 1.0, (r, n))
        + rng.normal(0.0, 0.05, (m, n)),
        dtype=np.float64,
    )
    sp_mask = rng.random((m, n)) < 0.02
    y_comp[sp_mask] += rng.choice([-128.0, 128.0], size=int(np.sum(sp_mask)))
    rhs = np.ascontiguousarray(rng.standard_normal((n, 32)), dtype=np.float64)

    t0 = time.perf_counter()
    py_comp = TwoErrorTensorCodec(rank=r, factor_bits=10, q_exp=4, n_iters=6, init_mode="robust").compress(y_comp)
    py_fit_ms = (time.perf_counter() - t0) * 1e3
    _ = py_comp.matmul(rhs)  # warm matmul cache
    t0 = time.perf_counter()
    for _ in range(50):
        py_mm = py_comp.matmul(rhs)
    py_mm_us = ((time.perf_counter() - t0) * 1e6) / 50.0

    lib_comp.compress_create_two_error.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
    ]
    lib_comp.compress_create_two_error.restype = ctypes.c_void_p
    lib_comp.compress_two_error_matmul.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib_comp.compress_destroy_two_error.argtypes = [ctypes.c_void_p]

    t0 = time.perf_counter()
    op_tor = lib_comp.compress_create_two_error(y_comp.ctypes.data, m, n, r, 10, 4, 0.65, 6)
    tor_fit_ms = (time.perf_counter() - t0) * 1e3
    tor_mm = np.zeros((m, 32), dtype=np.float64)
    lib_comp.compress_two_error_matmul(op_tor, rhs.ctypes.data, tor_mm.ctypes.data, 32)
    t0 = time.perf_counter()
    for _ in range(50):
        lib_comp.compress_two_error_matmul(op_tor, rhs.ctypes.data, tor_mm.ctypes.data, 32)
    tor_mm_us = ((time.perf_counter() - t0) * 1e6) / 50.0
    lib_comp.compress_destroy_two_error(op_tor)

    mm_diff = float(np.linalg.norm(tor_mm - y_comp @ rhs) / (np.linalg.norm(y_comp @ rhs) + 1e-12))
    rows.append(("Compress", "Two-Error Fit (512x256, r=12)", f"{py_fit_ms:.2f} ms", f"{tor_fit_ms:.2f} ms", py_fit_ms / tor_fit_ms, f"rel_err={mm_diff:.4f}"))
    rows.append(("Compress", "Two-Error Fused Matmul (x32)", f"{py_mm_us:.1f} us", f"{tor_mm_us:.1f} us", py_mm_us / tor_mm_us, "linear space"))

    # ------------------------------------------------------------------
    # 2. COMPRESSION Track 2: Exact Appendix A 2D Gaussian-Cut (m=8 modes, 56 chambers)
    # ------------------------------------------------------------------
    m_g = 8
    pts_g = np.ascontiguousarray(rng.standard_normal((m_g, 2)), dtype=np.float64)
    tab_g = rng.integers(0, 3, size=(400, m_g), dtype=np.int64)
    tab_g[:, 2] = (tab_g[:, 0] + tab_g[:, 1]) % 3
    oracle_g = EmpiricalEntropyOracle(tab_g, mode="shannon")
    f_mask_g = np.ascontiguousarray(np.array([oracle_g(mask) for mask in range(1 << m_g)], dtype=np.float64))

    # Warm oracle cache so we benchmark pure Appendix A angular-chamber integration!
    h_py_g, g_py_g = gaussian_cut_value_and_subgradient(pts_g, oracle_g)
    t0 = time.perf_counter()
    for _ in range(40):
        h_py_g, g_py_g = gaussian_cut_value_and_subgradient(pts_g, oracle_g)
    py_gc_us = ((time.perf_counter() - t0) * 1e6) / 40.0

    lib_comp.compress_gaussian_cut_2d.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
    lib_comp.compress_gaussian_cut_2d.restype = ctypes.c_double
    g_tor_g = np.zeros_like(pts_g)
    t0 = time.perf_counter()
    for _ in range(400):
        h_tor_g = lib_comp.compress_gaussian_cut_2d(pts_g.ctypes.data, m_g, f_mask_g.ctypes.data, g_tor_g.ctypes.data)
    tor_gc_us = ((time.perf_counter() - t0) * 1e6) / 400.0
    rows.append(("Compress", "Appendix A Gaussian-Cut (m=8)", f"{py_gc_us:.1f} us", f"{tor_gc_us:.2f} us", py_gc_us / tor_gc_us, f"diff={abs(h_tor_g-h_py_g):.1e}"))

    # ------------------------------------------------------------------
    # 3. RENDERING Paradigm 1: Linear-Space HDR PRT Relighting (160x120 = 19,200 px, 128 probes)
    # ------------------------------------------------------------------
    scene = LightStageScene(width=160, height=120)
    dirs = fibonacci_sphere_directions(128, upper_hemisphere=True)
    t_mat = scene.compute_light_transport_matrix(dirs)  # (19200, 128, 3)
    env = make_hdr_environment(dirs, preset="sunset_studio")
    n_pix, n_probes, _ = t_mat.shape

    py_rel = TwoErrorHDRRelighter.fit(t_mat, height=120, width=160, rank=12, factor_bits=10, q_exp=None)
    _ = tonemap_aces_srgb(py_rel.relight(env), exposure=0.08)
    t0 = time.perf_counter()
    for _ in range(40):
        py_hdr = tonemap_aces_srgb(py_rel.relight(env), exposure=0.08)
    py_rel_ms = ((time.perf_counter() - t0) * 1e3) / 40.0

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
    ch_bufs = [np.ascontiguousarray(t_mat[:, :, ch], dtype=np.float64) for ch in range(3)]
    ops = [
        lib_rend.render_fit_hdr_channel(ch_bufs[ch].ctypes.data, n_pix, n_probes, 12, 10, -1000, 5)
        for ch in range(3)
    ]
    er, eg, eb = np.ascontiguousarray(env[:, 0]), np.ascontiguousarray(env[:, 1]), np.ascontiguousarray(env[:, 2])
    sr, sg, sb = np.zeros(n_pix), np.zeros(n_pix), np.zeros(n_pix)
    lin_out = np.zeros((n_pix, 3), dtype=np.float64)
    srgb_out = np.zeros((n_pix, 3), dtype=np.float64)
    lib_rend.render_relight_rgb_frame(ops[0], ops[1], ops[2], er.ctypes.data, eg.ctypes.data, eb.ctypes.data, sr.ctypes.data, sg.ctypes.data, sb.ctypes.data, lin_out.ctypes.data, srgb_out.ctypes.data, n_pix, 0.08)
    t0 = time.perf_counter()
    for _ in range(200):
        lib_rend.render_relight_rgb_frame(ops[0], ops[1], ops[2], er.ctypes.data, eg.ctypes.data, eb.ctypes.data, sr.ctypes.data, sg.ctypes.data, sb.ctypes.data, lin_out.ctypes.data, srgb_out.ctypes.data, n_pix, 0.08)
    tor_rel_ms = ((time.perf_counter() - t0) * 1e3) / 200.0
    for op in ops:
        lib_rend.render_free_hdr_channel(op)
    gt_lin = np.einsum("pkc,kc->pc", t_mat, env)
    hdr_err = float(np.linalg.norm(lin_out - gt_lin) / (np.linalg.norm(gt_lin) + 1e-12))
    rows.append((
        "Render",
        "HDR PRT Relight + ACES (160x120)",
        f"{py_rel_ms:.2f} ms ({1000/py_rel_ms:.0f} FPS)",
        f"{tor_rel_ms:.2f} ms ({1000/tor_rel_ms:.0f} FPS)",
        py_rel_ms / tor_rel_ms,
        f"rel_err={hdr_err:.4f}",
    ))

    # ------------------------------------------------------------------
    # 4. RENDERING Paradigm 2: Appendix B Many-Lights VPL Selection (s=1500, P=96, r=24)
    # ------------------------------------------------------------------
    p_dim, s_vpl, r_vpl = 96, 1500, 24
    p_pos = rng.uniform(-2.0, 2.0, size=(p_dim, 3))
    v_pos = np.ascontiguousarray(rng.uniform(-2.0, 2.0, size=(s_vpl, 3)), dtype=np.float64)
    d2 = np.sum((p_pos[:, None, :] - v_pos[None, :, :]) ** 2, axis=-1) + 0.35
    v_pow = rng.uniform(0.5, 5.0, size=s_vpl)
    probe_mat = np.ascontiguousarray(v_pow[None, :] / d2, dtype=np.float64)

    t0 = time.perf_counter()
    py_vpl = LogisticMatroidSampler(n_select=r_vpl, spatial_weight=0.30, n_draws=8, seed=0).select(probe_mat, v_pos, v_pow)
    py_vpl_ms = (time.perf_counter() - t0) * 1e3

    lib_rend.render_select_vpls_matroid.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_double, ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib_rend.render_select_vpls_matroid.restype = ctypes.c_double
    idx_v = np.zeros(r_vpl, dtype=np.int64)
    w_v = np.zeros(r_vpl, dtype=np.float64)
    t0 = time.perf_counter()
    for _ in range(5):
        tor_vpl_err = lib_rend.render_select_vpls_matroid(probe_mat.ctypes.data, v_pos.ctypes.data, p_dim, s_vpl, r_vpl, 0.30, 8, 0, idx_v.ctypes.data, w_v.ctypes.data)
    tor_vpl_ms = ((time.perf_counter() - t0) * 1e3) / 5.0
    rows.append(("Render", "Matroid VPL Select (s=1500, r=24)", f"{py_vpl_ms:.2f} ms", f"{tor_vpl_ms:.2f} ms", py_vpl_ms / tor_vpl_ms, f"err={tor_vpl_err:.4f} vs {py_vpl.probe_rel_err:.4f}"))

    # ------------------------------------------------------------------
    # 5. HFT Paradigm 1A: 3-Venue Toxic-Flow Streaming Detector (50,000 ticks!)
    # ------------------------------------------------------------------
    stream = simulate_three_venue_lob(n_steps=50000, block_len=500, preset="nj_metro", seed=42)
    coords = np.ascontiguousarray(stream.venue_coords_us, dtype=np.float64)
    ofi = np.ascontiguousarray(stream.ofi, dtype=np.float64)

    det_py = ThreeWayToxicFlowDetector(coords, window=80, toxic_threshold=0.18)
    pull_py = np.zeros(len(ofi), dtype=np.int32)
    t0 = time.perf_counter()
    pn = 0
    for t in range(len(ofi)):
        pull_py[t] = pn
        pn = 1 if det_py.update(stream.ofi_discrete[t], raw_ofi_tick=ofi[t])[0] else 0
    py_tok_ns = ((time.perf_counter() - t0) * 1e9) / len(ofi)

    lib_hft.hft_run_toxic_stream.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p
    ]
    lib_hft.hft_run_toxic_stream.restype = ctypes.c_int64
    pull_tor = np.zeros(len(ofi), dtype=np.int32)
    met_tor = np.zeros(3, dtype=np.float64)
    # Warm & measure over 5 passes = 250,000 ticks!
    lib_hft.hft_run_toxic_stream(coords.ctypes.data, ofi.ctypes.data, len(ofi), 80, pull_tor.ctypes.data, met_tor.ctypes.data)
    t0 = time.perf_counter()
    for _ in range(5):
        lib_hft.hft_run_toxic_stream(coords.ctypes.data, ofi.ctypes.data, len(ofi), 80, pull_tor.ctypes.data, met_tor.ctypes.data)
    tor_tok_ns = ((time.perf_counter() - t0) * 1e9) / (5 * len(ofi))
    agree = 100.0 * float(np.mean(pull_tor == pull_py))
    rows.append(("HFT", "3-Way Toxic-Flow Detector (/tick)", f"{py_tok_ns:.0f} ns", f"{tor_tok_ns:.1f} ns", py_tok_ns / tor_tok_ns, f"parity={agree:.2f}%"))

    # ------------------------------------------------------------------
    # 6. HFT Paradigm 1B: Fixed-Point Two-Error Tick-Lattice (48x128)
    # ------------------------------------------------------------------
    book = simulate_cross_asset_book(n_assets=48, n_windows=128, rank=3, jump_rate=0.025, seed=7)
    yb = np.ascontiguousarray(book.observed, dtype=np.float64)
    eng_py = FixedPointTwoErrorBookEngine(rank=3, b_frac_bits=2, q_exp=4, n_iters=8)
    t0 = time.perf_counter()
    for _ in range(10):
        z_py_b, _, _, _ = eng_py.decompose(yb)
    py_tl_ms = ((time.perf_counter() - t0) * 1e3) / 10.0

    lib_hft.hft_tick_lattice_decompose.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib_hft.hft_tick_lattice_decompose.restype = ctypes.c_int32
    z_tor_b = np.zeros_like(yb)
    k_tor_b = np.zeros(yb.shape, dtype=np.int64)
    t0 = time.perf_counter()
    for _ in range(20):
        lib_hft.hft_tick_lattice_decompose(yb.ctypes.data, 48, 128, 3, 2, 4, z_tor_b.ctypes.data, k_tor_b.ctypes.data)
    tor_tl_ms = ((time.perf_counter() - t0) * 1e3) / 20.0
    rmse_tor = float(np.sqrt(np.mean((z_tor_b - book.clean_manifold) ** 2)))
    rows.append(("HFT", "Two-Error Tick-Lattice (48x128)", f"{py_tl_ms:.2f} ms", f"{tor_tl_ms:.2f} ms", py_tl_ms / tor_tl_ms, f"RMSE={rmse_tor:.4f} tks"))

    # ------------------------------------------------------------------
    # 7. HFT Paradigm 2B: Section 17 Chord-and-Detour Quoter (N=2048, single-tick B=1!)
    # ------------------------------------------------------------------
    pipe = TwoPhaseQuotingPipeline(n_c=4, n_d=8, n_e=4, n_f=4, n_aux=4, fast_steps=3, slow_steps=3, shock_rank=2, seed=17)
    x1 = np.ascontiguousarray(rng.standard_normal((pipe.n_state, 1)), dtype=np.float64)
    y_py_q = pipe.quote_section17(x1)
    t0 = time.perf_counter()
    for _ in range(200):
        y_py_q = pipe.quote_section17(x1)
    py_q_us = ((time.perf_counter() - t0) * 1e6) / 200.0

    pa = np.ascontiguousarray(np.stack(pipe._phase_a_mats, axis=0), dtype=np.float64)
    pb = np.ascontiguousarray(np.stack(pipe._phase_b_mats, axis=0), dtype=np.float64)
    sp = np.ascontiguousarray(np.stack([s.shock_p for s in pipe.phase_a + pipe.phase_b], axis=0), dtype=np.float64)
    sq = np.ascontiguousarray(np.stack([s.shock_q for s in pipe.phase_a + pipe.phase_b], axis=0), dtype=np.float64)
    lib_hft.hft_create_quoter.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib_hft.hft_create_quoter.restype = ctypes.c_void_p
    lib_hft.hft_quote_tick.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib_hft.hft_free_quoter.argtypes = [ctypes.c_void_p]
    circ = lib_hft.hft_create_quoter(4, 8, 4, 4, 4, 3, 3, 2, pa.ctypes.data, pb.ctypes.data, sp.ctypes.data, sq.ctypes.data)
    y_tor_q = np.zeros_like(x1)
    lib_hft.hft_quote_tick(circ, x1.ctypes.data, y_tor_q.ctypes.data, 1)
    t0 = time.perf_counter()
    for _ in range(1000):
        lib_hft.hft_quote_tick(circ, x1.ctypes.data, y_tor_q.ctypes.data, 1)
    tor_q_us = ((time.perf_counter() - t0) * 1e6) / 1000.0
    lib_hft.hft_free_quoter(circ)
    q_diff = float(np.max(np.abs(y_tor_q - y_py_q)))
    rows.append(("HFT", "Sec 17 Quoter Single-Tick (N=2048)", f"{py_q_us:.1f} us", f"{tor_q_us:.2f} us", py_q_us / tor_q_us, f"diff={q_diff:.1e}"))

    # ------------------------------------------------------------------
    # 8. HFT Paradigm 3A: Appendix B Cost-Whitened Hedging Selector (s=300, r=10)
    # ------------------------------------------------------------------
    univ = simulate_hedging_universe(n_instruments=300, n_factors=10, n_train=120, n_test=600, seed=123)
    hedger = LogisticMatroidHedger(basket_size=10, n_draws=16, seed=0)
    t0 = time.perf_counter()
    for _ in range(20):
        idx_py_h, w_py_h = hedger.select_hedge(univ)
    py_h_us = ((time.perf_counter() - t0) * 1e6) / 20.0
    rep_py_h = evaluate_hedge(univ, idx_py_h, w_py_h, "Py", 0.0)

    v_rxs = np.ascontiguousarray(univ.factor_loadings, dtype=np.float64)
    tb = np.ascontiguousarray(univ.target_exposure, dtype=np.float64)
    sp_b = np.ascontiguousarray(univ.spread_bps, dtype=np.float64)
    im_b = np.ascontiguousarray(univ.impact_bps, dtype=np.float64)
    id_v = np.ascontiguousarray(univ.idio_vol, dtype=np.float64)
    lat = np.ascontiguousarray(univ.latency_us, dtype=np.float64)
    vxy = np.ascontiguousarray(univ.venue_coords, dtype=np.float64)
    h_idx = np.zeros(10, dtype=np.int64)
    h_w = np.zeros(10, dtype=np.float64)
    lib_hft.hft_select_hedge_matroid.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib_hft.hft_select_hedge_matroid.restype = ctypes.c_double
    t0 = time.perf_counter()
    for _ in range(50):
        lib_hft.hft_select_hedge_matroid(
            v_rxs.ctypes.data, tb.ctypes.data, sp_b.ctypes.data, im_b.ctypes.data,
            id_v.ctypes.data, lat.ctypes.data, vxy.ctypes.data,
            10, 300, 10, 16, 0, h_idx.ctypes.data, h_w.ctypes.data,
        )
    tor_h_us = ((time.perf_counter() - t0) * 1e6) / 50.0
    rep_tor_h = evaluate_hedge(univ, h_idx, h_w, "TORUS", 0.0)
    rows.append(("HFT", "Matroid Hedger (s=300, r=10)", f"{py_h_us:.0f} us", f"{tor_h_us:.0f} us", py_h_us / tor_h_us, f"score={rep_tor_h.total_stress_score_bps:.1f} vs {rep_py_h.total_stress_score_bps:.1f}"))

    # ------------------------------------------------------------------
    # 9. HFT Paradigm 3B: Compiler-Injected @verify(crt) Shadow (512x512 int64)
    # ------------------------------------------------------------------
    a5 = np.ascontiguousarray(rng.integers(-500, 501, size=(512, 512), dtype=np.int64))
    b5 = np.ascontiguousarray(rng.integers(-500, 501, size=(512, 512), dtype=np.int64))
    c5 = np.ascontiguousarray(a5 @ b5)
    ver_py = ModularShadowVerifier(n_probes=6, seed=0)
    t0 = time.perf_counter()
    for _ in range(10):
        _ = ver_py.verify_exact_fixed_point(a5, b5, c5)
    py_crt_us = ((time.perf_counter() - t0) * 1e6) / 10.0

    lib_hft.hft_verify_fixed_matmul.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64
    ]
    lib_hft.hft_verify_fixed_matmul.restype = ctypes.c_int32
    t0 = time.perf_counter()
    for _ in range(40):
        ok_crt = lib_hft.hft_verify_fixed_matmul(a5.ctypes.data, b5.ctypes.data, c5.ctypes.data, 512, 512, 512)
    tor_crt_us = ((time.perf_counter() - t0) * 1e6) / 40.0
    rows.append(("HFT", "@verify(crt) Shadow (512x512)", f"{py_crt_us:.0f} us", f"{tor_crt_us:.0f} us", py_crt_us / tor_crt_us, f"passed={bool(ok_crt)}"))

    # Print Scorecard
    print(f"{'Domain':<9} {'ATG Kernel':<34} {'Python/NumPy':>19} {'TORUS Native':>19} {'Speedup':>9}  {'Parity / Quality'}")
    print("-" * 116)
    for dom, name, py_s, tor_s, sp_x, note in rows:
        print(f"{dom:<9} {name:<34} {py_s:>19} {tor_s:>19} {sp_x:8.1f}x  {note}")


if __name__ == "__main__":
    main()
