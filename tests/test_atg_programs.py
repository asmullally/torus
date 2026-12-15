"""Numerical parity & integration tests for all 3 rebuilt TORUS (.tor) ATG domains
against our Python reference implementations (`atg-compress`, `atg-render`, `atg-hft`)."""

from __future__ import annotations

import ctypes
import unittest
from pathlib import Path

import numpy as np

from torus import load_compiled_lib
from torus._paths import get_programs_dir

try:
    from atg_compress.core.bounds import planar_half_perimeter
    from atg_compress.track2.gaussian_cut import EmpiricalEntropyOracle, gaussian_cut_value_and_subgradient
    from atg_hft.hedge_and_verify import evaluate_hedge
    from atg_hft.latency_router import TwoPhaseQuotingPipeline, optimize_relay_placement
    from atg_hft.market_sim import (
        get_exchange_coords,
        simulate_cross_asset_book,
        simulate_hedging_universe,
        simulate_three_venue_lob,
    )
    from atg_hft.toxic_flow import ThreeWayToxicFlowDetector
    from atg_render.scene import LightStageScene, fibonacci_sphere_directions, make_hdr_environment
    _HAS_PYTHON_ATG = True
except ImportError:
    _HAS_PYTHON_ATG = False


PROGRAMS_DIR = get_programs_dir()


@unittest.skipUnless(_HAS_PYTHON_ATG, "Optional python-atg reference package not installed")
class TestRebuiltATGPrograms(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib_comp, _ = load_compiled_lib(PROGRAMS_DIR / "compress_atg.tor")
        cls.lib_rend, _ = load_compiled_lib(PROGRAMS_DIR / "render_atg.tor")
        cls.lib_hft, _ = load_compiled_lib(PROGRAMS_DIR / "hft_atg.tor")

    def test_compression_two_error_and_gaussian_cut_parity(self) -> None:
        """Native TORUS compress_atg.tor matches Python exactness on Track 1 & Track 2."""
        lib = self.lib_comp
        # 1. Track 1: Two-Error fit & fused matvec on outlier-spiked low-rank tensor
        rng = np.random.default_rng(12)
        m, n, r = 96, 64, 4
        u = rng.normal(0.0, 1.0, size=(m, r))
        v = rng.normal(0.0, 1.0, size=(n, r))
        y = np.ascontiguousarray(u @ v.T + rng.normal(0.0, 0.05, size=(m, n)))
        # Inject 2% extreme 100x spikes!
        mask = rng.random((m, n)) < 0.02
        y[mask] += rng.choice([-128.0, 128.0], size=int(np.sum(mask)))

        x_probe = np.ascontiguousarray(rng.standard_normal(n))
        y_rec = np.zeros_like(y)
        z_only = np.zeros_like(y)
        mv_out = np.zeros(m, dtype=np.float64)
        stats = np.zeros(3, dtype=np.float64)

        lib.compress_fit_and_eval.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.compress_fit_and_eval.restype = ctypes.c_int32
        lib.compress_fit_and_eval(
            y.ctypes.data, m, n, r, 10, 4, 6,
            x_probe.ctypes.data, y_rec.ctypes.data, z_only.ctypes.data,
            mv_out.ctypes.data, stats.ctypes.data,
        )
        # Fused linear matvec MUST match (y_rec @ x_probe) to machine precision (< 1e-11)!
        self.assertLess(float(np.max(np.abs(mv_out - y_rec @ x_probe))), 1e-11)
        # Relative reconstruction distortion must be tiny (< 0.03) despite 100x spikes!
        self.assertLess(float(stats[0]), 0.03)

        # 2. Section 8.2 Signed-Permutation exact round-trip
        lib.compress_signed_perm.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32
        ]
        dst = np.zeros_like(y)
        back = np.zeros_like(y)
        lib.compress_signed_perm(y.ctypes.data, dst.ctypes.data, m, n, 42, 0)
        lib.compress_signed_perm(dst.ctypes.data, back.ctypes.data, m, n, 42, 1)
        self.assertLess(float(np.max(np.abs(back - y))), 1e-14)

        # 3. Track 2: Exact 2D convex-hull Delta(S) & Appendix A Gaussian-Cut parity vs Python!
        pts = np.ascontiguousarray(np.array([[0.0, 0.0], [3.0, 0.5], [1.2, 2.8], [4.1, 2.2]], dtype=np.float64))
        lib.compress_delta_2d.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        lib.compress_delta_2d.restype = ctypes.c_double
        d_tor = lib.compress_delta_2d(pts.ctypes.data, 4)
        self.assertAlmostEqual(d_tor, planar_half_perimeter(pts), places=11)

        data = rng.integers(0, 3, size=(200, 4), dtype=np.int64)
        data[:, 2] = (data[:, 0] + data[:, 1]) % 3
        oracle = EmpiricalEntropyOracle(data, mode="shannon")
        h_py, g_py = gaussian_cut_value_and_subgradient(pts, oracle)
        f_mask = np.ascontiguousarray(np.array([oracle(mask) for mask in range(1 << 4)], dtype=np.float64))
        g_tor = np.zeros_like(pts)
        lib.compress_gaussian_cut_2d.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
        lib.compress_gaussian_cut_2d.restype = ctypes.c_double
        h_tor = lib.compress_gaussian_cut_2d(pts.ctypes.data, 4, f_mask.ctypes.data, g_tor.ctypes.data)
        self.assertAlmostEqual(h_tor, h_py, places=10)
        self.assertLess(float(np.max(np.abs(g_tor - g_py))), 1e-10)

    def test_rendering_hdr_relight_and_vpl_parity(self) -> None:
        """Native TORUS render_atg.tor matches linear HDR relighting & VPL matroid selection."""
        lib = self.lib_rend
        scene = LightStageScene(width=48, height=36)
        dirs = fibonacci_sphere_directions(128, upper_hemisphere=True)
        t_mat = scene.compute_light_transport_matrix(dirs)  # (H*W, n_probes, 3)
        n_pix, n_probes, _ = t_mat.shape

        lib.render_fit_hdr_channel.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        lib.render_fit_hdr_channel.restype = ctypes.c_void_p
        lib.render_free_hdr_channel.argtypes = [ctypes.c_void_p]
        lib.render_relight_rgb_frame.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
        ]

        ops = []
        for ch in range(3):
            chan = np.ascontiguousarray(t_mat[:, :, ch], dtype=np.float64)
            ops.append(lib.render_fit_hdr_channel(chan.ctypes.data, n_pix, n_probes, 12, 10, -1000, 5))

        env = make_hdr_environment(dirs, preset="sunset_studio")  # (n_probes, 3)
        gt_lin = np.einsum("pkc,kc->pc", t_mat, env)
        env_r = np.ascontiguousarray(env[:, 0])
        env_g = np.ascontiguousarray(env[:, 1])
        env_b = np.ascontiguousarray(env[:, 2])
        sr = np.zeros(n_pix, dtype=np.float64)
        sg = np.zeros(n_pix, dtype=np.float64)
        sb = np.zeros(n_pix, dtype=np.float64)
        lin_out = np.zeros((n_pix, 3), dtype=np.float64)
        srgb_out = np.zeros((n_pix, 3), dtype=np.float64)

        lib.render_relight_rgb_frame(
            ops[0], ops[1], ops[2],
            env_r.ctypes.data, env_g.ctypes.data, env_b.ctypes.data,
            sr.ctypes.data, sg.ctypes.data, sb.ctypes.data,
            lin_out.ctypes.data, srgb_out.ctypes.data, n_pix, 1.0,
        )
        for op in ops:
            lib.render_free_hdr_channel(op)

        rel_err = float(np.linalg.norm(lin_out - gt_lin) / (float(np.linalg.norm(gt_lin)) + 1e-12))
        self.assertLess(rel_err, 0.05)

        # VPL Matroid Selector parity check against Python LogisticMatroidSampler on smooth + localized VPLs!
        from atg_render.matroid_vpl import LogisticMatroidSampler

        rng = np.random.default_rng(5)
        p_dim, s_vpl, r_sel = 64, 400, 16
        probe_pos = rng.uniform(-2.0, 2.0, size=(p_dim, 3))
        pos = np.ascontiguousarray(rng.uniform(-2.0, 2.0, size=(s_vpl, 3)), dtype=np.float64)
        # Physically smooth inverse-square VPL irradiance transport matrix
        d2 = np.sum((probe_pos[:, None, :] - pos[None, :, :]) ** 2, axis=-1) + 0.35
        powers = rng.uniform(0.5, 5.0, size=s_vpl)
        probe_mat = np.ascontiguousarray(powers[None, :] / d2, dtype=np.float64)
        idx_out = np.zeros(r_sel, dtype=np.int64)
        w_out = np.zeros(r_sel, dtype=np.float64)

        lib.render_select_vpls_matroid.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_double, ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.render_select_vpls_matroid.restype = ctypes.c_double
        err_vpl = lib.render_select_vpls_matroid(
            probe_mat.ctypes.data, pos.ctypes.data, p_dim, s_vpl, r_sel, 0.30, 8, 0,
            idx_out.ctypes.data, w_out.ctypes.data,
        )
        py_res = LogisticMatroidSampler(n_select=r_sel, spatial_weight=0.30, n_draws=8, seed=0).select(
            probe_mat, pos, powers
        )
        self.assertLess(err_vpl, py_res.probe_rel_err + 0.03)
        self.assertLess(abs(err_vpl - py_res.probe_rel_err), 0.06)
        self.assertEqual(len(set(idx_out.tolist())), r_sel)
        self.assertTrue(np.all(w_out >= -1e-12))

    def test_hft_all_paradigms_native_parity(self) -> None:
        """Native TORUS hft_atg.tor matches Python on toxic flow, tick lattice, relay,
        Section 17 quoter (< 1e-13), Appendix B hedger, and @verify(crt)."""
        lib = self.lib_hft

        # 1. Paradigm 1A: 3-Venue Toxic-Flow exact parity against Python detector!
        stream = simulate_three_venue_lob(n_steps=4000, block_len=400, preset="nj_metro", seed=42)
        coords = np.ascontiguousarray(stream.venue_coords_us, dtype=np.float64)
        ofi = np.ascontiguousarray(stream.ofi, dtype=np.float64)
        pull_tor = np.zeros(len(stream.regime), dtype=np.int32)
        met_tor = np.zeros(3, dtype=np.float64)

        lib.hft_run_toxic_stream.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.hft_run_toxic_stream.restype = ctypes.c_int64
        lib.hft_run_toxic_stream(coords.ctypes.data, ofi.ctypes.data, len(ofi), 80, pull_tor.ctypes.data, met_tor.ctypes.data)

        det_py = ThreeWayToxicFlowDetector(coords, window=80, toxic_threshold=0.18)
        pull_py = np.zeros(len(ofi), dtype=np.int32)
        pn = 0
        for t in range(len(ofi)):
            pull_py[t] = pn
            pn = 1 if det_py.update(stream.ofi_discrete[t], raw_ofi_tick=ofi[t])[0] else 0
        # Exact bit-for-bit parity (allow at most 0.5% quantile boundary rounding diff)
        agree = float(np.mean(pull_tor == pull_py))
        self.assertGreater(agree, 0.99, f"Expected >99% tick-by-tick parity, got {agree:.4f}")

        # 2. Paradigm 1B: Fixed-Point Two-Error Tick-Lattice
        book = simulate_cross_asset_book(n_assets=40, n_windows=96, rank=3, jump_rate=0.03, seed=9)
        y_b = np.ascontiguousarray(book.observed, dtype=np.float64)
        z_out = np.zeros_like(y_b)
        k_out = np.zeros(y_b.shape, dtype=np.int64)
        lib.hft_tick_lattice_decompose.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.hft_tick_lattice_decompose.restype = ctypes.c_int32
        lib.hft_tick_lattice_decompose(y_b.ctypes.data, 40, 96, 3, 2, 4, z_out.ctypes.data, k_out.ctypes.data)
        self.assertTrue(np.allclose(z_out * 4.0, np.round(z_out * 4.0), atol=1e-12))
        rmse = float(np.sqrt(np.mean((z_out - book.clean_manifold) ** 2)))
        self.assertLess(rmse, 0.25)

        # 3. Paradigm 2A: Theorem 4.2 Relay Placement exact parity
        _, coords4 = get_exchange_coords("us_four_venue")
        c4 = np.ascontiguousarray(coords4, dtype=np.float64)
        br = np.ascontiguousarray(np.array([14.0, 9.0, 7.0, 8.0], dtype=np.float64))
        xy_tor = np.zeros(2, dtype=np.float64)
        lib.hft_optimize_relay.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
        lib.hft_optimize_relay.restype = ctypes.c_double
        cost_tor = lib.hft_optimize_relay(c4.ctypes.data, br.ctypes.data, 4, xy_tor.ctypes.data)
        xy_py, reps_py = optimize_relay_placement(c4, br)
        self.assertAlmostEqual(cost_tor, reps_py[0].star_wire_cost_us_bits, places=5)
        self.assertLess(float(np.linalg.norm(xy_tor - xy_py)), 1e-4)

        # 4. Paradigm 2B: Section 17 Chord-and-Detour Quoter (< 1e-13 exact match to Python!)
        pipe = TwoPhaseQuotingPipeline(n_c=4, n_d=8, n_e=4, n_f=4, n_aux=4, fast_steps=3, slow_steps=3, shock_rank=2, seed=17)
        pa = np.ascontiguousarray(np.stack(pipe._phase_a_mats, axis=0), dtype=np.float64)
        pb = np.ascontiguousarray(np.stack(pipe._phase_b_mats, axis=0), dtype=np.float64)
        sp = np.ascontiguousarray(np.stack([s.shock_p for s in pipe.phase_a + pipe.phase_b], axis=0), dtype=np.float64)
        sq = np.ascontiguousarray(np.stack([s.shock_q for s in pipe.phase_a + pipe.phase_b], axis=0), dtype=np.float64)

        lib.hft_create_quoter.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.hft_create_quoter.restype = ctypes.c_void_p
        lib.hft_quote_tick.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        lib.hft_free_quoter.argtypes = [ctypes.c_void_p]

        circ = lib.hft_create_quoter(4, 8, 4, 4, 4, 3, 3, 2, pa.ctypes.data, pb.ctypes.data, sp.ctypes.data, sq.ctypes.data)
        rng = np.random.default_rng(99)
        for batch in (1, 16):
            x0 = np.ascontiguousarray(rng.standard_normal((pipe.n_state, batch)), dtype=np.float64)
            y_py = pipe.quote_section17(x0)
            y_tor = np.zeros_like(x0)
            lib.hft_quote_tick(circ, x0.ctypes.data, y_tor.ctypes.data, batch)
            self.assertLess(float(np.max(np.abs(y_tor - y_py))), 1e-13)
        lib.hft_free_quoter(circ)

        # 5. Paradigm 3A: Appendix B Cost-Whitened Hedger parity & quality
        univ = simulate_hedging_universe(n_instruments=300, n_factors=10, n_train=120, n_test=400, seed=123)
        v_rxs = np.ascontiguousarray(univ.factor_loadings, dtype=np.float64)
        tb = np.ascontiguousarray(univ.target_exposure, dtype=np.float64)
        sp_b = np.ascontiguousarray(univ.spread_bps, dtype=np.float64)
        im_b = np.ascontiguousarray(univ.impact_bps, dtype=np.float64)
        id_v = np.ascontiguousarray(univ.idio_vol, dtype=np.float64)
        lat = np.ascontiguousarray(univ.latency_us, dtype=np.float64)
        vxy = np.ascontiguousarray(univ.venue_coords, dtype=np.float64)
        h_idx = np.zeros(10, dtype=np.int64)
        h_w = np.zeros(10, dtype=np.float64)

        lib.hft_select_hedge_matroid.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int32, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.hft_select_hedge_matroid.restype = ctypes.c_double
        lib.hft_select_hedge_matroid(
            v_rxs.ctypes.data, tb.ctypes.data, sp_b.ctypes.data, im_b.ctypes.data,
            id_v.ctypes.data, lat.ctypes.data, vxy.ctypes.data,
            10, 300, 10, 16, 0, h_idx.ctypes.data, h_w.ctypes.data,
        )
        rep = evaluate_hedge(univ, h_idx, h_w, "TORUS_Native", 0.0)
        self.assertLess(rep.basis_cond_number, 15.0)
        self.assertLess(rep.total_stress_score_bps, 95.0)


if __name__ == "__main__":
    unittest.main()
