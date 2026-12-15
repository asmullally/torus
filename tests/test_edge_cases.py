"""Edge-case and regression tests verifying all audited fixes in TORUS (compiler, CPU/GPU, AI, inference)."""

from __future__ import annotations

import ctypes
import unittest

import numpy as np

from torus import TorusError, check_program, load_compiled_lib, parse_source
from torus._paths import get_programs_dir
from torus.gpu import get_gpu, gpu_available
from torus.nn import (
    AdamW,
    CausalBlockKVCompressor,
    SplitLatticeLinear,
    Tensor,
    TorusTransformerLM,
    TwoErrorKVCache,
    causal_attention,
    cosine_lr,
    cross_entropy_loss,
    recover_erasure_coded_checkpoint_chunked,
    rmsnorm,
    save_erasure_coded_checkpoint_chunked,
    wsd_lr,
)


class TestTorusCompilerAndCPUEdgeCases(unittest.TestCase):
    def test_f32_binary_type_inference_and_immutability(self) -> None:
        src_ok = """
        export fn add_f32(a: f32, b: f32) -> f32 {
            let c: f32 = a + b;
            return c;
        }
        """
        check_program(parse_source(src_ok))
        lib, _ = load_compiled_lib(src_ok, is_file=False)
        lib.add_f32.argtypes = [ctypes.c_float, ctypes.c_float]
        lib.add_f32.restype = ctypes.c_float
        self.assertAlmostEqual(lib.add_f32(1.25, 2.5), 3.75, places=5)

        src_immut = """
        export fn bad_mut(x: f64) -> f64 {
            let y: f64 = x;
            y = x + 1.0;
            return y;
        }
        """
        with self.assertRaises(TorusError):
            check_program(parse_source(src_immut))

    def test_verify_crt_param_count_and_simd_placement(self) -> None:
        bad_crt = """
        @verify(crt, probes=4)
        export fn short_crt(a: i64[], b: i64[]) -> i32 {
            return crt_check_status;
        }
        """
        with self.assertRaises(TorusError):
            check_program(parse_source(bad_crt))

        bad_simd = """
        export fn bad_simd_fn() -> i32 {
            @simd
            let x: i32 = 1;
            return x;
        }
        """
        with self.assertRaises(TorusError):
            parse_source(bad_simd)

    def test_tensor_reshape_neg1_rmsnorm_frozen_and_weighted_ce(self) -> None:
        x = Tensor(np.arange(24, dtype=np.float32).reshape(2, 12), device="cpu", requires_grad=True)
        xr = x.reshape(2, -1, 3)
        self.assertEqual(xr.shape, (2, 4, 3))
        with self.assertRaises(ValueError):
            x.reshape(5, -1)

        # Frozen gamma in rmsnorm CPU backward must not populate gamma.grad
        g_frozen = Tensor(np.ones((12,), dtype=np.float32), device="cpu", requires_grad=False)
        y = rmsnorm(x, g_frozen)
        y.backward(np.ones_like(y.numpy()))
        self.assertIsNone(g_frozen.grad)
        self.assertIsNotNone(x.grad)

        # Weighted CE zero weights -> 0 loss and 0 grad; OOB target raises ValueError
        lg = Tensor(np.zeros((2, 4, 8), dtype=np.float32), device="cpu", requires_grad=True)
        tgts = np.zeros((2, 4), dtype=np.int32)
        lv, lt = cross_entropy_loss(lg, tgts, token_weights=np.zeros((2, 4), dtype=np.float32))
        lt.backward()
        self.assertEqual(lv, 0.0)
        self.assertEqual(float(np.max(np.abs(lg.grad_numpy()))), 0.0)
        with self.assertRaises(ValueError):
            cross_entropy_loss(lg, np.full((2, 4), 99, dtype=np.int32))

    def test_split_lattice_deadzone_cold_start_and_eval_invariance(self) -> None:
        self.assertEqual(SplitLatticeLinear.recommended_deadzone(2), 0.45)
        self.assertEqual(SplitLatticeLinear.recommended_deadzone(4), 0.65)
        sl = SplitLatticeLinear(16, 12, bits=4, deadzone=0.65, device="cpu")
        x = Tensor(np.random.default_rng(1).normal(size=(4, 16)).astype(np.float32), device="cpu", requires_grad=False)
        # Cold-start sparse inference must auto-initialize and match W_eff forward!
        y_sp = sl.forward_sparse_inference(x)
        step_before = sl._step
        sl.weight.requires_grad = False
        y_ev = sl(x)
        self.assertEqual(sl._step, step_before)  # Eval must not mutate step counter!
        self.assertLess(float(np.max(np.abs(y_sp.numpy() - y_ev.numpy()))), 1e-4)

    def test_strictly_causal_block_kv_equivalence_and_zero_future_leakage(self) -> None:
        """CausalBlockKVCompressor must match exact attention losslessly AND have ZERO future leakage!"""
        rng = np.random.default_rng(42)
        B, H, T, Dh = 1, 2, 32, 16
        q = rng.normal(0.0, 0.5, (B, H, T, Dh)).astype(np.float32)
        k = rng.normal(0.0, 0.5, (B, H, T, Dh)).astype(np.float32)
        v = rng.normal(0.0, 0.5, (B, H, T, Dh)).astype(np.float32)

        # (1) Identity / uncompressed check: block_size >= T -> exact match to causal_attention!
        kvc = TwoErrorKVCache(rank=8, factor_bits=8)
        cb_exact = CausalBlockKVCompressor(kvc, block_size=64, post_rope=True)
        out_cb = cb_exact.attend_causal(q, k, v, k, v)
        out_ref = causal_attention(Tensor(q, "cpu"), Tensor(k, "cpu"), Tensor(v, "cpu")).numpy()
        self.assertLess(float(np.max(np.abs(out_cb - out_ref))), 1e-5)

        # (2) Strict causality check: mutating token T-1 (or ANY token in last block) MUST NOT change
        # ANY output token in strictly earlier blocks 0..block_size-1 or token t < mutated_pos!
        model = TorusTransformerLM(vocab_size=32, dim=32, n_layers=1, n_heads=2, hidden_dim=64, qk_norm=True, device="cpu", seed=7)
        toks_a = rng.integers(0, 32, (1, 32), dtype=np.int32)
        toks_b = toks_a.copy()
        toks_b[0, 20:] = (toks_b[0, 20:] + 7) % 32  # Mutate tokens 20..31!

        for post_rope in (True, False):
            comp_a = CausalBlockKVCompressor(TwoErrorKVCache(rank=4, factor_bits=8), block_size=8, post_rope=post_rope)
            comp_b = CausalBlockKVCompressor(TwoErrorKVCache(rank=4, factor_bits=8), block_size=8, post_rope=post_rope)
            lg_a = model.forward(toks_a, kv_compressor=comp_a).numpy()
            lg_b = model.forward(toks_b, kv_compressor=comp_b).numpy()
            # Every output logit at positions 0..19 MUST be identical (zero future leakage)!
            max_diff_past = float(np.max(np.abs(lg_a[0, :20] - lg_b[0, :20])))
            self.assertLess(max_diff_past, 1e-5, f"Causal leakage detected (post_rope={post_rope}): {max_diff_past}")

    def test_chunked_erasure_recovery_and_adamw_nan_guard(self) -> None:
        m_src = TorusTransformerLM(vocab_size=32, dim=16, n_layers=1, n_heads=2, hidden_dim=32, device="cpu", seed=12)
        chunks, lens, G = save_erasure_coded_checkpoint_chunked(m_src, k=4, m=6, chunk_bytes=2048)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0].dtype, np.uint8)
        corrupt = [c.copy() for c in chunks]
        for c in corrupt:
            c[[0, 5], :] = 0
        alive_mask = ((1 << 6) - 1) ^ (1 << 0) ^ (1 << 5)
        m_dst = TorusTransformerLM(vocab_size=32, dim=16, n_layers=1, n_heads=2, hidden_dim=32, device="cpu", seed=99)
        recover_erasure_coded_checkpoint_chunked(m_dst, corrupt, lens, G, alive_mask)
        for p1, p2 in zip(m_src.all_parameters(), m_dst.all_parameters()):
            self.assertTrue(np.array_equal(p1.numpy(), p2.numpy()))

        # AdamW NaN gradient guard + state_dict round-trip
        p = Tensor(np.ones((4, 4), dtype=np.float32), device="cpu", requires_grad=True)
        opt = AdamW([p], lr=1e-2)
        p.grad = np.full((4, 4), np.nan, dtype=np.float32)
        gn = opt.step()
        self.assertTrue(np.isnan(gn))
        self.assertEqual(opt.skipped_steps, 1)
        self.assertTrue(np.all(np.isfinite(p.numpy())))
        p.grad = np.ones((4, 4), dtype=np.float32)
        opt.step()
        sd = opt.state_dict()
        opt2 = AdamW([p], lr=1e-2)
        opt2.load_state_dict(sd)
        self.assertEqual(opt2.t, opt.t)

        # LR schedule edge cases
        self.assertAlmostEqual(cosine_lr(10, 5, 1e-3, 1e-5, warmup_steps=10), 1e-5)
        self.assertAlmostEqual(wsd_lr(0, 10, 1e-3, 1e-5, warmup_steps=0, decay_frac=0.5), 1e-3)

    def test_tor_program_boundary_guards(self) -> None:
        pdir = get_programs_dir()
        lib_s, _ = load_compiled_lib(pdir / "sensing_atg.tor")
        lib_s.sensing_centered_rmse.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        lib_s.sensing_centered_rmse.restype = ctypes.c_double
        dummy = np.zeros(1, dtype=np.float64)
        self.assertEqual(lib_s.sensing_centered_rmse(dummy.ctypes.data, dummy.ctypes.data, 0), 0.0)

        lib_st, _ = load_compiled_lib(pdir / "storage_atg.tor")
        lib_st.storage_eval_code_3d.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p,
        ]
        lib_st.storage_eval_code_3d.restype = ctypes.c_double
        self.assertEqual(lib_st.storage_eval_code_3d(dummy.ctypes.data, dummy.ctypes.data, 4, 25, 251, 8, dummy.ctypes.data), -1.0)


@unittest.skipUnless(gpu_available(), "CUDA/Blackwell GPU not available")
class TestTorusGPUEdgeCases(unittest.TestCase):
    def test_gpu_view_alive_and_dh128_decode_and_crt_overflow_safe(self) -> None:
        from torus.infer import TorusInferenceEngine

        gpu = get_gpu()
        assert gpu is not None

        # _GpuView supports to_numpy() and clone() without false freed error
        t = Tensor(np.arange(16, dtype=np.float32).reshape(4, 4), device="gpu")
        tv = t.reshape(2, -1)
        self.assertTrue(np.array_equal(tv.numpy(), np.arange(16, dtype=np.float32).reshape(2, 8)))
        self.assertTrue(np.array_equal(tv.data.clone().to_numpy(), tv.numpy()))  # type: ignore[union-attr]

        # Weighted CE exact CPU vs GPU parity
        rng = np.random.default_rng(19)
        lg_np = rng.normal(size=(2, 8, 16)).astype(np.float32)
        tgts = rng.integers(0, 16, size=(2, 8), dtype=np.int32)
        wts = rng.uniform(0.0, 2.0, size=(2, 8)).astype(np.float32)
        lc, lg = Tensor(lg_np, "cpu", True), Tensor(lg_np, "gpu", True)
        vc, tc = cross_entropy_loss(lc, tgts, token_weights=wts); tc.backward()
        vg, tg = cross_entropy_loss(lg, tgts, token_weights=wts); tg.backward(); gpu.synchronize()
        self.assertLess(abs(vc - vg), 1e-5)
        self.assertLess(float(np.max(np.abs(lc.grad_numpy() - lg.grad_numpy()))), 1e-5)

        # GPU CRT overflow safety on large int64 values (~1e12 products)
        a_big = np.full((32, 32), 100_000, dtype=np.int64)
        b_big = np.full((32, 32), 100_000, dtype=np.int64)
        c_big = a_big @ b_big
        self.assertTrue(gpu.crt_verify_matmul_gpu(gpu.from_numpy(a_big, np.int64), gpu.from_numpy(b_big, np.int64), gpu.from_numpy(c_big, np.int64), 32, 32, 32, n_probes=6))
        c_bad = c_big.copy()
        c_bad[5, 7] += 1
        self.assertFalse(gpu.crt_verify_matmul_gpu(gpu.from_numpy(a_big, np.int64), gpu.from_numpy(b_big, np.int64), gpu.from_numpy(c_bad, np.int64), 32, 32, 32, n_probes=6))

        # Head-dim = 128 generalized Blackwell CUDA-Graph decode + Python fallback parity!
        m128 = TorusTransformerLM(vocab_size=64, dim=256, n_layers=1, n_heads=2, hidden_dim=256, split_lattice=True, qk_norm=True, device="cpu", seed=33)
        m128.apply_scaled_residual_init(seed=33)
        eng_cg = TorusInferenceEngine(m128, mode="packed_int4", max_seq_len=32, use_c_driver=True, use_cuda_graph=True)
        eng_py = TorusInferenceEngine(m128, mode="packed_int4", max_seq_len=32, use_c_driver=False, use_cuda_graph=False)
        self.assertEqual(eng_cg.head_dim, 128)
        self.assertTrue(eng_cg.using_cuda_graph)
        prompt = [1, 5, 9, 13, 21]
        l_cg = eng_cg.prefill(prompt)
        l_py = eng_py.prefill(prompt)
        self.assertLess(float(np.linalg.norm(l_cg - l_py) / (np.linalg.norm(l_py) + 1e-12)), 1e-4)
        # OOB token raises ValueError; max_new_tokens=0 yields nothing
        with self.assertRaises(ValueError):
            eng_cg.decode_token(999)
        self.assertEqual(eng_cg.generate(prompt, max_new_tokens=0), [])
        eng_cg.close()
        eng_py.close()


if __name__ == "__main__":
    unittest.main()
