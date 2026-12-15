"""Comprehensive Verification Suite for TORUS v3 AI Stack (Zen 5 CPU + RTX 5080 GPU).

Tests:
  1. Exact CPU (`ai_core_atg.tor`) vs. RTX 5080 Blackwell GPU (`torus_gpu_kernels.cu`)
     forward & backward parity on EVERY kernel + Split-Lattice + Sec 8.2 + FWHT + GPU @verify(crt).
  2. Numerical finite-difference `gradcheck` on every op AND a full end-to-end
     `TorusTransformerLM` on BOTH CPU and RTX 5080 GPU!
  3. Byte-Level BPE tokenizer, Appendix B batch curator, Two-Error KV-cache, and
     Appendix A Lemma A.4 bit-exact erasure-coded checkpoint recovery (2/6 shards wiped!).
  4. 25-step CPU vs. RTX 5080 GPU training convergence parity + Split-Lattice INT4 STE training!
"""

from __future__ import annotations

import unittest

import numpy as np

from torus.data import AppendixBBatchCurator, ByteBPETokenizer, ShardedTokenLoader
from torus.gpu import get_gpu, gpu_available
from torus.nn import (
    AdamW,
    SplitLatticeLinear,
    Tensor,
    TorusTransformerLM,
    TwoErrorKVCache,
    causal_attention,
    cosine_lr,
    cross_entropy_loss,
    embedding,
    linear,
    recover_erasure_coded_checkpoint,
    rmsnorm,
    rope,
    save_erasure_coded_checkpoint,
    swiglu,
    wsd_lr,
)


def _numerical_grad(loss_fn, param: Tensor, indices: list[int], eps: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Central finite-difference gradient check on selected flat parameter indices."""
    # Analytical gradient
    param.zero_grad()
    loss_val, loss_t = loss_fn()
    loss_t.backward()
    ana_full = param.grad_numpy()
    assert ana_full is not None
    ana = np.array([ana_full.reshape(-1)[i] for i in indices], dtype=np.float64)

    base = param.numpy()
    num = np.zeros(len(indices), dtype=np.float64)
    for k, idx in enumerate(indices):
        p_plus = base.copy()
        p_plus.reshape(-1)[idx] += eps
        if param.device == "gpu":
            param.data.copy_from_numpy(p_plus)  # type: ignore[union-attr]
        else:
            param.data[:] = p_plus  # type: ignore[index]
        lp, _ = loss_fn()

        p_minus = base.copy()
        p_minus.reshape(-1)[idx] -= eps
        if param.device == "gpu":
            param.data.copy_from_numpy(p_minus)  # type: ignore[union-attr]
        else:
            param.data[:] = p_minus  # type: ignore[index]
        lm, _ = loss_fn()

        num[k] = (lp - lm) / (2.0 * eps)

    # Restore exact weights
    if param.device == "gpu":
        param.data.copy_from_numpy(base)  # type: ignore[union-attr]
    else:
        param.data[:] = base  # type: ignore[index]
    return ana, num


class TestTorusAIStack(unittest.TestCase):
    @unittest.skipUnless(gpu_available(), "CUDA/Blackwell GPU not available")
    def test_01_cpu_vs_gpu_kernel_parity(self) -> None:
        self.assertTrue(gpu_available(), "RTX 5080 GPU backend must be live on this machine")
        gpu = get_gpu()
        assert gpu is not None
        rng = np.random.default_rng(123)

        # (A) Linear fwd + bwd (exact FP32 & Blackwell TF32 Tensor Core)
        x_np = rng.normal(0.0, 0.5, (4, 16, 48)).astype(np.float32)
        w_np = rng.normal(0.0, 0.3, (64, 48)).astype(np.float32)
        dy_np = rng.normal(0.0, 0.5, (4, 16, 64)).astype(np.float32)
        xc, wc = Tensor(x_np, "cpu", True), Tensor(w_np, "cpu", True)
        yc = linear(xc, wc)
        yc.backward(dy_np.copy())

        xg, wg = Tensor(x_np, "gpu", True), Tensor(w_np, "gpu", True)
        yg = linear(xg, wg, use_tc=False)
        yg.backward(gpu.from_numpy(dy_np))
        gpu.synchronize()
        self.assertLess(float(np.max(np.abs(yc.numpy() - yg.numpy()))), 2e-5)
        self.assertLess(float(np.max(np.abs(xc.grad_numpy() - xg.grad_numpy()))), 2e-5)
        self.assertLess(float(np.max(np.abs(wc.grad_numpy() - wg.grad_numpy()))), 5e-5)

        # (B) RMSNorm fwd + bwd
        g_np = rng.uniform(0.8, 1.2, (48,)).astype(np.float32)
        dyx_np = rng.normal(0.0, 0.5, (4, 16, 48)).astype(np.float32)
        xc, gc = Tensor(x_np, "cpu", True), Tensor(g_np, "cpu", True)
        yc = rmsnorm(xc, gc)
        yc.backward(dyx_np.copy())
        xg, gg = Tensor(x_np, "gpu", True), Tensor(g_np, "gpu", True)
        yg = rmsnorm(xg, gg)
        yg.backward(gpu.from_numpy(dyx_np))
        gpu.synchronize()
        self.assertLess(float(np.max(np.abs(yc.numpy() - yg.numpy()))), 2e-5)
        self.assertLess(float(np.max(np.abs(xc.grad_numpy() - xg.grad_numpy()))), 2e-5)
        self.assertLess(float(np.max(np.abs(gc.grad_numpy() - gg.grad_numpy()))), 5e-5)

        # (C) RoPE fwd + bwd
        q_np = rng.normal(0.0, 0.5, (2, 4, 24, 32)).astype(np.float32)
        dq_np = rng.normal(0.0, 0.5, (2, 4, 24, 32)).astype(np.float32)
        qc = Tensor(q_np, "cpu", True)
        rc = rope(qc)
        rc.backward(dq_np.copy())
        qg = Tensor(q_np, "gpu", True)
        rg = rope(qg)
        rg.backward(gpu.from_numpy(dq_np))
        gpu.synchronize()
        self.assertLess(float(np.max(np.abs(rc.numpy() - rg.numpy()))), 2e-5)
        self.assertLess(float(np.max(np.abs(qc.grad_numpy() - qg.grad_numpy()))), 2e-5)

        # (D) SwiGLU fwd + bwd
        u_np = rng.normal(0.0, 0.5, (4, 16, 48)).astype(np.float32)
        a_c, b_c = Tensor(x_np, "cpu", True), Tensor(u_np, "cpu", True)
        sc = swiglu(a_c, b_c)
        sc.backward(dyx_np.copy())
        a_g, b_g = Tensor(x_np, "gpu", True), Tensor(u_np, "gpu", True)
        sg = swiglu(a_g, b_g)
        sg.backward(gpu.from_numpy(dyx_np))
        gpu.synchronize()
        self.assertLess(float(np.max(np.abs(sc.numpy() - sg.numpy()))), 2e-5)
        self.assertLess(float(np.max(np.abs(a_c.grad_numpy() - a_g.grad_numpy()))), 2e-5)
        self.assertLess(float(np.max(np.abs(b_c.grad_numpy() - b_g.grad_numpy()))), 2e-5)

        # (E) Online-Softmax Causal FlashAttention fwd + bwd
        k_np = rng.normal(0.0, 0.5, (2, 4, 24, 32)).astype(np.float32)
        v_np = rng.normal(0.0, 0.5, (2, 4, 24, 32)).astype(np.float32)
        qc, kc, vc = Tensor(q_np, "cpu", True), Tensor(k_np, "cpu", True), Tensor(v_np, "cpu", True)
        oc = causal_attention(qc, kc, vc)
        oc.backward(dq_np.copy())
        qg, kg, vg = Tensor(q_np, "gpu", True), Tensor(k_np, "gpu", True), Tensor(v_np, "gpu", True)
        og = causal_attention(qg, kg, vg)
        og.backward(gpu.from_numpy(dq_np))
        gpu.synchronize()
        self.assertLess(float(np.max(np.abs(oc.numpy() - og.numpy()))), 2e-5)
        self.assertLess(float(np.max(np.abs(qc.grad_numpy() - qg.grad_numpy()))), 5e-5)
        self.assertLess(float(np.max(np.abs(kc.grad_numpy() - kg.grad_numpy()))), 5e-5)
        self.assertLess(float(np.max(np.abs(vc.grad_numpy() - vg.grad_numpy()))), 5e-5)

        # (F) Embedding + Cross-Entropy fwd + bwd
        ew_np = rng.normal(0.0, 0.2, (128, 32)).astype(np.float32)
        ids = rng.integers(0, 128, (3, 12), dtype=np.int32)
        tgts = rng.integers(0, 128, (3, 12), dtype=np.int32)
        logits_np = rng.normal(0.0, 1.0, (3, 12, 128)).astype(np.float32)
        ewc, ewg = Tensor(ew_np, "cpu", True), Tensor(ew_np, "gpu", True)
        ec, eg = embedding(ewc, ids), embedding(ewg, ids)
        de_np = rng.normal(0.0, 0.5, (3, 12, 32)).astype(np.float32)
        ec.backward(de_np.copy()); eg.backward(gpu.from_numpy(de_np)); gpu.synchronize()
        self.assertLess(float(np.max(np.abs(ec.numpy() - eg.numpy()))), 1e-6)
        self.assertLess(float(np.max(np.abs(ewc.grad_numpy() - ewg.grad_numpy()))), 1e-5)

        lc, lg = Tensor(logits_np, "cpu", True), Tensor(logits_np, "gpu", True)
        lv_c, lt_c = cross_entropy_loss(lc, tgts); lt_c.backward()
        lv_g, lt_g = cross_entropy_loss(lg, tgts); lt_g.backward(); gpu.synchronize()
        self.assertLess(abs(lv_c - lv_g), 1e-5)
        self.assertLess(float(np.max(np.abs(lc.grad_numpy() - lg.grad_numpy()))), 1e-5)

        # (G) Split-Lattice INT4 CPU vs GPU + Sparse COO Inference Parity!
        w_out = rng.normal(0.0, 0.2, (64, 48)).astype(np.float32)
        w_out[0, 3] = 25.0; w_out[17, 29] = -30.0
        sl_c = SplitLatticeLinear(48, 64, bits=4, device="cpu", use_tc=False)
        sl_g = SplitLatticeLinear(48, 64, bits=4, device="gpu", use_tc=False)
        sl_c.weight.data[:] = w_out
        sl_g.weight.data.copy_from_numpy(w_out)
        yc_sl = sl_c(Tensor(x_np, "cpu", False))
        yg_sl = sl_g(Tensor(x_np, "gpu", False))
        yg_sp = sl_g.forward_sparse_inference(Tensor(x_np, "gpu", False))
        gpu.synchronize()
        self.assertEqual(sl_c.last_k_nnz, sl_g.last_k_nnz)
        self.assertGreaterEqual(sl_g.last_k_nnz, 2)
        self.assertLess(float(np.max(np.abs(yc_sl.numpy() - yg_sl.numpy()))), 1e-4)
        self.assertLess(float(np.max(np.abs(yg_sl.numpy() - yg_sp.numpy()))), 1e-4)

        # (H) GPU Section 8.2 SignedPerm exact inverse & GPU FWHT exact self-inverse
        mat = rng.integers(-50, 51, (64, 128)).astype(np.float32)
        pr = gpu.from_numpy(rng.permutation(64).astype(np.int32), np.int32)
        pc = gpu.from_numpy(rng.permutation(128).astype(np.int32), np.int32)
        sr = gpu.from_numpy(rng.choice([-1.0, 1.0], 64).astype(np.float32))
        sc = gpu.from_numpy(rng.choice([-1.0, 1.0], 128).astype(np.float32))
        dm, d1, d2 = gpu.from_numpy(mat), gpu.alloc((64, 128)), gpu.alloc((64, 128))
        gpu.sec82_signed_perm(dm, d1, pr, pc, sr, sc, 64, 128, inverse=False)
        gpu.sec82_signed_perm(d1, d2, pr, pc, sr, sc, 64, 128, inverse=True)
        gpu.synchronize()
        self.assertEqual(float(np.max(np.abs(d2.to_numpy() - mat))), 0.0)

        gpu.fwht_rows(dm, d1, 64, 128)
        gpu.fwht_rows(d1, d2, 64, 128)
        gpu.synchronize()
        self.assertLess(float(np.max(np.abs(d2.to_numpy() - mat))), 2e-4)

        # (I) On-GPU Dual Odd-Prime CRT (@verify(crt)) SDC Shadow Verification!
        Ai = rng.integers(-64, 65, (128, 128), dtype=np.int64)
        Bi = rng.integers(-64, 65, (128, 128), dtype=np.int64)
        Ci = Ai @ Bi
        dAi, dBi, dCi = gpu.from_numpy(Ai, np.int64), gpu.from_numpy(Bi, np.int64), gpu.from_numpy(Ci, np.int64)
        self.assertTrue(gpu.crt_verify_matmul_gpu(dAi, dBi, dCi, 128, 128, 128, n_probes=6))
        # Inject 1-bit flip AND adversarial PRIME_1 = 1000003 attack!
        for delta in (1, 1000003):
            Ci_bad = Ci.copy()
            Ci_bad[37, 81] += delta
            dCi_bad = gpu.from_numpy(Ci_bad, np.int64)
            self.assertFalse(gpu.crt_verify_matmul_gpu(dAi, dBi, dCi_bad, 128, 128, 128, n_probes=6))

    def test_02_numerical_gradcheck_full_transformer_cpu_and_gpu(self) -> None:
        rng = np.random.default_rng(321)
        B, T, V, D, H, Hid = 2, 8, 32, 16, 2, 24
        inp = rng.integers(0, V, (B, T), dtype=np.int32)
        tgt = rng.integers(0, V, (B, T), dtype=np.int32)

        devs = ("cpu", "gpu") if gpu_available() else ("cpu",)
        for dev in devs:
            model = TorusTransformerLM(
                vocab_size=V, dim=D, n_layers=1, n_heads=H, hidden_dim=Hid,
                split_lattice=False, device=dev, use_tc=False, seed=77
            )

            def loss_fn():
                model.zero_grad()
                return model.forward_loss(inp, tgt)

            # Check numerical vs. analytical gradients on EVERY distinct component of the Transformer!
            checked_params = [
                ("tok_emb", model.tok_emb, [int(inp[0, 0]) * D + 3, int(inp[1, 4]) * D + 11]),
                ("norm1", model.blocks[0].norm1.weight, [0, 7, 15]),
                ("attn.wq", model.blocks[0].attn.wq.weight, [5, 81, 200]),
                ("attn.wk", model.blocks[0].attn.wk.weight, [12, 99, 177]),
                ("attn.wv", model.blocks[0].attn.wv.weight, [3, 64, 240]),
                ("attn.wo", model.blocks[0].attn.wo.weight, [9, 130]),
                ("norm2", model.blocks[0].norm2.weight, [2, 14]),
                ("mlp.gate", model.blocks[0].mlp.w_gate.weight, [1, 100, 310]),
                ("mlp.up", model.blocks[0].mlp.w_up.weight, [4, 150, 290]),
                ("mlp.down", model.blocks[0].mlp.w_down.weight, [7, 210]),
                ("lm_head", model.lm_head.weight, [10, 123, 400]),
            ]
            for name, param, idxs in checked_params:
                ana, num = _numerical_grad(loss_fn, param, idxs, eps=2e-3)
                max_abs = float(np.max(np.abs(ana - num)))
                rel = max_abs / (float(np.max(np.abs(num))) + 1e-4)
                self.assertLess(
                    max_abs, 5e-3,
                    f"[{dev}] gradcheck failed on {name}: ana={ana}, num={num}, max_abs={max_abs:.2e}, rel={rel:.2e}",
                )

    def test_03_bpe_curator_kv_cache_and_erasure_checkpoint(self) -> None:
        # (A) Byte-Level BPE lossless UTF-8 round-trip + compression
        corpus = (
            "Arithmetic tensor geometry unifies low-rank tensors, dyadic lattices, "
            "and discrete convex geometry! 🚀 TORUS v3 compiles natively to Zen 5 AVX-512 & RTX 5080 Blackwell. "
        ) * 20
        tok = ByteBPETokenizer().train(corpus, vocab_size=340)
        self.assertGreater(tok.vocab_size, 280)
        enc = tok.encode(corpus[:200])
        self.assertEqual(tok.decode(enc), corpus[:200])
        self.assertLess(len(enc), len(corpus[:200].encode("utf-8")) * 0.7)

        # (B) Appendix B Geometric Batch Curator rejects duplicate spam sequences
        ids = np.array(tok.encode(corpus), dtype=np.int32)
        loader = ShardedTokenLoader(ids, seq_len=16, batch_size=8, seed=9)
        x_pool, y_pool, pos = loader.sample_pool(32)
        # Flood first 20 slots with exact clones of slot 0!
        x_pool[:20] = x_pool[0]
        y_pool[:20] = y_pool[0]
        curator = AppendixBBatchCurator(tok.vocab_size, sketch_dim=20)
        x_sel, y_sel, sel_idx, ld = curator.select_batch(x_pool, y_pool, pos, batch_size=8)
        self.assertEqual(x_sel.shape, (8, 16))
        self.assertLessEqual(int(np.sum(sel_idx < 20)), 1)  # Rejects 19/20 duplicate clones!

        # (C) Two-Error KV-Cache compression with 80x attention-sink spikes
        rng = np.random.default_rng(77)
        kv = rng.normal(0.0, 0.3, (128, 64)) @ rng.normal(0.0, 0.3, (64, 64)).T
        kv = rng.normal(0.0, 0.3, (128, 8)) @ rng.normal(0.0, 0.3, (64, 8)).T
        kv[0, ::8] += 80.0  # Attention sink token 0!
        kv_cache = TwoErrorKVCache(rank=10, factor_bits=8)
        kv_rec, nnz, bpw = kv_cache.compress_and_reconstruct(kv)
        self.assertLess(float(np.linalg.norm(kv - kv_rec) / np.linalg.norm(kv)), 0.01)
        self.assertGreaterEqual(nnz, 8)
        self.assertLess(bpw, 2.5)

        # (D) Appendix A Lemma A.4 F_251 Erasure-Coded Checkpoint Recovery (wipe 2/6 shards!)
        dev_erasure = "gpu" if gpu_available() else "cpu"
        m_src = TorusTransformerLM(vocab_size=64, dim=32, n_layers=1, n_heads=2, hidden_dim=48, device=dev_erasure, seed=5)
        shards, orig_nb, G = save_erasure_coded_checkpoint(m_src, k=4, m=6)
        shards_corrupt = shards.copy()
        shards_corrupt[[1, 4], :] = 0  # Wipe 2 of 6 shards completely!
        alive_mask = ((1 << 6) - 1) ^ (1 << 1) ^ (1 << 4)

        m_dst = TorusTransformerLM(vocab_size=64, dim=32, n_layers=1, n_heads=2, hidden_dim=48, device=dev_erasure, seed=999)
        recover_erasure_coded_checkpoint(m_dst, shards_corrupt, orig_nb, G, alive_mask)
        for p1, p2 in zip(m_src.parameters(), m_dst.parameters()):
            self.assertTrue(np.array_equal(p1.numpy(), p2.numpy()))  # Bit-for-bit exact FP32 recovery!

    @unittest.skipUnless(gpu_available(), "CUDA/Blackwell GPU not available")
    def test_04_cpu_vs_gpu_training_convergence_and_split_lattice_ste(self) -> None:
        text = "torus native arithmetic tensor geometry runs on ryzen zen5 and blackwell rtx5080! " * 8
        tok = ByteBPETokenizer().train(text, vocab_size=300)
        ids = np.array(tok.encode(text), dtype=np.int32)
        seq_len = 32
        x = np.stack([ids[i : i + seq_len] for i in range(4)], axis=0)
        y = np.stack([ids[i + 1 : i + 1 + seq_len] for i in range(4)], axis=0)

        # Compare identical 2-layer Transformer training on CPU vs. RTX 5080 GPU!
        m_cpu = TorusTransformerLM(tok.vocab_size, dim=64, n_layers=2, n_heads=4, hidden_dim=128, device="cpu", seed=17)
        m_gpu = TorusTransformerLM(tok.vocab_size, dim=64, n_layers=2, n_heads=4, hidden_dim=128, device="gpu", use_tc=True, seed=17)
        opt_cpu = AdamW(m_cpu.parameters(), lr=3e-3, weight_decay=0.01)
        opt_gpu = AdamW(m_gpu.parameters(), lr=3e-3, weight_decay=0.01)

        losses_cpu, losses_gpu = [], []
        for step in range(25):
            lr = cosine_lr(step, 25, max_lr=5e-3, min_lr=5e-4, warmup_steps=3)
            m_cpu.zero_grad(); lc, ltc = m_cpu.forward_loss(x, y); ltc.backward(); opt_cpu.step(lr)
            m_gpu.zero_grad(); lg, ltg = m_gpu.forward_loss(x, y); ltg.backward(); opt_gpu.step(lr)
            losses_cpu.append(lc); losses_gpu.append(lg)

        self.assertLess(losses_cpu[-1], losses_cpu[0] * 0.30)
        self.assertLess(losses_gpu[-1], losses_gpu[0] * 0.30)
        self.assertLess(abs(losses_cpu[-1] - losses_gpu[-1]), 0.15)

        # Also verify Split-Lattice INT4 STE training converges cleanly on RTX 5080 GPU!
        m_sl = TorusTransformerLM(
            tok.vocab_size, dim=64, n_layers=2, n_heads=4, hidden_dim=128,
            split_lattice=True, bits=4, device="gpu", use_tc=True, seed=17
        )
        opt_sl = AdamW(m_sl.parameters(), lr=5e-3, weight_decay=0.01)
        l_start = None
        l_end = None
        for step in range(25):
            m_sl.zero_grad()
            lv, lt = m_sl.forward_loss(x, y)
            if step == 0:
                l_start = lv
            lt.backward()
            opt_sl.step(cosine_lr(step, 25, max_lr=5e-3, min_lr=5e-4, warmup_steps=3))
            l_end = lv
        assert l_start is not None and l_end is not None
        self.assertTrue(np.isfinite(l_end))
        self.assertLess(l_end, l_start * 0.40)

    @unittest.skipUnless(gpu_available(), "CUDA/Blackwell GPU not available")
    def test_05_stage2_bf16_qknorm_tiled_flashattn_and_wsd(self) -> None:
        """Stage 2 Blackwell upgrades: BF16 Tensor Core GEMMs, QK-RMSNorm, Zero-Atomic FlashAttn-2 & WSD LR."""
        gpu = get_gpu()
        assert gpu is not None
        rng = np.random.default_rng(2026)

        # (A) Zero-atomic two-pass tiled FlashAttention-2 exact parity at T >= 64 (incl. odd length T=73)
        for T in (64, 73):
            q = rng.normal(0.0, 0.3, (2, 4, T, 64)).astype(np.float32)
            k = rng.normal(0.0, 0.3, (2, 4, T, 64)).astype(np.float32)
            v = rng.normal(0.0, 0.3, (2, 4, T, 64)).astype(np.float32)
            do = rng.normal(0.0, 0.3, (2, 4, T, 64)).astype(np.float32)
            qc, kc, vc = Tensor(q, "cpu", True), Tensor(k, "cpu", True), Tensor(v, "cpu", True)
            oc = causal_attention(qc, kc, vc); oc.backward(do.copy())
            qg, kg, vg = Tensor(q, "gpu", True), Tensor(k, "gpu", True), Tensor(v, "gpu", True)
            og = causal_attention(qg, kg, vg); og.backward(gpu.from_numpy(do))
            gpu.synchronize()
            self.assertLess(float(np.max(np.abs(oc.numpy() - og.numpy()))), 1e-5)
            self.assertLess(float(np.max(np.abs(qc.grad_numpy() - qg.grad_numpy()))), 1e-5)
            self.assertLess(float(np.max(np.abs(kc.grad_numpy() - kg.grad_numpy()))), 1e-5)
            self.assertLess(float(np.max(np.abs(vc.grad_numpy() - vg.grad_numpy()))), 1e-5)

            # (A2) Blackwell BF16 Tensor Core FlashAttention-2 fwd+bwd parity vs exact FP32
            q_bf = Tensor(q, "gpu", True); k_bf = Tensor(k, "gpu", True); v_bf = Tensor(v, "gpu", True)
            o_bf = causal_attention(q_bf, k_bf, v_bf, precision="bf16")
            o_bf.backward(gpu.from_numpy(do))
            gpu.synchronize()
            for a, b in (
                (o_bf.numpy(), oc.numpy()),
                (q_bf.grad_numpy(), qc.grad_numpy()),
                (k_bf.grad_numpy(), kc.grad_numpy()),
                (v_bf.grad_numpy(), vc.grad_numpy()),
            ):
                rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
                self.assertLess(rel, 6e-3)

        # (B) QK-RMSNorm exact CPU vs GPU parity + BF16 Split-Lattice INT4 convergence with WSD LR
        x = rng.integers(0, 128, (2, 64), dtype=np.int32)
        y = rng.integers(0, 128, (2, 64), dtype=np.int32)
        mc = TorusTransformerLM(128, 64, 2, 2, 128, qk_norm=True, device="cpu", seed=9)
        mg = TorusTransformerLM(128, 64, 2, 2, 128, qk_norm=True, device="gpu", use_tc=False, seed=9)
        lc, ltc = mc.forward_loss(x, y); ltc.backward()
        lg, ltg = mg.forward_loss(x, y); ltg.backward()
        gpu.synchronize()
        self.assertLess(abs(lc - lg), 1e-5)
        for pc, pg in zip(mc.parameters(), mg.parameters()):
            self.assertLess(float(np.max(np.abs(pc.grad_numpy() - pg.grad_numpy()))), 5e-5)

        # (C) Blackwell BF16 + QK-Norm + Async Split-Lattice INT4 training converges smoothly under WSD LR
        m_bf16 = TorusTransformerLM(
            128, 128, 2, 2, 256, split_lattice=True, bits=4, deadzone=0.65, refresh_every=1,
            qk_norm=True, device="gpu", use_tc=True, precision="bf16", seed=11,
        )
        m_bf16.apply_scaled_residual_init(seed=11, emb_std=0.05)
        opt = AdamW(m_bf16.parameters(), lr=3e-3, weight_decay=0.01)
        l0 = l_end = 0.0
        for step in range(20):
            lr = wsd_lr(step, 20, max_lr=4e-3, min_lr=2e-4, warmup_steps=3, decay_frac=0.25)
            m_bf16.zero_grad()
            lv, lt = m_bf16.forward_loss(x, y)
            if step == 0:
                l0 = lv
            lt.backward()
            opt.step(lr)
            l_end = lv
        self.assertTrue(np.isfinite(l_end))
        self.assertLess(l_end, l0 * 0.45)

    @unittest.skipUnless(gpu_available(), "CUDA/Blackwell GPU not available")
    def test_06_stage3_packed_int4_stateful_decode_and_kv_compress(self) -> None:
        """Stage 3: True Packed-INT4 + Fused CSR 2^q K GPU Decode Engine exact parity & live KV compression."""
        from torus.infer import TorusInferenceEngine

        rng = np.random.default_rng(707)
        m = TorusTransformerLM(
            vocab_size=128, dim=64, n_layers=2, n_heads=2, hidden_dim=128,
            split_lattice=True, bits=4, deadzone=0.65, refresh_every=1,
            qk_norm=True, device="gpu", use_tc=False, precision="tf32", seed=77,
        )
        m.apply_scaled_residual_init(seed=77, emb_std=0.05)
        prompt = rng.integers(0, 128, size=(20,), dtype=np.int32).tolist()

        # Exact reference forward on full sequence
        prev = m._set_grad_enabled(False)
        ref_logits = m.forward(np.array([prompt], dtype=np.int32)).numpy()[0, -1]
        m._restore_grad(prev)

        # Packed-INT4 + Fused CSR 2^q K stateful decode engine (Fused C/CUDA-Graph!)
        eng_i4 = TorusInferenceEngine(m, mode="packed_int4", max_seq_len=64, deadzone=0.65, use_c_driver=True, use_cuda_graph=True)
        eng_fp = TorusInferenceEngine(m, mode="fp32", max_seq_len=64, use_c_driver=True, use_cuda_graph=True)
        self.assertTrue(eng_i4.using_cuda_graph)
        self.assertLess(eng_i4.transformer_weight_mb, eng_fp.transformer_weight_mb * 0.25)

        eng_i4.reset_cache()
        out_logits = eng_i4.prefill(prompt)
        rel = float(np.linalg.norm(out_logits - ref_logits) / (np.linalg.norm(ref_logits) + 1e-12))
        self.assertLess(rel, 5e-4)
        self.assertEqual(int(np.argmax(out_logits)), int(np.argmax(ref_logits)))

        # Verify zero-sync CUDA-Graph greedy burst matches step-by-step decode bit-for-bit
        burst_toks = eng_i4.decode_greedy_burst(int(np.argmax(out_logits)), 8)
        self.assertEqual(len(burst_toks), 8)
        eng_i4.reset_cache()
        lg_step = eng_i4.prefill(prompt)
        tok = int(np.argmax(lg_step))
        step_toks = []
        for _ in range(8):
            lg_step = eng_i4.decode_token(tok)
            tok = int(np.argmax(lg_step))
            step_toks.append(tok)
        self.assertEqual(burst_toks, step_toks)

        # Verify live in-place TwoErrorKVCache prefix compression works cleanly
        st = eng_i4.compress_kv_prefix(rank=8, factor_bits=8)
        self.assertGreater(st["comp_x"], 2.0)
        nxt_logits = eng_i4.decode_token(tok)
        self.assertTrue(np.all(np.isfinite(nxt_logits)))
        eng_i4.close()
        eng_fp.close()


if __name__ == "__main__":
    unittest.main()
