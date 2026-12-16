"""Unit tests for the zero-SDK HuggingFace / GQA inference engine (`hf_loader`, `hf_infer`).

Verifies against an independent NumPy reference on a synthetic Qwen2.5-style
2-layer GQA `.safetensors` checkpoint (BF16 weights, QKV bias, half-split RoPE
with theta=1_000_000, tied BF16 embeddings/LM head):
  1. Pure-Python `SafetensorsReader` + BF16 round-trip.
  2. `grouped_int4` (symmetric & asymmetric) and `split_lattice_int4` kernel exactness.
  3. Chunked Tensor-Core `prefill()` vs. CUDA-Graph `decode_step()` vs. NumPy reference.
  4. `decode_greedy_burst()` bit-exact parity with repeated `argmax(decode_step())`.
  5. On-GPU `eval_window_nll()` vs. exact NumPy log-softmax cross-entropy.
"""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from torus.gpu import get_gpu, gpu_available
from torus.hf_loader import SafetensorsReader, bf16_to_f32, f32_to_bf16
from torus.hf_infer import HfInferenceEngine, pack_grouped_int4, pack_q6_0, pack_split_lattice_v2


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header: dict[str, object] = {}
    blobs: list[bytes] = []
    off = 0
    for name, (dt, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hb = json.dumps(header).encode("utf-8")
    # Pad header to 8 bytes for clean alignment
    pad = (8 - (len(hb) % 8)) % 8
    hb += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


def _rmsnorm_np(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * w


def _rope_half_np(x: np.ndarray, theta: float) -> np.ndarray:
    # x: (T, H, Dh)
    T, H, Dh = x.shape
    half = Dh // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float64) * 2.0 / Dh))
    pos = np.arange(T, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]
    cs = np.cos(freqs).astype(np.float32)[:, None, :]
    sn = np.sin(freqs).astype(np.float32)[:, None, :]
    x0, x1 = x[..., :half], x[..., half:]
    return np.concatenate([x0 * cs - x1 * sn, x1 * cs + x0 * sn], axis=-1)


def _qwen_ref_np(weights_f32: dict[str, np.ndarray], cfg: dict, ids: np.ndarray) -> np.ndarray:
    L = cfg["num_hidden_layers"]
    H = cfg["num_attention_heads"]
    H_kv = cfg["num_key_value_heads"]
    Dh = cfg["hidden_size"] // H
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    T = len(ids)
    x = weights_f32["model.embed_tokens.weight"][ids].astype(np.float32)
    for i in range(L):
        p = f"model.layers.{i}"
        h = _rmsnorm_np(x, weights_f32[f"{p}.input_layernorm.weight"], eps)
        q = (h @ weights_f32[f"{p}.self_attn.q_proj.weight"].T + weights_f32[f"{p}.self_attn.q_proj.bias"]).reshape(T, H, Dh)
        k = (h @ weights_f32[f"{p}.self_attn.k_proj.weight"].T + weights_f32[f"{p}.self_attn.k_proj.bias"]).reshape(T, H_kv, Dh)
        v = (h @ weights_f32[f"{p}.self_attn.v_proj.weight"].T + weights_f32[f"{p}.self_attn.v_proj.bias"]).reshape(T, H_kv, Dh)
        q = _rope_half_np(q, theta)
        k = _rope_half_np(k, theta)
        rep = H // H_kv
        k_exp = np.repeat(k, rep, axis=1)  # (T, H, Dh)
        v_exp = np.repeat(v, rep, axis=1)
        scores = np.einsum("thd,shd->hts", q, k_exp) / np.sqrt(Dh)
        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
        scores = scores + mask[None, :, :]
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        o = np.einsum("hts,shd->thd", probs, v_exp).reshape(T, H * Dh)
        x = x + o @ weights_f32[f"{p}.self_attn.o_proj.weight"].T
        h2 = _rmsnorm_np(x, weights_f32[f"{p}.post_attention_layernorm.weight"], eps)
        gate = h2 @ weights_f32[f"{p}.mlp.gate_proj.weight"].T
        up = h2 @ weights_f32[f"{p}.mlp.up_proj.weight"].T
        act = (gate / (1.0 + np.exp(-gate))) * up
        x = x + act @ weights_f32[f"{p}.mlp.down_proj.weight"].T
    hf = _rmsnorm_np(x, weights_f32["model.norm.weight"], eps)
    return hf @ weights_f32["model.embed_tokens.weight"].T


def _make_tiny_qwen(tmp: Path, seed: int = 7) -> tuple[dict, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    cfg = {
        "model_type": "qwen2",
        "num_hidden_layers": 2,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 320,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
    }
    (tmp / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    D, Hid, H, H_kv, V = 256, 512, 4, 2, 320
    Dh = D // H  # 64
    raw_tensors: dict[str, tuple[str, np.ndarray]] = {}
    ref_f32: dict[str, np.ndarray] = {}

    def _add_bf16(name: str, shape: tuple[int, ...], scale: float = 0.05) -> None:
        arr = rng.normal(0.0, scale, size=shape).astype(np.float32)
        if arr.ndim == 2:
            # Plant a few 15x outliers so Split-Lattice CSR path is actively exercised!
            m = rng.random(shape) < 0.015
            arr[m] *= 15.0
        b = f32_to_bf16(arr)
        raw_tensors[name] = ("BF16", b)
        ref_f32[name] = bf16_to_f32(b)

    def _add_norm(name: str, dim: int) -> None:
        arr = (1.0 + rng.normal(0.0, 0.05, size=(dim,))).astype(np.float32)
        b = f32_to_bf16(arr)
        raw_tensors[name] = ("BF16", b)
        ref_f32[name] = bf16_to_f32(b)

    _add_bf16("model.embed_tokens.weight", (V, D), 0.1)
    _add_norm("model.norm.weight", D)
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}"
        _add_norm(f"{p}.input_layernorm.weight", D)
        _add_norm(f"{p}.post_attention_layernorm.weight", D)
        _add_bf16(f"{p}.self_attn.q_proj.weight", (H * Dh, D))
        _add_bf16(f"{p}.self_attn.q_proj.bias", (H * Dh,), 0.05)
        _add_bf16(f"{p}.self_attn.k_proj.weight", (H_kv * Dh, D))
        _add_bf16(f"{p}.self_attn.k_proj.bias", (H_kv * Dh,), 0.05)
        _add_bf16(f"{p}.self_attn.v_proj.weight", (H_kv * Dh, D))
        _add_bf16(f"{p}.self_attn.v_proj.bias", (H_kv * Dh,), 0.05)
        _add_bf16(f"{p}.self_attn.o_proj.weight", (D, H * Dh))
        _add_bf16(f"{p}.mlp.gate_proj.weight", (Hid, D))
        _add_bf16(f"{p}.mlp.up_proj.weight", (Hid, D))
        _add_bf16(f"{p}.mlp.down_proj.weight", (D, Hid))
    _write_safetensors(tmp / "model.safetensors", raw_tensors)
    return cfg, ref_f32


class TestHfLoaderCPU(unittest.TestCase):
    def test_bf16_roundtrip_and_safetensors_reader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            cfg, ref = _make_tiny_qwen(p)
            with SafetensorsReader(p) as r:
                self.assertIn("model.embed_tokens.weight", r)
                self.assertEqual(r.tensors["model.embed_tokens.weight"].shape, (cfg["vocab_size"], cfg["hidden_size"]))
                emb = r.get_f32("model.embed_tokens.weight")
                np.testing.assert_allclose(emb, ref["model.embed_tokens.weight"], atol=0.0)


@unittest.skipUnless(gpu_available(), "CUDA GPU not available")
class TestHfInferenceGPU(unittest.TestCase):
    def test_grouped_int4_gemv_and_dequant_exactness(self) -> None:
        g = get_gpu()
        assert g is not None
        rng = np.random.default_rng(42)
        W = rng.normal(0.0, 0.2, size=(96, 256)).astype(np.float32)
        x = rng.normal(0.0, 1.0, size=(256,)).astype(np.float32)
        bias = rng.normal(0.0, 0.1, size=(96,)).astype(np.float32)
        x_d = g.from_numpy(x, np.float32)
        b_d = g.from_numpy(bias, np.float32)
        for gs in (16, 32, 64, 128):
            for asym in (False, True):
                pw = pack_grouped_int4(W, g, group_size=gs, asymmetric=asym)
                w16 = g.alloc((96, 256), np.uint16)
                g.grouped_int4_dequant_bf16(pw.w_packed, pw.scales_bf16, pw.zeros_bf16, w16, 96, 256, gs)
                w_dq = bf16_to_f32(w16.to_numpy())
                y_d = g.alloc((96,), np.float32)
                g.grouped_int4_gemv(pw.w_packed, pw.scales_bf16, pw.zeros_bf16, x_d, y_d, 96, 256, gs, bias=b_d)
                y_got = y_d.to_numpy()
                y_ref = w_dq @ x + bias
                self.assertLess(float(np.max(np.abs(y_got - y_ref))), 2e-2, f"gs={gs}, asym={asym}")

    def test_bf16_and_quantized_prefill_decode_nll_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            cfg, ref = _make_tiny_qwen(p, seed=11)
            ids = np.array([5, 19, 3, 211, 88, 14, 0, 319, 42, 77, 13, 9, 102, 55, 61, 8, 29, 4, 17], dtype=np.int32)
            logits_ref = _qwen_ref_np(ref, cfg, ids)

            # 1. Native BF16 vs NumPy reference
            eng = HfInferenceEngine(p, mode="bf16", max_seq_len=64, prefill_chunk=8, lm_chunk=6)
            try:
                self.assertTrue(eng.using_cuda_graph)
                last_pre = eng.prefill(ids, return_last_logits=True)
                assert last_pre is not None
                diff_ref = float(np.max(np.abs(last_pre - logits_ref[-1])))
                rel_ref = float(np.linalg.norm(last_pre - logits_ref[-1]) / (np.linalg.norm(logits_ref[-1]) + 1e-12))
                cos_ref = float(np.dot(last_pre, logits_ref[-1]) / (np.linalg.norm(last_pre) * np.linalg.norm(logits_ref[-1])))
                self.assertGreater(cos_ref, 0.9999)
                self.assertLess(rel_ref, 0.015, f"max_diff={diff_ref:.4f}, max_logit={np.max(np.abs(logits_ref[-1])):.4f}")

                # Token-by-token CUDA-Graph decode must match prefill last logit!
                eng.reset_cache()
                last_dec = None
                for tok in ids:
                    last_dec = eng.decode_step(int(tok))
                assert last_dec is not None
                rel_pd = float(np.linalg.norm(last_pre - last_dec) / (np.linalg.norm(last_pre) + 1e-12))
                self.assertLess(rel_pd, 0.015)

                # Greedy burst parity
                eng.reset_cache()
                l0 = eng.prefill(ids[:-1], return_last_logits=True)
                assert l0 is not None
                first_t = int(ids[-1])
                burst = eng.decode_greedy_burst(first_t, 5)
                eng.reset_cache()
                eng.prefill(ids[:-1], return_last_logits=False)
                cur = first_t
                seq = []
                for _ in range(5):
                    lg = eng.decode_step(cur)
                    cur = int(np.argmax(lg))
                    seq.append(cur)
                self.assertEqual(burst, seq)

                # Exact GPU NLL vs NumPy log-softmax NLL (with score_start=5 strided test!)
                nll_gpu, cnt = eng.eval_window_nll(ids, score_start=5)
                self.assertEqual(cnt, len(ids) - 5)
                lg_s = logits_ref[4:-1]  # predicts ids[5:]
                tg_s = ids[5:]
                lse = np.log(np.sum(np.exp(lg_s - lg_s.max(axis=-1, keepdims=True)), axis=-1)) + lg_s.max(axis=-1)
                nll_ref = float(np.sum(lse - lg_s[np.arange(len(tg_s)), tg_s]))
                self.assertAlmostEqual(nll_gpu / cnt, nll_ref / cnt, delta=0.02)

                mb = eng.memory_breakdown()
                self.assertGreater(mb["total_weights_mib"], 0.0)
                self.assertGreater(mb["peak_live_buffers_mib"], 0.0)
                self.assertGreaterEqual(mb["cumem_delta_peak_mib"], 0.0)
            finally:
                eng.close()

            # 2. All quantized modes + tied Q8_0 / grouped_int4 embeddings: prefill vs CUDA-Graph decode parity!
            for kw in (
                {"mode": "rtn_row_int4"},
                {"mode": "grouped_int4", "group_size": 32, "asymmetric": False},
                {"mode": "grouped_int4", "group_size": 32, "asymmetric": True},
                {"mode": "grouped_int4", "group_size": 32, "embed_mode": "q8_0"},
                {"mode": "grouped_int4", "group_size": 32, "embed_mode": "grouped_int4"},
                {"mode": "split_lattice_int4", "deadzone": 0.65, "embed_mode": "q8_0"},
                {"mode": "grouped_int4", "group_size": 32, "mse_clip": True, "embed_mode": "q6_0"},
                {"mode": "sl_v2_int4", "group_size": 64, "outlier_pct": 0.015, "embed_mode": "q8_0"},
                {"mode": "sl_v2_int4", "group_size": 32, "outlier_pct": 0.01, "embed_mode": "q6_0"},
                {"mode": "sl_v2_int4", "group_size": 128, "outlier_pct": 0.0, "embed_mode": "q6_0"},
                {"mode": "sl_v2_int3", "group_size": 64, "outlier_pct": 0.02, "embed_mode": "q6_0"},
                {"mode": "sl_v2_int3", "group_size": 128, "outlier_pct": 0.025, "embed_mode": "q8_0"},
                {"mode": "sl_v2_int2", "group_size": 128, "outlier_pct": 0.04, "asymmetric": True, "embed_mode": "q6_0"},
                {"mode": "sl_v2_int2", "group_size": 64, "outlier_pct": 0.025, "asymmetric": False, "embed_mode": "q8_0"},
            ):
                eq = HfInferenceEngine(p, max_seq_len=64, prefill_chunk=8, lm_chunk=6, **kw)
                try:
                    self.assertTrue(eq.using_cuda_graph, f"no CUDA graph for {kw}")
                    self.assertTrue(eq.embed_tied_with_head, f"should stay tied for {kw}")
                    lp = eq.prefill(ids, return_last_logits=True)
                    assert lp is not None
                    eq.reset_cache()
                    ld = None
                    for tok in ids:
                        ld = eq.decode_step(int(tok))
                    assert ld is not None
                    cos = float(np.dot(lp, ld) / (np.linalg.norm(lp) * np.linalg.norm(ld)))
                    self.assertGreater(cos, 0.999, f"prefill/decode mismatch for {kw}: cos={cos:.6f}")
                    if kw["mode"] == "split_lattice_int4" or (kw["mode"].startswith("sl_v2_") and kw.get("outlier_pct", 0.0) > 0):
                        self.assertGreater(eq.memory_breakdown()["k_nnz"], 0, f"expected k_nnz>0 for {kw}")
                finally:
                    eq.close()

    def test_sl_v2_additive_split_and_q6_exactness(self) -> None:
        g = get_gpu()
        assert g is not None
        rng = np.random.default_rng(123)
        M, K = 64, 512
        W = rng.normal(0.0, 0.05, size=(M, K)).astype(np.float32)
        # Plant a massive 500x outlier to force additive |k| > 127 splitting across adjacent u16 slots!
        W[3, 17] = 25.0
        W[3, 300] = -18.5
        W[19, 255] = 40.0
        h2 = rng.uniform(0.5, 5.0, size=(K,)).astype(np.float32)
        w16 = g.alloc((M, K), np.uint16)
        for bits, asym in ((4, False), (3, False), (2, True), (2, False)):
            for gs in (16, 64):
                sv = pack_split_lattice_v2(W, g, bits=bits, group_size=gs, outlier_pct=0.02, asymmetric=asym, h2=h2)
                g.sl_v2_dequant_bf16(
                    sv.w_packed, sv.w_aux, sv.scales_fp16,
                    sv.k_row_ptr, sv.k_tile_cnt, sv.k_entries, sv.k_q_exp,
                    w16, M, K, gs, sv.flag,
                )
                wdq = bf16_to_f32(w16.to_numpy())
                # Extreme outliers must be recovered accurately without clipping!
                self.assertLess(abs(float(wdq[3, 17]) - 25.0), 0.35, f"bits={bits} gs={gs} asym={asym} split err: {wdq[3,17]}")
                self.assertLess(abs(float(wdq[3, 300]) + 18.5), 0.35, f"bits={bits} gs={gs} asym={asym} split err: {wdq[3,300]}")
                self.assertLess(abs(float(wdq[19, 255]) - 40.0), 0.5, f"bits={bits} gs={gs} asym={asym} split err: {wdq[19,255]}")
        # Q6_0 exactness vs dequant
        q6 = pack_q6_0(W, g, group_size=32)
        g.q6_0_dequant_bf16_ptr(q6.w_lo4.ptr.value, q6.w_hi2.ptr.value, q6.scales_fp16.ptr.value, w16, M, K, 32)
        wdq6 = bf16_to_f32(w16.to_numpy())
        rel = float(np.linalg.norm(wdq6 - W) / np.linalg.norm(W))
        self.assertLess(rel, 0.03)

    def test_mixed_group_k_bits_and_untied_head_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            cfg, ref = _make_tiny_qwen(p, seed=19)
            # Rewrite as untied checkpoint with distinct lm_head.weight
            cfg["tie_word_embeddings"] = False
            (p / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            rng = np.random.default_rng(23)
            raw = {k: ("BF16", f32_to_bf16(v)) for k, v in ref.items()}
            raw["lm_head.weight"] = ("BF16", f32_to_bf16(rng.normal(0.0, 0.08, size=(cfg["vocab_size"], cfg["hidden_size"])).astype(np.float32)))
            _write_safetensors(p / "model.safetensors", raw)

            ids = np.array([1, 7, 13, 42, 5, 19, 100, 3], dtype=np.int32)
            mixed_gs = {"q": 32, "k": 32, "v": 16, "o": 32, "gate": 64, "up": 64, "down": 16}

            # Verify exact zero-sum FFN scale offset + v_proj delta vs uniform g=32
            eu = HfInferenceEngine(p, mode="grouped_int4", group_size=32, mse_clip=True, embed_mode="grouped_int4", head_mode="q6_0", max_seq_len=64, prefill_chunk=8, lm_chunk=6)
            em = HfInferenceEngine(p, mode="grouped_int4", group_size_map=mixed_gs, mse_clip=True, embed_mode="grouped_int4", head_mode="q6_0", max_seq_len=64, prefill_chunk=8, lm_chunk=6)
            try:
                self.assertFalse(em.embed_tied_with_head)
                self.assertEqual(em.tok_emb.mode_id, 2)
                self.assertEqual(em.lm_head.mode_id, 5)
                du = sum(l.weight_bytes for l in eu.layers)
                dm = sum(l.weight_bytes for l in em.layers)
                # v_proj: 2 layers * 128 * 256 weights, +0.50 bpw = +4096 bytes exact
                self.assertEqual(dm - du, 2 * 128 * 256 // 16)
                lp = em.prefill(ids, return_last_logits=True)
                assert lp is not None
                em.reset_cache()
                ld = None
                for t in ids:
                    ld = em.decode_step(int(t))
                assert ld is not None
                self.assertGreater(float(np.dot(lp, ld) / (np.linalg.norm(lp) * np.linalg.norm(ld))), 0.999)
            finally:
                eu.close()
                em.close()

            # Verify sl_v2 mixed-group + non-uniform K% (with exact 0.0 on gate/up) + mixed bits (3/4 and 2/4 asym)
            for kw in (
                {"mode": "sl_v2_int4", "group_size_map": mixed_gs, "outlier_pct_map": {"q": 0.005, "k": 0.005, "v": 0.03, "o": 0.01, "gate": 0.0, "up": 0.0, "down": 0.025}},
                {"mode": "sl_v2_int3", "group_size_map": mixed_gs, "bits_map": {"v": 4, "down": 4}, "outlier_pct_map": {"v": 0.02, "down": 0.02, "gate": 0.005, "up": 0.005, "q": 0.005, "k": 0.005, "o": 0.01}},
                {"mode": "sl_v2_int2", "group_size_map": mixed_gs, "bits_map": {"v": 4, "down": 4}, "asymmetric": True, "outlier_pct": 0.02},
            ):
                eq = HfInferenceEngine(p, embed_mode="grouped_int4", head_mode="q6_0", max_seq_len=64, prefill_chunk=8, lm_chunk=6, **kw)
                try:
                    self.assertTrue(eq.using_cuda_graph)
                    if kw["mode"] == "sl_v2_int4":
                        self.assertEqual(eq.layers[0].w_gate.weight.k_nnz, 0)  # type: ignore[union-attr]
                        self.assertGreater(eq.layers[0].w_down.weight.k_nnz, 0)  # type: ignore[union-attr]
                    lp = eq.prefill(ids, return_last_logits=True)
                    assert lp is not None
                    eq.reset_cache()
                    ld = None
                    for t in ids:
                        ld = eq.decode_step(int(t))
                    assert ld is not None
                    self.assertGreater(float(np.dot(lp, ld) / (np.linalg.norm(lp) * np.linalg.norm(ld))), 0.999, f"mismatch for {kw}")
                finally:
                    eq.close()

            # Reject mismatched gate/up group_size and unknown keys
            with self.assertRaises(ValueError):
                HfInferenceEngine(p, mode="grouped_int4", group_size_map={"gate": 32, "up": 64})
            with self.assertRaises(ValueError):
                HfInferenceEngine(p, mode="grouped_int4", group_size_map={"bad_proj": 32})

    def test_vram_resident_kv_cache_modes_and_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # Build Dh=128 tiny Qwen2 (L=2, D=256, H=2, H_kv=1, Dh=128) with strong shifted K bias!
            rng = np.random.default_rng(77)
            cfg = {
                "model_type": "qwen2", "num_hidden_layers": 2, "hidden_size": 256,
                "intermediate_size": 512, "num_attention_heads": 2, "num_key_value_heads": 1,
                "vocab_size": 320, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
                "tie_word_embeddings": True,
            }
            (p / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            raw: dict[str, tuple[str, np.ndarray]] = {}
            def _a(nm: str, sh: tuple[int, ...], sc: float = 0.04, shift: float = 0.0) -> None:
                raw[nm] = ("BF16", f32_to_bf16(rng.normal(shift, sc, size=sh).astype(np.float32)))
            _a("model.embed_tokens.weight", (320, 256), 0.1)
            raw["model.norm.weight"] = ("BF16", f32_to_bf16(np.ones((256,), dtype=np.float32)))
            for i in range(2):
                pr = f"model.layers.{i}"
                raw[f"{pr}.input_layernorm.weight"] = ("BF16", f32_to_bf16(np.ones((256,), dtype=np.float32)))
                raw[f"{pr}.post_attention_layernorm.weight"] = ("BF16", f32_to_bf16(np.ones((256,), dtype=np.float32)))
                _a(f"{pr}.self_attn.q_proj.weight", (256, 256))
                _a(f"{pr}.self_attn.q_proj.bias", (256,), 0.05)
                _a(f"{pr}.self_attn.k_proj.weight", (128, 256))
                # Shifted +12.0 K bias on low-frequency RoPE dims mimics Qwen2.5 (verifies (scale, min)!)
                kb = rng.normal(0.0, 0.25, size=(128,)).astype(np.float32)
                kb[48:64] += 12.0
                kb[112:128] -= 12.0
                raw[f"{pr}.self_attn.k_proj.bias"] = ("BF16", f32_to_bf16(kb))
                _a(f"{pr}.self_attn.v_proj.weight", (128, 256))
                _a(f"{pr}.self_attn.v_proj.bias", (128,), 0.05)
                _a(f"{pr}.self_attn.o_proj.weight", (256, 256))
                _a(f"{pr}.mlp.gate_proj.weight", (512, 256))
                _a(f"{pr}.mlp.up_proj.weight", (512, 256))
                _a(f"{pr}.mlp.down_proj.weight", (256, 512))
            _write_safetensors(p / "model.safetensors", raw)

            # 290 tokens crosses pos=4 sink + 2 full 128-token block retirements (131, 259) + 30 active tail!
            from torus.gpu import get_gpu
            g = get_gpu()
            ids = rng.integers(0, 320, size=(290,), dtype=np.int32)
            g.reset_peak_memory()
            eb = HfInferenceEngine(p, mode="bf16", kv_mode="bf16", max_seq_len=4096, prefill_chunk=128, lm_chunk=64)
            try:
                ref_lg = eb.prefill(ids, return_last_logits=True)
                assert ref_lg is not None
                mb_ref = eb.memory_breakdown()
            finally:
                eb.close()
                del eb

            for min_ratio, min_ref_cos, kw in (
                (3.0, 0.995, {"kv_mode": "kivi_int4"}),
                (2.8, 0.997, {"kv_mode": "kivi_int4", "kv_k_gs": 32, "kv_v_gs": 32}),
                (3.8, 0.980, {"kv_mode": "kivi_4_2"}),
                (5.7, 0.950, {"kv_mode": "kivi_int2"}),
                (4.4, 0.975, {"kv_mode": "kivi_int2", "kv_k_gs": 32, "kv_v_gs": 32}),
                (6.0, 0.935, {"kv_mode": "sl_kv_factored", "kv_rank": 16, "kv_sp_max": 0}),
                (5.2, 0.940, {"kv_mode": "sl_kv_factored", "kv_rank": 16, "kv_sp_max": 328}),
                (3.1, 0.970, {"kv_mode": "sl_kv_factored", "kv_rank": 32, "kv_sp_max": 328}),
            ):
                g.reset_peak_memory()
                eq = HfInferenceEngine(p, mode="bf16", max_seq_len=4096, prefill_chunk=128, lm_chunk=64, **kw)
                try:
                    self.assertTrue(eq.using_cuda_graph, f"no CUDA graph for {kw}")
                    # Incremental prefill spanning awkward non-aligned boundaries (3, 130, 157 = 290)
                    eq.reset_cache()
                    eq.prefill(ids[:3], return_last_logits=False)
                    eq.prefill(ids[3:133], return_last_logits=False)
                    lp = eq.prefill(ids[133:], return_last_logits=True)
                    assert lp is not None
                    mb = eq.memory_breakdown()
                    self.assertGreaterEqual(mb["kv_compression_ratio"], min_ratio, f"{kw}: ratio={mb['kv_compression_ratio']}")
                    self.assertLess(mb["peak_live_buffers_mib"], mb_ref["peak_live_buffers_mib"] - 2.0, f"{kw} did not shrink live VRAM: {mb['peak_live_buffers_mib']} vs {mb_ref['peak_live_buffers_mib']}")

                    # Token-by-token CUDA-Graph decode (crossing pos=4, 131, 259 inside the captured graph!)
                    eq.reset_cache()
                    ld = None
                    for t in ids:
                        ld = eq.decode_step(int(t))
                    assert ld is not None
                    cos_pd = float(np.dot(lp, ld) / (np.linalg.norm(lp) * np.linalg.norm(ld) + 1e-12))
                    cos_ref = float(np.dot(lp, ref_lg) / (np.linalg.norm(lp) * np.linalg.norm(ref_lg) + 1e-12))
                    self.assertGreater(cos_pd, 0.995, f"prefill/decode mismatch {kw}: cos={cos_pd:.6f}")
                    self.assertGreater(cos_ref, min_ref_cos, f"vs bf16 mismatch {kw}: cos={cos_ref:.6f}")

                    # Also verify greedy burst matches decode_step
                    eq.reset_cache()
                    eq.prefill(ids[:-1], return_last_logits=False)
                    burst = eq.decode_greedy_burst(int(ids[-1]), 6)
                    eq.reset_cache()
                    eq.prefill(ids[:-1], return_last_logits=False)
                    cur = int(ids[-1])
                    seq = []
                    for _ in range(6):
                        cur = int(np.argmax(eq.decode_step(cur)))
                        seq.append(cur)
                    self.assertEqual(burst, seq, f"burst mismatch {kw}")
                finally:
                    eq.close()
                    del eq

            # Direct on-GPU retirement kernel reconstruction checks (independent of softmax)
            K_sh = f32_to_bf16(rng.normal(100.0, 0.5, size=(2, 128, 128)).astype(np.float32))
            V_sh = f32_to_bf16(rng.normal(-2.0, 1.5, size=(2, 128, 128)).astype(np.float32))
            K_ref = (K_sh.astype(np.uint32) << 16).view(np.float32)
            d_kt = g.from_numpy(K_sh, np.uint16)
            d_vt = g.from_numpy(V_sh, np.uint16)
            dkd = g.alloc((2, 128, 64), np.uint8, zero=True)
            dkm = g.alloc((2, 1, 128), np.uint32, zero=True)
            dvd = g.alloc((2, 128, 64), np.uint8, zero=True)
            dvm = g.alloc((2, 128, 1), np.uint32, zero=True)
            g.kv_kivi_retire(d_kt, d_vt, dkd, dkm, dvd, dvm, 131, 2, 128, 4, 128, 4, 128, 1)
            kd = dkd.to_numpy()
            km = dkm.to_numpy()
            kq = np.empty((2, 128, 128), np.float32)
            kq[:, :, 0::2] = kd & 0xF
            kq[:, :, 1::2] = kd >> 4
            krec = kq * (km & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32) + (km >> 16).astype(np.uint16).view(np.float16).astype(np.float32)
            self.assertLess(float(np.linalg.norm(K_ref - krec) / np.linalg.norm(K_ref)), 0.001)

            X_lr = np.matmul(rng.normal(0, 1, (2, 128, 12)).astype(np.float32), rng.normal(0, 1, (2, 12, 128)).astype(np.float32))
            X_lr[:, 5, 17] += 40.0
            X_lr[:, 91, 103] -= 35.0
            X_bf = f32_to_bf16(X_lr)
            X_ref = (X_bf.astype(np.uint32) << 16).view(np.float32)
            d_xt = g.from_numpy(X_bf, np.uint16)
            errs = {}
            for r, sp in ((12, 0), (12, 8), (16, 0)):
                bufs = [
                    g.alloc((2, r, 128), np.int8, zero=True), g.alloc((2, r, 128), np.int8, zero=True), g.alloc((2, r), np.float32, zero=True),
                    g.alloc((2, 128), np.uint8, zero=True), g.alloc((2, max(1, sp)), np.uint16, zero=True), g.alloc((2,), np.int8, zero=True),
                    g.alloc((2, r, 128), np.int8, zero=True), g.alloc((2, r, 128), np.int8, zero=True), g.alloc((2, r), np.float32, zero=True),
                    g.alloc((2, 128), np.uint8, zero=True), g.alloc((2, max(1, sp)), np.uint16, zero=True), g.alloc((2,), np.int8, zero=True),
                ]
                g.kv_factored_retire(d_xt, d_vt, bufs, 131, 2, 128, r, sp, 1)
                rec = np.matmul(bufs[0].to_numpy().astype(np.float32).transpose(0, 2, 1), bufs[1].to_numpy().astype(np.float32) * bufs[2].to_numpy().reshape(2, r, 1))
                if sp > 0:
                    cnt, ent, qe = bufs[3].to_numpy(), bufs[4].to_numpy(), bufs[5].to_numpy()
                    for h in range(2):
                        off, qs = 0, 2.0 ** int(qe[h])
                        for t in range(128):
                            c_t = int(cnt[h, t])
                            for j in range(c_t):
                                e = int(ent[h, off + j])
                                rec[h, t, e >> 8] += float(np.uint8(e & 0xFF).view(np.int8)) * qs
                            off += c_t
                        self.assertEqual(off, sp)
                errs[(r, sp)] = (float(np.linalg.norm(X_ref - rec) / np.linalg.norm(X_ref)), float(np.max(np.abs(X_ref - rec))))
                for b in bufs:
                    b.free()
            self.assertLess(errs[(12, 8)][1], errs[(12, 0)][1] * 0.25)
            self.assertLess(errs[(16, 0)][0], 0.02)
            for b in (d_kt, d_vt, dkd, dkm, dvd, dvm, d_xt):
                b.free()


if __name__ == "__main__":
    unittest.main()
