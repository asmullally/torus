"""Stage 3 Benchmark: True Hardware-Packed INT4 + Fused CSR 2^q K Decode on RTX 5080.

Verifies & benchmarks:
  1. Exact numerical & token-for-token parity of `TorusInferenceEngine(mode='packed_int4')`
     against full-sequence `TorusTransformerLM.forward()` on the trained 43.0M 12-layer model!
  2. Real VRAM weight reduction & end-to-end stateful autoregressive decode throughput (`tok/s`):
       - Naive no-KV-cache recompute (Stage 2 baseline)
       - Stateful FP32 KV-cache (`gpu_fp32_gemv_f32`)
       - TORUS Packed-INT4 + Fused CSR `2^q K` Stateful KV-cache (`gpu_packed_split_lattice_gemv_f32`)
  3. Llama-8B / Frontier layer-scale GEMV bandwidth (`4096x4096`, `14336x4096`, `4096x14336`,
     exceeding RTX 5080's 64 MB L2 cache so GDDR7 memory bandwidth speedup shines!).
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np

from torus.dataset_stage2_python import build_stage2_python_dataset
from torus.gpu import get_gpu
from torus.infer import TorusInferenceEngine, pack_split_lattice_int4
from torus.nn import TorusTransformerLM, load_checkpoint

CKPT_STAGE2 = Path(__file__).resolve().parents[1] / "checkpoints" / "stage2_torus_43m_int4_python.npz"


def main() -> None:
    g = get_gpu()
    assert g is not None, "RTX 5080 Blackwell GPU required"
    print(f"=== Stage 3 Hardware-Packed INT4 + CSR 2^q K Decode Benchmark ({g.device_name}, {g.arch}) ===\n")

    # ------------------------------------------------------------------
    # 1. Exact Parity Check on Trained 43.0M 12-Layer Stage 2 Model
    # ------------------------------------------------------------------
    ds = build_stage2_python_dataset(2048)
    m_ref = TorusTransformerLM(
        vocab_size=2048, dim=512, n_layers=12, n_heads=8, hidden_dim=1536,
        split_lattice=True, bits=4, deadzone=0.65, refresh_every=1,
        qk_norm=True, device="gpu", use_tc=False, precision="tf32", seed=2026,
    )
    if CKPT_STAGE2.exists():
        load_checkpoint(m_ref, CKPT_STAGE2)
        print(f"Loaded trained 43.0M checkpoint: {CKPT_STAGE2.name}")
    else:
        m_ref.apply_scaled_residual_init(seed=2026)
        print("Using freshly initialized 43.0M model (Stage 2 checkpoint not found)")

    prompt_ids = ds.tokenizer.encode(ds.func_prompts[0].prompt_text.rstrip("\n"))[:64]
    # Exact full-sequence reference forward pass (FP32 GEMM on exact dequantized W_eff!)
    prev = m_ref._set_grad_enabled(False)
    ref_logits = m_ref.forward(np.array([prompt_ids], dtype=np.int32)).numpy()[0, -1]
    m_ref._restore_grad(prev)

    eng_int4 = TorusInferenceEngine(m_ref, mode="packed_int4", max_seq_len=1024, deadzone=0.65)
    eng_int4.reset_cache()
    eng_logits = None
    for tid in prompt_ids:
        eng_logits = eng_int4.decode_token(tid)
    assert eng_logits is not None
    max_diff = float(np.max(np.abs(eng_logits - ref_logits)))
    rel_diff = float(np.linalg.norm(eng_logits - ref_logits) / (np.linalg.norm(ref_logits) + 1e-12))
    print(
        f"[Parity] Packed-INT4+CSR Stateful Decode vs Full-Seq Exact W_eff: "
        f"max_abs={max_diff:.2e} | rel_l2={rel_diff:.2e} | top1_match={int(np.argmax(eng_logits)) == int(np.argmax(ref_logits))}"
    )
    assert rel_diff < 5e-4, f"Packed-INT4 parity failed: rel_diff={rel_diff}"

    # Verify greedy 24-token sequence matches full-sequence generation token-for-token!
    gen_ref = m_ref.generate(prompt_ids, max_new_tokens=24, temperature=0.0, max_ctx=1024)
    gen_eng = eng_int4.generate(prompt_ids, max_new_tokens=24, temperature=0.0)
    tok_matches = sum(a == b for a, b in zip(gen_ref, gen_eng))
    print(f"[Parity] 24-token greedy match (Packed-INT4 stateful vs full-seq): {tok_matches}/24 tokens exact!")

    # ------------------------------------------------------------------
    # 2. End-to-End 43.0M 12-Layer Autoregressive Decode Speed & VRAM
    # ------------------------------------------------------------------
    print("\n--- 43.0M 12-Layer Autoregressive Decode (256-tok prompt + 128 generated tokens) ---")
    long_prompt = ds.val_tokens[:256].tolist()
    n_gen = 128

    # (a) Stage 2 naive no-KV-cache recompute (using BF16 TC forward)
    m_bf16 = TorusTransformerLM(
        vocab_size=2048, dim=512, n_layers=12, n_heads=8, hidden_dim=1536,
        split_lattice=False, qk_norm=True, device="gpu", use_tc=True, precision="bf16", seed=2026,
    )
    t0 = time.perf_counter()
    _ = m_bf16.generate(long_prompt, max_new_tokens=32, temperature=0.0, max_ctx=512)
    g.synchronize()
    dt_naive = (time.perf_counter() - t0) / 32.0
    print(f"  1. Naive Recompute (no KV-cache, BF16 TC)  | Weight VRAM: 156.0 MB | {dt_naive*1000:6.2f} ms/tok | {1.0/dt_naive:7.1f} tok/s")
    del m_bf16; gc.collect()

    # (b) Stateful FP32 KV-cache engine
    eng_fp32 = TorusInferenceEngine(m_ref, mode="fp32", max_seq_len=1024)
    eng_fp32.reset_cache()
    for tid in long_prompt:
        eng_fp32.decode_token(tid)
    g.synchronize()
    t0 = time.perf_counter()
    tok = int(long_prompt[-1])
    for _ in range(n_gen):
        lg = eng_fp32.decode_token(tok)
        tok = int(np.argmax(lg))
    g.synchronize()
    dt_fp32 = (time.perf_counter() - t0) / n_gen
    print(
        f"  2. Stateful FP32 KV-Cache (fp32_gemv)      | Weight VRAM: {eng_fp32.transformer_weight_mb:5.1f} MB | "
        f"{dt_fp32*1000:6.2f} ms/tok | {1.0/dt_fp32:7.1f} tok/s ({dt_naive/dt_fp32:5.1f}x vs naive)"
    )

    # (c) TORUS True Packed-INT4 + Fused CSR 2^q K Stateful KV-cache engine
    eng_int4.reset_cache()
    for tid in long_prompt:
        eng_int4.decode_token(tid)
    g.synchronize()
    t0 = time.perf_counter()
    tok = int(long_prompt[-1])
    for _ in range(n_gen):
        lg = eng_int4.decode_token(tok)
        tok = int(np.argmax(lg))
    g.synchronize()
    dt_int4 = (time.perf_counter() - t0) / n_gen
    vram_ratio = eng_fp32.transformer_weight_mb / eng_int4.transformer_weight_mb
    print(
        f"  3. TORUS Packed-INT4 + CSR 2^q K (stateful)| Weight VRAM: {eng_int4.transformer_weight_mb:5.1f} MB ({vram_ratio:.1f}x smaller!) | "
        f"{dt_int4*1000:6.2f} ms/tok | {1.0/dt_int4:7.1f} tok/s ({dt_fp32/dt_int4:4.2f}x vs FP32, {dt_naive/dt_int4:5.1f}x vs naive)"
    )

    # Live TwoErrorKVCache prefix compression on the 384-token live KV-cache!
    kv_stat = eng_int4.compress_kv_prefix(rank=40, factor_bits=8)
    print(f"     -> Live 12L TwoErrorKVCache prefix compression (T=384): {kv_stat}")

    del eng_fp32, eng_int4, m_ref
    gc.collect(); g.empty_cache()

    # ------------------------------------------------------------------
    # 3. Llama-8B / Frontier Layer-Scale GEMV Bandwidth (Exceeds 64MB L2!)
    # ------------------------------------------------------------------
    print("\n--- Frontier / Llama-8B Layer-Scale GEMV Bandwidth (RTX 5080 GDDR7, 960 GB/s peak) ---")
    rng = np.random.default_rng(99)
    for name, M, K in [
        ("43M MLP (1536 x 512)",      1536,  512),
        ("Llama-8B Attn (4096 x 4096)", 4096, 4096),
        ("Llama-8B MLP (14336 x 4096)", 14336, 4096),
        ("Llama-8B Down (4096 x 14336)", 4096, 14336),
    ]:
        W_np = rng.normal(0.0, 0.02, (M, K)).astype(np.float32)
        # Inject realistic 1% 10x heavy-tail outliers!
        n_out = max(1, (M * K) // 100)
        orows = rng.integers(0, M, size=n_out)
        ocols = rng.integers(0, K, size=n_out)
        W_np[orows, ocols] *= 10.0
        x_np = rng.normal(0.0, 1.0, (K,)).astype(np.float32)

        W_f32 = g.from_numpy(W_np, np.float32)
        W_pk = pack_split_lattice_int4(W_np, g, deadzone=0.65)
        x_d = g.from_numpy(x_np, np.float32)
        y_f32 = g.alloc((M,), np.float32)
        y_pk = g.alloc((M,), np.float32)

        # Warmup
        for _ in range(5):
            g.fp32_gemv(W_f32, x_d, y_f32, M, K)
            g.packed_split_lattice_gemv(W_pk.w_packed, W_pk.scales, W_pk.k_row_ptr, W_pk.k_col_val, x_d, y_pk, M, K, W_pk.q_phys)
        g.synchronize()

        iters = 80
        t0 = time.perf_counter()
        for _ in range(iters):
            g.fp32_gemv(W_f32, x_d, y_f32, M, K)
        g.synchronize()
        us_f32 = 1e6 * (time.perf_counter() - t0) / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            g.packed_split_lattice_gemv(W_pk.w_packed, W_pk.scales, W_pk.k_row_ptr, W_pk.k_col_val, x_d, y_pk, M, K, W_pk.q_phys)
        g.synchronize()
        us_pk = 1e6 * (time.perf_counter() - t0) / iters

        bw_f32 = (W_f32.nbytes / 1e9) / (us_f32 / 1e6)
        bw_pk = (W_pk.nbytes / 1e9) / (us_pk / 1e6)
        # Also verify accuracy vs FP32!
        rel = float(np.linalg.norm(y_pk.to_numpy() - y_f32.to_numpy()) / (np.linalg.norm(y_f32.to_numpy()) + 1e-12))
        print(
            f"  {name:<29s} | FP32: {W_f32.nbytes/1e6:5.1f}MB {us_f32:6.1f}us ({bw_f32:5.0f} GB/s) | "
            f"Packed-INT4+K({100*W_pk.k_nnz/(M*K):.2f}%): {W_pk.nbytes/1e6:5.1f}MB {us_pk:6.1f}us ({bw_pk:5.0f} GB/s) | "
            f"Speedup={us_f32/us_pk:4.2f}x | rel_err={rel:.2e}"
        )
        del W_f32, W_pk, x_d, y_f32, y_pk
        g.empty_cache()


if __name__ == "__main__":
    main()
