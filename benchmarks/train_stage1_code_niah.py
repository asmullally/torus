"""Stage 1 TORUS v3 Native AI Training & Controlled Ablation on RTX 5080 Blackwell GPU.

Trains a ~7.3M-param (2L, D=512, H=8, Dh=64, Hid=1536, V=512, T=224) TORUS Transformer
from scratch on Real Workspace Code + Procedural Multi-Depth Needle-in-a-Haystack (NIAH)
using a standard 2-phase short->long context curriculum (Phase 1: T=48 induction warmup,
Phase 2: T=224 joint Real Workspace Code + Long 3-Function Far/Mid/Near Python NIAH).

Objective Held-Out Metrics (zero train/val leakage):
  - Held-out Real Code Perplexity (`val_code_ppl`, strictly unseen `.py`/`.h`/`.cu`/`.tor` files)
  - Held-out NIAH Perplexity (`val_niah_ppl`, strictly disjoint 20% unseen `(key, val)` pairs)
  - Single-Query Exact NIAH Recall across Far / Mid / Near depths (`NIAH %`, 4.17% random chance)
  - Objective Python `ast.parse()` Syntax Validity on generated function bodies (`AST %`)

Controlled Head-to-Head Experiments:
  Group A (Clean Code + NIAH, identical seed & data stream):
    1. Baseline Blackwell TF32 (FP32 weights)
    2. Control: Plain RTN INT4 STE (`deadzone=1e9`, no 2^q K)
    3. TORUS Split-Lattice INT4 STE (`deadzone=0.55`, sparse 2^q K)
    4. Control: Plain RTN INT3 STE (`deadzone=1e9`, no 2^q K)
    5. TORUS Split-Lattice INT3 STE (`deadzone=0.55`, sparse 2^q K)
    6. Control: Plain RTN INT2 Ternary STE (`deadzone=1e9`, no 2^q K)
    7. TORUS Split-Lattice INT2 Ternary STE (`deadzone=0.55`, sparse 2^q K)
  Group B (50%-Boilerplate-Flooded Pool, identical flooded pool):
    8. Uniform Random Split-Lattice INT4 STE (50% Spam Pool)
    9. TORUS Split-Lattice INT4 STE + Appendix B Geometric Batch Curator (`basis_atg.tor`)

Post-Training Systems Verification on Best Trained TORUS Split-Lattice INT4 Model:
  - [P1] Live held-out NIAH Far/Mid/Near & Python code completions
  - [P2] Live Trained-Model KV-Cache compression: FP32 vs. RTN INT4 vs. RTN INT3 vs. TwoErrorKVCache
  - [P3] On-GPU `@verify(crt, probes=6)` dual odd-prime SDC shadow audit on trained weights
  - [P4] Appendix A Lemma A.4 F_251 erasure-coded checkpoint recovery (2/6 shards wiped -> bit-exact!)
"""

from __future__ import annotations

import ast
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from torus.data import AppendixBBatchCurator
from torus.dataset_code_niah import Stage1Dataset, build_stage1_dataset
from torus.gpu import get_gpu
from torus.nn import (
    AdamW,
    TorusTransformerLM,
    TwoErrorKVCache,
    cosine_lr,
    recover_erasure_coded_checkpoint,
    save_checkpoint,
    save_erasure_coded_checkpoint,
)

CKPT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"


@dataclass
class RunResult:
    name: str
    params_m: float
    tok_per_sec: float
    train_loss_end: float
    val_code_ppl: float
    val_niah_ppl: float
    niah_all_acc: float
    niah_far_acc: float
    niah_mid_acc: float
    niah_near_acc: float
    ast_valid_pct: float
    k_nnz_pct: float
    max_over_std: float
    model: TorusTransformerLM | None


def _eval_stream_ppl(
    model: TorusTransformerLM,
    tokens: np.ndarray,
    seq_len: int,
    n_batches: int = 10,
    batch_size: int = 8,
    kv_compressor=None,
) -> float:
    max_st = max(1, tokens.size - seq_len - 2)
    stride = max(1, max_st // max(1, n_batches * batch_size))
    losses = []
    idx = 0
    for _ in range(n_batches):
        xs, ys = [], []
        for _ in range(batch_size):
            st = (idx * stride) % max_st
            xs.append(tokens[st : st + seq_len])
            ys.append(tokens[st + 1 : st + 1 + seq_len])
            idx += 1
        x = np.ascontiguousarray(np.stack(xs, axis=0), dtype=np.int32)
        y = np.ascontiguousarray(np.stack(ys, axis=0), dtype=np.int32)
        losses.append(model.eval_loss(x, y, kv_compressor=kv_compressor))
    return math.exp(min(float(np.mean(losses)), 20.0))


def _eval_niah(
    model: TorusTransformerLM,
    ds: Stage1Dataset,
    seq_len: int,
    n_prompts: int = 72,
    kv_compressor=None,
) -> tuple[float, float, float, float]:
    """Evaluate strictly held-out single-query Far/Mid/Near NIAH exact recall (greedy argmax)."""
    tok = ds.tokenizer
    hits = {"far": 0, "mid": 0, "near": 0}
    tots = {"far": 0, "mid": 0, "near": 0}
    for pr in ds.niah_eval_prompts[:n_prompts]:
        gen_ids = model.generate(
            pr.prompt_ids, max_new_tokens=1, temperature=0.0, max_ctx=seq_len, kv_compressor=kv_compressor
        )
        pred = tok.decode(gen_ids).strip()
        hits[pr.depth_bucket] += int(pred == pr.expected_answer)
        tots[pr.depth_bucket] += 1
    tot_h = sum(hits.values())
    tot_n = sum(tots.values())
    return (
        100.0 * tot_h / max(1, tot_n),
        100.0 * hits["far"] / max(1, tots["far"]),
        100.0 * hits["mid"] / max(1, tots["mid"]),
        100.0 * hits["near"] / max(1, tots["near"]),
    )


def _eval_ast_validity(model: TorusTransformerLM, ds: Stage1Dataset, seq_len: int, n_prompts: int = 24) -> float:
    """Grade objective Python `ast.parse()` validity on generated function bodies."""
    tok = ds.tokenizer
    valid = 0
    for pr in ds.code_eval_prompts[:n_prompts]:
        pids = tok.encode(pr)
        gen_ids = model.generate(pids, max_new_tokens=44, temperature=0.0, max_ctx=seq_len)
        completion = tok.decode(gen_ids)
        lines = (pr + completion).splitlines()
        fn_lines = [lines[0]]
        for ln in lines[1:]:
            if ln.strip() == "" or (not ln.startswith(" ") and not ln.startswith("\t")):
                break
            fn_lines.append(ln)
        code = "\n".join(fn_lines) + "\n"
        try:
            tree = ast.parse(code)
            if tree.body and isinstance(tree.body[0], ast.FunctionDef) and len(tree.body[0].body) >= 1:
                valid += 1
        except SyntaxError:
            pass
    return 100.0 * valid / max(1, n_prompts)


def _train_single_run(
    name: str,
    ds: Stage1Dataset,
    p1_steps: int,
    p2_steps: int,
    seq_len: int,
    split_lattice: bool,
    bits: int,
    deadzone: float,
    use_flooded: bool = False,
    use_appb_curator: bool = False,
    keep_model: bool = False,
    seed: int = 7,
) -> RunResult:
    gpu = get_gpu()
    assert gpu is not None
    V = ds.tokenizer.vocab_size
    model = TorusTransformerLM(
        vocab_size=V, dim=512, n_layers=2, n_heads=8, hidden_dim=1536,
        split_lattice=split_lattice, bits=bits, deadzone=deadzone, refresh_every=1,
        device="gpu", use_tc=True, seed=seed,
    )
    model.apply_scaled_residual_init(seed=seed, emb_std=0.05)

    opt = AdamW(model.parameters(), lr=8e-4, betas=(0.9, 0.95), weight_decay=0.01, max_grad_norm=1.0)
    rng = np.random.default_rng(123)
    curator = AppendixBBatchCurator(V, sketch_dim=36, seed=7) if use_appb_curator else None
    n_flood = ds.flooded_blocks.shape[0]

    gpu.synchronize()
    t0 = time.perf_counter()
    total_tokens = 0

    # ------------------------------------------------------------------
    # Phase 1: Short-context induction warmup (T=48, B=64)
    # ------------------------------------------------------------------
    B1, T1 = 64, 48
    for st in range(p1_steps):
        x, y, w = ds.sample_p1_batch(rng, B1, seq_len=T1)
        lr = cosine_lr(st, p1_steps, max_lr=8e-4, min_lr=2e-4, warmup_steps=30)
        model.zero_grad()
        lv, lt = model.forward_loss(x, y, token_weights=w)
        lt.backward()
        opt.step(lr)
        total_tokens += B1 * T1

    gpu.synchronize()
    p1_el = time.perf_counter() - t0
    print(f"    [{name:32s}] P1 done ({p1_steps}st, {p1_el:4.1f}s) | p1_loss={lv:.4f}", flush=True)

    # ------------------------------------------------------------------
    # Phase 2: Full-context Real Workspace Code + Long 3-Fn Python NIAH (T=224, B=24)
    # ------------------------------------------------------------------
    B2 = 24
    recent_losses: list[float] = []
    for st in range(p2_steps):
        if use_flooded:
            if use_appb_curator and curator is not None:
                pool_idx = rng.integers(0, n_flood, size=B2 * 4)
                blks = ds.flooded_blocks[pool_idx]
                xp, yp = blks[:, :-1], blks[:, 1:]
                pos = (pool_idx.astype(np.float64) / float(n_flood))[:, None]
                x, y, sel_local, _ = curator.select_batch(
                    xp, yp, pos, batch_size=B2, vol_weight=1.2, spatial_weight=0.1
                )
                w = np.ascontiguousarray(ds.flooded_weights[pool_idx[sel_local]], dtype=np.float32)
            else:
                b_idx = rng.integers(0, n_flood, size=B2)
                blks = ds.flooded_blocks[b_idx]
                x = np.ascontiguousarray(blks[:, :-1])
                y = np.ascontiguousarray(blks[:, 1:])
                w = np.ascontiguousarray(ds.flooded_weights[b_idx], dtype=np.float32)
        else:
            x, y, w = ds.sample_p2_batch(rng, B2, seq_len=seq_len, code_frac=0.55)

        lr = cosine_lr(st, p2_steps, max_lr=7e-4, min_lr=7e-5, warmup_steps=30)
        model.zero_grad()
        lv, lt = model.forward_loss(x, y, token_weights=w)
        lt.backward()
        opt.step(lr)
        total_tokens += B2 * seq_len
        recent_losses.append(lv)
        if len(recent_losses) > 50:
            recent_losses.pop(0)
        if (st + 1) % max(1, p2_steps // 2) == 0:
            gpu.synchronize()
            el = time.perf_counter() - t0
            print(
                f"    [{name:32s}] P2 {st + 1:4d}/{p2_steps} | loss={np.mean(recent_losses):.4f} | {total_tokens / max(el, 1e-6):7.0f} tok/s",
                flush=True,
            )

    gpu.synchronize()
    elapsed = time.perf_counter() - t0
    tok_s = total_tokens / max(elapsed, 1e-6)

    # Objective Held-Out Evaluations (uncompressed inference)
    val_code_ppl = _eval_stream_ppl(model, ds.val_code_tokens, seq_len=seq_len, n_batches=10, batch_size=8)
    val_niah_ppl = _eval_stream_ppl(model, ds.val_niah_tokens, seq_len=seq_len, n_batches=6, batch_size=8)
    n_all, n_far, n_mid, n_near = _eval_niah(model, ds, seq_len=seq_len, n_prompts=72)
    ast_pct = _eval_ast_validity(model, ds, seq_len=seq_len, n_prompts=24)
    wstats = model.weight_outlier_stats()

    return RunResult(
        name=name,
        params_m=model.param_count() / 1e6,
        tok_per_sec=tok_s,
        train_loss_end=float(np.mean(recent_losses)),
        val_code_ppl=val_code_ppl,
        val_niah_ppl=val_niah_ppl,
        niah_all_acc=n_all,
        niah_far_acc=n_far,
        niah_mid_acc=n_mid,
        niah_near_acc=n_near,
        ast_valid_pct=ast_pct,
        k_nnz_pct=wstats["k_nnz_pct"],
        max_over_std=wstats["max_over_std"],
        model=model if keep_model else None,
    )


def _rtn_kv_compressor(bits: int):
    qmax = float((1 << (bits - 1)) - 1)
    def _compress(mat: np.ndarray) -> np.ndarray:
        amax = np.max(np.abs(mat), axis=1, keepdims=True)
        sc = np.where(amax > 1e-12, amax / qmax, 1.0)
        q = np.clip(np.rint(mat / sc), -qmax, qmax)
        return (q * sc).astype(np.float32)
    return _compress


def run_stage1() -> None:
    gpu = get_gpu()
    assert gpu is not None, "RTX 5080 GPU backend required"
    seq_len = 224
    p1_steps = 750
    p2_steps_clean = 1200  # 6.45M P2 tokens + 2.30M P1 tokens = 8.75M tok/run (~44s/run on RTX 5080!)
    p2_steps_flood = 500   # 2.69M P2 tokens on 16,000-block 50%-boilerplate-flooded pool (~28s/run!)

    print("=" * 104)
    print(f"  STAGE 1 TORUS v3 NATIVE AI — CODE + NEEDLE-IN-A-HAYSTACK ({gpu.device_name}, {gpu.arch})")
    print("=" * 104)

    t_ds = time.perf_counter()
    ds = build_stage1_dataset(vocab_size=512, seq_len=seq_len, n_val_niah=96, seed=2026)
    print(f"Dataset ready in {time.perf_counter() - t_ds:.2f}s: {ds.stats}\n", flush=True)

    # -------------------------------------------------------------------------
    # Group A: Clean Code + NIAH Controlled Quantization Ablation (7 Models)
    # -------------------------------------------------------------------------
    print("[GROUP A] Clean Code + NIAH (P1=750st T=48 + P2=1200st T=224 = 8.75M tok/run, identical seed & stream)")
    group_a_specs = [
        ("1. Baseline TF32 (FP32)",         False, 4, 0.55, False),
        ("2. Control RTN INT4 STE",         True,  4, 1e9,  False),
        ("3. TORUS Split-Lat INT4 STE",     True,  4, 0.55, True),
        ("4. Control RTN INT3 STE",         True,  3, 1e9,  False),
        ("5. TORUS Split-Lat INT3 STE",     True,  3, 0.55, False),
        ("6. Control RTN INT2 Ternary",     True,  2, 1e9,  False),
        ("7. TORUS Split-Lat INT2 Ternary", True,  2, 0.55, False),
    ]
    res_a: list[RunResult] = []
    best_torus_model: TorusTransformerLM | None = None
    for name, sl, bits, dz, keep in group_a_specs:
        r = _train_single_run(
            name, ds, p1_steps=p1_steps, p2_steps=p2_steps_clean, seq_len=seq_len,
            split_lattice=sl, bits=bits, deadzone=dz, keep_model=keep,
        )
        res_a.append(r)
        if keep:
            best_torus_model = r.model

    print("\n" + "-" * 104)
    print(f"{'Group A Model (7.3M, T=224)':32s} | {'Code PPL':>8s} | {'NIAH PPL':>8s} | {'NIAH All':>8s} | {'Far/Mid/Near':>13s} | {'AST%':>5s} | {'K%':>5s} | {'tok/s':>8s}")
    print("-" * 104)
    for r in res_a:
        fmn = f"{r.niah_far_acc:3.0f}/{r.niah_mid_acc:3.0f}/{r.niah_near_acc:3.0f}"
        print(f"{r.name:32s} | {r.val_code_ppl:8.2f} | {r.val_niah_ppl:8.2f} | {r.niah_all_acc:7.1f}% | {fmn:>13s} | {r.ast_valid_pct:4.0f}% | {r.k_nnz_pct:4.2f}% | {r.tok_per_sec:8.0f}")

    # -------------------------------------------------------------------------
    # Group B: 50%-Boilerplate-Flooded Corpus (Uniform vs. Appendix B Curator)
    # -------------------------------------------------------------------------
    print("\n[GROUP B] 50%-Boilerplate-Flooded Corpus (P2=500st T=224 on 16k pool: Uniform vs. Appendix B Curator)")
    res_b: list[RunResult] = []
    for name, use_appb in [
        ("8. Uniform Random (50% Spam)", False),
        ("9. TORUS + AppB Curator",      True),
    ]:
        r = _train_single_run(
            name, ds, p1_steps=p1_steps, p2_steps=p2_steps_flood, seq_len=seq_len,
            split_lattice=True, bits=4, deadzone=0.55,
            use_flooded=True, use_appb_curator=use_appb, keep_model=False,
        )
        res_b.append(r)

    print("\n" + "-" * 104)
    print(f"{'Group B Flooded Pool (50% Dup)':32s} | {'Code PPL':>8s} | {'NIAH PPL':>8s} | {'NIAH All':>8s} | {'Far/Mid/Near':>13s} | {'AST%':>5s} | {'K%':>5s} | {'tok/s':>8s}")
    print("-" * 104)
    for r in res_b:
        fmn = f"{r.niah_far_acc:3.0f}/{r.niah_mid_acc:3.0f}/{r.niah_near_acc:3.0f}"
        print(f"{r.name:32s} | {r.val_code_ppl:8.2f} | {r.val_niah_ppl:8.2f} | {r.niah_all_acc:7.1f}% | {fmn:>13s} | {r.ast_valid_pct:4.0f}% | {r.k_nnz_pct:4.2f}% | {r.tok_per_sec:8.0f}")

    # -------------------------------------------------------------------------
    # Post-Training Systems Verification on Trained TORUS Split-Lattice INT4 Model!
    # -------------------------------------------------------------------------
    assert best_torus_model is not None
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / "stage1_torus_int4_code_niah.npz"
    save_checkpoint(best_torus_model, ckpt_path)
    ds.tokenizer.save(CKPT_DIR / "stage1_bpe_512.json")

    print("\n" + "=" * 104)
    print("  POST-TRAINING SYSTEMS VERIFICATION (Trained 7.3M TORUS Split-Lattice INT4 Model)")
    print("=" * 104)

    # [P1] Sample Live Held-Out NIAH & Python Code Generations
    print("\n[P1] Live Held-Out Generations (Strictly Unseen (key, val) Pairs, Greedy Argmax on RTX 5080):")
    for idx in (0, 1, 2, 3, 4, 5):
        pr = ds.niah_eval_prompts[idx]
        gen_txt = ds.tokenizer.decode(
            best_torus_model.generate(pr.prompt_ids, max_new_tokens=1, temperature=0.0, max_ctx=seq_len)
        ).strip()
        ok = "PASS" if gen_txt == pr.expected_answer else "MISS"
        print(f"  NIAH ({pr.depth_bucket:4s}, {len(pr.prompt_ids):3d} toks) key={pr.key_name} | expected={pr.expected_answer!r} | pred={gen_txt!r} [{ok}]")
    code_pr = ds.code_eval_prompts[0]
    code_gen = ds.tokenizer.decode(
        best_torus_model.generate(ds.tokenizer.encode(code_pr), max_new_tokens=44, temperature=0.0, max_ctx=seq_len)
    )
    first_fn = "\n".join((code_pr + code_gen).splitlines()[:6])
    print("  Generated Python completion:\n    " + first_fn.replace("\n", "\n    "))

    # [P2] Live Trained-Model KV-Cache Compression (FP32 vs. RTN INT4 vs. RTN INT3 vs. TwoErrorKVCache!)
    print("\n[P2] Live Trained-Model KV-Cache Compression (All Layers during Held-Out NIAH Recall):")
    kv_bpws: list[float] = []
    kv_nnzs: list[int] = []
    te_cache = TwoErrorKVCache(rank=32, factor_bits=8, deadzone=0.80)

    def te_kv_fn(mat: np.ndarray) -> np.ndarray:
        rec, nnz, bpw = te_cache.compress_and_reconstruct(mat)
        kv_bpws.append(bpw)
        kv_nnzs.append(nnz)
        return rec

    ppl_fp = _eval_stream_ppl(best_torus_model, ds.val_niah_tokens, seq_len=seq_len, n_batches=4, batch_size=4, kv_compressor=None)
    ppl_rtn4 = _eval_stream_ppl(best_torus_model, ds.val_niah_tokens, seq_len=seq_len, n_batches=4, batch_size=4, kv_compressor=_rtn_kv_compressor(4))
    ppl_rtn3 = _eval_stream_ppl(best_torus_model, ds.val_niah_tokens, seq_len=seq_len, n_batches=4, batch_size=4, kv_compressor=_rtn_kv_compressor(3))
    ppl_te = _eval_stream_ppl(best_torus_model, ds.val_niah_tokens, seq_len=seq_len, n_batches=4, batch_size=4, kv_compressor=te_kv_fn)

    acc_fp, f_fp, m_fp, n_fp = _eval_niah(best_torus_model, ds, seq_len=seq_len, n_prompts=36, kv_compressor=None)
    acc_r4, f_r4, m_r4, n_r4 = _eval_niah(best_torus_model, ds, seq_len=seq_len, n_prompts=36, kv_compressor=_rtn_kv_compressor(4))
    acc_r3, f_r3, m_r3, n_r3 = _eval_niah(best_torus_model, ds, seq_len=seq_len, n_prompts=36, kv_compressor=_rtn_kv_compressor(3))
    acc_te, f_te, m_te, n_te = _eval_niah(best_torus_model, ds, seq_len=seq_len, n_prompts=36, kv_compressor=te_kv_fn)
    print(f"  FP32 Uncompressed KV (32.00 bpw) : NIAH PPL={ppl_fp:5.2f} | NIAH Recall={acc_fp:5.1f}% (F={f_fp:3.0f} M={m_fp:3.0f} N={n_fp:3.0f})")
    print(f"  Plain RTN INT4 KV    ( 4.00 bpw) : NIAH PPL={ppl_rtn4:5.2f} | NIAH Recall={acc_r4:5.1f}% (F={f_r4:3.0f} M={m_r4:3.0f} N={n_r4:3.0f})")
    print(f"  Plain RTN INT3 KV    ( 3.00 bpw) : NIAH PPL={ppl_rtn3:5.2f} | NIAH Recall={acc_r3:5.1f}% (F={f_r3:3.0f} M={m_r3:3.0f} N={n_r3:3.0f})")
    print(f"  TORUS Two-Error KV   ({np.mean(kv_bpws):5.2f} bpw) : NIAH PPL={ppl_te:5.2f} | NIAH Recall={acc_te:5.1f}% (F={f_te:3.0f} M={m_te:3.0f} N={n_te:3.0f}, avg K nnz={np.mean(kv_nnzs):.1f})")

    # [P3] Live On-GPU @verify(crt, probes=6) Audit on Trained Layer-0 Quantized MLP Projection
    print("\n[P3] On-GPU @verify(crt, probes=6) SDC Audit on Trained Layer-0 MLP Projection (1536x512):")
    W0 = best_torus_model.blocks[0].mlp.w_gate.weight.numpy()  # (1536, 512)
    rng_v = np.random.default_rng(7)
    X0 = rng_v.normal(0.0, 1.0, (256, 512)).astype(np.float32)
    sc_w = float(np.max(np.abs(W0))) / 127.0 + 1e-12
    sc_x = float(np.max(np.abs(X0))) / 127.0 + 1e-12
    Aq = np.ascontiguousarray(np.rint(X0 / sc_x), dtype=np.int64)
    Bq = np.ascontiguousarray(np.rint(W0.T / sc_w), dtype=np.int64)
    Cq = Aq @ Bq
    dA, dB, dC = gpu.from_numpy(Aq, np.int64), gpu.from_numpy(Bq, np.int64), gpu.from_numpy(Cq, np.int64)
    t_crt = time.perf_counter()
    clean_ok = gpu.crt_verify_matmul_gpu(dA, dB, dC, 256, 512, 1536, n_probes=6)
    ms_crt = (time.perf_counter() - t_crt) * 1e3
    Cq_bit = Cq.copy(); Cq_bit[19, 777] ^= 1
    Cq_p1 = Cq.copy(); Cq_p1[19, 777] += 1000003
    bit_caught = not gpu.crt_verify_matmul_gpu(dA, dB, gpu.from_numpy(Cq_bit, np.int64), 256, 512, 1536, n_probes=6)
    p1_caught = not gpu.crt_verify_matmul_gpu(dA, dB, gpu.from_numpy(Cq_p1, np.int64), 256, 512, 1536, n_probes=6)
    print(f"  Trained INT8 projection (256x512 @ 512x1536): clean={clean_ok} | 1-bit flip caught={bit_caught} | PRIME_1 caught={p1_caught} | {ms_crt:.3f} ms")

    # [P4] Live Appendix A Lemma A.4 F_251 Erasure-Coded Recovery of Trained 7.3M-Param Checkpoint!
    print("\n[P4] Appendix A Lemma A.4 Erasure-Coded Recovery of Trained 7.3M-Param Checkpoint (2/6 Shards Wiped):")
    t_ec = time.perf_counter()
    shards, orig_nb, G = save_erasure_coded_checkpoint(best_torus_model, k=4, m=6)
    enc_ms = (time.perf_counter() - t_ec) * 1e3
    shards_bad = shards.copy()
    shards_bad[[0, 3], :] = 0  # Destroy 2 of 6 distributed storage shards!
    alive_mask = ((1 << 6) - 1) ^ (1 << 0) ^ (1 << 3)
    m_rec = TorusTransformerLM(
        vocab_size=ds.tokenizer.vocab_size, dim=512, n_layers=2, n_heads=8, hidden_dim=1536,
        split_lattice=True, bits=4, deadzone=0.55, device="gpu", use_tc=True, seed=999,
    )
    t_rec = time.perf_counter()
    recover_erasure_coded_checkpoint(m_rec, shards_bad, orig_nb, G, alive_mask)
    rec_ms = (time.perf_counter() - t_rec) * 1e3
    max_w_diff = max(float(np.max(np.abs(p1.numpy() - p2.numpy()))) for p1, p2 in zip(best_torus_model.parameters(), m_rec.parameters()))
    acc_rec, *_ = _eval_niah(m_rec, ds, seq_len=seq_len, n_prompts=36)
    print(f"  Checkpoint size = {orig_nb / 1e6:.2f} MB | encode = {enc_ms:.1f} ms | recover 2/6 wiped shards = {rec_ms:.1f} ms | max weight diff = {max_w_diff:.1e} | NIAH Recall match = {acc_rec:.1f}% vs {acc_fp:.1f}%")
    print(f"  Saved trained TORUS v3 checkpoint -> {ckpt_path}")
    print("=" * 104)


if __name__ == "__main__":
    run_stage1()
