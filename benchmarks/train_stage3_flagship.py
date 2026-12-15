"""Stage 3 Flagship: 49M-Token Long-Context (T=1024) 43.0M 12-Layer TORUS-Code LLM + Packed-INT4 Decode.

Trains a deeply-trained long-context (`T=1024`) 43.0M 12-layer TORUS Split-Lattice INT4 model
on our 34.75 MB (12.26M-token) real CPython stdlib + libraries + workspace Python corpus for
6,000 steps (49.15M tokens, ~4.0 epochs) powered by Blackwell BF16 Tensor Core GEMMs + Blackwell
BF16 Tensor Core FlashAttention-2 (~65K tok/s -> ~12.6 min on RTX 5080!).

Tracks held-out `T=1024` Val PPL and deep 12-layer weight outlier dynamics every 1,000 steps,
automatically saving the best-Val-PPL checkpoint (`stage3_torus_43m_t1024_int4_python.npz`),
then executes full Stage 3 end-to-end systems verification:
  [S1] True Packed-INT4 + Fused CSR `2^q K` Stateful GPU Decode Engine (parity, 7.1x VRAM, tok/s)
  [S2] Live `T=1024` 12-Layer `TwoErrorKVCache` Compression on Held-Out Python PPL (20x-55x!)
  [S3] Objective 60-Function Strictly Held-Out Stdlib `ast.parse()` Codegen (greedy & rep_penalty)
  [S4] Live Streaming Generation under In-Place `TwoErrorKVCache` Compressed Prefix
  [S5] On-GPU `@verify(crt)` SDC Audit + Appendix A F_251 2/6-Shard Erasure Recovery (`0.0` diff)
"""

from __future__ import annotations

import ast
import gc
import json
import math
import time
from pathlib import Path

import numpy as np

from torus.data import ByteBPETokenizer, ShardedTokenLoader
from torus.dataset_stage2_python import RealFuncPrompt, build_stage2_python_dataset
from torus.gpu import get_gpu
from torus.infer import TorusInferenceEngine
from torus.nn import (
    AdamW,
    TorusTransformerLM,
    TwoErrorKVCache,
    load_checkpoint,
    recover_erasure_coded_checkpoint,
    save_checkpoint,
    save_erasure_coded_checkpoint,
    wsd_lr,
)

CKPT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

DIM = 512
N_LAYERS = 12
N_HEADS = 8
HIDDEN_DIM = 1536
VOCAB_SIZE = 2048
SEQ_LEN = 1024
BATCH_SIZE = 8
TOK_PER_STEP = BATCH_SIZE * SEQ_LEN  # 8,192 tok/step
DEADZONE = 0.65


def _build_val_windows(val_tokens: np.ndarray, seq_len: int = SEQ_LEN, batch_size: int = BATCH_SIZE, n_batches: int = 4):
    """32 evenly-spaced strictly held-out `T=1024` validation windows (32,768 unseen tokens)."""
    tot = n_batches * batch_size
    max_s = val_tokens.size - seq_len - 1
    starts = np.linspace(0, max_s, tot, dtype=np.int64)
    off = np.arange(seq_len, dtype=np.int64)[None, :]
    xa = np.ascontiguousarray(val_tokens[starts[:, None] + off], dtype=np.int32)
    ya = np.ascontiguousarray(val_tokens[starts[:, None] + off + 1], dtype=np.int32)
    return [(xa[i * batch_size : (i + 1) * batch_size], ya[i * batch_size : (i + 1) * batch_size]) for i in range(n_batches)]


def eval_val_ppl(model: TorusTransformerLM, val_batches, kv_compressor=None) -> float:
    return math.exp(min(20.0, float(np.mean([model.eval_loss(xv, yv, kv_compressor=kv_compressor) for xv, yv in val_batches]))))


def _extract_func_source(header_line: str, gen_text: str, hit_limit: bool) -> str:
    raw_lines = gen_text.splitlines()
    if hit_limit and gen_text and not gen_text.endswith("\n") and len(raw_lines) >= 2:
        raw_lines = raw_lines[:-1]
    body_lines: list[str] = []
    seen_indented = False
    for ln in raw_lines:
        if not ln.strip():
            body_lines.append(ln)
            continue
        if ln[0] in (" ", "\t"):
            seen_indented = True
            body_lines.append(ln)
        else:
            if seen_indented:
                break
            body_lines.append(ln)
            break
    return header_line + "\n" + "\n".join(body_lines) + "\n"


def eval_ast_with_engine(
    engine: TorusInferenceEngine,
    tok: ByteBPETokenizer,
    prompts: list[RealFuncPrompt],
    max_new_tokens: int = 128,
    rep_penalty: float = 1.0,
    compress_prefix_rank: int | None = None,
) -> tuple[float, float, list[tuple[RealFuncPrompt, str, bool, bool]]]:
    n_ok = 0
    n_nt = 0
    samples: list[tuple[RealFuncPrompt, str, bool, bool]] = []

    for p in prompts:
        pids = tok.encode(p.prompt_text.rstrip("\n"))
        clean_stop = [False]

        def _stop(ids: list[int], _cs=clean_stop) -> bool:
            if len(ids) < 12 or (len(ids) % 4 != 0):
                return False
            txt = tok.decode(ids).lstrip("\n")
            lines = txt.splitlines()
            seen_ind = False
            for ln in lines[:-1]:
                if not ln.strip():
                    continue
                if ln[0] in (" ", "\t"):
                    seen_ind = True
                elif seen_ind:
                    _cs[0] = True
                    return True
            return False

        new_ids = engine.generate(
            pids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            rep_penalty=rep_penalty,
            compress_prefix_rank=compress_prefix_rank,
            stop_fn=_stop,
        )
        raw = tok.decode(new_ids)
        if raw.startswith("\n"):
            raw = raw[1:]
        src = _extract_func_source(p.header_line, raw, hit_limit=not clean_stop[0])

        ok = False
        nt = False
        try:
            tree = ast.parse(src)
            if len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef) and len(tree.body[0].body) >= 1:
                ok = True
                for stmt in tree.body[0].body:
                    if isinstance(stmt, ast.Pass):
                        continue
                    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                        continue
                    nt = True
                    break
        except SyntaxError:
            pass
        if ok:
            n_ok += 1
        if nt:
            n_nt += 1
        samples.append((p, src, ok, nt))
    n = max(1, len(prompts))
    return 100.0 * n_ok / n, 100.0 * n_nt / n, samples


def _make_rtn_kv(bits: int):
    qmax = float((1 << (bits - 1)) - 1)

    def _fn(kv_txd: np.ndarray) -> np.ndarray:
        arr = kv_txd.astype(np.float32, copy=False)
        mx = np.max(np.abs(arr), axis=1, keepdims=True)
        sc = np.where(mx > 1e-12, mx / qmax, 1.0)
        return (np.clip(np.rint(arr / sc), -qmax, qmax) * sc).astype(np.float32)

    return _fn


def make_flagship_model() -> TorusTransformerLM:
    m = TorusTransformerLM(
        vocab_size=VOCAB_SIZE,
        dim=DIM,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        hidden_dim=HIDDEN_DIM,
        split_lattice=True,
        bits=4,
        deadzone=DEADZONE,
        refresh_every=1,
        qk_norm=True,
        device="gpu",
        use_tc=True,
        precision="bf16",
        seed=2026,
    )
    m.apply_scaled_residual_init(seed=2026, emb_std=0.05)
    return m


def main() -> None:
    t_all = time.perf_counter()
    g = get_gpu()
    assert g is not None, "RTX 5080 Blackwell GPU required"
    ds = build_stage2_python_dataset(vocab_size=VOCAB_SIZE)
    val_batches = _build_val_windows(ds.val_tokens, seq_len=SEQ_LEN, batch_size=BATCH_SIZE, n_batches=4)

    total_steps = 6000  # 6,000 x 8,192 = 49.15M real Python tokens (~4.0 epochs)!
    print("========================================================================================", flush=True)
    print(f"STAGE 3 FLAGSHIP: 43.0M 12L T=1024 TORUS-CODE INT4 ({total_steps*TOK_PER_STEP/1e6:.2f}M TOK, {g.device_name})", flush=True)
    print("========================================================================================", flush=True)

    loader = ShardedTokenLoader(ds.train_tokens, seq_len=SEQ_LEN, batch_size=BATCH_SIZE, seed=2026)
    model = make_flagship_model()
    opt = AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.08, max_grad_norm=1.0)

    best_ckpt = CKPT_DIR / "stage3_torus_43m_t1024_int4_python.npz"
    best_ppl = 1e9
    best_step = 0
    trajectory: list[dict[str, float | int]] = []

    g.synchronize()
    t0 = time.perf_counter()
    for step in range(total_steps):
        x, y = loader.next_batch()
        lr = wsd_lr(step, total_steps, max_lr=6e-4, min_lr=2e-5, warmup_steps=120, decay_frac=0.25)
        model.zero_grad()
        lv, lt = model.forward_loss(x, y)
        lt.backward()
        gn = opt.step(lr)

        if step == 0 or (step + 1) % 500 == 0:
            g.synchronize()
            elapsed = time.perf_counter() - t0
            tok_s = ((step + 1) * TOK_PER_STEP) / max(1e-6, elapsed)
            print(
                f"  step {step+1:4d}/{total_steps} ({(step+1)*TOK_PER_STEP/1e6:5.2f}M tok) | "
                f"loss={lv:.3f} | gn={gn:.2f} | lr={lr:.1e} | {tok_s:6.0f} tok/s",
                flush=True,
            )

        if (step + 1) % 1000 == 0:
            vppl = eval_val_ppl(model, val_batches)
            st = model.weight_outlier_stats()
            rec = {
                "step": step + 1,
                "tokens_m": round((step + 1) * TOK_PER_STEP / 1e6, 2),
                "train_loss": round(lv, 4),
                "val_ppl_t1024": round(vppl, 3),
                "max_over_std": round(st["max_over_std"], 2),
                "mean_kurtosis": round(st["mean_kurtosis"], 3),
                "k_nnz_pct": round(st["k_nnz_pct"], 2),
            }
            trajectory.append(rec)
            marker = ""
            if vppl < best_ppl:
                best_ppl = vppl
                best_step = step + 1
                save_checkpoint(model, best_ckpt)
                marker = "  <-- NEW BEST SAVED!"
            print(
                f"    [EVAL @ {(step+1)*TOK_PER_STEP/1e6:5.2f}M tok] T=1024 Val PPL={vppl:6.3f} | "
                f"max/std={st['max_over_std']:5.2f} | kurt={st['mean_kurtosis']:5.3f} | K={st['k_nnz_pct']:4.2f}%{marker}",
                flush=True,
            )

    g.synchronize()
    train_sec = time.perf_counter() - t0
    train_tok_s = (total_steps * TOK_PER_STEP) / train_sec
    del opt
    gc.collect()
    g.empty_cache()

    # Load the best-Val-PPL checkpoint for all downstream systems evaluations!
    load_checkpoint(model, best_ckpt)
    ckpt_mb = best_ckpt.stat().st_size / 1e6
    st_best = model.weight_outlier_stats()
    print(
        f"\n[FLAGSHIP LOADED] {best_ckpt.name} ({ckpt_mb:.2f} MB, best @ step {best_step} = "
        f"{best_step*TOK_PER_STEP/1e6:.2f}M tok) | Val PPL(T=1024)={best_ppl:.3f} | "
        f"max/std={st_best['max_over_std']:.2f} | kurt={st_best['mean_kurtosis']:.3f} | "
        f"K={st_best['k_nnz_pct']:.2f}% | avg_train={train_tok_s:.0f} tok/s ({train_sec/60:.2f} min)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # [S1] Hardware-Packed INT4 + CSR 2^q K Stateful Decode Engine
    # ------------------------------------------------------------------
    print("\n--- [S1] True Hardware-Packed INT4 + Fused CSR 2^q K Stateful Decode (T=1024) ---", flush=True)
    eng_fp32 = TorusInferenceEngine(model, mode="fp32", max_seq_len=1024)
    eng_int4 = TorusInferenceEngine(model, mode="packed_int4", max_seq_len=1024, deadzone=DEADZONE)
    vram_ratio = eng_fp32.transformer_weight_mb / eng_int4.transformer_weight_mb

    # Benchmark decode at long context: 768-tok prompt + 128 generated tokens!
    p768 = ds.val_tokens[:768].tolist()
    for name_e, eng in [("FP32 Stateful KV-Cache", eng_fp32), ("TORUS Packed-INT4 + CSR 2^q K", eng_int4)]:
        eng.reset_cache()
        for tid in p768:
            eng.decode_token(tid)
        g.synchronize()
        td0 = time.perf_counter()
        tok_id = int(p768[-1])
        for _ in range(128):
            lg = eng.decode_token(tok_id)
            tok_id = int(np.argmax(lg))
        g.synchronize()
        dt_tok = (time.perf_counter() - td0) / 128.0
        print(
            f"  {name_e:<32s} | Weight VRAM={eng.transformer_weight_mb:5.1f} MB | "
            f"{dt_tok*1000:5.2f} ms/tok | {1.0/dt_tok:7.1f} tok/s (at ctx 768->896)",
            flush=True,
        )
        if eng is eng_fp32:
            fp32_tps = 1.0 / dt_tok
        else:
            int4_tps = 1.0 / dt_tok
    print(f"  => Real Transformer Weight VRAM Compression: {eng_fp32.transformer_weight_mb:.1f} MB -> {eng_int4.transformer_weight_mb:.1f} MB ({vram_ratio:.2f}x smaller!)", flush=True)
    del eng_fp32
    gc.collect()

    # ------------------------------------------------------------------
    # [S2] Live T=1024 Long-Context 12-Layer KV-Cache Compression
    # ------------------------------------------------------------------
    print("\n--- [S2] Live T=1024 Long-Context 12-Layer KV-Cache Compression on Held-Out Python PPL ---", flush=True)
    kv_x, kv_y = val_batches[0][0][:4], val_batches[0][1][:4]  # 4 x 1024 = 4,096 unseen tokens x 24 K/V matrices = 96 live 1024x512 KV matrices!
    kv_results = []
    ppl_fp32_kv = math.exp(min(20.0, model.eval_loss(kv_x, kv_y, kv_compressor=None)))
    print(f"  FP32 Uncompressed KV-Cache       | 32.00 bpw ( 1.0x) | K_nnz=  0.0 | Val PPL={ppl_fp32_kv:6.3f}", flush=True)
    kv_results.append({"name": "FP32 Uncompressed", "bpw": 32.0, "comp_x": 1.0, "k_nnz": 0.0, "ppl": round(ppl_fp32_kv, 3)})

    for b_rtn in (4, 3, 2):
        ppl_r = math.exp(min(20.0, model.eval_loss(kv_x, kv_y, kv_compressor=_make_rtn_kv(b_rtn))))
        print(
            f"  Control RTN INT{b_rtn} KV-Cache        | {b_rtn:5.2f} bpw ({32.0/b_rtn:4.1f}x) | "
            f"K_nnz=  0.0 | Val PPL={ppl_r:6.3f} (delta={ppl_r - ppl_fp32_kv:+.3f})",
            flush=True,
        )
        kv_results.append({"name": f"Control RTN INT{b_rtn}", "bpw": float(b_rtn), "comp_x": round(32.0 / b_rtn, 2), "k_nnz": 0.0, "ppl": round(ppl_r, 3)})

    for r_kv in (24, 40, 64):
        kvc = TwoErrorKVCache(rank=r_kv, factor_bits=8, deadzone=0.85)
        nnzs, bpws = [], []

        def _tkv(mat, _kvc=kvc, _nnzs=nnzs, _bpws=bpws):
            rec, nnz, bpw = _kvc.compress_and_reconstruct(mat)
            _nnzs.append(nnz)
            _bpws.append(bpw)
            return rec

        ppl_t = math.exp(min(20.0, model.eval_loss(kv_x, kv_y, kv_compressor=_tkv)))
        ab, an = float(np.mean(bpws)), float(np.mean(nnzs))
        print(
            f"  TORUS TwoErrorKVCache (r={r_kv:2d},b=8) | {ab:5.2f} bpw ({32.0/ab:4.1f}x) | "
            f"K_nnz={an:5.1f} | Val PPL={ppl_t:6.3f} (delta={ppl_t - ppl_fp32_kv:+.3f})",
            flush=True,
        )
        kv_results.append({
            "name": f"TORUS TwoErrorKVCache (r={r_kv})", "bpw": round(ab, 2),
            "comp_x": round(32.0 / ab, 2), "k_nnz": round(an, 1), "ppl": round(ppl_t, 3),
        })

    # ------------------------------------------------------------------
    # [S3] & [S4] 60-Function Strictly Held-Out Stdlib AST Audit (Packed-INT4!)
    # ------------------------------------------------------------------
    print("\n--- [S3] Objective 60-Function Held-Out Stdlib `ast.parse()` Audit (Packed-INT4 Engine) ---", flush=True)
    ast_g, nt_g, samples_g = eval_ast_with_engine(eng_int4, ds.tokenizer, ds.func_prompts, max_new_tokens=128, rep_penalty=1.0)
    print(f"  Pure Greedy (rep=1.00)            | AST={ast_g:5.1f}% ({int(round(ast_g*0.6))}/60) | Non-Trivial={nt_g:5.1f}% ({int(round(nt_g*0.6))}/60)", flush=True)

    ast_rp, nt_rp, samples_rp = eval_ast_with_engine(eng_int4, ds.tokenizer, ds.func_prompts, max_new_tokens=128, rep_penalty=1.18)
    print(f"  Deterministic Rep-Penalty (1.18)  | AST={ast_rp:5.1f}% ({int(round(ast_rp*0.6))}/60) | Non-Trivial={nt_rp:5.1f}% ({int(round(nt_rp*0.6))}/60)", flush=True)

    print("\n--- [S4] Live Streaming Generation under In-Place TwoErrorKVCache (r=48) ---", flush=True)
    ast_kv, nt_kv, _ = eval_ast_with_engine(
        eng_int4, ds.tokenizer, ds.func_prompts, max_new_tokens=128, rep_penalty=1.18, compress_prefix_rank=48
    )
    print(f"  Packed-INT4 + Live TwoErrorKV(r48)| AST={ast_kv:5.1f}% ({int(round(ast_kv*0.6))}/60) | Non-Trivial={nt_kv:5.1f}% ({int(round(nt_kv*0.6))}/60)", flush=True)

    # Print 5 diverse, rich multi-line generated stdlib functions from rep_penalty=1.18!
    seen_mods: set[str] = set()
    shown: list[dict[str, str | bool]] = []
    valid_rp = [(p, src) for p, src, ok, nt in samples_rp if ok and nt]
    for p, src in sorted(valid_rp, key=lambda x: -len([l for l in x[1].splitlines() if l.strip()])):
        if p.module_name in seen_mods:
            continue
        lines = [l for l in src.splitlines() if l.strip()]
        if len(lines) < 3:
            continue
        seen_mods.add(p.module_name)
        shown.append({"module": p.module_name, "func": p.func_name, "ast_ok": True, "source": src.strip()})
        print(f"\n  [Live Sample {len(shown)} | {p.module_name} :: {p.func_name} | ast.parse=PASS]")
        for ln in src.strip().splitlines()[:18]:
            print("    " + ln)
        if len(shown) >= 5:
            break

    del eng_int4
    gc.collect()

    # ------------------------------------------------------------------
    # [S5] On-GPU @verify(crt) SDC Audit + Appendix A F_251 Erasure Recovery
    # ------------------------------------------------------------------
    print("\n--- [S5] On-GPU @verify(crt) SDC Audit + Appendix A F_251 Erasure Recovery (172 MB) ---", flush=True)
    w_mid = model.blocks[6].mlp.w_gate.weight.numpy()
    A_i = np.rint(w_mid * 256.0).astype(np.int64)
    B_i = np.random.default_rng(314).integers(-64, 65, size=(512, 256), dtype=np.int64)
    C_i = A_i @ B_i
    dA, dB, dC = g.from_numpy(A_i, np.int64), g.from_numpy(B_i, np.int64), g.from_numpy(C_i, np.int64)
    g.synchronize()
    tc0 = time.perf_counter()
    ok_clean = g.crt_verify_matmul_gpu(dA, dB, dC, 1536, 512, 256, n_probes=6)
    g.synchronize()
    crt_ms = 1000.0 * (time.perf_counter() - tc0)
    C_b = C_i.copy(); C_b[512, 99] += 1
    ok_b = g.crt_verify_matmul_gpu(dA, dB, g.from_numpy(C_b, np.int64), 1536, 512, 256, n_probes=6)
    C_p = C_i.copy(); C_p[512, 99] += 1000003
    ok_p = g.crt_verify_matmul_gpu(dA, dB, g.from_numpy(C_p, np.int64), 1536, 512, 256, n_probes=6)
    print(f"  GPU @verify(crt): clean={ok_clean} | 1-bit_caught={not ok_b} | PRIME_1_caught={not ok_p} | {crt_ms:.3f} ms", flush=True)
    assert ok_clean and (not ok_b) and (not ok_p)

    te0 = time.perf_counter()
    shards, orig_nb, G_mat = save_erasure_coded_checkpoint(model, k=4, m=6)
    enc_ms = 1000.0 * (time.perf_counter() - te0)
    shards_c = shards.copy(); shards_c[[0, 5], :] = 0
    alive = ((1 << 6) - 1) ^ (1 << 0) ^ (1 << 5)
    m_rec = make_flagship_model()
    tr0 = time.perf_counter()
    recover_erasure_coded_checkpoint(m_rec, shards_c, orig_nb, G_mat, alive)
    rec_ms = 1000.0 * (time.perf_counter() - tr0)
    max_diff = max(float(np.max(np.abs(p1.numpy() - p2.numpy()))) for p1, p2 in zip(model.parameters(), m_rec.parameters()))
    ppl_rec = eval_val_ppl(m_rec, val_batches)
    print(
        f"  Erasure Recovery (172 MB, 2/6 wiped): enc={enc_ms:.0f} ms | rec={rec_ms:.0f} ms | "
        f"max_diff={max_diff:.1e} | Val PPL={ppl_rec:.3f} (orig={best_ppl:.3f})",
        flush=True,
    )
    assert max_diff == 0.0

    total_min = (time.perf_counter() - t_all) / 60.0
    out_json = CKPT_DIR / "stage3_results.json"
    out_json.write_text(
        json.dumps(
            {
                "gpu": f"{g.device_name} ({g.arch})",
                "best_step": best_step,
                "best_tokens_m": round(best_step * TOK_PER_STEP / 1e6, 2),
                "best_val_ppl_t1024": round(best_ppl, 3),
                "train_tok_s": round(train_tok_s, 0),
                "train_min": round(train_sec / 60.0, 2),
                "trajectory": trajectory,
                "best_outliers": {k: round(v, 3) for k, v in st_best.items()},
                "decode": {
                    "fp32_tps_ctx768": round(fp32_tps, 1),
                    "packed_int4_tps_ctx768": round(int4_tps, 1),
                    "vram_comp_x": round(vram_ratio, 2),
                },
                "kv_cache_t1024": kv_results,
                "codegen": {
                    "greedy_ast60": round(ast_g, 1),
                    "greedy_nt60": round(nt_g, 1),
                    "rep118_ast60": round(ast_rp, 1),
                    "rep118_nt60": round(nt_rp, 1),
                    "live_twoerr_kv_ast60": round(ast_kv, 1),
                    "live_twoerr_kv_nt60": round(nt_kv, 1),
                    "samples": shown,
                },
                "crt": {"clean": ok_clean, "bit_caught": not ok_b, "p1_caught": not ok_p, "ms": round(crt_ms, 3)},
                "erasure": {"mb": round(orig_nb / 1e6, 2), "enc_ms": round(enc_ms, 1), "rec_ms": round(rec_ms, 1), "max_diff": max_diff, "ppl_rec": round(ppl_rec, 3)},
                "total_wall_min": round(total_min, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n=== STAGE 3 FLAGSHIP COMPLETE in {total_min:.2f} min! Saved to {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
