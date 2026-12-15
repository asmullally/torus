"""Stage 4 Multi-Epoch Continuation: Resume 119.6M Multi-Language TORUS INT4 -> 118.8M Tokens (2.2 Epochs).

Resumes cleanly from the 53.25M-token 1-epoch checkpoint (`stage4_torus_120m_int4_multilang.npz`,
Avg Val PPL = 7.657), trains for +16,000 steps (+65.54M tokens -> 118.78M total = 2.20 epochs over
the 53.91M-token 5-domain corpus) with smooth 200-step WSD re-warmup (`3.0e-4 -> 1.5e-5`, wd=0.08),
saving strictly best-Avg-Val-PPL checkpoint across all 4 strictly held-out domains!

Then runs full verification using the new Fused C/CUDA-Graph Packed-INT4 engine:
  [E1] Fused C/CUDA-Graph Packed-INT4 (64.7 MB) vs FP32 (432 MB) Stream & Burst Decode Benchmark
  [E2] Live 120M 12-Layer (D=768) Multi-Language TwoErrorKVCache Compression (r=32/48/72)
  [E3] Objective 60-Function Held-Out Python AST% + Multi-Language Live Demos (Py, C++, JS, Manpage)
  [E4] On-GPU @verify(crt) SDC Audit (3072x768) + Full 478 MB Chunked Erasure Recovery (0.0 diff)
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path

import numpy as np

from torus.data import ShardedTokenLoader
from torus.dataset_stage4_multilang import build_stage4_multilang_dataset
from torus.gpu import get_gpu
from torus.infer import TorusInferenceEngine
from torus.nn import AdamW, TwoErrorKVCache, load_checkpoint, save_checkpoint, wsd_lr

# Reuse exact architecture, val-window builder, AST evaluator & chunked erasure verifier from train_stage4_120m
from train_stage4_120m import (
    BATCH_SIZE,
    CKPT_DIR,
    DEADZONE,
    SEQ_LEN,
    TOK_PER_STEP,
    VOCAB_SIZE,
    _build_domain_val_batches,
    _erasure_recover_full_120m_chunked,
    _make_rtn_kv,
    eval_all_domains,
    eval_python_ast_60,
    make_120m_model,
)


def main() -> None:
    t_all = time.perf_counter()
    g = get_gpu()
    assert g is not None, "RTX 5080 Blackwell GPU required"

    ds = build_stage4_multilang_dataset(vocab_size=VOCAB_SIZE)
    val_by_dom = _build_domain_val_batches(ds.val_tokens_by_domain, n_batches=3)

    ckpt_path = CKPT_DIR / "stage4_torus_120m_int4_multilang.npz"
    assert ckpt_path.exists(), f"Missing 1-epoch checkpoint: {ckpt_path}"

    model = make_120m_model()
    load_checkpoint(model, ckpt_path)
    init_ppls = eval_all_domains(model, val_by_dom)
    init_st = model.weight_outlier_stats()

    base_tokens_m = 53.25
    extra_steps = 16000  # +65.54M tokens -> 118.78M total tokens (2.20 epochs over 53.91M corpus!)
    print("============================================================================================", flush=True)
    print(
        f"STAGE 4 MULTI-EPOCH CONTINUATION: 119.6M 12L MULTI-LANG TORUS INT4 "
        f"({base_tokens_m:.2f}M -> {base_tokens_m + extra_steps*TOK_PER_STEP/1e6:.2f}M TOK, {g.device_name})",
        flush=True,
    )
    print(
        f"Starting from 1-epoch ckpt: Py={init_ppls['python']:.2f} | C/C++={init_ppls['c_cpp']:.2f} | "
        f"Web={init_ppls['web_sys']:.2f} | Docs={init_ppls['docs_man']:.2f} | Avg={init_ppls['avg']:.3f} | "
        f"max/std={init_st['max_over_std']:.2f} | K={init_st['k_nnz_pct']:.2f}%",
        flush=True,
    )
    print("============================================================================================", flush=True)

    loader = ShardedTokenLoader(ds.train_tokens, seq_len=SEQ_LEN, batch_size=BATCH_SIZE, seed=4096)
    opt = AdamW(model.parameters(), lr=3.0e-4, betas=(0.9, 0.95), weight_decay=0.08, max_grad_norm=1.0)

    best_avg_ppl = init_ppls["avg"]
    best_total_tokens_m = base_tokens_m
    trajectory: list[dict[str, object]] = [
        {
            "extra_step": 0,
            "total_tokens_m": base_tokens_m,
            "val_ppls": {k: round(v, 3) for k, v in init_ppls.items()},
            "max_over_std": round(init_st["max_over_std"], 2),
            "mean_kurtosis": round(init_st["mean_kurtosis"], 3),
            "k_nnz_pct": round(init_st["k_nnz_pct"], 2),
        }
    ]

    g.synchronize()
    t0 = time.perf_counter()
    for step in range(extra_steps):
        x, y = loader.next_batch()
        lr = wsd_lr(step, extra_steps, max_lr=3.0e-4, min_lr=1.5e-5, warmup_steps=200, decay_frac=0.3125)
        model.zero_grad()
        lv, lt = model.forward_loss(x, y)
        lt.backward()
        gn = opt.step(lr)

        if step == 0 or (step + 1) % 1000 == 0:
            g.synchronize()
            tok_s = ((step + 1) * TOK_PER_STEP) / max(1e-6, time.perf_counter() - t0)
            tot_m = base_tokens_m + (step + 1) * TOK_PER_STEP / 1e6
            print(
                f"  cont {step+1:5d}/{extra_steps} (total {tot_m:6.2f}M tok) | "
                f"loss={lv:.3f} | gn={gn:.2f} | lr={lr:.1e} | {tok_s:6.0f} tok/s",
                flush=True,
            )

        if (step + 1) % 2000 == 0 or (step + 1) == extra_steps:
            ppls = eval_all_domains(model, val_by_dom)
            st = model.weight_outlier_stats()
            tot_m = round(base_tokens_m + (step + 1) * TOK_PER_STEP / 1e6, 2)
            trajectory.append({
                "extra_step": step + 1,
                "total_tokens_m": tot_m,
                "train_loss": round(lv, 4),
                "val_ppls": {k: round(v, 3) for k, v in ppls.items()},
                "max_over_std": round(st["max_over_std"], 2),
                "mean_kurtosis": round(st["mean_kurtosis"], 3),
                "k_nnz_pct": round(st["k_nnz_pct"], 2),
            })
            mark = ""
            if ppls["avg"] < best_avg_ppl:
                best_avg_ppl = ppls["avg"]
                best_total_tokens_m = tot_m
                save_checkpoint(model, ckpt_path)
                mark = "  <-- NEW BEST SAVED!"
            print(
                f"    [EVAL @ {tot_m:6.2f}M tok] "
                f"Py={ppls['python']:5.2f} | C/C++={ppls['c_cpp']:5.2f} | Web={ppls['web_sys']:5.2f} | "
                f"Docs={ppls['docs_man']:5.2f} | Avg={ppls['avg']:5.3f} | "
                f"max/std={st['max_over_std']:5.2f} | kurt={st['mean_kurtosis']:5.3f} | K={st['k_nnz_pct']:4.2f}%{mark}",
                flush=True,
            )

    g.synchronize()
    train_sec = time.perf_counter() - t0
    train_tok_s = (extra_steps * TOK_PER_STEP) / train_sec
    del opt
    gc.collect()
    g.empty_cache()

    # Load best multi-epoch checkpoint for full verification
    load_checkpoint(model, ckpt_path)
    best_ppls = eval_all_domains(model, val_by_dom)
    st_best = model.weight_outlier_stats()
    print(
        f"\n[MULTI-EPOCH 120M LOADED] best @ {best_total_tokens_m:.2f}M tok | Avg Val PPL={best_ppls['avg']:.3f} "
        f"(Py={best_ppls['python']:.2f}, C/C++={best_ppls['c_cpp']:.2f}, Web={best_ppls['web_sys']:.2f}, Docs={best_ppls['docs_man']:.2f}) | "
        f"max/std={st_best['max_over_std']:.2f} | kurt={st_best['mean_kurtosis']:.3f} | K={st_best['k_nnz_pct']:.2f}% | "
        f"cont_time={train_sec/60:.2f} min ({train_tok_s:.0f} tok/s)",
        flush=True,
    )

    # [E1] Fused C/CUDA-Graph Packed-INT4 vs FP32 Decode Benchmark
    print("\n--- [E1] Fused C/CUDA-Graph 120M Packed-INT4 vs. FP32 Decode Benchmark ---", flush=True)
    eng_fp32 = TorusInferenceEngine(model, mode="fp32", max_seq_len=1024, use_c_driver=True, use_cuda_graph=True)
    eng_int4 = TorusInferenceEngine(model, mode="packed_int4", max_seq_len=1024, deadzone=DEADZONE, use_c_driver=True, use_cuda_graph=True)
    p256 = ds.val_tokens_by_domain["python"][:256].tolist()
    dec_stats: dict[str, dict[str, float]] = {}
    for key, eng in [("fp32", eng_fp32), ("packed_int4", eng_int4)]:
        eng.reset_cache()
        lg = eng.prefill(p256)
        tok = int(np.argmax(lg))
        g.synchronize()
        ts0 = time.perf_counter()
        for _ in range(128):
            lg = eng.decode_token(tok)
            tok = int(np.argmax(lg))
        g.synchronize()
        dt_s = (time.perf_counter() - ts0) / 128.0

        eng.reset_cache()
        lg = eng.prefill(p256)
        tok = int(np.argmax(lg))
        g.synchronize()
        tb0 = time.perf_counter()
        _ = eng.decode_greedy_burst(tok, 128)
        g.synchronize()
        dt_b = (time.perf_counter() - tb0) / 128.0
        dec_stats[key] = {
            "vram_mb": round(eng.transformer_weight_mb, 1),
            "stream_tps": round(1.0 / dt_s, 1),
            "burst_tps": round(1.0 / dt_b, 1),
            "using_graph": bool(eng.using_cuda_graph),
        }
        print(
            f"  {key:<12s} (CUDA-Graph={eng.using_cuda_graph}) | VRAM={eng.transformer_weight_mb:5.1f} MB | "
            f"Stream={1.0/dt_s:6.1f} tok/s | Burst={1.0/dt_b:6.1f} tok/s",
            flush=True,
        )
    eng_fp32.close()
    del eng_fp32
    gc.collect()
    g.empty_cache()

    # [E2] Live 120M 12-Layer Multi-Language KV-Cache Compression
    print("\n--- [E2] Live 120M Multi-Epoch 12-Layer (D=768) KV-Cache Compression ---", flush=True)
    kv_batches = [
        (val_by_dom["python"][0][0][:4], val_by_dom["python"][0][1][:4]),
        (val_by_dom["c_cpp"][0][0][:4], val_by_dom["c_cpp"][0][1][:4]),
        (val_by_dom["docs_man"][0][0][:4], val_by_dom["docs_man"][0][1][:4]),
    ]
    kv_results = []
    ppl_fp32_kv = math.exp(min(20.0, float(np.mean([model.eval_loss(x, y) for x, y in kv_batches]))))
    print(f"  FP32 Uncompressed KV-Cache       | 32.00 bpw ( 1.0x) | K_nnz=  0.0 | Val PPL={ppl_fp32_kv:6.3f}", flush=True)
    kv_results.append({"name": "FP32 Uncompressed", "bpw": 32.0, "comp_x": 1.0, "k_nnz": 0.0, "ppl": round(ppl_fp32_kv, 3)})
    for b_rtn in (4, 3, 2):
        ppl_r = math.exp(min(20.0, float(np.mean([model.eval_loss(x, y, kv_compressor=_make_rtn_kv(b_rtn)) for x, y in kv_batches]))))
        print(f"  Control RTN INT{b_rtn} KV-Cache        | {b_rtn:5.2f} bpw ({32.0/b_rtn:4.1f}x) | K_nnz=  0.0 | Val PPL={ppl_r:6.3f} (delta={ppl_r - ppl_fp32_kv:+.3f})", flush=True)
        kv_results.append({"name": f"Control RTN INT{b_rtn}", "bpw": float(b_rtn), "comp_x": round(32.0 / b_rtn, 2), "k_nnz": 0.0, "ppl": round(ppl_r, 3)})
    for r_kv in (32, 48, 72):
        kvc = TwoErrorKVCache(rank=r_kv, factor_bits=8, deadzone=0.85)
        nnzs, bpws = [], []

        def _tkv(mat, _kvc=kvc, _nnzs=nnzs, _bpws=bpws):
            rec, nnz, bpw = _kvc.compress_and_reconstruct(mat)
            _nnzs.append(nnz)
            _bpws.append(bpw)
            return rec

        ppl_t = math.exp(min(20.0, float(np.mean([model.eval_loss(x, y, kv_compressor=_tkv) for x, y in kv_batches]))))
        ab, an = float(np.mean(bpws)), float(np.mean(nnzs))
        print(f"  TORUS TwoErrorKVCache (r={r_kv:2d},b=8) | {ab:5.2f} bpw ({32.0/ab:4.1f}x) | K_nnz={an:5.1f} | Val PPL={ppl_t:6.3f} (delta={ppl_t - ppl_fp32_kv:+.3f})", flush=True)
        kv_results.append({"name": f"TORUS TwoErrorKVCache (r={r_kv})", "bpw": round(ab, 2), "comp_x": round(32.0 / ab, 2), "k_nnz": round(an, 1), "ppl": round(ppl_t, 3)})

    # [E3] Objective 60-Function Held-Out Python AST% + Multi-Language Demos (via Fused CUDA-Graph!)
    print("\n--- [E3] Multi-Epoch 120M Packed-INT4 Codegen (60 Held-Out Python + Multi-Lang Demos) ---", flush=True)
    ast_g, nt_g, _ = eval_python_ast_60(eng_int4, ds.tokenizer, ds.func_prompts, max_new_tokens=112, rep_penalty=1.0)
    ast_rp, nt_rp, samples_py = eval_python_ast_60(eng_int4, ds.tokenizer, ds.func_prompts, max_new_tokens=112, rep_penalty=1.18)
    ast_kv, nt_kv, _ = eval_python_ast_60(eng_int4, ds.tokenizer, ds.func_prompts, max_new_tokens=112, rep_penalty=1.18, compress_prefix_rank=48)
    print(f"  60 Held-Out Python (greedy 1.00)  : AST={ast_g:.1f}% | Non-Trivial={nt_g:.1f}%", flush=True)
    print(f"  60 Held-Out Python (rep 1.18)     : AST={ast_rp:.1f}% ({int(round(ast_rp*0.6))}/60) | Non-Trivial={nt_rp:.1f}%", flush=True)
    print(f"  60 Held-Out Python (+TwoErrKV r48): AST={ast_kv:.1f}% ({int(round(ast_kv*0.6))}/60) | Non-Trivial={nt_kv:.1f}%", flush=True)

    # Show 2 best real unseen Python functions + 3 multi-language demos
    shown_py = []
    seen_mods = set()
    for p, src, ok, nt in sorted([(p, s, o, n) for p, s, o, n in samples_py if o and n], key=lambda x: -len(x[1].splitlines())):
        if p.module_name in seen_mods or len(src.splitlines()) < 4:
            continue
        seen_mods.add(p.module_name)
        shown_py.append({"module": p.module_name, "func": p.func_name, "source": src.strip()})
        print(f"\n  [Held-Out Python | {p.module_name} :: {p.func_name} | ast.parse=PASS]")
        for ln in src.strip().splitlines()[:16]:
            print("    " + ln)
        if len(shown_py) >= 2:
            break

    multi_prompts = [
        ("C/C++", "/* LANG: c_cpp | FILE: ringbuf.c */\nstatic inline int ringbuf_push(struct ringbuf *rb, uint8_t byte) {"),
        ("JavaScript", "// LANG: js | FILE: cache.js\nfunction createLRUCache(maxEntries) {"),
        ("Linux Manpage", "# LANG: man | PAGE: man2/mmap.2\n## NAME\nmmap - map or unmap files or devices into memory\n## DESCRIPTION\n"),
    ]
    multi_demos = []
    for lang, pr in multi_prompts:
        pids = ds.tokenizer.encode(pr)
        out_ids = eng_int4.generate(pids, max_new_tokens=96, temperature=0.15, top_k=24, rep_penalty=1.18, rng=np.random.default_rng(7))
        gen_txt = ds.tokenizer.decode(out_ids)
        multi_demos.append({"lang": lang, "prompt": pr, "completion": gen_txt})
        print(f"\n  [120M Multi-Epoch Demo | {lang}]")
        for ln in (pr + gen_txt).splitlines()[:14]:
            print("    " + ln)

    eng_int4.close()
    del eng_int4
    gc.collect()

    # [E4] On-GPU @verify(crt) + Full 478 MB Chunked Erasure Recovery
    print("\n--- [E4] On-GPU @verify(crt) (3072x768) + Full 478 MB Chunked Erasure Recovery ---", flush=True)
    w_mid = model.blocks[6].mlp.w_gate.weight.numpy()
    A_i = np.rint(w_mid * 256.0).astype(np.int64)
    B_i = np.random.default_rng(314).integers(-64, 65, size=(768, 256), dtype=np.int64)
    C_i = A_i @ B_i
    dA, dB, dC = g.from_numpy(A_i, np.int64), g.from_numpy(B_i, np.int64), g.from_numpy(C_i, np.int64)
    g.synchronize()
    tc0 = time.perf_counter()
    ok_clean = g.crt_verify_matmul_gpu(dA, dB, dC, 3072, 768, 256, n_probes=6)
    g.synchronize()
    crt_ms = 1000.0 * (time.perf_counter() - tc0)
    C_b = C_i.copy(); C_b[1500, 111] += 1
    ok_b = g.crt_verify_matmul_gpu(dA, dB, g.from_numpy(C_b, np.int64), 3072, 768, 256, n_probes=6)
    C_p = C_i.copy(); C_p[1500, 111] += 1000003
    ok_p = g.crt_verify_matmul_gpu(dA, dB, g.from_numpy(C_p, np.int64), 3072, 768, 256, n_probes=6)
    print(f"  GPU @verify(crt): clean={ok_clean} | 1-bit_caught={not ok_b} | PRIME_1_caught={not ok_p} | {crt_ms:.3f} ms", flush=True)
    assert ok_clean and (not ok_b) and (not ok_p)

    er_res = _erasure_recover_full_120m_chunked(model)
    ppls_rec = eval_all_domains(model, val_by_dom)
    print(
        f"  Erasure Recovery ({er_res['total_mb']:.1f} MB, 2/6 wiped): enc={er_res['encode_ms']:.0f} ms | "
        f"rec={er_res['recover_ms']:.0f} ms | max_diff={er_res['max_diff']:.1e} | Avg Val PPL={ppls_rec['avg']:.3f}",
        flush=True,
    )
    assert er_res["max_diff"] == 0.0

    total_min = (time.perf_counter() - t_all) / 60.0
    out_json = CKPT_DIR / "stage4_120m_multiepoch_results.json"
    out_json.write_text(
        json.dumps(
            {
                "gpu": f"{g.device_name} ({g.arch})",
                "params_m": round(model.param_count() / 1e6, 2),
                "best_total_tokens_m": best_total_tokens_m,
                "init_val_ppls": {k: round(v, 3) for k, v in init_ppls.items()},
                "best_val_ppls": {k: round(v, 3) for k, v in best_ppls.items()},
                "trajectory": trajectory,
                "best_outliers": {k: round(v, 3) for k, v in st_best.items()},
                "decode_cuda_graph": dec_stats,
                "kv_cache_120m": kv_results,
                "python_ast60": {"greedy": round(ast_g, 1), "rep118": round(ast_rp, 1), "rep118_nt": round(nt_rp, 1), "live_kv_r48": round(ast_kv, 1)},
                "shown_python": shown_py,
                "multi_demos": multi_demos,
                "crt_3072x768": {"clean": ok_clean, "bit_caught": not ok_b, "p1_caught": not ok_p, "ms": round(crt_ms, 3)},
                "erasure_478mb": er_res,
                "cont_train_min": round(train_sec / 60.0, 2),
                "total_wall_min": round(total_min, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n=== STAGE 4 MULTI-EPOCH 120M COMPLETE in {total_min:.2f} min! Saved to {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
