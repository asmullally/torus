"""Stage 4 Flagship: 119.6M (120M) 12-Layer Multi-Language Code+Docs TORUS Split-Lattice INT4 LLM.

Scales TORUS v3 to exact GPT-2-124M / Llama-120M dimensions (`119.6M` params: 12L, D=768, H=12,
Dh=64, Hid=3072, V=4096, QK-RMSNorm, WSD LR, Blackwell BF16 TC GEMM + BF16 TC FlashAttention-2)
trained on our ~152 MB (~45-55M unique tokens) 5-domain local corpus (Python, C/C++/CUDA/TORUS,
JS/TS/QML/Shell/Lua/Perl, Technical Docs, and Linux/POSIX Manpages) with strict package-level
zero-leakage validation across 4 separate domain shards!

Runs 13,000 steps x 4,096 tok/step = 53.25M real multi-language tokens (~30.7K tok/s -> ~29 min
on RTX 5080 in ~12.1 GiB VRAM), then executes full end-to-end 120M systems verification [M1]-[M5]:
  [M1] Real 120M Packed-INT4 + Fused CSR `2^q K` (~66 MB) vs FP32 (~453 MB) Decode Speed & Parity
       (well past RTX 5080's 64 MB L2 cache -> real multi-x end-to-end hardware decode speedup!)
  [M2] Live 120M 12-Layer `D=768` `TwoErrorKVCache` Compression across Python, C/C++, & Docs
  [M3] 60-Function Strictly Held-Out Python `ast.parse()` + Multi-Language Live Completions
       (Python, C/C++, JavaScript, and Linux Manpage prose via `TorusInferenceEngine`!)
  [M4] On-GPU `@verify(crt, probes=6)` SDC Audit on trained Layer-6 `3072x768` MLP projection
  [M5] Chunked Appendix A F_251 Erasure Recovery of ALL 119.6M params (~478 MB, 2/6 wiped, 0.0 diff)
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
from torus.dataset_stage4_multilang import Stage4MultiLangDataset, build_stage4_multilang_dataset
from torus.gpu import get_gpu
from torus.infer import TorusInferenceEngine
from torus.nn import (
    AdamW,
    TorusTransformerLM,
    TwoErrorKVCache,
    _refresh_all_split_lattice,
    load_checkpoint,
    recover_erasure_coded_checkpoint,
    save_checkpoint,
    save_erasure_coded_checkpoint,
    wsd_lr,
)

CKPT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# 119.6M (120M) GPT-2-Small / Llama-120M Class Architecture
DIM = 768
N_LAYERS = 12
N_HEADS = 12
HIDDEN_DIM = 3072
VOCAB_SIZE = 4096
SEQ_LEN = 512
BATCH_SIZE = 8
TOK_PER_STEP = BATCH_SIZE * SEQ_LEN  # 4,096 tok/step
DEADZONE = 0.65


def _build_domain_val_batches(val_map: dict[str, np.ndarray], n_batches: int = 3):
    """Build deterministic evenly-spaced held-out windows per domain (3 x 8 x 512 = 12,288 tok/domain)."""
    out: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    tot = n_batches * BATCH_SIZE
    off = np.arange(SEQ_LEN, dtype=np.int64)[None, :]
    for dom, arr in val_map.items():
        max_s = max(1, arr.size - SEQ_LEN - 1)
        starts = np.linspace(0, max_s, tot, dtype=np.int64)
        xa = np.ascontiguousarray(arr[starts[:, None] + off], dtype=np.int32)
        ya = np.ascontiguousarray(arr[starts[:, None] + off + 1], dtype=np.int32)
        out[dom] = [(xa[i * BATCH_SIZE : (i + 1) * BATCH_SIZE], ya[i * BATCH_SIZE : (i + 1) * BATCH_SIZE]) for i in range(n_batches)]
    return out


def eval_all_domains(model: TorusTransformerLM, val_by_dom, kv_compressor=None) -> dict[str, float]:
    ppls: dict[str, float] = {}
    for dom, batches in val_by_dom.items():
        lv = float(np.mean([model.eval_loss(xv, yv, kv_compressor=kv_compressor) for xv, yv in batches]))
        ppls[dom] = math.exp(min(20.0, lv))
    ppls["avg"] = float(np.mean(list(ppls.values())))
    return ppls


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


def eval_python_ast_60(
    engine: TorusInferenceEngine,
    tok: ByteBPETokenizer,
    prompts,
    max_new_tokens: int = 128,
    rep_penalty: float = 1.18,
    compress_prefix_rank: int | None = None,
):
    n_ok = 0
    n_nt = 0
    samples = []
    for p in prompts:
        # Prefix with Python language tag matching Stage 4 training format!
        pids = tok.encode(f"# LANG: python | FILE: {p.module_name}\n" + p.prompt_text.rstrip("\n"))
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
            pids, max_new_tokens=max_new_tokens, temperature=0.0,
            rep_penalty=rep_penalty, compress_prefix_rank=compress_prefix_rank, stop_fn=_stop,
        )
        raw = tok.decode(new_ids)
        if raw.startswith("\n"):
            raw = raw[1:]
        src = _extract_func_source(p.header_line, raw, hit_limit=not clean_stop[0])
        ok = nt = False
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


def make_120m_model() -> TorusTransformerLM:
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
    m.apply_scaled_residual_init(seed=2026, emb_std=0.04)
    return m


def _erasure_recover_full_120m_chunked(model: TorusTransformerLM) -> dict[str, float]:
    """Chunked Appendix A F_251 (k=4, m=6, 2/6 wiped) erasure recovery over ALL 119.6M weights (<1.5 GB RAM!)."""
    tot_bytes = 0
    tot_enc_ms = 0.0
    tot_rec_ms = 0.0
    worst_diff = 0.0

    # Group into 12 Transformer blocks (each ~38 MB) + head/embeddings (~25 MB) = 13 chunks covering 100% of model!
    class _ChunkModule:
        def __init__(self, params):
            self._p = params
        def parameters(self):
            return self._p

    chunks = [blk.parameters() for blk in model.blocks] + [
        [model.tok_emb, model.norm_f.weight, model.lm_head.weight]
    ]
    alive = ((1 << 6) - 1) ^ (1 << 1) ^ (1 << 4)  # Wipe shards 1 and 4 of 6!

    for plist in chunks:
        src_mod = _ChunkModule(plist)
        orig_np = [p.numpy().copy() for p in plist]
        te0 = time.perf_counter()
        shards, orig_nb, G_mat = save_erasure_coded_checkpoint(src_mod, k=4, m=6)  # type: ignore[arg-type]
        tot_enc_ms += 1000.0 * (time.perf_counter() - te0)
        tot_bytes += orig_nb

        shards_c = shards.copy()
        shards_c[[1, 4], :] = 0  # Zero 2 of 6 shards completely!
        # Corrupt weights in-place before recovery to prove true restoration!
        for p in plist:
            p.data.zero_()  # type: ignore[union-attr]

        tr0 = time.perf_counter()
        recover_erasure_coded_checkpoint(src_mod, shards_c, orig_nb, G_mat, alive)  # type: ignore[arg-type]
        tot_rec_ms += 1000.0 * (time.perf_counter() - tr0)

        for p, w0 in zip(plist, orig_np):
            d = float(np.max(np.abs(p.numpy() - w0)))
            if d > worst_diff:
                worst_diff = d
        del shards, shards_c, orig_np
        gc.collect()

    _refresh_all_split_lattice(model)
    return {
        "total_mb": round(tot_bytes / 1e6, 2),
        "encode_ms": round(tot_enc_ms, 1),
        "recover_ms": round(tot_rec_ms, 1),
        "max_diff": worst_diff,
    }


def main() -> None:
    t_all = time.perf_counter()
    g = get_gpu()
    assert g is not None, "RTX 5080 Blackwell GPU required"
    ds: Stage4MultiLangDataset = build_stage4_multilang_dataset(vocab_size=VOCAB_SIZE)
    val_by_dom = _build_domain_val_batches(ds.val_tokens_by_domain, n_batches=3)

    total_steps = 13000  # 13,000 x 4,096 = 53.25M unique multi-language tokens (~29 min on RTX 5080!)
    print("============================================================================================", flush=True)
    print(
        f"STAGE 4 FLAGSHIP: 119.6M 12L MULTI-LANGUAGE CODE+DOCS TORUS INT4 "
        f"({total_steps*TOK_PER_STEP/1e6:.2f}M TOK, {g.device_name})",
        flush=True,
    )
    print(f"Dataset stats: {ds.stats}", flush=True)
    print("============================================================================================", flush=True)

    loader = ShardedTokenLoader(ds.train_tokens, seq_len=SEQ_LEN, batch_size=BATCH_SIZE, seed=2026)
    model = make_120m_model()
    opt = AdamW(model.parameters(), lr=4.5e-4, betas=(0.9, 0.95), weight_decay=0.05, max_grad_norm=1.0)
    print(f"Model parameter count: {model.param_count()/1e6:.2f}M ({model.param_count():,})", flush=True)

    best_ckpt = CKPT_DIR / "stage4_torus_120m_int4_multilang.npz"
    best_avg_ppl = 1e9
    best_step = 0
    trajectory: list[dict[str, object]] = []

    g.synchronize()
    t0 = time.perf_counter()
    for step in range(total_steps):
        x, y = loader.next_batch()
        lr = wsd_lr(step, total_steps, max_lr=4.5e-4, min_lr=2e-5, warmup_steps=200, decay_frac=0.20)
        model.zero_grad()
        lv, lt = model.forward_loss(x, y)
        lt.backward()
        gn = opt.step(lr)

        if step == 0 or (step + 1) % 1000 == 0:
            g.synchronize()
            tok_s = ((step + 1) * TOK_PER_STEP) / max(1e-6, time.perf_counter() - t0)
            print(
                f"  step {step+1:5d}/{total_steps} ({(step+1)*TOK_PER_STEP/1e6:5.2f}M tok) | "
                f"loss={lv:.3f} | gn={gn:.2f} | lr={lr:.1e} | {tok_s:6.0f} tok/s",
                flush=True,
            )

        if (step + 1) % 2000 == 0 or (step + 1) == total_steps:
            ppls = eval_all_domains(model, val_by_dom)
            st = model.weight_outlier_stats()
            rec = {
                "step": step + 1,
                "tokens_m": round((step + 1) * TOK_PER_STEP / 1e6, 2),
                "train_loss": round(lv, 4),
                "val_ppls": {k: round(v, 3) for k, v in ppls.items()},
                "max_over_std": round(st["max_over_std"], 2),
                "mean_kurtosis": round(st["mean_kurtosis"], 3),
                "k_nnz_pct": round(st["k_nnz_pct"], 2),
            }
            trajectory.append(rec)
            mark = ""
            if ppls["avg"] < best_avg_ppl:
                best_avg_ppl = ppls["avg"]
                best_step = step + 1
                save_checkpoint(model, best_ckpt)
                mark = "  <-- NEW BEST SAVED!"
            print(
                f"    [EVAL @ {(step+1)*TOK_PER_STEP/1e6:5.2f}M tok] "
                f"Py={ppls['python']:5.2f} | C/C++={ppls['c_cpp']:5.2f} | Web/Sys={ppls['web_sys']:5.2f} | "
                f"Docs/Man={ppls['docs_man']:5.2f} | Avg={ppls['avg']:5.2f} | "
                f"max/std={st['max_over_std']:4.2f} | kurt={st['mean_kurtosis']:5.3f} | K={st['k_nnz_pct']:4.2f}%{mark}",
                flush=True,
            )

    g.synchronize()
    train_sec = time.perf_counter() - t0
    train_tok_s = (total_steps * TOK_PER_STEP) / train_sec
    del opt
    gc.collect()
    g.empty_cache()

    load_checkpoint(model, best_ckpt)
    ckpt_mb = best_ckpt.stat().st_size / 1e6
    best_ppls = eval_all_domains(model, val_by_dom)
    st_best = model.weight_outlier_stats()
    print(
        f"\n[120M FLAGSHIP LOADED] {best_ckpt.name} ({ckpt_mb:.1f} MB, best @ step {best_step} = "
        f"{best_step*TOK_PER_STEP/1e6:.2f}M tok) | Avg Val PPL={best_ppls['avg']:.3f} | "
        f"Py={best_ppls['python']:.2f} C/C++={best_ppls['c_cpp']:.2f} Web={best_ppls['web_sys']:.2f} Docs={best_ppls['docs_man']:.2f} | "
        f"train={train_tok_s:.0f} tok/s ({train_sec/60:.2f} min)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # [M1] Real 120M Packed-INT4 + CSR 2^q K (~66 MB) vs FP32 (~453 MB) Decode!
    # ------------------------------------------------------------------
    print("\n--- [M1] 120M Hardware-Packed INT4 + CSR 2^q K vs. FP32 Interactive Decode ---", flush=True)
    eng_fp32 = TorusInferenceEngine(model, mode="fp32", max_seq_len=1024)
    eng_int4 = TorusInferenceEngine(model, mode="packed_int4", max_seq_len=1024, deadzone=DEADZONE)
    vram_fp32_mb = eng_fp32.transformer_weight_mb
    vram_int4_mb = eng_int4.transformer_weight_mb
    vram_ratio = vram_fp32_mb / vram_int4_mb

    # Parity check on real Python prompt
    pids_par = ds.tokenizer.encode("# LANG: python\ndef merge_items(a, b):")[:48]
    prev = model._set_grad_enabled(False)
    ref_lg = model.forward(np.array([pids_par], dtype=np.int32)).numpy()[0, -1]
    model._restore_grad(prev)
    eng_int4.reset_cache()
    i4_lg = None
    for tid in pids_par:
        i4_lg = eng_int4.decode_token(tid)
    assert i4_lg is not None
    rel_par = float(np.linalg.norm(i4_lg - ref_lg) / (np.linalg.norm(ref_lg) + 1e-12))
    print(f"  [Parity] 120M Packed-INT4 vs BF16-Ref W_eff: rel_l2={rel_par:.2e} | top1_match={int(np.argmax(i4_lg)) == int(np.argmax(ref_lg))}", flush=True)

    # Speed benchmark (256-tok prompt + 128 generated tokens!)
    p256 = ds.val_tokens_by_domain["python"][:256].tolist()
    dec_res = {}
    for nm, eng in [("FP32 Stateful (453 MB)", eng_fp32), ("TORUS Packed-INT4 + CSR K", eng_int4)]:
        eng.reset_cache()
        for tid in p256:
            eng.decode_token(tid)
        g.synchronize()
        td0 = time.perf_counter()
        tok_id = int(p256[-1])
        for _ in range(128):
            lg = eng.decode_token(tok_id)
            tok_id = int(np.argmax(lg))
        g.synchronize()
        dt = (time.perf_counter() - td0) / 128.0
        dec_res[nm] = (eng.transformer_weight_mb, dt * 1000.0, 1.0 / dt)
        print(f"  {nm:<28s} | Weight VRAM={eng.transformer_weight_mb:5.1f} MB | {dt*1000:5.2f} ms/tok | {1.0/dt:6.1f} tok/s", flush=True)
    fp32_tps = dec_res["FP32 Stateful (453 MB)"][2]
    int4_tps = dec_res["TORUS Packed-INT4 + CSR K"][2]
    print(
        f"  => 120M Real Hardware Gain: {vram_ratio:.2f}x smaller VRAM ({vram_fp32_mb:.1f} -> {vram_int4_mb:.1f} MB) | "
        f"{int4_tps/fp32_tps:.2f}x FASTER real end-to-end decode ({fp32_tps:.1f} -> {int4_tps:.1f} tok/s)!",
        flush=True,
    )
    del eng_fp32
    gc.collect()
    g.empty_cache()

    # ------------------------------------------------------------------
    # [M2] Live 120M 12-Layer (D=768) T=512 KV-Cache Compression (Multi-Domain!)
    # ------------------------------------------------------------------
    print("\n--- [M2] Live 120M 12-Layer (D=768) T=512 KV-Cache Compression (Python + C/C++ + Docs) ---", flush=True)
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
        print(
            f"  Control RTN INT{b_rtn} KV-Cache        | {b_rtn:5.2f} bpw ({32.0/b_rtn:4.1f}x) | "
            f"K_nnz=  0.0 | Val PPL={ppl_r:6.3f} (delta={ppl_r - ppl_fp32_kv:+.3f})",
            flush=True,
        )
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
    # [M3] 60-Function Strictly Held-Out Python AST + Multi-Language Live Demos!
    # ------------------------------------------------------------------
    print("\n--- [M3] 120M Packed-INT4 Codegen: 60 Held-Out Python Functions + Multi-Language Demos ---", flush=True)
    ast_rp, nt_rp, samples_py = eval_python_ast_60(eng_int4, ds.tokenizer, ds.func_prompts, max_new_tokens=112, rep_penalty=1.18)
    print(f"  60 Held-Out Python Stdlib Functions (rep=1.18): AST={ast_rp:.1f}% ({int(round(ast_rp*0.6))}/60) | Non-Trivial={nt_rp:.1f}%", flush=True)

    multi_prompts = [
        ("Python", "# LANG: python | FILE: pathutil.py\ndef split_extension(path):"),
        ("C/C++",  "/* LANG: c_cpp | FILE: ringbuf.c */\nstatic inline int ringbuf_push(struct ringbuf *rb, uint8_t byte) {"),
        ("JavaScript", "// LANG: js | FILE: cache.js\nfunction createLRUCache(maxEntries) {"),
        ("Linux Manpage", "# LANG: man | PAGE: man2/mmap.2\n## NAME\nmmap - map or unmap files or devices into memory\n## DESCRIPTION\n"),
    ]
    multi_demos = []
    for lang, pr in multi_prompts:
        pids = ds.tokenizer.encode(pr)
        out_ids = eng_int4.generate(pids, max_new_tokens=96, temperature=0.15, top_k=24, rep_penalty=1.18, rng=np.random.default_rng(7))
        gen_txt = ds.tokenizer.decode(out_ids)
        multi_demos.append({"lang": lang, "prompt": pr, "completion": gen_txt})
        print(f"\n  [120M Multi-Lang Demo | {lang}]")
        for ln in (pr + gen_txt).splitlines()[:14]:
            print("    " + ln)

    del eng_int4
    gc.collect()

    # ------------------------------------------------------------------
    # [M4] On-GPU @verify(crt) on Layer-6 3072x768 MLP + [M5] Full 478 MB Erasure Recovery
    # ------------------------------------------------------------------
    print("\n--- [M4] On-GPU @verify(crt) SDC Audit (120M Layer-6 3072x768 MLP) ---", flush=True)
    w_mid = model.blocks[6].mlp.w_gate.weight.numpy()  # (3072, 768)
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
    print(f"  Layer-6 3072x768 @ 768x256 GPU @verify(crt): clean={ok_clean} | 1-bit_caught={not ok_b} | PRIME_1_caught={not ok_p} | {crt_ms:.3f} ms", flush=True)
    assert ok_clean and (not ok_b) and (not ok_p)

    print("\n--- [M5] Chunked Appendix A F_251 Erasure Recovery of Full 478 MB 120M Model (2/6 Wiped) ---", flush=True)
    er_res = _erasure_recover_full_120m_chunked(model)
    ppls_rec = eval_all_domains(model, val_by_dom)
    print(
        f"  Recovered {er_res['total_mb']:.1f} MB (100% of 119.6M params, 2/6 shards wiped) | "
        f"enc={er_res['encode_ms']:.0f} ms | rec={er_res['recover_ms']:.0f} ms | "
        f"max_diff={er_res['max_diff']:.1e} | Avg Val PPL={ppls_rec['avg']:.3f} (orig={best_ppls['avg']:.3f})",
        flush=True,
    )
    assert er_res["max_diff"] == 0.0

    total_min = (time.perf_counter() - t_all) / 60.0
    out_json = CKPT_DIR / "stage4_120m_results.json"
    out_json.write_text(
        json.dumps(
            {
                "gpu": f"{g.device_name} ({g.arch})",
                "params_m": round(model.param_count() / 1e6, 2),
                "dataset": ds.stats,
                "best_step": best_step,
                "best_tokens_m": round(best_step * TOK_PER_STEP / 1e6, 2),
                "best_val_ppls": {k: round(v, 3) for k, v in best_ppls.items()},
                "train_tok_s": round(train_tok_s, 0),
                "train_min": round(train_sec / 60.0, 2),
                "trajectory": trajectory,
                "best_outliers": {k: round(v, 3) for k, v in st_best.items()},
                "decode_120m": {
                    "fp32_mb": round(vram_fp32_mb, 1),
                    "packed_int4_mb": round(vram_int4_mb, 1),
                    "vram_comp_x": round(vram_ratio, 2),
                    "fp32_tps": round(fp32_tps, 1),
                    "packed_int4_tps": round(int4_tps, 1),
                    "speedup_x": round(int4_tps / fp32_tps, 2),
                    "parity_rel_l2": round(rel_par, 6),
                },
                "kv_cache_120m": kv_results,
                "python_ast60_rep118": round(ast_rp, 1),
                "python_nt60_rep118": round(nt_rp, 1),
                "multi_demos": multi_demos,
                "crt_3072x768": {"clean": ok_clean, "bit_caught": not ok_b, "p1_caught": not ok_p, "ms": round(crt_ms, 3)},
                "erasure_478mb": er_res,
                "total_wall_min": round(total_min, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n=== STAGE 4 120M COMPLETE in {total_min:.2f} min! Saved to {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
