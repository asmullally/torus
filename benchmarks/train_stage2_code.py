"""Stage 2: 43.0M-Parameter 12-Layer Deep TORUS-Code LLM on Real Production Python (RTX 5080).

Scales up from Stage 1's 7.3M 2-layer proof-of-concept to a genuine deep 12-layer Transformer
(43.0M params, D=512, H=8, Dh=64, Hid=1536, V=2048, T=384, QK-RMSNorm, WSD LR, Blackwell BF16
Tensor Cores + Zero-Atomic Tiled FlashAttention-2) trained on 34.75 MB (12.26M tokens) of real
AST-valid CPython stdlib + libraries + workspace Python, with strict package-level zero-leakage
validation on 263 unseen modules (874K tokens) and 60 unseen real function completions!

Runs:
  Group A — Controlled 43.0M 12-Layer Theorem 2.1 Quantization Ladder (7 models, 6.14M tok each):
    1. Baseline Blackwell BF16 (FP32 weights)
    2. Control Plain RTN INT4 STE      vs.  3. TORUS Split-Lattice INT4 STE (deadzone=0.65)
    4. Control Plain RTN INT3 STE      vs.  5. TORUS Split-Lattice INT3 STE (deadzone=0.65)
    6. Control Plain RTN INT2 Ternary  vs.  7. TORUS Split-Lattice INT2 Ternary (deadzone=0.65)

  Group B — Per-Bucket Appendix B Curation on 50%-Spam-Flooded Real Python (2 models, 4.92M tok):
    8. Uniform Random Split-Lattice INT4  vs.  9. TORUS Split-Lattice INT4 + Appendix B Curator

  Flagship Polish — Continue Model 3 (TORUS Split-Lattice INT4) to 16.0M real Python tokens
  (~1.3 epochs over 34.75 MB corpus) & run full Post-Training Systems Verification [P1]-[P4]:
    [P1] 60 held-out real stdlib Python function completions graded via `ast.parse()`
    [P2] Live 12-layer T=384 KV-Cache Compression (FP32 vs RTN INT4/3/2 vs TORUS TwoErrorKVCache)
    [P3] On-GPU @verify(crt, probes=6) SDC audit on trained Layer-6 1536x512 MLP projection
    [P4] Appendix A Lemma A.4 F_251 erasure recovery of the full ~172 MB checkpoint (2/6 wiped!)
"""

from __future__ import annotations

import ast
import gc
import json
import math
import time
from pathlib import Path

import numpy as np

from torus.data import AppendixBBatchCurator, ByteBPETokenizer, ShardedTokenLoader
from torus.dataset_stage2_python import RealFuncPrompt, Stage2PythonDataset, build_stage2_python_dataset
from torus.gpu import get_gpu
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

# 43.0M-Parameter 12-Layer Deep Stage 2 Architecture
DIM = 512
N_LAYERS = 12
N_HEADS = 8
HIDDEN_DIM = 1536
VOCAB_SIZE = 2048
SEQ_LEN = 384
BATCH_SIZE = 16
TOK_PER_STEP = BATCH_SIZE * SEQ_LEN  # 6,144 tokens / step
DEADZONE = 0.65                      # ~3-4% sparse 2^q K heavy-tail outlier budget!


def _build_val_windows(val_tokens: np.ndarray, n_batches: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic evenly-spaced held-out validation windows (4 x 16 x 384 = 24,576 unseen tokens)."""
    total_seqs = n_batches * BATCH_SIZE
    max_start = val_tokens.size - SEQ_LEN - 1
    starts = np.linspace(0, max_start, total_seqs, dtype=np.int64)
    offsets = np.arange(SEQ_LEN, dtype=np.int64)[None, :]
    x_all = np.ascontiguousarray(val_tokens[starts[:, None] + offsets], dtype=np.int32)
    y_all = np.ascontiguousarray(val_tokens[starts[:, None] + offsets + 1], dtype=np.int32)
    return [
        (x_all[i * BATCH_SIZE : (i + 1) * BATCH_SIZE], y_all[i * BATCH_SIZE : (i + 1) * BATCH_SIZE])
        for i in range(n_batches)
    ]


def eval_val_ppl(
    model: TorusTransformerLM,
    val_batches: list[tuple[np.ndarray, np.ndarray]],
    kv_compressor=None,
) -> float:
    losses = [model.eval_loss(xv, yv, kv_compressor=kv_compressor) for xv, yv in val_batches]
    return math.exp(min(20.0, float(np.mean(losses))))


def _extract_func_source(header_line: str, gen_text: str, hit_limit: bool) -> str:
    """Extract generated function body up to the first new top-level non-comment line."""
    raw_lines = gen_text.splitlines()
    # If we hit the hard token budget mid-line (no trailing newline), drop only the partial cut-off line
    if hit_limit and gen_text and not gen_text.endswith("\n") and len(raw_lines) >= 2:
        raw_lines = raw_lines[:-1]
    body_lines: list[str] = []
    seen_indented = False
    for ln in raw_lines:
        stripped = ln.strip()
        if not stripped:
            body_lines.append(ln)
            continue
        if ln[0] in (" ", "\t"):
            seen_indented = True
            body_lines.append(ln)
        else:
            if seen_indented:
                break
            # Top-level text immediately after `def ...:` without an indented body -> invalid Python
            body_lines.append(ln)
            break
    return header_line + "\n" + "\n".join(body_lines) + "\n"


def generate_python_function(
    model: TorusTransformerLM,
    tok: ByteBPETokenizer,
    prompt: RealFuncPrompt,
    max_new_tokens: int = 96,
) -> tuple[str, bool, bool, bool]:
    """Greedy-generate a Python function body and grade it strictly with `ast.parse()`.

    Ends prompt at `def ...:` (without trailing bare `\\n`) so the BPE tokenizer naturally
    generates its merged `\\n    ` indentation token rather than forcing top-level mode.
    Returns `(func_src, ast_valid, nontrivial_valid, clean_stop)`.
    """
    prompt_ids = tok.encode(prompt.prompt_text.rstrip("\n"))
    if len(prompt_ids) > SEQ_LEN - max_new_tokens:
        prompt_ids = prompt_ids[-(SEQ_LEN - max_new_tokens) :]

    prev = model._set_grad_enabled(False)
    gen = list(prompt_ids)
    new_ids: list[int] = []
    clean_stop = False
    try:
        for _ in range(max_new_tokens):
            ctx = np.array([gen[-SEQ_LEN:]], dtype=np.int32)
            logits_np = model.forward(ctx).numpy()[0, -1]
            nxt = int(np.argmax(logits_np))
            gen.append(nxt)
            new_ids.append(nxt)
            # Early-stop check every 4 tokens once we have >= 16 tokens generated
            if len(new_ids) >= 16 and (len(new_ids) % 4 == 0):
                txt = tok.decode(new_ids).lstrip("\n")
                lines = txt.splitlines()
                seen_ind = False
                for ln in lines[:-1]:
                    st = ln.strip()
                    if not st:
                        continue
                    if ln[0] in (" ", "\t"):
                        seen_ind = True
                    elif seen_ind:
                        clean_stop = True
                        break
                if clean_stop:
                    break
    finally:
        model._restore_grad(prev)

    gen_text = tok.decode(new_ids)
    if gen_text.startswith("\n"):
        gen_text = gen_text[1:]
    func_src = _extract_func_source(prompt.header_line, gen_text, hit_limit=not clean_stop)

    ast_valid = False
    nontrivial = False
    try:
        tree = ast.parse(func_src)
        if len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef) and len(tree.body[0].body) >= 1:
            ast_valid = True
            # Non-trivial: contains at least 1 executable statement beyond bare `pass` / `...` / docstring
            for stmt in tree.body[0].body:
                if isinstance(stmt, ast.Pass):
                    continue
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                    continue
                nontrivial = True
                break
    except SyntaxError:
        pass
    return func_src, ast_valid, nontrivial, clean_stop


def eval_real_python_ast(
    model: TorusTransformerLM,
    tok: ByteBPETokenizer,
    prompts: list[RealFuncPrompt],
    max_new_tokens: int = 96,
) -> tuple[float, float, list[tuple[RealFuncPrompt, str, bool, bool]]]:
    n_ok = 0
    n_nt = 0
    samples: list[tuple[RealFuncPrompt, str, bool, bool]] = []
    for p in prompts:
        src, ok, nt, _ = generate_python_function(model, tok, p, max_new_tokens=max_new_tokens)
        if ok:
            n_ok += 1
        if nt:
            n_nt += 1
        samples.append((p, src, ok, nt))
    n = max(1, len(prompts))
    return 100.0 * n_ok / n, 100.0 * n_nt / n, samples


def make_model(split_lattice: bool, bits: int = 4, deadzone: float = DEADZONE) -> TorusTransformerLM:
    m = TorusTransformerLM(
        vocab_size=VOCAB_SIZE,
        dim=DIM,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        hidden_dim=HIDDEN_DIM,
        split_lattice=split_lattice,
        bits=bits,
        deadzone=deadzone,
        refresh_every=1,  # Async zero-stall per-step quantization (0.6% overhead, 0 stale steps!)
        qk_norm=True,
        device="gpu",
        use_tc=True,
        precision="bf16",
        seed=2026,
    )
    m.apply_scaled_residual_init(seed=2026, emb_std=0.05)
    return m


def train_group_a_model(
    label: str,
    ds: Stage2PythonDataset,
    val_batches: list[tuple[np.ndarray, np.ndarray]],
    split_lattice: bool,
    bits: int,
    deadzone: float,
    steps: int = 1000,
    max_lr: float = 6e-4,
    save_path: Path | None = None,
    n_ast_prompts: int = 30,
) -> dict[str, float | str]:
    g = get_gpu()
    assert g is not None
    loader = ShardedTokenLoader(ds.train_tokens, seq_len=SEQ_LEN, batch_size=BATCH_SIZE, seed=2026)
    model = make_model(split_lattice=split_lattice, bits=bits, deadzone=deadzone)
    opt = AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.05, max_grad_norm=1.0)

    print(f"\n>>> Training [{label}] ({model.param_count()/1e6:.2f}M params, {steps} steps = {steps*TOK_PER_STEP/1e6:.2f}M tok)", flush=True)
    t0 = time.perf_counter()
    last_loss = 0.0
    for step in range(steps):
        x, y = loader.next_batch()
        lr = wsd_lr(step, steps, max_lr=max_lr, min_lr=3e-5, warmup_steps=60, decay_frac=0.20)
        model.zero_grad()
        lv, lt = model.forward_loss(x, y)
        lt.backward()
        gn = opt.step(lr)
        last_loss = lv
        if (step + 1) % 250 == 0 or step == 0:
            g.synchronize()
            elapsed = time.perf_counter() - t0
            tok_s = ((step + 1) * TOK_PER_STEP) / max(1e-6, elapsed)
            print(
                f"    step {step+1:4d}/{steps} | loss={lv:.3f} | gn={gn:.2f} | lr={lr:.1e} | {tok_s:6.0f} tok/s",
                flush=True,
            )
    g.synchronize()
    train_sec = time.perf_counter() - t0
    tok_s = (steps * TOK_PER_STEP) / max(1e-6, train_sec)

    val_ppl = eval_val_ppl(model, val_batches)
    ast_pct, nt_ast_pct, _ = eval_real_python_ast(model, ds.tokenizer, ds.func_prompts[:n_ast_prompts])
    st = model.weight_outlier_stats()

    if save_path is not None:
        save_checkpoint(model, save_path)

    print(
        f"  [DONE] {label:<36s} | Val PPL={val_ppl:6.2f} | AST={ast_pct:5.1f}% (NT={nt_ast_pct:5.1f}%) | "
        f"max/std={st['max_over_std']:5.2f} | kurt={st['mean_kurtosis']:5.2f} | K={st['k_nnz_pct']:4.2f}% | "
        f"{tok_s:6.0f} tok/s ({train_sec:.1f}s)",
        flush=True,
    )

    res: dict[str, float | str] = {
        "label": label,
        "params_m": round(model.param_count() / 1e6, 2),
        "steps": steps,
        "tokens_m": round(steps * TOK_PER_STEP / 1e6, 2),
        "train_loss": round(last_loss, 4),
        "val_py_ppl": round(val_ppl, 3),
        "ast_pct": round(ast_pct, 1),
        "nt_ast_pct": round(nt_ast_pct, 1),
        "max_over_std": round(st["max_over_std"], 2),
        "mean_kurtosis": round(st["mean_kurtosis"], 2),
        "k_nnz_pct": round(st["k_nnz_pct"], 2),
        "tok_s": round(tok_s, 0),
        "train_sec": round(train_sec, 1),
    }

    del opt, model
    gc.collect()
    g.empty_cache()
    return res


def _build_spam_flooded_python_pool(
    ds: Stage2PythonDataset, n_clean: int = 6000, n_spam: int = 6000, seed: int = 777
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-domain 50%-spam-flooded real Python pool (12,000 blocks: 6K real + 6K boilerplate stubs)."""
    rng = np.random.default_rng(seed)
    max_start = ds.train_tokens.size - SEQ_LEN - 1
    starts = rng.integers(0, max_start, size=n_clean)
    offsets = np.arange(SEQ_LEN, dtype=np.int64)[None, :]
    x_clean = ds.train_tokens[starts[:, None] + offsets].astype(np.int32)
    y_clean = ds.train_tokens[starts[:, None] + offsets + 1].astype(np.int32)
    pos_clean = (starts.astype(np.float64) / float(max(1, max_start)))[:, None]

    # 3 distinct realistic repetitive boilerplate stub templates (50% of pool!)
    spam_templates = [
        (
            "# AUTO-GENERATED LEGACY COMPATIBILITY STUB (DO NOT EDIT)\n"
            "def _legacy_noop_adapter(ctx, payload=None, *args, **kwargs):\n"
            "    \"\"\"Deprecated passthrough shim kept for ABI compatibility.\"\"\"\n"
            "    if payload is None:\n"
            "        return None\n"
            "    return None\n\n"
        ) * 14,
        (
            "# DEPRECATED TELEMETRY NULL SINK (AUTOGEN v0.0)\n"
            "class _NullMetricSink:\n"
            "    def record(self, key, value=0):\n"
            "        return False\n"
            "    def flush(self):\n"
            "        return False\n\n"
        ) * 16,
        (
            "# GENERATED EMPTY REGISTRY PLACEHOLDER\n"
            "EMPTY_REGISTRY_TABLE = {\n"
            "    'status': 'disabled', 'code': 0, 'retries': 0, 'flags': 0,\n"
            "}\n"
            "def get_empty_registry():\n"
            "    return EMPTY_REGISTRY_TABLE\n\n"
        ) * 15,
    ]
    spam_toks = [np.array(ds.tokenizer.encode(t)[: SEQ_LEN + 1], dtype=np.int32) for t in spam_templates]
    x_spam = np.empty((n_spam, SEQ_LEN), dtype=np.int32)
    y_spam = np.empty((n_spam, SEQ_LEN), dtype=np.int32)
    for i in range(n_spam):
        st = spam_toks[i % len(spam_toks)]
        x_spam[i] = st[:SEQ_LEN]
        y_spam[i] = st[1 : SEQ_LEN + 1]
    pos_spam = rng.uniform(0.0, 1.0, size=(n_spam, 1))

    X = np.concatenate([x_clean, x_spam], axis=0)
    Y = np.concatenate([y_clean, y_spam], axis=0)
    P = np.concatenate([pos_clean, pos_spam], axis=0)
    is_spam = np.concatenate([np.zeros(n_clean, dtype=np.bool_), np.ones(n_spam, dtype=np.bool_)])
    perm = rng.permutation(X.shape[0])
    return X[perm], Y[perm], P[perm], is_spam[perm]


def train_group_b_curation(
    ds: Stage2PythonDataset,
    val_batches: list[tuple[np.ndarray, np.ndarray]],
    steps: int = 800,
    max_lr: float = 6e-4,
) -> list[dict[str, float | str]]:
    """Per-bucket Appendix B Matroid Curation on 50%-spam-flooded real Python at 43.0M 12L scale."""
    g = get_gpu()
    assert g is not None
    X_pool, Y_pool, P_pool, is_spam = _build_spam_flooded_python_pool(ds)
    n_pool = X_pool.shape[0]
    results: list[dict[str, float | str]] = []

    for use_curator in (False, True):
        label = (
            "9. TORUS SL INT4 + App.B Curator (50% Spam)"
            if use_curator
            else "8. Uniform Random SL INT4 (50% Spam Pool)"
        )
        rng = np.random.default_rng(909)
        curator = AppendixBBatchCurator(VOCAB_SIZE, sketch_dim=32, seed=42) if use_curator else None
        model = make_model(split_lattice=True, bits=4, deadzone=DEADZONE)
        opt = AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.05, max_grad_norm=1.0)

        print(f"\n>>> Training [{label}] ({steps} steps = {steps*TOK_PER_STEP/1e6:.2f}M tok)", flush=True)
        t0 = time.perf_counter()
        spam_chosen = 0
        total_chosen = 0
        curate_sec = 0.0
        for step in range(steps):
            if use_curator and curator is not None:
                cand_idx = rng.integers(0, n_pool, size=BATCH_SIZE * 3)  # 48 -> select 16
                tc0 = time.perf_counter()
                x, y, sel_rel, _ = curator.select_batch(
                    X_pool[cand_idx], Y_pool[cand_idx], P_pool[cand_idx],
                    batch_size=BATCH_SIZE, vol_weight=1.0, spatial_weight=0.10,
                )
                curate_sec += time.perf_counter() - tc0
                chosen_global = cand_idx[sel_rel]
            else:
                chosen_global = rng.integers(0, n_pool, size=BATCH_SIZE)
                x = X_pool[chosen_global]
                y = Y_pool[chosen_global]
            spam_chosen += int(np.sum(is_spam[chosen_global]))
            total_chosen += BATCH_SIZE

            lr = wsd_lr(step, steps, max_lr=max_lr, min_lr=3e-5, warmup_steps=50, decay_frac=0.20)
            model.zero_grad()
            lv, lt = model.forward_loss(x, y)
            lt.backward()
            gn = opt.step(lr)
            if (step + 1) % 200 == 0 or step == 0:
                g.synchronize()
                tok_s = ((step + 1) * TOK_PER_STEP) / max(1e-6, time.perf_counter() - t0)
                print(
                    f"    step {step+1:4d}/{steps} | loss={lv:.3f} | gn={gn:.2f} | "
                    f"spam_in_batch={100.0*spam_chosen/total_chosen:4.1f}% | {tok_s:6.0f} tok/s",
                    flush=True,
                )
        g.synchronize()
        train_sec = time.perf_counter() - t0
        tok_s = (steps * TOK_PER_STEP) / max(1e-6, train_sec)
        spam_pct = 100.0 * spam_chosen / max(1, total_chosen)
        val_ppl = eval_val_ppl(model, val_batches)
        ast_pct, nt_ast_pct, _ = eval_real_python_ast(model, ds.tokenizer, ds.func_prompts[:30])
        print(
            f"  [DONE] {label:<44s} | Val PPL={val_ppl:6.2f} | AST={ast_pct:5.1f}% (NT={nt_ast_pct:5.1f}%) | "
            f"Spam={spam_pct:4.1f}% | Curate={curate_sec:.2f}s | {tok_s:6.0f} tok/s",
            flush=True,
        )
        results.append({
            "label": label,
            "val_py_ppl": round(val_ppl, 3),
            "ast_pct": round(ast_pct, 1),
            "nt_ast_pct": round(nt_ast_pct, 1),
            "spam_pct": round(spam_pct, 1),
            "curate_sec": round(curate_sec, 2),
            "tok_s": round(tok_s, 0),
            "train_sec": round(train_sec, 1),
        })
        del opt, model
        gc.collect()
        g.empty_cache()
    return results


def _make_rtn_kv_compressor(bits: int):
    qmax = float((1 << (bits - 1)) - 1)

    def _fn(kv_txd: np.ndarray) -> np.ndarray:
        arr = kv_txd.astype(np.float32, copy=False)
        mx = np.max(np.abs(arr), axis=1, keepdims=True)
        sc = np.where(mx > 1e-12, mx / qmax, 1.0)
        q = np.clip(np.rint(arr / sc), -qmax, qmax)
        return (q * sc).astype(np.float32)

    return _fn


def run_flagship_polish_and_systems(
    ds: Stage2PythonDataset,
    val_batches: list[tuple[np.ndarray, np.ndarray]],
    base_ckpt_path: Path,
    extra_steps: int = 1600,
) -> dict[str, object]:
    """Continue 43.0M TORUS Split-Lattice INT4 to 16.0M real Python tokens & run [P1]-[P4]."""
    g = get_gpu()
    assert g is not None
    model = make_model(split_lattice=True, bits=4, deadzone=DEADZONE)
    load_checkpoint(model, base_ckpt_path)

    # Advance streaming loader with a fresh deterministic seed for epoch 2 continuation
    loader = ShardedTokenLoader(ds.train_tokens, seq_len=SEQ_LEN, batch_size=BATCH_SIZE, seed=4096)
    opt = AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.05, max_grad_norm=1.0)

    print(
        f"\n================ FLAGSHIP POLISH: 43.0M 12L TORUS Split-Lattice INT4 "
        f"(+{extra_steps} steps -> 2600 total = 15.97M real Python tok) ================",
        flush=True,
    )
    t0 = time.perf_counter()
    for step in range(extra_steps):
        x, y = loader.next_batch()
        lr = wsd_lr(step, extra_steps, max_lr=4e-4, min_lr=2e-5, warmup_steps=40, decay_frac=0.30)
        model.zero_grad()
        lv, lt = model.forward_loss(x, y)
        lt.backward()
        gn = opt.step(lr)
        if (step + 1) % 400 == 0 or step == 0:
            g.synchronize()
            tok_s = ((step + 1) * TOK_PER_STEP) / max(1e-6, time.perf_counter() - t0)
            print(
                f"    polish {step+1:4d}/{extra_steps} | loss={lv:.3f} | gn={gn:.2f} | lr={lr:.1e} | {tok_s:6.0f} tok/s",
                flush=True,
            )
    g.synchronize()
    polish_sec = time.perf_counter() - t0
    del opt
    gc.collect()
    g.empty_cache()

    flagship_ckpt = CKPT_DIR / "stage2_torus_43m_int4_python.npz"
    save_checkpoint(model, flagship_ckpt)
    ckpt_mb = flagship_ckpt.stat().st_size / 1e6
    val_ppl = eval_val_ppl(model, val_batches)
    st = model.weight_outlier_stats()
    print(
        f"\n  [FLAGSHIP SAVED] {flagship_ckpt.name} ({ckpt_mb:.2f} MB) | "
        f"Val PPL={val_ppl:.3f} | max/std={st['max_over_std']:.2f} | kurt={st['mean_kurtosis']:.2f} | "
        f"K={st['k_nnz_pct']:.2f}% | polish={polish_sec:.1f}s",
        flush=True,
    )

    # [P1] Objective 60-Function Strictly Held-Out Real Python AST Evaluation + Live Samples
    print("\n--- [P1] Live Real Python Function Completions (60 Strictly Unseen Stdlib Functions) ---", flush=True)
    ast60, nt_ast60, samples60 = eval_real_python_ast(model, ds.tokenizer, ds.func_prompts, max_new_tokens=96)
    print(f"  60-Function Held-Out AST Validity: {ast60:.1f}% ({int(round(ast60*0.6))}/60) | Non-Trivial Executable AST: {nt_ast60:.1f}%", flush=True)

    # Pick 4 diverse non-trivial valid functions from distinct stdlib modules to print verbatim!
    shown_mods: set[str] = set()
    shown_samples: list[dict[str, str | bool]] = []
    for p, src, ok, nt in samples60:
        if ok and nt and p.module_name not in shown_mods and len(src.splitlines()) >= 4:
            shown_mods.add(p.module_name)
            shown_samples.append({"module": p.module_name, "func": p.func_name, "ast_ok": ok, "source": src.strip()})
            print(f"\n  [Sample {len(shown_samples)} | {p.module_name} :: {p.func_name} | ast.parse=PASS]")
            for ln in src.strip().splitlines()[:12]:
                print("    " + ln)
            if len(shown_samples) >= 4:
                break

    # [P2] Live 12-Layer T=384 KV-Cache Compression on Held-Out Real Python PPL
    print("\n--- [P2] Live 12-Layer T=384 KV-Cache Compression on Held-Out Real Python PPL ---", flush=True)
    # Use 8 unseen T=384 windows (3,072 unseen tokens x 24 K/V matrices = 192 live KV compressions!)
    kv_x, kv_y = val_batches[0][0][:8], val_batches[0][1][:8]
    kv_results: list[dict[str, float | str]] = []

    ppl_fp32 = math.exp(min(20.0, model.eval_loss(kv_x, kv_y, kv_compressor=None)))
    print(f"  FP32 Uncompressed KV-Cache       | 32.00 bpw ( 1.0x) | K_nnz=  0.0 | Val PPL={ppl_fp32:6.3f}", flush=True)
    kv_results.append({"name": "FP32 Uncompressed", "bpw": 32.0, "comp_x": 1.0, "k_nnz": 0.0, "ppl": round(ppl_fp32, 3)})

    for b_rtn in (4, 3, 2):
        ppl_r = math.exp(min(20.0, model.eval_loss(kv_x, kv_y, kv_compressor=_make_rtn_kv_compressor(b_rtn))))
        print(
            f"  Control RTN INT{b_rtn} KV-Cache        | {b_rtn:5.2f} bpw ({32.0/b_rtn:4.1f}x) | "
            f"K_nnz=  0.0 | Val PPL={ppl_r:6.3f} (delta={ppl_r - ppl_fp32:+.3f})",
            flush=True,
        )
        kv_results.append({
            "name": f"Control RTN INT{b_rtn}", "bpw": float(b_rtn), "comp_x": round(32.0 / b_rtn, 2),
            "k_nnz": 0.0, "ppl": round(ppl_r, 3),
        })

    for rank_kv in (24, 40):
        kvc = TwoErrorKVCache(rank=rank_kv, factor_bits=8, deadzone=0.85)
        nnzs: list[int] = []
        bpws: list[float] = []

        def _torus_kv(mat: np.ndarray, _kvc=kvc, _nnzs=nnzs, _bpws=bpws) -> np.ndarray:
            rec, nnz, bpw = _kvc.compress_and_reconstruct(mat)
            _nnzs.append(nnz)
            _bpws.append(bpw)
            return rec

        ppl_t = math.exp(min(20.0, model.eval_loss(kv_x, kv_y, kv_compressor=_torus_kv)))
        avg_nnz = float(np.mean(nnzs))
        avg_bpw = float(np.mean(bpws))
        print(
            f"  TORUS TwoErrorKVCache (r={rank_kv:2d},b=8) | {avg_bpw:5.2f} bpw ({32.0/avg_bpw:4.1f}x) | "
            f"K_nnz={avg_nnz:5.1f} | Val PPL={ppl_t:6.3f} (delta={ppl_t - ppl_fp32:+.3f})",
            flush=True,
        )
        kv_results.append({
            "name": f"TORUS TwoErrorKVCache (r={rank_kv})", "bpw": round(avg_bpw, 2),
            "comp_x": round(32.0 / avg_bpw, 2), "k_nnz": round(avg_nnz, 1), "ppl": round(ppl_t, 3),
        })

    # [P3] Live On-GPU @verify(crt, probes=6) SDC Audit on Trained Layer-6 1536x512 MLP Projection
    print("\n--- [P3] Live On-GPU @verify(crt, probes=6) SDC Audit (Layer-6 1536x512 MLP Projection) ---", flush=True)
    w_mid = model.blocks[6].mlp.w_gate.weight.numpy()  # (1536, 512)
    rng_crt = np.random.default_rng(314)
    A_int = np.rint(w_mid * 256.0).astype(np.int64)              # (1536, 512)
    B_int = rng_crt.integers(-64, 65, size=(512, 256), dtype=np.int64)
    C_int = A_int @ B_int
    dA = g.from_numpy(A_int, np.int64)
    dB = g.from_numpy(B_int, np.int64)
    dC = g.from_numpy(C_int, np.int64)
    g.synchronize()
    tcrt0 = time.perf_counter()
    ok_clean = g.crt_verify_matmul_gpu(dA, dB, dC, 1536, 512, 256, n_probes=6)
    g.synchronize()
    crt_ms = 1000.0 * (time.perf_counter() - tcrt0)
    C_bit = C_int.copy(); C_bit[777, 123] += 1
    ok_bit = g.crt_verify_matmul_gpu(dA, dB, g.from_numpy(C_bit, np.int64), 1536, 512, 256, n_probes=6)
    C_p1 = C_int.copy(); C_p1[777, 123] += 1000003
    ok_p1 = g.crt_verify_matmul_gpu(dA, dB, g.from_numpy(C_p1, np.int64), 1536, 512, 256, n_probes=6)
    print(
        f"  Layer-6 1536x512 @ 512x256 GPU @verify(crt): clean={ok_clean} | 1-bit_caught={not ok_bit} | "
        f"PRIME_1_caught={not ok_p1} | latency={crt_ms:.3f} ms",
        flush=True,
    )
    assert ok_clean and (not ok_bit) and (not ok_p1)

    # [P4] Live Appendix A Lemma A.4 F_251 Erasure Recovery of the Full ~172 MB Checkpoint (2/6 Shards Wiped!)
    print("\n--- [P4] Live Appendix A F_251 Erasure Recovery of Full ~172 MB 43M Checkpoint (2/6 Wiped) ---", flush=True)
    te0 = time.perf_counter()
    shards, orig_nb, G_mat = save_erasure_coded_checkpoint(model, k=4, m=6)
    enc_ms = 1000.0 * (time.perf_counter() - te0)
    shards_corrupt = shards.copy()
    shards_corrupt[[1, 4], :] = 0  # Wipe 2 of 6 shards completely!
    alive_mask = ((1 << 6) - 1) ^ (1 << 1) ^ (1 << 4)

    m_rec = make_model(split_lattice=True, bits=4, deadzone=DEADZONE)
    tr0 = time.perf_counter()
    recover_erasure_coded_checkpoint(m_rec, shards_corrupt, orig_nb, G_mat, alive_mask)
    rec_ms = 1000.0 * (time.perf_counter() - tr0)

    max_diff = max(
        float(np.max(np.abs(p1.numpy() - p2.numpy())))
        for p1, p2 in zip(model.parameters(), m_rec.parameters())
    )
    ppl_rec = eval_val_ppl(m_rec, val_batches)
    print(
        f"  Checkpoint={orig_nb/1e6:.2f} MB | Encode={enc_ms:.1f} ms | Recover (2/6 wiped)={rec_ms:.1f} ms | "
        f"max_weight_diff={max_diff:.1e} | Val PPL={ppl_rec:.3f} (orig={val_ppl:.3f})",
        flush=True,
    )
    assert max_diff == 0.0

    del m_rec, model, shards, shards_corrupt
    gc.collect()
    g.empty_cache()

    return {
        "flagship_ckpt": str(flagship_ckpt),
        "ckpt_mb": round(ckpt_mb, 2),
        "flagship_val_ppl": round(val_ppl, 3),
        "flagship_ast60_pct": round(ast60, 1),
        "flagship_nt_ast60_pct": round(nt_ast60, 1),
        "flagship_outliers": {k: round(v, 3) for k, v in st.items()},
        "samples": shown_samples,
        "kv_cache": kv_results,
        "crt_audit": {"clean": ok_clean, "bit_caught": not ok_bit, "p1_caught": not ok_p1, "ms": round(crt_ms, 3)},
        "erasure": {
            "mb": round(orig_nb / 1e6, 2), "encode_ms": round(enc_ms, 1),
            "recover_ms": round(rec_ms, 1), "max_diff": max_diff, "ppl_rec": round(ppl_rec, 3),
        },
    }


def main() -> None:
    t_start = time.perf_counter()
    g = get_gpu()
    assert g is not None, "RTX 5080 Blackwell GPU required"
    ds = build_stage2_python_dataset(vocab_size=VOCAB_SIZE)
    val_batches = _build_val_windows(ds.val_tokens, n_batches=4)

    print("========================================================================================", flush=True)
    print(f"STAGE 2: 43.0M 12-LAYER TORUS-CODE LLM ON REAL PRODUCTION PYTHON ({g.device_name}, {g.arch})", flush=True)
    print(f"Corpus: {ds.stats}", flush=True)
    print("========================================================================================", flush=True)

    # Group A: Controlled 43.0M 12-Layer Quantization Ladder (1000 steps = 6.14M tok each)
    base_int4_ckpt = CKPT_DIR / "stage2_torus_43m_int4_step1000.npz"
    group_a_specs = [
        ("1. Baseline Blackwell BF16 (FP32 wts)", False, 4, DEADZONE, None),
        ("2. Control Plain RTN INT4 STE",         True,  4, 1e9,      None),
        ("3. TORUS Split-Lattice INT4 STE",       True,  4, DEADZONE, base_int4_ckpt),
        ("4. Control Plain RTN INT3 STE",         True,  3, 1e9,      None),
        ("5. TORUS Split-Lattice INT3 STE",       True,  3, DEADZONE, None),
        ("6. Control Plain RTN INT2 Ternary",     True,  2, 1e9,      None),
        ("7. TORUS Split-Lattice INT2 Ternary",   True,  2, DEADZONE, None),
    ]
    group_a_res: list[dict[str, float | str]] = []
    for label, sl, bits, dz, spath in group_a_specs:
        group_a_res.append(
            train_group_a_model(label, ds, val_batches, sl, bits, dz, steps=1000, max_lr=6e-4, save_path=spath)
        )

    print("\n================ GROUP A SUMMARY (43.0M 12L, 6.14M REAL PYTHON TOKENS) ================", flush=True)
    for r in group_a_res:
        print(
            f"  {r['label']:<36s} | PPL={r['val_py_ppl']:6.3f} | AST={r['ast_pct']:5.1f}% (NT={r['nt_ast_pct']:5.1f}%) | "
            f"max/std={r['max_over_std']:5.2f} | K={r['k_nnz_pct']:4.2f}% | {r['tok_s']:6.0f} tok/s",
            flush=True,
        )

    # Group B: Per-Bucket Appendix B Curation on 50%-Spam-Flooded Real Python
    group_b_res = train_group_b_curation(ds, val_batches, steps=800, max_lr=6e-4)

    # Flagship Polish + Full Post-Training Systems Verification [P1]-[P4]
    flagship_res = run_flagship_polish_and_systems(ds, val_batches, base_int4_ckpt, extra_steps=1600)

    total_min = (time.perf_counter() - t_start) / 60.0
    out_json = CKPT_DIR / "stage2_results.json"
    payload = {
        "gpu": f"{g.device_name} ({g.arch})",
        "dataset": ds.stats,
        "group_a": group_a_res,
        "group_b": group_b_res,
        "flagship": flagship_res,
        "total_wall_min": round(total_min, 2),
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== STAGE 2 COMPLETE in {total_min:.2f} min! Saved summary to {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
