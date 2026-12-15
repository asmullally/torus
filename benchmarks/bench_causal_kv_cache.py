"""Strictly Causal Block-Wise TwoErrorKVCache Benchmark on 43.0M (T=1024) & 119.6M (T=512) Models.

Eliminates the subtle offline window-SVD subspace leakage present in naive full-window
`(T, D)` evaluation by compressing ONLY completed strictly-past blocks `[0, q*B)` while
keeping the active local block `[q*B, (q+1)*B)` exact in FP32 — 100% mathematically
identical to streaming inference! Benchmarks BOTH pre-RoPE and post-RoPE block compression
against FP32 and strictly causal per-token RTN INT4 / INT3 / INT2.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from torus.nn import (
    CausalBlockKVCompressor,
    TorusTransformerLM,
    TwoErrorKVCache,
    load_checkpoint,
)

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "checkpoints"


def _rtn_per_token_quant(kv_txd: np.ndarray, bits: int) -> np.ndarray:
    """Strictly causal per-token symmetric RTN INT-b quantization (each token t quantized independently)."""
    qmax = float((1 << (bits - 1)) - 1)
    rmax = np.max(np.abs(kv_txd), axis=1, keepdims=True)
    scales = np.where(rmax > 1e-12, rmax / qmax, 1.0)
    q = np.clip(np.rint(kv_txd / scales), -qmax, qmax)
    return (q * scales).astype(np.float32)


def _eval_batches(model: TorusTransformerLM, batches: list[tuple[np.ndarray, np.ndarray]], kv_compressor=None) -> float:
    losses = [model.eval_loss(x, y, kv_compressor=kv_compressor) for x, y in batches]
    return float(math.exp(float(np.mean(losses))))


def _make_fixed_val_batches(tokens: np.ndarray, seq_len: int, n_batches: int, batch_size: int) -> list[tuple[np.ndarray, np.ndarray]]:
    toks = tokens.astype(np.int32, copy=False)
    stride = max(seq_len + 1, (toks.size - seq_len - 1) // max(1, n_batches * batch_size))
    batches: list[tuple[np.ndarray, np.ndarray]] = []
    pos = 0
    for _ in range(n_batches):
        xs, ys = [], []
        for _ in range(batch_size):
            if pos + seq_len + 1 > toks.size:
                pos = 0
            xs.append(toks[pos : pos + seq_len])
            ys.append(toks[pos + 1 : pos + 1 + seq_len])
            pos += stride
        batches.append((np.stack(xs, axis=0), np.stack(ys, axis=0)))
    return batches


def bench_model(
    name: str,
    model: TorusTransformerLM,
    ckpt_path: Path,
    batches: list[tuple[np.ndarray, np.ndarray]],
    block_size: int,
    ranks: list[int],
) -> dict[str, object]:
    load_checkpoint(model, ckpt_path)
    t0 = time.perf_counter()
    fp32_ppl = _eval_batches(model, batches, kv_compressor=None)
    print(f"\n[{name}] FP32 baseline PPL = {fp32_ppl:.3f} (block_size={block_size}, T={batches[0][0].shape[1]})", flush=True)

    rtn_results: dict[str, dict[str, float]] = {}
    for bits in (4, 3, 2):
        ppl = _eval_batches(model, batches, kv_compressor=lambda kv, b=bits: _rtn_per_token_quant(kv, b))
        rtn_results[f"int{bits}"] = {
            "bpw": float(bits),
            "comp_x": round(32.0 / float(bits), 2),
            "ppl": round(ppl, 4),
            "delta_ppl": round(ppl - fp32_ppl, 4),
        }
        print(f"  RTN INT{bits} (causal per-token, {bits:.1f} bpw): PPL = {ppl:.3f} ({ppl - fp32_ppl:+.3f})", flush=True)

    causal_results: dict[str, list[dict[str, float | int]]] = {"pre_rope": [], "post_rope": []}
    for mode_key, post_rope in (("pre_rope", False), ("post_rope", True)):
        for r in ranks:
            kvc = TwoErrorKVCache(rank=r, factor_bits=8, deadzone=0.85)
            comp = CausalBlockKVCompressor(kvc, block_size=block_size, post_rope=post_rope)
            ppl = _eval_batches(model, batches, kv_compressor=comp)
            st = comp.summary()
            row: dict[str, float | int] = {
                "rank": r,
                "block_size": block_size,
                "past_bpw": st["past_bpw"],
                "past_comp_x": st["past_comp_x"],
                "total_bpw": st["total_bpw"],
                "total_comp_x": st["total_comp_x"],
                "avg_k_nnz_per_block": st["avg_k_nnz_per_block"],
                "ppl": round(ppl, 4),
                "delta_ppl": round(ppl - fp32_ppl, 4),
            }
            causal_results[mode_key].append(row)
            print(
                f"  CausalBlock[{mode_key:<9s}] r={r:2d} B={block_size} | "
                f"past={st['past_bpw']:5.2f} bpw ({st['past_comp_x']:4.1f}x) | "
                f"tot={st['total_bpw']:5.2f} bpw ({st['total_comp_x']:4.1f}x) | "
                f"PPL={ppl:.3f} ({ppl - fp32_ppl:+.3f})",
                flush=True,
            )

    return {
        "model": name,
        "seq_len": int(batches[0][0].shape[1]),
        "n_eval_sequences": int(sum(x.shape[0] for x, _ in batches)),
        "block_size": block_size,
        "fp32_ppl": round(fp32_ppl, 4),
        "rtn_per_token": rtn_results,
        "causal_block_two_error": causal_results,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    # 1. Stage 3 43.0M T=1024 Python Flagship
    val_s3 = np.load(CKPT_DIR / "stage2_cache" / "val_tokens_v2048.npy")
    batches_43m = _make_fixed_val_batches(val_s3, seq_len=1024, n_batches=4, batch_size=2)
    m43 = TorusTransformerLM(
        vocab_size=2048, dim=512, n_layers=12, n_heads=8, hidden_dim=1536,
        split_lattice=True, bits=4, deadzone=0.65, refresh_every=1,
        qk_norm=True, device="gpu", use_tc=True, precision="bf16", seed=2026,
    )
    res_43m = bench_model(
        "TORUS-43M-T1024-Python",
        m43,
        CKPT_DIR / "stage3_torus_43m_t1024_int4_python.npz",
        batches_43m,
        block_size=128,
        ranks=[16, 24, 32, 48],
    )
    (CKPT_DIR / "stage3_causal_kv_results.json").write_text(json.dumps(res_43m, indent=2), encoding="utf-8")

    # 2. Stage 4 119.6M T=512 Multi-Language 2.2-Epoch Flagship (Python val shard)
    val_s4 = np.load(CKPT_DIR / "stage4_cache" / "val_python_v4096.npy")
    batches_120m = _make_fixed_val_batches(val_s4, seq_len=512, n_batches=4, batch_size=2)
    m120 = TorusTransformerLM(
        vocab_size=4096, dim=768, n_layers=12, n_heads=12, hidden_dim=3072,
        split_lattice=True, bits=4, deadzone=0.65, refresh_every=1,
        qk_norm=True, device="gpu", use_tc=True, precision="bf16", seed=2026,
    )
    res_120m = bench_model(
        "TORUS-120M-T512-MultiLang",
        m120,
        CKPT_DIR / "stage4_torus_120m_int4_multilang.npz",
        batches_120m,
        block_size=128,
        ranks=[16, 24, 32, 48],
    )
    (CKPT_DIR / "stage4_causal_kv_results.json").write_text(json.dumps(res_120m, indent=2), encoding="utf-8")
    print("\nSaved stage3_causal_kv_results.json and stage4_causal_kv_results.json!", flush=True)


if __name__ == "__main__":
    main()
