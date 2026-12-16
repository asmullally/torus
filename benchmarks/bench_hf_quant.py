#!/usr/bin/env python3
"""Phase 1 Standardized HF / GQA Quantization & Blackwell Systems Benchmark.

Measures, in an isolated process per quantization config (so `cuMemGetInfo_v2`
peak VRAM is completely uncontaminated by prior allocations):
  1. Full binary-MiB weight & KV-cache breakdown + `cuMemGetInfo_v2` delta/peak.
  2. Standard WikiText-2 perplexity (non-overlapping `window=2048` or strided `stride=512`).
  3. TTFT (Time To First Token) at prompt lengths 128, 512, 2048 (median over 5 runs).
  4. Sustained batch-1 decode throughput (`tok/s`, median & IQR over 5 runs, 128 tokens)
     at KV prefix lengths 128, 512, 2048, plus achieved % of peak GPU bandwidth.
  5. Optional prompt sanity check (greedy text generation) and logit parity vs BF16.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

# Ensure local torus checkout is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torus.hf_infer import HfInferenceEngine


def eval_wikitext_ppl(
    eng: HfInferenceEngine,
    tokens: np.ndarray,
    window: int = 2048,
    stride: int = 2048,
    max_tokens: int = 0,
) -> dict[str, float | int]:
    """Evaluate exact perplexity on a 1D token array (both full-window and llama.cpp second-half)."""
    toks = tokens[:max_tokens] if max_tokens > 0 else tokens
    n = int(toks.size)
    t0 = time.perf_counter()
    if stride == window:
        tot_a = tot_h = 0.0
        cnt_a = cnt_h = 0
        for begin in range(0, n - 1, window):
            end = min(begin + window, n)
            if end - begin < window:
                break  # Drop trailing partial chunk to match GPTQ/AWQ & llama-perplexity exactly
            na, ca, nh, ch = eng.eval_window_nll_both(toks[begin:end])
            tot_a += na
            cnt_a += ca
            tot_h += nh
            cnt_h += ch
        elapsed = time.perf_counter() - t0
        return {
            "ppl_full_window": round(math.exp(tot_a / max(1, cnt_a)), 4),
            "tokens_scored_full": cnt_a,
            "ppl_second_half_llama": round(math.exp(tot_h / max(1, cnt_h)), 4),
            "tokens_scored_half": cnt_h,
            "elapsed_sec": round(elapsed, 2),
            "eval_tok_s": round(cnt_a / max(1e-6, elapsed), 1),
        }
    tot_nll = 0.0
    tot_cnt = 0
    prev_end = 0
    for begin in range(0, n, stride):
        end = min(begin + window, n)
        if end - begin < 2:
            break
        score_start = 1 if prev_end == 0 else max(1, prev_end - begin)
        if score_start >= (end - begin):
            break
        nll, cnt = eng.eval_window_nll(toks[begin:end], score_start=score_start)
        tot_nll += nll
        tot_cnt += cnt
        prev_end = end
        if end == n:
            break
    elapsed = time.perf_counter() - t0
    return {
        "ppl_full_window": round(math.exp(tot_nll / max(1, tot_cnt)), 4),
        "tokens_scored_full": tot_cnt,
        "elapsed_sec": round(elapsed, 2),
        "eval_tok_s": round(tot_cnt / max(1e-6, elapsed), 1),
    }


def bench_ttft_and_decode(
    eng: HfInferenceEngine,
    tokens: np.ndarray,
    prompt_lens: tuple[int, ...] = (128, 512, 1024, 2048),
    gen_tokens: int = 128,
    repeats: int = 5,
) -> dict[str, object]:
    ttft_ms: dict[str, dict[str, float]] = {}
    decode_tps: dict[str, dict[str, float]] = {}

    for plen in prompt_lens:
        if plen + gen_tokens + 2 > eng.max_seq_len:
            continue
        prompt = tokens[:plen]
        first_tok = int(tokens[plen])
        # Warmup
        eng.reset_cache()
        eng.prefill(prompt, return_last_logits=True)
        eng.decode_greedy_burst(first_tok, min(16, gen_tokens))

        t_runs: list[float] = []
        d_burst_runs: list[float] = []
        d_step_runs: list[float] = []
        for _ in range(repeats):
            eng.reset_cache()
            t0 = time.perf_counter()
            eng.prefill(prompt, return_last_logits=True)
            t_runs.append((time.perf_counter() - t0) * 1e3)

            t1 = time.perf_counter()
            eng.decode_greedy_burst(first_tok, gen_tokens)
            dt_b = time.perf_counter() - t1
            d_burst_runs.append(gen_tokens / dt_b)

            # Streaming decode (copies logits back to host every token via CUDA Graph)
            eng.cur_pos = plen
            cur = first_tok
            n_st = min(64, gen_tokens)
            t2 = time.perf_counter()
            for _s in range(n_st):
                lg = eng.decode_step(cur)
                cur = int(np.argmax(lg))
            dt_s = time.perf_counter() - t2
            d_step_runs.append(n_st / dt_s)

        t_runs.sort()
        d_burst_runs.sort()
        d_step_runs.sort()
        ttft_ms[str(plen)] = {
            "median_ms": round(statistics.median(t_runs), 2),
            "min_ms": round(t_runs[0], 2),
            "prefill_tok_s": round(plen / (statistics.median(t_runs) * 1e-3), 1),
        }
        decode_tps[str(plen)] = {
            "burst_median_tok_s": round(statistics.median(d_burst_runs), 1),
            "burst_iqr_tok_s": round(d_burst_runs[-2] - d_burst_runs[1], 1) if len(d_burst_runs) >= 4 else 0.0,
            "stream_median_tok_s": round(statistics.median(d_step_runs), 1),
        }
    return {"ttft_ms": ttft_ms, "decode_tps": decode_tps}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--tokens-npy", type=Path, required=True)
    ap.add_argument("--mode", choices=("bf16", "rtn_row_int4", "grouped_int4", "split_lattice_int4", "sl_v2_int4", "sl_v2_int3", "sl_v2_int2"), required=True)
    ap.add_argument("--group-size", type=int, default=32)
    ap.add_argument("--asymmetric", action="store_true")
    ap.add_argument("--deadzone", type=float, default=0.65)
    ap.add_argument("--outlier-pct", type=float, default=0.01)
    ap.add_argument("--mse-clip", action="store_true")
    ap.add_argument("--hess-npz", type=Path, default=None)
    ap.add_argument("--embed-mode", choices=("bf16", "q8_0", "q6_0", "grouped_int4", "grouped_int4_asym"), default="bf16")
    ap.add_argument("--head-mode", choices=("bf16", "q8_0", "q6_0", "grouped_int4", "grouped_int4_asym"), default=None)
    ap.add_argument("--quantize-lm-head", action="store_true")
    ap.add_argument("--group-map", type=str, default=None, help="Comma-separated proj=int, e.g. q=32,k=32,v=16,o=32,gate=64,up=64,down=16")
    ap.add_argument("--k-map", type=str, default=None, help="Comma-separated proj=float outlier fractions, e.g. v=0.02,down=0.025,gate=0,up=0")
    ap.add_argument("--bits-map", type=str, default=None, help="Comma-separated proj=int bit-widths for sl_v2, e.g. v=4,down=4,gate=3,up=3")
    ap.add_argument("--kv-mode", choices=("bf16", "kivi_int4", "kivi_4_2", "kivi_int2", "sl_kv_factored"), default="bf16")
    ap.add_argument("--kv-k-gs", type=int, default=None)
    ap.add_argument("--kv-v-gs", type=int, default=None)
    ap.add_argument("--kv-rank", type=int, default=16)
    ap.add_argument("--kv-sp-max", type=int, default=328)
    ap.add_argument("--num-kv-splits", type=int, default=32)
    ap.add_argument("--max-seq-len", type=int, default=2560)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--stride", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=0, help="0 = full WikiText-2 test split")
    ap.add_argument("--save-logits", type=Path, default=None)
    ap.add_argument("--ref-logits", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--skip-speed", action="store_true")
    ap.add_argument("--skip-ppl", action="store_true")
    args = ap.parse_args()

    def _parse_map(spec: str | None, cast):
        if not spec:
            return None
        out = {}
        for item in spec.split(","):
            item = item.strip()
            if not item:
                continue
            k, v = item.split("=", 1)
            out[k.strip()] = cast(v.strip())
        return out

    tokens = np.load(args.tokens_npy).astype(np.int32)
    eng = HfInferenceEngine(
        args.model_dir,
        mode=args.mode,
        max_seq_len=args.max_seq_len,
        group_size=args.group_size,
        asymmetric=args.asymmetric,
        deadzone=args.deadzone,
        outlier_pct=args.outlier_pct,
        mse_clip=args.mse_clip,
        hess_npz=args.hess_npz,
        embed_mode=args.embed_mode,
        head_mode=args.head_mode,
        quantize_lm_head=args.quantize_lm_head,
        group_size_map=_parse_map(args.group_map, int),
        outlier_pct_map=_parse_map(args.k_map, float),
        bits_map=_parse_map(args.bits_map, int),
        kv_mode=args.kv_mode,
        kv_k_gs=args.kv_k_gs,
        kv_v_gs=args.kv_v_gs,
        kv_rank=args.kv_rank,
        kv_sp_max=args.kv_sp_max,
        num_kv_splits=args.num_kv_splits,
    )
    try:
        # Optional logit parity check on first 128 tokens
        parity: dict[str, float] = {}
        if args.save_logits is not None or args.ref_logits is not None:
            eng.reset_cache()
            lg = eng.prefill(tokens[:128], return_last_logits=True)
            assert lg is not None
            if args.save_logits is not None:
                np.save(args.save_logits, lg)
            if args.ref_logits is not None and args.ref_logits.exists():
                ref = np.load(args.ref_logits)
                parity = {
                    "cos_sim_vs_ref": round(float(np.dot(lg, ref) / (np.linalg.norm(lg) * np.linalg.norm(ref) + 1e-12)), 6),
                    "max_abs_diff_vs_ref": round(float(np.max(np.abs(lg - ref))), 4),
                    "top1_match": float(int(np.argmax(lg)) == int(np.argmax(ref))),
                }

        wt2 = {} if args.skip_ppl else eval_wikitext_ppl(
            eng, tokens, window=args.window, stride=args.stride, max_tokens=args.max_tokens
        )
        speed = {} if args.skip_speed else bench_ttft_and_decode(eng, tokens)
        mem = eng.memory_breakdown()

        # Estimate effective GDDR7 memory bandwidth at plen=512 (bytes of weights + active KV read per token)
        c = eng.cfg
        kv_read_512 = (2 * c.n_layers * c.n_kv_heads * (512 + 64) * c.head_dim * 2) / max(1.0, float(mem.get("kv_compression_ratio", 1.0)))
        bytes_per_tok = mem["total_weights_mib"] * (1024.0 * 1024.0) + kv_read_512
        # If lm_head is quantized separately, tok_emb (445 MiB) is NOT fully read per decode step (only 1 row!)
        if not mem["embed_tied_with_head"]:
            bytes_per_tok -= mem["embed_and_norm_mib"] * (1024.0 * 1024.0)
        bw_512 = 0.0
        if "decode_tps" in speed and "512" in speed["decode_tps"]:
            tps = speed["decode_tps"]["512"]["burst_median_tok_s"]
            bw_512 = (bytes_per_tok * tps) / 1e9

        res = {
            "model": args.model_dir.name,
            "gpu": eng.gpu.device_name,
            "arch": eng.gpu.compiled_arch,
            "config": {
                "mode": args.mode,
                "group_size": args.group_size,
                "asymmetric": args.asymmetric,
                "deadzone": args.deadzone,
                "outlier_pct": args.outlier_pct,
                "mse_clip": args.mse_clip,
                "hess_npz": str(args.hess_npz) if args.hess_npz else None,
                "embed_mode": eng.embed_mode,
                "head_mode": eng.head_mode,
                "group_size_map": dict(eng.group_size_map),
                "outlier_pct_map": dict(eng.outlier_pct_map),
                "bits_map": dict(eng.bits_map),
                "kv_mode": eng.kv_mode,
                "kv_k_gs": eng.kv_k_gs,
                "kv_v_gs": eng.kv_v_gs,
                "kv_rank": eng.kv_rank,
                "kv_sp_max": eng.kv_sp_max,
                "quantize_lm_head": args.quantize_lm_head,
                "window": args.window,
                "stride": args.stride,
            },
            "memory": mem,
            "wikitext2": wt2,
            "parity": parity,
            "speed": speed,
            "eff_bandwidth_gb_s_at_512": round(bw_512, 1),
            "pct_of_960_gbs": round(100.0 * bw_512 / 960.0, 1),
        }
        print(json.dumps(res, indent=2))
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    finally:
        eng.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
