"""Stage 2 Blackwell GPU Benchmark: BF16 Tensor Cores + Tiled FlashAttention vs. TF32.

Measures end-to-end forward + backward + AdamW training throughput (`ms/step`, `tok/s`)
on the RTX 5080 (`sm_120`) across three Transformer scales:
  1.  7.3M (Stage 1 scale):  2L, D=512, H=8,  Hid=1536, V=2048, T=512, B=16
  2. 45.1M (Stage 2 target): 12L, D=512, H=8,  Hid=1536, V=2048, T=512, B=16, QK-Norm
  3. 91.2M (Large scale):    12L, D=768, H=12, Hid=2048, V=2048, T=512, B=8,  QK-Norm
"""

from __future__ import annotations

import ctypes
import gc
import time

import numpy as np

from torus.gpu import get_gpu
from torus.nn import AdamW, TorusTransformerLM


def _vram_used_mb(g) -> float:
    try:
        free_b = ctypes.c_size_t(0)
        tot_b = ctypes.c_size_t(0)
        if hasattr(g.cu, "cuMemGetInfo_v2"):
            rc = g.cu.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(tot_b))
            if rc == 0:
                return (tot_b.value - free_b.value) / (1024.0 * 1024.0)
    except Exception:
        pass
    return -1.0


def bench_config(
    label: str,
    n_layers: int,
    dim: int,
    n_heads: int,
    hidden_dim: int,
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    precision: str,
    qk_norm: bool = True,
    split_lattice: bool = False,
    refresh_every: int = 2,
    n_warmup: int = 2,
    n_iters: int = 6,
    profile_breakdown: bool = False,
) -> dict[str, float]:
    g = get_gpu()
    assert g is not None, "RTX 5080 GPU backend required"

    rng = np.random.default_rng(123)
    x = rng.integers(0, vocab_size, size=(batch_size, seq_len), dtype=np.int32)
    y = rng.integers(0, vocab_size, size=(batch_size, seq_len), dtype=np.int32)

    model = TorusTransformerLM(
        vocab_size=vocab_size,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        hidden_dim=hidden_dim,
        split_lattice=split_lattice,
        bits=4,
        deadzone=0.55,
        refresh_every=refresh_every,
        qk_norm=qk_norm,
        device="gpu",
        use_tc=True,
        precision=precision,
        seed=42,
    )
    opt = AdamW(model.parameters(), lr=3e-4, weight_decay=0.05, max_grad_norm=1.0)
    n_params = model.param_count()

    # Warmup
    for _ in range(n_warmup):
        model.zero_grad()
        _, lt = model.forward_loss(x, y)
        lt.backward()
        opt.step()
    g.synchronize()

    vram_mb = _vram_used_mb(g)

    # Timed steps
    fwd_s = 0.0
    bwd_s = 0.0
    opt_s = 0.0
    t0 = time.perf_counter()
    for _ in range(n_iters):
        model.zero_grad()
        if profile_breakdown:
            g.synchronize()
            ta = time.perf_counter()
            _, lt = model.forward_loss(x, y)
            g.synchronize()
            tb = time.perf_counter()
            lt.backward()
            g.synchronize()
            tc = time.perf_counter()
            opt.step()
            g.synchronize()
            td = time.perf_counter()
            fwd_s += tb - ta
            bwd_s += tc - tb
            opt_s += td - tc
        else:
            _, lt = model.forward_loss(x, y)
            lt.backward()
            opt.step()
    g.synchronize()
    dt = time.perf_counter() - t0

    ms_step = 1000.0 * dt / n_iters
    tok_per_step = batch_size * seq_len
    tok_s = tok_per_step / (dt / n_iters)

    res = {
        "params_m": n_params / 1e6,
        "ms_step": ms_step,
        "tok_s": tok_s,
        "vram_mb": vram_mb,
        "fwd_ms": 1000.0 * fwd_s / n_iters if profile_breakdown else 0.0,
        "bwd_ms": 1000.0 * bwd_s / n_iters if profile_breakdown else 0.0,
        "opt_ms": 1000.0 * opt_s / n_iters if profile_breakdown else 0.0,
    }
    print(
        f"  {label:<44s} | {n_params/1e6:5.1f}M | {ms_step:7.2f} ms/step | "
        f"{tok_s:9.0f} tok/s | VRAM={vram_mb:6.0f} MiB"
    )
    if profile_breakdown:
        print(
            f"     -> breakdown: fwd={res['fwd_ms']:.2f} ms | bwd={res['bwd_ms']:.2f} ms | "
            f"adamw={res['opt_ms']:.2f} ms"
        )

    del opt, model
    gc.collect()
    g.empty_cache()
    return res


def main() -> None:
    g = get_gpu()
    assert g is not None
    print(f"=== Stage 2 Blackwell GPU Throughput Benchmark ({g.device_name}, sm_{g.cc_major}{g.cc_minor}) ===\n")

    scales = [
        ("8.9M (2L, D=512, H=8, Hid=1536, B=16, T=512)", 2, 512, 8, 1536, 2048, 16, 512, True),
        ("43.0M (12L, D=512, H=8, Hid=1536, B=16, T=384)", 12, 512, 8, 1536, 2048, 16, 384, True),
        ("43.0M (12L, D=512, H=8, Hid=1536, B=16, T=512)", 12, 512, 8, 1536, 2048, 16, 512, True),
        ("43.0M (12L, D=512, H=8, Hid=1536, B=8, T=1024)", 12, 512, 8, 1536, 2048, 8, 1024, True),
        ("88.1M (12L, D=768, H=12, Hid=2048, B=8, T=512)", 12, 768, 12, 2048, 2048, 8, 512, True),
    ]

    for title, L, D, H, Hid, V, B, T, qkn in scales:
        print(f"--- {title} ---")
        r_tf32 = bench_config("TF32 Tensor Core (FP32 FlashAttn-2)", L, D, H, Hid, V, B, T, "tf32", qkn, False)
        r_bf16 = bench_config(
            "Blackwell BF16 TC + TC FlashAttn-2", L, D, H, Hid, V, B, T, "bf16", qkn, False,
            profile_breakdown=(L == 12 and D == 512),
        )
        r_sl1 = bench_config(
            "BF16 + TC FA2 + Split-Lattice INT4 (ref=1)", L, D, H, Hid, V, B, T, "bf16", qkn, True, refresh_every=1,
        )
        if L == 12 and D == 512:
            min_25m = (25_000_000.0 / r_sl1["tok_s"]) / 60.0
            min_100m = (100_000_000.0 / r_sl1["tok_s"]) / 60.0
            print(f"     -> 43M Split-Lat INT4 (ref=1) ETA: 25M tok = {min_25m:.2f} min | 100M tok = {min_100m:.2f} min")
        spd_bf16 = r_bf16["tok_s"] / r_tf32["tok_s"]
        spd_sl1 = r_sl1["tok_s"] / r_tf32["tok_s"]
        print(f"     => Speedup vs TF32: BF16+TC_FA2 = {spd_bf16:.2f}x | +Split-Lat INT4 = {spd_sl1:.2f}x\n")


if __name__ == "__main__":
    main()
