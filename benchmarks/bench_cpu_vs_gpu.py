"""Head-to-Head Benchmark: TORUS v3 Zen 5 CPU (AVX-512+OpenMP) vs. RTX 5080 Blackwell GPU.

Benchmarks the complete TORUS v3 AI stack before building our first full model:
  1. GEMM Throughput (512..4096): CPU FP32 vs. RTX 5080 FP32 vs. Blackwell TF32 Tensor Cores
  2. Transformer Primitives (Fwd+Bwd): RMSNorm, SwiGLU, Online Causal FlashAttention, CrossEntropy, AdamW
  3. ATG-Native GPU Kernels: Sec 8.2 Signed-Perm vs. GPU FWHT, Split-Lattice INT4, On-GPU @verify(crt)
  4. Full End-to-End Transformer Training Steps (Fwd + Bwd + AdamW, tokens/sec):
     - 10M-param 6-layer LM (CPU vs. RTX 5080 TF32 vs. RTX 5080 Split-Lattice INT4 STE)
     - ~85M-param 12-layer GPT-2-scale LM on RTX 5080 Blackwell GPU!
"""

from __future__ import annotations

import ctypes
import time

import numpy as np

from torus.gpu import get_gpu
from torus.nn import (
    AdamW,
    SplitLatticeLinear,
    Tensor,
    TorusTransformerLM,
    _f32p,
    _get_cpu_ai_lib,
    causal_attention,
    cross_entropy_loss,
    rmsnorm,
    swiglu,
)


def _bench_cpu_ms(fn, reps: int = 5, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts))


def _bench_gpu_ms(gpu, fn, reps: int = 10, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    gpu.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        gpu.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts))


def run_benchmark() -> None:
    gpu = get_gpu()
    assert gpu is not None, "RTX 5080 GPU backend not available"
    cpu_lib = _get_cpu_ai_lib()
    rng = np.random.default_rng(2026)

    print("=" * 92)
    print(f"  TORUS v3 AI STACK BENCHMARK — AMD Ryzen 9 9900X (AVX-512) vs. {gpu.device_name} ({gpu.arch}, {gpu.sm_count} SMs)")
    print("=" * 92)

    # =========================================================================
    # 1. GEMM Throughput (CPU AVX-512 vs. GPU Exact FP32 vs. GPU TF32 Tensor Cores)
    # =========================================================================
    print("\n[1] GEMM THROUGHPUT (M=K=N): Zen 5 AVX-512 vs. Blackwell Exact FP32 vs. TF32 Tensor Cores")
    print("-" * 92)
    print(f"{'Size':10s} | {'CPU FP32':>10s} | {'CPU GFLOP/s':>11s} | {'GPU FP32':>9s} | {'GPU TF32 TC':>11s} | {'TC TFLOP/s':>10s} | {'GPU/CPU':>8s}")
    print("-" * 92)
    for sz in (512, 1024, 2048, 4096):
        A_h = np.ascontiguousarray(rng.normal(0.0, 0.1, (sz, sz)), dtype=np.float32)
        B_h = np.ascontiguousarray(rng.normal(0.0, 0.1, (sz, sz)), dtype=np.float32)
        C_h = np.zeros((sz, sz), dtype=np.float32)
        A_d, B_d, C_d = gpu.from_numpy(A_h), gpu.from_numpy(B_h), gpu.alloc((sz, sz), np.float32)

        flops = 2.0 * (sz ** 3)
        if sz <= 2048:
            ms_cpu = _bench_cpu_ms(
                lambda: cpu_lib.ai_gemm_f32(_f32p(A_h), _f32p(B_h), _f32p(C_h), sz, sz, sz, 0, 0, 0),
                reps=3 if sz <= 1024 else 2, warmup=1,
            )
            cpu_gf = flops / (ms_cpu * 1e-3) / 1e9
            cpu_str = f"{ms_cpu:7.2f} ms"
            cpu_gf_str = f"{cpu_gf:11.1f}"
        else:
            # Extrapolate or run 1 pass cleanly (4096^3 ~ 450 ms on CPU)
            t0 = time.perf_counter()
            cpu_lib.ai_gemm_f32(_f32p(A_h), _f32p(B_h), _f32p(C_h), sz, sz, sz, 0, 0, 0)
            ms_cpu = (time.perf_counter() - t0) * 1e3
            cpu_gf = flops / (ms_cpu * 1e-3) / 1e9
            cpu_str = f"{ms_cpu:7.1f} ms"
            cpu_gf_str = f"{cpu_gf:11.1f}"

        ms_fp32 = _bench_gpu_ms(gpu, lambda: gpu.gemm(A_d, B_d, C_d, sz, sz, sz, 0, 0, 0, use_tc=False), reps=8)
        ms_tc = _bench_gpu_ms(gpu, lambda: gpu.gemm(A_d, B_d, C_d, sz, sz, sz, 0, 0, 0, use_tc=True), reps=15)
        tc_tf = flops / (ms_tc * 1e-3) / 1e12
        print(f"{f'{sz}x{sz}':10s} | {cpu_str:>10s} | {cpu_gf_str} | {ms_fp32:6.3f} ms | {ms_tc:8.3f} ms | {tc_tf:10.2f} | {ms_cpu/ms_tc:7.1f}x")

    # =========================================================================
    # 2. Transformer Layer Primitives (Forward + Backward: CPU vs. RTX 5080)
    # =========================================================================
    print("\n[2] TRANSFORMER LAYER PRIMITIVES (Forward + Backward): Zen 5 CPU vs. RTX 5080 Blackwell")
    print("-" * 92)
    print(f"{'Primitive (Fwd + Bwd)':40s} | {'CPU ms':>10s} | {'RTX 5080 ms':>11s} | {'Speedup':>9s}")
    print("-" * 92)

    # RMSNorm (2048 x 768)
    x_np = rng.normal(0.0, 1.0, (2048, 768)).astype(np.float32)
    g_np = np.ones((768,), dtype=np.float32)
    dy_np = rng.normal(0.0, 1.0, (2048, 768)).astype(np.float32)
    xc, gc = Tensor(x_np, "cpu", True), Tensor(g_np, "cpu", True)
    xg, gg = Tensor(x_np, "gpu", True), Tensor(g_np, "gpu", True)
    dy_d = gpu.from_numpy(dy_np)
    ms_c = _bench_cpu_ms(lambda: (xc.zero_grad(), gc.zero_grad(), rmsnorm(xc, gc).backward(dy_np)), reps=5)
    ms_g = _bench_gpu_ms(gpu, lambda: (xg.zero_grad(), gg.zero_grad(), rmsnorm(xg, gg).backward(dy_d)), reps=15)
    print(f"{'RMSNorm (2048 x 768)':40s} | {ms_c:10.3f} | {ms_g:11.3f} | {ms_c/ms_g:8.1f}x")

    # SwiGLU (2048 x 3072)
    a_np = rng.normal(0.0, 1.0, (2048, 3072)).astype(np.float32)
    b_np = rng.normal(0.0, 1.0, (2048, 3072)).astype(np.float32)
    da_np = rng.normal(0.0, 1.0, (2048, 3072)).astype(np.float32)
    ac, bc = Tensor(a_np, "cpu", True), Tensor(b_np, "cpu", True)
    ag, bg = Tensor(a_np, "gpu", True), Tensor(b_np, "gpu", True)
    da_d = gpu.from_numpy(da_np)
    ms_c = _bench_cpu_ms(lambda: (ac.zero_grad(), bc.zero_grad(), swiglu(ac, bc).backward(da_np)), reps=5)
    ms_g = _bench_gpu_ms(gpu, lambda: (ag.zero_grad(), bg.zero_grad(), swiglu(ag, bg).backward(da_d)), reps=15)
    print(f"{'SwiGLU (2048 x 3072)':40s} | {ms_c:10.3f} | {ms_g:11.3f} | {ms_c/ms_g:8.1f}x")

    # Online-Softmax Causal FlashAttention (B=4, H=12, T=256 & 512, Dh=64)
    for seq_t in (256, 512):
        q_np = rng.normal(0.0, 0.3, (4, 12, seq_t, 64)).astype(np.float32)
        k_np = rng.normal(0.0, 0.3, (4, 12, seq_t, 64)).astype(np.float32)
        v_np = rng.normal(0.0, 0.3, (4, 12, seq_t, 64)).astype(np.float32)
        do_np = rng.normal(0.0, 0.3, (4, 12, seq_t, 64)).astype(np.float32)
        qc, kc, vc = Tensor(q_np, "cpu", True), Tensor(k_np, "cpu", True), Tensor(v_np, "cpu", True)
        qg, kg, vg = Tensor(q_np, "gpu", True), Tensor(k_np, "gpu", True), Tensor(v_np, "gpu", True)
        do_d = gpu.from_numpy(do_np)
        ms_c = _bench_cpu_ms(lambda: (qc.zero_grad(), kc.zero_grad(), vc.zero_grad(), causal_attention(qc, kc, vc).backward(do_np)), reps=3 if seq_t == 256 else 2)
        ms_g = _bench_gpu_ms(gpu, lambda: (qg.zero_grad(), kg.zero_grad(), vg.zero_grad(), causal_attention(qg, kg, vg).backward(do_d)), reps=10)
        print(f"{f'Causal FlashAttn (B=4,H=12,T={seq_t},Dh=64)':40s} | {ms_c:10.3f} | {ms_g:11.3f} | {ms_c/ms_g:8.1f}x")

    # Fused Cross-Entropy Loss + dLogits (2048 x 4096)
    lg_np = rng.normal(0.0, 1.0, (2048, 4096)).astype(np.float32)
    tg_np = rng.integers(0, 4096, (2048,), dtype=np.int32)
    lg_c, lg_g = Tensor(lg_np, "cpu", True), Tensor(lg_np, "gpu", True)
    ms_c = _bench_cpu_ms(lambda: (lg_c.zero_grad(), cross_entropy_loss(lg_c, tg_np)), reps=5)
    ms_g = _bench_gpu_ms(gpu, lambda: (lg_g.zero_grad(), cross_entropy_loss(lg_g, tg_np)), reps=10)
    print(f"{'Fused CrossEntropy (2048 x V=4096)':40s} | {ms_c:10.3f} | {ms_g:11.3f} | {ms_c/ms_g:8.1f}x")

    # AdamW Step (10M params)
    p_np = rng.normal(0.0, 0.1, (10_000_000,)).astype(np.float32)
    gr_np = rng.normal(0.0, 0.01, (10_000_000,)).astype(np.float32)
    pc, pg = Tensor(p_np, "cpu", True), Tensor(p_np, "gpu", True)
    pc.grad = gr_np.copy(); pg.grad = gpu.from_numpy(gr_np)
    opt_c, opt_g = AdamW([pc], max_grad_norm=0.0), AdamW([pg], max_grad_norm=0.0)
    ms_c = _bench_cpu_ms(lambda: opt_c.step(1e-3), reps=5)
    ms_g = _bench_gpu_ms(gpu, lambda: opt_g.step(1e-3), reps=15)
    print(f"{'Fused AdamW Step (10M params)':40s} | {ms_c:10.3f} | {ms_g:11.3f} | {ms_c/ms_g:8.1f}x")

    # =========================================================================
    # 3. ATG-Native GPU Kernels (Sec 8.2 vs. GPU FWHT, Split-Lattice, GPU CRT)
    # =========================================================================
    print("\n[3] ATG-NATIVE BLACKWELL GPU KERNELS (Sec 8.2 vs. GPU FWHT, Split-Lattice, @verify(crt))")
    print("-" * 92)
    for M, N in ((2048, 2048), (4096, 2048)):
        src_d = gpu.from_numpy(rng.normal(0.0, 1.0, (M, N)).astype(np.float32))
        dst_d = gpu.alloc((M, N), np.float32)
        pr = gpu.from_numpy(rng.permutation(M).astype(np.int32), np.int32)
        pc_d = gpu.from_numpy(rng.permutation(N).astype(np.int32), np.int32)
        sr = gpu.from_numpy(rng.choice([-1.0, 1.0], M).astype(np.float32))
        sc = gpu.from_numpy(rng.choice([-1.0, 1.0], N).astype(np.float32))
        ms_sp = _bench_gpu_ms(gpu, lambda: gpu.sec82_signed_perm(src_d, dst_d, pr, pc_d, sr, sc, M, N, False), reps=20)
        ms_fw = _bench_gpu_ms(gpu, lambda: gpu.fwht_rows(src_d, dst_d, M, N), reps=20)
        print(f"  {M}x{N} GPU Precond: Sec 8.2 SignedPerm = {ms_sp:.3f} ms | GPU QuaRot FWHT = {ms_fw:.3f} ms ({ms_fw/ms_sp:.2f}x faster!)")

    # Split-Lattice INT4 Forward (2048x2048 with 1% 80x outliers, batch=256)
    W_out = rng.normal(0.0, 0.2, (2048, 2048)).astype(np.float32)
    mask_o = rng.random(W_out.shape) < 0.01
    W_out[mask_o] += rng.choice([-1.0, 1.0], int(mask_o.sum())).astype(np.float32) * 16.0
    sl_g = SplitLatticeLinear(2048, 2048, bits=4, refresh_every=100000, device="gpu", use_tc=True)
    sl_g.weight.data.copy_from_numpy(W_out)
    ms_sl_ref = _bench_gpu_ms(gpu, lambda: sl_g.refresh_lattice(), reps=10)
    nnz_g = sl_g.last_k_nnz
    sl_g._step = 1  # Already refreshed; time pure forward inference!
    X_sl = Tensor(rng.normal(0.0, 1.0, (256, 2048)).astype(np.float32), "gpu", False)
    ms_sl_eff = _bench_gpu_ms(gpu, lambda: sl_g(X_sl), reps=15)
    ms_sl_sp = _bench_gpu_ms(gpu, lambda: sl_g.forward_sparse_inference(X_sl), reps=15)
    print(f"  2048^2 Split-Lattice INT4 (B=256, nnz={nnz_g}): refresh={ms_sl_ref:.3f} ms | W_eff TC={ms_sl_eff:.3f} ms | Sparse COO={ms_sl_sp:.3f} ms")

    # On-GPU @verify(crt, probes=6) SDC Shadow Verification (using fast OpenMP INT64 reference)
    from pathlib import Path
    from torus.compiler import load_compiled_lib
    sdc_lib, _ = load_compiled_lib(Path(__file__).resolve().parents[1] / "programs" / "sdc_verify_atg.tor")
    I64P = ctypes.POINTER(ctypes.c_int64)
    sdc_lib.sdc_raw_matmul_i64.argtypes = [I64P, I64P, I64P, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    for sz in (1024, 2048):
        Ai = np.ascontiguousarray(rng.integers(-64, 65, (sz, sz), dtype=np.int64))
        Bi = np.ascontiguousarray(rng.integers(-64, 65, (sz, sz), dtype=np.int64))
        Ci = np.zeros((sz, sz), dtype=np.int64)
        sdc_lib.sdc_raw_matmul_i64(Ai.ctypes.data_as(I64P), Bi.ctypes.data_as(I64P), Ci.ctypes.data_as(I64P), sz, sz, sz)
        dAi, dBi, dCi = gpu.from_numpy(Ai, np.int64), gpu.from_numpy(Bi, np.int64), gpu.from_numpy(Ci, np.int64)
        ms_crt_gpu = _bench_gpu_ms(gpu, lambda: gpu.crt_verify_matmul_gpu(dAi, dBi, dCi, sz, sz, sz, 6), reps=8)
        assert gpu.crt_verify_matmul_gpu(dAi, dBi, dCi, sz, sz, sz, 6)
        print(f"  {sz}x{sz} On-GPU @verify(crt, probes=6): {ms_crt_gpu:.3f} ms (zero full-matrix host copy, 100% exact!)")

    # =========================================================================
    # 4. Full End-to-End Transformer Training Steps (Fwd + Bwd + AdamW!)
    # =========================================================================
    print("\n[4] FULL TRANSFORMER TRAINING STEP (Fwd + Bwd + AdamW): Zen 5 CPU vs. RTX 5080 Blackwell")
    print("-" * 92)
    print(f"{'Model Config (B=8, T=256 = 2048 tok/step)':44s} | {'Params':>8s} | {'Step ms':>10s} | {'Tokens/s':>10s} | {'Speedup':>8s}")
    print("-" * 92)

    B, T = 8, 256
    toks_per_step = B * T
    x_in = rng.integers(0, 1024, (B, T), dtype=np.int32)
    y_tg = rng.integers(0, 1024, (B, T), dtype=np.int32)

    # 4A: ~10M-param 6-layer Transformer (CPU vs. RTX 5080 TF32 vs. RTX 5080 Split-Lattice INT4)
    m_small_cpu = TorusTransformerLM(1024, dim=384, n_layers=6, n_heads=6, hidden_dim=1024, device="cpu", seed=1)
    opt_sc = AdamW(m_small_cpu.parameters(), lr=3e-4)
    def step_sc():
        m_small_cpu.zero_grad(); _, lt = m_small_cpu.forward_loss(x_in, y_tg); lt.backward(); opt_sc.step()
    ms_sc = _bench_cpu_ms(step_sc, reps=2, warmup=1)

    m_small_gpu = TorusTransformerLM(1024, dim=384, n_layers=6, n_heads=6, hidden_dim=1024, device="gpu", use_tc=True, seed=1)
    opt_sg = AdamW(m_small_gpu.parameters(), lr=3e-4)
    def step_sg():
        m_small_gpu.zero_grad(); _, lt = m_small_gpu.forward_loss(x_in, y_tg); lt.backward(); opt_sg.step()
    ms_sg = _bench_gpu_ms(gpu, step_sg, reps=6, warmup=2)

    m_small_sl = TorusTransformerLM(1024, dim=384, n_layers=6, n_heads=6, hidden_dim=1024, split_lattice=True, bits=4, device="gpu", use_tc=True, seed=1)
    # Set hysteresis refresh every 4 steps (realistic training refresh cadence!)
    for blk in m_small_sl.blocks:
        for layer in (blk.attn.wq, blk.attn.wk, blk.attn.wv, blk.attn.wo, blk.mlp.w_gate, blk.mlp.w_up, blk.mlp.w_down):
            layer.refresh_every = 4  # type: ignore[attr-defined]
    opt_sl = AdamW(m_small_sl.parameters(), lr=3e-4)
    def step_sl():
        m_small_sl.zero_grad(); _, lt = m_small_sl.forward_loss(x_in, y_tg); lt.backward(); opt_sl.step()
    ms_sl = _bench_gpu_ms(gpu, step_sl, reps=8, warmup=2)

    pc_small = m_small_cpu.param_count() / 1e6
    print(f"{'6L D=384 (Zen 5 CPU AVX-512)':44s} | {pc_small:6.1f} M | {ms_sc:7.2f} ms | {toks_per_step/(ms_sc*1e-3):10.0f} | {'1.0x':>8s}")
    print(f"{'6L D=384 (RTX 5080 Blackwell TF32 TC)':44s} | {pc_small:6.1f} M | {ms_sg:7.2f} ms | {toks_per_step/(ms_sg*1e-3):10.0f} | {ms_sc/ms_sg:7.1f}x")
    print(f"{'6L D=384 (RTX 5080 Split-Lattice INT4 STE)':44s} | {pc_small:6.1f} M | {ms_sl:7.2f} ms | {toks_per_step/(ms_sl*1e-3):10.0f} | {ms_sc/ms_sl:7.1f}x")

    # 4B: ~88M-param 12-layer GPT-2-Scale Transformer on RTX 5080 Blackwell GPU!
    x_big = rng.integers(0, 4096, (B, T), dtype=np.int32)
    y_big = rng.integers(0, 4096, (B, T), dtype=np.int32)
    m_gpt2 = TorusTransformerLM(4096, dim=768, n_layers=12, n_heads=12, hidden_dim=2048, device="gpu", use_tc=True, seed=2)
    opt_g2 = AdamW(m_gpt2.parameters(), lr=3e-4)
    def step_g2():
        m_gpt2.zero_grad(); _, lt = m_gpt2.forward_loss(x_big, y_big); lt.backward(); opt_g2.step()
    ms_g2 = _bench_gpu_ms(gpu, step_g2, reps=5, warmup=2)
    pc_big = m_gpt2.param_count() / 1e6
    print(f"{'12L D=768 GPT-2 Scale (RTX 5080 TF32 TC)':44s} | {pc_big:6.1f} M | {ms_g2:7.2f} ms | {toks_per_step/(ms_g2*1e-3):10.0f} | {'GPU only':>8s}")
    print("=" * 92)


if __name__ == "__main__":
    run_benchmark()
