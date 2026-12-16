# TORUS v3 (`.tor`): Compiled DSL & Zero-SDK Blackwell (`sm_120`) GPU Inference/Training Runtime

**TORUS** is an independent AI systems engineering stack: a statically typed compiled DSL (`.tor`), portable C11/AVX-512 runtime, zero-CUDA-SDK NVIDIA Blackwell (`sm_120`) GPU kernel engine (`clang++` → PTX → `libcuda.so.1`), reverse-mode autodiff engine, and packed-INT4 LLM inference runtime — **with zero PyTorch, zero `nvcc`, and zero external ML dependencies**. Its dyadic types and Split-Lattice quantization parameterization ($Y = Z + 2^q K + L$) are inspired by *Arithmetic Tensor Geometry* (ATG).

---

## Core Architecture

1. **TORUS Compiler (`torusc`)** — Lexer, recursive-descent parser, static typechecker, ATG optimizer, and C11/OpenMP/AVX-512 code generator (`src/torus/`):
   - Domain-specific types: `dyadic<B, Q>`, `two_error<R, B, Q>`, `flat<D>`, `flow_tensor<B, W>`, `phase_circuit<C, D, E, F, Aux>`, `exterior_basis<R>`.
   - Compile-time **Theorem 2.1 check** (`@theorem21(source_rank=..., eps=..., shared_index=true)`) restricted strictly to attested products of shared indices ($Y = \bigotimes_\nu D_{I_\nu}(d_\nu)$), plus an advisory **`@rank_budget(source_rank=..., eps=...)`** warning decorator for arbitrary matrices.
   - Automatic dyadic strength reduction (`/ 2^k -> * 2^-k`) and `@verify(crt, probes=k)` dual odd-prime CRT shadow synthesis.
   - Automatic OpenMP reduction inference for `@parallel(simd)` loops.
2. **CPU C11 Runtime (`runtime/torus_rt.h`)** — Header-only C11 library supporting scalar fallback, AVX2+FMA, and AVX-512F + OpenMP across all 8 ATG domains (compression, rendering, HFT, modulo phase sensing, LLM KV/weight quantization, geo-distributed erasure storage, logistic-matroid basis selection, and SDC verification).
3. **Zero-SDK Blackwell/CUDA GPU Engine (`runtime/torus_gpu_kernels.cu`, `runtime/torus_decode_driver.c`, `src/torus/gpu.py`)**:
   - Compiles pure CUDA C directly to native PTX (`sm_120` down to `sm_75`) using Clang NVPTX (`clang++ -x cuda --cuda-device-only -nocudainc -nocudalib`) and JIT-loads directly via `libcuda.so.1` (`cuModuleLoadData`).
   - Hand-tuned BF16/TF32 Tensor Core `mma.sync.m16n8k8` & `m16n8k16` GEMMs (`128×128` tiled, `0` register spills) and zero-atomic two-pass BF16 Tensor Core FlashAttention-2 (`11.6–15.7×` faster than scalar FP32 attention).
   - **Hardware-Packed INT4 + Fused CSR $2^q K$ Warp GEMV** + **C/CUDA-Graph decode driver** (`torus_decode_driver.c`, supporting `head_dim <= 128`) achieving **`2,828 tok/s`** on 43.0M (`23.57 MiB` packed transformer blocks / `31.58 MiB` total weights incl. FP32 embed + LM head) and **`1,436 tok/s`** on 119.6M (`64.76 MiB` packed transformer blocks / `88.76 MiB` total weights incl. FP32 embed + LM head) on a single RTX 5080 (full memory breakdown incl. FP32 KV-cache below).
4. **Native ATG AI Stack (`src/torus/nn.py`, `src/torus/infer.py`, `src/torus/data.py`, `src/torus/repl.py`)**:
   - Unified CPU/GPU reverse-mode autodiff engine (`Tensor`, `TorusTransformerLM`, Pre-RMSNorm, QK-Norm, RoPE, SwiGLU, FlashAttention-2, on-device `AdamW` with NaN guard and `WSD`/`cosine` LR schedules).
   - `SplitLatticeLinear`: native $Y = Z_{\text{int}b} + 2^q K + L$ quantization-aware STE training with hysteresis refresh and adaptive deadzone calibration.
   - `TwoErrorKVCache` & `CausalBlockKVCompressor`: strictly causal block-wise low-rank + sparse $2^q K$ KV-cache distortion/bitrate evaluation (no future-token subspace leakage). *Note:* The legacy `TorusInferenceEngine.compress_kv_prefix()` helper reconstructs compressed prefixes back into full-size FP32 buffers for simulated quality evaluation; for true VRAM-resident GPU KV-cache compression, use `HfInferenceEngine(kv_mode=...)` (below).
   - `AppendixBBatchCurator`: online $O(sr^2)$ geometric matroid batch diversity curator (`basis_atg.tor`).
   - `save_erasure_coded_checkpoint_chunked` / `recover_erasure_coded_checkpoint_chunked`: Appendix A Lemma A.4 $\mathbb{F}_{251}$ fault-tolerant checkpointing (tolerates arbitrary 2/6 shard destruction with bit-exact recovery).

5. **Pretrained HuggingFace / GQA Inference Engine (`src/torus/hf_loader.py`, `src/torus/hf_infer.py`, `runtime/torus_hf_decode.c`, `runtime/torus_quant.c`)**:
   - Pure-Python `mmap` streaming single/sharded `.safetensors` loader (`BF16`/`F16`/`F32`, zero PyTorch or `safetensors` package) + self-contained L1-resident OpenMP C11 quantizer (`torus_quant.c`).
   - Vectorized `sm_120` decode kernels (`86` kernels total, `0` `.local` register spills across all `84` non-legacy kernels) with 2-stage Split-KV GQA attention, IEEE FP16-scale `grouped_int4` (`uint64_t` / `ld.global.nc.v4.b32`), plane-split `q6_0` (`6.50 bpw`) / `q8_0` embeddings & LM head, and a static C/CUDA-Graph decode driver (`torus_hf_decode.c`).
   - **True VRAM-Resident Compressed KV-Cache (`kv_mode`):** Allocates only a 4-token exact BF16 attention sink (`S=4`), a 128-token active BF16 tail (`B=128`), and compressed retired blocks — **zero** dense `(H_kv, max_T, Dh)` allocation when `kv_mode != "bf16"`. Supports on-GPU (zero CPU round-trip) **KIVI** (`kivi_int4`, `kivi_4_2`, `kivi_int2` with `kv_k_gs`/`kv_v_gs ∈ {32, 64, 128}`, packed `(min_f16, scale_f16)` affine metadata so shifted `Qwen2.5` K biases remain accurate) and **Factored Split-Lattice** (`sl_kv_factored`, on-GPU 3-pass randomized subspace iteration + MGS in 32 KB static SMEM into rank-major `U_i8`/`V_i8` + FP32 `S` + exact 128-bin-histogram top-`sp_max` `u16k8` CSR residual), both with fused CUDA-Graph Split-KV Flash-Decoding and causal prefill kernels that never materialize a dense `(128, Dh)` block in global or shared memory.
   - **Split-Lattice v2 (`sl_v2_int4`, plane-split `sl_v2_int3`, `sl_v2_int2`):** Dense grouped base `Z` plus a 16-bit/entry 256-column tiled sparse dyadic tail `u16k8` (`(local_col8 << 8) | int8`, additive splitting for `|k| > 127`) and two-tier same-grid hot-tile scatter-add scheduling to eliminate massive-activation straggler-row stalls (`+69%` on `Qwen2.5-1.5B`, `254 → 430 tok/s`).
   - **Mixed-group, mixed-bit, and untied head support:** Per-projection `group_size_map` (`--group-map`, `g=16/32/64/128`), `outlier_pct_map` (`--k-map`), `bits_map` (`--bits-map`, e.g. `v=4,down=4` on top of 3-bit), and separate `--head-mode` for untied models (`Qwen2.5-7B/14B`, e.g. `grouped_int4` `tok_emb` + `q6_0` `lm_head`).
   - Isolated-process benchmark CLI (`benchmarks/bench_hf_quant.py`) reporting exact binary MiB (`block_weights_mib`, `total_weights_mib`, `peak_live_buffers_mib`), `cuMemGetInfo_v2` peak delta, full-window and `llama.cpp`-matched second-half perplexity, and sustained CUDA-Graph decode throughput.

---

## Installation & Verification

```bash
pip install -e .
python3 -m unittest discover -s tests -v
```

**Requirements:**
- Python $\ge 3.11$, `numpy >= 1.26`, GCC or Clang (for CPU native compilation)
- *Optional GPU backend*: NVIDIA Driver (`libcuda.so.1`) + Clang (`clang++`) with NVPTX target (no CUDA Toolkit / `nvcc` required!). On CPU-only hosts, GPU tests are cleanly skipped via `@unittest.skipUnless(gpu_available(), ...)`.

---

## Language Example (`torusc`)

```torus
// Exact Theorem 2.1 check (requires shared_index=true attestation for Y = ⊗ D_I(d)):
@theorem21(source_rank=32, eps=0.05, shared_index=true)
export fn verified_step(op: two_error<24, 2, 4>, x: f64[], y: f64[]) -> void {
    two_error_matvec(op, x, y);
}

// For arbitrary matrices (where Theorem 2.1 does not apply), use advisory @rank_budget:
@rank_budget(source_rank=2, eps=0.0)
export fn general_step(op: two_error<1, 0, 1>, x: f64[], y: f64[]) -> void {
    two_error_matvec(op, x, y);
}

export fn snap_and_shift(v: f64) -> f64 {
    let mut d: dyadic<2, 4> = v;
    d += 0.10;
    return (d as f64) / 8.0;  // Automatically strength-reduced to * 0.125
}
```

Compile to a standalone native ELF executable or shared library:
```bash
torusc build programs/demo_standalone.tor -o demo && ./demo
torusc build --shared programs/compress_atg.tor -o libcompress_atg.so
```

---

## Interactive Local GPU REPL (`torus-repl`)

Run real-time Packed-INT4 + CUDA-Graph local code/text completions using checkpoints from **[`asmullally/torus-models`](https://github.com/asmullally/torus-models)**:

```bash
TORUS_CHECKPOINT_DIR=/path/to/torus-models/checkpoints torus-repl --model 120m
# Or one-shot CLI completion with live Python AST check:
TORUS_CHECKPOINT_DIR=/path/to/torus-models/checkpoints torus-repl --model 43m \
  --prompt "def flatten_dict(d, prefix=''):" --check-ast
```

Interactive commands: `/mode packed_int4|fp32`, `/kv compress [rank]`, `/keep on|off`, `/ast`, `/bench`, `/temp <f>`, `/rep <f>`, `/stats`, `/reset`, `/paste`.

**Companion Repositories:** [`python-atg`](https://github.com/asmullally/python-atg) · [`torus-models`](https://github.com/asmullally/torus-models) · [`atg-paper`](https://github.com/asmullally/atg-paper)

---

## Hardware & Model Performance (RTX 5080 `sm_120`, Single-GPU Self-Reported)

All memory figures below are in binary **MiB** (`bytes / 2²⁰`) with explicit separation of quantized transformer block weights, unquantized FP32 embeddings + LM head, and the preallocated dense FP32 KV-cache (re-packed from the released `.npz` checkpoints). Totals exclude tiny single-token scratch buffers (`< 0.1 MiB`) and CUDA driver context overhead.

| Model / Engine | Block Weights (+Norms) | Total Weights (+FP32 Emb/Head) | FP32 KV-Cache | Stream Decode | CUDA-Graph Burst | Speedup vs. FP32 |
|---|---:|---:|---:|---:|---:|---:|
| **TORUS-43M** (`12L, D=512, T=1024`) FP32 | `156.05 MiB` | `164.05 MiB` (`1.00×`) | `48.00 MiB` | `1,422 tok/s` | `1,410 tok/s` | `1.00×` |
| **TORUS-43M Packed-INT4 + CSR $2^q K$** | `23.57 MiB`* (`6.62×`) | **`31.58 MiB` (`5.20×`)** | `48.00 MiB` | **`2,828 tok/s`** | **`2,805 tok/s`** | **`1.99×`** |
| **TORUS-120M** (`12L, D=768, T=1024`) FP32 | `432.08 MiB` | `456.08 MiB` (`1.00×`) | `72.00 MiB` | `912.6 tok/s` | `907.6 tok/s` | `1.00×` |
| **TORUS-120M Packed-INT4 + CSR $2^q K$** | `64.76 MiB`* (`6.67×`) | **`88.76 MiB` (`5.14×`)** | `72.00 MiB` | **`1,419 tok/s`** | **`1,436 tok/s`** | **`1.58×`** |
| **Llama-8B FFN Shape** (`14336 × 4096`) | `~6.8×` smaller | — | — | `71 µs` vs. `273 µs` | — | **`3.84×`** |

*\*When packed directly from the live in-memory trained model using its cached `last_q_phys` (slightly more `2^q K` entries than re-estimating from the `.npz` checkpoint), block weights were `23.7 MiB` (43M) and `65.2 MiB` (120M). Independent third-party GPU reproduction remains welcome.*

- **Training Throughput:** `63,742 tok/s` (43.0M, `T=1024`, BF16 Tensor Core FlashAttention-2 + Split-Lattice INT4 STE) and `29,600 tok/s` (119.6M, `T=512`, 2.20-epoch multi-language corpus).
- **On-GPU `@verify(crt)` SDC Check:** `0.70 ms` (43M) / `1.07 ms` (120M `3072×768`) with 100% fault detection (including adversarial `1,000,003` and $2^{32}$ wraparound injections).
- **Appendix A Chunked Erasure Recovery:** `478.27 MB` (119.6M, 13 `uint8` chunks, 2/6 shards wiped) recovered bit-exact (`max_diff = 0.0`) in `5.70 s`.

---

## Pretrained LLM Benchmarks (`Qwen2.5-1.5B / 3B / 7B / 14B`, RTX 5080 `sm_120`)

All TORUS measurements below run in isolated subprocesses via `benchmarks/bench_hf_quant.py` (`960 GB/s` theoretical GDDR7 peak), calibrated strictly on `64 × 512` `WikiText-2 train` tokens (zero exposure to `WikiText-2 test`, `C4`, or `HumanEval`). Perplexity uses `146 × 2048` (`149,504` scored second-half tokens, matching `llama-perplexity -c 2048`) on WikiText-2 and `151 × 2048` on C4 validation. `llama.cpp` baselines use prebuilt CUDA 12.8 `b13331` (`sm_120`, `USE_GRAPHS=1`, `-fa 1`).

```bash
python3 benchmarks/bench_hf_quant.py \
  --model-dir /path/to/Qwen2.5-7B --tokens-npy wikitext2_test.npy \
  --mode sl_v2_int4 --group-size 64 --outlier-pct 0.005 \
  --embed-mode q6_0 --hess-npz hess_qwen7b_wt2train.npz
```

### Summary vs `llama.cpp` (Static & Matched-Imatrix)

*Disclosure:* Downloaded `mradermacher` GGUFs are **non-imatrix** static quants. For an apples-to-apples calibrated comparison, we also built **matched-imatrix** GGUFs with `llama-imatrix` + `llama-quantize` on the exact same `64 × 512` `WikiText-2 train` text (`1.5B` from exact `f16`; `3B` requantized from `Q8_0` via `--allow-requantize`, `Q8_0` PPL `7.2032` vs `bf16` `7.1950`). On untied `Qwen2.5-7B`, TORUS `q6_0` quantizes both `tok_emb` and `lm_head` to `Q6_0` (`844.6 MiB`), whereas `llama.cpp` pairs `Q6_K` `lm_head` with `Q4_K`/`Q3_K`/`Q2_K` `tok_emb` (`718.8` / `649.7` / `596.9 MiB`), so block-only BPW is reported alongside total weights.

| Model | Config | Blk BPW | TotMiB | PkLive / ΔVRAM (MiB) | WT2 (½) | C4 (½) | Decode `@128/@512/@2048` | `%960` |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | ---: |
| **1.5B** | `llama.cpp f16` | — | 2949.1 | — | 8.2982 | — | `241.3 / 236.1 / 231.1` | — |
| 1.5B | `llama.cpp Q4_K_M` (static / **imat**) | — | 934.7 | — | 8.6023 / **8.4988** | 14.7754 / **14.5616** | `410.1` / `422.1` (`@128`) | — |
| 1.5B | `TORUS slv2_4_g32_p10_q6` | 4.718 | 917.7 | `1194.3 / 1331.1` | 8.5957 | 14.7465 | `389.4 / 382.0 / 344.9` | 38.9% |
| 1.5B | `llama.cpp Q4_0` (static) | — | 886.0 | — | 8.9125 | 15.2255 | `534.3 / 528.5 / 517.7` | — |
| 1.5B | `TORUS grp_sym_g32_q6_mse` | 4.503 | 884.2 | `1160.8 / 1464.9` | 8.7637 | 15.0185 | `502.0 / 501.9 / 471.0` | 49.3% |
| 1.5B | `TORUS slv2_4_g64_p10_q6` | 4.468 | 878.8 | `1155.4 / 1298.6` | 8.6534 | 14.8460 | `406.9 / 400.2 / 373.8` | 39.1% |
| 1.5B | `llama.cpp Q3_K_M` (static / **imat**) | — | 780.3 | — | 9.4997 / **9.0336** | 16.1387 / **15.3812** | `459.9` / `481.0` (`@128`) | — |
| 1.5B | `TORUS slv2_3_g32_p15_q6` | 3.797 | 773.9 | `1050.5 / 1218.1` | 9.4605 | 16.1440 | `387.0 / 379.3 / 351.7` | 32.7% |
| 1.5B | `llama.cpp Q2_K` (static / **imat**) | — | 639.3 | — | 20.0112 / **11.0931** | 32.1502 / **18.6441** | `552.9` / `555.4` (`@128`) | — |
| 1.5B | `TORUS slv2_2_g128_p40_q6` | 2.947 | 641.2 | `917.8 / 1010.5` | 18.2987 | 32.4564 | `367.6 / 359.7 / 342.4` | 25.8% |
| **3B** | `TORUS bf16` | 16.003 | 5886.4 | `6145.0 / 6462.4` | 7.1950 | — | `123.2 / 123.5 / 120.4` | 79.7% |
| 3B | `llama.cpp Q4_K_M` (static / **imat**) | — | 1833.0 | — | 7.4605 / **7.3330** | — | `334.2` / `331.0` (`@128`) | — |
| 3B | `TORUS slv2_4_g32_p10_q6` | 4.712 | 1799.8 | `2130.4 / 2292.1` | 7.4174 | — | `250.1 / 246.8 / 228.2` | 49.1% |
| 3B | `llama.cpp Q4_0` (static) | — | 1730.6 | — | 7.8748 | — | `359.5 / 353.2 / 341.3` | — |
| 3B | `TORUS grp_sym_g32_q6_mse` | 4.503 | 1730.4 | `2061.0 / 2324.2` | 7.5151 | — | `315.0 / 307.0 / 285.7` | 58.7% |
| 3B | `TORUS slv2_4_g64_p10_q6` | 4.463 | 1717.4 | `2048.1 / 2196.4` | 7.4610 | — | `256.3 / 256.5 / 239.7` | 48.7% |
| 3B | `llama.cpp Q3_K_M` (static / imat) | — | 1515.5 | — | 11.9363 / 11.0142 | — | `310.3` / `310.1` (`@128`) | — |
| 3B | `llama.cpp IQ3_M` (imat, codebook) | — | 1413\* | — | **7.8025** | — | `339.1 / 330.4 / 319.1` | — |
| 3B | `TORUS slv2_3_g64_p25_q6` | 3.701 | 1465.4 | `1796.1 / 2090.8` | 8.0127 | — | `238.0 / 233.0 / 219.3` | 37.8% |
| 3B | `llama.cpp Q2_K` (static / **imat**) | — | 1208.3 | — | 21483.79 / **9.0096** | — | `362.6` / `358.1` (`@128`) | — |
| 3B | `TORUS slv2_2_g128_p40_q6` | 2.941 | 1214.0 | `1544.7 / 1674.4` | 12.3563 | — | `228.6 / 224.0 / 213.9` | 30.2% |
| **7B** | `llama.cpp Q8_0` | 8.502 | 7721.0 | — | 6.1500 | — | `109.2 / 108.4 / 106.6` | — |
| 7B | `llama.cpp Q4_K_M` (static) | 4.810 | 4464.6 | — | **6.2598** | — | `175.2 / 173.5 / 168.9` | — |
| 7B | `TORUS slv2_4_g32_p10_q6` | 4.706 | 4505.2 | `5019.0 / 5655.7` | 6.2759 | — | `143.1 / 143.8 / 138.9` | 64.6% |
| 7B | `TORUS grp_sym_g32_q6_mse` | 4.502 | 4346.3 | `4860.0 / 5329.8` | 6.3434 | — | **`176.5 / 173.9 / 167.5`** | **75.1%** |
| 7B | `llama.cpp Q4_0` (static) | 4.502 | 4218.9 | — | 6.3631 | — | `184.1 / 182.9 / 179.4` | — |
| 7B | `TORUS slv2_4_g64_p05_q6` | 4.376 | 4248.6 | `4762.4 / 5301.1` | 6.3116 | — | `159.4 / 156.2 / 151.5` | 65.8% |
| 7B | `llama.cpp Q3_K_M` (static) | 3.827 | 3625.0 | — | **6.5518** | — | `196.0 / 193.4 / 188.0` | — |
| 7B | `TORUS slv2_3_g32_p15_q6` | 3.784 | 3788.5 | `4302.3 / 5099.7` | 6.6318 | — | `147.0 / 147.2 / 145.5` | 54.6% |
| 7B | `llama.cpp Q2_K` (static) | 2.923 | 2867.2 | — | **8.3384** | — | `232.8 / 229.1 / 221.8` | — |
| 7B | `TORUS slv2_2_g128_p40_q6` | 2.938 | 3130.3 | `3644.1 / 4036.4` | 8.4386 | — | `132.3 / 132.3 / 126.9` | 39.6% |

*\*Reported by `llama-bench` as `1.38 GiB` (`1419.9 MiB` GGUF file size). `1.5B` `imat IQ3_M` (`735.0 MiB`): `WT2 9.1579 / C4 15.5054` (`480.4 tok/s`); `imat IQ2_M` (`567.5 MiB`): `WT2 11.8153 / C4 19.7238` (`485.7 tok/s`).*

### Official `AWQ` & `GPTQ-Int4` (`Qwen2.5-1.5B-Instruct`, WT2 + Unseen C4)

Official Qwen checkpoints unpacked into TORUS's BF16 engine with folded norms (originally calibrated by Qwen; TORUS calibrated strictly on `64 × 512` `WikiText-2 train`, zero C4 exposure), all sharing `bf16` tied embeddings:

| Config | Blk BPW | WT2 (½) | WT2 (all) | C4 (½) | C4 (all) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bf16` | 16.003 | 8.6755 | 9.6531 | 14.8630 | 15.3482 |
| `official_awq_g128` | 4.160 | 9.4579 | 10.5164 | 16.0059 | 16.4702 |
| `official_gptq_int4_g128` | 4.160 | 9.5624 | 10.7139 | 16.0459 | 16.6381 |
| `grp_sym_g128_mse_bf16` | 4.128 | 9.5207 | 10.6324 | 16.1763 | 16.6620 |
| `slv2_4_g128_p05_bf16` | 4.264 | **9.2024** | **10.2994** | **15.6531** | **16.1439** |
| `grp_sym_g32_mse_bf16` | 4.503 | 9.2023 | 10.2451 | 15.7171 | 16.2243 |
| `slv2_4_g64_p10_bf16` | 4.468 | 9.1101 | 10.1440 | 15.4741 | 15.9721 |

### Functional `HumanEval` `pass@1` (`Qwen2.5-3B`, 164 Problems)

Evaluated via isolated-subprocess unit-test execution (`5s` timeout, greedy 0-shot, `max_new=256` — **not** `ast.parse`):

- `bf16` (`5886.4 MiB`, `86.3s`): `58/164` (`35.37%`)
- `grp_sym_g32_q6_mse` (`1730.4 MiB`, `43.1s`): `63/164` (`38.41%`; paired vs `bf16`: `+5`, `13` gained / `8` lost)
- `slv2_4_g64_p10_q6` (`1717.4 MiB`, `51.6s`): `66/164` (`40.24%`; paired vs `bf16`: `+8`, `13` gained / `5` lost)
- `slv2_4_g32_p10_q6` (`1799.8 MiB`, `51.7s`): `66/164` (`40.24%`; paired vs `bf16`: `+8`, `14` gained / `6` lost)
- `slv2_3_g32_p15_q6` (`1495.1 MiB`, `53.0s`): `50/164` (`30.49%`; paired vs `bf16`: `-8`, `10` gained / `18` lost)
- `slv2_2_g128_p40_q6` (`1214.0 MiB`, `83.6s`): `24/164` (`14.63%`; paired vs `bf16`: `-34`, `3` gained / `37` lost)

*Note: The `+5` to `+8` differences at 4-bit are not statistically significant over `bf16` on `n = 164` greedy binary trials (McNemar exact two-sided `p ≥ 0.096`); the right conclusion is that 4-bit preserves full `bf16` functional coding accuracy at `~1.7–2.0×` faster wall time and `~3.3–3.4×` smaller weights.*

### Bottom Line (What Wins & What Doesn't)
- **Where `sl_v2` wins:** Across **uniform linear PTQ** — beating strictly matched `SpQR FP16` (32 bits/outlier vs `u16k8` 16 bits/outlier on the 1.5B 32-chunk screen: `-0.04` at 4-bit, `-0.23` at 3-bit, `-9.95` at 2-bit), `grouped_int4`, `llama.cpp Q4_0` across `1.5B/3B/7B`, official `Qwen2.5-1.5B-Instruct` `AWQ`/`GPTQ-Int4` on both `WT2` and unseen `C4` (at `+0.104` bpw), non-imatrix `llama.cpp` on `1.5B/3B`, and `imat Q3_K_M` on `3B` (`8.01` vs `11.01`).
- **Where `llama.cpp` wins:** Once given the **same** calibration via `--imatrix`, `llama.cpp`'s mixed-precision `g=16/32` double-quantized k-quants (`Q4_K_M`, `Q2_K`) and nonlinear codebook `IQ` quants (`IQ4_NL`, `IQ3_M`, `IQ2_M`) beat `sl_v2` on both quality and speed across `1.5B–14B` (except `3B imat Q3_K_M`, where `sl_v2` wins `7.90–8.01` vs `11.01`). On decode speed, dense zero-SDK `grouped_int4` reaches `73.0–76.3%` of `960 GB/s` on `7B–14B` (`175.1–176.5 tok/s` on `7B`, `85.5 tok/s` on `14B`, matching `Q4_K_M`), while sparse `sl_v2` runs at `~60–66%` of `960 GB/s` at 4-bit (`~76–84%` of `Q4_K_M`).

### Phase 2b: Iso-Budget Mixed-Group Ablation & `Qwen2.5-14B` Scaling

To test whether sparse `u16k8` corrections still earn their storage and compute cost when dense quantization gets the exact same mixed-group allocation, we tested `mix_user` (`q=32, k=32, v=16, o=32, gate=64, up=64, down=16` — exact zero-sum FFN scale budget vs uniform `g=32`, plus `+0.50 bpw` on `v_proj`), `mix_tight` (`q/k/v/o/down=16, gate/up=32`), and mixed-bit `slv2_34_vd_p15` (`v/down=4b g=64`, rest `3b g=64/128`, `K=1.5%`). Untied `7B` and `14B` use `--embed-mode grouped_int4 --head-mode q6_0` (matching `llama.cpp`'s `Q4` embed + `Q6_K` head). `3B`/`7B`/`14B` imatrix GGUFs are requantized from `Q8_0` using the exact same `64 × 512` `WikiText-2 train` text (`14B` streaming Hessians ran in `1,626 MiB` flat peak live VRAM across all 48 layers in `126.9s`).

| Model | `dense_mix_tight` (`~4.71–4.75`) | `slv2_mix_user_p10` (`~4.71`) | `slv2_mix_user_p17` (`~4.82`) | `llama.cpp Q4_K_M` (static / **imat**) | `llama.cpp IQ4_NL` (imat) | `slv2_34_vd_p15` (`~3.75–3.78`) | `llama.cpp Q3_K_M` (static / **imat**) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1.5B** | `916.4 MiB` · `8.6751` · `543.5 t/s` | `918.2 MiB` · `8.5913` · `402.9 t/s` | `935.7 MiB` · `8.5627` · `371.5 t/s` | `934.7 MiB` · `8.6023` / **`8.4988`** | `887.3 MiB` · `8.5600` (`534.6 t/s`) | `770.9 MiB` · `9.3239` · `426.8 t/s` | `780.3 MiB` · `9.4997` / **`9.0336`** |
| **3B** | `1799.0 MiB` · `7.4725` · `325.2 t/s` | `1800.6 MiB` · `7.4210` · `251.1 t/s` | `1837.6 MiB` · `7.4002` · `232.5 t/s` | `1833.0 MiB` · `7.4605` / **`7.3330`** | `1.69 GiB` · `7.3763` (`349.3 t/s`) | `1487.7 MiB` · **`7.9045`** · `255.6 t/s` | `1515.5 MiB` · `11.9363` / `11.0142` |
| **7B** | `4378.7 MiB` · `6.3197` · `170.8 t/s` (`76.3%`) | `4377.5 MiB` · `6.2742` · `145.3 t/s` | `4464.6 MiB` · `6.2632` · `138.8 t/s` | `4464.6 MiB` · `6.2598` / **`6.2260`** | `4.13 GiB` · `6.2542` (`184.5 t/s`) | `3642.0 MiB` · `6.5587` · `154.0 t/s` | `3625.0 MiB` · `6.5518` / **`6.4225`** |
| **14B** | `8494.1 MiB` · `4.9455` · `82.7 t/s` (`73.0%`) | `8441.5 MiB` · `4.9150` · `70.5 t/s` | `8619.1 MiB` · `4.9061` · `67.3 t/s` | `8.37 GiB` · `4.9012` / **`4.8664`** | `7.96 GiB` · `4.9061` (`93.7 t/s`) | `6919.2 MiB` · `5.3051` · `76.8 t/s` | `6.83 GiB` · `5.2930` / **`5.1756`** |

- **Storage verdict:** Across a 10× span (`1.5B → 14B`), `slv2_mix_user_p10` consistently beats equal-budget mixed-group dense INT4 (`-0.0838` / `-0.0515` / `-0.0455` / `-0.0305` WT2; on `1.5B` unseen `C4`, `14.7552` vs `14.8953`, `-0.1401`), and on `1.5B` `slv2_mix_user_p17` (`935.7 MiB`, `8.5627`) beats `dense_all_g16` (`962.3 MiB`, `8.6243`) at `26.6 MiB` smaller. At `4.50 bpw`, `slv2_mix_wide_p125` (`885.3 MiB`, `8.6327`) also beats `imat Q4_0` (`888.4 MiB`, `8.7169`).
- **Compute & `imatrix` verdict:** On `1.5B`, `imat Q4_0` (`8.7169`) beats our identical-format `grp_sym_g32` (`8.7637`) by `-0.0468` (iterative WLS rounding vs 6-point MSE grid), and nonlinear/asymmetric `imat IQ4_NL` / `Q4_K_M` retain the overall quality × speed Pareto lead (`slv2_mix_user_p17` matches `imat IQ4_NL` PPL within `0.000–0.024` across `1.5B–14B`, at `~4–6%` larger size and `~20–30%` slower decode, and trails `imat Q4_K_M` by `+0.037–0.067` PPL). Zeroing `K` on `gate/up` hurt (`8.6626` vs `8.5913` on `1.5B`), whereas mixed-bit `v/down=4b` at 3-bit (`slv2_34_vd_p15`) saved `-0.073` to `-0.137` WT2 (`-0.311` C4) and gained `+7–40 tok/s` over uniform 3-bit `sl_v2`.

### Phase 3: True VRAM-Resident Compressed KV-Cache (`4K–64K`, RTX 5080 `sm_120`)

Eliminating the legacy `infer.py:compress_kv_prefix()` simulated-memory caveat, `HfInferenceEngine` compresses every full 128-token block directly on GPU right after attention (inside the captured CUDA Graph during decode, gated on `((pos - 4) & 127) == 127` so incremental prefill and token-by-token decode share identical `0..pos` coverage):

```bash
python3 benchmarks/bench_hf_quant.py \
  --model-dir /path/to/Qwen2.5-14B --tokens-npy wikitext2_test.npy \
  --mode grouped_int4 --group-map q=32,k=32,v=16,o=32,gate=64,up=64,down=16 --mse-clip \
  --embed-mode grouped_int4 --head-mode q6_0 --hess-npz hess_qwen14b_wt2train.npz \
  --kv-mode kivi_4_2 --kv-k-gs 128 --kv-v-gs 32 --max-seq-len 32928 --num-kv-splits 64
```

- **On-GPU block retirement latency** (`B=128, Dh=128`, median over `40–80` synced batches; flat across `H_kv = 2 / 4 / 8` because all CTAs execute in parallel across RTX 5080's 84 SMs): KIVI takes **`30.9–38.8 µs`/block/layer** (`0.24–0.30 µs`/tok/layer — `1.09 ms` once per 128 tokens across all 28 layers on `7B`), whereas `sl_kv_factored` 3-pass scalar-FP32 `rsvd2` + MGS takes **`1,222–1,248 µs`** (`r=16, sp=0`), **`1,359–1,389 µs`** (`r=16, sp=328`), **`2,891–2,937 µs`** (`r=32, sp=0`), and **`3,500–3,577 µs`** (`r=32, sp=328`) per block/layer.
- **Actual VRAM & Batch-1 CUDA-Graph Decode Throughput** (isolated subprocess per `(model, kv_mode, ctx)`, `max_seq_len = ctx + 160`, `grouped_int4` `mix_user` weights, `kivi_4_2` uses `k_gs=128, v_gs=32`, `num_kv_splits=64`). *Protocol note:* `1.5B` (`4K–32K`) and `3B/7B` (`4K–8K`) run full real-token prefill; `3B/7B` (`16K–32K`) and `14B` (`16K–64K`) populate the full allocated KV buffers by prefilling `512` real tokens (3 retired blocks) and replicating them on GPU via `cuMemcpyDtoD_v2` (0 extra allocations) solely for VRAM and decode-throughput timing (all PPL and RULER benchmarks below use 100% full real-token prefill). This desktop RTX 5080 had `~1.62 GiB` in use prior to load (`~14.3 GiB` free); `99/101` completed runs (`104` total incl. `3` `bf16` OOMs) produced bit-identical greedy bursts across repeats (`7B sl_kv_r32_sp328` differed at `4K` and `8K` due to atomic sparse tie-breaking / `red.add.f32` accumulation order).

| Model @ Ctx | KV Mode | KV MiB (Ratio) | PkLive MiB | ΔVRAM MiB (`cuMemGetInfo`) | Decode `tok/s` |
| --- | --- | ---: | ---: | ---: | ---: |
| **1.5B @ 32K** | `bf16` | `900.4 (1.00×)` | `1,951.2` | `2,215.2` | `259.6` |
| 1.5B @ 32K | `kivi_int4` (`g=128`) | `243.5 (3.70×)` | `1,294.3` | `1,659.5` | `180.7` |
| 1.5B @ 32K | `kivi_4_2` (`128/32`) | `208.2 (4.33×)` | `1,259.1` | `1,563.4` | `181.3` |
| 1.5B @ 32K | `kivi_int2_g32` (`g=32`) | `172.9 (5.21×)` | `1,223.8` | `1,534.0` | `172.9` |
| 1.5B @ 32K | `sl_kv_r16_sp328` | `139.9 (6.44×)` | `1,190.7` | `1,467.2` | `226.2` |
| **3B @ 32K** | `bf16` | `1,157.6 (1.00×)` | `3,075.8` | `3,366.0` | `128.7` |
| 3B @ 32K | `kivi_int4` | `313.0 (3.70×)` | `2,231.2` | `2,588.2` | `128.1` |
| 3B @ 32K | `kivi_int2` (`g=128`) | `167.9 (6.89×)` | `2,086.1` | `2,428.0` | `129.9` |
| 3B @ 32K | `sl_kv_r16_sp328` | `179.8 (6.44×)` | `2,098.0` | `2,268.0` | **`133.0`** |
| **7B @ 32K** | `bf16` | `1,800.8 (1.00×)` | `6,289.6` | `6,824.0` | `102.3` |
| 7B @ 32K | `kivi_int4` | `486.9 (3.70×)` | `4,975.8` | `5,508.0` | `88.8` |
| 7B @ 32K | `kivi_4_2` | `416.4 (4.33×)` | `4,905.2` | `5,450.0` | `88.3` |
| 7B @ 32K | `kivi_int2_g32` | `345.8 (5.21×)` | `4,834.7` | `5,480.0` | `86.4` |
| 7B @ 32K | `kivi_int2` (`g=128`) | `261.2 (6.89×)` | `4,750.1` | `5,236.0` | `90.1` |
| 7B @ 32K | `sl_kv_r16_sp328` | `279.8 (6.44×)` | `4,768.6` | `5,418.0` | `99.2` |
| **14B @ 16K** | `bf16` | `3,102.0 (1.00×)` | `11,515.6` | `12,262.0` | `59.4` |
| 14B @ 16K | `kivi_int4` / `sl_kv_r16_sp328` | `853.5 (3.63×)` / `495.6 (6.26×)` | `9,267.1` / `8,909.2` | `10,026.0` / `9,863.9` | `55.5` / `58.6` |
| **14B @ 32K** | `bf16` | **OOM** (`CUDA error 2`) | — | — | — |
| 14B @ 32K | `kivi_int4` / `kivi_4_2` / `sl_kv_r16` | `1,669.5` / `1,427.6` / `959.2` | `10,091` / `9,849` / `9,381` | `10,875` / `10,798` / `10,380` | `41.2` / `40.8` / **`44.7`** |
| **14B @ 48K** | `bf16` | **OOM** (`CUDA error 2`) | — | — | — |
| 14B @ 48K | `kivi_int4` / `kivi_4_2` / `sl_kv_r16` | `2,485.5` / `2,123.6` / `1,422.8` | `10,915` / `10,553` / `9,853` | `11,798` / `11,466` / `10,806` | `32.8` / `32.5` / **`38.5`** |
| **14B @ 64K** | `bf16` | **OOM** (`CUDA error 2`) | — | — | — |
| 14B @ 64K | `kivi_int4` (`3.73×`) | `3,301.5 (3.73×)` | `11,739.3` | `12,713.2` | `27.2` |
| 14B @ 64K | `kivi_4_2` (`4.37×`) | `2,819.6 (4.37×)` | `11,257.5` | `12,298.4` | `26.7` |
| 14B @ 64K | `kivi_int2_g32` (`5.27×`) | `2,337.8 (5.27×)` | `10,775.6` | `11,742.2` | `26.0` |
| 14B @ 64K | `sl_kv_r16_sp328` (`6.53×`) | `1,886.4 (6.53×)` | `10,324.2` | `11,462.1` | **`31.4`** |

*(On `1.5B` at `4K/8K/16K/32K`, full real-token prefill took `1.50 / 4.70 / 16.31 / 60.58 s` for `bf16`, `1.65 / 4.96 / 17.12 / 63.14 s` for `kivi_int4`, `2.88 / 7.76 / 23.42 / 79.06 s` for `sl_kv_r16_sp328`, and `5.46 / 14.35 / 42.00 / 136.18 s` for `sl_kv_r32_sp328`; quadratic scaling reflects scalar-FP32 GQA prefill attention rather than Tensor Core FlashAttention-2.)*

- **Long-Context WikiText-2 PPL & RULER-Style S-NIAH** (100% live GPU-resident KV kernels, zero simulation). PPL reports second-half `llama.cpp`-matched perplexity across `32,768` tokens (`4K×8`, `8K×4`, `16K×2`) on `1.5B` (`bf16` weights, isolating pure KV loss) and `7B` (`grouped_int4` `mix_user` weights). S-NIAH embeds a random 6-digit passkey inside **diverse non-repeating `C4` validation prose** across 5 depths (`10/30/50/70/90%`; `10` trials at `4K`, `5` each at `8K/16K/32K`, exact greedy match):

| KV Mode | `1.5B` (`bf16` w) `4K / 8K / 16K` PPL (½) | `7B` (`int4` w) `4K / 8K / 16K` PPL (½) | `7B` S-NIAH `4K / 8K / 16K / 32K` |
| --- | --- | --- | --- |
| `bf16` (`1.00×`) | `8.0681 / 7.5855 / 6.5851` | `6.1555 / 5.7869 / 5.2813` | `10/10 · 5/5 · 5/5 · 5/5` (`100%`) |
| `kivi_int4` (`g=128`, `3.3–3.7×`) | **`8.0941 / 7.6092 / 6.6085`** | **`6.1680 / 5.8002 / 5.2899`** | **`10/10 · 5/5 · 5/5 · 5/5` (`100%`)** |
| `kivi_4_2` (`128/32`, `3.8–4.3×`) | `8.1654 / 7.6696 / 6.6602` | `6.1904 / 5.8286 / 5.3152` | **`10/10 · 5/5 · 5/5 · 5/5` (`100%`)** |
| `kivi_int2_g32` (`g=32`, `4.5–5.2×`) | `8.5333 / 8.0636 / 7.0277` | `6.3721 / 6.0606 / 5.5140` | **`10/10 · 5/5 · 5/5 · 5/5` (`100%`)** |
| `kivi_int2` (`g=128`, `5.7–6.9×`) | `9.3328 / 8.9482 / 7.9852` | `6.6613 / 6.4407 / 5.8215` | `10/10 · 5/5 · 5/5 · —` (`100%` ≤16K) |
| `sl_kv_r16_sp328` (`5.4–6.5×`) | `9.7551 / 9.2707 / 8.2438` | `6.8314 / 6.4357 / 6.3191` | `8/10 · 3/5 · 5/5 · 3/5` (`76%`) |
| `sl_kv_r32_sp328` (`3.2–3.5×`) | `8.5026 / 7.9950 / 6.9231` | `6.3213 / 5.9420 / 5.7885` | `10/10 · 4/5 · 5/5 · —` (`95%` ≤16K) |

- **Phase 2b vs. Phase 3 Verdict (Weights vs. KV-Cache):** On **weights**, Hessian-guided sparse `u16k8` beats finer grouping (`g=32 → 16`). On **KV-caches**, the opposite holds for accuracy: once `S=4` sink + `B=128` active tail + `(min_f16, scale_f16)` affine metadata absorb `Qwen2.5`'s shifted K-channel biases, **KIVI strictly wins the accuracy × compression Pareto frontier** — `kivi_int4` stays within **`+0.009–0.013` PPL (`+0.16–0.23%`)** of `bf16` on `7B` with zero drift from `4K → 16K`, `kivi_4_2` within **`+0.64%`**, and even 2-bit `kivi_int2_g32` (`5.21×` smaller KV) achieves **`25/25 (100%)`** exact passkey recovery through `32K`. By contrast, **`sl_kv_factored` (`r=16`) leads on long-context decode speed among compressed modes at the longest contexts** (`+12–25%` faster than `kivi_int4` on `1.5B/7B @ 32K` and `14B @ 48K–64K`, reaching `31.4` vs `27.2 tok/s` on `14B @ 64K` and `133.0` vs `128.7 tok/s` beating `bf16` on `3B @ 32K`; note `3B @ 16K` still favored `kivi_int4` `182.1` vs `165.7 tok/s`) because zero-materialization attention computes `r=16` rank reductions and 1 block softmax instead of 128 per-token online softmaxes (where KIVI is ALU/shuffle-bound once KV fits in RTX 5080's 64 MB L2 cache across 5:1–8:1 GQA heads). Its trade-off is steeper PPL loss, `~36×` slower online retirement (`1.38 ms` vs `38.8 µs`/block/layer), and 1–2 digit blur/transposition on exact-copy retrieval (every S-NIAH miss still located the needle, e.g. `509334 → 50934`, `953899 → 959899`, because `K` is strongly low-rank at `93.1%` energy for `r=16` while `V` is only `71.4%`).

---

## License

GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`). See [LICENSE](LICENSE).
