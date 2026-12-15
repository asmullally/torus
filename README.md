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
   - `TwoErrorKVCache` & `CausalBlockKVCompressor`: strictly causal block-wise low-rank + sparse $2^q K$ KV-cache distortion/bitrate evaluation (no future-token subspace leakage). *Note:* `TorusInferenceEngine.compress_kv_prefix()` currently reconstructs compressed prefixes back into full-size FP32 KV-cache buffers to measure simulated quality; a true VRAM-resident factored KV-cache kernel is on the roadmap.
   - `AppendixBBatchCurator`: online $O(sr^2)$ geometric matroid batch diversity curator (`basis_atg.tor`).
   - `save_erasure_coded_checkpoint_chunked` / `recover_erasure_coded_checkpoint_chunked`: Appendix A Lemma A.4 $\mathbb{F}_{251}$ fault-tolerant checkpointing (tolerates arbitrary 2/6 shard destruction with bit-exact recovery).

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

*\*When packed directly from the live in-memory trained model using its cached `last_q_phys` (slightly more `2^q K` entries than re-estimating from the `.npz` checkpoint), block weights were `23.7 MiB` (43M) and `65.2 MiB` (120M). Independent third-party GPU reproduction and head-to-head comparisons against grouped INT4 (`g=16/32`), `AWQ`, `GPTQ`, `SpQR`, and `llama.cpp` on 1.5B–7B pretrained models are in progress.*

- **Training Throughput:** `63,742 tok/s` (43.0M, `T=1024`, BF16 Tensor Core FlashAttention-2 + Split-Lattice INT4 STE) and `29,600 tok/s` (119.6M, `T=512`, 2.20-epoch multi-language corpus).
- **On-GPU `@verify(crt)` SDC Check:** `0.70 ms` (43M) / `1.07 ms` (120M `3072×768`) with 100% fault detection (including adversarial `1,000,003` and $2^{32}$ wraparound injections).
- **Appendix A Chunked Erasure Recovery:** `478.27 MB` (119.6M, 13 `uint8` chunks, 2/6 shards wiped) recovered bit-exact (`max_diff = 0.0`) in `5.70 s`.

---

## License

GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`). See [LICENSE](LICENSE).
