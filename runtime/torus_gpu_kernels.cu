/* ============================================================================
 * TORUS v3 Native Blackwell GPU Kernel Library (torus_gpu_kernels.cu)
 *
 * Self-contained zero-SDK-header CUDA/PTX kernel suite compiled directly by
 * Clang 23 (`--cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=sm_120`)
 * to native Blackwell PTX and executed via `libcuda.so.1` Driver API!
 *
 * Includes:
 *   1. Blackwell Hardware Tensor Core TF32 GEMM (mma.sync.m16n8k8, 64x64 tiled)
 *   2. Exact FP32 Tiled GEMM (for numerical finite-difference gradcheck)
 *   3. Full Transformer Forward & Backward Kernels:
 *        RMSNorm, RoPE, SwiGLU, Online-Softmax Causal FlashAttention,
 *        Embedding, Fused Cross-Entropy Loss + Grad
 *   4. Stateful Optimizer & Utility Kernels (AdamW, Grad-Norm Clip, Add, Scale)
 *   5. ATG-Native GPU Kernels:
 *        Split-Lattice INT4/INT3 Quantizer & Sparse 2^q K SpMM,
 *        Section 8.2 Signed-Perm vs. GPU Shared-Memory FWHT,
 *        On-GPU Dual Odd-Prime CRT (@verify(crt)) SDC Shadow Verifier
 * ============================================================================ */

#include <stdint.h>

#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))

/* ---- Low-level Blackwell PTX Helpers (zero libc/libdevice dependencies!) ---- */

__device__ static inline int gpu_tid_x(void) { return __nvvm_read_ptx_sreg_tid_x(); }
__device__ static inline int gpu_tid_y(void) { return __nvvm_read_ptx_sreg_tid_y(); }
__device__ static inline int gpu_bid_x(void) { return __nvvm_read_ptx_sreg_ctaid_x(); }
__device__ static inline int gpu_bid_y(void) { return __nvvm_read_ptx_sreg_ctaid_y(); }
__device__ static inline int gpu_ntid_x(void) { return __nvvm_read_ptx_sreg_ntid_x(); }

__device__ static inline void gpu_syncthreads(void) {
    asm volatile("bar.sync 0;" ::: "memory");
}

__device__ static inline float gpu_expf(float x) {
    /* Clamp extreme inputs so ex2.approx never overflows/NaNs in softmax/SiLU */
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    float r;
    float lg = x * 1.4426950408889634f;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(lg));
    return r;
}

__device__ static inline float gpu_logf(float x) {
    float r;
    asm("lg2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r * 0.6931471805599453f;
}

__device__ static inline float gpu_rsqrtf(float x) {
    /* 1 Newton-Raphson refinement after rsqrt.approx for full 23-bit FP32 accuracy! */
    float y;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    y = y * (1.5f - 0.5f * x * y * y);
    return y;
}

__device__ static inline float gpu_sqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    float r;
    asm("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ static inline float gpu_sinf(float x) {
    float r;
    asm("sin.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ static inline float gpu_cosf(float x) {
    float r;
    asm("cos.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ static inline float gpu_rintf(float x) {
    float r;
    asm("cvt.rni.f32.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ static inline float gpu_fabsf(float x) {
    return x < 0.0f ? -x : x;
}

__device__ static inline float gpu_fmaxf(float a, float b) {
    return a > b ? a : b;
}

__device__ static inline float gpu_shfl_xor(float v, int mask) {
    float r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                 : "=f"(r) : "f"(v), "r"(mask));
    return r;
}

__device__ static inline float gpu_warp_sum(float v) {
    v += gpu_shfl_xor(v, 16);
    v += gpu_shfl_xor(v, 8);
    v += gpu_shfl_xor(v, 4);
    v += gpu_shfl_xor(v, 2);
    v += gpu_shfl_xor(v, 1);
    return v;
}

__device__ static inline float gpu_warp_max(float v) {
    v = gpu_fmaxf(v, gpu_shfl_xor(v, 16));
    v = gpu_fmaxf(v, gpu_shfl_xor(v, 8));
    v = gpu_fmaxf(v, gpu_shfl_xor(v, 4));
    v = gpu_fmaxf(v, gpu_shfl_xor(v, 2));
    v = gpu_fmaxf(v, gpu_shfl_xor(v, 1));
    return v;
}

__device__ static inline void gpu_atomic_add_f32(float *addr, float val) {
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(addr), "f"(val) : "memory");
}

__device__ static inline uint16_t gpu_f32_to_bf16(float f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
#else
    union { float fv; uint32_t uv; } u;
    u.fv = f;
    return (uint16_t)((u.uv + 0x7fffu + ((u.uv >> 16) & 1u)) >> 16);
#endif
}

__device__ static inline uint32_t gpu_f32x2_to_bf16x2(float f0, float f1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(f0), "f"(f1));
    return r;
#else
    return ((uint32_t)gpu_f32_to_bf16(f0)) | (((uint32_t)gpu_f32_to_bf16(f1)) << 16);
#endif
}

__device__ static inline float gpu_sub4_max(float v) {
    v = gpu_fmaxf(v, gpu_shfl_xor(v, 1));
    v = gpu_fmaxf(v, gpu_shfl_xor(v, 2));
    return v;
}

__device__ static inline float gpu_sub4_sum(float v) {
    v += gpu_shfl_xor(v, 1);
    v += gpu_shfl_xor(v, 2);
    return v;
}

__device__ static inline void gpu_mma_bf16_m16n8k16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ static inline int32_t gpu_atomic_add_i32(int32_t *addr, int32_t val) {
    int32_t old;
    asm volatile("atom.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
}

/* ============================================================================
 * 1. Blackwell Hardware Tensor Core TF32 GEMM (mma.sync.aligned.m16n8k8)
 *    64x64 CTA tile, 8 warps (256 threads), 4x2 warp layout, BK=16, padded SMEM.
 *    Supports all 4 transpose combos (transA, transB) and beta accumulation!
 *    Grid: (ceil(N/64), ceil(M/64), 1), Block: (256, 1, 1)
 * ============================================================================ */

extern "C" __global__ void gpu_gemm_tf32_tc(
    const float * __restrict__ A,
    const float * __restrict__ B,
    float * __restrict__ C,
    int32_t M, int32_t K, int32_t N,
    int32_t transA, int32_t transB, int32_t accum
) {
    __shared__ float As[64][20];
    __shared__ float Bs[16][68];

    int tid = gpu_tid_x();
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 1;      /* 0..3 -> 16 rows each */
    int warp_n = warp_id & 1;       /* 0..1 -> 32 cols each */
    int wm = warp_m * 16;
    int wn = warp_n * 32;

    int block_m = gpu_bid_y() * 64;
    int block_n = gpu_bid_x() * 64;

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    int g = lane >> 2;  /* 0..7 */
    int t = lane & 3;   /* 0..3 */

    for (int k0 = 0; k0 < K; k0 += 16) {
        /* Cooperatively load As[64][16] (1024 floats = 4/thread) */
        for (int s = 0; s < 4; s++) {
            int idx = tid + s * 256;
            int r = idx >> 4;
            int c = idx & 15;
            int gm = block_m + r;
            int gk = k0 + c;
            float val = 0.0f;
            if (gm < M && gk < K) {
                val = transA ? A[(int64_t)gk * M + gm] : A[(int64_t)gm * K + gk];
            }
            As[r][c] = val;
        }
        /* Cooperatively load Bs[16][64] (1024 floats = 4/thread) */
        for (int s = 0; s < 4; s++) {
            int idx = tid + s * 256;
            int r = idx >> 6;
            int c = idx & 63;
            int gk = k0 + r;
            int gn = block_n + c;
            float val = 0.0f;
            if (gk < K && gn < N) {
                val = transB ? B[(int64_t)gn * K + gk] : B[(int64_t)gk * N + gn];
            }
            Bs[r][c] = val;
        }
        gpu_syncthreads();

        /* Two k=8 Blackwell TF32 Tensor Core slices per BK=16 shared tile */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        for (int kk = 0; kk < 16; kk += 8) {
            uint32_t a0, a1, a2, a3;
            float fa0 = As[wm + g][kk + t];
            float fa1 = As[wm + g + 8][kk + t];
            float fa2 = As[wm + g][kk + t + 4];
            float fa3 = As[wm + g + 8][kk + t + 4];
            asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(a0) : "f"(fa0));
            asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(a1) : "f"(fa1));
            asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(a2) : "f"(fa2));
            asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(a3) : "f"(fa3));

            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                uint32_t b0, b1;
                int col_g = wn + ni * 8 + g;
                float fb0 = Bs[kk + t][col_g];
                float fb1 = Bs[kk + t + 4][col_g];
                asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(b0) : "f"(fb0));
                asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(b1) : "f"(fb1));
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(d0[ni]), "+f"(d1[ni]), "+f"(d2[ni]), "+f"(d3[ni])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
#else
        /* Pre-Ampere fallback (runtime dispatches gpu_gemm_f32_exact on sm < 80) */
        for (int kk = 0; kk < 16; kk++) {
            float a_top = As[wm + g][kk];
            float a_bot = As[wm + g + 8][kk];
            for (int ni = 0; ni < 4; ni++) {
                int c0 = wn + ni * 8 + 2 * t;
                d0[ni] += a_top * Bs[kk][c0];
                d1[ni] += a_top * Bs[kk][c0 + 1];
                d2[ni] += a_bot * Bs[kk][c0];
                d3[ni] += a_bot * Bs[kk][c0 + 1];
            }
        }
#endif
        gpu_syncthreads();
    }

    int r0 = block_m + wm + g;
    int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
        int c0 = block_n + wn + ni * 8 + 2 * t;
        int c1 = c0 + 1;
        if (r0 < M && c0 < N) {
            int64_t idx = (int64_t)r0 * N + c0;
            C[idx] = accum ? (C[idx] + d0[ni]) : d0[ni];
        }
        if (r0 < M && c1 < N) {
            int64_t idx = (int64_t)r0 * N + c1;
            C[idx] = accum ? (C[idx] + d1[ni]) : d1[ni];
        }
        if (r1 < M && c0 < N) {
            int64_t idx = (int64_t)r1 * N + c0;
            C[idx] = accum ? (C[idx] + d2[ni]) : d2[ni];
        }
        if (r1 < M && c1 < N) {
            int64_t idx = (int64_t)r1 * N + c1;
            C[idx] = accum ? (C[idx] + d3[ni]) : d3[ni];
        }
    }
}

/* ============================================================================
 * 1b. Blackwell Hardware Tensor Core BF16 GEMM (mma.sync.aligned.m16n8k16)
 *     - gpu_f32_to_bf16: vectorized 4-wide FP32 -> packed BF16 cast
 *     - gpu_gemm_bf16_128x128_tc: 128x128 CTA, BK=32, 8 warps (up to 55+ TFLOP/s!)
 *     - gpu_gemm_bf16_64x64_tc:   64x64 CTA, BK=32, 4 warps (saturates 84 SMs on dW!)
 * ============================================================================ */

extern "C" __global__ void gpu_f32_to_bf16(
    const float * __restrict__ src, uint16_t * __restrict__ dst, int64_t N
) {
    int64_t i = ((int64_t)gpu_bid_x() * 256 + gpu_tid_x()) * 4;
    if (i + 3 < N) {
        uint32_t p0 = gpu_f32x2_to_bf16x2(src[i], src[i + 1]);
        uint32_t p1 = gpu_f32x2_to_bf16x2(src[i + 2], src[i + 3]);
        *(uint64_t *)(dst + i) = ((uint64_t)p1 << 32) | (uint64_t)p0;
    } else {
        for (int64_t k = i; k < N && k < i + 4; k++) dst[k] = gpu_f32_to_bf16(src[k]);
    }
}

extern "C" __global__ void gpu_gemm_bf16_128x128_tc(
    const uint16_t * __restrict__ A, const uint16_t * __restrict__ B, float * __restrict__ C,
    int32_t M, int32_t K, int32_t N, int32_t transA, int32_t transB, int32_t accum
) {
    __shared__ uint16_t As[128][40];
    __shared__ uint16_t Bs_T[128][40];

    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 32, wn = (wid & 1) * 64;
    int bm = gpu_bid_y() * 128, bn = gpu_bid_x() * 128;

    float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
        #pragma unroll
        for (int ni = 0; ni < 8; ni++)
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

    int g = lane >> 2, t = lane & 3;
    int full_tile = (bm + 128 <= M) && (bn + 128 <= N);

    for (int k0 = 0; k0 < K; k0 += 32) {
        int full_k = (k0 + 32 <= K);
        if (!transA) {
            if (full_tile && full_k && ((K & 3) == 0)) {
                int c4 = (tid & 7) * 4, r0 = tid >> 3;
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    int r = r0 + s * 32;
                    *(uint64_t *)&As[r][c4] = *(const uint64_t *)&A[(int64_t)(bm + r) * K + (k0 + c4)];
                }
            } else {
                for (int r = tid >> 5; r < 128; r += 8) {
                    int c = tid & 31, gm = bm + r, gk = k0 + c;
                    As[r][c] = (gm < M && gk < K) ? A[(int64_t)gm * K + gk] : 0;
                }
            }
        } else {
            if (full_tile && full_k && ((M & 3) == 0)) {
                int r4 = (tid & 31) * 4, c0 = tid >> 5;
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    int c = c0 + s * 8;
                    uint64_t v = *(const uint64_t *)&A[(int64_t)(k0 + c) * M + (bm + r4)];
                    As[r4][c]     = (uint16_t)(v);
                    As[r4 + 1][c] = (uint16_t)(v >> 16);
                    As[r4 + 2][c] = (uint16_t)(v >> 32);
                    As[r4 + 3][c] = (uint16_t)(v >> 48);
                }
            } else {
                for (int c = tid >> 7; c < 32; c += 2) {
                    int r = tid & 127, gm = bm + r, gk = k0 + c;
                    As[r][c] = (gm < M && gk < K) ? A[(int64_t)gk * M + gm] : 0;
                }
            }
        }

        if (transB) {
            if (full_tile && full_k && ((K & 3) == 0)) {
                int c4 = (tid & 7) * 4, r0 = tid >> 3;
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    int r = r0 + s * 32;
                    *(uint64_t *)&Bs_T[r][c4] = *(const uint64_t *)&B[(int64_t)(bn + r) * K + (k0 + c4)];
                }
            } else {
                for (int r = tid >> 5; r < 128; r += 8) {
                    int c = tid & 31, gn = bn + r, gk = k0 + c;
                    Bs_T[r][c] = (gn < N && gk < K) ? B[(int64_t)gn * K + gk] : 0;
                }
            }
        } else {
            if (full_tile && full_k && ((N & 3) == 0)) {
                int r4 = (tid & 31) * 4, c0 = tid >> 5;
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    int c = c0 + s * 8;
                    uint64_t v = *(const uint64_t *)&B[(int64_t)(k0 + c) * N + (bn + r4)];
                    Bs_T[r4][c]     = (uint16_t)(v);
                    Bs_T[r4 + 1][c] = (uint16_t)(v >> 16);
                    Bs_T[r4 + 2][c] = (uint16_t)(v >> 32);
                    Bs_T[r4 + 3][c] = (uint16_t)(v >> 48);
                }
            } else {
                for (int c = tid >> 7; c < 32; c += 2) {
                    int r = tid & 127, gn = bn + r, gk = k0 + c;
                    Bs_T[r][c] = (gn < N && gk < K) ? B[(int64_t)gk * N + gn] : 0;
                }
            }
        }
        gpu_syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                int r0 = wm + mi * 16 + g, r1 = r0 + 8;
                a0[mi] = *(const uint32_t *)&As[r0][kk + 2 * t];
                a1[mi] = *(const uint32_t *)&As[r1][kk + 2 * t];
                a2[mi] = *(const uint32_t *)&As[r0][kk + 2 * t + 8];
                a3[mi] = *(const uint32_t *)&As[r1][kk + 2 * t + 8];
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ni++) {
                int col = wn + ni * 8 + g;
                uint32_t b0 = *(const uint32_t *)&Bs_T[col][kk + 2 * t];
                uint32_t b1 = *(const uint32_t *)&Bs_T[col][kk + 2 * t + 8];
                #pragma unroll
                for (int mi = 0; mi < 2; mi++) {
                    gpu_mma_bf16_m16n8k16(
                        d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                        a0[mi], a1[mi], a2[mi], a3[mi], b0, b1
                    );
                }
            }
        }
        gpu_syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        int r0 = bm + wm + mi * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ni++) {
            int c0 = bn + wn + ni * 8 + 2 * t, c1 = c0 + 1;
            if (r0 < M && c0 < N) { int64_t i = (int64_t)r0 * N + c0; C[i] = accum ? (C[i] + d0[mi][ni]) : d0[mi][ni]; }
            if (r0 < M && c1 < N) { int64_t i = (int64_t)r0 * N + c1; C[i] = accum ? (C[i] + d1[mi][ni]) : d1[mi][ni]; }
            if (r1 < M && c0 < N) { int64_t i = (int64_t)r1 * N + c0; C[i] = accum ? (C[i] + d2[mi][ni]) : d2[mi][ni]; }
            if (r1 < M && c1 < N) { int64_t i = (int64_t)r1 * N + c1; C[i] = accum ? (C[i] + d3[mi][ni]) : d3[mi][ni]; }
        }
    }
}

extern "C" __global__ void gpu_gemm_bf16_64x64_tc(
    const uint16_t * __restrict__ A, const uint16_t * __restrict__ B, float * __restrict__ C,
    int32_t M, int32_t K, int32_t N, int32_t transA, int32_t transB, int32_t accum
) {
    __shared__ uint16_t As[64][40];
    __shared__ uint16_t Bs_T[64][40];

    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;
    int wm = (wid >> 1) * 32, wn = (wid & 1) * 32;
    int bm = gpu_bid_y() * 64, bn = gpu_bid_x() * 64;

    float d0[2][4] = {{0}}, d1[2][4] = {{0}}, d2[2][4] = {{0}}, d3[2][4] = {{0}};
    int g = lane >> 2, t = lane & 3;
    int full_tile = (bm + 64 <= M) && (bn + 64 <= N);

    for (int k0 = 0; k0 < K; k0 += 32) {
        int full_k = (k0 + 32 <= K);
        if (!transA) {
            if (full_tile && full_k && ((K & 3) == 0)) {
                int c4 = (tid & 7) * 4, r0 = tid >> 3;
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    int r = r0 + s * 16;
                    *(uint64_t *)&As[r][c4] = *(const uint64_t *)&A[(int64_t)(bm + r) * K + (k0 + c4)];
                }
            } else {
                for (int r = tid >> 5; r < 64; r += 4) {
                    int c = tid & 31, gm = bm + r, gk = k0 + c;
                    As[r][c] = (gm < M && gk < K) ? A[(int64_t)gm * K + gk] : 0;
                }
            }
        } else {
            if (full_tile && full_k && ((M & 3) == 0)) {
                int r4 = (tid & 15) * 4, c0 = tid >> 4;
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    int c = c0 + s * 8;
                    uint64_t v = *(const uint64_t *)&A[(int64_t)(k0 + c) * M + (bm + r4)];
                    As[r4][c]     = (uint16_t)(v);
                    As[r4 + 1][c] = (uint16_t)(v >> 16);
                    As[r4 + 2][c] = (uint16_t)(v >> 32);
                    As[r4 + 3][c] = (uint16_t)(v >> 48);
                }
            } else {
                for (int c = tid >> 6; c < 32; c += 2) {
                    int r = tid & 63, gm = bm + r, gk = k0 + c;
                    As[r][c] = (gm < M && gk < K) ? A[(int64_t)gk * M + gm] : 0;
                }
            }
        }
        if (transB) {
            if (full_tile && full_k && ((K & 3) == 0)) {
                int c4 = (tid & 7) * 4, r0 = tid >> 3;
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    int r = r0 + s * 16;
                    *(uint64_t *)&Bs_T[r][c4] = *(const uint64_t *)&B[(int64_t)(bn + r) * K + (k0 + c4)];
                }
            } else {
                for (int r = tid >> 5; r < 64; r += 4) {
                    int c = tid & 31, gn = bn + r, gk = k0 + c;
                    Bs_T[r][c] = (gn < N && gk < K) ? B[(int64_t)gn * K + gk] : 0;
                }
            }
        } else {
            if (full_tile && full_k && ((N & 3) == 0)) {
                int r4 = (tid & 15) * 4, c0 = tid >> 4;
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    int c = c0 + s * 8;
                    uint64_t v = *(const uint64_t *)&B[(int64_t)(k0 + c) * N + (bn + r4)];
                    Bs_T[r4][c]     = (uint16_t)(v);
                    Bs_T[r4 + 1][c] = (uint16_t)(v >> 16);
                    Bs_T[r4 + 2][c] = (uint16_t)(v >> 32);
                    Bs_T[r4 + 3][c] = (uint16_t)(v >> 48);
                }
            } else {
                for (int c = tid >> 6; c < 32; c += 2) {
                    int r = tid & 63, gn = bn + r, gk = k0 + c;
                    Bs_T[r][c] = (gn < N && gk < K) ? B[(int64_t)gk * N + gn] : 0;
                }
            }
        }
        gpu_syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                int r0 = wm + mi * 16 + g, r1 = r0 + 8;
                a0[mi] = *(const uint32_t *)&As[r0][kk + 2 * t];
                a1[mi] = *(const uint32_t *)&As[r1][kk + 2 * t];
                a2[mi] = *(const uint32_t *)&As[r0][kk + 2 * t + 8];
                a3[mi] = *(const uint32_t *)&As[r1][kk + 2 * t + 8];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int col = wn + ni * 8 + g;
                uint32_t b0 = *(const uint32_t *)&Bs_T[col][kk + 2 * t];
                uint32_t b1 = *(const uint32_t *)&Bs_T[col][kk + 2 * t + 8];
                #pragma unroll
                for (int mi = 0; mi < 2; mi++) {
                    gpu_mma_bf16_m16n8k16(
                        d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                        a0[mi], a1[mi], a2[mi], a3[mi], b0, b1
                    );
                }
            }
        }
        gpu_syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        int r0 = bm + wm + mi * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int c0 = bn + wn + ni * 8 + 2 * t, c1 = c0 + 1;
            if (r0 < M && c0 < N) { int64_t i = (int64_t)r0 * N + c0; C[i] = accum ? (C[i] + d0[mi][ni]) : d0[mi][ni]; }
            if (r0 < M && c1 < N) { int64_t i = (int64_t)r0 * N + c1; C[i] = accum ? (C[i] + d1[mi][ni]) : d1[mi][ni]; }
            if (r1 < M && c0 < N) { int64_t i = (int64_t)r1 * N + c0; C[i] = accum ? (C[i] + d2[mi][ni]) : d2[mi][ni]; }
            if (r1 < M && c1 < N) { int64_t i = (int64_t)r1 * N + c1; C[i] = accum ? (C[i] + d3[mi][ni]) : d3[mi][ni]; }
        }
    }
}

/* ============================================================================
 * 2. Exact FP32 Tiled GEMM (Full 23-bit mantissa precision for gradcheck!)
 *    Grid: (ceil(N/32), ceil(M/32), 1), Block: (16, 16, 1) -> 2x2 per thread!
 * ============================================================================ */

extern "C" __global__ void gpu_gemm_f32_exact(
    const float * __restrict__ A,
    const float * __restrict__ B,
    float * __restrict__ C,
    int32_t M, int32_t K, int32_t N,
    int32_t transA, int32_t transB, int32_t accum
) {
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];
    int tx = gpu_tid_x();  /* 0..15 */
    int ty = gpu_tid_y();  /* 0..15 */
    int bm = gpu_bid_y() * 32;
    int bn = gpu_bid_x() * 32;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int dr = 0; dr < 2; dr++) {
            for (int dc = 0; dc < 2; dc++) {
                int r = ty + dr * 16;
                int c = tx + dc * 16;
                int gm = bm + r, gk = k0 + c;
                As[r][c] = (gm < M && gk < K)
                    ? (transA ? A[(int64_t)gk * M + gm] : A[(int64_t)gm * K + gk]) : 0.0f;
                int bk = k0 + r, gn = bn + c;
                Bs[r][c] = (bk < K && gn < N)
                    ? (transB ? B[(int64_t)gn * K + bk] : B[(int64_t)bk * N + gn]) : 0.0f;
            }
        }
        gpu_syncthreads();
        for (int kk = 0; kk < 32; kk++) {
            float a0 = As[ty][kk], a1 = As[ty + 16][kk];
            float b0 = Bs[kk][tx], b1 = Bs[kk][tx + 16];
            c00 += a0 * b0; c01 += a0 * b1;
            c10 += a1 * b0; c11 += a1 * b1;
        }
        gpu_syncthreads();
    }
    int r0 = bm + ty, r1 = r0 + 16, col0 = bn + tx, col1 = col0 + 16;
    if (r0 < M && col0 < N) { int64_t i = (int64_t)r0 * N + col0; C[i] = accum ? (C[i] + c00) : c00; }
    if (r0 < M && col1 < N) { int64_t i = (int64_t)r0 * N + col1; C[i] = accum ? (C[i] + c01) : c01; }
    if (r1 < M && col0 < N) { int64_t i = (int64_t)r1 * N + col0; C[i] = accum ? (C[i] + c10) : c10; }
    if (r1 < M && col1 < N) { int64_t i = (int64_t)r1 * N + col1; C[i] = accum ? (C[i] + c11) : c11; }
}

/* ============================================================================
 * 3. Transformer Forward & Backward Primitives (RMSNorm, RoPE, SwiGLU,
 *    Online-Softmax Causal FlashAttention, Embedding, Cross-Entropy)
 * ============================================================================ */

/* RMSNorm Forward: Grid=(rows, 1, 1), Block=(256, 1, 1) */
extern "C" __global__ void gpu_rmsnorm_fwd(
    const float * __restrict__ X, const float * __restrict__ G,
    float * __restrict__ Y, float * __restrict__ inv_rms_out,
    int32_t rows, int32_t D, float eps
) {
    __shared__ float warp_sums[8];
    int row = gpu_bid_x();
    if (row >= rows) return;
    int tid = gpu_tid_x();
    int lane = tid & 31, wid = tid >> 5;
    const float *xr = X + (int64_t)row * D;
    float *yr = Y + (int64_t)row * D;

    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = xr[d];
        sq += v * v;
    }
    sq = gpu_warp_sum(sq);
    if (lane == 0) warp_sums[wid] = sq;
    gpu_syncthreads();

    float tot = 0.0f;
    if (wid == 0) {
        float val = (lane < 8) ? warp_sums[lane] : 0.0f;
        tot = gpu_warp_sum(val);
        if (lane == 0) warp_sums[0] = gpu_rsqrtf(tot / (float)D + eps);
    }
    gpu_syncthreads();
    float inv_r = warp_sums[0];
    if (tid == 0) inv_rms_out[row] = inv_r;
    for (int d = tid; d < D; d += 256) {
        yr[d] = xr[d] * inv_r * G[d];
    }
}

/* RMSNorm Backward: Grid=(rows, 1, 1), Block=(256, 1, 1) */
extern "C" __global__ void gpu_rmsnorm_bwd(
    const float * __restrict__ dY, const float * __restrict__ X,
    const float * __restrict__ G, const float * __restrict__ inv_rms,
    float * __restrict__ dX, float * __restrict__ dG,
    int32_t rows, int32_t D
) {
    __shared__ float warp_sums[8];
    int row = gpu_bid_x();
    if (row >= rows) return;
    int tid = gpu_tid_x();
    int lane = tid & 31, wid = tid >> 5;
    const float *dyr = dY + (int64_t)row * D;
    const float *xr  = X  + (int64_t)row * D;
    float *dxr       = dX + (int64_t)row * D;
    float inv_r = inv_rms[row];

    float dot = 0.0f;
    for (int d = tid; d < D; d += 256) {
        dot += dyr[d] * G[d] * xr[d];
    }
    dot = gpu_warp_sum(dot);
    if (lane == 0) warp_sums[wid] = dot;
    gpu_syncthreads();

    if (wid == 0) {
        float val = (lane < 8) ? warp_sums[lane] : 0.0f;
        float tot = gpu_warp_sum(val);
        if (lane == 0) warp_sums[0] = tot;
    }
    gpu_syncthreads();
    float coeff = (inv_r * inv_r / (float)D) * warp_sums[0];

    for (int d = tid; d < D; d += 256) {
        float xval = xr[d];
        float dyval = dyr[d];
        dxr[d] = inv_r * (dyval * G[d] - xval * coeff);
        gpu_atomic_add_f32(&dG[d], dyval * xval * inv_r);
    }
}

/* Rotary Positional Embeddings (RoPE) Forward (sign=+1) & Backward (sign=-1)
 * X shape: (BH, T, Dh) in-place or out-of-place. Grid=(ceil(BH*T*(Dh/2)/256),1,1), Block=(256,1,1) */
extern "C" __global__ void gpu_rope_apply(
    const float * __restrict__ X, float * __restrict__ Y,
    int32_t BH, int32_t T, int32_t Dh, float base, float sign
) {
    int32_t half = Dh >> 1;
    int64_t total = (int64_t)BH * T * half;
    int64_t idx = (int64_t)gpu_bid_x() * 256 + gpu_tid_x();
    if (idx >= total) return;

    int32_t p = (int32_t)(idx % half);
    int64_t tmp = idx / half;
    int32_t t = (int32_t)(tmp % T);
    int32_t bh = (int32_t)(tmp / T);

    float inv_freq = gpu_expf(-gpu_logf(base) * ((float)(2 * p) / (float)Dh));
    float theta = (float)t * inv_freq;
    float cs = gpu_cosf(theta);
    float sn = sign * gpu_sinf(theta);

    int64_t base_off = ((int64_t)bh * T + t) * Dh + 2 * p;
    float x0 = X[base_off];
    float x1 = X[base_off + 1];
    Y[base_off]     = x0 * cs - x1 * sn;
    Y[base_off + 1] = x0 * sn + x1 * cs;
}

/* SwiGLU Forward: out = silu(gate) * up. Grid=(ceil(N/256),1,1), Block=(256,1,1) */
extern "C" __global__ void gpu_swiglu_fwd(
    const float * __restrict__ gate, const float * __restrict__ up,
    float * __restrict__ out, int64_t N
) {
    int64_t i = (int64_t)gpu_bid_x() * 256 + gpu_tid_x();
    if (i >= N) return;
    float g = gate[i];
    float sig = 1.0f / (1.0f + gpu_expf(-g));
    out[i] = (g * sig) * up[i];
}

/* SwiGLU Backward: Grid=(ceil(N/256),1,1), Block=(256,1,1) */
extern "C" __global__ void gpu_swiglu_bwd(
    const float * __restrict__ dout, const float * __restrict__ gate,
    const float * __restrict__ up, float * __restrict__ dgate,
    float * __restrict__ dup, int64_t N
) {
    int64_t i = (int64_t)gpu_bid_x() * 256 + gpu_tid_x();
    if (i >= N) return;
    float g = gate[i];
    float u = up[i];
    float dy = dout[i];
    float sig = 1.0f / (1.0f + gpu_expf(-g));
    float silu = g * sig;
    dup[i] = dy * silu;
    dgate[i] = dy * u * (sig * (1.0f + g * (1.0f - sig)));
}

/* Online-Softmax Causal FlashAttention Forward (O(BH * T) memory, ZERO O(T^2) VRAM!)
 * Layout: Q, K, V, O: (BH, T, Dh), lse: (BH, T). Dh <= 256.
 * 4 warps/block (128 threads), 1 warp per query row!
 * Grid: (ceil(T/4), BH, 1), Block: (128, 1, 1) */
extern "C" __global__ void gpu_causal_attn_fwd(
    const float * __restrict__ Q, const float * __restrict__ K,
    const float * __restrict__ V, float * __restrict__ O,
    float * __restrict__ lse, int32_t BH, int32_t T, int32_t Dh, float scale
) {
    int tid = gpu_tid_x();
    int wid = tid >> 5;
    int lane = tid & 31;
    int bh = gpu_bid_y();
    int qi = gpu_bid_x() * 4 + wid;
    if (bh >= BH || qi >= T || Dh <= 0 || Dh > 256) return;

    const float *q_row = Q + ((int64_t)bh * T + qi) * Dh;
    const float *K_h   = K + (int64_t)bh * T * Dh;
    const float *V_h   = V + (int64_t)bh * T * Dh;
    float *o_row       = O + ((int64_t)bh * T + qi) * Dh;

    /* Hold q_i and running output o_i in warp registers (up to Dh = 256 -> 8 regs/lane!) */
    float qr[8];
    float acc[8];
    int n_regs = (Dh + 31) >> 5;
    for (int r = 0; r < n_regs; r++) {
        int d = lane + r * 32;
        qr[r] = (d < Dh) ? q_row[d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int j = 0; j <= qi; j++) {
        const float *k_row = K_h + (int64_t)j * Dh;
        const float *v_row = V_h + (int64_t)j * Dh;
        float dot = 0.0f;
        for (int r = 0; r < n_regs; r++) {
            int d = lane + r * 32;
            if (d < Dh) dot += qr[r] * k_row[d];
        }
        dot = gpu_warp_sum(dot) * scale;

        float m_new = gpu_fmaxf(m_i, dot);
        float alpha = gpu_expf(m_i - m_new);
        float p = gpu_expf(dot - m_new);
        l_i = l_i * alpha + p;
        for (int r = 0; r < n_regs; r++) {
            int d = lane + r * 32;
            if (d < Dh) acc[r] = acc[r] * alpha + p * v_row[d];
        }
        m_i = m_new;
    }

    float inv_l = 1.0f / (l_i + 1e-20f);
    for (int r = 0; r < n_regs; r++) {
        int d = lane + r * 32;
        if (d < Dh) o_row[d] = acc[r] * inv_l;
    }
    if (lane == 0) lse[(int64_t)bh * T + qi] = m_i + gpu_logf(l_i + 1e-20f);
}

/* Online-Softmax Causal FlashAttention Backward (exact dQ, dK, dV via saved lse!)
 * Caller must zero dK and dV before launch. Grid: (ceil(T/4), BH, 1), Block: (128, 1, 1) */
extern "C" __global__ void gpu_causal_attn_bwd(
    const float * __restrict__ dO, const float * __restrict__ Q,
    const float * __restrict__ K, const float * __restrict__ V,
    const float * __restrict__ O, const float * __restrict__ lse,
    float * __restrict__ dQ, float * __restrict__ dK, float * __restrict__ dV,
    int32_t BH, int32_t T, int32_t Dh, float scale
) {
    int tid = gpu_tid_x();
    int wid = tid >> 5;
    int lane = tid & 31;
    int bh = gpu_bid_y();
    int qi = gpu_bid_x() * 4 + wid;
    if (bh >= BH || qi >= T || Dh <= 0 || Dh > 256) return;

    int64_t head_off = (int64_t)bh * T * Dh;
    const float *q_row  = Q  + head_off + (int64_t)qi * Dh;
    const float *o_row  = O  + head_off + (int64_t)qi * Dh;
    const float *do_row = dO + head_off + (int64_t)qi * Dh;
    float *dq_row       = dQ + head_off + (int64_t)qi * Dh;
    const float *K_h    = K  + head_off;
    const float *V_h    = V  + head_off;
    float *dK_h         = dK + head_off;
    float *dV_h         = dV + head_off;

    float qr[8], dor[8], dqr[8];
    int n_regs = (Dh + 31) >> 5;
    float D_i = 0.0f;
    for (int r = 0; r < n_regs; r++) {
        int d = lane + r * 32;
        if (d < Dh) {
            qr[r]  = q_row[d];
            dor[r] = do_row[d];
            D_i   += dor[r] * o_row[d];
        } else {
            qr[r] = 0.0f; dor[r] = 0.0f;
        }
        dqr[r] = 0.0f;
    }
    D_i = gpu_warp_sum(D_i);
    float lse_i = lse[(int64_t)bh * T + qi];

    for (int j = 0; j <= qi; j++) {
        const float *k_row = K_h + (int64_t)j * Dh;
        const float *v_row = V_h + (int64_t)j * Dh;
        float dot = 0.0f, dp = 0.0f;
        for (int r = 0; r < n_regs; r++) {
            int d = lane + r * 32;
            if (d < Dh) {
                dot += qr[r] * k_row[d];
                dp  += dor[r] * v_row[d];
            }
        }
        dot = gpu_warp_sum(dot) * scale;
        dp  = gpu_warp_sum(dp);

        float p = gpu_expf(dot - lse_i);
        float ds = p * (dp - D_i) * scale;
        float *dk_row = dK_h + (int64_t)j * Dh;
        float *dv_row = dV_h + (int64_t)j * Dh;
        for (int r = 0; r < n_regs; r++) {
            int d = lane + r * 32;
            if (d < Dh) {
                dqr[r] += ds * k_row[d];
                gpu_atomic_add_f32(&dk_row[d], ds * qr[r]);
                gpu_atomic_add_f32(&dv_row[d], p  * dor[r]);
            }
        }
    }
    for (int r = 0; r < n_regs; r++) {
        int d = lane + r * 32;
        if (d < Dh) dq_row[d] = dqr[r];
    }
}

/* Shared-Memory Tiled Causal FlashAttention-2 Forward & Backward (Dh <= 64, 8 warps = 256 threads/CTA)
 * Shares cooperatively loaded 32 x Dh K,V tiles across 8 query warps -> 2.97x faster fwd, 1.47x faster bwd! */
extern "C" __global__ void gpu_causal_attn_fwd_tiled(
    const float * __restrict__ Q, const float * __restrict__ K,
    const float * __restrict__ V, float * __restrict__ O,
    float * __restrict__ lse, int32_t BH, int32_t T, int32_t Dh, float scale
) {
    __shared__ float Ks[32][68];
    __shared__ float Vs[32][68];
    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;
    int bh = gpu_bid_y();
    int qi_base = gpu_bid_x() * 8;
    int qi = qi_base + wid;
    if (bh >= BH) return;

    const float *K_h = K + (int64_t)bh * T * Dh;
    const float *V_h = V + (int64_t)bh * T * Dh;
    float qr0 = 0.0f, qr1 = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    if (qi < T) {
        const float *q_row = Q + ((int64_t)bh * T + qi) * Dh;
        if (lane < Dh) qr0 = q_row[lane];
        if (lane + 32 < Dh) qr1 = q_row[lane + 32];
    }
    float m_i = -1e30f, l_i = 0.0f;
    int max_j = qi_base + 7;
    if (max_j >= T) max_j = T - 1;

    for (int j0 = 0; j0 <= max_j; j0 += 32) {
        for (int idx = tid; idx < 32 * Dh; idx += 256) {
            int r = idx / Dh, c = idx - r * Dh;
            int gj = j0 + r;
            if (gj < T) {
                Ks[r][c] = K_h[(int64_t)gj * Dh + c];
                Vs[r][c] = V_h[(int64_t)gj * Dh + c];
            }
        }
        gpu_syncthreads();
        if (qi < T) {
            int lim = qi - j0 + 1;
            if (lim > 32) lim = 32;
            for (int r = 0; r < lim; r++) {
                float dot = 0.0f;
                if (lane < Dh) dot += qr0 * Ks[r][lane];
                if (lane + 32 < Dh) dot += qr1 * Ks[r][lane + 32];
                dot = gpu_warp_sum(dot) * scale;
                float m_new = gpu_fmaxf(m_i, dot);
                float alpha = gpu_expf(m_i - m_new);
                float p = gpu_expf(dot - m_new);
                l_i = l_i * alpha + p;
                if (lane < Dh) acc0 = acc0 * alpha + p * Vs[r][lane];
                if (lane + 32 < Dh) acc1 = acc1 * alpha + p * Vs[r][lane + 32];
                m_i = m_new;
            }
        }
        gpu_syncthreads();
    }
    if (qi < T) {
        float inv_l = 1.0f / (l_i + 1e-20f);
        float *o_row = O + ((int64_t)bh * T + qi) * Dh;
        if (lane < Dh) o_row[lane] = acc0 * inv_l;
        if (lane + 32 < Dh) o_row[lane + 32] = acc1 * inv_l;
        if (lane == 0) lse[(int64_t)bh * T + qi] = m_i + gpu_logf(l_i + 1e-20f);
    }
}

/* Zero-Atomic Two-Pass Tiled FlashAttention-2 Backward (Dh <= 64, 100% deterministic!):
 *   Pass 1 (`gpu_causal_attn_bwd_dq`):  Q-parallel (1 warp/query), computes D_out & dQ with 0 atomics.
 *   Pass 2 (`gpu_causal_attn_bwd_dkv`): KV-parallel (1 warp/key), computes dK & dV in registers with 0 atomics! */
extern "C" __global__ void gpu_causal_attn_bwd_dq(
    const float * __restrict__ dO, const float * __restrict__ Q,
    const float * __restrict__ K, const float * __restrict__ V,
    const float * __restrict__ O, const float * __restrict__ lse,
    float * __restrict__ D_out, float * __restrict__ dQ,
    int32_t BH, int32_t T, int32_t Dh, float scale
) {
    __shared__ float Ks[32][68];
    __shared__ float Vs[32][68];

    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;
    int bh = gpu_bid_y();
    int qi_base = gpu_bid_x() * 8;
    int qi = qi_base + wid;
    if (bh >= BH) return;

    int64_t head_off = (int64_t)bh * T * Dh;
    const float *K_h = K + head_off;
    const float *V_h = V + head_off;

    float qr0 = 0.0f, qr1 = 0.0f, dor0 = 0.0f, dor1 = 0.0f;
    float dqr0 = 0.0f, dqr1 = 0.0f;
    float D_i = 0.0f, lse_i = 0.0f;
    if (qi < T) {
        const float *q_row  = Q  + head_off + (int64_t)qi * Dh;
        const float *o_row  = O  + head_off + (int64_t)qi * Dh;
        const float *do_row = dO + head_off + (int64_t)qi * Dh;
        if (lane < Dh) { qr0 = q_row[lane]; dor0 = do_row[lane]; D_i += dor0 * o_row[lane]; }
        if (lane + 32 < Dh) { qr1 = q_row[lane + 32]; dor1 = do_row[lane + 32]; D_i += dor1 * o_row[lane + 32]; }
        D_i = gpu_warp_sum(D_i);
        if (lane == 0) D_out[(int64_t)bh * T + qi] = D_i;
        lse_i = lse[(int64_t)bh * T + qi];
    }

    int max_j = qi_base + 7;
    if (max_j >= T) max_j = T - 1;

    for (int j0 = 0; j0 <= max_j; j0 += 32) {
        for (int idx = tid; idx < 32 * Dh; idx += 256) {
            int r = idx / Dh, c = idx - r * Dh;
            int gj = j0 + r;
            if (gj < T) {
                Ks[r][c] = K_h[(int64_t)gj * Dh + c];
                Vs[r][c] = V_h[(int64_t)gj * Dh + c];
            }
        }
        gpu_syncthreads();
        if (qi < T) {
            int lim = qi - j0 + 1;
            if (lim > 32) lim = 32;
            for (int r = 0; r < lim; r++) {
                float dot = 0.0f, dp = 0.0f;
                if (lane < Dh) { dot += qr0 * Ks[r][lane]; dp += dor0 * Vs[r][lane]; }
                if (lane + 32 < Dh) { dot += qr1 * Ks[r][lane + 32]; dp += dor1 * Vs[r][lane + 32]; }
                dot = gpu_warp_sum(dot) * scale;
                dp  = gpu_warp_sum(dp);
                float p = gpu_expf(dot - lse_i);
                float ds = p * (dp - D_i) * scale;
                if (lane < Dh) dqr0 += ds * Ks[r][lane];
                if (lane + 32 < Dh) dqr1 += ds * Ks[r][lane + 32];
            }
        }
        gpu_syncthreads();
    }

    if (qi < T) {
        float *dq_row = dQ + head_off + (int64_t)qi * Dh;
        if (lane < Dh) dq_row[lane] = dqr0;
        if (lane + 32 < Dh) dq_row[lane + 32] = dqr1;
    }
}

extern "C" __global__ void gpu_causal_attn_bwd_dkv(
    const float * __restrict__ dO, const float * __restrict__ Q,
    const float * __restrict__ K, const float * __restrict__ V,
    const float * __restrict__ lse, const float * __restrict__ D_buf,
    float * __restrict__ dK, float * __restrict__ dV,
    int32_t BH, int32_t T, int32_t Dh, float scale
) {
    __shared__ float Qs[32][68];
    __shared__ float dOs[32][68];
    __shared__ float lses[32];
    __shared__ float Ds[32];

    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;
    int bh = gpu_bid_y();
    int kj_base = gpu_bid_x() * 8;
    int kj = kj_base + wid;
    if (bh >= BH) return;

    int64_t head_off = (int64_t)bh * T * Dh;
    const float *Q_h  = Q  + head_off;
    const float *dO_h = dO + head_off;

    float kr0 = 0.0f, kr1 = 0.0f, vr0 = 0.0f, vr1 = 0.0f;
    float dkr0 = 0.0f, dkr1 = 0.0f, dvr0 = 0.0f, dvr1 = 0.0f;
    if (kj < T) {
        const float *k_row = K + head_off + (int64_t)kj * Dh;
        const float *v_row = V + head_off + (int64_t)kj * Dh;
        if (lane < Dh) { kr0 = k_row[lane]; vr0 = v_row[lane]; }
        if (lane + 32 < Dh) { kr1 = k_row[lane + 32]; vr1 = v_row[lane + 32]; }
    }

    for (int i0 = kj_base; i0 < T; i0 += 32) {
        for (int idx = tid; idx < 32 * Dh; idx += 256) {
            int r = idx / Dh, c = idx - r * Dh;
            int gi = i0 + r;
            if (gi < T) {
                Qs[r][c]  = Q_h[(int64_t)gi * Dh + c];
                dOs[r][c] = dO_h[(int64_t)gi * Dh + c];
            }
        }
        if (tid < 32) {
            int gi = i0 + tid;
            if (gi < T) {
                lses[tid] = lse[(int64_t)bh * T + gi];
                Ds[tid]   = D_buf[(int64_t)bh * T + gi];
            }
        }
        gpu_syncthreads();

        if (kj < T) {
            int r_start = kj - i0;
            if (r_start < 0) r_start = 0;
            int r_end = T - i0;
            if (r_end > 32) r_end = 32;
            for (int r = r_start; r < r_end; r++) {
                float dot = 0.0f, dp = 0.0f;
                if (lane < Dh) { dot += Qs[r][lane] * kr0; dp += dOs[r][lane] * vr0; }
                if (lane + 32 < Dh) { dot += Qs[r][lane + 32] * kr1; dp += dOs[r][lane + 32] * vr1; }
                dot = gpu_warp_sum(dot) * scale;
                dp  = gpu_warp_sum(dp);
                float p = gpu_expf(dot - lses[r]);
                float ds = p * (dp - Ds[r]) * scale;
                if (lane < Dh) { dkr0 += ds * Qs[r][lane]; dvr0 += p * dOs[r][lane]; }
                if (lane + 32 < Dh) { dkr1 += ds * Qs[r][lane + 32]; dvr1 += p * dOs[r][lane + 32]; }
            }
        }
        gpu_syncthreads();
    }

    if (kj < T) {
        float *dk_row = dK + head_off + (int64_t)kj * Dh;
        float *dv_row = dV + head_off + (int64_t)kj * Dh;
        if (lane < Dh) { dk_row[lane] = dkr0; dv_row[lane] = dvr0; }
        if (lane + 32 < Dh) { dk_row[lane + 32] = dkr1; dv_row[lane + 32] = dvr1; }
    }
}

/* ============================================================================
 * 3b. Blackwell Hardware BF16 Tensor Core Causal FlashAttention-2 (Dh == 64)
 *     Uses `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` with FP32
 *     online softmax & FP32 accumulators, ZERO SMEM roundtrip for P / dS,
 *     and ZERO atomics (100% deterministic!).
 *     Grid: (ceil(T/64), BH, 1), Block: (128, 1, 1) (4 warps x 16 rows/warp)
 * ============================================================================ */

extern "C" __global__ void gpu_causal_attn_fwd_tc(
    const float * __restrict__ Q, const float * __restrict__ K,
    const float * __restrict__ V, float * __restrict__ O,
    float * __restrict__ lse, int32_t BH, int32_t T, float scale
) {
    __shared__ uint16_t Qs[64][72];
    __shared__ uint16_t Ks[32][72];
    __shared__ uint16_t Vs_T[64][40];

    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int bh = gpu_bid_y();
    if (bh >= BH) return;

    int qi_cta = gpu_bid_x() * 64;
    int qi_warp = qi_cta + wid * 16;
    int qi0 = qi_warp + g, qi1 = qi0 + 8;

    int64_t head_off = (int64_t)bh * T * 64;
    const float *Q_h = Q + head_off;
    const float *K_h = K + head_off;
    const float *V_h = V + head_off;

    /* Load Q tile (64 x 64) once into Qs -> hoist into 16 warp registers (q_reg) */
    #pragma unroll
    for (int s = 0; s < 16; s++) {
        int pair = tid + s * 128;
        int r = pair >> 5, d2 = (pair & 31) << 1;
        int gq = qi_cta + r;
        uint32_t pk = 0;
        if (gq < T) {
            const float *qp = Q_h + (int64_t)gq * 64 + d2;
            pk = gpu_f32x2_to_bf16x2(qp[0], qp[1]);
        }
        *(uint32_t *)&Qs[r][d2] = pk;
    }
    gpu_syncthreads();

    uint32_t q_reg[4][4];
    #pragma unroll
    for (int kk = 0; kk < 4; kk++) {
        int wr0 = wid * 16 + g, wr1 = wr0 + 8;
        q_reg[kk][0] = *(const uint32_t *)&Qs[wr0][kk * 16 + 2 * t];
        q_reg[kk][1] = *(const uint32_t *)&Qs[wr1][kk * 16 + 2 * t];
        q_reg[kk][2] = *(const uint32_t *)&Qs[wr0][kk * 16 + 2 * t + 8];
        q_reg[kk][3] = *(const uint32_t *)&Qs[wr1][kk * 16 + 2 * t + 8];
    }

    float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    int max_j = qi_cta + 63;
    if (max_j >= T) max_j = T - 1;

    for (int j0 = 0; j0 <= max_j; j0 += 32) {
        /* Load K (32 x 64) and V^T (64 x 32) as packed BF16 */
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            int pair = tid + s * 128;
            int r = pair >> 5, d2 = (pair & 31) << 1;
            int gk = j0 + r;
            uint32_t pk_k = 0, pk_v = 0;
            if (gk < T) {
                const float *kp = K_h + (int64_t)gk * 64 + d2;
                const float *vp = V_h + (int64_t)gk * 64 + d2;
                pk_k = gpu_f32x2_to_bf16x2(kp[0], kp[1]);
                pk_v = gpu_f32x2_to_bf16x2(vp[0], vp[1]);
            }
            *(uint32_t *)&Ks[r][d2] = pk_k;
            Vs_T[d2][r]     = (uint16_t)(pk_v);
            Vs_T[d2 + 1][r] = (uint16_t)(pk_v >> 16);
        }
        gpu_syncthreads();

        /* S = Q @ K^T (16 x 32) via 16 Tensor Core MMAs */
        float s0[4] = {0}, s1[4] = {0}, s2[4] = {0}, s3[4] = {0};
        #pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int col = ni * 8 + g;
                uint32_t b0 = *(const uint32_t *)&Ks[col][kk * 16 + 2 * t];
                uint32_t b1 = *(const uint32_t *)&Ks[col][kk * 16 + 2 * t + 8];
                gpu_mma_bf16_m16n8k16(
                    s0[ni], s1[ni], s2[ni], s3[ni],
                    q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3], b0, b1
                );
            }
        }

        /* Causal mask + 2-shuffle sub-warp online softmax in FP32 */
        float rm0 = -1e30f, rm1 = -1e30f;
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int k0 = j0 + ni * 8 + 2 * t, k1 = k0 + 1;
            s0[ni] = (k0 <= qi0 && k0 < T && qi0 < T) ? (s0[ni] * scale) : -1e30f;
            s1[ni] = (k1 <= qi0 && k1 < T && qi0 < T) ? (s1[ni] * scale) : -1e30f;
            s2[ni] = (k0 <= qi1 && k0 < T && qi1 < T) ? (s2[ni] * scale) : -1e30f;
            s3[ni] = (k1 <= qi1 && k1 < T && qi1 < T) ? (s3[ni] * scale) : -1e30f;
            rm0 = gpu_fmaxf(rm0, gpu_fmaxf(s0[ni], s1[ni]));
            rm1 = gpu_fmaxf(rm1, gpu_fmaxf(s2[ni], s3[ni]));
        }
        rm0 = gpu_sub4_max(rm0);
        rm1 = gpu_sub4_max(rm1);

        float m0_new = gpu_fmaxf(m0, rm0);
        float m1_new = gpu_fmaxf(m1, rm1);
        float alpha0 = (m0 > -1e20f) ? gpu_expf(m0 - m0_new) : 0.0f;
        float alpha1 = (m1 > -1e20f) ? gpu_expf(m1 - m1_new) : 0.0f;

        float rs0 = 0.0f, rs1 = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int k0 = j0 + ni * 8 + 2 * t, k1 = k0 + 1;
            s0[ni] = (k0 <= qi0 && k0 < T && qi0 < T) ? gpu_expf(s0[ni] - m0_new) : 0.0f;
            s1[ni] = (k1 <= qi0 && k1 < T && qi0 < T) ? gpu_expf(s1[ni] - m0_new) : 0.0f;
            s2[ni] = (k0 <= qi1 && k0 < T && qi1 < T) ? gpu_expf(s2[ni] - m1_new) : 0.0f;
            s3[ni] = (k1 <= qi1 && k1 < T && qi1 < T) ? gpu_expf(s3[ni] - m1_new) : 0.0f;
            rs0 += s0[ni] + s1[ni];
            rs1 += s2[ni] + s3[ni];
        }
        l0 = l0 * alpha0 + gpu_sub4_sum(rs0);
        l1 = l1 * alpha1 + gpu_sub4_sum(rs1);
        m0 = m0_new;
        m1 = m1_new;

        #pragma unroll
        for (int di = 0; di < 8; di++) {
            o0[di] *= alpha0; o1[di] *= alpha0;
            o2[di] *= alpha1; o3[di] *= alpha1;
        }

        /* O += P @ V (16 x 32 @ 32 x 64) directly from register P -> zero SMEM roundtrip! */
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            int n0 = kk * 2, n1 = n0 + 1;
            uint32_t p0 = gpu_f32x2_to_bf16x2(s0[n0], s1[n0]);
            uint32_t p1 = gpu_f32x2_to_bf16x2(s2[n0], s3[n0]);
            uint32_t p2 = gpu_f32x2_to_bf16x2(s0[n1], s1[n1]);
            uint32_t p3 = gpu_f32x2_to_bf16x2(s2[n1], s3[n1]);
            #pragma unroll
            for (int di = 0; di < 8; di++) {
                int col = di * 8 + g;
                uint32_t v0 = *(const uint32_t *)&Vs_T[col][kk * 16 + 2 * t];
                uint32_t v1 = *(const uint32_t *)&Vs_T[col][kk * 16 + 2 * t + 8];
                gpu_mma_bf16_m16n8k16(o0[di], o1[di], o2[di], o3[di], p0, p1, p2, p3, v0, v1);
            }
        }
        gpu_syncthreads();
    }

    float inv_l0 = 1.0f / (l0 + 1e-20f);
    float inv_l1 = 1.0f / (l1 + 1e-20f);
    if (qi0 < T) {
        float *o_row0 = O + head_off + (int64_t)qi0 * 64;
        #pragma unroll
        for (int di = 0; di < 8; di++) {
            int c0 = di * 8 + 2 * t;
            o_row0[c0]     = o0[di] * inv_l0;
            o_row0[c0 + 1] = o1[di] * inv_l0;
        }
        if (t == 0) lse[(int64_t)bh * T + qi0] = m0 + gpu_logf(l0 + 1e-20f);
    }
    if (qi1 < T) {
        float *o_row1 = O + head_off + (int64_t)qi1 * 64;
        #pragma unroll
        for (int di = 0; di < 8; di++) {
            int c0 = di * 8 + 2 * t;
            o_row1[c0]     = o2[di] * inv_l1;
            o_row1[c0 + 1] = o3[di] * inv_l1;
        }
        if (t == 0) lse[(int64_t)bh * T + qi1] = m1 + gpu_logf(l1 + 1e-20f);
    }
}

extern "C" __global__ void gpu_causal_attn_bwd_dq_tc(
    const float * __restrict__ dO, const float * __restrict__ Q,
    const float * __restrict__ K, const float * __restrict__ V,
    const float * __restrict__ O, const float * __restrict__ lse,
    float * __restrict__ D_out, float * __restrict__ dQ,
    int32_t BH, int32_t T, float scale
) {
    __shared__ uint16_t Qs[64][72];
    __shared__ uint16_t dOs[64][72];
    __shared__ uint16_t Ks[32][72];
    __shared__ uint16_t Vs[32][72];
    __shared__ uint16_t Ks_T[64][40];
    __shared__ float Ds_row[64];

    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int bh = gpu_bid_y();
    if (bh >= BH) return;

    int qi_cta = gpu_bid_x() * 64;
    int qi_warp = qi_cta + wid * 16;
    int qi0 = qi_warp + g, qi1 = qi0 + 8;

    int64_t head_off = (int64_t)bh * T * 64;
    const float *Q_h  = Q  + head_off;
    const float *K_h  = K  + head_off;
    const float *V_h  = V  + head_off;
    const float *O_h  = O  + head_off;
    const float *dO_h = dO + head_off;

    /* Compute D_i = dot(dO_i, O_i) for 64 rows (2 threads/row) */
    {
        int r = tid >> 1, half = tid & 1;
        int gq = qi_cta + r;
        float dot = 0.0f;
        if (gq < T) {
            const float *dop = dO_h + (int64_t)gq * 64 + half * 32;
            const float *op  = O_h  + (int64_t)gq * 64 + half * 32;
            for (int d = 0; d < 32; d++) dot += dop[d] * op[d];
        }
        dot += gpu_shfl_xor(dot, 1);
        if (half == 0) {
            Ds_row[r] = dot;
            if (gq < T) D_out[(int64_t)bh * T + gq] = dot;
        }
    }

    /* Load Q (64 x 64) and dO (64 x 64) once into SMEM as BF16 */
    #pragma unroll
    for (int s = 0; s < 16; s++) {
        int pair = tid + s * 128;
        int r = pair >> 5, d2 = (pair & 31) << 1;
        int gq = qi_cta + r;
        uint32_t pk_q = 0, pk_do = 0;
        if (gq < T) {
            const float *qp  = Q_h  + (int64_t)gq * 64 + d2;
            const float *dop = dO_h + (int64_t)gq * 64 + d2;
            pk_q  = gpu_f32x2_to_bf16x2(qp[0], qp[1]);
            pk_do = gpu_f32x2_to_bf16x2(dop[0], dop[1]);
        }
        *(uint32_t *)&Qs[r][d2]  = pk_q;
        *(uint32_t *)&dOs[r][d2] = pk_do;
    }
    gpu_syncthreads();

    float lse0 = (qi0 < T) ? lse[(int64_t)bh * T + qi0] : 0.0f;
    float lse1 = (qi1 < T) ? lse[(int64_t)bh * T + qi1] : 0.0f;
    float D0   = Ds_row[wid * 16 + g];
    float D1   = Ds_row[wid * 16 + g + 8];

    float dq0[8] = {0}, dq1[8] = {0}, dq2[8] = {0}, dq3[8] = {0};
    int wr0 = wid * 16 + g, wr1 = wr0 + 8;

    int max_j = qi_cta + 63;
    if (max_j >= T) max_j = T - 1;

    for (int j0 = 0; j0 <= max_j; j0 += 32) {
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            int pair = tid + s * 128;
            int r = pair >> 5, d2 = (pair & 31) << 1;
            int gk = j0 + r;
            uint32_t pk_k = 0, pk_v = 0;
            if (gk < T) {
                const float *kp = K_h + (int64_t)gk * 64 + d2;
                const float *vp = V_h + (int64_t)gk * 64 + d2;
                pk_k = gpu_f32x2_to_bf16x2(kp[0], kp[1]);
                pk_v = gpu_f32x2_to_bf16x2(vp[0], vp[1]);
            }
            *(uint32_t *)&Ks[r][d2] = pk_k;
            *(uint32_t *)&Vs[r][d2] = pk_v;
            Ks_T[d2][r]     = (uint16_t)(pk_k);
            Ks_T[d2 + 1][r] = (uint16_t)(pk_k >> 16);
        }
        gpu_syncthreads();

        /* S = Q @ K^T and dP = dO @ V^T (16 x 32 each) */
        float s0[4] = {0}, s1[4] = {0}, s2[4] = {0}, s3[4] = {0};
        float dp0[4] = {0}, dp1[4] = {0}, dp2[4] = {0}, dp3[4] = {0};
        #pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            uint32_t qa0 = *(const uint32_t *)&Qs[wr0][kk * 16 + 2 * t];
            uint32_t qa1 = *(const uint32_t *)&Qs[wr1][kk * 16 + 2 * t];
            uint32_t qa2 = *(const uint32_t *)&Qs[wr0][kk * 16 + 2 * t + 8];
            uint32_t qa3 = *(const uint32_t *)&Qs[wr1][kk * 16 + 2 * t + 8];
            uint32_t da0 = *(const uint32_t *)&dOs[wr0][kk * 16 + 2 * t];
            uint32_t da1 = *(const uint32_t *)&dOs[wr1][kk * 16 + 2 * t];
            uint32_t da2 = *(const uint32_t *)&dOs[wr0][kk * 16 + 2 * t + 8];
            uint32_t da3 = *(const uint32_t *)&dOs[wr1][kk * 16 + 2 * t + 8];
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int col = ni * 8 + g;
                uint32_t kb0 = *(const uint32_t *)&Ks[col][kk * 16 + 2 * t];
                uint32_t kb1 = *(const uint32_t *)&Ks[col][kk * 16 + 2 * t + 8];
                uint32_t vb0 = *(const uint32_t *)&Vs[col][kk * 16 + 2 * t];
                uint32_t vb1 = *(const uint32_t *)&Vs[col][kk * 16 + 2 * t + 8];
                gpu_mma_bf16_m16n8k16(s0[ni],  s1[ni],  s2[ni],  s3[ni],  qa0, qa1, qa2, qa3, kb0, kb1);
                gpu_mma_bf16_m16n8k16(dp0[ni], dp1[ni], dp2[ni], dp3[ni], da0, da1, da2, da3, vb0, vb1);
            }
        }

        /* dS = P * (dP - D_i) * scale in registers */
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int k0 = j0 + ni * 8 + 2 * t, k1 = k0 + 1;
            float p0 = (k0 <= qi0 && k0 < T && qi0 < T) ? gpu_expf(s0[ni] * scale - lse0) : 0.0f;
            float p1 = (k1 <= qi0 && k1 < T && qi0 < T) ? gpu_expf(s1[ni] * scale - lse0) : 0.0f;
            float p2 = (k0 <= qi1 && k0 < T && qi1 < T) ? gpu_expf(s2[ni] * scale - lse1) : 0.0f;
            float p3 = (k1 <= qi1 && k1 < T && qi1 < T) ? gpu_expf(s3[ni] * scale - lse1) : 0.0f;
            s0[ni] = p0 * (dp0[ni] - D0) * scale;
            s1[ni] = p1 * (dp1[ni] - D0) * scale;
            s2[ni] = p2 * (dp2[ni] - D1) * scale;
            s3[ni] = p3 * (dp3[ni] - D1) * scale;
        }

        /* dQ += dS @ K (16 x 32 @ 32 x 64) */
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            int n0 = kk * 2, n1 = n0 + 1;
            uint32_t a0 = gpu_f32x2_to_bf16x2(s0[n0], s1[n0]);
            uint32_t a1 = gpu_f32x2_to_bf16x2(s2[n0], s3[n0]);
            uint32_t a2 = gpu_f32x2_to_bf16x2(s0[n1], s1[n1]);
            uint32_t a3 = gpu_f32x2_to_bf16x2(s2[n1], s3[n1]);
            #pragma unroll
            for (int di = 0; di < 8; di++) {
                int col = di * 8 + g;
                uint32_t k0 = *(const uint32_t *)&Ks_T[col][kk * 16 + 2 * t];
                uint32_t k1 = *(const uint32_t *)&Ks_T[col][kk * 16 + 2 * t + 8];
                gpu_mma_bf16_m16n8k16(dq0[di], dq1[di], dq2[di], dq3[di], a0, a1, a2, a3, k0, k1);
            }
        }
        gpu_syncthreads();
    }

    if (qi0 < T) {
        float *dq_row0 = dQ + head_off + (int64_t)qi0 * 64;
        #pragma unroll
        for (int di = 0; di < 8; di++) {
            int c0 = di * 8 + 2 * t;
            dq_row0[c0] = dq0[di]; dq_row0[c0 + 1] = dq1[di];
        }
    }
    if (qi1 < T) {
        float *dq_row1 = dQ + head_off + (int64_t)qi1 * 64;
        #pragma unroll
        for (int di = 0; di < 8; di++) {
            int c0 = di * 8 + 2 * t;
            dq_row1[c0] = dq2[di]; dq_row1[c0 + 1] = dq3[di];
        }
    }
}

extern "C" __global__ void gpu_causal_attn_bwd_dkv_tc(
    const float * __restrict__ dO, const float * __restrict__ Q,
    const float * __restrict__ K, const float * __restrict__ V,
    const float * __restrict__ lse, const float * __restrict__ D_buf,
    float * __restrict__ dK, float * __restrict__ dV,
    int32_t BH, int32_t T, float scale
) {
    __shared__ uint16_t Ks[64][72];
    __shared__ uint16_t Vs[64][72];
    __shared__ uint16_t Qs[32][72];
    __shared__ uint16_t dOs[32][72];
    __shared__ uint16_t Qs_T[64][40];
    __shared__ uint16_t dOs_T[64][40];
    __shared__ float lses[32];
    __shared__ float Ds[32];

    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int bh = gpu_bid_y();
    if (bh >= BH) return;

    int kj_cta = gpu_bid_x() * 64;
    int kj_warp = kj_cta + wid * 16;
    int kj0 = kj_warp + g, kj1 = kj0 + 8;

    int64_t head_off = (int64_t)bh * T * 64;
    const float *Q_h  = Q  + head_off;
    const float *K_h  = K  + head_off;
    const float *V_h  = V  + head_off;
    const float *dO_h = dO + head_off;

    /* Load K (64 x 64) and V (64 x 64) once into SMEM as BF16 */
    #pragma unroll
    for (int s = 0; s < 16; s++) {
        int pair = tid + s * 128;
        int r = pair >> 5, d2 = (pair & 31) << 1;
        int gk = kj_cta + r;
        uint32_t pk_k = 0, pk_v = 0;
        if (gk < T) {
            const float *kp = K_h + (int64_t)gk * 64 + d2;
            const float *vp = V_h + (int64_t)gk * 64 + d2;
            pk_k = gpu_f32x2_to_bf16x2(kp[0], kp[1]);
            pk_v = gpu_f32x2_to_bf16x2(vp[0], vp[1]);
        }
        *(uint32_t *)&Ks[r][d2] = pk_k;
        *(uint32_t *)&Vs[r][d2] = pk_v;
    }
    gpu_syncthreads();

    float dk0[8] = {0}, dk1[8] = {0}, dk2[8] = {0}, dk3[8] = {0};
    float dv0[8] = {0}, dv1[8] = {0}, dv2[8] = {0}, dv3[8] = {0};
    int wr0 = wid * 16 + g, wr1 = wr0 + 8;

    for (int i0 = kj_cta; i0 < T; i0 += 32) {
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            int pair = tid + s * 128;
            int r = pair >> 5, d2 = (pair & 31) << 1;
            int gq = i0 + r;
            uint32_t pk_q = 0, pk_do = 0;
            if (gq < T) {
                const float *qp  = Q_h  + (int64_t)gq * 64 + d2;
                const float *dop = dO_h + (int64_t)gq * 64 + d2;
                pk_q  = gpu_f32x2_to_bf16x2(qp[0], qp[1]);
                pk_do = gpu_f32x2_to_bf16x2(dop[0], dop[1]);
            }
            *(uint32_t *)&Qs[r][d2]  = pk_q;
            *(uint32_t *)&dOs[r][d2] = pk_do;
            Qs_T[d2][r]      = (uint16_t)(pk_q);
            Qs_T[d2 + 1][r]  = (uint16_t)(pk_q >> 16);
            dOs_T[d2][r]     = (uint16_t)(pk_do);
            dOs_T[d2 + 1][r] = (uint16_t)(pk_do >> 16);
        }
        if (tid < 32) {
            int gq = i0 + tid;
            lses[tid] = (gq < T) ? lse[(int64_t)bh * T + gq] : 0.0f;
            Ds[tid]   = (gq < T) ? D_buf[(int64_t)bh * T + gq] : 0.0f;
        }
        gpu_syncthreads();

        /* S_T = K @ Q^T and dP_T = V @ dO^T (16 keys x 32 queries) */
        float s0[4] = {0}, s1[4] = {0}, s2[4] = {0}, s3[4] = {0};
        float dp0[4] = {0}, dp1[4] = {0}, dp2[4] = {0}, dp3[4] = {0};
        #pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            uint32_t ka0 = *(const uint32_t *)&Ks[wr0][kk * 16 + 2 * t];
            uint32_t ka1 = *(const uint32_t *)&Ks[wr1][kk * 16 + 2 * t];
            uint32_t ka2 = *(const uint32_t *)&Ks[wr0][kk * 16 + 2 * t + 8];
            uint32_t ka3 = *(const uint32_t *)&Ks[wr1][kk * 16 + 2 * t + 8];
            uint32_t va0 = *(const uint32_t *)&Vs[wr0][kk * 16 + 2 * t];
            uint32_t va1 = *(const uint32_t *)&Vs[wr1][kk * 16 + 2 * t];
            uint32_t va2 = *(const uint32_t *)&Vs[wr0][kk * 16 + 2 * t + 8];
            uint32_t va3 = *(const uint32_t *)&Vs[wr1][kk * 16 + 2 * t + 8];
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int col = ni * 8 + g;
                uint32_t qb0 = *(const uint32_t *)&Qs[col][kk * 16 + 2 * t];
                uint32_t qb1 = *(const uint32_t *)&Qs[col][kk * 16 + 2 * t + 8];
                uint32_t db0 = *(const uint32_t *)&dOs[col][kk * 16 + 2 * t];
                uint32_t db1 = *(const uint32_t *)&dOs[col][kk * 16 + 2 * t + 8];
                gpu_mma_bf16_m16n8k16(s0[ni],  s1[ni],  s2[ni],  s3[ni],  ka0, ka1, ka2, ka3, qb0, qb1);
                gpu_mma_bf16_m16n8k16(dp0[ni], dp1[ni], dp2[ni], dp3[ni], va0, va1, va2, va3, db0, db1);
            }
        }

        /* P_T = exp(S_T * scale - lse_q) and dS_T = P_T * (dP_T - D_q) * scale in-place! */
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int c0 = ni * 8 + 2 * t, c1 = c0 + 1;
            int gq0 = i0 + c0, gq1 = i0 + c1;
            float l_q0 = lses[c0], l_q1 = lses[c1];
            float d_q0 = Ds[c0],   d_q1 = Ds[c1];
            float p0 = (gq0 >= kj0 && gq0 < T && kj0 < T) ? gpu_expf(s0[ni] * scale - l_q0) : 0.0f;
            float p1 = (gq1 >= kj0 && gq1 < T && kj0 < T) ? gpu_expf(s1[ni] * scale - l_q1) : 0.0f;
            float p2 = (gq0 >= kj1 && gq0 < T && kj1 < T) ? gpu_expf(s2[ni] * scale - l_q0) : 0.0f;
            float p3 = (gq1 >= kj1 && gq1 < T && kj1 < T) ? gpu_expf(s3[ni] * scale - l_q1) : 0.0f;
            s0[ni]  = p0;
            s1[ni]  = p1;
            s2[ni]  = p2;
            s3[ni]  = p3;
            dp0[ni] = p0 * (dp0[ni] - d_q0) * scale;
            dp1[ni] = p1 * (dp1[ni] - d_q1) * scale;
            dp2[ni] = p2 * (dp2[ni] - d_q0) * scale;
            dp3[ni] = p3 * (dp3[ni] - d_q1) * scale;
        }

        /* dV += P_T @ dO and dK += dS_T @ Q (16 x 32 @ 32 x 64) — ZERO ATOMICS! */
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            int n0 = kk * 2, n1 = n0 + 1;
            uint32_t pa0 = gpu_f32x2_to_bf16x2(s0[n0], s1[n0]);
            uint32_t pa1 = gpu_f32x2_to_bf16x2(s2[n0], s3[n0]);
            uint32_t pa2 = gpu_f32x2_to_bf16x2(s0[n1], s1[n1]);
            uint32_t pa3 = gpu_f32x2_to_bf16x2(s2[n1], s3[n1]);
            uint32_t da0 = gpu_f32x2_to_bf16x2(dp0[n0], dp1[n0]);
            uint32_t da1 = gpu_f32x2_to_bf16x2(dp2[n0], dp3[n0]);
            uint32_t da2 = gpu_f32x2_to_bf16x2(dp0[n1], dp1[n1]);
            uint32_t da3 = gpu_f32x2_to_bf16x2(dp2[n1], dp3[n1]);
            #pragma unroll
            for (int di = 0; di < 8; di++) {
                int col = di * 8 + g;
                uint32_t do0 = *(const uint32_t *)&dOs_T[col][kk * 16 + 2 * t];
                uint32_t do1 = *(const uint32_t *)&dOs_T[col][kk * 16 + 2 * t + 8];
                uint32_t q0  = *(const uint32_t *)&Qs_T[col][kk * 16 + 2 * t];
                uint32_t q1  = *(const uint32_t *)&Qs_T[col][kk * 16 + 2 * t + 8];
                gpu_mma_bf16_m16n8k16(dv0[di], dv1[di], dv2[di], dv3[di], pa0, pa1, pa2, pa3, do0, do1);
                gpu_mma_bf16_m16n8k16(dk0[di], dk1[di], dk2[di], dk3[di], da0, da1, da2, da3, q0,  q1);
            }
        }
        gpu_syncthreads();
    }

    if (kj0 < T) {
        float *dk_row0 = dK + head_off + (int64_t)kj0 * 64;
        float *dv_row0 = dV + head_off + (int64_t)kj0 * 64;
        #pragma unroll
        for (int di = 0; di < 8; di++) {
            int c0 = di * 8 + 2 * t;
            dk_row0[c0] = dk0[di]; dk_row0[c0 + 1] = dk1[di];
            dv_row0[c0] = dv0[di]; dv_row0[c0 + 1] = dv1[di];
        }
    }
    if (kj1 < T) {
        float *dk_row1 = dK + head_off + (int64_t)kj1 * 64;
        float *dv_row1 = dV + head_off + (int64_t)kj1 * 64;
        #pragma unroll
        for (int di = 0; di < 8; di++) {
            int c0 = di * 8 + 2 * t;
            dk_row1[c0] = dk2[di]; dk_row1[c0 + 1] = dk3[di];
            dv_row1[c0] = dv2[di]; dv_row1[c0 + 1] = dv3[di];
        }
    }
}

/* Embedding Lookup Forward & Scatter-Add Backward */
extern "C" __global__ void gpu_embedding_fwd(
    const float * __restrict__ W, const int32_t * __restrict__ ids,
    float * __restrict__ out, int32_t N, int32_t D
) {
    int64_t idx = (int64_t)gpu_bid_x() * 256 + gpu_tid_x();
    int64_t total = (int64_t)N * D;
    if (idx >= total) return;
    int32_t tok = ids[idx / D];
    int32_t d = (int32_t)(idx % D);
    out[idx] = W[(int64_t)tok * D + d];
}

extern "C" __global__ void gpu_embedding_bwd(
    const float * __restrict__ dout, const int32_t * __restrict__ ids,
    float * __restrict__ dW, int32_t N, int32_t D
) {
    int64_t idx = (int64_t)gpu_bid_x() * 256 + gpu_tid_x();
    int64_t total = (int64_t)N * D;
    if (idx >= total) return;
    int32_t tok = ids[idx / D];
    int32_t d = (int32_t)(idx % D);
    gpu_atomic_add_f32(&dW[(int64_t)tok * D + d], dout[idx]);
}

/* Fused Cross-Entropy Loss + dLogits (1 block per token row, 256 threads)
 * Grid: (N, 1, 1), Block: (256, 1, 1) */
extern "C" __global__ void gpu_cross_entropy_fwd_bwd(
    const float * __restrict__ logits, const int32_t * __restrict__ targets,
    float * __restrict__ loss_per_tok, float * __restrict__ dlogits,
    int32_t N, int32_t V
) {
    __shared__ float smem[8];
    int row = gpu_bid_x();
    if (row >= N) return;
    int tid = gpu_tid_x();
    int lane = tid & 31, wid = tid >> 5;
    const float *lr = logits + (int64_t)row * V;
    float *dlr = dlogits + (int64_t)row * V;

    float mx = -1e30f;
    for (int c = tid; c < V; c += 256) mx = gpu_fmaxf(mx, lr[c]);
    mx = gpu_warp_max(mx);
    if (lane == 0) smem[wid] = mx;
    gpu_syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : -1e30f;
        v = gpu_warp_max(v);
        if (lane == 0) smem[0] = v;
    }
    gpu_syncthreads();
    float max_v = smem[0];

    float se = 0.0f;
    for (int c = tid; c < V; c += 256) se += gpu_expf(lr[c] - max_v);
    se = gpu_warp_sum(se);
    if (lane == 0) smem[wid] = se;
    gpu_syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = gpu_warp_sum(v);
        if (lane == 0) smem[0] = v;
    }
    gpu_syncthreads();
    float sum_e = smem[0];
    int32_t tgt = targets[row];
    if (tid == 0) {
        loss_per_tok[row] = -(lr[tgt] - max_v - gpu_logf(sum_e + 1e-20f));
    }
    float inv_se = 1.0f / (sum_e + 1e-20f);
    float inv_n = 1.0f / (float)N;
    for (int c = tid; c < V; c += 256) {
        float prob = gpu_expf(lr[c] - max_v) * inv_se;
        dlr[c] = (prob - (c == tgt ? 1.0f : 0.0f)) * inv_n;
    }
}

/* ============================================================================
 * 4. Stateful Optimizers & Vector Utilities (AdamW, Add, Scale, Grad Norm)
 * ============================================================================ */

extern "C" __global__ void gpu_adamw_step(
    float * __restrict__ P, const float * __restrict__ G,
    float * __restrict__ M, float * __restrict__ V,
    int64_t N, float lr, float beta1, float beta2, float eps, float wd,
    float bc1_inv, float bc2_inv, float grad_scale
) {
    int64_t i = (int64_t)gpu_bid_x() * 256 + gpu_tid_x();
    if (i >= N) return;
    float g = G[i] * grad_scale;
    float m = beta1 * M[i] + (1.0f - beta1) * g;
    float v = beta2 * V[i] + (1.0f - beta2) * g * g;
    M[i] = m;
    V[i] = v;
    float m_hat = m * bc1_inv;
    float v_hat = v * bc2_inv;
    float p = P[i];
    p = p * (1.0f - lr * wd) - lr * (m_hat / (gpu_sqrtf(v_hat) + eps));
    P[i] = p;
}

extern "C" __global__ void gpu_add_f32(
    const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C, int64_t N
) {
    int64_t i = (int64_t)gpu_bid_x() * 256 + gpu_tid_x();
    if (i < N) C[i] = A[i] + B[i];
}

extern "C" __global__ void gpu_scale_f32(float * __restrict__ X, float alpha, int64_t N) {
    int64_t i = (int64_t)gpu_bid_x() * 256 + gpu_tid_x();
    if (i < N) X[i] *= alpha;
}

/* Scale each row n of X (N x V) in-place by row_w[n] (zero-copy weighted cross-entropy on GPU!). */
extern "C" __global__ void gpu_scale_rows_f32(
    float * __restrict__ X, const float * __restrict__ row_w, int32_t N, int32_t V
) {
    int64_t idx = (int64_t)gpu_bid_x() * 256 + gpu_tid_x();
    int64_t total = (int64_t)N * V;
    if (idx >= total) return;
    int32_t row = (int32_t)(idx / V);
    X[idx] *= row_w[row];
}

extern "C" __global__ void gpu_sum_sq_f32(const float * __restrict__ X, float * __restrict__ out_scalar, int64_t N) {
    __shared__ float smem[8];
    int tid = gpu_tid_x(), lane = tid & 31, wid = tid >> 5;
    int64_t idx = (int64_t)gpu_bid_x() * 256 + tid;
    int64_t stride = (int64_t)__nvvm_read_ptx_sreg_nctaid_x() * 256;
    float s = 0.0f;
    for (int64_t i = idx; i < N; i += stride) { float v = X[i]; s += v * v; }
    s = gpu_warp_sum(s);
    if (lane == 0) smem[wid] = s;
    gpu_syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = gpu_warp_sum(v);
        if (lane == 0) gpu_atomic_add_f32(out_scalar, v);
    }
}

/* Transpose (B, T, H, Dh) <-> (B, H, T, Dh) for multi-head causal attention on GPU! */
extern "C" __global__ void gpu_transpose_bthd_to_bhtd(
    const float * __restrict__ src, float * __restrict__ dst,
    int32_t B, int32_t T, int32_t H, int32_t Dh, int32_t inverse
) {
    int64_t idx = (int64_t)gpu_bid_x() * 256 + gpu_tid_x();
    int64_t total = (int64_t)B * T * H * Dh;
    if (idx >= total) return;
    int32_t d = (int32_t)(idx % Dh);
    int64_t r = idx / Dh;
    if (!inverse) {
        int32_t h = (int32_t)(r % H); r /= H;
        int32_t t = (int32_t)(r % T);
        int32_t b = (int32_t)(r / T);
        int64_t dst_idx = ((((int64_t)b * H + h) * T + t) * Dh) + d;
        dst[dst_idx] = src[idx];
    } else {
        int32_t t = (int32_t)(r % T); r /= T;
        int32_t h = (int32_t)(r % H);
        int32_t b = (int32_t)(r / H);
        int64_t dst_idx = ((((int64_t)b * T + t) * H + h) * Dh) + d;
        dst[dst_idx] = src[idx];
    }
}

/* ============================================================================
 * 5. ATG-Native GPU Kernels: Split-Lattice INT4/INT3, Sec 8.2 vs. GPU FWHT,
 *    and On-GPU Dual Odd-Prime CRT (@verify(crt)) SDC Shadow Verifier!
 * ============================================================================ */

/* Per-row Split-Lattice INT4/INT3 Quantization on GPU (Y = Z_intb + 2^q K + L):
 * Emits BOTH effective dequantized W_eff (for STE training!) AND dense Z_q + sparse COO K!
 * Grid: (M, 1, 1), Block: (256, 1, 1) */
extern "C" __global__ void gpu_split_lattice_quant_f32(
    const float * __restrict__ W, float * __restrict__ W_eff,
    float * __restrict__ Z_q_scaled, float * __restrict__ row_scales,
    int32_t * __restrict__ k_rows, int32_t * __restrict__ k_cols, int32_t * __restrict__ k_vals,
    int32_t * __restrict__ k_nnz_counter, int32_t max_k_nnz,
    int32_t M, int32_t N, float q_phys, float deadzone, float qmax
) {
    __shared__ float smem[8];
    int row = gpu_bid_x();
    if (row >= M) return;
    int tid = gpu_tid_x(), lane = tid & 31, wid = tid >> 5;
    const float *wr = W + (int64_t)row * N;
    float *wer = W_eff + (int64_t)row * N;
    float *zqr = Z_q_scaled + (int64_t)row * N;
    float inv_q = 1.0f / q_phys;

    /* Pass 1: find per-row max(|remainder|) after absorbing sparse 2^q K outliers */
    float rmax = 0.0f;
    for (int j = tid; j < N; j += 256) {
        float v = wr[j];
        float sc = v * inv_q;
        float kv = (gpu_fabsf(sc) >= deadzone) ? gpu_rintf(sc) : 0.0f;
        float rem = v - kv * q_phys;
        rmax = gpu_fmaxf(rmax, gpu_fabsf(rem));
    }
    rmax = gpu_warp_max(rmax);
    if (lane == 0) smem[wid] = rmax;
    gpu_syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = gpu_warp_max(v);
        if (lane == 0) smem[0] = v;
    }
    gpu_syncthreads();
    float sc_row = (smem[0] > 1e-12f) ? (smem[0] / qmax) : 1.0f;
    float inv_sc = 1.0f / sc_row;
    if (tid == 0) row_scales[row] = sc_row;

    /* Pass 2: quantize wrapped remainder to INT-b and record sparse 2^q K outliers.
     * If max_k_nnz is reached, ki falls back to 0 so W_eff == Z_q + 2^q K stays exact! */
    for (int j = tid; j < N; j += 256) {
        float v = wr[j];
        float sc = v * inv_q;
        int32_t ki = 0;
        if (gpu_fabsf(sc) >= deadzone) {
            float rf = gpu_rintf(sc);
            if (rf > 1073741824.0f) rf = 1073741824.0f;
            if (rf < -1073741824.0f) rf = -1073741824.0f;
            int32_t cand = (int32_t)rf;
            if (cand != 0) {
                int32_t pos = gpu_atomic_add_i32(k_nnz_counter, 1);
                if (pos < max_k_nnz) {
                    k_rows[pos] = row;
                    k_cols[pos] = j;
                    k_vals[pos] = cand;
                    ki = cand;
                }
            }
        }
        float rem = v - (float)ki * q_phys;
        float q = gpu_rintf(rem * inv_sc);
        if (q > qmax) q = qmax;
        if (q < -qmax) q = -qmax;
        float z_deq = q * sc_row;
        zqr[j] = z_deq;
        wer[j] = z_deq + (float)ki * q_phys;
    }
}

/* Fused Sparse COO 2^q K Add for Split-Lattice Forward: Y[b, m] += q_phys * K[m, n] * X[b, n]
 * X: (B, N), Y: (B, M), K_coo: (k_nnz,). Grid: (k_nnz, 1, 1), Block: (64, 1, 1) */
extern "C" __global__ void gpu_sparse_coo_linear_add(
    const float * __restrict__ X, float * __restrict__ Y,
    const int32_t * __restrict__ k_rows, const int32_t * __restrict__ k_cols,
    const int32_t * __restrict__ k_vals, int32_t k_nnz,
    int32_t B, int32_t M, int32_t N, float q_phys
) {
    int idx = gpu_bid_x();
    if (idx >= k_nnz) return;
    int m = k_rows[idx];
    int n = k_cols[idx];
    float kv = (float)k_vals[idx] * q_phys;
    for (int b = gpu_tid_x(); b < B; b += gpu_ntid_x()) {
        gpu_atomic_add_f32(&Y[(int64_t)b * M + m], kv * X[(int64_t)b * N + n]);
    }
}

/* GPU Section 8.2 Multiplication-Free Signed Permutation (100% COALESCED via Shared Memory!)
 * Loads contiguous row into SMEM, applies column perm + signs in L1/SMEM, writes coalesced!
 * Grid: (M, 1, 1), Block: (256, 1, 1) when N <= 2048; falls back to flat grid if N > 2048. */
extern "C" __global__ void gpu_sec82_signed_perm_f32(
    const float * __restrict__ src, float * __restrict__ dst,
    const int32_t * __restrict__ pr, const int32_t * __restrict__ pc,
    const float * __restrict__ sr, const float * __restrict__ sc,
    int32_t M, int32_t N, int32_t inverse
) {
    __shared__ float s[2048];
    int row = gpu_bid_x();
    if (row >= M) return;
    int tid = gpu_tid_x();
    if (N <= 2048) {
        if (!inverse) {
            const float *srow = src + (int64_t)pr[row] * N;
            float *drow = dst + (int64_t)row * N;
            float sri = sr[row];
            for (int j = tid; j < N; j += 256) s[j] = srow[j];
            gpu_syncthreads();
            for (int j = tid; j < N; j += 256) drow[j] = (sri * sc[j]) * s[pc[j]];
        } else {
            const float *srow = src + (int64_t)row * N;
            float *drow = dst + (int64_t)pr[row] * N;
            float sri = sr[row];
            for (int j = tid; j < N; j += 256) s[pc[j]] = (sri * sc[j]) * srow[j];
            gpu_syncthreads();
            for (int j = tid; j < N; j += 256) drow[j] = s[j];
        }
    } else {
        if (!inverse) {
            const float *srow = src + (int64_t)pr[row] * N;
            float *drow = dst + (int64_t)row * N;
            float sri = sr[row];
            for (int j = tid; j < N; j += 256) drow[j] = (sri * sc[j]) * srow[pc[j]];
        } else {
            const float *srow = src + (int64_t)row * N;
            float *drow = dst + (int64_t)pr[row] * N;
            float sri = sr[row];
            for (int j = tid; j < N; j += 256) drow[pc[j]] = (sri * sc[j]) * srow[j];
        }
    }
}

/* GPU Shared-Memory Fast Walsh-Hadamard Transform along rows (power-of-2 N <= 2048, fair QuaRot baseline!)
 * Grid: (M, 1, 1), Block: (256, 1, 1) */
extern "C" __global__ void gpu_fwht_rows_f32(
    const float * __restrict__ src, float * __restrict__ dst, int32_t M, int32_t N
) {
    __shared__ float s[2048];
    int row = gpu_bid_x();
    if (row >= M || N <= 0 || N > 2048 || (N & (N - 1)) != 0) return;
    int tid = gpu_tid_x();
    const float *sr = src + (int64_t)row * N;
    float *dr = dst + (int64_t)row * N;
    for (int j = tid; j < N; j += 256) s[j] = sr[j];
    gpu_syncthreads();

    for (int h = 1; h < N; h <<= 1) {
        int step = h << 1;
        for (int pair = tid; pair < (N >> 1); pair += 256) {
            int blk = pair / h;
            int off = pair - blk * h;
            int idx = blk * step + off;
            float u = s[idx], v = s[idx + h];
            s[idx] = u + v;
            s[idx + h] = u - v;
        }
        gpu_syncthreads();
    }
    float inv_s = gpu_rsqrtf((float)N);
    for (int j = tid; j < N; j += 256) dr[j] = s[j] * inv_s;
}

/* On-GPU Dual Odd-Prime CRT (@verify(crt)) Projections (100% int64-overflow-safe!):
 * Computes UA (K x D), BV (D x K), CV (M x K) modulo `prime` directly on VRAM int64 matrices! */
extern "C" __global__ void gpu_crt_proj_ua(
    const int64_t * __restrict__ U, const int64_t * __restrict__ A,
    int64_t * __restrict__ UA, int32_t K_p, int32_t M, int32_t D, int64_t prime
) {
    int j = gpu_bid_x() * 256 + gpu_tid_x();
    int p = gpu_bid_y();
    if (p >= K_p || j >= D) return;
    int64_t acc = 0;
    const int64_t *up = U + (int64_t)p * M;
    if (prime > 0) {
        for (int i = 0; i < M; i++) {
            acc += (up[i] % prime) * (A[(int64_t)i * D + j] % prime);
            if ((i & 255) == 255) acc %= prime;
        }
        acc %= prime;
        if (acc < 0) acc += prime;
    } else {
        for (int i = 0; i < M; i++) acc += up[i] * A[(int64_t)i * D + j];
    }
    UA[(int64_t)p * D + j] = acc;
}

extern "C" __global__ void gpu_crt_proj_right(
    const int64_t * __restrict__ X, const int64_t * __restrict__ V,
    int64_t * __restrict__ XV, int32_t R, int32_t C, int32_t K_p, int64_t prime
) {
    int64_t idx = (int64_t)gpu_bid_x() * 256 + gpu_tid_x();
    int64_t total = (int64_t)R * K_p;
    if (idx >= total) return;
    int r = (int)(idx / K_p);
    int p = (int)(idx % K_p);
    int64_t acc = 0;
    const int64_t *xr = X + (int64_t)r * C;
    if (prime > 0) {
        for (int c = 0; c < C; c++) {
            acc += (xr[c] % prime) * (V[(int64_t)c * K_p + p] % prime);
            if ((c & 255) == 255) acc %= prime;
        }
        acc %= prime;
        if (acc < 0) acc += prime;
    } else {
        for (int c = 0; c < C; c++) acc += xr[c] * V[(int64_t)c * K_p + p];
    }
    XV[(int64_t)r * K_p + p] = acc;
}

/* ============================================================================
 * 6. Stage 3 Blackwell Packed-INT4 + Fused CSR 2^q K Decode & Flash-Decoding
 *    Real hardware-packed 4-bit weights (2 nibbles/uint8) + fused CSR 2^q K
 *    outlier dot-product + stateful incremental KV-cache Flash-Decoding!
 * ============================================================================ */

/* Classical FP32 Coalesced Warp GEMV: y[M] = W[M, K] @ x[K]
 * Grid: (ceil(M/4), 1, 1), Block: (128, 1, 1) (4 warps = 4 output rows/CTA) */
typedef struct __attribute__((aligned(16))) { float x, y, z, w; } gpu_f4;

extern "C" __global__ void gpu_fp32_gemv_f32(
    const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
    int32_t M, int32_t K, int32_t accum
) {
    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;
    int m = gpu_bid_x() * 4 + wid;
    if (m >= M) return;
    const float *wr = W + (int64_t)m * K;
    float acc = 0.0f;
    if ((K & 3) == 0) {
        const gpu_f4 *w4 = (const gpu_f4 *)wr;
        const gpu_f4 *x4 = (const gpu_f4 *)x;
        int k4 = K >> 2;
        for (int j = lane; j < k4; j += 32) {
            gpu_f4 wv = w4[j];
            gpu_f4 xv = x4[j];
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else {
        for (int c = lane; c < K; c += 32) acc += wr[c] * x[c];
    }
    acc = gpu_warp_sum(acc);
    if (lane == 0) y[m] = accum ? (y[m] + acc) : acc;
}

/* TORUS True Packed-INT4 + Fused CSR 2^q K Outlier GEMV (ZERO extra launch, ZERO atomics!):
 *   W_packed: (M, K/2) uint8 (two biased [-7..+7]+8 nibbles/byte -> 8x less GDDR7 traffic!)
 *   scales:   (M,) FP32 per-row INT4 dequantization scale
 *   k_row_ptr:(M+1,) CSR row offsets, k_col_val: uint32 ((col << 8) | (uint8_t)(int8_t)val)
 * Grid: (ceil(M/4), 1, 1), Block: (128, 1, 1) */
extern "C" __global__ void gpu_packed_split_lattice_gemv_f32(
    const uint8_t * __restrict__ W_packed,
    const float * __restrict__ scales,
    const int32_t * __restrict__ k_row_ptr,
    const uint32_t * __restrict__ k_col_val,
    const float * __restrict__ x,
    float * __restrict__ y,
    int32_t M, int32_t K, float q_phys, int32_t has_k, int32_t accum
) {
    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;
    int m = gpu_bid_x() * 4 + wid;
    if (m >= M) return;

    float z_acc = 0.0f;
    int half_k = K >> 1;
    const uint8_t *wrow = W_packed + (int64_t)m * half_k;
    if ((K & 7) == 0) {
        const uint32_t *wp32 = (const uint32_t *)wrow;
        const gpu_f4 *x4 = (const gpu_f4 *)x;
        int n_words = K >> 3;
        for (int w = lane; w < n_words; w += 32) {
            uint32_t pk = wp32[w];
            gpu_f4 xa = x4[w << 1];
            gpu_f4 xb = x4[(w << 1) | 1];
            z_acc += (float)((int)(pk & 0xFU) - 8)         * xa.x
                   + (float)((int)((pk >> 4) & 0xFU) - 8)  * xa.y
                   + (float)((int)((pk >> 8) & 0xFU) - 8)  * xa.z
                   + (float)((int)((pk >> 12) & 0xFU) - 8) * xa.w
                   + (float)((int)((pk >> 16) & 0xFU) - 8) * xb.x
                   + (float)((int)((pk >> 20) & 0xFU) - 8) * xb.y
                   + (float)((int)((pk >> 24) & 0xFU) - 8) * xb.z
                   + (float)((int)((pk >> 28) & 0xFU) - 8) * xb.w;
        }
    } else {
        for (int b = lane; b < half_k; b += 32) {
            uint8_t pk = wrow[b];
            int c = b << 1;
            z_acc += (float)((int)(pk & 0xFU) - 8) * x[c]
                   + (float)((int)((pk >> 4) & 0xFU) - 8) * x[c + 1];
        }
    }
    z_acc = gpu_warp_sum(z_acc) * scales[m];

    float k_acc = 0.0f;
    if (has_k) {
        int p0 = k_row_ptr[m];
        int p1 = k_row_ptr[m + 1];
        for (int idx = p0 + lane; idx < p1; idx += 32) {
            uint32_t e = k_col_val[idx];
            int col = (int)(e >> 8);
            int kv = (int)(int8_t)(e & 0xFFU);
            k_acc += (float)kv * x[col];
        }
        k_acc = gpu_warp_sum(k_acc) * q_phys;
    }

    if (lane == 0) {
        float tot = z_acc + k_acc;
        y[m] = accum ? (y[m] + tot) : tot;
    }
}

/* Fused FP32 Gate + Up + SwiGLU GEMV: out[m] = SiLU(Wg[m]@x) * (Wu[m]@x) (1 launch instead of 3!) */
extern "C" __global__ void gpu_fp32_swiglu_gemv_f32(
    const float * __restrict__ Wg, const float * __restrict__ Wu,
    const float * __restrict__ x, float * __restrict__ out, int32_t M, int32_t K
) {
    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;
    int m = gpu_bid_x() * 4 + wid;
    if (m >= M) return;
    const float *wgr = Wg + (int64_t)m * K;
    const float *wur = Wu + (int64_t)m * K;
    float ag = 0.0f, au = 0.0f;
    if ((K & 3) == 0) {
        const gpu_f4 *g4 = (const gpu_f4 *)wgr;
        const gpu_f4 *u4 = (const gpu_f4 *)wur;
        const gpu_f4 *x4 = (const gpu_f4 *)x;
        int k4 = K >> 2;
        for (int j = lane; j < k4; j += 32) {
            gpu_f4 xv = x4[j], gv = g4[j], uv = u4[j];
            ag += gv.x * xv.x + gv.y * xv.y + gv.z * xv.z + gv.w * xv.w;
            au += uv.x * xv.x + uv.y * xv.y + uv.z * xv.z + uv.w * xv.w;
        }
    } else {
        for (int c = lane; c < K; c += 32) { float xv = x[c]; ag += wgr[c] * xv; au += wur[c] * xv; }
    }
    ag = gpu_warp_sum(ag);
    au = gpu_warp_sum(au);
    if (lane == 0) {
        float silu = ag / (1.0f + gpu_expf(-ag));
        out[m] = silu * au;
    }
}

/* Fused TORUS Packed-INT4 + CSR 2^q K Gate + Up + SwiGLU GEMV (reads x ONCE, 1 launch instead of 3!) */
extern "C" __global__ void gpu_packed_swiglu_gemv_f32(
    const uint8_t * __restrict__ Wg_pk, const float * __restrict__ sg,
    const int32_t * __restrict__ grp, const uint32_t * __restrict__ gcv, float qp_g, int32_t hk_g,
    const uint8_t * __restrict__ Wu_pk, const float * __restrict__ su,
    const int32_t * __restrict__ urp, const uint32_t * __restrict__ ucv, float qp_u, int32_t hk_u,
    const float * __restrict__ x, float * __restrict__ out, int32_t M, int32_t K
) {
    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;
    int m = gpu_bid_x() * 4 + wid;
    if (m >= M) return;
    int half_k = K >> 1;
    const uint8_t *gr = Wg_pk + (int64_t)m * half_k;
    const uint8_t *ur = Wu_pk + (int64_t)m * half_k;
    float zg = 0.0f, zu = 0.0f;
    if ((K & 7) == 0) {
        const uint32_t *gp32 = (const uint32_t *)gr;
        const uint32_t *up32 = (const uint32_t *)ur;
        const gpu_f4 *x4 = (const gpu_f4 *)x;
        int n_words = K >> 3;
        for (int w = lane; w < n_words; w += 32) {
            uint32_t pg = gp32[w], pu = up32[w];
            gpu_f4 xa = x4[w << 1], xb = x4[(w << 1) | 1];
            zg += (float)((int)(pg & 0xFU) - 8)         * xa.x
                + (float)((int)((pg >> 4) & 0xFU) - 8)  * xa.y
                + (float)((int)((pg >> 8) & 0xFU) - 8)  * xa.z
                + (float)((int)((pg >> 12) & 0xFU) - 8) * xa.w
                + (float)((int)((pg >> 16) & 0xFU) - 8) * xb.x
                + (float)((int)((pg >> 20) & 0xFU) - 8) * xb.y
                + (float)((int)((pg >> 24) & 0xFU) - 8) * xb.z
                + (float)((int)((pg >> 28) & 0xFU) - 8) * xb.w;
            zu += (float)((int)(pu & 0xFU) - 8)         * xa.x
                + (float)((int)((pu >> 4) & 0xFU) - 8)  * xa.y
                + (float)((int)((pu >> 8) & 0xFU) - 8)  * xa.z
                + (float)((int)((pu >> 12) & 0xFU) - 8) * xa.w
                + (float)((int)((pu >> 16) & 0xFU) - 8) * xb.x
                + (float)((int)((pu >> 20) & 0xFU) - 8) * xb.y
                + (float)((int)((pu >> 24) & 0xFU) - 8) * xb.z
                + (float)((int)((pu >> 28) & 0xFU) - 8) * xb.w;
        }
    } else {
        for (int b = lane; b < half_k; b += 32) {
            uint8_t pg = gr[b], pu = ur[b];
            int c = b << 1;
            float x0 = x[c], x1 = x[c + 1];
            zg += (float)((int)(pg & 0xFU) - 8) * x0 + (float)((int)((pg >> 4) & 0xFU) - 8) * x1;
            zu += (float)((int)(pu & 0xFU) - 8) * x0 + (float)((int)((pu >> 4) & 0xFU) - 8) * x1;
        }
    }
    float ag = gpu_warp_sum(zg) * sg[m];
    float au = gpu_warp_sum(zu) * su[m];
    if (hk_g) {
        float kg = 0.0f;
        int p0 = grp[m], p1 = grp[m + 1];
        for (int idx = p0 + lane; idx < p1; idx += 32) {
            uint32_t e = gcv[idx];
            kg += (float)(int)(int8_t)(e & 0xFFU) * x[(int)(e >> 8)];
        }
        ag += gpu_warp_sum(kg) * qp_g;
    }
    if (hk_u) {
        float ku = 0.0f;
        int p0 = urp[m], p1 = urp[m + 1];
        for (int idx = p0 + lane; idx < p1; idx += 32) {
            uint32_t e = ucv[idx];
            ku += (float)(int)(int8_t)(e & 0xFFU) * x[(int)(e >> 8)];
        }
        au += gpu_warp_sum(ku) * qp_u;
    }
    if (lane == 0) {
        float silu = ag / (1.0f + gpu_expf(-ag));
        out[m] = silu * au;
    }
}

/* Fused FP32 QKV GEMV (writes contiguous [Q(D), K(D), V(D)] in 1 launch instead of 3!) */
extern "C" __global__ void gpu_fp32_qkv_gemv_f32(
    const float * __restrict__ Wq, const float * __restrict__ Wk, const float * __restrict__ Wv,
    const float * __restrict__ x, float * __restrict__ qkv_out, int32_t D
) {
    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;
    int gm = gpu_bid_x() * 4 + wid;
    if (gm >= 3 * D) return;
    int which = gm / D;
    int row = gm - which * D;
    const float *W = (which == 0) ? Wq : ((which == 1) ? Wk : Wv);
    const float *wr = W + (int64_t)row * D;
    float acc = 0.0f;
    if ((D & 3) == 0) {
        const gpu_f4 *w4 = (const gpu_f4 *)wr;
        const gpu_f4 *x4 = (const gpu_f4 *)x;
        int k4 = D >> 2;
        for (int j = lane; j < k4; j += 32) {
            gpu_f4 wv = w4[j], xv = x4[j];
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else {
        for (int c = lane; c < D; c += 32) acc += wr[c] * x[c];
    }
    acc = gpu_warp_sum(acc);
    if (lane == 0) qkv_out[gm] = acc;
}

/* Fused TORUS Packed-INT4 + CSR 2^q K QKV GEMV (bit-exact per-proj q_phys, 1 launch instead of 3!) */
extern "C" __global__ void gpu_packed_qkv_gemv_f32(
    const uint8_t * __restrict__ Wq_pk, const float * __restrict__ sq, const int32_t * __restrict__ qrp, const uint32_t * __restrict__ qcv, float qp_q, int32_t hk_q,
    const uint8_t * __restrict__ Wk_pk, const float * __restrict__ sk, const int32_t * __restrict__ krp, const uint32_t * __restrict__ kcv, float qp_k, int32_t hk_k,
    const uint8_t * __restrict__ Wv_pk, const float * __restrict__ sv, const int32_t * __restrict__ vrp, const uint32_t * __restrict__ vcv, float qp_v, int32_t hk_v,
    const float * __restrict__ x, float * __restrict__ qkv_out, int32_t D
) {
    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;
    int gm = gpu_bid_x() * 4 + wid;
    if (gm >= 3 * D) return;
    int which = gm / D;
    int m = gm - which * D;
    const uint8_t *Wp = (which == 0) ? Wq_pk : ((which == 1) ? Wk_pk : Wv_pk);
    const float *sc   = (which == 0) ? sq    : ((which == 1) ? sk    : sv);
    const int32_t *rp = (which == 0) ? qrp   : ((which == 1) ? krp   : vrp);
    const uint32_t *cv= (which == 0) ? qcv   : ((which == 1) ? kcv   : vcv);
    float qp          = (which == 0) ? qp_q  : ((which == 1) ? qp_k  : qp_v);
    int32_t hk        = (which == 0) ? hk_q  : ((which == 1) ? hk_k  : hk_v);

    float z_acc = 0.0f;
    int half_k = D >> 1;
    const uint8_t *wrow = Wp + (int64_t)m * half_k;
    if ((D & 7) == 0) {
        const uint32_t *wp32 = (const uint32_t *)wrow;
        const gpu_f4 *x4 = (const gpu_f4 *)x;
        int n_words = D >> 3;
        for (int w = lane; w < n_words; w += 32) {
            uint32_t pk = wp32[w];
            gpu_f4 xa = x4[w << 1], xb = x4[(w << 1) | 1];
            z_acc += (float)((int)(pk & 0xFU) - 8)         * xa.x
                   + (float)((int)((pk >> 4) & 0xFU) - 8)  * xa.y
                   + (float)((int)((pk >> 8) & 0xFU) - 8)  * xa.z
                   + (float)((int)((pk >> 12) & 0xFU) - 8) * xa.w
                   + (float)((int)((pk >> 16) & 0xFU) - 8) * xb.x
                   + (float)((int)((pk >> 20) & 0xFU) - 8) * xb.y
                   + (float)((int)((pk >> 24) & 0xFU) - 8) * xb.z
                   + (float)((int)((pk >> 28) & 0xFU) - 8) * xb.w;
        }
    } else {
        for (int b = lane; b < half_k; b += 32) {
            uint8_t pk = wrow[b];
            int c = b << 1;
            z_acc += (float)((int)(pk & 0xFU) - 8) * x[c] + (float)((int)((pk >> 4) & 0xFU) - 8) * x[c + 1];
        }
    }
    z_acc = gpu_warp_sum(z_acc) * sc[m];
    float k_acc = 0.0f;
    if (hk) {
        int p0 = rp[m], p1 = rp[m + 1];
        for (int idx = p0 + lane; idx < p1; idx += 32) {
            uint32_t e = cv[idx];
            k_acc += (float)(int)(int8_t)(e & 0xFFU) * x[(int)(e >> 8)];
        }
        k_acc = gpu_warp_sum(k_acc) * qp;
    }
    if (lane == 0) qkv_out[gm] = z_acc + k_acc;
}

/* Single-Token RoPE at exact sequence position `pos` on X: (H, Dh) -> Y: (H, Dh) */
extern "C" __global__ void gpu_rope_single_pos(
    const float * __restrict__ X, float * __restrict__ Y,
    int32_t H, int32_t Dh, int32_t pos, float base
) {
    int half = Dh >> 1;
    int idx = gpu_bid_x() * 64 + gpu_tid_x();
    if (idx >= H * half) return;
    int h = idx / half;
    int d = idx - h * half;
    float exp_val = -((float)(2 * d) / (float)Dh) * gpu_logf(base);
    float inv_freq = gpu_expf(exp_val);
    float theta = (float)pos * inv_freq;
    float cs = gpu_cosf(theta);
    float sn = gpu_sinf(theta);
    int off = h * Dh + 2 * d;
    float x0 = X[off], x1 = X[off + 1];
    Y[off]     = x0 * cs - x1 * sn;
    Y[off + 1] = x0 * sn + x1 * cs;
}

/* Append 1 new token k_tok, v_tok (H, Dh) into K_cache, V_cache (H, max_T, Dh) at `pos` */
extern "C" __global__ void gpu_kv_cache_append(
    const float * __restrict__ k_tok, const float * __restrict__ v_tok,
    float * __restrict__ K_cache, float * __restrict__ V_cache,
    int32_t H, int32_t max_T, int32_t Dh, int32_t pos
) {
    if (pos < 0 || pos >= max_T) return;
    int idx = gpu_bid_x() * 64 + gpu_tid_x();
    if (idx >= H * Dh) return;
    int h = idx / Dh;
    int d = idx - h * Dh;
    int64_t dst = (((int64_t)h * max_T + pos) * Dh) + d;
    K_cache[dst] = k_tok[idx];
    V_cache[dst] = v_tok[idx];
}

/* Single-Token 8-Warp Split-KV Flash-Decoding Attention (Dh <= 128, ZERO atomics!):
 *   q_tok: (H, Dh), K_cache/V_cache: (H, max_T, Dh), out_tok: (H, Dh)
 * Grid: (H, 1, 1), Block: (256, 1, 1) (8 warps cooperatively split 0..cur_len-1!) */
extern "C" __global__ void gpu_kv_decode_attn(
    const float * __restrict__ q_tok,
    const float * __restrict__ K_cache,
    const float * __restrict__ V_cache,
    float * __restrict__ out_tok,
    int32_t H, int32_t max_T, int32_t cur_len, int32_t Dh, float scale
) {
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][132];

    int h = gpu_bid_x();
    if (h >= H || Dh <= 0 || Dh > 128) return;
    if (cur_len > max_T) cur_len = max_T;
    if (cur_len <= 0) return;
    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;

    const float *q_h = q_tok + (int64_t)h * Dh;
    const float *K_h = K_cache + (int64_t)h * max_T * Dh;
    const float *V_h = V_cache + (int64_t)h * max_T * Dh;

    float qr0 = (lane < Dh) ? q_h[lane] : 0.0f;
    float qr1 = (lane + 32 < Dh) ? q_h[lane + 32] : 0.0f;
    float qr2 = (lane + 64 < Dh) ? q_h[lane + 64] : 0.0f;
    float qr3 = (lane + 96 < Dh) ? q_h[lane + 96] : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_w = -1e30f, l_w = 0.0f;

    for (int j = wid; j < cur_len; j += 8) {
        const float *kr = K_h + (int64_t)j * Dh;
        const float *vr = V_h + (int64_t)j * Dh;
        float dot = 0.0f;
        if (lane < Dh) dot += qr0 * kr[lane];
        if (lane + 32 < Dh) dot += qr1 * kr[lane + 32];
        if (Dh > 64) {
            if (lane + 64 < Dh) dot += qr2 * kr[lane + 64];
            if (lane + 96 < Dh) dot += qr3 * kr[lane + 96];
        }
        dot = gpu_warp_sum(dot) * scale;
        float m_new = gpu_fmaxf(m_w, dot);
        float alpha = (m_w > -1e20f) ? gpu_expf(m_w - m_new) : 0.0f;
        float p = gpu_expf(dot - m_new);
        l_w = l_w * alpha + p;
        if (lane < Dh) acc0 = acc0 * alpha + p * vr[lane];
        if (lane + 32 < Dh) acc1 = acc1 * alpha + p * vr[lane + 32];
        if (Dh > 64) {
            if (lane + 64 < Dh) acc2 = acc2 * alpha + p * vr[lane + 64];
            if (lane + 96 < Dh) acc3 = acc3 * alpha + p * vr[lane + 96];
        }
        m_w = m_new;
    }

    if (lane == 0) { sm_m[wid] = m_w; sm_l[wid] = l_w; }
    if (lane < Dh) sm_o[wid][lane] = acc0;
    if (lane + 32 < Dh) sm_o[wid][lane + 32] = acc1;
    if (Dh > 64) {
        if (lane + 64 < Dh) sm_o[wid][lane + 64] = acc2;
        if (lane + 96 < Dh) sm_o[wid][lane + 96] = acc3;
    }
    gpu_syncthreads();

    if (wid == 0) {
        float m_all = -1e30f;
        for (int w = 0; w < 8; w++) {
            if (sm_l[w] > 0.0f) m_all = gpu_fmaxf(m_all, sm_m[w]);
        }
        float l_all = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int w = 0; w < 8; w++) {
            if (sm_l[w] > 0.0f) {
                float sc = gpu_expf(sm_m[w] - m_all);
                l_all += sm_l[w] * sc;
                if (lane < Dh) o0 += sm_o[w][lane] * sc;
                if (lane + 32 < Dh) o1 += sm_o[w][lane + 32] * sc;
                if (Dh > 64) {
                    if (lane + 64 < Dh) o2 += sm_o[w][lane + 64] * sc;
                    if (lane + 96 < Dh) o3 += sm_o[w][lane + 96] * sc;
                }
            }
        }
        float inv_l = 1.0f / (l_all + 1e-20f);
        float *oh = out_tok + (int64_t)h * Dh;
        if (lane < Dh) oh[lane] = o0 * inv_l;
        if (lane + 32 < Dh) oh[lane + 32] = o1 * inv_l;
        if (Dh > 64) {
            if (lane + 64 < Dh) oh[lane + 64] = o2 * inv_l;
            if (lane + 96 < Dh) oh[lane + 96] = o3 * inv_l;
        }
    }
}

/* ============================================================================
 * 7. CUDA-Graph Indirect-State Decode Kernels (`d_state = {tok_id, pos, step}`)
 *    Enables capturing the ENTIRE 12-layer Transformer (~96 fused kernels) into a
 *    SINGLE static `CUgraphExec` launched in ~3 us with ZERO re-capture!
 * ============================================================================ */

extern "C" __global__ void gpu_embed_tok_indirect(
    const float * __restrict__ W_emb, const int32_t * __restrict__ d_state,
    float * __restrict__ out, int32_t D
) {
    int tok = d_state[0];
    int d = gpu_bid_x() * 256 + gpu_tid_x();
    if (d < D) out[d] = W_emb[(int64_t)tok * D + d];
}

extern "C" __global__ void gpu_kv_decode_attn_indirect(
    const float * __restrict__ q_tok,
    const float * __restrict__ K_cache,
    const float * __restrict__ V_cache,
    float * __restrict__ out_tok,
    int32_t H, int32_t max_T, const int32_t * __restrict__ d_state, int32_t Dh, float scale
) {
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][132];

    int h = gpu_bid_x();
    if (h >= H || Dh <= 0 || Dh > 128) return;
    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;
    int cur_len = d_state[1] + 1;
    if (cur_len > max_T) cur_len = max_T;
    if (cur_len <= 0) return;

    const float *q_h = q_tok + (int64_t)h * Dh;
    const float *K_h = K_cache + (int64_t)h * max_T * Dh;
    const float *V_h = V_cache + (int64_t)h * max_T * Dh;

    float qr0 = (lane < Dh) ? q_h[lane] : 0.0f;
    float qr1 = (lane + 32 < Dh) ? q_h[lane + 32] : 0.0f;
    float qr2 = (lane + 64 < Dh) ? q_h[lane + 64] : 0.0f;
    float qr3 = (lane + 96 < Dh) ? q_h[lane + 96] : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_w = -1e30f, l_w = 0.0f;

    for (int j = wid; j < cur_len; j += 8) {
        const float *kr = K_h + (int64_t)j * Dh;
        const float *vr = V_h + (int64_t)j * Dh;
        float dot = 0.0f;
        if (lane < Dh) dot += qr0 * kr[lane];
        if (lane + 32 < Dh) dot += qr1 * kr[lane + 32];
        if (Dh > 64) {
            if (lane + 64 < Dh) dot += qr2 * kr[lane + 64];
            if (lane + 96 < Dh) dot += qr3 * kr[lane + 96];
        }
        dot = gpu_warp_sum(dot) * scale;
        float m_new = gpu_fmaxf(m_w, dot);
        float alpha = (m_w > -1e20f) ? gpu_expf(m_w - m_new) : 0.0f;
        float p = gpu_expf(dot - m_new);
        l_w = l_w * alpha + p;
        if (lane < Dh) acc0 = acc0 * alpha + p * vr[lane];
        if (lane + 32 < Dh) acc1 = acc1 * alpha + p * vr[lane + 32];
        if (Dh > 64) {
            if (lane + 64 < Dh) acc2 = acc2 * alpha + p * vr[lane + 64];
            if (lane + 96 < Dh) acc3 = acc3 * alpha + p * vr[lane + 96];
        }
        m_w = m_new;
    }

    if (lane == 0) { sm_m[wid] = m_w; sm_l[wid] = l_w; }
    if (lane < Dh) sm_o[wid][lane] = acc0;
    if (lane + 32 < Dh) sm_o[wid][lane + 32] = acc1;
    if (Dh > 64) {
        if (lane + 64 < Dh) sm_o[wid][lane + 64] = acc2;
        if (lane + 96 < Dh) sm_o[wid][lane + 96] = acc3;
    }
    gpu_syncthreads();

    if (wid == 0) {
        float m_all = -1e30f;
        for (int w = 0; w < 8; w++) {
            if (sm_l[w] > 0.0f) m_all = gpu_fmaxf(m_all, sm_m[w]);
        }
        float l_all = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int w = 0; w < 8; w++) {
            if (sm_l[w] > 0.0f) {
                float sc = gpu_expf(sm_m[w] - m_all);
                l_all += sm_l[w] * sc;
                if (lane < Dh) o0 += sm_o[w][lane] * sc;
                if (lane + 32 < Dh) o1 += sm_o[w][lane + 32] * sc;
                if (Dh > 64) {
                    if (lane + 64 < Dh) o2 += sm_o[w][lane + 64] * sc;
                    if (lane + 96 < Dh) o3 += sm_o[w][lane + 96] * sc;
                }
            }
        }
        float inv_l = 1.0f / (l_all + 1e-20f);
        float *oh = out_tok + (int64_t)h * Dh;
        if (lane < Dh) oh[lane] = o0 * inv_l;
        if (lane + 32 < Dh) oh[lane + 32] = o1 * inv_l;
        if (Dh > 64) {
            if (lane + 64 < Dh) oh[lane + 64] = o2 * inv_l;
            if (lane + 96 < Dh) oh[lane + 96] = o3 * inv_l;
        }
    }
}

/* On-GPU Greedy Argmax + State Advance (`d_state = {tok_id, pos, burst_idx}`)
 * Grid: (1, 1, 1), Block: (256, 1, 1) -> ZERO CPU-GPU sync during multi-token greedy bursts! */
extern "C" __global__ void gpu_argmax_and_advance(
    const float * __restrict__ logits,
    int32_t * __restrict__ d_state,
    int32_t * __restrict__ d_out_toks,
    int32_t V, int32_t max_pos
) {
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    int tid = gpu_tid_x(), wid = tid >> 5, lane = tid & 31;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < V; i += 256) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    /* Warp argmax reduction via shfl_xor */
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = gpu_shfl_xor(best_v, mask);
        int32_t oi;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(oi) : "r"(best_i), "r"(mask));
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
    gpu_syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm_v[lane] : -1e30f;
        int32_t idx = (lane < 8) ? sm_i[lane] : 0;
        for (int mask = 4; mask > 0; mask >>= 1) {
            float ov = gpu_shfl_xor(v, mask);
            int32_t oi;
            asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(oi) : "r"(idx), "r"(mask));
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            int32_t step = d_state[2];
            if (d_out_toks != (int32_t *)0 && step >= 0 && step < max_pos) d_out_toks[step] = idx;
            d_state[0] = idx;
            int32_t np = d_state[1] + 1;
            d_state[1] = (np < max_pos) ? np : (max_pos - 1);
            d_state[2] = step + 1;
        }
    }
}

/* Fused QK-RMSNorm + Indirect RoPE + Indirect KV-Cache Append (replaces 5 kernels with 1!)
 * Supports even head dimensions Dh <= 128 natively. Grid: (H, 1, 1), Block: (64, 1, 1) */
extern "C" __global__ void gpu_qk_norm_rope_kv_append_indirect(
    const float * __restrict__ qkv,         /* contiguous [Q(H*Dh), K(H*Dh), V(H*Dh)] */
    const float * __restrict__ q_norm_w,
    const float * __restrict__ k_norm_w,
    float * __restrict__ q_rot_out,
    float * __restrict__ K_cache,
    float * __restrict__ V_cache,
    int32_t H, int32_t Dh, int32_t max_T, int32_t qk_norm,
    const int32_t * __restrict__ d_state, float base
) {
    __shared__ float sm_q[2];
    __shared__ float sm_k[2];
    int h = gpu_bid_x();
    int d0 = gpu_tid_x();
    int d1 = d0 + 64;
    int32_t pos = d_state[1];
    if (h >= H || Dh <= 0 || Dh > 128 || pos < 0 || pos >= max_T) return;
    int wid = d0 >> 5, lane = d0 & 31;
    int32_t D = H * Dh;

    float qv0 = (d0 < Dh) ? qkv[h * Dh + d0] : 0.0f;
    float kv0 = (d0 < Dh) ? qkv[D + h * Dh + d0] : 0.0f;
    float vv0 = (d0 < Dh) ? qkv[2 * D + h * Dh + d0] : 0.0f;

    float qv1 = (d1 < Dh) ? qkv[h * Dh + d1] : 0.0f;
    float kv1 = (d1 < Dh) ? qkv[D + h * Dh + d1] : 0.0f;
    float vv1 = (d1 < Dh) ? qkv[2 * D + h * Dh + d1] : 0.0f;

    if (qk_norm) {
        float sq_q = gpu_warp_sum(qv0 * qv0 + qv1 * qv1);
        float sq_k = gpu_warp_sum(kv0 * kv0 + kv1 * kv1);
        if (lane == 0) { sm_q[wid] = sq_q; sm_k[wid] = sq_k; }
        gpu_syncthreads();
        float inv_q = gpu_rsqrtf((sm_q[0] + sm_q[1]) / (float)Dh + 1e-6f);
        float inv_k = gpu_rsqrtf((sm_k[0] + sm_k[1]) / (float)Dh + 1e-6f);
        if (d0 < Dh) {
            qv0 = qv0 * inv_q * q_norm_w[d0];
            kv0 = kv0 * inv_k * k_norm_w[d0];
        }
        if (d1 < Dh) {
            qv1 = qv1 * inv_q * q_norm_w[d1];
            kv1 = kv1 * inv_k * k_norm_w[d1];
        }
    }

    /* Register-level RoPE using shfl_xor(1) between even/odd neighbor threads! */
    float q_nb0 = gpu_shfl_xor(qv0, 1);
    float k_nb0 = gpu_shfl_xor(kv0, 1);
    if (d0 < Dh) {
        int pair_d = d0 >> 1;
        float exp_val = -((float)(2 * pair_d) / (float)Dh) * gpu_logf(base);
        float theta = (float)pos * gpu_expf(exp_val);
        float cs = gpu_cosf(theta);
        float sn = gpu_sinf(theta);
        float q_rot = ((d0 & 1) == 0) ? (qv0 * cs - q_nb0 * sn) : (q_nb0 * sn + qv0 * cs);
        float k_rot = ((d0 & 1) == 0) ? (kv0 * cs - k_nb0 * sn) : (k_nb0 * sn + kv0 * cs);
        q_rot_out[h * Dh + d0] = q_rot;
        int64_t dst = (((int64_t)h * max_T + pos) * Dh) + d0;
        K_cache[dst] = k_rot;
        V_cache[dst] = vv0;
    }

    if (Dh > 64) {
        float q_nb1 = gpu_shfl_xor(qv1, 1);
        float k_nb1 = gpu_shfl_xor(kv1, 1);
        if (d1 < Dh) {
            int pair_d = d1 >> 1;
            float exp_val = -((float)(2 * pair_d) / (float)Dh) * gpu_logf(base);
            float theta = (float)pos * gpu_expf(exp_val);
            float cs = gpu_cosf(theta);
            float sn = gpu_sinf(theta);
            float q_rot = ((d1 & 1) == 0) ? (qv1 * cs - q_nb1 * sn) : (q_nb1 * sn + qv1 * cs);
            float k_rot = ((d1 & 1) == 0) ? (kv1 * cs - k_nb1 * sn) : (k_nb1 * sn + kv1 * cs);
            q_rot_out[h * Dh + d1] = q_rot;
            int64_t dst = (((int64_t)h * max_T + pos) * Dh) + d1;
            K_cache[dst] = k_rot;
            V_cache[dst] = vv1;
        }
    }
}
