/* ============================================================================
 * TORUS Native Fast Quantizer (torus_quant.c)
 *
 * L1-cache-resident OpenMP kernels for:
 *   - Full-range symmetric grouped INT{2,3,4,6} (Q4_0-style [-2^(b-1)..2^(b-1)-1])
 *     with optional Hessian-weighted MSE clipping and IEEE-754 FP16 scales.
 *   - Asymmetric grouped INT{2,3,4} ([0..2^b-1]) with FP16 scales & zero-points.
 *   - Fast Hessian-weighted squared-residual scoring & round-to-nearest BF16 cast.
 *   - Bit-exact packing of 256-col tiled `uint16` `(col8 << 8) | int8` dyadic
 *     `2^q K` CSR outlier tables with additive splitting for `|k| > 127`.
 *
 * Zero PyTorch, zero CUDA SDK. Compiled on demand by `torus.hf_infer` with
 * `-O3 -fopenmp -march=native` (falls back to single-threaded if no OpenMP).
 * ============================================================================ */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static inline float tq_r2f16_safe(float x, uint16_t *bits_out) {
    _Float16 h = (_Float16)x;
    float q = (float)h;
    if (q == 0.0f) {
        h = (_Float16)1.0f;
        q = 1.0f;
    }
    if (bits_out) {
        uint16_t b;
        memcpy(&b, &h, 2);
        *bits_out = b;
    }
    return q;
}

static inline float tq_r2f16(float x, uint16_t *bits_out) {
    _Float16 h = (_Float16)x;
    if (bits_out) {
        uint16_t b;
        memcpy(&b, &h, 2);
        *bits_out = b;
    }
    return (float)h;
}

static inline float tq_rint_clamp(float x, float lo, float hi) {
    float r = rintf(x);
    if (r < lo) r = lo;
    if (r > hi) r = hi;
    return r;
}

void tq_grouped_sym(
    const float *w, const float *h2, const uint8_t *mask_ign,
    int32_t M, int32_t K, int32_t bits, int32_t gs,
    int32_t mse_clip, const float *shrinks, int32_t n_shrinks,
    float *dq_out, int8_t *q_out, uint16_t *sc_u16_out
) {
    int32_t ng = K / gs;
    float qneg = (float)(1 << (bits - 1));
    float qlo = -qneg, qhi = qneg - 1.0f;

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int32_t m = 0; m < M; m++) {
        const float *wr = w + (int64_t)m * K;
        const uint8_t *mr = mask_ign ? (mask_ign + (int64_t)m * K) : NULL;
        float *dqr = dq_out ? (dq_out + (int64_t)m * K) : NULL;
        int8_t *qr = q_out ? (q_out + (int64_t)m * K) : NULL;
        uint16_t *sr = sc_u16_out ? (sc_u16_out + (int64_t)m * ng) : NULL;

        for (int32_t g = 0; g < ng; g++) {
            int32_t c0 = g * gs;
            float w_max_abs = 0.0f, w_max_s = 0.0f;
            for (int32_t j = 0; j < gs; j++) {
                if (mr && mr[c0 + j]) continue;
                float v = wr[c0 + j];
                float av = fabsf(v);
                if (av > w_max_abs) { w_max_abs = av; w_max_s = v; }
            }
            uint16_t best_bits = 0x3C00;
            float best_sc = 1.0f;
            if (mse_clip && w_max_abs > 1e-12f) {
                double best_err = 1e300;
                for (int32_t si = 0; si < n_shrinks; si++) {
                    uint16_t sb;
                    float sc = tq_r2f16_safe(-(w_max_s * shrinks[si]) / qneg, &sb);
                    float inv_sc = 1.0f / sc;
                    double err = 0.0;
                    for (int32_t j = 0; j < gs; j++) {
                        if (mr && mr[c0 + j]) continue;
                        float v = wr[c0 + j];
                        float q = tq_rint_clamp(v * inv_sc, qlo, qhi);
                        float d = v - q * sc;
                        float hv = h2 ? h2[c0 + j] : 1.0f;
                        err += (double)(d * d) * (double)hv;
                    }
                    if (err < best_err) { best_err = err; best_sc = sc; best_bits = sb; }
                }
            } else {
                best_sc = tq_r2f16_safe((w_max_abs > 1e-12f) ? (-w_max_s / qneg) : 1.0f, &best_bits);
            }
            if (sr) sr[g] = best_bits;
            float inv_sc = 1.0f / best_sc;
            for (int32_t j = 0; j < gs; j++) {
                float q = tq_rint_clamp(wr[c0 + j] * inv_sc, qlo, qhi);
                if (dqr) dqr[c0 + j] = q * best_sc;
                if (qr) qr[c0 + j] = (int8_t)((int)q);
            }
        }
    }
}

void tq_grouped_asym(
    const float *w, const float *h2, const uint8_t *mask_ign,
    int32_t M, int32_t K, int32_t bits, int32_t gs,
    int32_t mse_clip, const float *shrinks, int32_t n_shrinks,
    float *dq_out, uint8_t *q_out, uint16_t *sc_u16_out, uint16_t *zp_u16_out
) {
    int32_t ng = K / gs;
    float qmax = (float)((1 << bits) - 1);

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int32_t m = 0; m < M; m++) {
        const float *wr = w + (int64_t)m * K;
        const uint8_t *mr = mask_ign ? (mask_ign + (int64_t)m * K) : NULL;
        float *dqr = dq_out ? (dq_out + (int64_t)m * K) : NULL;
        uint8_t *qr = q_out ? (q_out + (int64_t)m * K) : NULL;
        uint16_t *sr = sc_u16_out ? (sc_u16_out + (int64_t)m * ng) : NULL;
        uint16_t *zr = zp_u16_out ? (zp_u16_out + (int64_t)m * ng) : NULL;

        for (int32_t g = 0; g < ng; g++) {
            int32_t c0 = g * gs;
            float wmin = 1e30f, wmax = -1e30f;
            int32_t any = 0;
            for (int32_t j = 0; j < gs; j++) {
                if (mr && mr[c0 + j]) continue;
                float v = wr[c0 + j];
                if (v < wmin) wmin = v;
                if (v > wmax) wmax = v;
                any = 1;
            }
            if (!any) { wmin = 0.0f; wmax = 0.0f; }
            float span = wmax - wmin;
            uint16_t best_sb = 0x3C00, best_zb = 0;
            float best_sc = 1.0f, best_zp = 0.0f;

            if (mse_clip && span > 1e-12f) {
                float mid = 0.5f * (wmin + wmax);
                float half = 0.5f * span;
                double best_err = 1e300;
                for (int32_t si = 0; si < n_shrinks; si++) {
                    float lo = mid - half * shrinks[si];
                    float hi = mid + half * shrinks[si];
                    uint16_t sb, zb;
                    float sc = tq_r2f16_safe(((hi - lo) > 1e-12f) ? ((hi - lo) / qmax) : 1.0f, &sb);
                    float inv_sc = 1.0f / sc;
                    float zp_raw = -lo * inv_sc;
                    if (zp_raw < 0.0f) zp_raw = 0.0f;
                    if (zp_raw > qmax) zp_raw = qmax;
                    float zp = tq_r2f16(zp_raw, &zb);
                    double err = 0.0;
                    for (int32_t j = 0; j < gs; j++) {
                        if (mr && mr[c0 + j]) continue;
                        float v = wr[c0 + j];
                        float q = tq_rint_clamp(v * inv_sc + zp, 0.0f, qmax);
                        float d = v - (q - zp) * sc;
                        float hv = h2 ? h2[c0 + j] : 1.0f;
                        err += (double)(d * d) * (double)hv;
                    }
                    if (err < best_err) { best_err = err; best_sc = sc; best_zp = zp; best_sb = sb; best_zb = zb; }
                }
            } else {
                best_sc = tq_r2f16_safe((span > 1e-12f) ? (span / qmax) : 1.0f, &best_sb);
                float zp_raw = -wmin / best_sc;
                if (zp_raw < 0.0f) zp_raw = 0.0f;
                if (zp_raw > qmax) zp_raw = qmax;
                best_zp = tq_r2f16(zp_raw, &best_zb);
            }
            if (sr) sr[g] = best_sb;
            if (zr) zr[g] = best_zb;
            float inv_sc = 1.0f / best_sc;
            for (int32_t j = 0; j < gs; j++) {
                float q = tq_rint_clamp(wr[c0 + j] * inv_sc + best_zp, 0.0f, qmax);
                if (dqr) dqr[c0 + j] = (q - best_zp) * best_sc;
                if (qr) qr[c0 + j] = (uint8_t)((int)q);
            }
        }
    }
}

/* Compute `score[m, c] = (w[m, c] - z[m, c])^2 * h2[c]` in parallel. */
void tq_hess_score(const float *w, const float *z, const float *h2, float *score, int32_t M, int32_t K) {
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int32_t m = 0; m < M; m++) {
        const float *wr = w + (int64_t)m * K;
        const float *zr = z + (int64_t)m * K;
        float *sr = score + (int64_t)m * K;
        for (int32_t c = 0; c < K; c++) {
            float d = wr[c] - zr[c];
            float hv = h2 ? h2[c] : 1.0f;
            sr[c] = d * d * hv;
        }
    }
}

static int tq_cmp_f32(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

/* Given threshold `thresh` on `score`, compute per-row `q_exp[M]` (int8, 2^q_exp such that
 * `pct_ref` quantile of |w - z| on selected entries maps to ~0.45 * 127 = 57.15), snap
 * initial `k_int = round((w - z) / 2^q)`, write `rem = w - 2^q * k_int` and `mask` (uint8). */
void tq_dyadic_u16k8_init(
    const float *w, const float *z, const float *score, float thresh,
    int32_t M, int32_t K, float pct_ref,
    int8_t *q_exp_out, uint8_t *mask_out, float *rem_out
) {
    const float target_k = 0.45f * 127.0f;
    float thr = thresh > 1e-18f ? thresh : 1e-18f;

    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    {
        int32_t cap = 256;
        float *buf = (float *)malloc((size_t)cap * sizeof(float));
        #ifdef _OPENMP
        #pragma omp for schedule(static)
        #endif
        for (int32_t m = 0; m < M; m++) {
            const float *wr = w + (int64_t)m * K;
            const float *zr = z + (int64_t)m * K;
            const float *sr = score + (int64_t)m * K;
            uint8_t *mr = mask_out + (int64_t)m * K;
            float *rr = rem_out + (int64_t)m * K;

            int32_t cnt = 0;
            for (int32_t c = 0; c < K; c++) {
                if (sr[c] >= thr) {
                    mr[c] = 1;
                    if (cnt >= cap) {
                        cap *= 2;
                        buf = (float *)realloc(buf, (size_t)cap * sizeof(float));
                    }
                    buf[cnt++] = fabsf(wr[c] - zr[c]);
                } else {
                    mr[c] = 0;
                    rr[c] = wr[c];
                }
            }
            int8_t qe = -6;
            if (cnt > 0) {
                qsort(buf, (size_t)cnt, sizeof(float), tq_cmp_f32);
                int32_t idx = (int32_t)floorf((pct_ref / 100.0f) * (float)(cnt - 1));
                if (idx < 0) idx = 0;
                if (idx >= cnt) idx = cnt - 1;
                float rm = buf[idx];
                if (rm > 1e-8f) {
                    int32_t qi = (int32_t)lroundf(log2f(rm / target_k));
                    if (qi < -30) qi = -30;
                    if (qi > 24) qi = 24;
                    qe = (int8_t)qi;
                }
            }
            q_exp_out[m] = qe;
            if (cnt > 0) {
                float q_phys = ldexpf(1.0f, (int)qe);
                float inv_q = 1.0f / q_phys;
                for (int32_t c = 0; c < K; c++) {
                    if (mr[c]) {
                        float ki = rintf((wr[c] - zr[c]) * inv_q);
                        rr[c] = wr[c] - ki * q_phys;
                    }
                }
            }
        }
        free(buf);
    }
}

/* Finalize & count CSR slots after refitting Z: snaps `k = round((w - z_refit) / 2^q)`
 * on `mask`, stores `tile_cnt[m, t]` (uint16) and `row_cnt[m]` (uint32). Returns total slots. */
uint64_t tq_dyadic_u16k8_count(
    const float *w, const float *z, const uint8_t *mask, const int8_t *q_exp,
    int32_t M, int32_t K, uint16_t *tile_cnt_out, uint32_t *row_cnt_out, int32_t *max_tile_out
) {
    int32_t n_tiles = (K + 255) >> 8;
    int32_t g_max = 0;
    uint64_t g_tot = 0;

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(+:g_tot) reduction(max:g_max)
    #endif
    for (int32_t m = 0; m < M; m++) {
        const float *wr = w + (int64_t)m * K;
        const float *zr = z + (int64_t)m * K;
        const uint8_t *mr = mask + (int64_t)m * K;
        uint16_t *tcr = tile_cnt_out + (int64_t)m * n_tiles;
        float inv_q = ldexpf(1.0f, -(int)q_exp[m]);
        uint32_t rcnt = 0;
        for (int32_t t = 0; t < n_tiles; t++) {
            int32_t c0 = t << 8;
            int32_t c1 = c0 + 256;
            if (c1 > K) c1 = K;
            int32_t tc = 0;
            for (int32_t c = c0; c < c1; c++) {
                if (!mr[c]) continue;
                int64_t ki = (int64_t)llrintf((wr[c] - zr[c]) * inv_q);
                if (ki > 2000000LL) ki = 2000000LL;
                if (ki < -2000000LL) ki = -2000000LL;
                if (ki != 0) {
                    int64_t ak = ki < 0 ? -ki : ki;
                    int64_t add = (ak + 126) / 127;
                    tc += (add > 65535) ? 65535 : (int32_t)add;
                }
            }
            if (tc > 65535) tc = 65535;
            tcr[t] = (uint16_t)tc;
            if (tc > g_max) g_max = tc;
            rcnt += (uint32_t)tc;
        }
        row_cnt_out[m] = rcnt;
        g_tot += (uint64_t)rcnt;
    }
    if (max_tile_out) *max_tile_out = g_max;
    return g_tot;
}

/* Fill packed `uint16_t` `entries_out` sorted by `(tile, local_col)` with additive splits
 * for `|k| > 127` (matching `tq_dyadic_u16k8_count` identically!). */
void tq_dyadic_u16k8_fill(
    const float *w, const float *z, const uint8_t *mask, const int8_t *q_exp,
    const uint32_t *row_ptr, int32_t M, int32_t K, uint16_t *entries_out
) {
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int32_t m = 0; m < M; m++) {
        const float *wr = w + (int64_t)m * K;
        const float *zr = z + (int64_t)m * K;
        const uint8_t *mr = mask + (int64_t)m * K;
        float inv_q = ldexpf(1.0f, -(int)q_exp[m]);
        uint32_t pos = row_ptr[m];
        uint32_t end = row_ptr[m + 1];
        for (int32_t c = 0; c < K && pos < end; c++) {
            if (!mr[c]) continue;
            int64_t ki = (int64_t)llrintf((wr[c] - zr[c]) * inv_q);
            if (ki > 2000000LL) ki = 2000000LL;
            if (ki < -2000000LL) ki = -2000000LL;
            uint16_t lc = (uint16_t)((c & 255) << 8);
            while (ki > 0 && pos < end) {
                int64_t chunk = ki > 127 ? 127 : ki;
                entries_out[pos++] = lc | (uint16_t)(uint8_t)(int8_t)chunk;
                ki -= chunk;
            }
            while (ki < 0 && pos < end) {
                int64_t chunk = ki < -127 ? -127 : ki;
                entries_out[pos++] = lc | (uint16_t)(uint8_t)(int8_t)chunk;
                ki -= chunk;
            }
        }
    }
}

void tq_f32_to_bf16(const float *src, uint16_t *dst, int64_t n) {
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int64_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &src[i], 4);
        uint32_t lsb = (u >> 16) & 1U;
        dst[i] = (uint16_t)((u + 0x7FFFU + lsb) >> 16);
    }
}
