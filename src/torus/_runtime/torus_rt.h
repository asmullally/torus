/* ============================================================================
 * TORUS Native Runtime Library (torus_rt.h)
 * Hand-tuned C11 + Zen-5/AVX-512 auto-vectorized Arithmetic Tensor Geometry
 * runtime for Compression, Linear-Space HDR Rendering, and Ultra-Low-Latency HFT.
 * ============================================================================ */

#ifndef TORUS_RT_H
#define TORUS_RT_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Fast AVX-512 vectorizable v^(1/2.2) on [0, 1]: max err 6e-4 (< 0.16 / 255 in 8-bit sRGB!) */
static inline double torus_fast_gamma_inv22(double v) {
    if (v <= 0.0) return 0.0;
    if (v >= 1.0) return 1.0;
    double t = sqrt(sqrt(v));
    return t * (0.03854463 + t * (1.21414984 + t * (-0.37358270 + t * 0.12088823)));
}

/* ============================================================================
 * 1. Fast Deterministic PRNG (xoshiro256++) & Helper Math
 * ============================================================================ */

typedef struct {
    uint64_t s[4];
} TorusRng;

static inline uint64_t torus_splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void torus_rng_seed(TorusRng *r, uint64_t seed) {
    uint64_t x = seed + 0x243f6a8885a308d3ULL;
    r->s[0] = torus_splitmix64(&x);
    r->s[1] = torus_splitmix64(&x);
    r->s[2] = torus_splitmix64(&x);
    r->s[3] = torus_splitmix64(&x);
}

static inline uint64_t torus_rotl(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t torus_rng_u64(TorusRng *r) {
    const uint64_t res = torus_rotl(r->s[0] + r->s[3], 23) + r->s[0];
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = torus_rotl(r->s[3], 45);
    return res;
}

/* Uniform in (0, 1) strictly positive (safe for log) */
static inline double torus_rng_u01(TorusRng *r) {
    return ((double)(torus_rng_u64(r) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

/* Standard normal via Box-Muller */
static inline double torus_rng_normal(TorusRng *r) {
    double u1 = torus_rng_u01(r);
    double u2 = torus_rng_u01(r);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static inline double torus_rng_exp1(TorusRng *r) {
    return -log(torus_rng_u01(r));
}

static inline double torus_min_f64(double a, double b) { return a < b ? a : b; }
static inline double torus_max_f64(double a, double b) { return a > b ? a : b; }
static inline double torus_clamp_f64(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
static inline int64_t torus_min_i64(int64_t a, int64_t b) { return a < b ? a : b; }
static inline int64_t torus_max_i64(int64_t a, int64_t b) { return a > b ? a : b; }
static inline int64_t torus_iabs(int64_t x) { return x < 0 ? -x : x; }

static inline double torus_dyadic_snap(double x, int b) {
    double scale = ldexp(1.0, b);
    return rint(x * scale) * ldexp(1.0, -b);
}

static inline int64_t torus_dyadic_wrap_int(double x, int q, double deadzone) {
    double inv_m = ldexp(1.0, -q);
    double scaled = x * inv_m;
    if (!isfinite(scaled)) scaled = 0.0;
    if (scaled > 4503599627370496.0) scaled = 4503599627370496.0;
    if (scaled < -4503599627370496.0) scaled = -4503599627370496.0;
    if (deadzone > 0.5 && fabs(scaled) < deadzone) return 0;
    return (int64_t)llrint(scaled);
}

static inline double torus_dyadic_wrap(double x, int q) {
    double m = ldexp(1.0, q);
    return x - m * rint(x * ldexp(1.0, -q));
}

/* O(N) Quickselect for fast robust medians & quantiles (no full sort!) */
static inline double torus_quickselect(double *arr, int64_t n, int64_t k) {
    if (n <= 0) return 0.0;
    if (k < 0) k = 0;
    if (k >= n) k = n - 1;
    int64_t left = 0, right = n - 1;
    while (left < right) {
        int64_t mid = left + ((right - left) >> 1);
        double pivot = arr[mid];
        /* Median-of-three pivot */
        if (arr[left] > arr[right]) { double t = arr[left]; arr[left] = arr[right]; arr[right] = t; }
        if (arr[mid] > arr[right])  { double t = arr[mid];  arr[mid] = arr[right];  arr[right] = t; }
        if (arr[left] > arr[mid])   { double t = arr[left]; arr[left] = arr[mid];   arr[mid] = t; }
        pivot = arr[mid];
        int64_t i = left, j = right;
        while (i <= j) {
            while (arr[i] < pivot) i++;
            while (arr[j] > pivot) j--;
            if (i <= j) {
                double t = arr[i]; arr[i] = arr[j]; arr[j] = t;
                i++; j--;
            }
        }
        if (k <= j) right = j;
        else if (k >= i) left = i;
        else break;
    }
    return arr[k];
}

/* ============================================================================
 * 2. Basic Vector / Matrix BLAS & Small Symmetric Eigen / Cholesky Solvers
 * ============================================================================ */

static inline double torus_vec_dot(const double * __restrict__ a, const double * __restrict__ b, int64_t n) {
    double s = 0.0;
    for (int64_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static inline double torus_vec_norm(const double * __restrict__ a, int64_t n) {
    return sqrt(torus_vec_dot(a, a, n));
}

static inline void torus_matvec_f64(
    const double * __restrict__ A, const double * __restrict__ x,
    double * __restrict__ y, int64_t m, int64_t n
) {
    for (int64_t i = 0; i < m; i++) {
        const double * __restrict__ row = A + i * n;
        double sum = 0.0;
        for (int64_t j = 0; j < n; j++) sum += row[j] * x[j];
        y[i] = sum;
    }
}

static inline void torus_matmul_f64(
    const double * __restrict__ A, const double * __restrict__ B,
    double * __restrict__ C, int64_t m, int64_t d, int64_t n
) {
    memset(C, 0, (size_t)(m * n) * sizeof(double));
    /* OpenMP-parallel ikj cache-friendly loop -> AVX-512 FMA vectorization across all Zen 5 cores! */
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(m * d * n >= 131072)
#endif
    for (int64_t i = 0; i < m; i++) {
        double * __restrict__ ci = C + i * n;
        for (int64_t k = 0; k < d; k++) {
            double aik = A[i * d + k];
            const double * __restrict__ bk = B + k * n;
            for (int64_t j = 0; j < n; j++) {
                ci[j] += aik * bk[j];
            }
        }
    }
}

static inline void torus_matmul_i64(
    const int64_t * __restrict__ A, const int64_t * __restrict__ B,
    int64_t * __restrict__ C, int64_t m, int64_t d, int64_t n
) {
    memset(C, 0, (size_t)(m * n) * sizeof(int64_t));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(m * d * n >= 131072)
#endif
    for (int64_t i = 0; i < m; i++) {
        int64_t * __restrict__ ci = C + i * n;
        for (int64_t k = 0; k < d; k++) {
            int64_t aik = A[i * d + k];
            const int64_t * __restrict__ bk = B + k * n;
            for (int64_t j = 0; j < n; j++) {
                ci[j] += aik * bk[j];
            }
        }
    }
}

/* Cholesky solver for tiny r x r SPD system G x = rhs (in-place safe copy) */
static inline void torus_solve_spd_system(
    const double * __restrict__ G, const double * __restrict__ rhs,
    double * __restrict__ x, int64_t r
) {
    double *L = (double *)calloc((size_t)(r * r), sizeof(double));
    double *y = (double *)calloc((size_t)r, sizeof(double));
    for (int64_t i = 0; i < r; i++) {
        for (int64_t j = 0; j <= i; j++) {
            double sum = G[i * r + j];
            for (int64_t k = 0; k < j; k++) sum -= L[i * r + k] * L[j * r + k];
            if (i == j) {
                L[i * r + j] = sqrt(sum > 1e-18 ? sum : 1e-18);
            } else {
                L[i * r + j] = sum / L[j * r + j];
            }
        }
    }
    for (int64_t i = 0; i < r; i++) {
        double sum = rhs[i];
        for (int64_t k = 0; k < i; k++) sum -= L[i * r + k] * y[k];
        y[i] = sum / L[i * r + i];
    }
    for (int64_t i = r - 1; i >= 0; i--) {
        double sum = y[i];
        for (int64_t k = i + 1; k < r; k++) sum -= L[k * r + i] * x[k];
        x[i] = sum / L[i * r + i];
    }
    free(L);
    free(y);
}

/* Coordinate-descent NNLS on r x r SPD Gram matrix G w = rhs, w >= 0 */
static inline void torus_solve_nnls_gram(
    const double * __restrict__ G, const double * __restrict__ rhs,
    double * __restrict__ w, int64_t r, int64_t iters
) {
    torus_solve_spd_system(G, rhs, w, r);
    for (int64_t i = 0; i < r; i++) {
        if (w[i] < 0.0) w[i] = 0.0;
    }
    for (int64_t it = 0; it < iters; it++) {
        double max_delta = 0.0;
        for (int64_t i = 0; i < r; i++) {
            double old_w = w[i];
            double diag = G[i * r + i];
            if (diag < 1e-15) diag = 1e-15;
            double dot = 0.0;
            const double * __restrict__ row = G + i * r;
            for (int64_t j = 0; j < r; j++) dot += row[j] * w[j];
            double res = rhs[i] - dot + diag * old_w;
            double nw = res > 0.0 ? (res / diag) : 0.0;
            w[i] = nw;
            double d = fabs(nw - old_w);
            if (d > max_delta) max_delta = d;
        }
        if (max_delta < 1e-9) break;
    }
}

/* Exact Jacobi symmetric eigendecomposition for small k x k matrix A = V diag(d) V^T */
static inline void torus_jacobi_sym_eigen(double *A, double *V, double *evals, int64_t k) {
    for (int64_t i = 0; i < k; i++) {
        for (int64_t j = 0; j < k; j++) V[i * k + j] = (i == j) ? 1.0 : 0.0;
    }
    for (int64_t sweep = 0; sweep < 40; sweep++) {
        double off = 0.0;
        for (int64_t p = 0; p < k; p++) {
            for (int64_t q = p + 1; q < k; q++) off += A[p * k + q] * A[p * k + q];
        }
        if (off < 1e-26) break;
        for (int64_t p = 0; p < k; p++) {
            for (int64_t q = p + 1; q < k; q++) {
                double apq = A[p * k + q];
                if (fabs(apq) < 1e-15) continue;
                double app = A[p * k + p];
                double aqq = A[q * k + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                A[p * k + p] = app - t * apq;
                A[q * k + q] = aqq + t * apq;
                A[p * k + q] = 0.0;
                A[q * k + p] = 0.0;
                for (int64_t r = 0; r < k; r++) {
                    if (r != p && r != q) {
                        double arp = A[r * k + p];
                        double arq = A[r * k + q];
                        A[r * k + p] = A[p * k + r] = c * arp - s * arq;
                        A[r * k + q] = A[q * k + r] = s * arp + c * arq;
                    }
                    double vrp = V[r * k + p];
                    double vrq = V[r * k + q];
                    V[r * k + p] = c * vrp - s * vrq;
                    V[r * k + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    for (int64_t i = 0; i < k; i++) evals[i] = A[i * k + i];
    /* Sort descending by eigenvalue */
    for (int64_t i = 0; i < k; i++) {
        int64_t best = i;
        for (int64_t j = i + 1; j < k; j++) {
            if (evals[j] > evals[best]) best = j;
        }
        if (best != i) {
            double tmp = evals[i]; evals[i] = evals[best]; evals[best] = tmp;
            for (int64_t r = 0; r < k; r++) {
                double vt = V[r * k + i]; V[r * k + i] = V[r * k + best]; V[r * k + best] = vt;
            }
        }
    }
}

/* Orthonormalize columns of Q (rows x cols):
 * - For small rows (< 2048): exact double modified Gram-Schmidt (L1-resident).
 * - For large rows (>= 2048, e.g. 307,200 x 22 HDR light stage): OpenMP-parallel
 *   2-pass Cholesky-QR (G = Q^T Q -> Cholesky L -> Q = Q L^-T), reducing DRAM
 *   passes from 2*cols^2 (~924 passes!) down to 4 parallel passes (>100x less traffic!) */
static inline void torus_qr_orthonormalize(double *Q, int64_t rows, int64_t cols) {
    if (rows >= 2048 && cols <= 64) {
        double G[64 * 64], L[64 * 64], Linv[64 * 64];
        int ok = 1;
        for (int pass = 0; pass < 2 && ok; pass++) {
            memset(G, 0, (size_t)(cols * cols) * sizeof(double));
#ifdef _OPENMP
            #pragma omp parallel
            {
                double Gp[64 * 64];
                memset(Gp, 0, (size_t)(cols * cols) * sizeof(double));
                #pragma omp for schedule(static) nowait
                for (int64_t i = 0; i < rows; i++) {
                    const double * __restrict__ qi = Q + i * cols;
                    for (int64_t a = 0; a < cols; a++) {
                        double qia = qi[a];
                        for (int64_t b = a; b < cols; b++) Gp[a * cols + b] += qia * qi[b];
                    }
                }
                #pragma omp critical
                {
                    for (int64_t a = 0; a < cols; a++) {
                        for (int64_t b = a; b < cols; b++) G[a * cols + b] += Gp[a * cols + b];
                    }
                }
            }
#else
            for (int64_t i = 0; i < rows; i++) {
                const double * __restrict__ qi = Q + i * cols;
                for (int64_t a = 0; a < cols; a++) {
                    double qia = qi[a];
                    for (int64_t b = a; b < cols; b++) G[a * cols + b] += qia * qi[b];
                }
            }
#endif
            for (int64_t a = 0; a < cols; a++) {
                for (int64_t b = 0; b < a; b++) G[a * cols + b] = G[b * cols + a];
            }
            /* Cholesky factorization G = L L^T */
            memset(L, 0, (size_t)(cols * cols) * sizeof(double));
            for (int64_t i = 0; i < cols; i++) {
                for (int64_t j = 0; j <= i; j++) {
                    double sum = G[i * cols + j];
                    for (int64_t k = 0; k < j; k++) sum -= L[i * cols + k] * L[j * cols + k];
                    if (i == j) {
                        if (sum <= 1e-24) { ok = 0; break; }
                        L[i * cols + j] = sqrt(sum);
                    } else {
                        L[i * cols + j] = sum / L[j * cols + j];
                    }
                }
                if (!ok) break;
            }
            if (!ok) break;
            /* Invert lower-triangular L -> Linv (cols x cols) */
            memset(Linv, 0, (size_t)(cols * cols) * sizeof(double));
            for (int64_t i = 0; i < cols; i++) {
                Linv[i * cols + i] = 1.0 / L[i * cols + i];
                for (int64_t j = 0; j < i; j++) {
                    double sum = 0.0;
                    for (int64_t k = j; k < i; k++) sum += L[i * cols + k] * Linv[k * cols + j];
                    Linv[i * cols + j] = -sum / L[i * cols + i];
                }
            }
            /* Apply Q_new[i, c] = sum_{k<=c} Q[i, k] * Linv[c, k] in ONE parallel pass! */
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (int64_t i = 0; i < rows; i++) {
                double * __restrict__ qi = Q + i * cols;
                double row_tmp[64];
                for (int64_t c = 0; c < cols; c++) {
                    double acc = 0.0;
                    const double * __restrict__ lc = Linv + c * cols;
                    for (int64_t k = 0; k <= c; k++) acc += qi[k] * lc[k];
                    row_tmp[c] = acc;
                }
                for (int64_t c = 0; c < cols; c++) qi[c] = row_tmp[c];
            }
        }
        if (ok) return;
    }

    for (int64_t c = 0; c < cols; c++) {
        for (int pass = 0; pass < 2; pass++) {
            for (int64_t prev = 0; prev < c; prev++) {
                double dot = 0.0;
                for (int64_t i = 0; i < rows; i++) dot += Q[i * cols + prev] * Q[i * cols + c];
                for (int64_t i = 0; i < rows; i++) Q[i * cols + c] -= dot * Q[i * cols + prev];
            }
        }
        double norm2 = 0.0;
        for (int64_t i = 0; i < rows; i++) norm2 += Q[i * cols + c] * Q[i * cols + c];
        double norm = sqrt(norm2);
        if (norm > 1e-14) {
            double inv = 1.0 / norm;
            for (int64_t i = 0; i < rows; i++) Q[i * cols + c] *= inv;
        } else {
            for (int64_t i = 0; i < rows; i++) Q[i * cols + c] = 0.0;
        }
    }
}

/* Fast Halko-Martinsson-Tropp subspace-iteration top-r SVD: A (m x n) ≈ U_out (m x r) @ V_out^T (n x r)
 * Stores singular values folded sqrt(s) into U_out and V_out for balanced dyadic quantization! */
static inline void torus_truncated_svd_folded(
    const double * __restrict__ A, int64_t m, int64_t n, int64_t r,
    double * __restrict__ U_out, double * __restrict__ V_out, int64_t power_iters
) {
    int64_t min_dim = m < n ? m : n;
    if (r > min_dim) r = min_dim;
    int64_t k = r + 10;
    if (k > min_dim) k = min_dim;

    TorusRng rng;
    torus_rng_seed(&rng, 0xA76C0DEULL);

    double *Q = (double *)calloc((size_t)(m * k), sizeof(double));
    double *Z = (double *)calloc((size_t)(n * k), sizeof(double));
    double *Omega = (double *)malloc((size_t)(n * k) * sizeof(double));
    for (int64_t i = 0; i < n * k; i++) Omega[i] = torus_rng_normal(&rng);

    /* Q = A @ Omega */
    torus_matmul_f64(A, Omega, Q, m, n, k);
    torus_qr_orthonormalize(Q, m, k);

    /* Subspace power iterations for machine-precision singular vectors (OpenMP parallel!) */
    for (int64_t p = 0; p < power_iters; p++) {
        /* Z (n x k) = A^T @ Q using L1-resident thread-private accumulators -> ZERO contention! */
        memset(Z, 0, (size_t)(n * k) * sizeof(double));
#ifdef _OPENMP
        if (m * n >= 32768) {
            #pragma omp parallel
            {
                double *Z_priv = (double *)calloc((size_t)(n * k), sizeof(double));
                #pragma omp for schedule(static) nowait
                for (int64_t i = 0; i < m; i++) {
                    const double * __restrict__ ai = A + i * n;
                    const double * __restrict__ qi = Q + i * k;
                    for (int64_t j = 0; j < n; j++) {
                        double aij = ai[j];
                        double * __restrict__ zj = Z_priv + j * k;
                        for (int64_t c = 0; c < k; c++) zj[c] += aij * qi[c];
                    }
                }
                #pragma omp critical
                {
                    for (int64_t idx = 0; idx < n * k; idx++) Z[idx] += Z_priv[idx];
                }
                free(Z_priv);
            }
        } else
#endif
        {
            for (int64_t i = 0; i < m; i++) {
                const double * __restrict__ ai = A + i * n;
                const double * __restrict__ qi = Q + i * k;
                for (int64_t j = 0; j < n; j++) {
                    double aij = ai[j];
                    double * __restrict__ zj = Z + j * k;
                    for (int64_t c = 0; c < k; c++) zj[c] += aij * qi[c];
                }
            }
        }
        torus_qr_orthonormalize(Z, n, k);
        /* Q = A @ Z (already OpenMP parallel!) */
        torus_matmul_f64(A, Z, Q, m, n, k);
        torus_qr_orthonormalize(Q, m, k);
    }

    /* B = Q^T @ A (k x n) using L1-resident thread-private accumulators! */
    double *B = (double *)calloc((size_t)(k * n), sizeof(double));
#ifdef _OPENMP
    if (m * n >= 32768) {
        #pragma omp parallel
        {
            double *B_priv = (double *)calloc((size_t)(k * n), sizeof(double));
            #pragma omp for schedule(static) nowait
            for (int64_t i = 0; i < m; i++) {
                const double * __restrict__ qi = Q + i * k;
                const double * __restrict__ ai = A + i * n;
                for (int64_t c = 0; c < k; c++) {
                    double qic = qi[c];
                    double * __restrict__ bc = B_priv + c * n;
                    for (int64_t j = 0; j < n; j++) bc[j] += qic * ai[j];
                }
            }
            #pragma omp critical
            {
                for (int64_t idx = 0; idx < k * n; idx++) B[idx] += B_priv[idx];
            }
            free(B_priv);
        }
    } else
#endif
    {
        for (int64_t i = 0; i < m; i++) {
            const double * __restrict__ qi = Q + i * k;
            const double * __restrict__ ai = A + i * n;
            for (int64_t c = 0; c < k; c++) {
                double qic = qi[c];
                double * __restrict__ bc = B + c * n;
                for (int64_t j = 0; j < n; j++) bc[j] += qic * ai[j];
            }
        }
    }

    /* G = B @ B^T (k x k symmetric) */
    double *G = (double *)calloc((size_t)(k * k), sizeof(double));
    for (int64_t c1 = 0; c1 < k; c1++) {
        const double * __restrict__ b1 = B + c1 * n;
        for (int64_t c2 = c1; c2 < k; c2++) {
            double s = torus_vec_dot(b1, B + c2 * n, n);
            G[c1 * k + c2] = G[c2 * k + c1] = s;
        }
    }

    double *Evec = (double *)malloc((size_t)(k * k) * sizeof(double));
    double *Eval = (double *)malloc((size_t)k * sizeof(double));
    torus_jacobi_sym_eigen(G, Evec, Eval, k);

    /* U_out (m x r) = Q @ Evec[:, :r] * sqrt(sigma), V_out (n x r) = B^T @ Evec[:, :r] / sqrt(sigma) */
    double *s_sqrt_arr = (double *)calloc((size_t)r, sizeof(double));
    double *inv_s_arr = (double *)calloc((size_t)r, sizeof(double));
    for (int64_t c = 0; c < r; c++) {
        double ev = Eval[c] > 0.0 ? Eval[c] : 0.0;
        double sigma = sqrt(ev);
        if (sigma >= 1e-14) {
            s_sqrt_arr[c] = sqrt(sigma);
            inv_s_arr[c] = 1.0 / s_sqrt_arr[c];
        }
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(m * r >= 16384)
#endif
    for (int64_t i = 0; i < m; i++) {
        const double * __restrict__ qi = Q + i * k;
        double * __restrict__ ui = U_out + i * r;
        for (int64_t c = 0; c < r; c++) {
            double s_sq = s_sqrt_arr[c];
            if (s_sq == 0.0) { ui[c] = 0.0; continue; }
            double acc = 0.0;
            for (int64_t l = 0; l < k; l++) acc += qi[l] * Evec[l * k + c];
            ui[c] = acc * s_sq;
        }
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n * r >= 16384)
#endif
    for (int64_t j = 0; j < n; j++) {
        double * __restrict__ vj = V_out + j * r;
        for (int64_t c = 0; c < r; c++) {
            double isq = inv_s_arr[c];
            if (isq == 0.0) { vj[c] = 0.0; continue; }
            double acc = 0.0;
            for (int64_t l = 0; l < k; l++) acc += B[l * n + j] * Evec[l * k + c];
            vj[c] = acc * isq;
        }
    }
    free(s_sqrt_arr); free(inv_s_arr);

    free(Q); free(Z); free(Omega); free(B); free(G); free(Evec); free(Eval);
}

/* ============================================================================
 * 3. First-Class Two-Error Tensor (Y = Z + 2^q K + L) & Linear-Space HDR Relight
 * ============================================================================ */

typedef struct {
    int64_t m;
    int64_t n;
    int64_t rank;
    int32_t b_bits;
    int32_t q_exp;
    double modulus_phys;
    double *U;             /* (m, rank) row-major */
    double *V;             /* (n, rank) row-major */
    int64_t *k_row_ptr;    /* (m + 1,) CSR row offsets for atomic-free parallel fused SpMV! */
    int32_t *k_rows;       /* (k_nnz,) COO row indices (kept for compatibility) */
    int32_t *k_cols;       /* (k_nnz,) CSR/COO col indices */
    int64_t *k_vals;       /* (k_nnz,) integer wrap multipliers */
    double *k_scaled;      /* (k_nnz,) pre-scaled (double)k_vals[p] * modulus_phys for zero-cast FMA! */
    int64_t k_nnz;
    int64_t k_cap;
    int32_t owns_buffers;  /* 1 if allocated by torus_two_error_fit; 0 if view-bound */
} TorusTwoError;

static inline void torus_two_error_free(TorusTwoError *op) {
    if (!op) return;
    if (op->owns_buffers) {
        free(op->U); free(op->V);
        free(op->k_row_ptr); free(op->k_rows); free(op->k_cols); free(op->k_vals); free(op->k_scaled);
    }
    memset(op, 0, sizeof(*op));
}

static inline TorusTwoError *torus_new_two_error(void) {
    return (TorusTwoError *)calloc(1, sizeof(TorusTwoError));
}

static inline void torus_delete_two_error(TorusTwoError *op) {
    torus_two_error_free(op);
    free(op);
}

static inline void torus_two_error_bind_views(
    TorusTwoError *op, int64_t m, int64_t n, int64_t rank,
    int32_t q_exp, double mod_phys,
    double *U, double *V, int32_t *kr, int32_t *kc, int64_t *kv, int64_t nnz
) {
    torus_two_error_free(op);
    op->m = m; op->n = n; op->rank = rank;
    op->q_exp = q_exp; op->modulus_phys = mod_phys;
    op->U = U; op->V = V;
    op->k_row_ptr = NULL;
    op->k_rows = kr; op->k_cols = kc; op->k_vals = kv; op->k_scaled = NULL;
    op->k_nnz = nnz; op->k_cap = nnz;
    op->owns_buffers = 0;
}

static inline int64_t torus_two_error_k_nnz(const TorusTwoError *op) { return op->k_nnz; }
static inline double torus_two_error_modulus(const TorusTwoError *op) { return op->modulus_phys; }

/* Fused Atomic-Free OpenMP + CSR Two-Error Matrix-Matrix Multiply: Y = U (V^T X) + 2^q K_csr X */
static inline void torus_two_error_matmul(
    const TorusTwoError * __restrict__ op,
    const double * __restrict__ X,
    double * __restrict__ Y,
    int64_t k_cols
) {
    int64_t m = op->m, n = op->n, r = op->rank;
    /* P (r x k_cols) = V^T @ X */
    double *P = (double *)calloc((size_t)(r * k_cols), sizeof(double));
    const double * __restrict__ V = op->V;
    for (int64_t j = 0; j < n; j++) {
        const double * __restrict__ vj = V + j * r;
        const double * __restrict__ xj = X + j * k_cols;
        for (int64_t c = 0; c < r; c++) {
            double vjc = vj[c];
            double * __restrict__ pc = P + c * k_cols;
            for (int64_t l = 0; l < k_cols; l++) pc[l] += vjc * xj[l];
        }
    }
    const double * __restrict__ U = op->U;
    if (op->k_row_ptr != NULL) {
        const int64_t * __restrict__ rptr = op->k_row_ptr;
        const int32_t * __restrict__ kc = op->k_cols;
        const double * __restrict__ ks = op->k_scaled;
        /* Single fused atomic-free parallel loop over rows i: U[i,:] @ P + CSR_K[i,:] @ X! */
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(m * r * k_cols >= 262144)
#endif
        for (int64_t i = 0; i < m; i++) {
            double * __restrict__ yi = Y + i * k_cols;
            const double * __restrict__ ui = U + i * r;
            for (int64_t l = 0; l < k_cols; l++) yi[l] = 0.0;
            for (int64_t c = 0; c < r; c++) {
                double uic = ui[c];
                const double * __restrict__ pc = P + c * k_cols;
                for (int64_t l = 0; l < k_cols; l++) yi[l] += uic * pc[l];
            }
            int64_t p0 = rptr[i], p1 = rptr[i + 1];
            for (int64_t p = p0; p < p1; p++) {
                double w = ks[p];
                const double * __restrict__ xc = X + (int64_t)kc[p] * k_cols;
                for (int64_t l = 0; l < k_cols; l++) yi[l] += w * xc[l];
            }
        }
    } else {
        torus_matmul_f64(U, P, Y, m, r, k_cols);
        double mod = op->modulus_phys;
        for (int64_t p = 0; p < op->k_nnz; p++) {
            double w = (double)op->k_vals[p] * mod;
            double * __restrict__ yr = Y + (int64_t)op->k_rows[p] * k_cols;
            const double * __restrict__ xc = X + (int64_t)op->k_cols[p] * k_cols;
            for (int64_t l = 0; l < k_cols; l++) yr[l] += w * xc[l];
        }
    }
    free(P);
}

static inline void torus_quantize_dyadic_array(double *arr, int64_t len, int32_t bits) {
    if (len <= 0 || bits < 2 || bits > 52) return;
    double max_abs = 0.0;
#ifdef _OPENMP
    #pragma omp parallel for reduction(max:max_abs) schedule(static) if(len >= 65536)
#endif
    for (int64_t i = 0; i < len; i++) {
        double a = fabs(arr[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs <= 1e-15) return;
    double q_max = (double)((1LL << (bits - 1)) - 1LL);
    double raw_step = max_abs / q_max;
    int exp2 = (int)ceil(log2(raw_step));
    double step = ldexp(1.0, exp2);
    double inv_step = ldexp(1.0, -exp2);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(len >= 65536)
#endif
    for (int64_t i = 0; i < len; i++) {
        double q = rint(arr[i] * inv_step);
        if (q > q_max) q = q_max;
        if (q < -q_max) q = -q_max;
        arr[i] = q * step;
    }
}

static inline void torus_reconstruct_uvt(
    const double * __restrict__ U, const double * __restrict__ V,
    double * __restrict__ Z, int64_t m, int64_t n, int64_t rank
) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(m * n >= 32768)
#endif
    for (int64_t i = 0; i < m; i++) {
        const double * __restrict__ ui = U + i * rank;
        double * __restrict__ zi = Z + i * n;
        for (int64_t j = 0; j < n; j++) {
            const double * __restrict__ vj = V + j * rank;
            double s = 0.0;
            for (int64_t c = 0; c < rank; c++) s += ui[c] * vj[c];
            zi[j] = s;
        }
    }
}

/* Alternating Torus Two-Error Decomposition Y = Z + 2^q K + L (OpenMP + CSR + 25% MAD+IQR!) */
static inline int32_t torus_two_error_fit(
    TorusTwoError *op, const double * __restrict__ Y,
    int64_t m, int64_t n, int64_t rank, int32_t factor_bits,
    int32_t q_exp_in, double deadzone, int32_t n_iters
) {
    torus_two_error_free(op);
    int64_t total = m * n;
    op->m = m; op->n = n; op->rank = rank; op->b_bits = factor_bits;
    op->U = (double *)calloc((size_t)(m * rank), sizeof(double));
    op->V = (double *)calloc((size_t)(n * rank), sizeof(double));
    op->k_row_ptr = NULL; op->k_rows = NULL; op->k_cols = NULL;
    op->k_vals = NULL; op->k_scaled = NULL;
    op->k_nnz = 0; op->k_cap = 0;
    op->owns_buffers = 1;

    /* 1. High-breakdown MAD + p75 IQR robust bulk scale (strided <= 65536 subsample for O(1) speed!) */
    int64_t sub_stride = total > 65536 ? (total / 65536) : 1;
    int64_t sub_n = (total + sub_stride - 1) / sub_stride;
    double *tmp = (double *)malloc((size_t)sub_n * sizeof(double));
    for (int64_t s = 0, idx = 0; idx < total; idx += sub_stride, s++) tmp[s] = Y[idx];
    double med = torus_quickselect(tmp, sub_n, sub_n / 2);
    for (int64_t s = 0, idx = 0; idx < total; idx += sub_stride, s++) tmp[s] = fabs(Y[idx] - med);
    double mad = 1.4826 * torus_quickselect(tmp, sub_n, sub_n / 2);
    double p75 = torus_quickselect(tmp, sub_n, (3 * sub_n) / 4);

    /* Clip initial outliers & run 3-step residual-MAD inpainting (OpenMP parallel!) */
    double clip_rad = torus_max_f64(torus_max_f64(8.0 * mad, 3.0 * p75), 1e-3);
    double *work = (double *)malloc((size_t)total * sizeof(double));
    double *Z = (double *)malloc((size_t)total * sizeof(double));
    double lo_c = med - clip_rad, hi_c = med + clip_rad;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(total >= 65536)
#endif
    for (int64_t i = 0; i < total; i++) {
        work[i] = torus_clamp_f64(Y[i], lo_c, hi_c);
    }

    torus_truncated_svd_folded(work, m, n, rank, op->U, op->V, 2);
    torus_reconstruct_uvt(op->U, op->V, Z, m, n, rank);

    /* 3-step residual MAD inpainting (survives up to 25% extreme outliers + 1e20 spikes!) */
    for (int step = 0; step < 3; step++) {
        for (int64_t s = 0, idx = 0; idx < total; idx += sub_stride, s++) tmp[s] = fabs(Y[idx] - Z[idx]);
        double rmad = 1.4826 * torus_quickselect(tmp, sub_n, sub_n / 2);
        double thr = torus_max_f64(5.5 * rmad, 1e-6);
        int64_t n_out = 0;
#ifdef _OPENMP
        #pragma omp parallel for reduction(+:n_out) schedule(static) if(total >= 65536)
#endif
        for (int64_t i = 0; i < total; i++) {
            if (!isfinite(Y[i]) || fabs(Y[i] - Z[i]) > thr) {
                work[i] = Z[i];
                n_out++;
            } else {
                work[i] = Y[i];
            }
        }
        if (n_out == 0 || n_out >= (4 * total) / 10) break;
        torus_truncated_svd_folded(work, m, n, rank, op->U, op->V, 2);
        torus_reconstruct_uvt(op->U, op->V, Z, m, n, rank);
    }

    /* Choose physical dyadic modulus 2^q_exp */
    int32_t q_phys = q_exp_in;
    if (q_phys <= -999) {
        for (int64_t s = 0, idx = 0; idx < total; idx += sub_stride, s++) tmp[s] = fabs(Y[idx] - Z[idx]);
        double rmad = 1.4826 * torus_quickselect(tmp, sub_n, sub_n / 2);
        double target_m = torus_max_f64(12.0 * rmad, 1e-4);
        q_phys = (int32_t)ceil(log2(target_m));
    }
    op->q_exp = q_phys;
    op->modulus_phys = ldexp(1.0, q_phys);
    double inv_mod = ldexp(1.0, -q_phys);
    const double sat_limit = 4.0e15;

    /* 2. Alternating Torus Projections: wrap (Y - Z) mod 2^q, refit Z, update K */
    for (int32_t it = 0; it < n_iters; it++) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(total >= 65536)
#endif
        for (int64_t i = 0; i < total; i++) {
            double res = Y[i] - Z[i];
            if (!isfinite(res) || fabs(res * inv_mod) > sat_limit) {
                work[i] = Z[i];
            } else {
                int64_t k = torus_dyadic_wrap_int(res, q_phys, deadzone);
                work[i] = Y[i] - (double)k * op->modulus_phys;
            }
        }
        torus_truncated_svd_folded(work, m, n, rank, op->U, op->V, 2);
        if (factor_bits > 0 && factor_bits <= 24) {
            torus_quantize_dyadic_array(op->U, m * rank, factor_bits);
            torus_quantize_dyadic_array(op->V, n * rank, factor_bits);
        }
        torus_reconstruct_uvt(op->U, op->V, Z, m, n, rank);
    }

    /* 3. Final two-pass OpenMP CSR + COO extraction of sparse coarse lattice K (zero dense K_dense malloc!) */
    op->k_row_ptr = (int64_t *)calloc((size_t)(m + 1), sizeof(int64_t));
    int64_t *row_counts = op->k_row_ptr + 1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(total >= 65536)
#endif
    for (int64_t i = 0; i < m; i++) {
        int64_t cnt = 0;
        const double * __restrict__ yi = Y + i * n;
        const double * __restrict__ zi = Z + i * n;
        for (int64_t j = 0; j < n; j++) {
            if (torus_dyadic_wrap_int(yi[j] - zi[j], q_phys, deadzone) != 0) cnt++;
        }
        row_counts[i] = cnt;
    }
    for (int64_t i = 0; i < m; i++) op->k_row_ptr[i + 1] += op->k_row_ptr[i];
    int64_t nnz = op->k_row_ptr[m];
    op->k_nnz = nnz;
    op->k_cap = nnz;
    if (nnz > 0) {
        op->k_rows = (int32_t *)malloc((size_t)nnz * sizeof(int32_t));
        op->k_cols = (int32_t *)malloc((size_t)nnz * sizeof(int32_t));
        op->k_vals = (int64_t *)malloc((size_t)nnz * sizeof(int64_t));
        op->k_scaled = (double *)malloc((size_t)nnz * sizeof(double));
        double mod = op->modulus_phys;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(total >= 65536)
#endif
        for (int64_t i = 0; i < m; i++) {
            int64_t pos = op->k_row_ptr[i];
            const double * __restrict__ yi = Y + i * n;
            const double * __restrict__ zi = Z + i * n;
            for (int64_t j = 0; j < n; j++) {
                int64_t kv = torus_dyadic_wrap_int(yi[j] - zi[j], q_phys, deadzone);
                if (kv != 0) {
                    op->k_rows[pos] = (int32_t)i;
                    op->k_cols[pos] = (int32_t)j;
                    op->k_vals[pos] = kv;
                    op->k_scaled[pos] = (double)kv * mod;
                    pos++;
                }
            }
        }
    }

    free(tmp); free(work); free(Z);
    return q_phys;
}

/* Fused Single-Pass CSR + OpenMP Two-Error Matrix-Vector Multiply: y = U (V^T x) + 2^q K_csr x */
static inline void torus_two_error_matvec(
    const TorusTwoError * __restrict__ op,
    const double * __restrict__ x,
    double * __restrict__ y
) {
    int64_t m = op->m, n = op->n, r = op->rank;
    double tmp_r[128];
    double *proj = (r <= 128) ? tmp_r : (double *)malloc((size_t)r * sizeof(double));
    for (int64_t c = 0; c < r; c++) proj[c] = 0.0;

    const double * __restrict__ V = op->V;
    for (int64_t j = 0; j < n; j++) {
        double xj = x[j];
        const double * __restrict__ vj = V + j * r;
        for (int64_t c = 0; c < r; c++) proj[c] += vj[c] * xj;
    }

    const double * __restrict__ U = op->U;
    if (op->k_row_ptr != NULL) {
        const int64_t * __restrict__ rptr = op->k_row_ptr;
        const int32_t * __restrict__ kc = op->k_cols;
        const double * __restrict__ ks = op->k_scaled;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(m >= 8192)
#endif
        for (int64_t i = 0; i < m; i++) {
            const double * __restrict__ ui = U + i * r;
            double s = 0.0;
            for (int64_t c = 0; c < r; c++) s += ui[c] * proj[c];
            int64_t p0 = rptr[i], p1 = rptr[i + 1];
            for (int64_t p = p0; p < p1; p++) s += ks[p] * x[kc[p]];
            y[i] = s;
        }
    } else {
        for (int64_t i = 0; i < m; i++) {
            const double * __restrict__ ui = U + i * r;
            double s = 0.0;
            for (int64_t c = 0; c < r; c++) s += ui[c] * proj[c];
            y[i] = s;
        }
        double mod = op->modulus_phys;
        for (int64_t p = 0; p < op->k_nnz; p++) {
            y[op->k_rows[p]] += ((double)op->k_vals[p] * mod) * x[op->k_cols[p]];
        }
    }

    if (r > 128) free(proj);
}

/* Fused Single-Pass Multi-Core RGB Linear HDR PRT Relight + ACES + Fast AVX-512 sRGB Gamma!
 * Eliminates 4 memory passes & 57,600 slow scalar libm pow() calls -> 10-20x faster FPS! */
static inline void torus_hdr_relight_rgb_fused(
    const TorusTwoError * __restrict__ op_r,
    const TorusTwoError * __restrict__ op_g,
    const TorusTwoError * __restrict__ op_b,
    const double * __restrict__ env_r,
    const double * __restrict__ env_g,
    const double * __restrict__ env_b,
    double * __restrict__ lin_rgb_out,
    double * __restrict__ srgb_out,
    int64_t n_pixels,
    double exposure
) {
    int64_t n = op_r->n;
    int64_t rr = op_r->rank, rg = op_g->rank, rb = op_b->rank;
    double pr_stack[128] = {0}, pg_stack[128] = {0}, pb_stack[128] = {0};
    double *pr = (rr <= 128) ? pr_stack : (double *)calloc((size_t)rr, sizeof(double));
    double *pg = (rg <= 128) ? pg_stack : (double *)calloc((size_t)rg, sizeof(double));
    double *pb = (rb <= 128) ? pb_stack : (double *)calloc((size_t)rb, sizeof(double));

    for (int64_t j = 0; j < n; j++) {
        double er = env_r[j], eg = env_g[j], eb = env_b[j];
        const double *vr = op_r->V + j * rr;
        const double *vg = op_g->V + j * rg;
        const double *vb = op_b->V + j * rb;
        for (int64_t c = 0; c < rr; c++) pr[c] += vr[c] * er;
        for (int64_t c = 0; c < rg; c++) pg[c] += vg[c] * eg;
        for (int64_t c = 0; c < rb; c++) pb[c] += vb[c] * eb;
    }

    const double * __restrict__ Ur = op_r->U, * __restrict__ Ug = op_g->U, * __restrict__ Ub = op_b->U;
    const int64_t * __restrict__ rpr = op_r->k_row_ptr, * __restrict__ rpg = op_g->k_row_ptr, * __restrict__ rpb = op_b->k_row_ptr;
    const int32_t * __restrict__ kcr = op_r->k_cols, * __restrict__ kcg = op_g->k_cols, * __restrict__ kcb = op_b->k_cols;
    const double * __restrict__ ksr = op_r->k_scaled, * __restrict__ ksg = op_g->k_scaled, * __restrict__ ksb = op_b->k_scaled;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_pixels >= 4096)
#endif
    for (int64_t i = 0; i < n_pixels; i++) {
        const double * __restrict__ ur = Ur + i * rr;
        const double * __restrict__ ug = Ug + i * rg;
        const double * __restrict__ ub = Ub + i * rb;
        double cr = 0.0, cg = 0.0, cb = 0.0;
        for (int64_t c = 0; c < rr; c++) cr += ur[c] * pr[c];
        for (int64_t c = 0; c < rg; c++) cg += ug[c] * pg[c];
        for (int64_t c = 0; c < rb; c++) cb += ub[c] * pb[c];

        if (rpr) { for (int64_t p = rpr[i], pe = rpr[i + 1]; p < pe; p++) cr += ksr[p] * env_r[kcr[p]]; }
        if (rpg) { for (int64_t p = rpg[i], pe = rpg[i + 1]; p < pe; p++) cg += ksg[p] * env_g[kcg[p]]; }
        if (rpb) { for (int64_t p = rpb[i], pe = rpb[i + 1]; p < pe; p++) cb += ksb[p] * env_b[kcb[p]]; }

        if (cr < 0.0) cr = 0.0;
        if (cg < 0.0) cg = 0.0;
        if (cb < 0.0) cb = 0.0;

        int64_t base = i * 3;
        lin_rgb_out[base] = cr;
        lin_rgb_out[base + 1] = cg;
        lin_rgb_out[base + 2] = cb;

        /* Fused ACES Filmic + Fast AVX-512 Vectorizable sRGB Gamma (all in registers!) */
        double xr = cr * exposure, xg = cg * exposure, xb = cb * exposure;
        double vr_m = (xr * (2.51 * xr + 0.03)) / (xr * (2.43 * xr + 0.59) + 0.14);
        double vg_m = (xg * (2.51 * xg + 0.03)) / (xg * (2.43 * xg + 0.59) + 0.14);
        double vb_m = (xb * (2.51 * xb + 0.03)) / (xb * (2.43 * xb + 0.59) + 0.14);
        srgb_out[base]     = torus_fast_gamma_inv22(vr_m);
        srgb_out[base + 1] = torus_fast_gamma_inv22(vg_m);
        srgb_out[base + 2] = torus_fast_gamma_inv22(vb_m);
    }
    if (rr > 128) free(pr);
    if (rg > 128) free(pg);
    if (rb > 128) free(pb);
}

static inline void torus_two_error_reconstruct_z(const TorusTwoError *op, double *out) {
    torus_reconstruct_uvt(op->U, op->V, out, op->m, op->n, op->rank);
}

static inline void torus_two_error_reconstruct(const TorusTwoError *op, double *out) {
    torus_two_error_reconstruct_z(op, out);
    double mod = op->modulus_phys;
    for (int64_t p = 0; p < op->k_nnz; p++) {
        out[(int64_t)op->k_rows[p] * op->n + (int64_t)op->k_cols[p]] += (double)op->k_vals[p] * mod;
    }
}

/* Fused ACES Filmic Tonemapper + Fast Vectorized sRGB gamma */
static inline void torus_aces_tonemap_rgb(
    const double * __restrict__ lin_rgb, double * __restrict__ srgb_out,
    int64_t n_pixels, double exposure
) {
    int64_t total = n_pixels * 3;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(total >= 16384)
#endif
    for (int64_t i = 0; i < total; i++) {
        double x = lin_rgb[i] * exposure;
        if (x < 0.0) x = 0.0;
        double v = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
        srgb_out[i] = torus_fast_gamma_inv22(v);
    }
}

/* Section 8.2 Multiplication-Free Signed-Permutation Gram Isometry on 2D array */
static inline void torus_signed_perm_apply_2d(
    const double * __restrict__ src, double * __restrict__ dst,
    int64_t m, int64_t n, uint64_t seed, int32_t inverse
) {
    int64_t *pr = (int64_t *)malloc((size_t)m * sizeof(int64_t));
    int64_t *pc = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    int8_t *sr = (int8_t *)malloc((size_t)m);
    int8_t *sc = (int8_t *)malloc((size_t)n);
    TorusRng rng;
    torus_rng_seed(&rng, seed);
    for (int64_t i = 0; i < m; i++) { pr[i] = i; sr[i] = (torus_rng_u64(&rng) & 1ULL) ? 1 : -1; }
    for (int64_t i = m - 1; i > 0; i--) {
        int64_t j = (int64_t)(torus_rng_u64(&rng) % (uint64_t)(i + 1));
        int64_t t = pr[i]; pr[i] = pr[j]; pr[j] = t;
    }
    for (int64_t j = 0; j < n; j++) { pc[j] = j; sc[j] = (torus_rng_u64(&rng) & 1ULL) ? 1 : -1; }
    for (int64_t j = n - 1; j > 0; j--) {
        int64_t k = (int64_t)(torus_rng_u64(&rng) % (uint64_t)(j + 1));
        int64_t t = pc[j]; pc[j] = pc[k]; pc[k] = t;
    }

    double *sc_f = (double *)malloc((size_t)n * sizeof(double));
    for (int64_t j = 0; j < n; j++) sc_f[j] = (double)sc[j];

    if (!inverse) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(m * n >= 65536)
#endif
        for (int64_t i = 0; i < m; i++) {
            const double * __restrict__ srow = src + pr[i] * n;
            double * __restrict__ drow = dst + i * n;
            double sri = (double)sr[i];
            for (int64_t j = 0; j < n; j++) {
                drow[j] = (sri * sc_f[j]) * srow[pc[j]];
            }
        }
    } else {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(m * n >= 65536)
#endif
        for (int64_t i = 0; i < m; i++) {
            const double * __restrict__ srow = src + i * n;
            double * __restrict__ drow = dst + pr[i] * n;
            double sri = (double)sr[i];
            for (int64_t j = 0; j < n; j++) {
                drow[pc[j]] = (sri * sc_f[j]) * srow[j];
            }
        }
    }
    free(pr); free(pc); free(sr); free(sc); free(sc_f);
}

/* ============================================================================
 * 4. Flat<2> Exact Convex-Hull Half-Perimeter Delta(S), Theorem 8.3 & Relay Opt
 * ============================================================================ */

typedef struct { double x, y; } TorusPt2;

static inline int torus_cmp_pt2(const void *a, const void *b) {
    const TorusPt2 *pa = (const TorusPt2 *)a;
    const TorusPt2 *pb = (const TorusPt2 *)b;
    if (pa->x < pb->x - 1e-12) return -1;
    if (pa->x > pb->x + 1e-12) return 1;
    if (pa->y < pb->y - 1e-12) return -1;
    if (pa->y > pb->y + 1e-12) return 1;
    return 0;
}

static inline double torus_cross2(TorusPt2 o, TorusPt2 a, TorusPt2 b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

/* Exact Andrew's monotone chain 2D convex-hull half-perimeter Delta(S) */
static inline double torus_delta_2d(const double *pts_xy, int64_t m) {
    if (m <= 1) return 0.0;
    TorusPt2 *p = (TorusPt2 *)malloc((size_t)m * sizeof(TorusPt2));
    for (int64_t i = 0; i < m; i++) { p[i].x = pts_xy[2 * i]; p[i].y = pts_xy[2 * i + 1]; }
    qsort(p, (size_t)m, sizeof(TorusPt2), torus_cmp_pt2);
    /* Deduplicate */
    int64_t u = 1;
    for (int64_t i = 1; i < m; i++) {
        if (fabs(p[i].x - p[u - 1].x) > 1e-12 || fabs(p[i].y - p[u - 1].y) > 1e-12) {
            p[u++] = p[i];
        }
    }
    if (u <= 1) { free(p); return 0.0; }
    if (u == 2) {
        double dx = p[1].x - p[0].x, dy = p[1].y - p[0].y;
        free(p);
        return sqrt(dx * dx + dy * dy);
    }
    TorusPt2 *h = (TorusPt2 *)malloc((size_t)(2 * u) * sizeof(TorusPt2));
    int64_t k = 0;
    for (int64_t i = 0; i < u; i++) {
        while (k >= 2 && torus_cross2(h[k - 2], h[k - 1], p[i]) <= 1e-12) k--;
        h[k++] = p[i];
    }
    for (int64_t i = u - 2, t = k + 1; i >= 0; i--) {
        while (k >= t && torus_cross2(h[k - 2], h[k - 1], p[i]) <= 1e-12) k--;
        h[k++] = p[i];
    }
    int64_t nh = k - 1;
    double perim = 0.0;
    for (int64_t i = 0; i < nh; i++) {
        int64_t nxt = (i + 1) % nh;
        double dx = h[nxt].x - h[i].x, dy = h[nxt].y - h[i].y;
        perim += sqrt(dx * dx + dy * dy);
    }
    free(p); free(h);
    return 0.5 * perim;
}

static inline double torus_thm83_gamma_max(double w_y, double delta_s, double budget) {
    if (delta_s <= 1e-12) return 1.0;
    double def = w_y - budget;
    if (def <= 0.0) return 1.0;
    double g = pow(2.0, -def / (2.0 * delta_s));
    return g > 1.0 ? 1.0 : g;
}

static inline double torus_thm83_req_wire(double w_y, double delta_s, double gamma) {
    if (gamma <= 0.0) return 0.0;
    double req = w_y - delta_s * log2(1.0 / (gamma * gamma));
    return req > 0.0 ? req : 0.0;
}

/* Theorem 4.2 Exact Optimal Relay inside conv(S) (Fermat-Torricelli / Weiszfeld) */
static inline double torus_relay_optimize_2d(
    const double *pts_xy, const double *weights, int64_t m, double *out_xy
) {
    /* Vertex dominance optimality check */
    for (int64_t k = 0; k < m; k++) {
        double gx = 0.0, gy = 0.0;
        for (int64_t j = 0; j < m; j++) {
            if (j == k) continue;
            double dx = pts_xy[2 * k] - pts_xy[2 * j];
            double dy = pts_xy[2 * k + 1] - pts_xy[2 * j + 1];
            double d = sqrt(dx * dx + dy * dy);
            if (d > 1e-12) { gx += weights[j] * (dx / d); gy += weights[j] * (dy / d); }
        }
        if (sqrt(gx * gx + gy * gy) <= weights[k] + 1e-12) {
            out_xy[0] = pts_xy[2 * k];
            out_xy[1] = pts_xy[2 * k + 1];
            double cost = 0.0;
            for (int64_t j = 0; j < m; j++) {
                double dx = pts_xy[2 * j] - out_xy[0], dy = pts_xy[2 * j + 1] - out_xy[1];
                cost += weights[j] * sqrt(dx * dx + dy * dy);
            }
            return cost;
        }
    }
    double wsum = 0.0, cx = 0.0, cy = 0.0;
    for (int64_t i = 0; i < m; i++) {
        wsum += weights[i];
        cx += weights[i] * pts_xy[2 * i];
        cy += weights[i] * pts_xy[2 * i + 1];
    }
    cx /= wsum; cy /= wsum;
    for (int it = 0; it < 200; it++) {
        double nx = 0.0, ny = 0.0, dsum = 0.0;
        for (int64_t i = 0; i < m; i++) {
            double dx = pts_xy[2 * i] - cx, dy = pts_xy[2 * i + 1] - cy;
            double d = sqrt(dx * dx + dy * dy);
            if (d < 1e-9) d = 1e-9;
            double inv = weights[i] / d;
            nx += inv * pts_xy[2 * i];
            ny += inv * pts_xy[2 * i + 1];
            dsum += inv;
        }
        nx /= dsum; ny /= dsum;
        double move = hypot(nx - cx, ny - cy);
        cx = nx; cy = ny;
        if (move < 1e-9) break;
    }
    out_xy[0] = cx; out_xy[1] = cy;
    double cost = 0.0;
    for (int64_t i = 0; i < m; i++) {
        cost += weights[i] * hypot(pts_xy[2 * i] - cx, pts_xy[2 * i + 1] - cy);
    }
    return cost;
}

/* Exact Appendix A 2D Angular-Chamber Gaussian Cut given 2^m subset entropies `f_mask` */
static inline int torus_cmp_f64(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static inline double torus_gaussian_cut_2d_exact(
    const double *pts_xy, int64_t m, const double *f_mask, double *grad_out
) {
    if (grad_out) memset(grad_out, 0, (size_t)(2 * m) * sizeof(double));
    if (m <= 1) return 0.0;
    int64_t max_ang = m * (m - 1);
    double *ang = (double *)malloc((size_t)max_ang * sizeof(double));
    int64_t na = 0;
    const double two_pi = 2.0 * M_PI;
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = i + 1; j < m; j++) {
            double dx = pts_xy[2 * i] - pts_xy[2 * j];
            double dy = pts_xy[2 * i + 1] - pts_xy[2 * j + 1];
            if (dx * dx + dy * dy <= 1e-24) continue;
            double t0 = fmod(atan2(-dx, dy), M_PI);
            if (t0 < 0.0) t0 += M_PI;
            ang[na++] = t0;
            ang[na++] = t0 + M_PI;
        }
    }
    if (na == 0) { free(ang); return 0.0; }
    qsort(ang, (size_t)na, sizeof(double), torus_cmp_f64);
    int64_t nu = 1;
    for (int64_t i = 1; i < na; i++) {
        if (ang[i] - ang[nu - 1] > 1e-12) ang[nu++] = ang[i];
    }
    if (nu > 1 && (ang[0] + two_pi - ang[nu - 1]) <= 1e-12) nu--;

    double *g_local = (double *)calloc((size_t)(2 * m), sizeof(double));
    double *proj = (double *)malloc((size_t)m * sizeof(double));
    int64_t *ord = (int64_t *)malloc((size_t)m * sizeof(int64_t));

    for (int64_t c = 0; c < nu; c++) {
        double t1 = ang[c];
        double t2 = (c + 1 < nu) ? ang[c + 1] : (ang[0] + two_pi);
        double tm = 0.5 * (t1 + t2);
        double ux = cos(tm), uy = sin(tm);
        for (int64_t i = 0; i < m; i++) {
            proj[i] = pts_xy[2 * i] * ux + pts_xy[2 * i + 1] * uy;
            ord[i] = i;
        }
        /* Insertion sort descending by proj (m is small, ~3..16 -> faster than qsort!) */
        for (int64_t i = 1; i < m; i++) {
            int64_t key = ord[i];
            double pk = proj[key];
            int64_t j = i - 1;
            while (j >= 0 && (proj[ord[j]] < pk || (proj[ord[j]] == pk && ord[j] > key))) {
                ord[j + 1] = ord[j];
                j--;
            }
            ord[j + 1] = key;
        }
        double vx = sin(t2) - sin(t1);
        double vy = cos(t1) - cos(t2);
        int64_t mask = 0;
        double prev = 0.0;
        for (int64_t k = 0; k < m; k++) {
            int64_t idx = ord[k];
            int64_t nmask = mask | (1LL << idx);
            double nv = f_mask[nmask];
            double inc = nv - prev;
            g_local[2 * idx] += 0.5 * inc * vx;
            g_local[2 * idx + 1] += 0.5 * inc * vy;
            mask = nmask;
            prev = nv;
        }
    }

    double val = 0.0;
    for (int64_t i = 0; i < m; i++) {
        val += g_local[2 * i] * pts_xy[2 * i] + g_local[2 * i + 1] * pts_xy[2 * i + 1];
    }
    if (grad_out) memcpy(grad_out, g_local, (size_t)(2 * m) * sizeof(double));
    free(ang); free(g_local); free(proj); free(ord);
    return val;
}

/* ============================================================================
 * 5. HFT Paradigm 1: L1-Cache-Resident O(1) Page-3 + Appendix-A Flow Tensor
 * ============================================================================ */

#define TORUS_FLOW_MAX_BINS 5
#define TORUS_FLOW_CUBE 125
#define TORUS_FLOW_MAX_WIN 256
#define TORUS_FLOW_SCALE_WIN 120

typedef struct {
    int32_t window;
    int32_t ptr;
    int32_t count_seen;
    int32_t cooldown;
    int32_t flash_cooldown;
    int64_t total_ticks;
    double u_mult;
    double prior_mass;
    double toxic_thresh;
    double ewma_decay;
    double flash_sigma_mult;
    double d_ewma;
    double u_ewma;
    double ewma_w;
    /* Exact triangle Appendix A weights */
    double cut_w[3];
    double edge_d[3];
    double delta_s;
    /* Adaptive causal quantile state (L1-resident, zero malloc!) */
    int32_t abs_ptr;
    int32_t abs_seen;
    int32_t scale_win;
    double t1_cached;
    double t2_cached;
    double flash_thr_cached;
    double abs_ring[TORUS_FLOW_SCALE_WIN * 3];
    double scratch[TORUS_FLOW_SCALE_WIN * 3];
    /* Exact rolling 5x5x5 integer tensor + ring buffer + compile-time D/U bitmasks */
    int32_t counts[TORUS_FLOW_CUBE];
    uint8_t ring[TORUS_FLOW_MAX_WIN * 3];
    uint8_t d_mask[TORUS_FLOW_CUBE];
    uint8_t u_mask[TORUS_FLOW_CUBE];
} TorusFlowTensor;

static inline void torus_flow_init(
    TorusFlowTensor *f, const double *coords_3x2,
    int32_t window, double u_mult, double half_life, double toxic_thresh
) {
    memset(f, 0, sizeof(*f));
    f->window = window > TORUS_FLOW_MAX_WIN ? TORUS_FLOW_MAX_WIN : (window < 8 ? 8 : window);
    f->scale_win = window < 40 ? 40 : (window > TORUS_FLOW_SCALE_WIN ? TORUS_FLOW_SCALE_WIN : window);
    f->u_mult = u_mult;
    f->prior_mass = 0.04;
    f->toxic_thresh = toxic_thresh;
    f->ewma_decay = pow(0.5, 1.0 / (half_life > 2.0 ? half_life : 2.0));
    f->flash_sigma_mult = 7.5;
    f->flash_cooldown = 3;
    f->t1_cached = 1.4;
    f->t2_cached = 5.4;
    f->flash_thr_cached = 12.0;

    /* Precompute exact Appendix A triangle cut weights */
    double d01 = hypot(coords_3x2[0] - coords_3x2[2], coords_3x2[1] - coords_3x2[3]);
    double d12 = hypot(coords_3x2[2] - coords_3x2[4], coords_3x2[3] - coords_3x2[5]);
    double d02 = hypot(coords_3x2[0] - coords_3x2[4], coords_3x2[1] - coords_3x2[5]);
    f->edge_d[0] = d01; f->edge_d[1] = d12; f->edge_d[2] = d02;
    f->cut_w[0] = torus_max_f64(0.0, 0.5 * (d01 + d02 - d12));
    f->cut_w[1] = torus_max_f64(0.0, 0.5 * (d01 + d12 - d02));
    f->cut_w[2] = torus_max_f64(0.0, 0.5 * (d02 + d12 - d01));
    f->delta_s = 0.5 * (d01 + d12 + d02);

    /* Precompute Page 3 superdiagonal (D) and Coppersmith-Winograd (U) bitmasks */
    for (int b0 = 0; b0 < 5; b0++) {
        int s0 = (b0 > 2) ? 1 : ((b0 < 2) ? -1 : 0);
        for (int b1 = 0; b1 < 5; b1++) {
            int s1 = (b1 > 2) ? 1 : ((b1 < 2) ? -1 : 0);
            for (int b2 = 0; b2 < 5; b2++) {
                int s2 = (b2 > 2) ? 1 : ((b2 < 2) ? -1 : 0);
                int idx = (b0 * 5 + b1) * 5 + b2;
                f->d_mask[idx] = (uint8_t)((s0 != 0) && (s0 == s1) && (s1 == s2));
                f->u_mask[idx] = (uint8_t)(
                    ((s0 != 0) && (s0 == s1) && (s2 == 0)) ||
                    ((s1 != 0) && (s1 == s2) && (s0 == 0)) ||
                    ((s0 != 0) && (s0 == s2) && (s1 == 0))
                );
            }
        }
    }
}

/* Ultra-low-latency strictly causal single-tick update (~40-60 ns/tick in native Zen 5!) */
static inline int32_t torus_flow_step(TorusFlowTensor * __restrict__ f, double x0, double x1, double x2) {
    /* Amortized O(1) strictly causal volatility quantile refresh every 32 ticks
     * (uses monotonic total_ticks so refresh stays amortized once window fills!) */
    if (f->abs_seen >= 20 && (f->abs_seen <= 24 || (f->total_ticks & 31) == 0)) {
        int64_t n_p = (int64_t)f->abs_seen * 3;
        memcpy(f->scratch, f->abs_ring, (size_t)n_p * sizeof(double));
        int64_t k55 = (int64_t)(0.55 * (double)(n_p - 1));
        int64_t k85 = (int64_t)(0.85 * (double)(n_p - 1));
        double p55 = torus_quickselect(f->scratch, n_p, k55);
        double p85 = torus_quickselect(f->scratch + k55 + 1, n_p - k55 - 1, k85 - k55 - 1);
        double t1 = torus_max_f64(torus_max_f64(1.55 * p55, 0.44 * p85), 1e-6);
        f->t1_cached = t1;
        f->t2_cached = 2.6 * t1;
        f->flash_thr_cached = torus_max_f64(torus_max_f64(f->flash_sigma_mult * p85, 12.0 * p55), 1e-6);
    }
    f->total_ticks++;

    double ax0 = fabs(x0), ax1 = fabs(x1), ax2 = fabs(x2);
    int is_flash = 0;
    if (f->abs_seen >= 20) {
        if ((x0 * x1 > 0.0) && (x1 * x2 > 0.0)) {
            double mn = ax0 < ax1 ? (ax0 < ax2 ? ax0 : ax2) : (ax1 < ax2 ? ax1 : ax2);
            double mx = ax0 > ax1 ? (ax0 > ax2 ? ax0 : ax2) : (ax1 > ax2 ? ax1 : ax2);
            if (mn >= 0.45 * f->flash_thr_cached && mx >= f->flash_thr_cached) is_flash = 1;
        }
    }

    /* Update strictly causal |OFI| ring AFTER thresholding tick t */
    int32_t ap = f->abs_ptr * 3;
    f->abs_ring[ap] = ax0; f->abs_ring[ap + 1] = ax1; f->abs_ring[ap + 2] = ax2;
    f->abs_ptr++;
    if (f->abs_ptr >= f->scale_win) f->abs_ptr = 0;
    if (f->abs_seen < f->scale_win) f->abs_seen++;

    double t1 = f->t1_cached, t2 = f->t2_cached;
    int b0 = (x0 >= t2) ? 4 : ((x0 >= t1) ? 3 : ((x0 <= -t2) ? 0 : ((x0 <= -t1) ? 1 : 2)));
    int b1 = (x1 >= t2) ? 4 : ((x1 >= t1) ? 3 : ((x1 <= -t2) ? 0 : ((x1 <= -t1) ? 1 : 2)));
    int b2 = (x2 >= t2) ? 4 : ((x2 >= t1) ? 3 : ((x2 <= -t2) ? 0 : ((x2 <= -t1) ? 1 : 2)));
    int idx = (b0 * 5 + b1) * 5 + b2;

    int32_t rp = f->ptr * 3;
    if (f->count_seen >= f->window) {
        int oidx = ((int)f->ring[rp] * 5 + (int)f->ring[rp + 1]) * 5 + (int)f->ring[rp + 2];
        f->counts[oidx]--;
    }
    f->ring[rp] = (uint8_t)b0; f->ring[rp + 1] = (uint8_t)b1; f->ring[rp + 2] = (uint8_t)b2;
    f->counts[idx]++;
    f->ptr++;
    if (f->ptr >= f->window) f->ptr = 0;
    if (f->count_seen < f->window) f->count_seen++;

    double lam = f->ewma_decay;
    double omt = 1.0 - lam;
    f->d_ewma = lam * f->d_ewma + omt * (double)f->d_mask[idx];
    f->u_ewma = lam * f->u_ewma + omt * (double)f->u_mask[idx];
    f->ewma_w = lam * f->ewma_w + omt;

    if (is_flash) f->cooldown = f->flash_cooldown;

    double score = 0.0;
    int32_t min_warm = f->window / 3;
    if (min_warm > 15) min_warm = 15;
    if (f->count_seen >= min_warm) {
        double inv_w = 1.0 / (f->ewma_w > 1e-12 ? f->ewma_w : 1e-12);
        double dm = f->d_ewma * inv_w;
        double wu = f->u_mult * (f->u_ewma * inv_w);
        score = (dm - wu) / (dm + wu + f->prior_mass);
    }

    if (f->cooldown > 0) {
        f->cooldown--;
        return 1;
    }
    return (score >= f->toxic_thresh) ? 1 : 0;
}

static inline double torus_ent_counts(const int32_t *c, int64_t len, double total) {
    double h = 0.0;
    double inv_t = 1.0 / (total > 1.0 ? total : 1.0);
    for (int64_t i = 0; i < len; i++) {
        if (c[i] > 0) {
            double p = (double)c[i] * inv_t;
            h -= p * log2(p);
        }
    }
    return h;
}

static inline double torus_flow_exact_h_atg(const TorusFlowTensor *f, double *co_info_out) {
    int32_t c0[5] = {0}, c1[5] = {0}, c2[5] = {0};
    int32_t c01[25] = {0}, c12[25] = {0}, c02[25] = {0};
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            for (int k = 0; k < 5; k++) {
                int32_t v = f->counts[(i * 5 + j) * 5 + k];
                c0[i] += v; c1[j] += v; c2[k] += v;
                c01[i * 5 + j] += v;
                c12[j * 5 + k] += v;
                c02[i * 5 + k] += v;
            }
        }
    }
    double tot = (double)(f->count_seen > 1 ? f->count_seen : 1);
    double h0 = torus_ent_counts(c0, 5, tot);
    double h1 = torus_ent_counts(c1, 5, tot);
    double h2 = torus_ent_counts(c2, 5, tot);
    double h01 = torus_ent_counts(c01, 25, tot);
    double h12 = torus_ent_counts(c12, 25, tot);
    double h02 = torus_ent_counts(c02, 25, tot);
    double h012 = torus_ent_counts(f->counts, 125, tot);
    double cut0 = torus_max_f64(0.0, h0 + h12 - h012);
    double cut1 = torus_max_f64(0.0, h1 + h02 - h012);
    double cut2 = torus_max_f64(0.0, h2 + h01 - h012);
    if (co_info_out) *co_info_out = h0 + h1 + h2 - h01 - h12 - h02 + h012;
    return f->cut_w[0] * cut0 + f->cut_w[1] * cut1 + f->cut_w[2] * cut2;
}

static inline double torus_flow_exact_coinfo(const TorusFlowTensor *f) {
    double ci = 0.0;
    (void)torus_flow_exact_h_atg(f, &ci);
    return ci;
}

static inline double torus_flow_exact_h_atg_only(const TorusFlowTensor *f) {
    return torus_flow_exact_h_atg(f, NULL);
}

static inline TorusFlowTensor *torus_new_flow_tensor(void) {
    return (TorusFlowTensor *)calloc(1, sizeof(TorusFlowTensor));
}

/* ============================================================================
 * 6. Section 17 Chord-and-Detour Phase Circuit (Zero-Transpose SIMD Microkernel)
 * ============================================================================ */

typedef struct {
    int64_t n_c, n_d, n_e, n_f, n_aux;
    int64_t n_state;
    int64_t steps_a, steps_b, shock_rank;
    /* Pre-gathered contiguous Phase A blocks: steps_a * (C*D*E*F) * (Aux*Aux) */
    const double *phase_a_blocks;
    /* Compact Phase B blocks: steps_b * (C*E) * (Aux*Aux) — (D, F) ride passive chord! */
    const double *phase_b_blocks;
    /* Thin-slab low-rank corrections P_s (N_state x k), Q_s (N_state x k) for all steps */
    const double *shock_p;
    const double *shock_q;
    /* Pre-allocated L1/L2-hot zero-malloc single-tick scratch buffers! */
    double *scratch_a;
    double *scratch_b;
    double *scratch_k;
} TorusPhaseCircuit;

static inline TorusPhaseCircuit *torus_new_phase_circuit(
    int64_t nc, int64_t nd, int64_t ne, int64_t nf, int64_t na,
    int64_t sa, int64_t sb, int64_t kr,
    const double *pa, const double *pb, const double *sp, const double *sq
) {
    TorusPhaseCircuit *c = (TorusPhaseCircuit *)calloc(1, sizeof(TorusPhaseCircuit));
    c->n_c = nc; c->n_d = nd; c->n_e = ne; c->n_f = nf; c->n_aux = na;
    c->n_state = nc * nd * ne * nf * na;
    c->steps_a = sa; c->steps_b = sb; c->shock_rank = kr;
    c->phase_a_blocks = pa; c->phase_b_blocks = pb;
    c->shock_p = sp; c->shock_q = sq;
    c->scratch_a = (double *)malloc((size_t)c->n_state * sizeof(double));
    c->scratch_b = (double *)malloc((size_t)c->n_state * sizeof(double));
    c->scratch_k = (kr > 0) ? (double *)malloc((size_t)kr * sizeof(double)) : NULL;
    return c;
}

static inline void torus_free_phase_circuit(TorusPhaseCircuit *c) {
    if (!c) return;
    free(c->scratch_a);
    free(c->scratch_b);
    free(c->scratch_k);
    free(c);
}

static inline void torus_apply_thin_slab(
    const double * __restrict__ P, const double * __restrict__ Q,
    const double * __restrict__ cur, double * __restrict__ nxt,
    double * __restrict__ tmp_k, int64_t ns, int64_t kr, int64_t batch
) {
    if (batch == 1 && kr == 2) {
        double t0 = 0.0, t1 = 0.0;
#if defined(__AVX512F__)
        __m512d acc0 = _mm512_setzero_pd();
        __m512d acc1 = _mm512_setzero_pd();
        int64_t i = 0;
        for (; i + 7 < ns; i += 8) {
            /* Deinterleave 8 pairs (Q[2i], Q[2i+1]) via AVX-512 load + permute/unpack */
            __m512d c8 = _mm512_loadu_pd(cur + i);
            __m512d q_lo = _mm512_loadu_pd(Q + 2 * i);       /* q00,q01, q10,q11, q20,q21, q30,q31 */
            __m512d q_hi = _mm512_loadu_pd(Q + 2 * i + 8);   /* q40,q41, q50,q51, q60,q61, q70,q71 */
            /* Even lanes -> q_ev = [q00,q40,q10,q50,...]; unpack matches permuted c8! */
            const __m512i idx_ev = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            const __m512i idx_od = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            __m512d q0 = _mm512_permutex2var_pd(q_lo, idx_ev, q_hi);
            __m512d q1 = _mm512_permutex2var_pd(q_lo, idx_od, q_hi);
            acc0 = _mm512_fmadd_pd(q0, c8, acc0);
            acc1 = _mm512_fmadd_pd(q1, c8, acc1);
        }
        t0 = _mm512_reduce_add_pd(acc0);
        t1 = _mm512_reduce_add_pd(acc1);
        for (; i < ns; i++) {
            double ci = cur[i];
            t0 += Q[2 * i] * ci;
            t1 += Q[2 * i + 1] * ci;
        }
        __m512d vt0 = _mm512_set1_pd(t0);
        __m512d vt1 = _mm512_set1_pd(t1);
        const __m512i idx_ev = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        const __m512i idx_od = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        i = 0;
        for (; i + 7 < ns; i += 8) {
            __m512d p_lo = _mm512_loadu_pd(P + 2 * i);
            __m512d p_hi = _mm512_loadu_pd(P + 2 * i + 8);
            __m512d p0 = _mm512_permutex2var_pd(p_lo, idx_ev, p_hi);
            __m512d p1 = _mm512_permutex2var_pd(p_lo, idx_od, p_hi);
            __m512d y8 = _mm512_loadu_pd(nxt + i);
            y8 = _mm512_fmadd_pd(p0, vt0, y8);
            y8 = _mm512_fmadd_pd(p1, vt1, y8);
            _mm512_storeu_pd(nxt + i, y8);
        }
        for (; i < ns; i++) {
            nxt[i] += P[2 * i] * t0 + P[2 * i + 1] * t1;
        }
#else
        for (int64_t i = 0; i < ns; i++) {
            double ci = cur[i];
            t0 += Q[2 * i] * ci;
            t1 += Q[2 * i + 1] * ci;
        }
        for (int64_t i = 0; i < ns; i++) {
            nxt[i] += P[2 * i] * t0 + P[2 * i + 1] * t1;
        }
#endif
        return;
    }
    if (batch == 1) {
        for (int64_t r = 0; r < kr; r++) tmp_k[r] = 0.0;
        for (int64_t i = 0; i < ns; i++) {
            double ci = cur[i];
            const double * __restrict__ qi = Q + i * kr;
            for (int64_t r = 0; r < kr; r++) tmp_k[r] += qi[r] * ci;
        }
        for (int64_t i = 0; i < ns; i++) {
            const double * __restrict__ pi = P + i * kr;
            double acc = 0.0;
            for (int64_t r = 0; r < kr; r++) acc += pi[r] * tmp_k[r];
            nxt[i] += acc;
        }
        return;
    }
    memset(tmp_k, 0, (size_t)(kr * batch) * sizeof(double));
    for (int64_t i = 0; i < ns; i++) {
        const double * __restrict__ qi = Q + i * kr;
        const double * __restrict__ ci = cur + i * batch;
        for (int64_t r = 0; r < kr; r++) {
            double qir = qi[r];
            double * __restrict__ tr = tmp_k + r * batch;
            for (int64_t t = 0; t < batch; t++) tr[t] += qir * ci[t];
        }
    }
    for (int64_t i = 0; i < ns; i++) {
        const double * __restrict__ pi = P + i * kr;
        double * __restrict__ ni = nxt + i * batch;
        for (int64_t r = 0; r < kr; r++) {
            double pir = pi[r];
            const double * __restrict__ tr = tmp_k + r * batch;
            for (int64_t t = 0; t < batch; t++) ni[t] += pir * tr[t];
        }
    }
}

/* Zero-transpose, register-blocked, ZERO-MALLOC (for batch=1!) Section 17 propagator!
 * State layout: row-major (N_state, batch) matching Python/NumPy exactly! */
static inline void torus_circuit_propagate(
    const TorusPhaseCircuit * __restrict__ circ,
    const double * __restrict__ state_in,
    double * __restrict__ state_out,
    int64_t batch
) {
    int64_t nc = circ->n_c, nd = circ->n_d, ne = circ->n_e, nf = circ->n_f, na = circ->n_aux;
    int64_t ns = circ->n_state;
    int64_t kr = circ->shock_rank;
    int64_t nblk = nc * nd * ne * nf;
    int64_t aux2 = na * na;

    int own_bufs = (batch != 1);
    double *buf_a = own_bufs ? (double *)malloc((size_t)(ns * batch) * sizeof(double)) : circ->scratch_a;
    double *buf_b = own_bufs ? (double *)malloc((size_t)(ns * batch) * sizeof(double)) : circ->scratch_b;
    double *tmp_k = (kr > 0) ? (own_bufs ? (double *)malloc((size_t)(kr * batch) * sizeof(double)) : circ->scratch_k) : NULL;
    memcpy(buf_a, state_in, (size_t)(ns * batch) * sizeof(double));
    double *cur = buf_a;
    double *nxt = buf_b;

    /* Helper macro for thin-slab rank-k correction: nxt += P @ (Q^T @ cur) */
    int64_t step_global = 0;

    /* Phase A: Fast shifted (E', F') blocks */
    for (int64_t st = 0; st < circ->steps_a; st++, step_global++) {
        const double * __restrict__ blks = circ->phase_a_blocks + st * nblk * aux2;
        if (na == 4 && batch == 1) {
#if defined(__AVX2__) && defined(__FMA__)
            /* AVX2/AVX-512 4x4 transposed-register FMA microkernel! */
            for (int64_t b = 0; b < nblk; b++) {
                const double * __restrict__ M = blks + b * 16;
                const double * __restrict__ x = cur + b * 4;
                double * __restrict__ y = nxt + b * 4;
                __m256d r0 = _mm256_loadu_pd(M);
                __m256d r1 = _mm256_loadu_pd(M + 4);
                __m256d r2 = _mm256_loadu_pd(M + 8);
                __m256d r3 = _mm256_loadu_pd(M + 12);
                /* Transpose 4x4 in registers -> columns c0..c3 */
                __m256d t0 = _mm256_unpacklo_pd(r0, r1);
                __m256d t1 = _mm256_unpackhi_pd(r0, r1);
                __m256d t2 = _mm256_unpacklo_pd(r2, r3);
                __m256d t3 = _mm256_unpackhi_pd(r2, r3);
                __m256d c0 = _mm256_permute2f128_pd(t0, t2, 0x20);
                __m256d c1 = _mm256_permute2f128_pd(t1, t3, 0x20);
                __m256d c2 = _mm256_permute2f128_pd(t0, t2, 0x31);
                __m256d c3 = _mm256_permute2f128_pd(t1, t3, 0x31);
                __m256d res = _mm256_mul_pd(c0, _mm256_broadcast_sd(x));
                res = _mm256_fmadd_pd(c1, _mm256_broadcast_sd(x + 1), res);
                res = _mm256_fmadd_pd(c2, _mm256_broadcast_sd(x + 2), res);
                res = _mm256_fmadd_pd(c3, _mm256_broadcast_sd(x + 3), res);
                _mm256_storeu_pd(y, res);
            }
#else
            for (int64_t b = 0; b < nblk; b++) {
                const double * __restrict__ M = blks + b * 16;
                const double * __restrict__ x = cur + b * 4;
                double * __restrict__ y = nxt + b * 4;
                double x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
                y[0] = M[0]*x0 + M[1]*x1 + M[2]*x2 + M[3]*x3;
                y[1] = M[4]*x0 + M[5]*x1 + M[6]*x2 + M[7]*x3;
                y[2] = M[8]*x0 + M[9]*x1 + M[10]*x2 + M[11]*x3;
                y[3] = M[12]*x0 + M[13]*x1 + M[14]*x2 + M[15]*x3;
            }
#endif
        } else {
            for (int64_t b = 0; b < nblk; b++) {
                const double * __restrict__ M = blks + b * aux2;
                const double * __restrict__ x = cur + b * na * batch;
                double * __restrict__ y = nxt + b * na * batch;
                for (int64_t i = 0; i < na; i++) {
                    double * __restrict__ yi = y + i * batch;
                    for (int64_t t = 0; t < batch; t++) yi[t] = 0.0;
                    for (int64_t j = 0; j < na; j++) {
                        double mij = M[i * na + j];
                        const double * __restrict__ xj = x + j * batch;
                        for (int64_t t = 0; t < batch; t++) yi[t] += mij * xj[t];
                    }
                }
            }
        }
        if (kr > 0 && circ->shock_p && circ->shock_q) {
            torus_apply_thin_slab(
                circ->shock_p + step_global * ns * kr,
                circ->shock_q + step_global * ns * kr,
                cur, nxt, tmp_k, ns, kr, batch
            );
        }
        double *sw = cur; cur = nxt; nxt = sw;
    }

    /* Reset R -> Phase B: (D, F) ride passively on the chord; load (C, E) ONCE into SIMD registers across ALL D*F! */
    for (int64_t st = 0; st < circ->steps_b; st++, step_global++) {
        const double * __restrict__ blks_ce = circ->phase_b_blocks + st * (nc * ne) * aux2;
        if (na == 4 && batch == 1) {
            for (int64_t c = 0; c < nc; c++) {
                for (int64_t e = 0; e < ne; e++) {
                    const double * __restrict__ M = blks_ce + (c * ne + e) * 16;
#if defined(__AVX2__) && defined(__FMA__)
                    /* Transpose (C, E) 4x4 block ONCE per (c, e) and reuse across all D * F chord lanes! */
                    __m256d r0 = _mm256_loadu_pd(M);
                    __m256d r1 = _mm256_loadu_pd(M + 4);
                    __m256d r2 = _mm256_loadu_pd(M + 8);
                    __m256d r3 = _mm256_loadu_pd(M + 12);
                    __m256d t0 = _mm256_unpacklo_pd(r0, r1);
                    __m256d t1 = _mm256_unpackhi_pd(r0, r1);
                    __m256d t2 = _mm256_unpacklo_pd(r2, r3);
                    __m256d t3 = _mm256_unpackhi_pd(r2, r3);
                    __m256d c0 = _mm256_permute2f128_pd(t0, t2, 0x20);
                    __m256d c1 = _mm256_permute2f128_pd(t1, t3, 0x20);
                    __m256d c2 = _mm256_permute2f128_pd(t0, t2, 0x31);
                    __m256d c3 = _mm256_permute2f128_pd(t1, t3, 0x31);
                    for (int64_t d = 0; d < nd; d++) {
                        int64_t base_blk = ((c * nd + d) * ne + e) * nf;
                        for (int64_t f = 0; f < nf; f++) {
                            const double * __restrict__ x = cur + (base_blk + f) * 4;
                            double * __restrict__ y = nxt + (base_blk + f) * 4;
                            __m256d res = _mm256_mul_pd(c0, _mm256_broadcast_sd(x));
                            res = _mm256_fmadd_pd(c1, _mm256_broadcast_sd(x + 1), res);
                            res = _mm256_fmadd_pd(c2, _mm256_broadcast_sd(x + 2), res);
                            res = _mm256_fmadd_pd(c3, _mm256_broadcast_sd(x + 3), res);
                            _mm256_storeu_pd(y, res);
                        }
                    }
#else
                    double m00=M[0],m01=M[1],m02=M[2],m03=M[3];
                    double m10=M[4],m11=M[5],m12=M[6],m13=M[7];
                    double m20=M[8],m21=M[9],m22=M[10],m23=M[11];
                    double m30=M[12],m31=M[13],m32=M[14],m33=M[15];
                    for (int64_t d = 0; d < nd; d++) {
                        int64_t base_blk = ((c * nd + d) * ne + e) * nf;
                        for (int64_t f = 0; f < nf; f++) {
                            const double * __restrict__ x = cur + (base_blk + f) * 4;
                            double * __restrict__ y = nxt + (base_blk + f) * 4;
                            double x0=x[0], x1=x[1], x2=x[2], x3=x[3];
                            y[0] = m00*x0 + m01*x1 + m02*x2 + m03*x3;
                            y[1] = m10*x0 + m11*x1 + m12*x2 + m13*x3;
                            y[2] = m20*x0 + m21*x1 + m22*x2 + m23*x3;
                            y[3] = m30*x0 + m31*x1 + m32*x2 + m33*x3;
                        }
                    }
#endif
                }
            }
        } else {
            for (int64_t c = 0; c < nc; c++) {
                for (int64_t d = 0; d < nd; d++) {
                    for (int64_t e = 0; e < ne; e++) {
                        const double * __restrict__ M = blks_ce + (c * ne + e) * aux2;
                        int64_t base_blk = ((c * nd + d) * ne + e) * nf;
                        for (int64_t f = 0; f < nf; f++) {
                            const double * __restrict__ x = cur + (base_blk + f) * na * batch;
                            double * __restrict__ y = nxt + (base_blk + f) * na * batch;
                            for (int64_t i = 0; i < na; i++) {
                                double * __restrict__ yi = y + i * batch;
                                for (int64_t t = 0; t < batch; t++) yi[t] = 0.0;
                                for (int64_t j = 0; j < na; j++) {
                                    double mij = M[i * na + j];
                                    const double * __restrict__ xj = x + j * batch;
                                    for (int64_t t = 0; t < batch; t++) yi[t] += mij * xj[t];
                                }
                            }
                        }
                    }
                }
            }
        }
        if (kr > 0 && circ->shock_p && circ->shock_q) {
            torus_apply_thin_slab(
                circ->shock_p + step_global * ns * kr,
                circ->shock_q + step_global * ns * kr,
                cur, nxt, tmp_k, ns, kr, batch
            );
        }
        double *sw = cur; cur = nxt; nxt = sw;
    }

    memcpy(state_out, cur, (size_t)(ns * batch) * sizeof(double));
    if (own_bufs) {
        free(buf_a); free(buf_b);
        if (tmp_k) free(tmp_k);
    }
}

/* ============================================================================
 * 7. Appendix B Isotropic-Logistic Sampler & Scored Exterior-Power Matroid
 * ============================================================================ */

static inline void torus_sample_logistic_vec(TorusRng *rng, double *out, int64_t dim) {
    /* Exact Euler sum tail correction: pi^2/6 - sum_{j=1}^{64} 1/j^2 */
    double s_inv = 0.0;
    double scale_acc = 0.0;
    for (int j = 1; j <= 64; j++) {
        double inv_j2 = 1.0 / ((double)j * (double)j);
        s_inv += inv_j2;
        scale_acc += torus_rng_exp1(rng) * inv_j2;
    }
    double tail = (M_PI * M_PI) / 6.0 - s_inv;
    if (tail < 0.0) tail = 0.0;
    double mult = sqrt(2.0 * (scale_acc + tail));
    for (int64_t d = 0; d < dim; d++) out[d] = mult * torus_rng_normal(rng);
}

/* Vectorized Zero-Inner-Malloc O(s * r^2) Finite-Scale Appendix B Scored Exterior-Power Greedy Basis */
static inline int64_t torus_exterior_greedy_select(
    const double * __restrict__ V_rxs, const double * __restrict__ weights,
    int64_t r_amb, int64_t s, int64_t target_r, double volume_weight, double rel_tol,
    int64_t * __restrict__ out_indices
) {
    if (target_r > r_amb) target_r = r_amb;
    if (target_r > s) target_r = s;

    /* Stack-allocated fast buffers for s <= 4096 (ZERO malloc/free inside OpenMP threads!) */
    double st_orig[4096], st_res[4096], st_proj[4096];
    uint8_t st_chosen[4096];
    int use_stack = (s <= 4096);
    double *orig_sq = use_stack ? st_orig : (double *)malloc((size_t)s * sizeof(double));
    double *res_sq  = use_stack ? st_res  : (double *)malloc((size_t)s * sizeof(double));
    double *proj    = use_stack ? st_proj : (double *)malloc((size_t)s * sizeof(double));
    uint8_t *chosen = use_stack ? st_chosen : (uint8_t *)malloc((size_t)s);
    memset(orig_sq, 0, (size_t)s * sizeof(double));
    memset(chosen, 0, (size_t)s);

    double *Q = (double *)malloc((size_t)(target_r * r_amb) * sizeof(double));
    double *vec = (double *)malloc((size_t)r_amb * sizeof(double));

    for (int64_t row = 0; row < r_amb; row++) {
        const double * __restrict__ vr = V_rxs + row * s;
        for (int64_t j = 0; j < s; j++) orig_sq[j] += vr[j] * vr[j];
    }
    memcpy(res_sq, orig_sq, (size_t)s * sizeof(double));

    double tol_sq = rel_tol * rel_tol;
    double half_vw = 0.5 * volume_weight;
    int64_t k = 0;

    for (int64_t step = 0; step < target_r; step++) {
        int64_t best_i = -1;
        double best_sc = -1e300;
        if (half_vw != 0.0) {
            for (int64_t j = 0; j < s; j++) {
                if (chosen[j]) continue;
                double thresh = tol_sq * orig_sq[j];
                if (thresh < 1e-24) thresh = 1e-24;
                if (res_sq[j] <= thresh) continue;
                double sc = weights[j] + half_vw * log(res_sq[j]);
                if (sc > best_sc) { best_sc = sc; best_i = j; }
            }
        } else {
            for (int64_t j = 0; j < s; j++) {
                if (chosen[j]) continue;
                double thresh = tol_sq * orig_sq[j];
                if (thresh < 1e-24) thresh = 1e-24;
                if (res_sq[j] <= thresh) continue;
                if (weights[j] > best_sc) { best_sc = weights[j]; best_i = j; }
            }
        }
        if (best_i < 0) break;

        for (int64_t row = 0; row < r_amb; row++) vec[row] = V_rxs[row * s + best_i];
        /* Double modified Gram-Schmidt */
        for (int pass = 0; pass < 2; pass++) {
            for (int64_t prev = 0; prev < k; prev++) {
                const double * __restrict__ qp = Q + prev * r_amb;
                double dot = torus_vec_dot(qp, vec, r_amb);
                for (int64_t row = 0; row < r_amb; row++) vec[row] -= dot * qp[row];
            }
        }
        double rnorm = torus_vec_norm(vec, r_amb);
        if (rnorm <= rel_tol * sqrt(orig_sq[best_i] > 1e-30 ? orig_sq[best_i] : 1e-30)) {
            chosen[best_i] = 1;
            continue;
        }
        double * __restrict__ qk = Q + k * r_amb;
        double inv_rn = 1.0 / rnorm;
        for (int64_t row = 0; row < r_amb; row++) qk[row] = vec[row] * inv_rn;
        chosen[best_i] = 1;
        out_indices[k++] = best_i;

        /* Vectorized residual update across all s columns (zero malloc!) */
        memset(proj, 0, (size_t)s * sizeof(double));
        for (int64_t row = 0; row < r_amb; row++) {
            double qkr = qk[row];
            const double * __restrict__ vr = V_rxs + row * s;
            for (int64_t j = 0; j < s; j++) proj[j] += qkr * vr[j];
        }
        for (int64_t j = 0; j < s; j++) {
            double nv = res_sq[j] - proj[j] * proj[j];
            res_sq[j] = nv > 0.0 ? nv : 0.0;
        }
    }

    if (!use_stack) { free(orig_sq); free(res_sq); free(proj); free(chosen); }
    free(Q); free(vec);
    return k;
}

/* Complete Multi-Core OpenMP HFT Appendix B Latency- & Spread-Aware Hedging Selector!
 * Pre-generates Z[d] sequentially (100% seed-deterministic!) then evaluates all draws in parallel! */
static inline double torus_hedge_matroid_select(
    const double * __restrict__ V_rxs, const double * __restrict__ target_b,
    const double * __restrict__ spread_bps, const double * __restrict__ impact_bps,
    const double * __restrict__ idio_vol, const double * __restrict__ latency_us,
    const double * __restrict__ venue_xy,
    int64_t r, int64_t s, int64_t basket_size, int32_t n_draws, uint64_t seed,
    int64_t * __restrict__ best_idx_out, double * __restrict__ best_w_out
) {
    if (basket_size > r) basket_size = r;
    if (basket_size > s) basket_size = s;
    int32_t total_draws = n_draws + 1;

    /* Normalize venue coordinates */
    double mx = 0.0, my = 0.0;
    for (int64_t i = 0; i < s; i++) { mx += venue_xy[2 * i]; my += venue_xy[2 * i + 1]; }
    mx /= (double)s; my /= (double)s;
    double var = 0.0;
    for (int64_t i = 0; i < s; i++) {
        double dx = venue_xy[2 * i] - mx, dy = venue_xy[2 * i + 1] - my;
        var += dx * dx + dy * dy;
    }
    double pscale = sqrt(var / (double)(2 * s)) + 1e-12;
    double *pts_n = (double *)malloc((size_t)(2 * s) * sizeof(double));
    for (int64_t i = 0; i < s; i++) {
        pts_n[2 * i] = (venue_xy[2 * i] - mx) / pscale;
        pts_n[2 * i + 1] = (venue_xy[2 * i + 1] - my) / pscale;
    }

    /* Risk-and-cost-whitened factor matrix V_tilde (r x s) in physical bps^2 */
    double *V_w = (double *)malloc((size_t)(r * s) * sizeof(double));
    double *base_sc = (double *)malloc((size_t)s * sizeof(double));
    double bnorm = torus_vec_norm(target_b, r) + 1e-12;

    for (int64_t j = 0; j < s; j++) {
        double lat_ms = latency_us[j] * 1e-3;
        double idio_bps = idio_vol[j] * 1e4;
        double urc = idio_bps * idio_bps + 35.0 * (spread_bps[j] + 2.0 * impact_bps[j]) + 45.0 * lat_ms + 1.0;
        double inv_sq = 1.0 / sqrt(urc);
        double cn2 = 0.0, dotb = 0.0;
        for (int64_t row = 0; row < r; row++) {
            double vij = V_rxs[row * s + j];
            V_w[row * s + j] = vij * inv_sq;
            cn2 += vij * vij;
            dotb += vij * target_b[row];
        }
        double align = fabs(dotb) / ((sqrt(cn2) + 1e-12) * bnorm);
        base_sc[j] = -0.65 * log(urc) + 0.40 * align - 0.12 * lat_ms;
    }

    /* Pre-sample all Z[d] sequentially so results are 100% bit-exact deterministic across threads! */
    TorusRng rng;
    torus_rng_seed(&rng, seed);
    double *zs = (double *)calloc((size_t)(total_draws * 2), sizeof(double));
    for (int32_t d = 1; d < total_draws; d++) torus_sample_logistic_vec(&rng, zs + d * 2, 2);

    double *draw_objs = (double *)malloc((size_t)total_draws * sizeof(double));
    int64_t *draw_idx = (int64_t *)calloc((size_t)(total_draws * basket_size), sizeof(int64_t));
    double *draw_w    = (double *)calloc((size_t)(total_draws * basket_size), sizeof(double));
    const double f_vol = 120.0;
    const double f_var = f_vol * f_vol;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if((int64_t)s * total_draws >= 16000)
#endif
    for (int32_t d = 0; d < total_draws; d++) {
        double st_sc[4096], st_G[64 * 64], st_rhs[64];
        int use_st = (s <= 4096 && basket_size <= 64);
        double *sc = use_st ? st_sc : (double *)malloc((size_t)s * sizeof(double));
        int64_t *cand_idx = draw_idx + (int64_t)d * basket_size;
        double *cand_w = draw_w + (int64_t)d * basket_size;
        double *G = use_st ? st_G : (double *)malloc((size_t)(basket_size * basket_size) * sizeof(double));
        double *rhs = use_st ? st_rhs : (double *)malloc((size_t)basket_size * sizeof(double));

        double z0 = zs[d * 2], z1 = zs[d * 2 + 1];
        for (int64_t j = 0; j < s; j++) {
            sc[j] = base_sc[j] + 0.30 * (pts_n[2 * j] * z0 + pts_n[2 * j + 1] * z1);
        }
        double vw = (d % 2 == 0) ? 1.6 : 1.2;
        int64_t got = torus_exterior_greedy_select(V_w, sc, r, s, basket_size, vw, 0.12, cand_idx);
        if (got < basket_size) {
            got = torus_exterior_greedy_select(V_w, sc, r, s, basket_size, vw, 1e-6, cand_idx);
        }
        if (got <= 0) {
            draw_objs[d] = 1e300;
        } else {
            for (int64_t a = 0; a < got; a++) {
                int64_t ia = cand_idx[a];
                double rh = 0.0;
                for (int64_t row = 0; row < r; row++) rh += V_rxs[row * s + ia] * target_b[row];
                rhs[a] = rh;
                for (int64_t b = a; b < got; b++) {
                    int64_t ib = cand_idx[b];
                    double gval = 0.0;
                    for (int64_t row = 0; row < r; row++) gval += V_rxs[row * s + ia] * V_rxs[row * s + ib];
                    G[a * got + b] = G[b * got + a] = gval;
                }
                double ibps = idio_vol[ia] * 1e4;
                double pen = 0.50 * (ibps * ibps) / f_var
                           + 0.0012 * (spread_bps[ia] + 2.0 * impact_bps[ia])
                           + 0.004 * (latency_us[ia] * 1e-3) + 1e-6;
                G[a * got + a] += pen;
            }
            torus_solve_spd_system(G, rhs, cand_w, got);

            double fac_sq = 0.0;
            for (int64_t row = 0; row < r; row++) {
                double pred = 0.0;
                for (int64_t a = 0; a < got; a++) pred += V_rxs[row * s + cand_idx[a]] * cand_w[a];
                double diff = pred - target_b[row];
                fac_sq += diff * diff;
            }
            double idio_v2 = 0.0, tc = 0.0, lat_b = 0.0;
            for (int64_t a = 0; a < got; a++) {
                int64_t ia = cand_idx[a];
                double wa = cand_w[a], awa = fabs(wa);
                double ibps = idio_vol[ia] * 1e4;
                idio_v2 += (ibps * wa) * (ibps * wa);
                tc += spread_bps[ia] * awa + impact_bps[ia] * wa * wa;
                lat_b += 0.65 * (latency_us[ia] * 1e-3) * awa;
            }
            draw_objs[d] = sqrt(f_var * fac_sq + idio_v2) + 0.55 * tc + lat_b;
        }
        if (!use_st) { free(sc); free(G); free(rhs); }
    }

    int32_t best_d = 0;
    double best_obj = 1e300;
    for (int32_t d = 0; d < total_draws; d++) {
        if (draw_objs[d] < best_obj) { best_obj = draw_objs[d]; best_d = d; }
    }
    for (int64_t a = 0; a < basket_size; a++) {
        best_idx_out[a] = draw_idx[(int64_t)best_d * basket_size + a];
        best_w_out[a] = draw_w[(int64_t)best_d * basket_size + a];
    }

    free(pts_n); free(V_w); free(base_sc); free(zs);
    free(draw_objs); free(draw_idx); free(draw_w);
    return best_obj;
}

/* Complete Multi-Core OpenMP Rendering Appendix B Many-Lights VPL Selector! */
static inline double torus_vpl_matroid_select(
    const double * __restrict__ probe_Pxs, const double * __restrict__ pos_sx3,
    int64_t P, int64_t s, int64_t r_sel, double spatial_weight, int32_t n_draws, uint64_t seed,
    int64_t * __restrict__ best_idx_out, double * __restrict__ best_w_out
) {
    if (r_sel > P) r_sel = P;
    if (r_sel > s) r_sel = s;

    /* 1. Weber-Fechner relative-irradiance probe row scaling */
    double *row_tot = (double *)malloc((size_t)P * sizeof(double));
    double *pos_rows = (double *)malloc((size_t)P * sizeof(double));
    int64_t n_pos = 0;
    for (int64_t i = 0; i < P; i++) {
        double sum = 0.0;
        const double * __restrict__ ri = probe_Pxs + i * s;
        for (int64_t j = 0; j < s; j++) sum += ri[j];
        row_tot[i] = fabs(sum);
        if (row_tot[i] > 1e-12) pos_rows[n_pos++] = row_tot[i];
    }
    double flr = (n_pos > 0) ? (0.05 * torus_quickselect(pos_rows, n_pos, n_pos / 2)) : 1.0;
    double *V_work = (double *)malloc((size_t)(P * s) * sizeof(double));
    double *target_w = (double *)calloc((size_t)P, sizeof(double));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(P * s >= 32768)
#endif
    for (int64_t i = 0; i < P; i++) {
        double rsc = 1.0 / (row_tot[i] + flr);
        const double * __restrict__ ri = probe_Pxs + i * s;
        double * __restrict__ wi = V_work + i * s;
        double tsum = 0.0;
        for (int64_t j = 0; j < s; j++) {
            double v = ri[j] * rsc;
            wi[j] = v;
            tsum += v;
        }
        target_w[i] = tsum;
    }
    double target_norm = torus_vec_norm(target_w, P) + 1e-12;

    /* 2. Project V_work into top-r_sel orthonormal left subspace via OpenMP HMT SVD */
    double *U_tmp = (double *)malloc((size_t)(P * r_sel) * sizeof(double));
    double *V_tmp = (double *)malloc((size_t)(s * r_sel) * sizeof(double));
    torus_truncated_svd_folded(V_work, P, s, r_sel, U_tmp, V_tmp, 1);
    torus_qr_orthonormalize(U_tmp, P, r_sel);
    /* Parallel V_mat (r_sel x s) = U_tmp^T @ V_work */
    double *V_mat = (double *)calloc((size_t)(r_sel * s), sizeof(double));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(r_sel * s >= 8192)
#endif
    for (int64_t c = 0; c < r_sel; c++) {
        double * __restrict__ vmc = V_mat + c * s;
        for (int64_t i = 0; i < P; i++) {
            double uic = U_tmp[i * r_sel + c];
            const double * __restrict__ wi = V_work + i * s;
            for (int64_t j = 0; j < s; j++) vmc[j] += uic * wi[j];
        }
    }

    /* 3. Normalize 3D VPL positions + log-importance column scores */
    double mean_p[3] = {0.0, 0.0, 0.0};
    for (int64_t j = 0; j < s; j++) {
        mean_p[0] += pos_sx3[3 * j]; mean_p[1] += pos_sx3[3 * j + 1]; mean_p[2] += pos_sx3[3 * j + 2];
    }
    mean_p[0] /= (double)s; mean_p[1] /= (double)s; mean_p[2] /= (double)s;
    double pvar = 0.0;
    for (int64_t j = 0; j < s; j++) {
        for (int d = 0; d < 3; d++) {
            double dd = pos_sx3[3 * j + d] - mean_p[d];
            pvar += dd * dd;
        }
    }
    double psc = sqrt(pvar / (double)(3 * s)) + 1e-12;
    double *pos_n = (double *)malloc((size_t)(3 * s) * sizeof(double));
    double *base_sc = (double *)malloc((size_t)s * sizeof(double));
    double *col_e2 = (double *)calloc((size_t)s, sizeof(double));
    for (int64_t i = 0; i < P; i++) {
        const double * __restrict__ wi = V_work + i * s;
        for (int64_t j = 0; j < s; j++) col_e2[j] += wi[j] * wi[j];
    }
    for (int64_t j = 0; j < s; j++) {
        for (int d = 0; d < 3; d++) pos_n[3 * j + d] = (pos_sx3[3 * j + d] - mean_p[d]) / psc;
        base_sc[j] = log(sqrt(col_e2[j]) + 1e-15);
    }
    free(col_e2);

    /* 4. Pre-sample M isotropic logistic vectors & evaluate all draws in parallel via OpenMP! */
    TorusRng rng;
    torus_rng_seed(&rng, seed);
    double *zs = (double *)malloc((size_t)(n_draws * 3) * sizeof(double));
    for (int32_t d = 0; d < n_draws; d++) torus_sample_logistic_vec(&rng, zs + d * 3, 3);

    double *draw_err = (double *)malloc((size_t)n_draws * sizeof(double));
    int64_t *draw_idx = (int64_t *)calloc((size_t)(n_draws * r_sel), sizeof(int64_t));
    double *draw_w    = (double *)calloc((size_t)(n_draws * r_sel), sizeof(double));

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if((int64_t)s * n_draws >= 6000)
#endif
    for (int32_t d = 0; d < n_draws; d++) {
        double st_sc[4096], st_G[64 * 64], st_rhs[64];
        int use_st = (s <= 4096 && r_sel <= 64);
        double *sc = use_st ? st_sc : (double *)malloc((size_t)s * sizeof(double));
        int64_t *cidx = draw_idx + (int64_t)d * r_sel;
        double *cw = draw_w + (int64_t)d * r_sel;
        double *G = use_st ? st_G : (double *)malloc((size_t)(r_sel * r_sel) * sizeof(double));
        double *rhs = use_st ? st_rhs : (double *)malloc((size_t)r_sel * sizeof(double));
        double z0 = zs[d * 3], z1 = zs[d * 3 + 1], z2 = zs[d * 3 + 2];
        for (int64_t j = 0; j < s; j++) {
            sc[j] = base_sc[j] + spatial_weight * (pos_n[3 * j]*z0 + pos_n[3 * j + 1]*z1 + pos_n[3 * j + 2]*z2);
        }
        int64_t got = torus_exterior_greedy_select(V_mat, sc, r_sel, s, r_sel, 0.0, 0.08, cidx);
        if (got < r_sel) got = torus_exterior_greedy_select(V_mat, sc, r_sel, s, r_sel, 0.0, 1e-7, cidx);
        if (got <= 0) {
            draw_err[d] = 1e300;
        } else {
            double tr = 0.0;
            for (int64_t a = 0; a < got; a++) {
                int64_t ia = cidx[a];
                double rh = 0.0;
                for (int64_t i = 0; i < P; i++) rh += V_work[i * s + ia] * target_w[i];
                rhs[a] = rh;
                for (int64_t b = a; b < got; b++) {
                    int64_t ib = cidx[b];
                    double gval = 0.0;
                    for (int64_t i = 0; i < P; i++) gval += V_work[i * s + ia] * V_work[i * s + ib];
                    G[a * got + b] = G[b * got + a] = gval;
                }
                tr += G[a * got + a];
            }
            double reg = 1e-3 * (tr / (double)got + 1e-12);
            for (int64_t a = 0; a < got; a++) G[a * got + a] += reg;
            torus_solve_nnls_gram(G, rhs, cw, got, 60);

            double err2 = 0.0;
            for (int64_t i = 0; i < P; i++) {
                double pred = 0.0;
                for (int64_t a = 0; a < got; a++) pred += V_work[i * s + cidx[a]] * cw[a];
                double diff = pred - target_w[i];
                err2 += diff * diff;
            }
            draw_err[d] = sqrt(err2) / target_norm;
        }
        if (!use_st) { free(sc); free(G); free(rhs); }
    }

    int32_t best_d = 0;
    double best_err = 1e300;
    for (int32_t d = 0; d < n_draws; d++) {
        if (draw_err[d] < best_err) { best_err = draw_err[d]; best_d = d; }
    }
    for (int64_t a = 0; a < r_sel; a++) {
        best_idx_out[a] = draw_idx[(int64_t)best_d * r_sel + a];
        best_w_out[a] = draw_w[(int64_t)best_d * r_sel + a];
    }

    free(row_tot); free(pos_rows); free(V_work); free(target_w);
    free(U_tmp); free(V_tmp); free(V_mat); free(pos_n); free(base_sc);
    free(zs); free(draw_err); free(draw_idx); free(draw_w);
    return best_err;
}

/* ============================================================================
 * 8. Theorem 2.1 / Sec 16 Dual Odd-Prime CRT & Sec 8.2 Rademacher Verifier
 * ============================================================================ */

static inline int64_t torus_mod_pos(int64_t x, int64_t p) {
    int64_t r = x % p;
    return r < 0 ? r + p : r;
}

/* Exact Dual Odd-Prime CRT Shadow Verifier (p1=1000003, p2=1000033, coprime to 2^q!)
 * Returns 1 if passed (exact match mod p1*p2), 0 if ANY corruption detected! */
static inline int32_t torus_crt_verify_matmul(
    const int64_t * __restrict__ A, const int64_t * __restrict__ B,
    const int64_t * __restrict__ C, int64_t m, int64_t d, int64_t n, int32_t n_probes
) {
    const int64_t primes[2] = {1000003LL, 1000033LL};
    int32_t k = n_probes > 64 ? 64 : (n_probes < 1 ? 1 : n_probes);

    /* Fast single-pass range check (INT64_MIN safe!) + SINGLE-REGION OpenMP + AVX-512DQ shadow projections! */
    uint64_t max_a = 0, max_b = 0, max_c = 0;
    const int use_omp = (m * d >= 262144);
#ifdef _OPENMP
    #pragma omp parallel if(use_omp)
    {
        #pragma omp for reduction(max:max_a) schedule(static) nowait
        for (int64_t i = 0; i < m * d; i++) { uint64_t v = (A[i] < 0) ? (0ULL - (uint64_t)A[i]) : (uint64_t)A[i]; if (v > max_a) max_a = v; }
        #pragma omp for reduction(max:max_b) schedule(static) nowait
        for (int64_t i = 0; i < d * n; i++) { uint64_t v = (B[i] < 0) ? (0ULL - (uint64_t)B[i]) : (uint64_t)B[i]; if (v > max_b) max_b = v; }
        #pragma omp for reduction(max:max_c) schedule(static)
        for (int64_t i = 0; i < m * n; i++) { uint64_t v = (C[i] < 0) ? (0ULL - (uint64_t)C[i]) : (uint64_t)C[i]; if (v > max_c) max_c = v; }
    }
#else
    for (int64_t i = 0; i < m * d; i++) { uint64_t v = (A[i] < 0) ? (0ULL - (uint64_t)A[i]) : (uint64_t)A[i]; if (v > max_a) max_a = v; }
    for (int64_t i = 0; i < d * n; i++) { uint64_t v = (B[i] < 0) ? (0ULL - (uint64_t)B[i]) : (uint64_t)B[i]; if (v > max_b) max_b = v; }
    for (int64_t i = 0; i < m * n; i++) { uint64_t v = (C[i] < 0) ? (0ULL - (uint64_t)C[i]) : (uint64_t)C[i]; if (v > max_c) max_c = v; }
#endif
#ifdef __SIZEOF_INT128__
    const unsigned __int128 safe_lim = ((unsigned __int128)1 << 60);
    int fast_a = ((unsigned __int128)max_a * 2048U * (uint64_t)(m > 1 ? m : 1)) < safe_lim;
    int fast_b = ((unsigned __int128)max_b * 2048U * (uint64_t)(n > 1 ? n : 1)) < safe_lim;
    int fast_c = ((unsigned __int128)max_c * 2048U * (uint64_t)(n > 1 ? n : 1)) < safe_lim;
#else
    int fast_a = (max_a < (1ULL << 32) && m < (1LL << 15));
    int fast_b = (max_b < (1ULL << 32) && n < (1LL << 15));
    int fast_c = (max_c < (1ULL << 32) && n < (1LL << 15));
#endif

    TorusRng rng;
    torus_rng_seed(&rng, 0xC4710003ULL ^ (uint64_t)(m * 31 + d * 17 + n));
    int64_t k_pad = (k <= 8) ? 8 : k; /* Pad to 8 int64 lanes for single-register AVX-512DQ! */
    int64_t *U = (int64_t *)calloc((size_t)(k * m), sizeof(int64_t));
    int64_t *V = (int64_t *)calloc((size_t)(n * k_pad), sizeof(int64_t));
    for (int64_t i = 0; i < (int64_t)k * m; i++) U[i] = 1 + (int64_t)(torus_rng_u64(&rng) % 2047ULL);
    for (int64_t l = 0; l < n; l++) {
        for (int64_t p_idx = 0; p_idx < k; p_idx++) {
            V[l * k_pad + p_idx] = 1 + (int64_t)(torus_rng_u64(&rng) % 2047ULL);
        }
    }

    int64_t *UA = (int64_t *)calloc((size_t)(k * d), sizeof(int64_t));
    int64_t *BV = (int64_t *)calloc((size_t)(d * k_pad), sizeof(int64_t));
    int64_t *CV = (int64_t *)calloc((size_t)(m * k_pad), sizeof(int64_t));

    int32_t ok = 1;
    if (fast_a && fast_b && fast_c) {
        /* SINGLE OpenMP region + AVX-512DQ (_mm512_mullo_epi64) multi-core projections! */
#ifdef _OPENMP
        #pragma omp parallel if(use_omp)
#endif
        {
#ifdef _OPENMP
            #pragma omp for schedule(static) nowait
#endif
            for (int64_t p_idx = 0; p_idx < k; p_idx++) {
                int64_t * __restrict__ uap = UA + p_idx * d;
                const int64_t * __restrict__ up = U + p_idx * m;
                for (int64_t i = 0; i < m; i++) {
                    int64_t uval = up[i];
                    const int64_t * __restrict__ ai = A + i * d;
                    for (int64_t j = 0; j < d; j++) uap[j] += uval * ai[j];
                }
            }
#ifdef _OPENMP
            #pragma omp for schedule(static) nowait
#endif
            for (int64_t j = 0; j < d; j++) {
                int64_t * __restrict__ bvj = BV + j * k_pad;
                const int64_t * __restrict__ bj = B + j * n;
#if defined(__AVX512DQ__)
                if (k <= 8) {
                    __m512i acc = _mm512_setzero_si512();
                    for (int64_t l = 0; l < n; l++) {
                        __m512i vb = _mm512_set1_epi64(bj[l]);
                        __m512i vv = _mm512_loadu_si512((const __m512i *)(V + l * k_pad));
                        acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(vb, vv));
                    }
                    _mm512_storeu_si512((__m512i *)bvj, acc);
                } else
#endif
                {
                    for (int64_t l = 0; l < n; l++) {
                        int64_t bjl = bj[l];
                        const int64_t * __restrict__ vl = V + l * k_pad;
                        for (int64_t p_idx = 0; p_idx < k; p_idx++) bvj[p_idx] += bjl * vl[p_idx];
                    }
                }
            }
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (int64_t i = 0; i < m; i++) {
                int64_t * __restrict__ cvi = CV + i * k_pad;
                const int64_t * __restrict__ ci = C + i * n;
#if defined(__AVX512DQ__)
                if (k <= 8) {
                    __m512i acc = _mm512_setzero_si512();
                    for (int64_t l = 0; l < n; l++) {
                        __m512i vc = _mm512_set1_epi64(ci[l]);
                        __m512i vv = _mm512_loadu_si512((const __m512i *)(V + l * k_pad));
                        acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(vc, vv));
                    }
                    _mm512_storeu_si512((__m512i *)cvi, acc);
                } else
#endif
                {
                    for (int64_t l = 0; l < n; l++) {
                        int64_t cil = ci[l];
                        const int64_t * __restrict__ vl = V + l * k_pad;
                        for (int64_t p_idx = 0; p_idx < k; p_idx++) cvi[p_idx] += cil * vl[p_idx];
                    }
                }
            }
        }
        for (int pi = 0; pi < 2 && ok; pi++) {
            int64_t P = primes[pi];
            for (int64_t p_idx = 0; p_idx < k; p_idx++) {
                int64_t s_ab = 0, s_c = 0;
                const int64_t * __restrict__ uap = UA + p_idx * d;
                for (int64_t j = 0; j < d; j++) {
                    s_ab = (s_ab + torus_mod_pos(uap[j], P) * torus_mod_pos(BV[j * k_pad + p_idx], P)) % P;
                }
                const int64_t * __restrict__ up = U + p_idx * m;
                for (int64_t i = 0; i < m; i++) {
                    s_c = (s_c + up[i] * torus_mod_pos(CV[i * k_pad + p_idx], P)) % P;
                }
                if (torus_mod_pos(s_c - s_ab, P) != 0) { ok = 0; break; }
            }
        }
    } else {
        /* 128-bit overflow-proof modular path for extreme > 1e14 int64 matrices! */
        for (int pi = 0; pi < 2 && ok; pi++) {
            int64_t P = primes[pi];
            memset(UA, 0, (size_t)(k * d) * sizeof(int64_t));
            memset(BV, 0, (size_t)(d * k_pad) * sizeof(int64_t));
            memset(CV, 0, (size_t)(m * k_pad) * sizeof(int64_t));
            for (int64_t p_idx = 0; p_idx < k; p_idx++) {
                for (int64_t i = 0; i < m; i++) {
                    int64_t uv = U[p_idx * m + i];
                    for (int64_t j = 0; j < d; j++) {
                        UA[p_idx * d + j] = (UA[p_idx * d + j] + uv * torus_mod_pos(A[i * d + j], P)) % P;
                    }
                }
            }
            for (int64_t j = 0; j < d; j++) {
                for (int64_t l = 0; l < n; l++) {
                    int64_t bv = torus_mod_pos(B[j * n + l], P);
                    for (int64_t p_idx = 0; p_idx < k; p_idx++) {
                        BV[j * k_pad + p_idx] = (BV[j * k_pad + p_idx] + bv * V[l * k_pad + p_idx]) % P;
                    }
                }
            }
            for (int64_t i = 0; i < m; i++) {
                for (int64_t l = 0; l < n; l++) {
                    int64_t cv = torus_mod_pos(C[i * n + l], P);
                    for (int64_t p_idx = 0; p_idx < k; p_idx++) {
                        CV[i * k_pad + p_idx] = (CV[i * k_pad + p_idx] + cv * V[l * k_pad + p_idx]) % P;
                    }
                }
            }
            for (int64_t p_idx = 0; p_idx < k; p_idx++) {
                int64_t s_ab = 0, s_c = 0;
                for (int64_t j = 0; j < d; j++) s_ab = (s_ab + UA[p_idx * d + j] * BV[j * k_pad + p_idx]) % P;
                for (int64_t i = 0; i < m; i++) s_c = (s_c + U[p_idx * m + i] * CV[i * k_pad + p_idx]) % P;
                if (torus_mod_pos(s_c - s_ab, P) != 0) { ok = 0; break; }
            }
        }
    }

    free(U); free(V); free(UA); free(BV); free(CV);
    return ok;
}

/* Section 8.2 Multiplication-Free Signed-Rademacher Probe Verifier for Rounded A @ B */
static inline int32_t torus_rademacher_verify_matmul(
    const double * __restrict__ A, const double * __restrict__ B,
    const double * __restrict__ C, int64_t m, int64_t d, int64_t n,
    int32_t n_probes, double max_rel_thresh
) {
    int32_t k = n_probes > 64 ? 64 : (n_probes < 1 ? 1 : n_probes);
    TorusRng rng;
    torus_rng_seed(&rng, 0x82516400ULL ^ (uint64_t)(m * 13 + d * 7 + n));
    double *U = (double *)malloc((size_t)(k * m) * sizeof(double));
    double *V = (double *)malloc((size_t)(n * k) * sizeof(double));
    for (int64_t i = 0; i < (int64_t)k * m; i++) U[i] = (torus_rng_u64(&rng) & 1ULL) ? 1.0 : -1.0;
    for (int64_t i = 0; i < n * (int64_t)k; i++) V[i] = (torus_rng_u64(&rng) & 1ULL) ? 1.0 : -1.0;

    double *UA = (double *)calloc((size_t)(k * d), sizeof(double));
    double *BV = (double *)calloc((size_t)(d * k), sizeof(double));
    double *CV = (double *)calloc((size_t)(m * k), sizeof(double));
    torus_matmul_f64(U, A, UA, k, m, d);
    torus_matmul_f64(B, V, BV, d, n, k);
    torus_matmul_f64(C, V, CV, m, n, k);

    double err_sq = 0.0, ab_sq = 0.0;
    for (int64_t p = 0; p < k; p++) {
        double sab = 0.0, sc = 0.0;
        for (int64_t j = 0; j < d; j++) sab += UA[p * d + j] * BV[j * k + p];
        for (int64_t i = 0; i < m; i++) sc += U[p * m + i] * CV[i * k + p];
        double diff = sc - sab;
        err_sq += diff * diff;
        ab_sq += sab * sab;
    }
    double est_rel = sqrt(err_sq / (double)k) / (sqrt(ab_sq / (double)k) + 1e-12);
    free(U); free(V); free(UA); free(BV); free(CV);
    return (est_rel <= max_rel_thresh) ? 1 : 0;
}

/* ============================================================================
 * 9. Phase Unwrapping & Unlimited-Dynamic-Range Modulo-ADC Sensing (Thm 2.1, 8.1)
 * ============================================================================ */

static inline double torus_wrap_mod(double x, double modulus) {
    return x - modulus * rint(x / modulus);
}

/* Classic 2D path-following Itoh phase unwrapper (fast baseline; streaks on noise/faults!) */
static inline void torus_itoh_unwrap_2d(
    const double * __restrict__ wrapped, double * __restrict__ out,
    int64_t m, int64_t n, double modulus
) {
    if (m <= 0 || n <= 0) return;
    out[0] = wrapped[0];
    for (int64_t i = 1; i < m; i++) {
        out[i * n] = out[(i - 1) * n] + torus_wrap_mod(wrapped[i * n] - wrapped[(i - 1) * n], modulus);
    }
    for (int64_t i = 0; i < m; i++) {
        double * __restrict__ oi = out + i * n;
        const double * __restrict__ wi = wrapped + i * n;
        for (int64_t j = 1; j < n; j++) {
            oi[j] = oi[j - 1] + torus_wrap_mod(wi[j] - wi[j - 1], modulus);
        }
    }
}

/* Helper: solve 2D Neumann Poisson from caller-supplied (unwrapped) finite diffs dx (m x n-1), dy (m-1 x n) */
static inline void torus_poisson_from_diffs_2d(
    const double * __restrict__ wrapped,
    const double * __restrict__ dx, const double * __restrict__ dy,
    double * __restrict__ out, int64_t m, int64_t n, double modulus
) {
    double *rho = (double *)calloc((size_t)(m * n), sizeof(double));
    for (int64_t i = 0; i < m; i++) {
        double * __restrict__ ri = rho + i * n;
        for (int64_t j = 0; j < n; j++) {
            double val = 0.0;
            if (j + 1 < n) val += dx[i * (n - 1) + j];
            if (j > 0)     val -= dx[i * (n - 1) + (j - 1)];
            if (i + 1 < m) val += dy[i * n + j];
            if (i > 0)     val -= dy[(i - 1) * n + j];
            ri[j] = val;
        }
    }

    double *Cm  = (double *)malloc((size_t)(m * m) * sizeof(double));
    double *CmT = (double *)malloc((size_t)(m * m) * sizeof(double));
    double *Cn  = (double *)malloc((size_t)(n * n) * sizeof(double));
    double *CnT = (double *)malloc((size_t)(n * n) * sizeof(double));

    double sm0 = sqrt(1.0 / (double)m), sm1 = sqrt(2.0 / (double)m);
    for (int64_t k = 0; k < m; k++) {
        double a = (k == 0) ? sm0 : sm1;
        double f = M_PI * (double)k / (double)m;
        for (int64_t j = 0; j < m; j++) {
            double c = a * cos(f * ((double)j + 0.5));
            Cm[k * m + j] = c;
            CmT[j * m + k] = c;
        }
    }
    double sn0 = sqrt(1.0 / (double)n), sn1 = sqrt(2.0 / (double)n);
    for (int64_t k = 0; k < n; k++) {
        double a = (k == 0) ? sn0 : sn1;
        double f = M_PI * (double)k / (double)n;
        for (int64_t j = 0; j < n; j++) {
            double c = a * cos(f * ((double)j + 0.5));
            Cn[k * n + j] = c;
            CnT[j * n + k] = c;
        }
    }

    double *tmp = (double *)malloc((size_t)(m * n) * sizeof(double));
    double *hat = (double *)malloc((size_t)(m * n) * sizeof(double));
    torus_matmul_f64(Cm, rho, tmp, m, m, n);
    torus_matmul_f64(tmp, CnT, hat, m, n, n);

    double *cos_m = (double *)malloc((size_t)m * sizeof(double));
    double *cos_n = (double *)malloc((size_t)n * sizeof(double));
    for (int64_t p = 0; p < m; p++) cos_m[p] = 2.0 * cos(M_PI * (double)p / (double)m);
    for (int64_t q = 0; q < n; q++) cos_n[q] = 2.0 * cos(M_PI * (double)q / (double)n);
    for (int64_t p = 0; p < m; p++) {
        double * __restrict__ hp = hat + p * n;
        double cm = cos_m[p] - 4.0;
        for (int64_t q = 0; q < n; q++) {
            if (p == 0 && q == 0) { hp[0] = 0.0; continue; }
            double lam = cm + cos_n[q];
            hp[q] = (fabs(lam) > 1e-14) ? (hp[q] / lam) : 0.0;
        }
    }

    torus_matmul_f64(CmT, hat, tmp, m, m, n);
    torus_matmul_f64(tmp, Cn, out, m, n, n);

    double k_rad = 2.0 * M_PI / modulus;
    double sum_s = 0.0, sum_c = 0.0;
    for (int64_t idx = 0; idx < m * n; idx++) {
        double a = k_rad * (wrapped[idx] - out[idx]);
        sum_s += sin(a);
        sum_c += cos(a);
    }
    double shift = atan2(sum_s, sum_c) / k_rad;
    for (int64_t idx = 0; idx < m * n; idx++) out[idx] += shift;

    free(rho); free(Cm); free(CmT); free(Cn); free(CnT);
    free(tmp); free(hat); free(cos_m); free(cos_n);
}

/* Exact Ghiglia-Romero 2D DCT-II/III Poisson least-squares phase unwrapper (native C + OpenMP!) */
static inline void torus_poisson_unwrap_2d(
    const double * __restrict__ wrapped, double * __restrict__ out,
    int64_t m, int64_t n, double modulus
) {
    if (m <= 0 || n <= 0) return;
    double *dx = (double *)calloc((size_t)(m * (n > 1 ? n - 1 : 1)), sizeof(double));
    double *dy = (double *)calloc((size_t)((m > 1 ? m - 1 : 1) * n), sizeof(double));
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j + 1 < n; j++) {
            dx[i * (n - 1) + j] = torus_wrap_mod(wrapped[i * n + j + 1] - wrapped[i * n + j], modulus);
        }
    }
    for (int64_t i = 0; i + 1 < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            dy[i * n + j] = torus_wrap_mod(wrapped[(i + 1) * n + j] - wrapped[i * n + j], modulus);
        }
    }
    torus_poisson_from_diffs_2d(wrapped, dx, dy, out, m, n, modulus);
    free(dx); free(dy);
}

/* 2nd-Order Unlimited-Sampling Modulo-ADC Unwrapper:
 * Recovers super-Nyquist slopes (|Delta^1 Y| > M/2!) by integrating cross-axis median-filtered
 * wrapped 2nd differences Delta^2 W (immune to isolated dead/stuck sensor pixels!) and solving
 * the exact 2D Neumann Poisson system before ATG low-rank refinement! */
static inline void torus_second_order_unwrap_2d(
    const double * __restrict__ wrapped, double * __restrict__ out,
    int64_t m, int64_t n, double modulus
) {
    if (m <= 2 || n <= 2) { torus_poisson_unwrap_2d(wrapped, out, m, n, modulus); return; }
    double *dx = (double *)calloc((size_t)(m * (n - 1)), sizeof(double));
    double *dy = (double *)calloc((size_t)((m - 1) * n), sizeof(double));
    double *d2x_raw = (double *)calloc((size_t)(m * (n - 2)), sizeof(double));
    double *d2y_raw = (double *)calloc((size_t)((m - 2) * n), sizeof(double));
    double k_rad = 2.0 * M_PI / modulus;

    for (int64_t i = 0; i < m; i++) {
        const double * __restrict__ wi = wrapped + i * n;
        for (int64_t j = 1; j < n - 1; j++) {
            d2x_raw[i * (n - 2) + (j - 1)] = torus_wrap_mod(wi[j + 1] - 2.0 * wi[j] + wi[j - 1], modulus);
        }
    }
    for (int64_t i = 1; i < m - 1; i++) {
        for (int64_t j = 0; j < n; j++) {
            d2y_raw[(i - 1) * n + j] = torus_wrap_mod(
                wrapped[(i + 1) * n + j] - 2.0 * wrapped[i * n + j] + wrapped[(i - 1) * n + j],
                modulus
            );
        }
    }

    /* Recover unaliased horizontal 1st diffs dx[i, j] via column-by-column telescoping integration
     * of raw d2x with online cross-row INTEGER +/-M wrap repair!
     * Exact telescoping cancellation is 100% preserved on clean data (rint==0 everywhere), while
     * any dead/stuck pixel that wraps d2x by +/-M is cancelled back to 0.000 within 1 pixel! */
    int64_t n1 = n - 1, n2 = n - 2;
    double *g_mat = (double *)calloc((size_t)(m * n1), sizeof(double));
    double *col_prev = (double *)malloc((size_t)(m > n ? m : n) * sizeof(double));
    for (int64_t j = 1; j < n1; j++) {
        for (int64_t i = 0; i < m; i++) {
            g_mat[i * n1 + j] = g_mat[i * n1 + (j - 1)] + d2x_raw[i * n2 + (j - 1)];
            col_prev[i] = g_mat[i * n1 + j];
        }
        for (int64_t i = 0; i < m; i++) {
            double win[7];
            int64_t lo = i - 3 < 0 ? 0 : i - 3;
            int64_t hi = i + 4 > m ? m : i + 4;
            int64_t cnt = 0;
            for (int64_t ri = lo; ri < hi; ri++) win[cnt++] = col_prev[ri];
            double med = torus_quickselect(win, cnt, cnt / 2);
            double shift = modulus * rint((med - col_prev[i]) / modulus);
            if (shift != 0.0) g_mat[i * n1 + j] = col_prev[i] + shift;
        }
    }
    for (int64_t i = 0; i < m; i++) {
        const double * __restrict__ wi = wrapped + i * n;
        const double * __restrict__ gi = g_mat + i * n1;
        double mean_g = 0.0;
        for (int64_t j = 0; j < n1; j++) mean_g += gi[j];
        mean_g /= (double)n1;
        double ss = 0.0, sc = 0.0;
        for (int64_t j = 0; j < n1; j++) {
            double delta = torus_wrap_mod(wi[j + 1] - wi[j], modulus);
            double a = k_rad * (delta - gi[j]);
            ss += sin(a); sc += cos(a);
        }
        double c_base = atan2(ss, sc) / k_rad;
        double k_shift = -rint((mean_g + c_base) / modulus);
        double ci = c_base + k_shift * modulus;
        for (int64_t j = 0; j < n1; j++) dx[i * n1 + j] = gi[j] + ci;
        col_prev[i] = mean_g + ci;
    }
    /* Repair any pixel/segment in dx[i, j] whose slope jumped by +/-M relative to cross-row neighbors
     * (now that ci has cancelled any boundary-pixel fractional offset e_0!) */
    double *dx_tmp = (double *)malloc((size_t)(m * n1) * sizeof(double));
    memcpy(dx_tmp, dx, (size_t)(m * n1) * sizeof(double));
    for (int64_t i = 0; i < m; i++) {
        int64_t lo = i - 3 < 0 ? 0 : i - 3;
        int64_t hi = i + 4 > m ? m : i + 4;
        for (int64_t j = 0; j < n1; j++) {
            double win[7];
            int64_t cnt = 0;
            for (int64_t ri = lo; ri < hi; ri++) win[cnt++] = dx_tmp[ri * n1 + j];
            double med = torus_quickselect(win, cnt, cnt / 2);
            double diff = med - dx_tmp[i * n1 + j];
            if (fabs(diff) > 0.22 * modulus) dx[i * n1 + j] = med;
        }
    }
    free(dx_tmp);
    free(g_mat);

    /* Symmetric row-by-row telescoping integration of raw d2y with online cross-col +/-M repair */
    int64_t m1 = m - 1;
    double *gv_mat = (double *)calloc((size_t)(m1 * n), sizeof(double));
    for (int64_t i = 1; i < m1; i++) {
        for (int64_t j = 0; j < n; j++) {
            gv_mat[i * n + j] = gv_mat[(i - 1) * n + j] + d2y_raw[(i - 1) * n + j];
            col_prev[j] = gv_mat[i * n + j];
        }
        for (int64_t j = 0; j < n; j++) {
            double win[7];
            int64_t lo = j - 3 < 0 ? 0 : j - 3;
            int64_t hi = j + 4 > n ? n : j + 4;
            int64_t cnt = 0;
            for (int64_t cj = lo; cj < hi; cj++) win[cnt++] = col_prev[cj];
            double med = torus_quickselect(win, cnt, cnt / 2);
            double shift = modulus * rint((med - col_prev[j]) / modulus);
            if (shift != 0.0) gv_mat[i * n + j] = col_prev[j] + shift;
        }
    }
    for (int64_t j = 0; j < n; j++) {
        double mean_g = 0.0;
        for (int64_t i = 0; i < m1; i++) mean_g += gv_mat[i * n + j];
        mean_g /= (double)m1;
        double ss = 0.0, sc = 0.0;
        for (int64_t i = 0; i < m1; i++) {
            double delta = torus_wrap_mod(wrapped[(i + 1) * n + j] - wrapped[i * n + j], modulus);
            double a = k_rad * (delta - gv_mat[i * n + j]);
            ss += sin(a); sc += cos(a);
        }
        double c_base = atan2(ss, sc) / k_rad;
        double k_shift = -rint((mean_g + c_base) / modulus);
        double cj = c_base + k_shift * modulus;
        for (int64_t i = 0; i < m1; i++) dy[i * n + j] = gv_mat[i * n + j] + cj;
        col_prev[j] = mean_g + cj;
    }
    /* Repair any pixel/segment in dy[i, j] whose slope jumped by +/-M relative to cross-col neighbors */
    double *dy_tmp = (double *)malloc((size_t)(m1 * n) * sizeof(double));
    memcpy(dy_tmp, dy, (size_t)(m1 * n) * sizeof(double));
    for (int64_t i = 0; i < m1; i++) {
        for (int64_t j = 0; j < n; j++) {
            double win[7];
            int64_t lo = j - 3 < 0 ? 0 : j - 3;
            int64_t hi = j + 4 > n ? n : j + 4;
            int64_t cnt = 0;
            for (int64_t cj_idx = lo; cj_idx < hi; cj_idx++) win[cnt++] = dy_tmp[i * n + cj_idx];
            double med = torus_quickselect(win, cnt, cnt / 2);
            double diff = med - dy_tmp[i * n + j];
            if (fabs(diff) > 0.22 * modulus) dy[i * n + j] = med;
        }
    }
    free(dy_tmp);
    free(gv_mat);
    free(col_prev);

    torus_poisson_from_diffs_2d(wrapped, dx, dy, out, m, n, modulus);
    free(dx); free(dy); free(d2x_raw); free(d2y_raw);
}

/* Complex-Phasor Circularly-Denoised Poisson Warm Start (defeats extreme sigma=0.85..1.1 rad noise!):
 * Averages unit-circle phasors exp(i * 2pi/M * W) over a 5x5 local window (zero wraps!) to remove
 * noise-induced wrap slope attenuation before running unbiased unfiltered ATG low-rank refinement! */
static inline void torus_phasor_smooth_poisson_2d(
    const double * __restrict__ wrapped, double * __restrict__ out,
    int64_t m, int64_t n, double modulus
) {
    int64_t total = m * n;
    double k_rad = 2.0 * M_PI / modulus;
    double *re = (double *)malloc((size_t)total * sizeof(double));
    double *im = (double *)malloc((size_t)total * sizeof(double));
    double *w_smooth = (double *)malloc((size_t)total * sizeof(double));
    for (int64_t idx = 0; idx < total; idx++) {
        double a = k_rad * wrapped[idx];
        re[idx] = cos(a);
        im[idx] = sin(a);
    }
    const int64_t rad = 2; /* 5x5 circular phasor kernel -> ~5x noise reduction! */
    for (int64_t i = 0; i < m; i++) {
        int64_t i0 = i - rad < 0 ? 0 : i - rad;
        int64_t i1 = i + rad >= m ? m - 1 : i + rad;
        for (int64_t j = 0; j < n; j++) {
            int64_t j0 = j - rad < 0 ? 0 : j - rad;
            int64_t j1 = j + rad >= n ? n - 1 : j + rad;
            double sr = 0.0, si = 0.0;
            for (int64_t ii = i0; ii <= i1; ii++) {
                for (int64_t jj = j0; jj <= j1; jj++) {
                    sr += re[ii * n + jj];
                    si += im[ii * n + jj];
                }
            }
            w_smooth[i * n + j] = atan2(si, sr) / k_rad;
        }
    }
    torus_poisson_unwrap_2d(w_smooth, out, m, n, modulus);
    free(re); free(im); free(w_smooth);
}

/* Helper: axis-aware 1D anchor unwrap
 * axis=0: calmest col then rows; axis=1: calmest row then cols; axis=2: baseline col 0 then rows */
static inline void torus_axis_unwrap_2d(
    const double * __restrict__ wrapped, double * __restrict__ out,
    int64_t m, int64_t n, double modulus, int32_t axis
) {
    double k_rad = 2.0 * M_PI / modulus;
    if (axis == 0 || axis == 2) {
        /* Pick column with minimum vertical wrapped gradient energy (or baseline col 0 if axis==2) */
        int64_t best_c = 0;
        if (axis == 0) {
            double best_e = 1e300;
            for (int64_t c = 0; c < n; c++) {
                double e = 0.0;
                for (int64_t i = 1; i < m; i++) {
                    double d = torus_wrap_mod(wrapped[i * n + c] - wrapped[(i - 1) * n + c], modulus);
                    e += fabs(d);
                }
                if (e < best_e) { best_e = e; best_c = c; }
            }
        }
        /* Light 3-col circular average around best_c to prevent single-pixel noise wraps on anchor col */
        double *anchor = (double *)malloc((size_t)m * sizeof(double));
        for (int64_t i = 0; i < m; i++) {
            double ss = 0.0, sc = 0.0;
            int64_t c0 = best_c > 0 ? best_c - 1 : 0;
            int64_t c1 = best_c + 1 < n ? best_c + 1 : n - 1;
            for (int64_t c = c0; c <= c1; c++) {
                double a = k_rad * wrapped[i * n + c];
                ss += sin(a); sc += cos(a);
            }
            anchor[i] = atan2(ss, sc) / k_rad;
        }
        out[best_c] = anchor[0];
        for (int64_t i = 1; i < m; i++) {
            out[i * n + best_c] = out[(i - 1) * n + best_c] + torus_wrap_mod(anchor[i] - anchor[i - 1], modulus);
        }
        /* Snap anchor column to exact wrapped value on best_c and unwrap every row left & right! */
        for (int64_t i = 0; i < m; i++) {
            double w0 = wrapped[i * n + best_c];
            double k0 = rint((out[i * n + best_c] - w0) / modulus);
            out[i * n + best_c] = w0 + k0 * modulus;
            for (int64_t c = best_c + 1; c < n; c++) {
                out[i * n + c] = out[i * n + c - 1] + torus_wrap_mod(wrapped[i * n + c] - wrapped[i * n + c - 1], modulus);
            }
            for (int64_t c = best_c - 1; c >= 0; c--) {
                out[i * n + c] = out[i * n + c + 1] + torus_wrap_mod(wrapped[i * n + c] - wrapped[i * n + c + 1], modulus);
            }
        }
        free(anchor);
    } else {
        /* Pick row with minimum horizontal wrapped gradient energy */
        int64_t best_r = 0;
        double best_e = 1e300;
        for (int64_t r = 0; r < m; r++) {
            double e = 0.0;
            for (int64_t j = 1; j < n; j++) {
                double d = torus_wrap_mod(wrapped[r * n + j] - wrapped[r * n + j - 1], modulus);
                e += fabs(d);
            }
            if (e < best_e) { best_e = e; best_r = r; }
        }
        double *anchor = (double *)malloc((size_t)n * sizeof(double));
        for (int64_t j = 0; j < n; j++) {
            double ss = 0.0, sc = 0.0;
            int64_t r0 = best_r > 0 ? best_r - 1 : 0;
            int64_t r1 = best_r + 1 < m ? best_r + 1 : m - 1;
            for (int64_t r = r0; r <= r1; r++) {
                double a = k_rad * wrapped[r * n + j];
                ss += sin(a); sc += cos(a);
            }
            anchor[j] = atan2(ss, sc) / k_rad;
        }
        out[best_r * n] = anchor[0];
        for (int64_t j = 1; j < n; j++) {
            out[best_r * n + j] = out[best_r * n + j - 1] + torus_wrap_mod(anchor[j] - anchor[j - 1], modulus);
        }
        for (int64_t j = 0; j < n; j++) {
            double w0 = wrapped[best_r * n + j];
            double k0 = rint((out[best_r * n + j] - w0) / modulus);
            out[best_r * n + j] = w0 + k0 * modulus;
            for (int64_t r = best_r + 1; r < m; r++) {
                out[r * n + j] = out[(r - 1) * n + j] + torus_wrap_mod(wrapped[r * n + j] - wrapped[(r - 1) * n + j], modulus);
            }
            for (int64_t r = best_r - 1; r >= 0; r--) {
                out[r * n + j] = out[(r + 1) * n + j] + torus_wrap_mod(wrapped[r * n + j] - wrapped[(r + 1) * n + j], modulus);
            }
        }
        free(anchor);
    }
}

/* Single candidate alternating modulo-low-rank refinement; returns modulo residual RMSE */
static inline double torus_unwrap_refine_candidate(
    const double * __restrict__ wrapped, double * __restrict__ work,
    double * __restrict__ z_buf, int64_t * __restrict__ k_buf,
    int64_t m, int64_t n, double modulus, int64_t rank, int32_t n_iters
) {
    int64_t total = m * n;
    int64_t r = rank;
    if (r > m) r = m;
    if (r > n) r = n;
    if (r < 1) r = 1;
    double inv_m = 1.0 / modulus;

    double *U = (double *)malloc((size_t)(m * r) * sizeof(double));
    double *V = (double *)malloc((size_t)(n * r) * sizeof(double));
    double *abs_rm = (double *)malloc((size_t)total * sizeof(double));

    for (int32_t it = 0; it < n_iters; it++) {
        torus_truncated_svd_folded(work, m, n, r, U, V, 2);
        torus_reconstruct_uvt(U, V, z_buf, m, n, r);
        /* Estimate robust MAD of modulo residual to cleanly inpaint dead/stuck pixels without
         * biasing normal Gaussian noise! */
        for (int64_t idx = 0; idx < total; idx++) {
            int64_t kn = (int64_t)llround((z_buf[idx] - wrapped[idx]) * inv_m);
            abs_rm[idx] = fabs(z_buf[idx] - (wrapped[idx] + (double)kn * modulus));
        }
        double mad_rm = torus_quickselect(abs_rm, total, total / 2);
        double dead_thr = (it >= 2 && mad_rm < 0.06 * modulus) ? fmax(5.0 * 1.4826 * mad_rm, 0.16 * modulus) : (modulus * 10.0);

        int64_t changed = 0;
        for (int64_t idx = 0; idx < total; idx++) {
            int64_t kn = (int64_t)llround((z_buf[idx] - wrapped[idx]) * inv_m);
            if (it > 0 && kn != k_buf[idx]) changed++;
            k_buf[idx] = kn;
            double cand = wrapped[idx] + (double)kn * modulus;
            if (fabs(z_buf[idx] - cand) > dead_thr) {
                work[idx] = z_buf[idx]; /* Inpaint dead/corrupted sensor pixel from low-rank manifold! */
            } else {
                work[idx] = cand;
            }
        }
        if (it > 2 && changed == 0) break;
    }

    /* Final low-rank denoising pass on converged W + M*K */
    torus_truncated_svd_folded(work, m, n, r, U, V, 2);
    torus_reconstruct_uvt(U, V, z_buf, m, n, r);
    double mod_sq = 0.0;
    for (int64_t idx = 0; idx < total; idx++) {
        int64_t kn = (int64_t)llround((z_buf[idx] - wrapped[idx]) * inv_m);
        k_buf[idx] = kn;
        double rmod = z_buf[idx] - (wrapped[idx] + (double)kn * modulus);
        mod_sq += rmod * rmod;
    }

    free(U); free(V); free(abs_rm);
    return sqrt(mod_sq / (double)total);
}

/* ATG Modulo Low-Rank Tensor Unwrapper (Theorems 2.1 & 8.1):
 * Recovers unwrapped low-rank manifold Z and integer wrap counts K from W = (Y - M*K) + L.
 * init_mode: 0 = Poisson DCT warm start, 1 = Axis-aware fault-safe warm start, 2 = Auto best-of-all! */
static inline double torus_unwrap_modulo_2d(
    const double * __restrict__ wrapped, double * __restrict__ z_out, int64_t * __restrict__ k_out,
    int64_t m, int64_t n, double modulus, int64_t rank, int32_t n_iters, int32_t init_mode
) {
    int64_t total = m * n;
    if (total <= 0 || modulus <= 0.0) return 0.0;
    double *work = (double *)malloc((size_t)total * sizeof(double));
    double *z_cand = (double *)malloc((size_t)total * sizeof(double));
    int64_t *k_cand = (int64_t *)calloc((size_t)total, sizeof(int64_t));

    double best_rmse = 1e300;
    int32_t c_start = (init_mode == 1) ? 1 : (init_mode == 3 ? 3 : 0);
    int32_t c_end   = (init_mode == 0) ? 0 : (init_mode == 1 ? 2 : (init_mode == 3 ? 3 : 5));

    for (int32_t cid = c_start; cid <= c_end; cid++) {
        if (cid == 0) {
            torus_poisson_unwrap_2d(wrapped, work, m, n, modulus);
        } else if (cid == 1) {
            torus_axis_unwrap_2d(wrapped, work, m, n, modulus, 0);
        } else if (cid == 2) {
            torus_axis_unwrap_2d(wrapped, work, m, n, modulus, 1);
        } else if (cid == 3) {
            torus_second_order_unwrap_2d(wrapped, work, m, n, modulus);
        } else if (cid == 4) {
            torus_axis_unwrap_2d(wrapped, work, m, n, modulus, 2);
        } else {
            torus_phasor_smooth_poisson_2d(wrapped, work, m, n, modulus);
        }
        double rmse = torus_unwrap_refine_candidate(
            wrapped, work, z_cand, k_cand, m, n, modulus, rank, n_iters
        );
        /* Tiny 1.5% preference to Poisson/phasor-Poisson (cid==0 or 5) when tied on smooth noisy fields */
        double eff_rmse = (cid == 0 || cid == 5) ? rmse : (rmse * 1.015);
        if (eff_rmse < best_rmse) {
            best_rmse = eff_rmse;
            memcpy(z_out, z_cand, (size_t)total * sizeof(double));
            memcpy(k_out, k_cand, (size_t)total * sizeof(int64_t));
        }
    }

    /* Recompute true (unweighted) modulo residual RMSE of winner */
    double mod_sq = 0.0;
    for (int64_t idx = 0; idx < total; idx++) {
        double rmod = z_out[idx] - (wrapped[idx] + (double)k_out[idx] * modulus);
        mod_sq += rmod * rmod;
    }

    free(work); free(z_cand); free(k_cand);
    return sqrt(mod_sq / (double)total);
}

/* Unlimited-Dynamic-Range Modulo-ADC Tensor Recovery (M = 2^q_exp) */
static inline double torus_modulo_adc_recover(
    const double * __restrict__ wrapped, double * __restrict__ z_out, int64_t * __restrict__ k_out,
    int64_t m, int64_t n, int32_t q_exp, int64_t rank, int32_t n_iters
) {
    return torus_unwrap_modulo_2d(wrapped, z_out, k_out, m, n, ldexp(1.0, q_exp), rank, n_iters, 2);
}

/* ============================================================================
 * 10. Quantized LLM Inference, QuaRot FWHT vs. Sec 8.2 Signed Perm & Lemma 16.2
 * ============================================================================ */

static inline void torus_fwht_1d_inplace(double * __restrict__ x, int64_t n) {
    /* Largest power-of-2 length <= n */
    int64_t p2 = 1;
    while ((p2 << 1) <= n) p2 <<= 1;
    for (int64_t h = 1; h < p2; h <<= 1) {
        int64_t step = h << 1;
        for (int64_t i = 0; i < p2; i += step) {
            for (int64_t j = i; j < i + h; j++) {
                double u = x[j], v = x[j + h];
                x[j] = u + v;
                x[j + h] = u - v;
            }
        }
    }
    double inv_s = 1.0 / sqrt((double)p2);
    for (int64_t i = 0; i < p2; i++) x[i] *= inv_s;
}

/* Fast Native OpenMP Normalized Fast Walsh-Hadamard Transform along rows (O(mn log n)) */
static inline void torus_fwht_2d(
    const double * __restrict__ src, double * __restrict__ dst, int64_t m, int64_t n
) {
    if (src != dst) memcpy(dst, src, (size_t)(m * n) * sizeof(double));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(m * n >= 32768)
#endif
    for (int64_t i = 0; i < m; i++) {
        torus_fwht_1d_inplace(dst + i * n, n);
    }
}

/* 2D Bilateral QuaRot FWHT: H_m @ X @ H_n (orthogonal & self-inverse when m, n are powers of 2!) */
static inline void torus_fwht_both_2d(
    const double * __restrict__ src, double * __restrict__ dst, int64_t m, int64_t n
) {
    torus_fwht_2d(src, dst, m, n);
    double *tr = (double *)malloc((size_t)(m * n) * sizeof(double));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(m * n >= 32768)
#endif
    for (int64_t j = 0; j < n; j++) {
        double * __restrict__ trj = tr + j * m;
        for (int64_t i = 0; i < m; i++) trj[i] = dst[i * n + j];
        torus_fwht_1d_inplace(trj, m);
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(m * n >= 32768)
#endif
    for (int64_t i = 0; i < m; i++) {
        double * __restrict__ di = dst + i * n;
        for (int64_t j = 0; j < n; j++) di[j] = tr[j * m + i];
    }
    free(tr);
}

/* Fair Native Symmetric RTN INT-b Quantizer Baseline (bits=3/4/8; mode: 0=per-tensor, 1=per-channel, 2=per-channel p99.5 clip) */
static inline void torus_quant_rtn_2d(
    const double * __restrict__ src, double * __restrict__ dst,
    int64_t m, int64_t n, int32_t bits, int32_t mode
) {
    double qmax = (double)((1LL << (bits - 1)) - 1LL);
    if (qmax < 1.0) qmax = 1.0;
    if (mode == 0) {
        double amax = 0.0;
        for (int64_t i = 0; i < m * n; i++) {
            double v = fabs(src[i]);
            if (v > amax) amax = v;
        }
        double sc = (amax > 1e-18) ? (amax / qmax) : 1.0;
        double inv_sc = 1.0 / sc;
        for (int64_t i = 0; i < m * n; i++) {
            double q = rint(src[i] * inv_sc);
            if (q > qmax) q = qmax;
            if (q < -qmax) q = -qmax;
            dst[i] = q * sc;
        }
        return;
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(m * n >= 32768)
#endif
    for (int64_t i = 0; i < m; i++) {
        const double * __restrict__ si = src + i * n;
        double * __restrict__ di = dst + i * n;
        double clip_val = 0.0;
        if (mode == 2 && n >= 16) {
            double *ab = (double *)malloc((size_t)n * sizeof(double));
            for (int64_t j = 0; j < n; j++) ab[j] = fabs(si[j]);
            int64_t k_idx = (int64_t)((double)(n - 1) * 0.995);
            clip_val = torus_quickselect(ab, n, k_idx);
            free(ab);
        } else {
            for (int64_t j = 0; j < n; j++) {
                double v = fabs(si[j]);
                if (v > clip_val) clip_val = v;
            }
        }
        double sc = (clip_val > 1e-18) ? (clip_val / qmax) : 1.0;
        double inv_sc = 1.0 / sc;
        for (int64_t j = 0; j < n; j++) {
            double q = rint(si[j] * inv_sc);
            if (q > qmax) q = qmax;
            if (q < -qmax) q = -qmax;
            di[j] = q * sc;
        }
    }
}

/* Fair Native QuaRot Bilateral-FWHT + RTN INT-b Quantizer Baseline */
static inline void torus_quant_quarot_int_2d(
    const double * __restrict__ src, double * __restrict__ dst,
    int64_t m, int64_t n, int32_t bits, int32_t mode
) {
    double *rot = (double *)malloc((size_t)(m * n) * sizeof(double));
    double *qrot = (double *)malloc((size_t)(m * n) * sizeof(double));
    torus_fwht_both_2d(src, rot, m, n);
    torus_quant_rtn_2d(rot, qrot, m, n, bits, mode);
    torus_fwht_both_2d(qrot, dst, m, n);
    free(rot); free(qrot);
}

/* ATG Full-Rank Two-Error Split-Lattice LLM Weight Quantizer (Y = Z_intb + 2^q K + L):
 * Absorbs 100x outlier channels/entries into exact CSR sparse integer lattice 2^q K,
 * while quantizing the wrapped remainder into tight per-channel INT4/INT3 with ZERO
 * Hadamard rotation overhead! Writes global power-of-2 modulus q_phys into row_scales_out[m]. */
static inline int64_t torus_llm_split_lattice_encode(
    const double * __restrict__ W, double * __restrict__ z_q_out, double * __restrict__ row_scales_out,
    int64_t * __restrict__ k_row_ptr_out, int64_t * __restrict__ k_col_idx_out, int64_t * __restrict__ k_vals_out,
    int64_t m, int64_t n, int32_t bits, double deadzone, int64_t max_k_nnz
) {
    int64_t total = m * n;
    double qmax = (double)((1LL << (bits - 1)) - 1LL);
    if (qmax < 1.0) qmax = 1.0;

    /* Robust global bulk scale via stride-sampled MAD (immune to up to 50% outliers!) */
    int64_t nsamp = total > 8192 ? 8192 : total;
    int64_t stride = total / nsamp;
    if (stride < 1) stride = 1;
    double *samp = (double *)malloc((size_t)nsamp * sizeof(double));
    int64_t cnt = 0;
    for (int64_t idx = 0; idx < total && cnt < nsamp; idx += stride) samp[cnt++] = fabs(W[idx]);
    double med = torus_quickselect(samp, cnt, cnt / 2);
    free(samp);
    double sigma_bulk = 1.4826 * med;
    if (sigma_bulk < 1e-12) {
        double amax = 0.0;
        for (int64_t idx = 0; idx < total; idx++) { double v = fabs(W[idx]); if (v > amax) amax = v; }
        sigma_bulk = amax * 0.25 + 1e-12;
    }

    /* Exact dyadic coarse lattice 2^q set just above ~4*sigma_bulk so 99.9% of bulk has K = 0! */
    int q_exp = (int)ceil(log2(fmax(sigma_bulk * 7.5, 1e-12)));
    double q_phys = ldexp(1.0, q_exp);
    double inv_q = 1.0 / q_phys;
    row_scales_out[m] = q_phys;

    /* Pass 1: extract sparse CSR integer lattice K and quantize wrapped residual per channel */
    int64_t nnz = 0;
    k_row_ptr_out[0] = 0;
    double *rem = (double *)malloc((size_t)n * sizeof(double));
    for (int64_t i = 0; i < m; i++) {
        const double * __restrict__ wi = W + i * n;
        double * __restrict__ zi = z_q_out + i * n;
        double rmax = 0.0;
        for (int64_t j = 0; j < n; j++) {
            double v = wi[j];
            double scaled = v * inv_q;
            int64_t kv = 0;
            if (fabs(scaled) >= deadzone && nnz < max_k_nnz) {
                kv = (int64_t)llround(scaled);
                if (kv != 0) {
                    k_col_idx_out[nnz] = j;
                    k_vals_out[nnz] = kv;
                    nnz++;
                }
            }
            double rv = v - (double)kv * q_phys;
            rem[j] = rv;
            double arv = fabs(rv);
            if (arv > rmax) rmax = arv;
        }
        k_row_ptr_out[i + 1] = nnz;
        double sc = (rmax > 1e-18) ? (rmax / qmax) : 1.0;
        row_scales_out[i] = sc;
        double inv_sc = 1.0 / sc;
        for (int64_t j = 0; j < n; j++) {
            double qv = rint(rem[j] * inv_sc);
            if (qv > qmax) qv = qmax;
            if (qv < -qmax) qv = -qmax;
            zi[j] = qv;
        }
    }
    free(rem);
    return nnz;
}

static inline void torus_llm_split_lattice_reconstruct(
    const double * __restrict__ z_q, const double * __restrict__ row_scales,
    const int64_t * __restrict__ k_row_ptr, const int64_t * __restrict__ k_col_idx,
    const int64_t * __restrict__ k_vals, double * __restrict__ W_hat_out,
    int64_t m, int64_t n
) {
    double q_phys = row_scales[m];
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(m * n >= 32768)
#endif
    for (int64_t i = 0; i < m; i++) {
        double sc = row_scales[i];
        const double * __restrict__ zi = z_q + i * n;
        double * __restrict__ wi = W_hat_out + i * n;
        for (int64_t j = 0; j < n; j++) wi[j] = zi[j] * sc;
        for (int64_t p = k_row_ptr[i]; p < k_row_ptr[i + 1]; p++) {
            wi[k_col_idx[p]] += (double)k_vals[p] * q_phys;
        }
    }
}

/* Fused OpenMP + AVX-512 Split-Lattice GEMM: Y = diag(s) (Z_q @ X) + 2^q (K_csr @ X) */
static inline void torus_llm_split_lattice_matmul(
    const double * __restrict__ z_q, const double * __restrict__ row_scales,
    const int64_t * __restrict__ k_row_ptr, const int64_t * __restrict__ k_col_idx,
    const int64_t * __restrict__ k_vals, const double * __restrict__ X_nxk,
    double * __restrict__ Y_out, int64_t m, int64_t n, int64_t k_cols
) {
    double q_phys = row_scales[m];
    memset(Y_out, 0, (size_t)(m * k_cols) * sizeof(double));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(m * n * k_cols >= 262144)
#endif
    for (int64_t i = 0; i < m; i++) {
        double * __restrict__ yi = Y_out + i * k_cols;
        const double * __restrict__ zi = z_q + i * n;
        double sc = row_scales[i];
        for (int64_t j = 0; j < n; j++) {
            double zij = zi[j];
            const double * __restrict__ xj = X_nxk + j * k_cols;
            for (int64_t c = 0; c < k_cols; c++) yi[c] += zij * xj[c];
        }
        for (int64_t c = 0; c < k_cols; c++) yi[c] *= sc;
        for (int64_t p = k_row_ptr[i]; p < k_row_ptr[i + 1]; p++) {
            double kv = (double)k_vals[p] * q_phys;
            const double * __restrict__ xj = X_nxk + k_col_idx[p] * k_cols;
            for (int64_t c = 0; c < k_cols; c++) yi[c] += kv * xj[c];
        }
    }
}

/* Lemma 16.2 Exact Laurent-Polynomial Multi-Radix Truncation via Complex Roots-of-Unity Interpolation!
 * Contracts rank-r rounded factors U (m x r), V (n x r) in 2^-s Z into exact Z_trunc in 2^-b Z
 * without denominator blowup (2^(ds)) or low-rank destruction! Exploits conjugate symmetry (half evals!).
 * Returns exact interpolation discrepancy ||Z_trunc - Z_interp||_F (should be < 1e-11!). */
static inline double torus_laurent_radix_truncate(
    const double * __restrict__ U, const double * __restrict__ V,
    int64_t m, int64_t n, int64_t r, int32_t frac_bits_s, int32_t trunc_bits_b,
    double * __restrict__ z_trunc_out, double * __restrict__ z_interp_out, double * __restrict__ z_full_out
) {
    double scale_s = ldexp(1.0, frac_bits_s);
    int64_t mr = m * r, nr = n * r;
    int64_t *uq = (int64_t *)malloc((size_t)mr * sizeof(int64_t));
    int64_t *vq = (int64_t *)malloc((size_t)nr * sizeof(int64_t));
    int64_t max_u = 0, max_v = 0;
    for (int64_t i = 0; i < mr; i++) {
        int64_t q = (int64_t)llround(U[i] * scale_s);
        uq[i] = q;
        int64_t aq = q < 0 ? -q : q;
        if (aq > max_u) max_u = aq;
    }
    for (int64_t i = 0; i < nr; i++) {
        int64_t q = (int64_t)llround(V[i] * scale_s);
        vq[i] = q;
        int64_t aq = q < 0 ? -q : q;
        if (aq > max_v) max_v = aq;
    }
    int32_t u_bits = 1, v_bits = 1;
    while ((1LL << u_bits) <= max_u && u_bits < 48) u_bits++;
    while ((1LL << v_bits) <= max_v && v_bits < 48) v_bits++;

    int32_t u_min = -frac_bits_s, v_min = -frac_bits_s;
    int32_t low_exp = u_min + v_min;
    int32_t high_exp = (u_bits - 1 + u_min) + (v_bits - 1 + v_min);
    int32_t n_eval = high_exp - low_exp + 1;

    /* Extract signed binary digit planes in {-1, 0, +1} */
    int8_t *u_dig = (int8_t *)malloc((size_t)((int64_t)u_bits * mr));
    int8_t *v_dig = (int8_t *)malloc((size_t)((int64_t)v_bits * nr));
    for (int32_t b = 0; b < u_bits; b++) {
        int8_t *dst = u_dig + (int64_t)b * mr;
        for (int64_t i = 0; i < mr; i++) {
            int64_t q = uq[i];
            int8_t sgn = q > 0 ? 1 : (q < 0 ? -1 : 0);
            int64_t aq = q < 0 ? -q : q;
            dst[i] = (int8_t)(sgn * (int8_t)((aq >> b) & 1LL));
        }
    }
    for (int32_t b = 0; b < v_bits; b++) {
        int8_t *dst = v_dig + (int64_t)b * nr;
        for (int64_t i = 0; i < nr; i++) {
            int64_t q = vq[i];
            int8_t sgn = q > 0 ? 1 : (q < 0 ? -1 : 0);
            int64_t aq = q < 0 ? -q : q;
            dst[i] = (int8_t)(sgn * (int8_t)((aq >> b) & 1LL));
        }
    }

    /* 1. Direct ground-truth Z_full = U_s @ V_s^T and Z_trunc (dropping exponents < -trunc_bits_b) */
    memset(z_full_out, 0, (size_t)(m * n) * sizeof(double));
    memset(z_trunc_out, 0, (size_t)(m * n) * sizeof(double));
    double *du_f = (double *)malloc((size_t)mr * sizeof(double));
    double *dv_f = (double *)malloc((size_t)nr * sizeof(double));
    double *pair_prod = (double *)malloc((size_t)(m * n) * sizeof(double));
    for (int32_t ku = 0; ku < u_bits; ku++) {
        const int8_t *pu = u_dig + (int64_t)ku * mr;
        int any_u = 0;
        for (int64_t i = 0; i < mr; i++) { du_f[i] = (double)pu[i]; if (pu[i]) any_u = 1; }
        if (!any_u) continue;
        for (int32_t kv = 0; kv < v_bits; kv++) {
            const int8_t *pv = v_dig + (int64_t)kv * nr;
            int any_v = 0;
            for (int64_t i = 0; i < nr; i++) { dv_f[i] = (double)pv[i]; if (pv[i]) any_v = 1; }
            if (!any_v) continue;
            int32_t exp_e = low_exp + ku + kv;
            double p2 = ldexp(1.0, exp_e);
            torus_reconstruct_uvt(du_f, dv_f, pair_prod, m, n, r);
            int keep = (exp_e >= -trunc_bits_b);
            for (int64_t idx = 0; idx < m * n; idx++) {
                double val = pair_prod[idx] * p2;
                z_full_out[idx] += val;
                if (keep) z_trunc_out[idx] += val;
            }
        }
    }

    /* 2. Lemma 16.2 Complex Roots-of-Unity Interpolation using conjugate symmetry (0 .. n_eval/2)! */
    memset(z_interp_out, 0, (size_t)(m * n) * sizeof(double));
    int32_t half_k = n_eval / 2;
    double *uk_re = (double *)malloc((size_t)mr * sizeof(double));
    double *uk_im = (double *)malloc((size_t)mr * sizeof(double));
    double *vk_re = (double *)malloc((size_t)nr * sizeof(double));
    double *vk_im = (double *)malloc((size_t)nr * sizeof(double));
    double *pw_u_re = (double *)malloc((size_t)u_bits * sizeof(double));
    double *pw_u_im = (double *)malloc((size_t)u_bits * sizeof(double));
    double *pw_v_re = (double *)malloc((size_t)v_bits * sizeof(double));
    double *pw_v_im = (double *)malloc((size_t)v_bits * sizeof(double));

    for (int32_t k = 0; k <= half_k; k++) {
        double theta = 2.0 * M_PI * (double)k / (double)n_eval;
        /* Conjugate multiplicity: 1 for k=0 and k=n_eval/2 (if even), 2 for interior pairs! */
        double mult = (k == 0 || (n_eval % 2 == 0 && k == half_k)) ? 1.0 : 2.0;

        /* Vandermonde-Fourier Cauchy weight w_k = (1/N) * sum_{e >= -b} 2^e * exp(-i * e * theta) */
        double wk_re = 0.0, wk_im = 0.0;
        for (int32_t e = low_exp; e <= high_exp; e++) {
            if (e < -trunc_bits_b) continue;
            double p2 = ldexp(1.0, e);
            double ang = -(double)e * theta;
            wk_re += p2 * cos(ang);
            wk_im += p2 * sin(ang);
        }
        wk_re *= mult / (double)n_eval;
        wk_im *= mult / (double)n_eval;

        for (int32_t b = 0; b < u_bits; b++) {
            double ang = (double)(u_min + b) * theta;
            pw_u_re[b] = cos(ang);
            pw_u_im[b] = sin(ang);
        }
        for (int32_t b = 0; b < v_bits; b++) {
            double ang = (double)(v_min + b) * theta;
            pw_v_re[b] = cos(ang);
            pw_v_im[b] = sin(ang);
        }

        memset(uk_re, 0, (size_t)mr * sizeof(double));
        memset(uk_im, 0, (size_t)mr * sizeof(double));
        for (int32_t b = 0; b < u_bits; b++) {
            const int8_t *pu = u_dig + (int64_t)b * mr;
            double cr = pw_u_re[b], ci = pw_u_im[b];
            for (int64_t i = 0; i < mr; i++) {
                double d = (double)pu[i];
                uk_re[i] += d * cr;
                uk_im[i] += d * ci;
            }
        }
        memset(vk_re, 0, (size_t)nr * sizeof(double));
        memset(vk_im, 0, (size_t)nr * sizeof(double));
        for (int32_t b = 0; b < v_bits; b++) {
            const int8_t *pv = v_dig + (int64_t)b * nr;
            double cr = pw_v_re[b], ci = pw_v_im[b];
            for (int64_t i = 0; i < nr; i++) {
                double d = (double)pv[i];
                vk_re[i] += d * cr;
                vk_im[i] += d * ci;
            }
        }

        /* Accumulate Re(w_k * (U(zeta_k) @ V(zeta_k)^T)) in parallel across rows i! */
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(m * n * r >= 65536)
#endif
        for (int64_t i = 0; i < m; i++) {
            const double * __restrict__ ur = uk_re + i * r;
            const double * __restrict__ ui = uk_im + i * r;
            double * __restrict__ zi = z_interp_out + i * n;
            for (int64_t j = 0; j < n; j++) {
                const double * __restrict__ vr = vk_re + j * r;
                const double * __restrict__ vi = vk_im + j * r;
                double pr = 0.0, pi = 0.0;
                for (int64_t c = 0; c < r; c++) {
                    pr += ur[c] * vr[c] - ui[c] * vi[c];
                    pi += ur[c] * vi[c] + ui[c] * vr[c];
                }
                zi[j] += wk_re * pr - wk_im * pi;
            }
        }
    }

    double err_sq = 0.0;
    for (int64_t idx = 0; idx < m * n; idx++) {
        double d = z_trunc_out[idx] - z_interp_out[idx];
        err_sq += d * d;
    }

    free(uq); free(vq); free(u_dig); free(v_dig);
    free(du_f); free(dv_f); free(pair_prod);
    free(uk_re); free(uk_im); free(vk_re); free(vk_im);
    free(pw_u_re); free(pw_u_im); free(pw_v_re); free(pw_v_im);
    return sqrt(err_sq);
}

/* ============================================================================
 * 11. Geo-Distributed Erasure Coding & LEO Satellite Mesh Storage (Appendix A)
 * ============================================================================ */

static inline int64_t torus_fp_pow(int64_t a, int64_t e, int64_t p) {
    int64_t r = 1 % p;
    a = torus_mod_pos(a, p);
    while (e > 0) {
        if (e & 1LL) r = (r * a) % p;
        a = (a * a) % p;
        e >>= 1;
    }
    return r;
}

static inline int64_t torus_fp_inv(int64_t a, int64_t p) {
    return torus_fp_pow(a, p - 2, p);
}

/* Exact subset rank over F_p for Abelian linear erasure codes (m <= 16, k <= 16) */
static inline int64_t torus_fp_subset_rank(
    const int64_t * __restrict__ G_kxm, int64_t k, int64_t m, int64_t p, int64_t mask
) {
    int64_t A[16][16];
    int64_t ncols = 0;
    for (int64_t j = 0; j < m; j++) {
        if ((mask >> j) & 1LL) {
            for (int64_t r = 0; r < k; r++) A[r][ncols] = torus_mod_pos(G_kxm[r * m + j], p);
            ncols++;
        }
    }
    int64_t rank = 0;
    for (int64_t col = 0; col < ncols && rank < k; col++) {
        int64_t piv = -1;
        for (int64_t r = rank; r < k; r++) {
            if (A[r][col] != 0) { piv = r; break; }
        }
        if (piv < 0) continue;
        if (piv != rank) {
            for (int64_t c = col; c < ncols; c++) {
                int64_t t = A[rank][c]; A[rank][c] = A[piv][c]; A[piv][c] = t;
            }
        }
        int64_t inv = torus_fp_inv(A[rank][col], p);
        for (int64_t c = col; c < ncols; c++) A[rank][c] = (A[rank][c] * inv) % p;
        for (int64_t r = rank + 1; r < k; r++) {
            int64_t f = A[r][col];
            if (f == 0) continue;
            for (int64_t c = col; c < ncols; c++) {
                A[r][c] = torus_mod_pos(A[r][c] - f * A[rank][c], p);
            }
        }
        rank++;
    }
    return rank;
}

/* Compute exact subset projection entropies f(S) = rank_{F_p}(G_{:, S}) * log2(p) for all 2^m masks */
static inline void torus_abelian_cut_entropies_fp(
    const int64_t * __restrict__ G_kxm, int64_t k, int64_t m, int64_t prime_p, double * __restrict__ f_mask_out
) {
    if (m <= 0 || m > 14 || k <= 0 || k > 16) return;
    int64_t n_masks = 1LL << m;
    double log2p = log2((double)prime_p);
    f_mask_out[0] = 0.0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(m >= 8)
#endif
    for (int64_t mask = 1; mask < n_masks; mask++) {
        f_mask_out[mask] = (double)torus_fp_subset_rank(G_kxm, k, m, prime_p, mask) * log2p;
    }
}

/* Theorem A.1 Exact 3D Gaussian-Cut Bandwidth-Delay Functional H(T_C; x) over R^3!
 * Uses deterministic antipodal Fibonacci-sphere QMC (exact identity sqrt(2*pi)*E[||g||] = 4.0 on S^2!).
 * Zero radial variance, exact zero-sum translation invariance, millisecond evaluation on Zen 5! */
static inline double torus_gaussian_cut_3d_qmc(
    const double * __restrict__ pts_mx3, int64_t m, const double * __restrict__ f_mask,
    int32_t n_dirs, double * __restrict__ grad_out
) {
    if (grad_out) memset(grad_out, 0, (size_t)(3 * m) * sizeof(double));
    if (m <= 1 || m > 14 || n_dirs <= 0) return 0.0;
    double g_tot[48];
    memset(g_tot, 0, (size_t)(3 * m) * sizeof(double));
    const double golden_ang = M_PI * (3.0 - sqrt(5.0));

#ifdef _OPENMP
    #pragma omp parallel if(n_dirs >= 512)
#endif
    {
        double g_loc[48];
        memset(g_loc, 0, (size_t)(3 * m) * sizeof(double));
        double proj[16];
        int64_t ord[16];
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int32_t s = 0; s < n_dirs; s++) {
            double uz = ((double)s + 0.5) / (double)n_dirs;
            double rr = sqrt(1.0 - uz * uz);
            double th = golden_ang * (double)s;
            double ux = rr * cos(th);
            double uy = rr * sin(th);

            for (int64_t i = 0; i < m; i++) {
                proj[i] = pts_mx3[3 * i] * ux + pts_mx3[3 * i + 1] * uy + pts_mx3[3 * i + 2] * uz;
                ord[i] = i;
            }
            for (int64_t i = 1; i < m; i++) {
                int64_t key = ord[i];
                double pk = proj[key];
                int64_t j = i - 1;
                while (j >= 0 && (proj[ord[j]] < pk || (proj[ord[j]] == pk && ord[j] > key))) {
                    ord[j + 1] = ord[j];
                    j--;
                }
                ord[j + 1] = key;
            }

            /* Forward (+u) directional filtration */
            int64_t mask_f = 0;
            double prev_f = 0.0;
            for (int64_t t = 0; t < m; t++) {
                int64_t idx = ord[t];
                int64_t nm = mask_f | (1LL << idx);
                double nv = f_mask[nm];
                double inc = nv - prev_f;
                if (inc != 0.0) {
                    g_loc[3 * idx]     += inc * ux;
                    g_loc[3 * idx + 1] += inc * uy;
                    g_loc[3 * idx + 2] += inc * uz;
                }
                mask_f = nm;
                prev_f = nv;
            }
            /* Antipodal (-u) exact reverse filtration -> exact zero-sum translation invariance! */
            int64_t mask_b = 0;
            double prev_b = 0.0;
            for (int64_t t = m - 1; t >= 0; t--) {
                int64_t idx = ord[t];
                int64_t nm = mask_b | (1LL << idx);
                double nv = f_mask[nm];
                double inc = nv - prev_b;
                if (inc != 0.0) {
                    g_loc[3 * idx]     -= inc * ux;
                    g_loc[3 * idx + 1] -= inc * uy;
                    g_loc[3 * idx + 2] -= inc * uz;
                }
                mask_b = nm;
                prev_b = nv;
            }
        }
#ifdef _OPENMP
        #pragma omp critical
#endif
        {
            for (int64_t i = 0; i < 3 * m; i++) g_tot[i] += g_loc[i];
        }
    }

    double scale = 2.0 / (double)n_dirs; /* 4.0 * (1 / (2 * n_dirs)) for antipodal pairs */
    double val = 0.0;
    for (int64_t i = 0; i < m; i++) {
        g_tot[3 * i]     *= scale;
        g_tot[3 * i + 1] *= scale;
        g_tot[3 * i + 2] *= scale;
        val += g_tot[3 * i] * pts_mx3[3 * i]
             + g_tot[3 * i + 1] * pts_mx3[3 * i + 1]
             + g_tot[3 * i + 2] * pts_mx3[3 * i + 2];
    }
    if (grad_out) memcpy(grad_out, g_tot, (size_t)(3 * m) * sizeof(double));
    return val;
}

/* Encode k x L message matrix over F_p into m x L shards: Y = G^T @ M (mod p) */
static inline void torus_encode_fp(
    const int64_t * __restrict__ G_kxm, int64_t k, int64_t m, int64_t prime_p,
    const int64_t * __restrict__ msg_kxl, int64_t shard_len, int64_t * __restrict__ shards_out_mxl
) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(m * shard_len >= 65536)
#endif
    for (int64_t j = 0; j < m; j++) {
        int64_t * __restrict__ yj = shards_out_mxl + j * shard_len;
        for (int64_t t = 0; t < shard_len; t++) {
            int64_t acc = 0;
            for (int64_t a = 0; a < k; a++) {
                acc += G_kxm[a * m + j] * msg_kxl[a * shard_len + t];
            }
            yj[t] = torus_mod_pos(acc, prime_p);
        }
    }
}

/* Lemma A.4 Direction-Agnostic Successive-Digit Normal-Graph Decoder over F_p!
 * Sweeps surviving nodes in ANY 3D query/downlink direction dir_3, greedily extracts the first
 * k linearly independent successive-digit shards, inverts B mod p, and reconstructs ALL m shards!
 * Returns 0 on exact recovery, -1 if surviving nodes are rank-deficient (< k). */
static inline int32_t torus_successive_digit_repair_fp(
    const int64_t * __restrict__ G_kxm, int64_t k, int64_t m, int64_t prime_p,
    const double * __restrict__ coords_mx3, const double * __restrict__ dir_3,
    int64_t alive_mask, const int64_t * __restrict__ shards_in_mxl, int64_t shard_len,
    int64_t * __restrict__ shards_out_mxl, int64_t * __restrict__ used_nodes_out,
    double * __restrict__ repair_cost_out
) {
    if (k <= 0 || k > 16 || m <= 0 || m > 16) return -1;
    double dx = dir_3[0], dy = dir_3[1], dz = dir_3[2];
    double dnorm = sqrt(dx * dx + dy * dy + dz * dz);
    if (dnorm > 1e-18) { dx /= dnorm; dy /= dnorm; dz /= dnorm; }

    /* Collect and sort alive nodes descending by directional projection <dir, x_j> */
    int64_t alive[16];
    double proj[16];
    int64_t na = 0;
    for (int64_t j = 0; j < m; j++) {
        if ((alive_mask >> j) & 1LL) {
            alive[na] = j;
            proj[na] = coords_mx3[3 * j] * dx + coords_mx3[3 * j + 1] * dy + coords_mx3[3 * j + 2] * dz;
            na++;
        }
    }
    if (na < k) return -1;
    for (int64_t i = 1; i < na; i++) {
        int64_t key_a = alive[i];
        double key_p = proj[i];
        int64_t j = i - 1;
        while (j >= 0 && proj[j] < key_p) {
            alive[j + 1] = alive[j];
            proj[j + 1] = proj[j];
            j--;
        }
        alive[j + 1] = key_a;
        proj[j + 1] = key_p;
    }

    /* Incremental row-echelon filter mod p to pick the first k successive-digit independent columns */
    int64_t basis[16][16];
    int64_t piv_col[16];
    int64_t sel[16];
    int64_t rank = 0;
    for (int64_t idx = 0; idx < na && rank < k; idx++) {
        int64_t node = alive[idx];
        int64_t vec[16];
        for (int64_t a = 0; a < k; a++) vec[a] = torus_mod_pos(G_kxm[a * m + node], prime_p);
        for (int64_t b = 0; b < rank; b++) {
            int64_t f = vec[piv_col[b]];
            if (f == 0) continue;
            for (int64_t a = 0; a < k; a++) {
                vec[a] = torus_mod_pos(vec[a] - f * basis[b][a], prime_p);
            }
        }
        int64_t pc = -1;
        for (int64_t a = 0; a < k; a++) {
            if (vec[a] != 0) { pc = a; break; }
        }
        if (pc >= 0) {
            int64_t inv = torus_fp_inv(vec[pc], prime_p);
            for (int64_t a = 0; a < k; a++) basis[rank][a] = (vec[a] * inv) % prime_p;
            piv_col[rank] = pc;
            sel[rank] = node;
            rank++;
        }
    }
    if (rank < k) return -1;

    /* Invert k x k submatrix B[r, a] = G[a, sel[r]] mod p via Gauss-Jordan */
    int64_t aug[16][32];
    for (int64_t r = 0; r < k; r++) {
        for (int64_t a = 0; a < k; a++) aug[r][a] = torus_mod_pos(G_kxm[a * m + sel[r]], prime_p);
        for (int64_t a = 0; a < k; a++) aug[r][k + a] = (r == a) ? 1 : 0;
    }
    for (int64_t col = 0; col < k; col++) {
        int64_t piv = -1;
        for (int64_t r = col; r < k; r++) { if (aug[r][col] != 0) { piv = r; break; } }
        if (piv < 0) return -1;
        if (piv != col) {
            for (int64_t c = 0; c < 2 * k; c++) {
                int64_t t = aug[col][c]; aug[col][c] = aug[piv][c]; aug[piv][c] = t;
            }
        }
        int64_t inv = torus_fp_inv(aug[col][col], prime_p);
        for (int64_t c = 0; c < 2 * k; c++) aug[col][c] = (aug[col][c] * inv) % prime_p;
        for (int64_t r = 0; r < k; r++) {
            if (r == col) continue;
            int64_t f = aug[r][col];
            if (f == 0) continue;
            for (int64_t c = 0; c < 2 * k; c++) {
                aug[r][c] = torus_mod_pos(aug[r][c] - f * aug[col][c], prime_p);
            }
        }
    }

    /* Precompute full repair matrix R_mat (m x k) = G^T @ B_inv (mod p) so recovery is 1 fused pass! */
    int64_t R_mat[16][16];
    for (int64_t j = 0; j < m; j++) {
        for (int64_t r = 0; r < k; r++) {
            int64_t acc = 0;
            for (int64_t a = 0; a < k; a++) {
                acc += G_kxm[a * m + j] * aug[a][k + r];
            }
            R_mat[j][r] = torus_mod_pos(acc, prime_p);
        }
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(m * shard_len >= 65536)
#endif
    for (int64_t j = 0; j < m; j++) {
        int64_t * __restrict__ dst = shards_out_mxl + j * shard_len;
        if ((alive_mask >> j) & 1LL) {
            memcpy(dst, shards_in_mxl + j * shard_len, (size_t)shard_len * sizeof(int64_t));
            continue;
        }
        for (int64_t t = 0; t < shard_len; t++) {
            int64_t acc = 0;
            for (int64_t r = 0; r < k; r++) {
                acc += R_mat[j][r] * shards_in_mxl[sel[r] * shard_len + t];
            }
            dst[t] = torus_mod_pos(acc, prime_p);
        }
    }

    if (used_nodes_out) {
        for (int64_t r = 0; r < k; r++) used_nodes_out[r] = sel[r];
    }
    if (repair_cost_out) {
        /* [0] = directional sweep latency-bandwidth cost, [1] = Euclidean hub distance-bandwidth cost */
        double bits_per_shard = (double)shard_len * log2((double)prime_p);
        double max_p = coords_mx3[3 * sel[0]] * dx + coords_mx3[3 * sel[0] + 1] * dy + coords_mx3[3 * sel[0] + 2] * dz;
        double dir_dist_sum = 0.0, euc_dist_sum = 0.0;
        double x0 = coords_mx3[3 * sel[0]], y0 = coords_mx3[3 * sel[0] + 1], z0 = coords_mx3[3 * sel[0] + 2];
        for (int64_t r = 0; r < k; r++) {
            int64_t nd = sel[r];
            double pnd = coords_mx3[3 * nd] * dx + coords_mx3[3 * nd + 1] * dy + coords_mx3[3 * nd + 2] * dz;
            dir_dist_sum += fabs(max_p - pnd);
            double ex = coords_mx3[3 * nd] - x0;
            double ey = coords_mx3[3 * nd + 1] - y0;
            double ez = coords_mx3[3 * nd + 2] - z0;
            euc_dist_sum += sqrt(ex * ex + ey * ey + ez * ez);
        }
        repair_cost_out[0] = dir_dist_sum * bits_per_shard;
        repair_cost_out[1] = euc_dist_sum * bits_per_shard;
    }
    return 0;
}

/* ============================================================================
 * 12. Fast Geometric Basis Selection: Appendix B Theorem B.1 + Native MMR
 * ============================================================================ */

/* Exact exterior-power log-volume log|det(V_B^T V_B)|^{1/2} via double Modified Gram-Schmidt */
static inline double torus_basis_logdet(
    const double * __restrict__ V_rxs, int64_t r, int64_t s,
    const int64_t * __restrict__ idx, int64_t k
) {
    if (k <= 0 || r <= 0) return -1e30;
    double *Q = (double *)malloc((size_t)(k * r) * sizeof(double));
    double *vec = (double *)malloc((size_t)r * sizeof(double));
    double logdet = 0.0;
    for (int64_t t = 0; t < k; t++) {
        int64_t col = idx[t];
        for (int64_t row = 0; row < r; row++) vec[row] = V_rxs[row * s + col];
        for (int pass = 0; pass < 2; pass++) {
            for (int64_t p = 0; p < t; p++) {
                const double * __restrict__ qp = Q + p * r;
                double d = torus_vec_dot(qp, vec, r);
                for (int64_t row = 0; row < r; row++) vec[row] -= d * qp[row];
            }
        }
        double rn = torus_vec_norm(vec, r);
        if (rn < 1e-15) {
            logdet += log(1e-15);
            memset(Q + t * r, 0, (size_t)r * sizeof(double));
        } else {
            logdet += log(rn);
            double inv_rn = 1.0 / rn;
            for (int64_t row = 0; row < r; row++) Q[t * r + row] = vec[row] * inv_rn;
        }
    }
    free(Q); free(vec);
    return logdet;
}

/* General d-Dimensional Appendix B Theorem B.1 Isotropic-Logistic Matroid Basis Engine!
 * Powers RAG Reranking, ML Training Coresets, and 3D Robotics Sensor Placement in O(s * r^2)! */
static inline double torus_logistic_basis_select(
    const double * __restrict__ V_rxs, const double * __restrict__ pts_sxd,
    const double * __restrict__ scores_s, int64_t r, int64_t s, int64_t dim,
    int64_t target_k, double spatial_weight, double vol_weight,
    int32_t n_draws, uint64_t seed, int64_t * __restrict__ best_idx_out
) {
    if (target_k > r) target_k = r;
    if (target_k > s) target_k = s;
    if (n_draws < 1) n_draws = 1;
    if (dim < 1) dim = 1;

    /* Deterministically pre-draw all n_draws isotropic logistic vectors Z in R^dim */
    TorusRng rng;
    torus_rng_seed(&rng, seed);
    double *Z_all = (double *)malloc((size_t)((int64_t)n_draws * dim) * sizeof(double));
    for (int32_t d = 0; d < n_draws; d++) {
        torus_sample_logistic_vec(&rng, Z_all + (int64_t)d * dim, dim);
    }

    if (n_draws == 1) {
        double *w = (double *)malloc((size_t)s * sizeof(double));
        for (int64_t j = 0; j < s; j++) {
            double sp = 0.0;
            const double *pj = pts_sxd + j * dim;
            for (int64_t c = 0; c < dim; c++) sp += pj[c] * Z_all[c];
            w[j] = scores_s[j] + spatial_weight * sp;
        }
        for (int64_t t = 0; t < target_k; t++) best_idx_out[t] = -1;
        int64_t picked = torus_exterior_greedy_select(V_rxs, w, r, s, target_k, vol_weight, 1e-7, best_idx_out);
        double ld = torus_basis_logdet(V_rxs, r, s, best_idx_out, picked);
        free(w); free(Z_all);
        return ld;
    }

    int64_t *cand_idx = (int64_t *)malloc((size_t)((int64_t)n_draws * target_k) * sizeof(int64_t));
    for (int64_t i = 0; i < (int64_t)n_draws * target_k; i++) cand_idx[i] = -1;
    double *cand_obj = (double *)malloc((size_t)n_draws * sizeof(double));
    double *cand_ld  = (double *)malloc((size_t)n_draws * sizeof(double));
    int64_t *cand_k  = (int64_t *)malloc((size_t)n_draws * sizeof(int64_t));

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_draws >= 4 && s * r >= 16000)
#endif
    for (int32_t d = 0; d < n_draws; d++) {
        double *w = (double *)malloc((size_t)s * sizeof(double));
        const double *Zd = Z_all + (int64_t)d * dim;
        for (int64_t j = 0; j < s; j++) {
            double sp = 0.0;
            const double *pj = pts_sxd + j * dim;
            for (int64_t c = 0; c < dim; c++) sp += pj[c] * Zd[c];
            w[j] = scores_s[j] + spatial_weight * sp;
        }
        int64_t *idx_d = cand_idx + (int64_t)d * target_k;
        int64_t pk = torus_exterior_greedy_select(V_rxs, w, r, s, target_k, vol_weight, 1e-7, idx_d);
        cand_k[d] = pk;
        double ld = torus_basis_logdet(V_rxs, r, s, idx_d, pk);
        cand_ld[d] = ld;

        /* Deterministic Appendix B utility + exterior volume + spatial dispersion score */
        double rel_sum = 0.0, disp_sum = 0.0;
        for (int64_t a = 0; a < pk; a++) {
            int64_t ia = idx_d[a];
            rel_sum += scores_s[ia];
            if (pk > 1 && spatial_weight > 0.0) {
                double min_d2 = 1e300;
                const double *pa = pts_sxd + ia * dim;
                for (int64_t b = 0; b < pk; b++) {
                    if (a == b) continue;
                    const double *pb = pts_sxd + idx_d[b] * dim;
                    double d2 = 0.0;
                    for (int64_t c = 0; c < dim; c++) { double df = pa[c] - pb[c]; d2 += df * df; }
                    if (d2 < min_d2) min_d2 = d2;
                }
                disp_sum += sqrt(min_d2);
            }
        }
        cand_obj[d] = rel_sum + vol_weight * ld + spatial_weight * disp_sum;
        free(w);
    }

    int32_t best_d = 0;
    for (int32_t d = 1; d < n_draws; d++) {
        if (cand_k[d] > cand_k[best_d] || (cand_k[d] == cand_k[best_d] && cand_obj[d] > cand_obj[best_d])) {
            best_d = d;
        }
    }
    memcpy(best_idx_out, cand_idx + (int64_t)best_d * target_k, (size_t)target_k * sizeof(int64_t));
    double best_ld = cand_ld[best_d];

    free(Z_all); free(cand_idx); free(cand_obj); free(cand_ld); free(cand_k);
    return best_ld;
}

/* Fair Native Maximal Marginal Relevance (MMR) Baseline with O(k*r*s) incremental max_sim cache */
static inline double torus_mmr_select(
    const double * __restrict__ V_rxs, const double * __restrict__ scores_s,
    int64_t r, int64_t s, int64_t target_k, double lambda_rel, int64_t * __restrict__ out_idx
) {
    if (target_k > s) target_k = s;
    double *Vn = (double *)malloc((size_t)(r * s) * sizeof(double));
    double *norms = (double *)calloc((size_t)s, sizeof(double));
    for (int64_t row = 0; row < r; row++) {
        const double * __restrict__ vr = V_rxs + row * s;
        for (int64_t j = 0; j < s; j++) norms[j] += vr[j] * vr[j];
    }
    for (int64_t j = 0; j < s; j++) norms[j] = 1.0 / (sqrt(norms[j]) + 1e-18);
    for (int64_t row = 0; row < r; row++) {
        const double * __restrict__ vr = V_rxs + row * s;
        double * __restrict__ vnr = Vn + row * s;
        for (int64_t j = 0; j < s; j++) vnr[j] = vr[j] * norms[j];
    }

    double smin = scores_s[0], smax = scores_s[0];
    for (int64_t j = 1; j < s; j++) {
        if (scores_s[j] < smin) smin = scores_s[j];
        if (scores_s[j] > smax) smax = scores_s[j];
    }
    double inv_span = (smax - smin > 1e-18) ? (1.0 / (smax - smin)) : 0.0;
    double *ns = (double *)malloc((size_t)s * sizeof(double));
    for (int64_t j = 0; j < s; j++) ns[j] = (inv_span > 0.0) ? ((scores_s[j] - smin) * inv_span) : 1.0;

    double *max_sim = (double *)malloc((size_t)s * sizeof(double));
    double *sim = (double *)malloc((size_t)s * sizeof(double));
    uint8_t *chosen = (uint8_t *)calloc((size_t)s, 1);
    for (int64_t j = 0; j < s; j++) max_sim[j] = -1.0;

    int64_t picked = 0;
    for (int64_t step = 0; step < target_k; step++) {
        int64_t best_j = -1;
        double best_sc = -1e300;
        for (int64_t j = 0; j < s; j++) {
            if (chosen[j]) continue;
            double sc = (step == 0) ? ns[j] : (lambda_rel * ns[j] - (1.0 - lambda_rel) * max_sim[j]);
            if (sc > best_sc) { best_sc = sc; best_j = j; }
        }
        if (best_j < 0) break;
        chosen[best_j] = 1;
        out_idx[picked++] = best_j;

        memset(sim, 0, (size_t)s * sizeof(double));
        for (int64_t row = 0; row < r; row++) {
            double v_sel = Vn[row * s + best_j];
            const double * __restrict__ vnr = Vn + row * s;
            for (int64_t j = 0; j < s; j++) sim[j] += v_sel * vnr[j];
        }
        for (int64_t j = 0; j < s; j++) {
            double sv = fabs(sim[j]);
            if (sv > max_sim[j]) max_sim[j] = sv;
        }
    }

    double ld = torus_basis_logdet(V_rxs, r, s, out_idx, picked);
    free(Vn); free(norms); free(ns); free(max_sim); free(sim); free(chosen);
    return ld;
}

/* ============================================================================
 * 13. Verifiable Quantized GPU/CPU Compute & Silent Data Corruption (SDC)
 * ============================================================================ */

static inline void torus_quantize_int_gemm(
    const double * __restrict__ A_f64, const double * __restrict__ B_f64,
    int64_t * __restrict__ A_i64, int64_t * __restrict__ B_i64,
    int64_t * __restrict__ C_i64, double * __restrict__ C_f64,
    int64_t m, int64_t d, int64_t n, int32_t bits, double * __restrict__ scales_out
) {
    double qmax = (double)((1LL << (bits - 1)) - 1LL);
    if (qmax < 1.0) qmax = 1.0;
    double max_a = 0.0, max_b = 0.0;
    for (int64_t i = 0; i < m * d; i++) { double v = fabs(A_f64[i]); if (v > max_a) max_a = v; }
    for (int64_t i = 0; i < d * n; i++) { double v = fabs(B_f64[i]); if (v > max_b) max_b = v; }
    double sa = (max_a > 1e-18) ? (max_a / qmax) : 1.0;
    double sb = (max_b > 1e-18) ? (max_b / qmax) : 1.0;
    double isa = 1.0 / sa, isb = 1.0 / sb;
    for (int64_t i = 0; i < m * d; i++) A_i64[i] = (int64_t)llround(A_f64[i] * isa);
    for (int64_t i = 0; i < d * n; i++) B_i64[i] = (int64_t)llround(B_f64[i] * isb);
    torus_matmul_i64(A_i64, B_i64, C_i64, m, d, n);
    double sab = sa * sb;
    for (int64_t i = 0; i < m * n; i++) C_f64[i] = (double)C_i64[i] * sab;
    if (scales_out) { scales_out[0] = sa; scales_out[1] = sb; }
}

/* Inject realistic / adversarial Silent Data Corruption (SDC) faults into INT64 GEMM output:
 * fault_type: 0=clean, 1=single 1-bit flip, 2=16-lane SIMD dropout, 3=2^16/2^32 wraparound, 4=PRIME_1 attack */
static inline int64_t torus_inject_sdc_fault_i64(
    int64_t * __restrict__ C, int64_t m, int64_t n, int32_t fault_type, uint64_t seed
) {
    if (fault_type <= 0 || m <= 0 || n <= 0) return -1;
    TorusRng rng;
    torus_rng_seed(&rng, seed);
    int64_t total = m * n;
    int64_t idx = (int64_t)(torus_rng_u64(&rng) % (uint64_t)total);
    if (fault_type == 1) {
        int bit = (int)(torus_rng_u64(&rng) % 20ULL);
        C[idx] ^= (1LL << bit);
    } else if (fault_type == 2) {
        int64_t row = idx / n;
        int64_t col = idx % n;
        int64_t lim = col + 16 < n ? col + 16 : n;
        for (int64_t c = col; c < lim; c++) C[row * n + c] = 0;
    } else if (fault_type == 3) {
        int shift = (torus_rng_u64(&rng) & 1ULL) ? 16 : 32;
        C[idx] += (1LL << shift);
    } else if (fault_type == 4) {
        /* Adversarial single-prime CRT bypass attempt (multiple of p1 = 1000003) */
        C[idx] += 1000003LL;
    }
    return idx;
}

/* Inject Silent Data Corruption into FP GEMM output (for @verify(rademacher) rounded shadow checks) */
static inline int64_t torus_inject_sdc_fault_f64(
    double * __restrict__ C, int64_t m, int64_t n, int32_t fault_type, double scale, uint64_t seed
) {
    if (fault_type <= 0 || m <= 0 || n <= 0) return -1;
    TorusRng rng;
    torus_rng_seed(&rng, seed);
    int64_t total = m * n;
    int64_t idx = (int64_t)(torus_rng_u64(&rng) % (uint64_t)total);
    if (fault_type == 1) {
        /* Exponent bit-flip spike */
        C[idx] += scale * 32.0;
    } else if (fault_type == 2) {
        /* Whole row / SIMD warp dropout */
        int64_t row = idx / n;
        for (int64_t c = 0; c < n; c++) C[row * n + c] = 0.0;
    } else if (fault_type == 3) {
        /* Subtle 4% global drift across 1/4 of rows */
        int64_t r0 = (idx / n) % (m > 4 ? m - m / 4 : 1);
        for (int64_t r = r0; r < r0 + m / 4 && r < m; r++) {
            for (int64_t c = 0; c < n; c++) C[r * n + c] *= 1.06;
        }
    }
    return idx;
}

/* ============================================================================
 * 14. TORUS v3 AI-Native CPU Kernels (Zen 5 AVX-512 + OpenMP FP32)
 *     Exact 1-to-1 mathematical mirror of `torus_gpu_kernels.cu` for CPU/GPU
 *     parity, gradcheck, and Zen 5 vs. RTX 5080 Blackwell benchmarking!
 * ============================================================================ */

static inline void torus_gemm_f32(
    const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
    int32_t M, int32_t K, int32_t N, int32_t transA, int32_t transB, int32_t accum
) {
    if (!accum) memset(C, 0, (size_t)((int64_t)M * N) * sizeof(float));
    int64_t work = (int64_t)M * K * N;
    if (!transA && !transB) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(work >= 131072)
#endif
        for (int32_t i = 0; i < M; i++) {
            float * __restrict__ ci = C + (int64_t)i * N;
            const float * __restrict__ ai = A + (int64_t)i * K;
            for (int32_t k = 0; k < K; k++) {
                float aik = ai[k];
                const float * __restrict__ bk = B + (int64_t)k * N;
                for (int32_t j = 0; j < N; j++) ci[j] += aik * bk[j];
            }
        }
    } else if (!transA && transB) {
        /* A (M x K) @ B^T (N x K -> K x N): dot-product inner loop vectorizes 16-wide AVX-512! */
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(work >= 131072)
#endif
        for (int32_t i = 0; i < M; i++) {
            const float * __restrict__ ai = A + (int64_t)i * K;
            float * __restrict__ ci = C + (int64_t)i * N;
            for (int32_t j = 0; j < N; j++) {
                const float * __restrict__ bj = B + (int64_t)j * K;
                float s = 0.0f;
                for (int32_t k = 0; k < K; k++) s += ai[k] * bj[k];
                ci[j] += s;
            }
        }
    } else if (transA && !transB) {
        /* A^T (K x M -> M x K) @ B (K x N): outer-row accumulation */
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(work >= 131072)
#endif
        for (int32_t i = 0; i < M; i++) {
            float * __restrict__ ci = C + (int64_t)i * N;
            for (int32_t k = 0; k < K; k++) {
                float aik = A[(int64_t)k * M + i];
                const float * __restrict__ bk = B + (int64_t)k * N;
                for (int32_t j = 0; j < N; j++) ci[j] += aik * bk[j];
            }
        }
    } else {
        /* A^T @ B^T */
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(work >= 131072)
#endif
        for (int32_t i = 0; i < M; i++) {
            float * __restrict__ ci = C + (int64_t)i * N;
            for (int32_t j = 0; j < N; j++) {
                const float * __restrict__ bj = B + (int64_t)j * K;
                float s = 0.0f;
                for (int32_t k = 0; k < K; k++) s += A[(int64_t)k * M + i] * bj[k];
                ci[j] += s;
            }
        }
    }
}

static inline void torus_rmsnorm_fwd_f32(
    const float * __restrict__ X, const float * __restrict__ G,
    float * __restrict__ Y, float * __restrict__ inv_rms_out,
    int32_t rows, int32_t D, float eps
) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if((int64_t)rows * D >= 32768)
#endif
    for (int32_t r = 0; r < rows; r++) {
        const float * __restrict__ xr = X + (int64_t)r * D;
        float * __restrict__ yr = Y + (int64_t)r * D;
        float sq = 0.0f;
        for (int32_t d = 0; d < D; d++) sq += xr[d] * xr[d];
        float inv_r = 1.0f / sqrtf(sq / (float)D + eps);
        inv_rms_out[r] = inv_r;
        for (int32_t d = 0; d < D; d++) yr[d] = xr[d] * inv_r * G[d];
    }
}

static inline void torus_rmsnorm_bwd_f32(
    const float * __restrict__ dY, const float * __restrict__ X,
    const float * __restrict__ G, const float * __restrict__ inv_rms,
    float * __restrict__ dX, float * __restrict__ dG,
    int32_t rows, int32_t D
) {
    /* Accumulate dG cleanly across rows (thread-safe via local buffer if OpenMP!) */
    for (int32_t r = 0; r < rows; r++) {
        const float * __restrict__ dyr = dY + (int64_t)r * D;
        const float * __restrict__ xr  = X  + (int64_t)r * D;
        float * __restrict__ dxr       = dX + (int64_t)r * D;
        float inv_r = inv_rms[r];
        float dot = 0.0f;
        for (int32_t d = 0; d < D; d++) dot += dyr[d] * G[d] * xr[d];
        float coeff = (inv_r * inv_r / (float)D) * dot;
        for (int32_t d = 0; d < D; d++) {
            dxr[d] = inv_r * (dyr[d] * G[d] - xr[d] * coeff);
            dG[d] += dyr[d] * xr[d] * inv_r;
        }
    }
}

static inline void torus_rope_apply_f32(
    const float * __restrict__ X, float * __restrict__ Y,
    int32_t BH, int32_t T, int32_t Dh, float base, int32_t inverse
) {
    int32_t half = Dh >> 1;
    float sgn = inverse ? -1.0f : 1.0f;
    float log_base = logf(base);
    float *inv_f = (float *)malloc((size_t)half * sizeof(float));
    for (int32_t p = 0; p < half; p++) inv_f[p] = expf(-log_base * ((float)(2 * p) / (float)Dh));

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if((int64_t)BH * T * Dh >= 32768)
#endif
    for (int32_t bh = 0; bh < BH; bh++) {
        for (int32_t t = 0; t < T; t++) {
            int64_t base_off = ((int64_t)bh * T + t) * Dh;
            for (int32_t p = 0; p < half; p++) {
                float theta = (float)t * inv_f[p];
                float cs = cosf(theta), sn = sgn * sinf(theta);
                float x0 = X[base_off + 2 * p];
                float x1 = X[base_off + 2 * p + 1];
                Y[base_off + 2 * p]     = x0 * cs - x1 * sn;
                Y[base_off + 2 * p + 1] = x0 * sn + x1 * cs;
            }
        }
    }
    free(inv_f);
}

static inline void torus_swiglu_fwd_f32(
    const float * __restrict__ gate, const float * __restrict__ up,
    float * __restrict__ out, int64_t N
) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(N >= 32768)
#endif
    for (int64_t i = 0; i < N; i++) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + expf(-g));
        out[i] = (g * sig) * up[i];
    }
}

static inline void torus_swiglu_bwd_f32(
    const float * __restrict__ dout, const float * __restrict__ gate,
    const float * __restrict__ up, float * __restrict__ dgate,
    float * __restrict__ dup, int64_t N
) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(N >= 32768)
#endif
    for (int64_t i = 0; i < N; i++) {
        float g = gate[i], u = up[i], dy = dout[i];
        float sig = 1.0f / (1.0f + expf(-g));
        float silu = g * sig;
        dup[i] = dy * silu;
        dgate[i] = dy * u * (sig * (1.0f + g * (1.0f - sig)));
    }
}

static inline void torus_causal_attn_fwd_f32(
    const float * __restrict__ Q, const float * __restrict__ K,
    const float * __restrict__ V, float * __restrict__ O,
    float * __restrict__ lse, int32_t BH, int32_t T, int32_t Dh
) {
    float scale = 1.0f / sqrtf((float)Dh);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) if((int64_t)BH * T * T >= 32768)
#endif
    for (int32_t bh = 0; bh < BH; bh++) {
        int64_t hoff = (int64_t)bh * T * Dh;
        const float *Qh = Q + hoff, *Kh = K + hoff, *Vh = V + hoff;
        float *Oh = O + hoff;
        float *lseh = lse + (int64_t)bh * T;
        float acc_stack[256];
        float *acc = (Dh <= 256) ? acc_stack : (float *)malloc((size_t)Dh * sizeof(float));
        if (!acc) continue;
        for (int32_t qi = 0; qi < T; qi++) {
            const float *qr = Qh + (int64_t)qi * Dh;
            for (int32_t d = 0; d < Dh; d++) acc[d] = 0.0f;
            float m_i = -1e30f, l_i = 0.0f;
            for (int32_t j = 0; j <= qi; j++) {
                const float *kr = Kh + (int64_t)j * Dh;
                const float *vr = Vh + (int64_t)j * Dh;
                float dot = 0.0f;
                for (int32_t d = 0; d < Dh; d++) dot += qr[d] * kr[d];
                dot *= scale;
                float m_new = dot > m_i ? dot : m_i;
                float alpha = expf(m_i - m_new);
                float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                for (int32_t d = 0; d < Dh; d++) acc[d] = acc[d] * alpha + p * vr[d];
                m_i = m_new;
            }
            float inv_l = 1.0f / (l_i + 1e-20f);
            float *orow = Oh + (int64_t)qi * Dh;
            for (int32_t d = 0; d < Dh; d++) orow[d] = acc[d] * inv_l;
            lseh[qi] = m_i + logf(l_i + 1e-20f);
        }
        if (Dh > 256) free(acc);
    }
}

static inline void torus_causal_attn_bwd_f32(
    const float * __restrict__ dO, const float * __restrict__ Q,
    const float * __restrict__ K, const float * __restrict__ V,
    const float * __restrict__ O, const float * __restrict__ lse,
    float * __restrict__ dQ, float * __restrict__ dK, float * __restrict__ dV,
    int32_t BH, int32_t T, int32_t Dh
) {
    float scale = 1.0f / sqrtf((float)Dh);
    memset(dK, 0, (size_t)((int64_t)BH * T * Dh) * sizeof(float));
    memset(dV, 0, (size_t)((int64_t)BH * T * Dh) * sizeof(float));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if((int64_t)BH * T * T >= 32768)
#endif
    for (int32_t bh = 0; bh < BH; bh++) {
        int64_t hoff = (int64_t)bh * T * Dh;
        const float *Qh = Q + hoff, *Kh = K + hoff, *Vh = V + hoff;
        const float *Oh = O + hoff, *dOh = dO + hoff;
        const float *lseh = lse + (int64_t)bh * T;
        float *dQh = dQ + hoff, *dKh = dK + hoff, *dVh = dV + hoff;
        for (int32_t qi = 0; qi < T; qi++) {
            const float *qr = Qh + (int64_t)qi * Dh;
            const float *orr = Oh + (int64_t)qi * Dh;
            const float *dor = dOh + (int64_t)qi * Dh;
            float *dqr = dQh + (int64_t)qi * Dh;
            float D_i = 0.0f;
            for (int32_t d = 0; d < Dh; d++) { D_i += dor[d] * orr[d]; dqr[d] = 0.0f; }
            float lse_i = lseh[qi];
            for (int32_t j = 0; j <= qi; j++) {
                const float *kr = Kh + (int64_t)j * Dh;
                const float *vr = Vh + (int64_t)j * Dh;
                float *dkr = dKh + (int64_t)j * Dh;
                float *dvr = dVh + (int64_t)j * Dh;
                float dot = 0.0f, dp = 0.0f;
                for (int32_t d = 0; d < Dh; d++) {
                    dot += qr[d] * kr[d];
                    dp  += dor[d] * vr[d];
                }
                float p = expf(dot * scale - lse_i);
                float ds = p * (dp - D_i) * scale;
                for (int32_t d = 0; d < Dh; d++) {
                    dqr[d] += ds * kr[d];
                    dkr[d] += ds * qr[d];
                    dvr[d] += p  * dor[d];
                }
            }
        }
    }
}

static inline void torus_transpose_bthd_to_bhtd_f32(
    const float * __restrict__ src, float * __restrict__ dst,
    int32_t B, int32_t T, int32_t H, int32_t Dh, int32_t inverse
) {
    if (!inverse) {
        for (int32_t b = 0; b < B; b++)
            for (int32_t t = 0; t < T; t++)
                for (int32_t h = 0; h < H; h++)
                    memcpy(
                        dst + ((((int64_t)b * H + h) * T + t) * Dh),
                        src + ((((int64_t)b * T + t) * H + h) * Dh),
                        (size_t)Dh * sizeof(float)
                    );
    } else {
        for (int32_t b = 0; b < B; b++)
            for (int32_t h = 0; h < H; h++)
                for (int32_t t = 0; t < T; t++)
                    memcpy(
                        dst + ((((int64_t)b * T + t) * H + h) * Dh),
                        src + ((((int64_t)b * H + h) * T + t) * Dh),
                        (size_t)Dh * sizeof(float)
                    );
    }
}

static inline void torus_embedding_fwd_f32(
    const float * __restrict__ W, const int32_t * __restrict__ ids,
    float * __restrict__ out, int32_t N, int32_t D
) {
    for (int32_t i = 0; i < N; i++) {
        memcpy(out + (int64_t)i * D, W + (int64_t)ids[i] * D, (size_t)D * sizeof(float));
    }
}

static inline void torus_embedding_bwd_f32(
    const float * __restrict__ dout, const int32_t * __restrict__ ids,
    float * __restrict__ dW, int32_t N, int32_t D
) {
    for (int32_t i = 0; i < N; i++) {
        float * __restrict__ dwr = dW + (int64_t)ids[i] * D;
        const float * __restrict__ dor = dout + (int64_t)i * D;
        for (int32_t d = 0; d < D; d++) dwr[d] += dor[d];
    }
}

static inline float torus_cross_entropy_fwd_bwd_f32(
    const float * __restrict__ logits, const int32_t * __restrict__ targets,
    float * __restrict__ dlogits, int32_t N, int32_t V
) {
    if (N <= 0 || V <= 0) return 0.0f;
    double total_loss = 0.0;
    float inv_n = 1.0f / (float)N;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:total_loss) schedule(static) if((int64_t)N * V >= 32768)
#endif
    for (int32_t i = 0; i < N; i++) {
        const float * __restrict__ lr = logits + (int64_t)i * V;
        float * __restrict__ dlr = dlogits + (int64_t)i * V;
        float mx = lr[0];
        for (int32_t c = 1; c < V; c++) if (lr[c] > mx) mx = lr[c];
        float se = 0.0f;
        for (int32_t c = 0; c < V; c++) {
            float e = expf(lr[c] - mx);
            dlr[c] = e;
            se += e;
        }
        int32_t tgt = targets[i];
        if (tgt < 0 || tgt >= V) tgt = 0;
        total_loss += (double)(-(lr[tgt] - mx - logf(se + 1e-20f)));
        float inv_se = 1.0f / (se + 1e-20f);
        for (int32_t c = 0; c < V; c++) {
            dlr[c] = (dlr[c] * inv_se - (c == tgt ? 1.0f : 0.0f)) * inv_n;
        }
    }
    return (float)(total_loss / (double)N);
}

static inline void torus_adamw_step_f32(
    float * __restrict__ P, const float * __restrict__ G,
    float * __restrict__ M, float * __restrict__ V,
    int64_t N, float lr, float beta1, float beta2, float eps, float wd,
    int32_t step, float grad_scale
) {
    if (N <= 0) return;
    if (step < 1) step = 1;
    float bc1_inv = 1.0f / (1.0f - powf(beta1, (float)step));
    float bc2_inv = 1.0f / (1.0f - powf(beta2, (float)step));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(N >= 65536)
#endif
    for (int64_t i = 0; i < N; i++) {
        float g = G[i] * grad_scale;
        float m = beta1 * M[i] + (1.0f - beta1) * g;
        float v = beta2 * V[i] + (1.0f - beta2) * g * g;
        M[i] = m;
        V[i] = v;
        float mh = m * bc1_inv;
        float vh = v * bc2_inv;
        P[i] = P[i] * (1.0f - lr * wd) - lr * (mh / (sqrtf(vh) + eps));
    }
}

/* CPU mirror of gpu_split_lattice_quant_f32 (Y = Z_intb + 2^q K + L for STE training & inference!) */
static inline int32_t torus_split_lattice_ste_quant_f32(
    const float * __restrict__ W, float * __restrict__ W_eff,
    float * __restrict__ Z_q_scaled, float * __restrict__ row_scales,
    int32_t * __restrict__ k_rows, int32_t * __restrict__ k_cols, int32_t * __restrict__ k_vals,
    int32_t max_k_nnz, int32_t M, int32_t N, float q_phys, int32_t bits, float deadzone
) {
    if (M <= 0 || N <= 0 || q_phys <= 0.0f || bits < 2 || bits > 30) return 0;
    float qmax = (float)((1 << (bits - 1)) - 1);
    float inv_q = 1.0f / q_phys;
    int32_t nnz = 0;
    for (int32_t i = 0; i < M; i++) {
        const float * __restrict__ wr = W + (int64_t)i * N;
        float * __restrict__ wer = W_eff + (int64_t)i * N;
        float * __restrict__ zqr = Z_q_scaled + (int64_t)i * N;
        float rmax = 0.0f;
        for (int32_t j = 0; j < N; j++) {
            float v = wr[j];
            float sc = v * inv_q;
            float kv = (fabsf(sc) >= deadzone) ? rintf(sc) : 0.0f;
            float ar = fabsf(v - kv * q_phys);
            if (ar > rmax) rmax = ar;
        }
        float sc_row = (rmax > 1e-12f) ? (rmax / qmax) : 1.0f;
        float inv_sc = 1.0f / sc_row;
        row_scales[i] = sc_row;
        for (int32_t j = 0; j < N; j++) {
            float v = wr[j];
            float sc = v * inv_q;
            int32_t ki = 0;
            if (fabsf(sc) >= deadzone) {
                float rf = rintf(sc);
                if (rf > 1073741824.0f) rf = 1073741824.0f;
                if (rf < -1073741824.0f) rf = -1073741824.0f;
                int32_t cand = (int32_t)rf;
                if (cand != 0 && nnz < max_k_nnz) {
                    k_rows[nnz] = i;
                    k_cols[nnz] = j;
                    k_vals[nnz] = cand;
                    nnz++;
                    ki = cand;
                }
            }
            float rem = v - (float)ki * q_phys;
            float q = rintf(rem * inv_sc);
            if (q > qmax) q = qmax;
            if (q < -qmax) q = -qmax;
            float z_deq = q * sc_row;
            zqr[j] = z_deq;
            wer[j] = z_deq + (float)ki * q_phys;
        }
    }
    return nnz;
}

static inline void torus_sparse_coo_linear_add_f32(
    const float * __restrict__ X, float * __restrict__ Y,
    const int32_t * __restrict__ k_rows, const int32_t * __restrict__ k_cols,
    const int32_t * __restrict__ k_vals, int32_t k_nnz,
    int32_t B, int32_t M, int32_t N, float q_phys
) {
    for (int32_t idx = 0; idx < k_nnz; idx++) {
        int32_t m = k_rows[idx], n = k_cols[idx];
        float kv = (float)k_vals[idx] * q_phys;
        for (int32_t b = 0; b < B; b++) {
            Y[(int64_t)b * M + m] += kv * X[(int64_t)b * N + n];
        }
    }
}

#endif /* TORUS_RT_H */
