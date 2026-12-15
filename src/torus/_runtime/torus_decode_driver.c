/* ============================================================================
 * TORUS v3 Native C / CUDA-Graph Blackwell Decode Driver (torus_decode_driver.c)
 *
 * Eliminates 100% of Python ctypes per-kernel launch overhead (~220 launches/tok)
 * by capturing the entire 12-layer Transformer decode step into static `CUgraphExec`
 * graphs launched via a single `cuGraphLaunch` (~3 us) directly through `libcuda.so.1`!
 *
 * Zero CUDA SDK headers required — loads Driver API symbols via `dlopen("libcuda.so.1")`.
 * ============================================================================ */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef uint64_t CUdeviceptr;
typedef void *CUfunction;
typedef void *CUstream;
typedef void *CUgraph;
typedef void *CUgraphExec;

/* CUDA Driver API function pointers loaded dynamically from libcuda.so.1 */
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int smem, CUstream stream, void **params, void **extra
);
typedef CUresult (*fn_cuStreamCreate)(CUstream *phStream, unsigned int Flags);
typedef CUresult (*fn_cuStreamDestroy)(CUstream hStream);
typedef CUresult (*fn_cuStreamSynchronize)(CUstream hStream);
typedef CUresult (*fn_cuStreamBeginCapture)(CUstream hStream, int mode);
typedef CUresult (*fn_cuStreamEndCapture)(CUstream hStream, CUgraph *phGraph);
typedef CUresult (*fn_cuGraphInstantiateWithFlags)(CUgraphExec *phGraphExec, CUgraph hGraph, uint64_t flags);
typedef CUresult (*fn_cuGraphLaunch)(CUgraphExec hGraphExec, CUstream hStream);
typedef CUresult (*fn_cuGraphDestroy)(CUgraph hGraph);
typedef CUresult (*fn_cuGraphExecDestroy)(CUgraphExec hGraphExec);
typedef CUresult (*fn_cuMemcpyHtoD)(CUdeviceptr dst, const void *src, size_t bytes);
typedef CUresult (*fn_cuMemcpyHtoDAsync)(CUdeviceptr dst, const void *src, size_t bytes, CUstream stream);
typedef CUresult (*fn_cuMemcpyDtoHAsync)(void *dst, CUdeviceptr src, size_t bytes, CUstream stream);
typedef CUresult (*fn_cuMemHostAlloc)(void **pp, size_t bytes, unsigned int Flags);
typedef CUresult (*fn_cuMemFreeHost)(void *p);

typedef struct {
    void *lib;
    fn_cuLaunchKernel launch;
    fn_cuStreamCreate stream_create;
    fn_cuStreamDestroy stream_destroy;
    fn_cuStreamSynchronize stream_sync;
    fn_cuStreamBeginCapture begin_capture;
    fn_cuStreamEndCapture end_capture;
    fn_cuGraphInstantiateWithFlags graph_inst;
    fn_cuGraphLaunch graph_launch;
    fn_cuGraphDestroy graph_destroy;
    fn_cuGraphExecDestroy graph_exec_destroy;
    fn_cuMemcpyHtoD htod_sync;
    fn_cuMemcpyHtoDAsync htod_async;
    fn_cuMemcpyDtoHAsync dtoh_async;
    fn_cuMemHostAlloc host_alloc;
    fn_cuMemFreeHost host_free;
} CudaApi;

static CudaApi g_cu = {0};

static int ensure_cuda_api(void) {
    if (g_cu.lib != NULL) return 0;
    int owned = 0;
    void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!h) {
        h = dlopen("libcuda.so.1", RTLD_LAZY);
        owned = 1;
    }
    if (!h) return -1;
    g_cu.launch             = (fn_cuLaunchKernel)dlsym(h, "cuLaunchKernel");
    g_cu.stream_create      = (fn_cuStreamCreate)dlsym(h, "cuStreamCreate");
    g_cu.stream_destroy     = (fn_cuStreamDestroy)dlsym(h, "cuStreamDestroy_v2");
    g_cu.stream_sync        = (fn_cuStreamSynchronize)dlsym(h, "cuStreamSynchronize");
    g_cu.begin_capture      = (fn_cuStreamBeginCapture)dlsym(h, "cuStreamBeginCapture_v2");
    g_cu.end_capture        = (fn_cuStreamEndCapture)dlsym(h, "cuStreamEndCapture");
    g_cu.graph_inst         = (fn_cuGraphInstantiateWithFlags)dlsym(h, "cuGraphInstantiateWithFlags");
    g_cu.graph_launch       = (fn_cuGraphLaunch)dlsym(h, "cuGraphLaunch");
    g_cu.graph_destroy      = (fn_cuGraphDestroy)dlsym(h, "cuGraphDestroy");
    g_cu.graph_exec_destroy = (fn_cuGraphExecDestroy)dlsym(h, "cuGraphExecDestroy");
    g_cu.htod_sync          = (fn_cuMemcpyHtoD)dlsym(h, "cuMemcpyHtoD_v2");
    g_cu.htod_async         = (fn_cuMemcpyHtoDAsync)dlsym(h, "cuMemcpyHtoDAsync_v2");
    g_cu.dtoh_async         = (fn_cuMemcpyDtoHAsync)dlsym(h, "cuMemcpyDtoHAsync_v2");
    g_cu.host_alloc         = (fn_cuMemHostAlloc)dlsym(h, "cuMemHostAlloc");
    g_cu.host_free          = (fn_cuMemFreeHost)dlsym(h, "cuMemFreeHost");
    if (!g_cu.launch || !g_cu.stream_create || !g_cu.stream_sync ||
        !g_cu.htod_sync || !g_cu.htod_async || !g_cu.dtoh_async) {
        if (owned) dlclose(h);
        memset(&g_cu, 0, sizeof(g_cu));
        return -2;
    }
    g_cu.lib = h;
    return 0;
}

typedef struct {
    uint64_t w_ptr;
    uint64_t scales_ptr;
    uint64_t k_row_ptr;
    uint64_t k_col_val;
    float    q_phys;
    int32_t  has_k;
    int32_t  M;
    int32_t  K;
} TorusWeightDesc;

typedef struct {
    uint64_t norm1_w;
    uint64_t norm2_w;
    uint64_t q_norm_w;
    uint64_t k_norm_w;
    int32_t  qk_norm;
    int32_t  _pad;
    TorusWeightDesc wq, wk, wv, wo;
    TorusWeightDesc w_gate, w_up, w_down;
    uint64_t k_cache;
    uint64_t v_cache;
} TorusLayerDesc;

typedef struct {
    /* Kernel CUfunction handles */
    CUfunction fn_embed;
    CUfunction fn_rmsnorm;
    CUfunction fn_fp32_gemv;
    CUfunction fn_packed_gemv;
    CUfunction fn_fp32_qkv;
    CUfunction fn_packed_qkv;
    CUfunction fn_qk_rope_kv;
    CUfunction fn_kv_attn;
    CUfunction fn_fp32_swiglu;
    CUfunction fn_packed_swiglu;
    CUfunction fn_argmax;

    /* Model dimensions & mode */
    int32_t n_layers;
    int32_t D;
    int32_t Hid;
    int32_t H;
    int32_t Dh;
    int32_t V;
    int32_t max_T;
    int32_t is_packed;

    /* Global & scratch device pointers */
    uint64_t tok_emb;
    uint64_t norm_f_w;
    uint64_t lm_head_w;
    uint64_t x, h, qkv, q_rot, attn, act, logits;
    uint64_t inv_rms1;
    uint64_t d_state;     /* int32[4]: {tok_id, pos, burst_idx, 0} */
    uint64_t d_out_toks;  /* int32[max_T] */

    TorusLayerDesc *layers;

    CUstream    stream;
    CUgraphExec step_exec;
    CUgraphExec greedy_exec;
    int32_t    *h_state_pinned; /* 16-byte pinned staging buffer for async HtoD (fallback: sync HtoD) */
    int32_t     use_graph;
} TorusDecodeCtx;

static inline CUresult write_state(const TorusDecodeCtx *c, int32_t tok_id, int32_t pos, int32_t step_idx) {
    if (c->h_state_pinned != NULL) {
        c->h_state_pinned[0] = tok_id;
        c->h_state_pinned[1] = pos;
        c->h_state_pinned[2] = step_idx;
        c->h_state_pinned[3] = 0;
        return g_cu.htod_async(c->d_state, c->h_state_pinned, 4 * sizeof(int32_t), c->stream);
    }
    int32_t st[4] = {tok_id, pos, step_idx, 0};
    return g_cu.htod_sync(c->d_state, st, sizeof(st));
}

static inline unsigned int cdiv(int32_t a, int32_t b) {
    return (unsigned int)((a + b - 1) / b);
}

static CUresult emit_gemv(
    const TorusDecodeCtx *c, const TorusWeightDesc *w, uint64_t x_ptr, uint64_t y_ptr, int32_t accum
) {
    if (c->is_packed) {
        uint64_t wp = w->w_ptr, sc = w->scales_ptr, rp = w->k_row_ptr, cv = w->k_col_val;
        uint64_t xp = x_ptr, yp = y_ptr;
        int32_t M = w->M, K = w->K, hk = w->has_k, ac = accum;
        float qp = w->q_phys;
        void *args[] = {&wp, &sc, &rp, &cv, &xp, &yp, &M, &K, &qp, &hk, &ac};
        return g_cu.launch(c->fn_packed_gemv, cdiv(M, 4), 1, 1, 128, 1, 1, 0, c->stream, args, NULL);
    } else {
        uint64_t wp = w->w_ptr, xp = x_ptr, yp = y_ptr;
        int32_t M = w->M, K = w->K, ac = accum;
        void *args[] = {&wp, &xp, &yp, &M, &K, &ac};
        return g_cu.launch(c->fn_fp32_gemv, cdiv(M, 4), 1, 1, 128, 1, 1, 0, c->stream, args, NULL);
    }
}

static CUresult emit_qkv(const TorusDecodeCtx *c, const TorusLayerDesc *lay) {
    int32_t D = c->D;
    uint64_t hp = c->h, qp_out = c->qkv;
    if (c->is_packed) {
        uint64_t wq = lay->wq.w_ptr, sq = lay->wq.scales_ptr, qrp = lay->wq.k_row_ptr, qcv = lay->wq.k_col_val;
        float qpq = lay->wq.q_phys; int32_t hkq = lay->wq.has_k;
        uint64_t wk = lay->wk.w_ptr, sk = lay->wk.scales_ptr, krp = lay->wk.k_row_ptr, kcv = lay->wk.k_col_val;
        float qpk = lay->wk.q_phys; int32_t hkk = lay->wk.has_k;
        uint64_t wv = lay->wv.w_ptr, sv = lay->wv.scales_ptr, vrp = lay->wv.k_row_ptr, vcv = lay->wv.k_col_val;
        float qpv = lay->wv.q_phys; int32_t hkv = lay->wv.has_k;
        void *args[] = {
            &wq, &sq, &qrp, &qcv, &qpq, &hkq,
            &wk, &sk, &krp, &kcv, &qpk, &hkk,
            &wv, &sv, &vrp, &vcv, &qpv, &hkv,
            &hp, &qp_out, &D
        };
        return g_cu.launch(c->fn_packed_qkv, cdiv(3 * D, 4), 1, 1, 128, 1, 1, 0, c->stream, args, NULL);
    } else {
        uint64_t wq = lay->wq.w_ptr, wk = lay->wk.w_ptr, wv = lay->wv.w_ptr;
        void *args[] = {&wq, &wk, &wv, &hp, &qp_out, &D};
        return g_cu.launch(c->fn_fp32_qkv, cdiv(3 * D, 4), 1, 1, 128, 1, 1, 0, c->stream, args, NULL);
    }
}

static CUresult emit_swiglu_mlp(const TorusDecodeCtx *c, const TorusLayerDesc *lay) {
    int32_t M = c->Hid, K = c->D;
    uint64_t hp = c->h, ap = c->act;
    if (c->is_packed) {
        uint64_t wg = lay->w_gate.w_ptr, sg = lay->w_gate.scales_ptr, grp = lay->w_gate.k_row_ptr, gcv = lay->w_gate.k_col_val;
        float qpg = lay->w_gate.q_phys; int32_t hkg = lay->w_gate.has_k;
        uint64_t wu = lay->w_up.w_ptr, su = lay->w_up.scales_ptr, urp = lay->w_up.k_row_ptr, ucv = lay->w_up.k_col_val;
        float qpu = lay->w_up.q_phys; int32_t hku = lay->w_up.has_k;
        void *args[] = {
            &wg, &sg, &grp, &gcv, &qpg, &hkg,
            &wu, &su, &urp, &ucv, &qpu, &hku,
            &hp, &ap, &M, &K
        };
        return g_cu.launch(c->fn_packed_swiglu, cdiv(M, 4), 1, 1, 128, 1, 1, 0, c->stream, args, NULL);
    } else {
        uint64_t wg = lay->w_gate.w_ptr, wu = lay->w_up.w_ptr;
        void *args[] = {&wg, &wu, &hp, &ap, &M, &K};
        return g_cu.launch(c->fn_fp32_swiglu, cdiv(M, 4), 1, 1, 128, 1, 1, 0, c->stream, args, NULL);
    }
}

static CUresult emit_decode_pass(const TorusDecodeCtx *c, int with_argmax) {
    CUresult rc = 0;
    int32_t D = c->D, H = c->H, Dh = c->Dh, V = c->V, max_T = c->max_T;
    float eps = 1e-6f, base = 10000.0f, attn_scale = 1.0f / sqrtf((float)Dh);
    int32_t rows1 = 1, acc0 = 0;

    /* 1. On-GPU indirect embedding lookup: x = tok_emb[d_state[0]] */
    {
        uint64_t w = c->tok_emb, st = c->d_state, out = c->x;
        void *args[] = {&w, &st, &out, &D};
        if ((rc = g_cu.launch(c->fn_embed, cdiv(D, 256), 1, 1, 256, 1, 1, 0, c->stream, args, NULL)) != 0) return rc;
    }

    /* 2. All Transformer layers (ONLY 8 fused launches/layer instead of 18!) */
    for (int i = 0; i < c->n_layers; i++) {
        const TorusLayerDesc *lay = &c->layers[i];

        /* (1) Pre-RMSNorm 1 */
        {
            uint64_t xp = c->x, nw = lay->norm1_w, hp = c->h, ir = c->inv_rms1;
            void *args[] = {&xp, &nw, &hp, &ir, &rows1, &D, &eps};
            if ((rc = g_cu.launch(c->fn_rmsnorm, 1, 1, 1, 256, 1, 1, 0, c->stream, args, NULL)) != 0) return rc;
        }
        /* (2) Fused QKV GEMV */
        if ((rc = emit_qkv(c, lay)) != 0) return rc;

        /* (3) Fused QK-RMSNorm + Indirect RoPE + Indirect KV-Cache Append (replaces 5 kernels!) */
        {
            uint64_t qp = c->qkv, qnw = lay->q_norm_w, knw = lay->k_norm_w;
            uint64_t qro = c->q_rot, kc = lay->k_cache, vc = lay->v_cache, st = c->d_state;
            int32_t qkn = lay->qk_norm;
            void *args[] = {&qp, &qnw, &knw, &qro, &kc, &vc, &H, &Dh, &max_T, &qkn, &st, &base};
            if ((rc = g_cu.launch(c->fn_qk_rope_kv, (unsigned int)H, 1, 1, 64, 1, 1, 0, c->stream, args, NULL)) != 0) return rc;
        }

        /* (4) 8-Warp Split-KV Flash-Decoding */
        {
            uint64_t qr = c->q_rot, kc = lay->k_cache, vc = lay->v_cache, ao = c->attn, st = c->d_state;
            void *da[] = {&qr, &kc, &vc, &ao, &H, &max_T, &st, &Dh, &attn_scale};
            if ((rc = g_cu.launch(c->fn_kv_attn, (unsigned int)H, 1, 1, 256, 1, 1, 0, c->stream, da, NULL)) != 0) return rc;
        }

        /* (5) Fused Wo GEMV + Residual Add (`x += Wo @ attn`) */
        if ((rc = emit_gemv(c, &lay->wo, c->attn, c->x, 1)) != 0) return rc;

        /* (6) Pre-RMSNorm 2 */
        {
            uint64_t xp = c->x, nw = lay->norm2_w, hp = c->h, ir = c->inv_rms1;
            void *args[] = {&xp, &nw, &hp, &ir, &rows1, &D, &eps};
            if ((rc = g_cu.launch(c->fn_rmsnorm, 1, 1, 1, 256, 1, 1, 0, c->stream, args, NULL)) != 0) return rc;
        }
        /* (7) Fused Gate + Up + SwiGLU GEMV */
        if ((rc = emit_swiglu_mlp(c, lay)) != 0) return rc;

        /* (8) Fused W_down GEMV + Residual Add (`x += W_down @ act`) */
        if ((rc = emit_gemv(c, &lay->w_down, c->act, c->x, 1)) != 0) return rc;
    }

    /* 3. Final RMSNorm + FP32 LM Head */
    {
        uint64_t xp = c->x, nw = c->norm_f_w, hp = c->h, ir = c->inv_rms1;
        void *args[] = {&xp, &nw, &hp, &ir, &rows1, &D, &eps};
        if ((rc = g_cu.launch(c->fn_rmsnorm, 1, 1, 1, 256, 1, 1, 0, c->stream, args, NULL)) != 0) return rc;
    }
    {
        uint64_t lw = c->lm_head_w, hp = c->h, lg = c->logits;
        void *args[] = {&lw, &hp, &lg, &V, &D, &acc0};
        if ((rc = g_cu.launch(c->fn_fp32_gemv, cdiv(V, 4), 1, 1, 128, 1, 1, 0, c->stream, args, NULL)) != 0) return rc;
    }

    /* 4. Optional on-GPU greedy argmax + state advance */
    if (with_argmax) {
        uint64_t lg = c->logits, st = c->d_state, ot = c->d_out_toks;
        void *args[] = {&lg, &st, &ot, &V, &max_T};
        if ((rc = g_cu.launch(c->fn_argmax, 1, 1, 1, 256, 1, 1, 0, c->stream, args, NULL)) != 0) return rc;
    }
    return 0;
}

static int capture_graph(TorusDecodeCtx *c, int with_argmax, CUgraphExec *out_exec) {
    if (!g_cu.begin_capture || !g_cu.end_capture || !g_cu.graph_inst || !g_cu.graph_launch ||
        !g_cu.graph_destroy || !g_cu.graph_exec_destroy) return -1;
    CUgraph graph = NULL;
    CUresult rc = g_cu.stream_sync(c->stream);
    if (rc != 0) return rc;
    /* CU_STREAM_CAPTURE_MODE_RELAXED = 2 (safe even if host does unrelated work) */
    rc = g_cu.begin_capture(c->stream, 2);
    if (rc != 0) return rc;
    rc = emit_decode_pass(c, with_argmax);
    CUresult rc_end = g_cu.end_capture(c->stream, &graph);
    if (rc != 0 || rc_end != 0 || graph == NULL) {
        if (graph && g_cu.graph_destroy) g_cu.graph_destroy(graph);
        return (rc != 0) ? rc : (rc_end != 0 ? rc_end : -2);
    }
    rc = g_cu.graph_inst(out_exec, graph, 0);
    g_cu.graph_destroy(graph);
    return rc;
}

/* ---- Exported C API called by torus/infer.py ---- */

void *torus_decode_create(
    const void *fn_ptrs_11[11],
    const int32_t dims_8[8],
    const uint64_t scratch_13[13],
    const TorusLayerDesc *layers,
    int32_t enable_graph
) {
    if (!fn_ptrs_11 || !dims_8 || !scratch_13 || !layers) return NULL;
    for (int i = 0; i < 11; i++) {
        if (!fn_ptrs_11[i]) return NULL;
    }
    int32_t n_layers  = dims_8[0];
    int32_t D         = dims_8[1];
    int32_t Hid       = dims_8[2];
    int32_t H         = dims_8[3];
    int32_t Dh        = dims_8[4];
    int32_t V         = dims_8[5];
    int32_t max_T     = dims_8[6];
    int32_t is_packed = dims_8[7];
    if (n_layers <= 0 || D <= 0 || Hid <= 0 || H <= 0 || Dh <= 0 || V <= 0 || max_T <= 0) return NULL;
    if (H * Dh != D || Dh > 128 || (Dh & 1) != 0) return NULL;
    if (is_packed && (((D & 1) != 0) || ((Hid & 1) != 0))) return NULL;

    if (ensure_cuda_api() != 0) return NULL;
    TorusDecodeCtx *c = (TorusDecodeCtx *)calloc(1, sizeof(TorusDecodeCtx));
    if (!c) return NULL;

    c->fn_embed         = (CUfunction)fn_ptrs_11[0];
    c->fn_rmsnorm       = (CUfunction)fn_ptrs_11[1];
    c->fn_fp32_gemv     = (CUfunction)fn_ptrs_11[2];
    c->fn_packed_gemv   = (CUfunction)fn_ptrs_11[3];
    c->fn_fp32_qkv      = (CUfunction)fn_ptrs_11[4];
    c->fn_packed_qkv    = (CUfunction)fn_ptrs_11[5];
    c->fn_qk_rope_kv    = (CUfunction)fn_ptrs_11[6];
    c->fn_kv_attn       = (CUfunction)fn_ptrs_11[7];
    c->fn_fp32_swiglu   = (CUfunction)fn_ptrs_11[8];
    c->fn_packed_swiglu = (CUfunction)fn_ptrs_11[9];
    c->fn_argmax        = (CUfunction)fn_ptrs_11[10];

    c->n_layers  = n_layers;
    c->D         = D;
    c->Hid       = Hid;
    c->H         = H;
    c->Dh        = Dh;
    c->V         = V;
    c->max_T     = max_T;
    c->is_packed = is_packed;

    c->tok_emb    = scratch_13[0];
    c->norm_f_w   = scratch_13[1];
    c->lm_head_w  = scratch_13[2];
    c->x          = scratch_13[3];
    c->h          = scratch_13[4];
    c->qkv        = scratch_13[5];
    c->q_rot      = scratch_13[6];
    c->attn       = scratch_13[7];
    c->act        = scratch_13[8];
    c->logits     = scratch_13[9];
    c->inv_rms1   = scratch_13[10];
    c->d_state    = scratch_13[11];
    c->d_out_toks = scratch_13[12];

    c->layers = (TorusLayerDesc *)malloc((size_t)c->n_layers * sizeof(TorusLayerDesc));
    if (!c->layers) { free(c); return NULL; }
    memcpy(c->layers, layers, (size_t)c->n_layers * sizeof(TorusLayerDesc));

    if (g_cu.stream_create(&c->stream, 0) != 0) {
        free(c->layers); free(c); return NULL;
    }

    if (g_cu.host_alloc && g_cu.host_free) {
        void *hp = NULL;
        if (g_cu.host_alloc(&hp, 4 * sizeof(int32_t), 0) == 0 && hp != NULL) {
            c->h_state_pinned = (int32_t *)hp;
        }
    }

    c->use_graph = 0;
    if (enable_graph) {
        int rc1 = capture_graph(c, 0, &c->step_exec);
        int rc2 = capture_graph(c, 1, &c->greedy_exec);
        if (rc1 == 0 && rc2 == 0) {
            c->use_graph = 1;
        } else {
            if (c->step_exec && g_cu.graph_exec_destroy) { g_cu.graph_exec_destroy(c->step_exec); c->step_exec = NULL; }
            if (c->greedy_exec && g_cu.graph_exec_destroy) { g_cu.graph_exec_destroy(c->greedy_exec); c->greedy_exec = NULL; }
        }
    }
    return c;
}

int32_t torus_decode_using_graph(const void *handle) {
    const TorusDecodeCtx *c = (const TorusDecodeCtx *)handle;
    return c ? c->use_graph : 0;
}

void torus_decode_destroy(void *handle) {
    TorusDecodeCtx *c = (TorusDecodeCtx *)handle;
    if (!c) return;
    if (c->stream && g_cu.stream_sync) g_cu.stream_sync(c->stream);
    if (c->step_exec && g_cu.graph_exec_destroy) g_cu.graph_exec_destroy(c->step_exec);
    if (c->greedy_exec && g_cu.graph_exec_destroy) g_cu.graph_exec_destroy(c->greedy_exec);
    if (c->stream && g_cu.stream_destroy) g_cu.stream_destroy(c->stream);
    if (c->h_state_pinned && g_cu.host_free) g_cu.host_free(c->h_state_pinned);
    free(c->layers);
    free(c);
}

int32_t torus_decode_step(void *handle, int32_t token_id, int32_t pos, float *host_logits_out) {
    TorusDecodeCtx *c = (TorusDecodeCtx *)handle;
    if (!c || token_id < 0 || token_id >= c->V || pos < 0 || pos >= c->max_T) return -1;
    CUresult rc = write_state(c, token_id, pos, 0);
    if (rc != 0) return rc;
    if (c->use_graph && c->step_exec) {
        rc = g_cu.graph_launch(c->step_exec, c->stream);
    } else {
        rc = emit_decode_pass(c, 0);
    }
    if (rc != 0) return rc;
    if (host_logits_out != NULL) {
        rc = g_cu.dtoh_async(host_logits_out, c->logits, (size_t)c->V * sizeof(float), c->stream);
        if (rc != 0) return rc;
        rc = g_cu.stream_sync(c->stream);
    }
    return rc;
}

int32_t torus_decode_prefill(
    void *handle, const int32_t *toks, int32_t n_toks, int32_t start_pos, float *host_logits_last
) {
    TorusDecodeCtx *c = (TorusDecodeCtx *)handle;
    if (!c || !toks || n_toks <= 0 || start_pos < 0 || start_pos + n_toks > c->max_T) return -1;
    for (int32_t i = 0; i < n_toks; i++) {
        if (toks[i] < 0 || toks[i] >= c->V) return -1;
        /* Use sync HtoD inside multi-token loop so h_state_pinned is never overwritten mid-DMA */
        int32_t st[4] = {toks[i], start_pos + i, 0, 0};
        CUresult rc = g_cu.htod_sync(c->d_state, st, sizeof(st));
        if (rc != 0) return rc;
        if (c->use_graph && c->step_exec) {
            rc = g_cu.graph_launch(c->step_exec, c->stream);
        } else {
            rc = emit_decode_pass(c, 0);
        }
        if (rc != 0) return rc;
    }
    if (host_logits_last != NULL) {
        CUresult rc = g_cu.dtoh_async(host_logits_last, c->logits, (size_t)c->V * sizeof(float), c->stream);
        if (rc != 0) return rc;
    }
    return g_cu.stream_sync(c->stream);
}

int32_t torus_decode_greedy_burst(
    void *handle, int32_t start_tok, int32_t start_pos, int32_t n_tokens, int32_t *host_toks_out
) {
    TorusDecodeCtx *c = (TorusDecodeCtx *)handle;
    if (!c || !host_toks_out) return -1;
    if (n_tokens <= 0) return 0;
    if (start_tok < 0 || start_tok >= c->V || start_pos < 0 || start_pos >= c->max_T || n_tokens > c->max_T) return -1;
    CUresult rc = write_state(c, start_tok, start_pos, 0);
    if (rc != 0) return rc;
    for (int32_t i = 0; i < n_tokens; i++) {
        if (c->use_graph && c->greedy_exec) {
            rc = g_cu.graph_launch(c->greedy_exec, c->stream);
        } else {
            rc = emit_decode_pass(c, 1);
        }
        if (rc != 0) return rc;
    }
    rc = g_cu.dtoh_async(host_toks_out, c->d_out_toks, (size_t)n_tokens * sizeof(int32_t), c->stream);
    if (rc != 0) return rc;
    return g_cu.stream_sync(c->stream);
}
