/* ============================================================================
 * TORUS Native C / CUDA-Graph HF/GQA Decode Driver (torus_hf_decode.c)
 *
 * Captures an entire L-layer GQA Transformer decode step (Qwen2.5 / Llama-3)
 * into static `CUgraphExec` graphs via `libcuda.so.1` (zero CUDA SDK headers):
 *   mode = 0 : BF16 weights (exact reference)
 *   mode = 1 : Split-Lattice INT4 + CSR 2^q K (also covers per-row RTN when has_k=0)
 *   mode = 2 : Grouped-INT4 (symmetric/asymmetric, BF16 scales/zeros)
 * Embeddings, LM head, and KV-cache are stored in BF16.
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
} HfCudaApi;

static HfCudaApi g_hcu = {0};

static int hf_ensure_cuda(void) {
    if (g_hcu.lib != NULL) return 0;
    int owned = 0;
    void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!h) { h = dlopen("libcuda.so.1", RTLD_LAZY); owned = 1; }
    if (!h) return -1;
    g_hcu.launch             = (fn_cuLaunchKernel)dlsym(h, "cuLaunchKernel");
    g_hcu.stream_create      = (fn_cuStreamCreate)dlsym(h, "cuStreamCreate");
    g_hcu.stream_destroy     = (fn_cuStreamDestroy)dlsym(h, "cuStreamDestroy_v2");
    g_hcu.stream_sync        = (fn_cuStreamSynchronize)dlsym(h, "cuStreamSynchronize");
    g_hcu.begin_capture      = (fn_cuStreamBeginCapture)dlsym(h, "cuStreamBeginCapture_v2");
    g_hcu.end_capture        = (fn_cuStreamEndCapture)dlsym(h, "cuStreamEndCapture");
    g_hcu.graph_inst         = (fn_cuGraphInstantiateWithFlags)dlsym(h, "cuGraphInstantiateWithFlags");
    g_hcu.graph_launch       = (fn_cuGraphLaunch)dlsym(h, "cuGraphLaunch");
    g_hcu.graph_destroy      = (fn_cuGraphDestroy)dlsym(h, "cuGraphDestroy");
    g_hcu.graph_exec_destroy = (fn_cuGraphExecDestroy)dlsym(h, "cuGraphExecDestroy");
    g_hcu.htod_sync          = (fn_cuMemcpyHtoD)dlsym(h, "cuMemcpyHtoD_v2");
    g_hcu.htod_async         = (fn_cuMemcpyHtoDAsync)dlsym(h, "cuMemcpyHtoDAsync_v2");
    g_hcu.dtoh_async         = (fn_cuMemcpyDtoHAsync)dlsym(h, "cuMemcpyDtoHAsync_v2");
    g_hcu.host_alloc         = (fn_cuMemHostAlloc)dlsym(h, "cuMemHostAlloc");
    g_hcu.host_free          = (fn_cuMemFreeHost)dlsym(h, "cuMemFreeHost");
    if (!g_hcu.launch || !g_hcu.stream_create || !g_hcu.stream_sync ||
        !g_hcu.htod_sync || !g_hcu.htod_async || !g_hcu.dtoh_async) {
        if (owned) dlclose(h);
        memset(&g_hcu, 0, sizeof(g_hcu));
        return -2;
    }
    g_hcu.lib = h;
    return 0;
}

typedef struct {
    uint64_t w_ptr;       /* BF16 (0), packed INT4 (1/2/4), INT8 (3), lo2 (4/3b), lo4 (5) */
    uint64_t scales_ptr;  /* FP32 (1) or FP16 (2/3/4/5) */
    uint64_t aux1_ptr;    /* k_row_ptr (1), zeros (2, 4/2b), w_hi1 (4/3b), w_hi2 (5) */
    uint64_t aux2_ptr;    /* k_col_val (1), k_row_ptr (4) */
    uint64_t aux3_ptr;    /* k_tile_cnt (4) */
    uint64_t aux4_ptr;    /* k_entries (4) */
    uint64_t aux5_ptr;    /* k_q_exp (4) */
    uint64_t hot_ptr;     /* hot_tiles (n_hot, 4) uint32 for straggler rows (4) */
    uint64_t bias_ptr;    /* optional FP32 bias (0 if none) */
    float    q_phys;      /* mode 1 */
    int32_t  flag;        /* has_k (1), has_zero (2), bits|(tile_u16<<4)|(has_k<<8)|(hz<<12)|(hot_thresh<<16) (4) */
    int32_t  M;
    int32_t  K;
    int32_t  group_size;  /* mode 2/3/4/5 */
    int32_t  mode;        /* 0=bf16, 1=sl_int4, 2=grouped_int4, 3=q8_0, 4=sl_v2, 5=q6_0 */
    int32_t  n_hot_tiles; /* mode 4 */
    int32_t  _pad;
} HfWeightDesc;

typedef struct {
    uint64_t norm1_w;
    uint64_t norm2_w;
    HfWeightDesc wq, wk, wv, wo;
    HfWeightDesc w_gate, w_up, w_down;
    uint64_t k_cache;     /* BF16 (H_kv, max_T, Dh) [kv_mode=0] or k_sink (H_kv, 4, Dh) [kv_mode>0] */
    uint64_t v_cache;     /* BF16 (H_kv, max_T, Dh) [kv_mode=0] or v_sink (H_kv, 4, Dh) [kv_mode>0] */
    uint64_t k_tail;      /* BF16 (H_kv, 128, Dh) [kv_mode>0] */
    uint64_t v_tail;      /* BF16 (H_kv, 128, Dh) [kv_mode>0] */
    uint64_t kv_ptrs[12]; /* kv_mode=1: [kd,km,vd,vm]; kv_mode=2: [Uk,Vk,Sk,kc,ke,kq,Uv,Vv,Sv,vc,ve,vq] */
    uint64_t hot_swiglu_rows; /* optional uint32[n_hot_swiglu_rows] */
    int32_t  n_hot_swiglu_rows;
    int32_t  _pad;
} HfLayerDesc;

typedef struct {
    CUfunction fn_embed_bf16;
    CUfunction fn_embed_grp4;
    CUfunction fn_embed_q8;
    CUfunction fn_embed_q6;
    CUfunction fn_rmsnorm;
    CUfunction fn_add_bias;
    CUfunction fn_bf16_gemv;
    CUfunction fn_bf16_swiglu;
    CUfunction fn_sl_gemv;
    CUfunction fn_sl_swiglu;
    CUfunction fn_grp_gemv;
    CUfunction fn_grp_swiglu;
    CUfunction fn_q8_gemv;
    CUfunction fn_q6_gemv;
    CUfunction fn_slv2_4_gemv;
    CUfunction fn_slv2_4_swiglu;
    CUfunction fn_slv2_3_gemv;
    CUfunction fn_slv2_3_swiglu;
    CUfunction fn_slv2_2_gemv;
    CUfunction fn_slv2_2_swiglu;
    CUfunction fn_slv2_hot_add;
    CUfunction fn_slv2_hot_swiglu;
    CUfunction fn_rope_kv;
    CUfunction fn_gqa_s1;
    CUfunction fn_gqa_s2;
    CUfunction fn_argmax;
    CUfunction fn_rope_kv_st;
    CUfunction fn_gqa_s1_kivi;
    CUfunction fn_kv_kivi_retire;
    CUfunction fn_gqa_s1_fact;
    CUfunction fn_kv_fact_retire;

    int32_t n_layers, D, Hid, H, H_kv, Dh, V, max_T, num_splits;
    int32_t kv_mode, k_bits, k_gs, v_bits, v_gs, kv_rank, kv_sp_max, max_blocks;
    float   rms_eps;

    HfWeightDesc tok_emb;
    uint64_t norm_f_w;
    HfWeightDesc lm_head;
    uint64_t cos_tab, sin_tab;
    uint64_t partial_m, partial_l, partial_o;
    uint64_t x, h, q_buf, k_buf, v_buf, attn, act, logits, hot_gu;
    uint64_t inv_rms1, d_state, d_out_toks;

    HfLayerDesc *layers;
    CUstream    stream;
    CUgraphExec step_exec;
    CUgraphExec greedy_exec;
    int32_t    *h_state_pinned;
    int32_t     use_graph;
} HfDecodeCtx;

static inline unsigned int hf_cdiv(int32_t a, int32_t b) {
    return (unsigned int)((a + b - 1) / b);
}

static inline CUresult hf_write_state(const HfDecodeCtx *c, int32_t tok, int32_t pos, int32_t step) {
    if (c->h_state_pinned) {
        c->h_state_pinned[0] = tok;
        c->h_state_pinned[1] = pos;
        c->h_state_pinned[2] = step;
        c->h_state_pinned[3] = 0;
        return g_hcu.htod_async(c->d_state, c->h_state_pinned, 16, c->stream);
    }
    int32_t st[4] = {tok, pos, step, 0};
    return g_hcu.htod_sync(c->d_state, st, 16);
}

static CUresult hf_emit_gemv(const HfDecodeCtx *c, const HfWeightDesc *w, uint64_t x_ptr, uint64_t y_ptr, int32_t accum) {
    CUresult rc = 0;
    int32_t M = w->M, K = w->K, ac = accum;
    uint64_t xp = x_ptr, yp = y_ptr;
    if (w->mode == 0) {
        uint64_t wp = w->w_ptr, bp = w->bias_ptr;
        void *a[] = {&wp, &bp, &xp, &yp, &M, &K, &ac};
        return g_hcu.launch(c->fn_bf16_gemv, hf_cdiv(M, 4), 1, 1, 128, 1, 1, 0, c->stream, a, NULL);
    } else if (w->mode == 1) {
        uint64_t wp = w->w_ptr, sc = w->scales_ptr, rp = w->aux1_ptr, cv = w->aux2_ptr;
        float qp = w->q_phys; int32_t hk = w->flag;
        void *a[] = {&wp, &sc, &rp, &cv, &xp, &yp, &M, &K, &qp, &hk, &ac};
        if ((rc = g_hcu.launch(c->fn_sl_gemv, hf_cdiv(M, 4), 1, 1, 128, 1, 1, 0, c->stream, a, NULL)) != 0) return rc;
        if (w->bias_ptr != 0) {
            uint64_t bp = w->bias_ptr; int32_t T1 = 1;
            void *ba[] = {&yp, &bp, &T1, &M};
            rc = g_hcu.launch(c->fn_add_bias, hf_cdiv(M, 256), 1, 1, 256, 1, 1, 0, c->stream, ba, NULL);
        }
        return rc;
    } else if (w->mode == 2) {
        uint64_t wp = w->w_ptr, sc = w->scales_ptr, zp = w->aux1_ptr, bp = w->bias_ptr;
        int32_t gs = w->group_size, hz = w->flag;
        void *a[] = {&wp, &sc, &zp, &bp, &xp, &yp, &M, &K, &gs, &hz, &ac};
        return g_hcu.launch(c->fn_grp_gemv, hf_cdiv(M, 4), 1, 1, 128, 1, 1, 0, c->stream, a, NULL);
    } else if (w->mode == 3) {
        uint64_t wp = w->w_ptr, sc = w->scales_ptr, bp = w->bias_ptr;
        int32_t gs = w->group_size;
        void *a[] = {&wp, &sc, &bp, &xp, &yp, &M, &K, &gs, &ac};
        return g_hcu.launch(c->fn_q8_gemv, hf_cdiv(M, 4), 1, 1, 128, 1, 1, 0, c->stream, a, NULL);
    } else if (w->mode == 5) {
        uint64_t lo = w->w_ptr, hi = w->aux1_ptr, sc = w->scales_ptr, bp = w->bias_ptr;
        int32_t gs = w->group_size;
        void *a[] = {&lo, &hi, &sc, &bp, &xp, &yp, &M, &K, &gs, &ac};
        return g_hcu.launch(c->fn_q6_gemv, hf_cdiv(M, 4), 1, 1, 128, 1, 1, 0, c->stream, a, NULL);
    } else {
        /* mode == 4: Split-Lattice v2 (INT4 / INT3 / INT2 + u16k8 CSR) */
        int32_t bits = w->flag & 0xF, gs = w->group_size, fl = w->flag, nh = w->n_hot_tiles;
        uint64_t wp = w->w_ptr, sc = w->scales_ptr, ax1 = w->aux1_ptr;
        uint64_t rp = w->aux2_ptr, tc = w->aux3_ptr, ent = w->aux4_ptr, qe = w->aux5_ptr, ht = w->hot_ptr, bp = w->bias_ptr;
        unsigned int gx = hf_cdiv(M, 4) + ((ac && nh > 0) ? hf_cdiv(nh, 4) : 0U);
        if (bits == 4) {
            void *a[] = {&wp, &sc, &rp, &tc, &ent, &qe, &ht, &bp, &xp, &yp, &M, &K, &gs, &fl, &nh, &ac};
            if ((rc = g_hcu.launch(c->fn_slv2_4_gemv, gx, 1, 1, 128, 1, 1, 0, c->stream, a, NULL)) != 0) return rc;
        } else if (bits == 3) {
            void *a[] = {&wp, &ax1, &sc, &rp, &tc, &ent, &qe, &ht, &bp, &xp, &yp, &M, &K, &gs, &fl, &nh, &ac};
            if ((rc = g_hcu.launch(c->fn_slv2_3_gemv, gx, 1, 1, 128, 1, 1, 0, c->stream, a, NULL)) != 0) return rc;
        } else {
            void *a[] = {&wp, &sc, &ax1, &rp, &tc, &ent, &qe, &ht, &bp, &xp, &yp, &M, &K, &gs, &fl, &nh, &ac};
            if ((rc = g_hcu.launch(c->fn_slv2_2_gemv, gx, 1, 1, 128, 1, 1, 0, c->stream, a, NULL)) != 0) return rc;
        }
        if (!ac && nh > 0) {
            void *ha[] = {&ht, &ent, &qe, &xp, &yp, &nh};
            rc = g_hcu.launch(c->fn_slv2_hot_add, hf_cdiv(nh, 4), 1, 1, 128, 1, 1, 0, c->stream, ha, NULL);
        }
        return rc;
    }
}

static CUresult hf_emit_swiglu(const HfDecodeCtx *c, const HfLayerDesc *lay) {
    const HfWeightDesc *wg = &lay->w_gate, *wu = &lay->w_up;
    int32_t M = wg->M, K = wg->K;
    uint64_t hp = c->h, ap = c->act;
    if (wg->mode == 0) {
        uint64_t p1 = wg->w_ptr, p2 = wu->w_ptr;
        void *a[] = {&p1, &p2, &hp, &ap, &M, &K};
        return g_hcu.launch(c->fn_bf16_swiglu, hf_cdiv(M, 4), 1, 1, 128, 1, 1, 0, c->stream, a, NULL);
    } else if (wg->mode == 1) {
        uint64_t p1 = wg->w_ptr, s1 = wg->scales_ptr, r1 = wg->aux1_ptr, c1 = wg->aux2_ptr;
        float q1 = wg->q_phys; int32_t h1 = wg->flag;
        uint64_t p2 = wu->w_ptr, s2 = wu->scales_ptr, r2 = wu->aux1_ptr, c2 = wu->aux2_ptr;
        float q2 = wu->q_phys; int32_t h2 = wu->flag;
        void *a[] = {&p1, &s1, &r1, &c1, &q1, &h1, &p2, &s2, &r2, &c2, &q2, &h2, &hp, &ap, &M, &K};
        return g_hcu.launch(c->fn_sl_swiglu, hf_cdiv(M, 4), 1, 1, 128, 1, 1, 0, c->stream, a, NULL);
    } else if (wg->mode == 2) {
        uint64_t p1 = wg->w_ptr, s1 = wg->scales_ptr, z1 = wg->aux1_ptr;
        uint64_t p2 = wu->w_ptr, s2 = wu->scales_ptr, z2 = wu->aux1_ptr;
        int32_t gs = wg->group_size, hz = wg->flag;
        void *a[] = {&p1, &s1, &z1, &p2, &s2, &z2, &hp, &ap, &M, &K, &gs, &hz};
        return g_hcu.launch(c->fn_grp_swiglu, hf_cdiv(M, 4), 1, 1, 128, 1, 1, 0, c->stream, a, NULL);
    } else {
        int32_t bits = wg->flag & 0xF, gs = wg->group_size, fg = wg->flag, fu = wu->flag;
        uint64_t p1 = wg->w_ptr, s1 = wg->scales_ptr, x1 = wg->aux1_ptr;
        uint64_t r1 = wg->aux2_ptr, t1 = wg->aux3_ptr, e1 = wg->aux4_ptr, q1 = wg->aux5_ptr;
        uint64_t p2 = wu->w_ptr, s2 = wu->scales_ptr, x2 = wu->aux1_ptr;
        uint64_t r2 = wu->aux2_ptr, t2 = wu->aux3_ptr, e2 = wu->aux4_ptr, q2 = wu->aux5_ptr;
        uint64_t hgu = c->hot_gu;
        CUresult rc = 0;
        if (bits == 4) {
            void *a[] = {&p1, &s1, &r1, &t1, &e1, &q1, &p2, &s2, &r2, &t2, &e2, &q2, &hp, &ap, &hgu, &M, &K, &gs, &fg, &fu};
            if ((rc = g_hcu.launch(c->fn_slv2_4_swiglu, hf_cdiv(M, 4), 1, 1, 128, 1, 1, 0, c->stream, a, NULL)) != 0) return rc;
        } else if (bits == 3) {
            void *a[] = {&p1, &x1, &s1, &r1, &t1, &e1, &q1, &p2, &x2, &s2, &r2, &t2, &e2, &q2, &hp, &ap, &hgu, &M, &K, &gs, &fg, &fu};
            if ((rc = g_hcu.launch(c->fn_slv2_3_swiglu, hf_cdiv(M, 4), 1, 1, 128, 1, 1, 0, c->stream, a, NULL)) != 0) return rc;
        } else {
            void *a[] = {&p1, &s1, &x1, &r1, &t1, &e1, &q1, &p2, &s2, &x2, &r2, &t2, &e2, &q2, &hp, &ap, &hgu, &M, &K, &gs, &fg, &fu};
            if ((rc = g_hcu.launch(c->fn_slv2_2_swiglu, hf_cdiv(M, 4), 1, 1, 128, 1, 1, 0, c->stream, a, NULL)) != 0) return rc;
        }
        if (wg->n_hot_tiles > 0) {
            uint64_t ht = wg->hot_ptr, yg = hgu; int32_t nh = wg->n_hot_tiles;
            void *ha[] = {&ht, &e1, &q1, &hp, &yg, &nh};
            if ((rc = g_hcu.launch(c->fn_slv2_hot_add, hf_cdiv(nh, 4), 1, 1, 128, 1, 1, 0, c->stream, ha, NULL)) != 0) return rc;
        }
        if (wu->n_hot_tiles > 0) {
            uint64_t ht = wu->hot_ptr, yu = hgu + (uint64_t)M * sizeof(float); int32_t nh = wu->n_hot_tiles;
            void *ha[] = {&ht, &e2, &q2, &hp, &yu, &nh};
            if ((rc = g_hcu.launch(c->fn_slv2_hot_add, hf_cdiv(nh, 4), 1, 1, 128, 1, 1, 0, c->stream, ha, NULL)) != 0) return rc;
        }
        if (lay->n_hot_swiglu_rows > 0) {
            uint64_t hr = lay->hot_swiglu_rows; int32_t nr = lay->n_hot_swiglu_rows;
            void *fa[] = {&hr, &hgu, &ap, &M, &nr};
            rc = g_hcu.launch(c->fn_slv2_hot_swiglu, hf_cdiv(nr, 64), 1, 1, 64, 1, 1, 0, c->stream, fa, NULL);
        }
        return rc;
    }
}

static CUresult hf_emit_pass(const HfDecodeCtx *c, int with_argmax) {
    CUresult rc = 0;
    int32_t D = c->D, H = c->H, H_kv = c->H_kv, Dh = c->Dh, V = c->V, max_T = c->max_T;
    int32_t rows1 = 1;
    float eps = c->rms_eps, scale = 1.0f / sqrtf((float)Dh);

    {
        uint64_t st = c->d_state, out = c->x;
        if (c->tok_emb.mode == 0) {
            uint64_t w = c->tok_emb.w_ptr;
            void *a[] = {&w, &st, &out, &rows1, &D};
            if ((rc = g_hcu.launch(c->fn_embed_bf16, hf_cdiv(D, 256), 1, 1, 256, 1, 1, 0, c->stream, a, NULL)) != 0) return rc;
        } else if (c->tok_emb.mode == 2) {
            uint64_t w = c->tok_emb.w_ptr, sc = c->tok_emb.scales_ptr, zp = c->tok_emb.aux1_ptr;
            int32_t gs = c->tok_emb.group_size, hz = c->tok_emb.flag;
            void *a[] = {&w, &sc, &zp, &st, &out, &rows1, &D, &gs, &hz};
            if ((rc = g_hcu.launch(c->fn_embed_grp4, hf_cdiv(D, 256), 1, 1, 256, 1, 1, 0, c->stream, a, NULL)) != 0) return rc;
        } else if (c->tok_emb.mode == 3) {
            uint64_t w = c->tok_emb.w_ptr, sc = c->tok_emb.scales_ptr;
            int32_t gs = c->tok_emb.group_size;
            void *a[] = {&w, &sc, &st, &out, &rows1, &D, &gs};
            if ((rc = g_hcu.launch(c->fn_embed_q8, hf_cdiv(D, 256), 1, 1, 256, 1, 1, 0, c->stream, a, NULL)) != 0) return rc;
        } else {
            uint64_t lo = c->tok_emb.w_ptr, hi = c->tok_emb.aux1_ptr, sc = c->tok_emb.scales_ptr;
            int32_t gs = c->tok_emb.group_size;
            void *a[] = {&lo, &hi, &sc, &st, &out, &rows1, &D, &gs};
            if ((rc = g_hcu.launch(c->fn_embed_q6, hf_cdiv(D, 256), 1, 1, 256, 1, 1, 0, c->stream, a, NULL)) != 0) return rc;
        }
    }

    for (int i = 0; i < c->n_layers; i++) {
        const HfLayerDesc *lay = &c->layers[i];
        {
            uint64_t xp = c->x, nw = lay->norm1_w, hp = c->h, ir = c->inv_rms1;
            void *a[] = {&xp, &nw, &hp, &ir, &rows1, &D, &eps};
            if ((rc = g_hcu.launch(c->fn_rmsnorm, 1, 1, 1, 256, 1, 1, 0, c->stream, a, NULL)) != 0) return rc;
        }
        if ((rc = hf_emit_gemv(c, &lay->wq, c->h, c->q_buf, 0)) != 0) return rc;
        if ((rc = hf_emit_gemv(c, &lay->wk, c->h, c->k_buf, 0)) != 0) return rc;
        if ((rc = hf_emit_gemv(c, &lay->wv, c->h, c->v_buf, 0)) != 0) return rc;
        if (c->kv_mode == 0) {
            uint64_t qp = c->q_buf, kp = c->k_buf, vp = c->v_buf;
            uint64_t kc = lay->k_cache, vc = lay->v_cache;
            uint64_t ct = c->cos_tab, st_t = c->sin_tab, ds = c->d_state;
            void *a[] = {&qp, &kp, &vp, &kc, &vc, &ct, &st_t, &ds, &H, &H_kv, &Dh, &max_T};
            if ((rc = g_hcu.launch(c->fn_rope_kv, (unsigned int)H, 1, 1, 64, 1, 1, 0, c->stream, a, NULL)) != 0) return rc;
            uint64_t pm = c->partial_m, pl = c->partial_l, po = c->partial_o;
            int32_t ns = c->num_splits;
            void *a1[] = {&qp, &kc, &vc, &pm, &pl, &po, &H, &H_kv, &max_T, &ds, &Dh, &ns, &scale};
            if ((rc = g_hcu.launch(c->fn_gqa_s1, (unsigned int)H, (unsigned int)ns, 1, 128, 1, 1, 0, c->stream, a1, NULL)) != 0) return rc;
            uint64_t ao = c->attn;
            void *a2[] = {&pm, &pl, &po, &ao, &H, &Dh, &ns};
            if ((rc = g_hcu.launch(c->fn_gqa_s2, (unsigned int)H, 1, 1, 128, 1, 1, 0, c->stream, a2, NULL)) != 0) return rc;
        } else if (c->kv_mode == 1) {
            uint64_t qp = c->q_buf, kp = c->k_buf, vp = c->v_buf;
            uint64_t ks = lay->k_cache, vs = lay->v_cache, kt = lay->k_tail, vt = lay->v_tail;
            uint64_t kd = lay->kv_ptrs[0], km = lay->kv_ptrs[1], vd = lay->kv_ptrs[2], vm = lay->kv_ptrs[3];
            uint64_t ct = c->cos_tab, st_t = c->sin_tab, ds = c->d_state;
            void *aw[] = {&qp, &kp, &vp, &ks, &vs, &kt, &vt, &ct, &st_t, &ds, &H, &H_kv, &Dh, &max_T};
            if ((rc = g_hcu.launch(c->fn_rope_kv_st, (unsigned int)H, 1, 1, 64, 1, 1, 0, c->stream, aw, NULL)) != 0) return rc;
            uint64_t pm = c->partial_m, pl = c->partial_l, po = c->partial_o;
            int32_t kb = c->k_bits, kg = c->k_gs, vb = c->v_bits, vg = c->v_gs, mb = c->max_blocks, ns = c->num_splits;
            void *a1[] = {&qp, &ks, &vs, &kt, &vt, &kd, &km, &vd, &vm, &pm, &pl, &po, &ds, &H, &H_kv, &Dh, &kb, &kg, &vb, &vg, &mb, &ns, &scale};
            if ((rc = g_hcu.launch(c->fn_gqa_s1_kivi, (unsigned int)H, (unsigned int)ns, 1, 128, 1, 1, 0, c->stream, a1, NULL)) != 0) return rc;
            uint64_t ao = c->attn;
            void *a2[] = {&pm, &pl, &po, &ao, &H, &Dh, &ns};
            if ((rc = g_hcu.launch(c->fn_gqa_s2, (unsigned int)H, 1, 1, 128, 1, 1, 0, c->stream, a2, NULL)) != 0) return rc;
            int32_t dpos = 0;
            void *ar[] = {&kt, &vt, &kd, &km, &vd, &vm, &ds, &dpos, &H_kv, &Dh, &kb, &kg, &vb, &vg, &mb};
            if ((rc = g_hcu.launch(c->fn_kv_kivi_retire, (unsigned int)H_kv, 1, 1, 128, 1, 1, 0, c->stream, ar, NULL)) != 0) return rc;
        } else {
            uint64_t qp = c->q_buf, kp = c->k_buf, vp = c->v_buf;
            uint64_t ks = lay->k_cache, vs = lay->v_cache, kt = lay->k_tail, vt = lay->v_tail;
            uint64_t uk = lay->kv_ptrs[0], vk = lay->kv_ptrs[1], sk = lay->kv_ptrs[2];
            uint64_t kcnt = lay->kv_ptrs[3], kent = lay->kv_ptrs[4], kqe = lay->kv_ptrs[5];
            uint64_t uv = lay->kv_ptrs[6], vv = lay->kv_ptrs[7], sv = lay->kv_ptrs[8];
            uint64_t vcnt = lay->kv_ptrs[9], vent = lay->kv_ptrs[10], vqe = lay->kv_ptrs[11];
            uint64_t ct = c->cos_tab, st_t = c->sin_tab, ds = c->d_state;
            void *aw[] = {&qp, &kp, &vp, &ks, &vs, &kt, &vt, &ct, &st_t, &ds, &H, &H_kv, &Dh, &max_T};
            if ((rc = g_hcu.launch(c->fn_rope_kv_st, (unsigned int)H, 1, 1, 64, 1, 1, 0, c->stream, aw, NULL)) != 0) return rc;
            uint64_t pm = c->partial_m, pl = c->partial_l, po = c->partial_o;
            int32_t r = c->kv_rank, sp = c->kv_sp_max, mb = c->max_blocks, ns = c->num_splits;
            void *a1[] = {&qp, &ks, &vs, &kt, &vt, &uk, &vk, &sk, &kcnt, &kent, &kqe, &uv, &vv, &sv, &vcnt, &vent, &vqe, &pm, &pl, &po, &ds, &H, &H_kv, &Dh, &r, &sp, &mb, &ns, &scale};
            if ((rc = g_hcu.launch(c->fn_gqa_s1_fact, (unsigned int)H, (unsigned int)ns, 1, 128, 1, 1, 0, c->stream, a1, NULL)) != 0) return rc;
            uint64_t ao = c->attn;
            void *a2[] = {&pm, &pl, &po, &ao, &H, &Dh, &ns};
            if ((rc = g_hcu.launch(c->fn_gqa_s2, (unsigned int)H, 1, 1, 128, 1, 1, 0, c->stream, a2, NULL)) != 0) return rc;
            int32_t dpos = 0;
            void *ar[] = {&kt, &vt, &uk, &vk, &sk, &kcnt, &kent, &kqe, &uv, &vv, &sv, &vcnt, &vent, &vqe, &ds, &dpos, &H_kv, &Dh, &r, &sp, &mb};
            if ((rc = g_hcu.launch(c->fn_kv_fact_retire, (unsigned int)H_kv, 2, 1, 128, 1, 1, 0, c->stream, ar, NULL)) != 0) return rc;
        }
        if ((rc = hf_emit_gemv(c, &lay->wo, c->attn, c->x, 1)) != 0) return rc;
        {
            uint64_t xp = c->x, nw = lay->norm2_w, hp = c->h, ir = c->inv_rms1;
            void *a[] = {&xp, &nw, &hp, &ir, &rows1, &D, &eps};
            if ((rc = g_hcu.launch(c->fn_rmsnorm, 1, 1, 1, 256, 1, 1, 0, c->stream, a, NULL)) != 0) return rc;
        }
        if ((rc = hf_emit_swiglu(c, lay)) != 0) return rc;
        if ((rc = hf_emit_gemv(c, &lay->w_down, c->act, c->x, 1)) != 0) return rc;
    }

    {
        uint64_t xp = c->x, nw = c->norm_f_w, hp = c->h, ir = c->inv_rms1;
        void *a[] = {&xp, &nw, &hp, &ir, &rows1, &D, &eps};
        if ((rc = g_hcu.launch(c->fn_rmsnorm, 1, 1, 1, 256, 1, 1, 0, c->stream, a, NULL)) != 0) return rc;
    }
    if ((rc = hf_emit_gemv(c, &c->lm_head, c->h, c->logits, 0)) != 0) return rc;

    if (with_argmax) {
        uint64_t lg = c->logits, ds = c->d_state, ot = c->d_out_toks;
        void *a[] = {&lg, &ds, &ot, &V, &max_T};
        if ((rc = g_hcu.launch(c->fn_argmax, 1, 1, 1, 256, 1, 1, 0, c->stream, a, NULL)) != 0) return rc;
    }
    return 0;
}

static int hf_capture(HfDecodeCtx *c, int with_argmax, CUgraphExec *out_exec) {
    if (!g_hcu.begin_capture || !g_hcu.end_capture || !g_hcu.graph_inst || !g_hcu.graph_launch) return -1;
    if (g_hcu.begin_capture(c->stream, 0) != 0) return -2;
    CUresult emit_rc = hf_emit_pass(c, with_argmax);
    CUgraph gr = NULL;
    CUresult end_rc = g_hcu.end_capture(c->stream, &gr);
    if (emit_rc != 0 || end_rc != 0 || !gr) { if (gr) g_hcu.graph_destroy(gr); return -3; }
    CUresult inst_rc = g_hcu.graph_inst(out_exec, gr, 0);
    g_hcu.graph_destroy(gr);
    return (inst_rc == 0) ? 0 : -4;
}

void hf_decode_destroy(void *handle);

void *hf_decode_create(
    void **fns,           /* 31 CUfunction handles */
    const int32_t *dims,  /* 16 ints: n_layers, D, Hid, H, H_kv, Dh, V, max_T, num_splits, kv_mode, k_bits, k_gs, v_bits, v_gs, kv_rank, kv_sp_max */
    float rms_eps,
    const uint64_t *ptrs, /* 18 device ptrs: ..., inv_rms1, d_state, d_out_toks, hot_gu */
    const HfWeightDesc *tok_emb,
    const HfWeightDesc *lm_head,
    const HfLayerDesc *layers,
    int32_t enable_graph
) {
    if (hf_ensure_cuda() != 0) return NULL;
    HfDecodeCtx *c = (HfDecodeCtx *)calloc(1, sizeof(HfDecodeCtx));
    if (!c) return NULL;

    c->fn_embed_bf16   = fns[0];
    c->fn_embed_grp4   = fns[1];
    c->fn_embed_q8     = fns[2];
    c->fn_embed_q6     = fns[3];
    c->fn_rmsnorm      = fns[4];
    c->fn_add_bias     = fns[5];
    c->fn_bf16_gemv    = fns[6];
    c->fn_bf16_swiglu  = fns[7];
    c->fn_sl_gemv      = fns[8];
    c->fn_sl_swiglu    = fns[9];
    c->fn_grp_gemv     = fns[10];
    c->fn_grp_swiglu   = fns[11];
    c->fn_q8_gemv      = fns[12];
    c->fn_q6_gemv      = fns[13];
    c->fn_slv2_4_gemv  = fns[14];
    c->fn_slv2_4_swiglu = fns[15];
    c->fn_slv2_3_gemv  = fns[16];
    c->fn_slv2_3_swiglu = fns[17];
    c->fn_slv2_2_gemv  = fns[18];
    c->fn_slv2_2_swiglu = fns[19];
    c->fn_slv2_hot_add = fns[20];
    c->fn_slv2_hot_swiglu = fns[21];
    c->fn_rope_kv      = fns[22];
    c->fn_gqa_s1       = fns[23];
    c->fn_gqa_s2       = fns[24];
    c->fn_argmax       = fns[25];
    c->fn_rope_kv_st   = fns[26];
    c->fn_gqa_s1_kivi  = fns[27];
    c->fn_kv_kivi_retire = fns[28];
    c->fn_gqa_s1_fact  = fns[29];
    c->fn_kv_fact_retire = fns[30];

    c->n_layers = dims[0]; c->D = dims[1]; c->Hid = dims[2];
    c->H = dims[3]; c->H_kv = dims[4]; c->Dh = dims[5];
    c->V = dims[6]; c->max_T = dims[7]; c->num_splits = dims[8];
    c->kv_mode = dims[9]; c->k_bits = dims[10]; c->k_gs = dims[11];
    c->v_bits = dims[12]; c->v_gs = dims[13]; c->kv_rank = dims[14]; c->kv_sp_max = dims[15];
    int32_t mb = (c->max_T > 4) ? ((c->max_T - 4 + 127) / 128) : 1;
    c->max_blocks = mb > 0 ? mb : 1;
    c->rms_eps = rms_eps;

    c->norm_f_w = ptrs[0];
    c->cos_tab = ptrs[1]; c->sin_tab = ptrs[2];
    c->partial_m = ptrs[3]; c->partial_l = ptrs[4]; c->partial_o = ptrs[5];
    c->x = ptrs[6]; c->h = ptrs[7];
    c->q_buf = ptrs[8]; c->k_buf = ptrs[9]; c->v_buf = ptrs[10];
    c->attn = ptrs[11]; c->act = ptrs[12]; c->logits = ptrs[13];
    c->inv_rms1 = ptrs[14]; c->d_state = ptrs[15]; c->d_out_toks = ptrs[16]; c->hot_gu = ptrs[17];
    c->tok_emb = *tok_emb;
    c->lm_head = *lm_head;

    c->layers = (HfLayerDesc *)malloc((size_t)c->n_layers * sizeof(HfLayerDesc));
    if (!c->layers) { free(c); return NULL; }
    memcpy(c->layers, layers, (size_t)c->n_layers * sizeof(HfLayerDesc));

    if (g_hcu.stream_create(&c->stream, 0) != 0) { hf_decode_destroy(c); return NULL; }
    if (g_hcu.host_alloc) {
        void *p = NULL;
        if (g_hcu.host_alloc(&p, 16, 0) == 0) c->h_state_pinned = (int32_t *)p;
    }
    if (enable_graph) {
        if (hf_capture(c, 0, &c->step_exec) == 0 && hf_capture(c, 1, &c->greedy_exec) == 0) {
            c->use_graph = 1;
        }
    }
    return c;
}

int32_t hf_decode_using_graph(void *handle) {
    return handle ? ((HfDecodeCtx *)handle)->use_graph : 0;
}

int32_t hf_decode_step(void *handle, int32_t tok_id, int32_t pos, float *host_logits_out) {
    HfDecodeCtx *c = (HfDecodeCtx *)handle;
    if (!c) return -1;
    CUresult rc = hf_write_state(c, tok_id, pos, 0);
    if (rc != 0) return (int32_t)rc;
    rc = c->use_graph ? g_hcu.graph_launch(c->step_exec, c->stream) : hf_emit_pass(c, 0);
    if (rc != 0) return (int32_t)rc;
    if (host_logits_out) {
        rc = g_hcu.dtoh_async(host_logits_out, c->logits, (size_t)c->V * sizeof(float), c->stream);
        if (rc != 0) return (int32_t)rc;
    }
    return (int32_t)g_hcu.stream_sync(c->stream);
}

int32_t hf_decode_greedy_burst(void *handle, int32_t first_tok, int32_t start_pos, int32_t n_steps, int32_t *host_toks_out) {
    HfDecodeCtx *c = (HfDecodeCtx *)handle;
    if (!c || n_steps <= 0) return -1;
    CUresult rc = hf_write_state(c, first_tok, start_pos, 0);
    if (rc != 0) return (int32_t)rc;
    for (int i = 0; i < n_steps; i++) {
        rc = c->use_graph ? g_hcu.graph_launch(c->greedy_exec, c->stream) : hf_emit_pass(c, 1);
        if (rc != 0) return (int32_t)rc;
    }
    if (host_toks_out) {
        rc = g_hcu.dtoh_async(host_toks_out, c->d_out_toks, (size_t)n_steps * sizeof(int32_t), c->stream);
        if (rc != 0) return (int32_t)rc;
    }
    return (int32_t)g_hcu.stream_sync(c->stream);
}

void hf_decode_destroy(void *handle) {
    HfDecodeCtx *c = (HfDecodeCtx *)handle;
    if (!c) return;
    if (c->step_exec && g_hcu.graph_exec_destroy) g_hcu.graph_exec_destroy(c->step_exec);
    if (c->greedy_exec && g_hcu.graph_exec_destroy) g_hcu.graph_exec_destroy(c->greedy_exec);
    if (c->h_state_pinned && g_hcu.host_free) g_hcu.host_free(c->h_state_pinned);
    if (c->stream && g_hcu.stream_destroy) g_hcu.stream_destroy(c->stream);
    free(c->layers);
    free(c);
}
