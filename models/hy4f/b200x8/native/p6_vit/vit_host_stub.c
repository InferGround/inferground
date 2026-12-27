// SPDX-License-Identifier: Apache-2.0
// Test only, never shipped: a host stand-in for libhy4f_vit.so with the same C ABI (vit_rt.h,
// vit_gemm.h, vit_fmha.h, vit_norm_act.h), computing every step on the CPU, so that the Rust
// forward (hy4f-vit/src/engine.rs: buffer plan, GEMM descriptors, merger batching, newline copy,
// dumps) can run end to end without a GPU and be compared with the CPU oracle
// (hy4f-vit/tests/host_stub.rs). "Device" memory is host memory; no CUDA library is linked or
// opened. Each step follows the contract of its header in float arithmetic with one BF16
// rounding of each output (the planned rounding points):
//   GEMM          D = X W^T + bias (+ C), float accumulation in a fixed order;
//   attention     packed QKV [tokens, (hq + 2 hkv) x 128], O [tokens, hq x 128], non-causal,
//                 float scores and row sums, probabilities rounded to BF16 before P.V;
//   LayerNorm     two passes (mean, then the biased variance), float gamma and beta;
//   RMSNorm       x * rsqrt(mean(x^2) + eps) * w;
//   gelu_and_mul  gelu(x) * y with the erf GELU.
// It checks the engine's arguments as the real library would (alignment, strides, sizes).
//
// Build (CPU only), one line:
//   cc -std=c11 -O3 -fPIC -shared -pthread -Wall -Wextra -Werror -I<cuda>/include
//      vit_host_stub.c -o libhy4f_vit_stub.so -lm
// Threads: HY4F_VIT_STUB_THREADS (default 32, at most 64). -DHY4_VIT_STUB_WITHOUT_IDENTITY leaves out
// hy4f_vit_norm_act_identity (the missing-export test).
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "vit_fmha.h"
#include "vit_gemm.h"
#include "vit_norm_act.h"
#include "vit_rt.h"

// ---------------------------------------------------------------- helpers

static float bf(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t rnd(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return (uint16_t)((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static int threads(void) {
    const char *e = getenv("HY4F_VIT_STUB_THREADS");
    int n = e ? atoi(e) : 32;
    return n < 1 ? 1 : (n > 64 ? 64 : n);
}

typedef void (*task_fn)(void *ctx, int64_t begin, int64_t end);
struct job {
    task_fn fn;
    void *ctx;
    int64_t begin, end;
};

static void *trampoline(void *p) {
    struct job *j = p;
    j->fn(j->ctx, j->begin, j->end);
    return NULL;
}

// Splits [0, n) over the threads; each range is computed in a fixed order, so results do not
// depend on the thread count.
static void parallel(task_fn fn, void *ctx, int64_t n) {
    int t = threads();
    if (n < t) t = (int)(n > 0 ? n : 1);
    pthread_t th[64];
    struct job jobs[64];
    for (int i = 0; i < t; ++i) {
        jobs[i] = (struct job){fn, ctx, n * i / t, n * (i + 1) / t};
        if (pthread_create(&th[i], NULL, trampoline, &jobs[i])) {
            trampoline(&jobs[i]);
            th[i] = 0;
        }
    }
    for (int i = 0; i < t; ++i)
        if (th[i]) pthread_join(th[i], NULL);
}

static int aligned(const void *p) { return ((uintptr_t)p % 256) == 0; }

static size_t allocated;
static pthread_mutex_t alloc_lock = PTHREAD_MUTEX_INITIALIZER;
static const uint64_t TOTAL = 192ull << 30;

// ---------------------------------------------------------------- vit_rt.h

int hy4f_vit_rt_init(int32_t device, struct hy4f_vit_device_info *info) {
    if (device < 0 || !info) return HY4F_VIT_RT_EINVAL;
    memset(info, 0, sizeof(*info));
    info->device = device;
    info->sm_count = 148;
    info->cc_major = 10;
    info->cc_minor = 0;
    info->runtime_version = 13000;
    info->driver_version = 13000;
    info->total_bytes = TOTAL;
    info->shared_optin_bytes = 232448;
    snprintf(info->name, sizeof(info->name), "host stand-in (vit_host_stub.c)");
    return 0;
}

int hy4f_vit_rt_stream_create(void **stream) {
    if (!stream) return HY4F_VIT_RT_EINVAL;
    *stream = malloc(1);
    return *stream ? 0 : 2;
}
int hy4f_vit_rt_stream_destroy(void *stream) { free(stream); return 0; }
int hy4f_vit_rt_stream_sync(void *stream) { return stream ? 0 : HY4F_VIT_RT_EINVAL; }

int hy4f_vit_rt_malloc(size_t bytes, void **ptr) {
    if (!ptr || !bytes) return HY4F_VIT_RT_EINVAL;
    *ptr = aligned_alloc(256, (bytes + 255) / 256 * 256);
    if (!*ptr) return 2;
    // Fill with a NaN pattern: a read of memory the engine never wrote shows in the results.
    memset(*ptr, 0xff, bytes);
    pthread_mutex_lock(&alloc_lock);
    allocated += bytes;
    pthread_mutex_unlock(&alloc_lock);
    return 0;
}
int hy4f_vit_rt_free(void *ptr) { free(ptr); return 0; }
int hy4f_vit_rt_mem_info(size_t *free_bytes, size_t *total_bytes) {
    if (!free_bytes || !total_bytes) return HY4F_VIT_RT_EINVAL;
    *total_bytes = TOTAL;
    *free_bytes = TOTAL - allocated;
    return 0;
}

int hy4f_vit_rt_h2d(void *dst, const void *src, size_t bytes, void *stream) {
    if (!dst || !src || !bytes || !stream) return HY4F_VIT_RT_EINVAL;
    memcpy(dst, src, bytes);
    return 0;
}
int hy4f_vit_rt_d2h(void *dst, const void *src, size_t bytes, void *stream) { return hy4f_vit_rt_h2d(dst, src, bytes, stream); }

static int copy2d(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height, void *stream) {
    if (!dst || !src || !width || !height || dpitch < width || spitch < width || !stream) return HY4F_VIT_RT_EINVAL;
    for (size_t r = 0; r < height; ++r) memcpy((char *)dst + r * dpitch, (const char *)src + r * spitch, width);
    return 0;
}
int hy4f_vit_rt_d2h_2d(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height, void *stream) {
    return copy2d(dst, dpitch, src, spitch, width, height, stream);
}
int hy4f_vit_rt_d2d_2d(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height, void *stream) {
    return copy2d(dst, dpitch, src, spitch, width, height, stream);
}
int hy4f_vit_rt_memset(void *dst, int32_t value, size_t bytes, void *stream) {
    if (!dst || !bytes || !stream) return HY4F_VIT_RT_EINVAL;
    memset(dst, value, bytes);
    return 0;
}
int hy4f_vit_rt_memset_d16_2d(void *dst, size_t pitch_bytes, uint16_t value, size_t width, size_t height, void *stream) {
    if (!dst || !width || !height || pitch_bytes < 2 * width || pitch_bytes % 2 || !stream) return HY4F_VIT_RT_EINVAL;
    for (size_t r = 0; r < height; ++r) {
        uint16_t *row = (uint16_t *)((char *)dst + r * pitch_bytes);
        for (size_t i = 0; i < width; ++i) row[i] = value;
    }
    return 0;
}

int hy4f_vit_rt_event_create(void **event) {
    if (!event) return HY4F_VIT_RT_EINVAL;
    *event = calloc(1, sizeof(struct timespec));
    return *event ? 0 : 2;
}
int hy4f_vit_rt_event_destroy(void *event) { free(event); return 0; }
int hy4f_vit_rt_event_record(void *event, void *stream) {
    if (!event || !stream) return HY4F_VIT_RT_EINVAL;
    clock_gettime(CLOCK_MONOTONIC, (struct timespec *)event);
    return 0;
}
int hy4f_vit_rt_event_sync(void *event) { return event ? 0 : HY4F_VIT_RT_EINVAL; }
int hy4f_vit_rt_event_elapsed(float *ms, void *start, void *end) {
    if (!ms || !start || !end) return HY4F_VIT_RT_EINVAL;
    const struct timespec *a = start, *b = end;
    *ms = (float)((b->tv_sec - a->tv_sec) * 1e3 + (b->tv_nsec - a->tv_nsec) / 1e6);
    return 0;
}
int hy4f_vit_rt_last_error(void) { return 0; }
const char *hy4f_vit_rt_error_string(int32_t code) { return code ? "host stand-in error" : "success"; }

// ---------------------------------------------------------------- vit_gemm.h

struct hy4f_vit_gemm_plan {
    struct hy4f_vit_gemm_desc d;
};

int hy4f_vit_gemm_open(void *workspace, size_t workspace_bytes, void **handle) {
    (void)workspace;
    (void)workspace_bytes;
    if (!handle) return HY4F_VIT_GEMM_EINVAL;
    *handle = malloc(1);
    return 0;
}
int hy4f_vit_gemm_close(void *handle) { free(handle); return 0; }

int hy4f_vit_gemm_plan_create(void *handle, const struct hy4f_vit_gemm_desc *d, const void *bias, hy4f_vit_gemm_plan **plan,
                             struct hy4f_vit_gemm_algo_info *info) {
    if (!handle || !d || !plan || !info || (d->bias && !bias)) return HY4F_VIT_GEMM_EINVAL;
    if (d->rows < 1 || d->n < 1 || d->cols_k < 1 || d->batch < 1 || d->ldx < d->cols_k || d->ldw < d->cols_k ||
        d->ldd < d->n || (d->beta_one && (d->ldc != d->ldd || d->stride_c != d->stride_d)))
        return HY4F_VIT_GEMM_EINVAL;
    if (d->bias && !aligned(bias)) return HY4F_VIT_GEMM_EALIGN;
    *plan = malloc(sizeof(**plan));
    (*plan)->d = *d;
    memset(info, 0, sizeof(*info));
    info->algo_id = -1;
    info->splitk_num = 1;
    info->heuristic_results = 1;
    return 0;
}
void hy4f_vit_gemm_plan_destroy(hy4f_vit_gemm_plan *plan) { free(plan); }

struct gemm_ctx {
    const struct hy4f_vit_gemm_desc *d;
    const uint16_t *x, *w, *c, *bias;
    uint16_t *out;
    const float *wf; // W of the current batch in float, [n, k]
    int32_t batch;
    float *cbuf;     // C of the current batch read before any write (C may be D)
};

static void gemm_rows(void *p, int64_t begin, int64_t end) {
    const struct gemm_ctx *g = p;
    const struct hy4f_vit_gemm_desc *d = g->d;
    const int64_t k = d->cols_k;
    float *xf = malloc(sizeof(float) * (size_t)k);
    for (int64_t r = begin; r < end; ++r) {
        const uint16_t *xr = g->x + g->batch * d->stride_x + r * d->ldx;
        for (int64_t t = 0; t < k; ++t) xf[t] = bf(xr[t]);
        for (int64_t j = 0; j < d->n; ++j) {
            const float *wj = g->wf + j * k;
            float acc[8] = {0};
            int64_t t = 0;
            for (; t + 8 <= k; t += 8)
                for (int l = 0; l < 8; ++l) acc[l] += xf[t + l] * wj[t + l];
            for (; t < k; ++t) acc[0] += xf[t] * wj[t];
            float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
            if (d->beta_one) s += g->cbuf[r * d->n + j];
            if (d->bias) s += bf(g->bias[j]);
            g->out[g->batch * d->stride_d + r * d->ldd + j] = rnd(s);
        }
    }
    free(xf);
}

struct conv_ctx {
    const uint16_t *src;
    float *dst;
    int64_t k, ld;
};
static void convert_rows(void *p, int64_t begin, int64_t end) {
    const struct conv_ctx *c = p;
    for (int64_t j = begin; j < end; ++j)
        for (int64_t t = 0; t < c->k; ++t) c->dst[j * c->k + t] = bf(c->src[j * c->ld + t]);
}

int hy4f_vit_gemm_run(void *handle, hy4f_vit_gemm_plan *plan, const void *x, const void *w, const void *c, void *d,
                     const void *bias, void *stream) {
    if (!handle || !plan || !x || !w || !d || !stream || (plan->d.beta_one && !c) || (plan->d.bias && !bias))
        return HY4F_VIT_GEMM_EINVAL;
    if (!aligned(x) || !aligned(w) || !aligned(d) || (plan->d.beta_one && !aligned(c)) || (plan->d.bias && !aligned(bias)))
        return HY4F_VIT_GEMM_EALIGN;
    const struct hy4f_vit_gemm_desc *g = &plan->d;
    float *wf = malloc(sizeof(float) * (size_t)g->n * (size_t)g->cols_k);
    float *cbuf = g->beta_one ? malloc(sizeof(float) * (size_t)g->rows * (size_t)g->n) : NULL;
    for (int32_t b = 0; b < g->batch; ++b) {
        if (b == 0 || g->stride_w != 0) {
            struct conv_ctx cc = {(const uint16_t *)w + b * g->stride_w, wf, g->cols_k, g->ldw};
            parallel(convert_rows, &cc, g->n);
        }
        if (cbuf)
            for (int32_t r = 0; r < g->rows; ++r)
                for (int32_t j = 0; j < g->n; ++j) cbuf[r * g->n + j] = bf(((const uint16_t *)c)[b * g->stride_c + r * g->ldc + j]);
        struct gemm_ctx ctx = {g, x, w, c, bias, d, wf, b, cbuf};
        parallel(gemm_rows, &ctx, g->rows);
    }
    free(wf);
    free(cbuf);
    return 0;
}

int hy4f_vit_gemm_versions(uint64_t *cublaslt, uint64_t *cudart) {
    if (!cublaslt || !cudart) return HY4F_VIT_GEMM_EINVAL;
    *cublaslt = 0;
    *cudart = 0;
    return 0;
}

// ---------------------------------------------------------------- vit_fmha.h

// The stand-in has no parameter block and no kernel: describe reports zeros for what the real
// library reads from FlashInfer's tables.
size_t hy4f_vit_fmha_params_bytes(void) { return 0; }

void hy4f_vit_fmha_describe(struct hy4f_vit_fmha_info *out) {
    out->kernel = HY4F_VIT_FMHA_KERNEL;
    out->cubin_sha256 = HY4F_VIT_FMHA_CUBIN_SHA256;
    out->shared_bytes = 0;
    out->threads = 0;
    out->step_q = 0;
    out->params_bytes = 0;
}

struct hy4f_vit_fmha {
    int device;
};

int hy4f_vit_fmha_open(const void *cubin, size_t bytes, int device, hy4f_vit_fmha **out) {
    if (!cubin || !bytes || !out || device < 0) return HY4F_VIT_FMHA_EINVAL;
    *out = malloc(sizeof(**out));
    (*out)->device = device;
    return 0;
}

struct attn_ctx {
    const struct hy4f_vit_fmha_problem *p;
    int32_t seq, start, tokens;
};

static void attn_tasks(void *v, int64_t begin, int64_t end) {
    const struct attn_ctx *a = v;
    const struct hy4f_vit_fmha_problem *p = a->p;
    const int64_t D = HY4F_VIT_FMHA_HEAD_DIM, row = (int64_t)(p->heads_q + 2 * p->heads_kv) * D;
    const uint16_t *qkv = p->qkv;
    uint16_t *o = p->o;
    float *s = malloc(sizeof(float) * (size_t)a->tokens);
    float acc[HY4F_VIT_FMHA_HEAD_DIM];
    for (int64_t task = begin; task < end; ++task) {
        const int64_t h = task / a->tokens, i = a->start + task % a->tokens;
        const int64_t hk = h / (p->heads_q / p->heads_kv);
        const uint16_t *q = qkv + i * row + h * D;
        float m = -INFINITY;
        for (int64_t t = 0; t < a->tokens; ++t) {
            const uint16_t *k = qkv + (a->start + t) * row + (p->heads_q + hk) * D;
            float dot = 0.f;
            for (int64_t e = 0; e < D; ++e) dot += bf(q[e]) * bf(k[e]);
            s[t] = dot * (float)p->softmax_scale;
            if (s[t] > m) m = s[t];
        }
        float z = 0.f;
        for (int64_t e = 0; e < D; ++e) acc[e] = 0.f;
        for (int64_t t = 0; t < a->tokens; ++t) {
            const float pr = expf(s[t] - m);
            z += pr;
            const float pb = bf(rnd(pr));
            const uint16_t *vv = qkv + (a->start + t) * row + (p->heads_q + p->heads_kv + hk) * D;
            for (int64_t e = 0; e < D; ++e) acc[e] += pb * bf(vv[e]);
        }
        for (int64_t e = 0; e < D; ++e) o[i * p->heads_q * D + h * D + e] = rnd(acc[e] / z);
    }
    free(s);
}

int hy4f_vit_fmha_run(hy4f_vit_fmha *f, const struct hy4f_vit_fmha_problem *p, CUstream stream) {
    if (!f || !p || !stream || !p->qkv || !p->o || !p->cu_seqlens_q || !p->cu_seqlens_kv || !p->seq_lens_kv ||
        p->batch < 1 || p->heads_q < 1 || p->heads_kv < 1 || p->heads_q % p->heads_kv || !(p->softmax_scale > 0))
        return HY4F_VIT_FMHA_EINVAL;
    if ((uintptr_t)p->qkv % 16 || (uintptr_t)p->o % 16) return HY4F_VIT_FMHA_EALIGN;
    if (p->cu_seqlens_q[0] != 0 || p->cu_seqlens_q[p->batch] != p->sum_seq_len) return HY4F_VIT_FMHA_ESHAPE;
    for (int32_t b = 0; b < p->batch; ++b) {
        const int32_t start = p->cu_seqlens_q[b], n = p->cu_seqlens_q[b + 1] - start;
        if (n < 1 || n > p->max_seq_len || p->cu_seqlens_kv[b] != start || p->seq_lens_kv[b] != n) return HY4F_VIT_FMHA_ESHAPE;
        struct attn_ctx a = {p, b, start, n};
        parallel(attn_tasks, &a, (int64_t)p->heads_q * n);
    }
    return 0;
}

int hy4f_vit_fmha_query(const hy4f_vit_fmha *f, struct hy4f_vit_fmha_func_attrs *out) {
    if (!f || !out) return HY4F_VIT_FMHA_EINVAL;
    memset(out, 0, sizeof(*out));
    return 0;
}

void hy4f_vit_fmha_close(hy4f_vit_fmha *f) { free(f); }

// ---------------------------------------------------------------- vit_norm_act.h

struct norm_ctx {
    const uint16_t *in, *wb;
    const float *gamma, *beta;
    uint16_t *out;
    int64_t hidden, sin, sout;
    float eps;
};

static void layernorm_rows(void *v, int64_t begin, int64_t end) {
    const struct norm_ctx *c = v;
    for (int64_t r = begin; r < end; ++r) {
        const uint16_t *x = c->in + r * c->sin;
        float sum = 0.f, var = 0.f;
        for (int64_t i = 0; i < c->hidden; ++i) sum += bf(x[i]);
        const float mean = sum / (float)c->hidden;
        for (int64_t i = 0; i < c->hidden; ++i) {
            const float dlt = bf(x[i]) - mean;
            var += dlt * dlt;
        }
        const float rs = 1.f / sqrtf(var / (float)c->hidden + c->eps);
        for (int64_t i = 0; i < c->hidden; ++i)
            c->out[r * c->sout + i] = rnd((bf(x[i]) - mean) * rs * c->gamma[i] + c->beta[i]);
    }
}

int hy4f_vit_layernorm(const void *in, const float *gamma, const float *beta, void *out, uint32_t rows, uint32_t hidden,
                      int64_t stride_in, int64_t stride_out, double eps, void *stream) {
    if (!in || !gamma || !beta || !out || !rows || !hidden || !stream || !(eps > 0)) return HY4F_VIT_NA_EINVAL;
    if (stride_in < hidden || stride_out < hidden) return HY4F_VIT_NA_ESHAPE;
    struct norm_ctx c = {in, NULL, gamma, beta, out, hidden, stride_in, stride_out, (float)eps};
    parallel(layernorm_rows, &c, rows);
    return 0;
}

static void rmsnorm_rows(void *v, int64_t begin, int64_t end) {
    const struct norm_ctx *c = v;
    for (int64_t r = begin; r < end; ++r) {
        const uint16_t *x = c->in + r * c->sin;
        float ss = 0.f;
        for (int64_t i = 0; i < c->hidden; ++i) ss += bf(x[i]) * bf(x[i]);
        const float rms = 1.f / sqrtf(ss / (float)c->hidden + c->eps);
        for (int64_t i = 0; i < c->hidden; ++i) c->out[r * c->sout + i] = rnd(bf(x[i]) * rms * bf(c->wb[i]));
    }
}

int hy4f_vit_rmsnorm(const void *in, const void *weight, void *out, uint32_t rows, uint32_t hidden, uint32_t stride_in,
                    uint32_t stride_out, double eps, int enable_pdl, void *stream) {
    (void)enable_pdl;
    if (!in || !weight || !out || !rows || !hidden || !stream || !(eps > 0)) return HY4F_VIT_NA_EINVAL;
    if (stride_in < hidden || stride_out < hidden) return HY4F_VIT_NA_ESHAPE;
    struct norm_ctx c = {in, weight, NULL, NULL, out, hidden, stride_in, stride_out, (float)eps};
    parallel(rmsnorm_rows, &c, rows);
    return 0;
}

struct act_ctx {
    const uint16_t *in;
    uint16_t *out;
    int64_t d;
};

static void gelu_rows(void *v, int64_t begin, int64_t end) {
    const struct act_ctx *c = v;
    for (int64_t r = begin; r < end; ++r) {
        for (int64_t i = 0; i < c->d; ++i) {
            const float x = bf(c->in[r * 2 * c->d + i]), y = bf(c->in[r * 2 * c->d + c->d + i]);
            c->out[r * c->d + i] = rnd(x * 0.5f * (1.0f + erff(x * (float)M_SQRT1_2)) * y);
        }
    }
}

int hy4f_vit_gelu_and_mul(void *out, const void *in, int64_t rows, int32_t d, int32_t sm_count, int32_t enable_pdl,
                         void *stream) {
    (void)enable_pdl;
    if (!out || !in || rows < 1 || d < 1 || sm_count < 1 || !stream) return HY4F_VIT_NA_EINVAL;
    struct act_ctx c = {in, out, d};
    parallel(gelu_rows, &c, rows);
    return 0;
}

// Built with -DHY4_VIT_STUB_WITHOUT_IDENTITY, the stand-in lacks this one export (the engine's
// symbol check refuses such a library by the symbol's name; hy4f-vit/tests/missing_export.rs).
#ifndef HY4F_VIT_STUB_WITHOUT_IDENTITY
const char *hy4f_vit_norm_act_identity(void) { return "host stand-in (vit_host_stub.c), not FlashInfer"; }
#endif
