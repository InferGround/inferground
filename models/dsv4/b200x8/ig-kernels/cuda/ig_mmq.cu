/* ig_mmq.cu - llama.cpp MMQ behind a POD FFI (K1 domain-D upgrade).
 *
 * Ports upstream ggml-cuda MMQ (master) as the Q8_0 GEMM: weights stay in
 * ggml standard layout (block_q8_0 = half d + 32 x int8 - byte-identical to
 * the existing ig_kernels q8_0 path, zero weight conversion), activations
 * are quantized to the MMQ block_q8_1_mmq layout (per-32 float scales, row
 * width padded to MATRIX_ROW_PADDING), and the mul_mat_q kernel family
 * (J-tiling sweep + stream-K decomposition with fixup + fallback kernels)
 * runs the GEMM.
 *
 * Only the Q8_0 case is instantiated. Upstream mmq.cu's ggml_tensor
 * unpacking, pool plumbing and MoE-ids path are replaced by the POD entry
 * point below; the ggml context is stubbed (mmq/common.cuh) so the stream-K
 * fixup buffer is bump-allocated from ig_kernels' preq scratch arena via
 * ig_preq_scratch_ptr - sharing its graph-capture safety (allocation only
 * outside capture, prewarm via ig_lane_prewarm / ig_preq_scratch_reserve).
 *
 * Routing: the Rust layer (mmq_route) shape-gates per call after the V2
 * real-machine microbenchmark - weight matrices >= 16M elements (any t) or
 * >= 4M with n_tok >= 8 go MMQ, everything else keeps the legacy kernel
 * (faster there: 1-2 tiles leave the SM grid idle and the 3-launch fixed
 * cost dominates). IG_UPMMQ=1/0 force one side for A-B; MMQ entry failures
 * (scratch/capture) fall back to legacy so the standalone build stays
 * functional.
 */
#include "mmq/common.cuh"
#include "mmq/mmq.cuh"
/* quantize.cu defines quantize_mmq_q8_1_cuda + its kernels; single-TU merge
 * (all kernels are static, the host entry points get no other definition). */
#include "mmq/quantize.cu"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* exported by ig_kernels.cu: borrow the per-device preq scratch arena */
extern "C" void *ig_preq_scratch_ptr(uint64_t bytes);
/* exported by ig_kernels.cu (IG_ATTN_AUX_STREAM=1): the thread-local launch
 * stream redirect. nullptr when unarmed, which is the explicit 0 this entry has
 * always handed to the two launch helpers below; armed, both launches (the
 * activation quantize and the mul_mat_q stream-K case, fixup included) move to
 * the same auxiliary stream, so the chain keeps its order there. */
extern "C" void *ig_launch_stream_get(void);

/* bump pool over the borrowed arena; the lifetime is a single ig_mmq_q8_0
 * call (host-side bump only - kernels launched on the same stream consume
 * the buffers in order, same discipline as ig_q8_0_matmul's arena layout) */
class ig_mmq_pool final : public ggml_cuda_pool {
    char * base;
    size_t off = 0;

public:
    explicit ig_mmq_pool(void * b) : base((char *) b) {}

    void * alloc(size_t size, size_t * actual_size) override {
        if (base == nullptr) return nullptr;
        char * p = base + off;
        off += (size + 255u) & ~size_t(255u);
        if (actual_size != nullptr) *actual_size = size;
        return p;
    }

    void free(void * /*ptr*/, size_t /*size*/) override {}
};

/* Shared body of the dense Q8_0 MMQ entry. `x_row_stride` / `out_row_stride`
 * are in f32 ELEMENTS and let a caller serve a strided row set (the banked
 * o-projection's (token, bank) rows are strided by n_bank*width, so a per-bank
 * launch cannot use the contiguous entry). The contiguous entry below passes
 * (in_dim, out_dim) and is byte-for-byte the previous behaviour: same args,
 * same quantize s01, same dst row stride. */
static int ig_mmq_q8_0_impl(
        void * out_dev,
        const void * w_dev,
        const void * x_dev,
        uint32_t in_dim,
        uint32_t out_dim,
        uint32_t n_tok,
        int64_t x_row_stride,
        int64_t out_row_stride) {
    if (in_dim == 0 || in_dim % 32u != 0 || out_dim == 0 || n_tok == 0) return 0;

    const int  id       = ggml_cuda_get_device();
    const int  cc       = ggml_cuda_info().devices[id].cc;
    const int  nsm      = ggml_cuda_info().devices[id].nsm;
    const bool fallback = out_dim % 128 != 0;

    const int64_t ne10_padded = (int64_t) ((in_dim + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING) * MATRIX_ROW_PADDING;

    /* y quant buffer: one block_q8_1_mmq (144 B) per 128 values of every
     * padded row, plus the J_max tail guard upstream sizes for (mmq.cu). */
    const int J_max = ggml_cuda_mmq_get_J_max(GGML_TYPE_Q8_0, fallback, cc, n_tok);
    const size_t y_bytes = (size_t) n_tok * (size_t) (ne10_padded / QK8_1_MMQ) * sizeof(block_q8_1_mmq)
                         + (size_t) J_max * sizeof(block_q8_1_mmq);
    /* stream-K partial upper bound: block_nums_stream_k.x <= nsm, config.J <=
     * 128, config.I <= 128 floats each (launch_mul_mat_q: nsm * J * I).
     * WP1a's fold reuses this buffer (the partials are the same bytes); its
     * tile_done handshake is NOT taken from here - see the note in mmq.cuh:
     * this arena is shared with other operators, so a counter parked in it
     * would not stay zero between two MMQ calls. */
    const size_t fixup_bytes = (size_t) (nsm > 0 ? nsm : 1) * 128u * 128u * sizeof(float);

    char * arena = (char *) ig_preq_scratch_ptr(y_bytes + fixup_bytes);
    if (arena == nullptr) return 0;

    ig_mmq_pool pool(arena);
    ggml_backend_cuda_context ctx;
    ctx.pool_ptr = &pool;

    char * y = (char *) pool.alloc(y_bytes, nullptr);

    /* The aux-chain launch stream (nullptr = today's behaviour). It also picks
     * the scratch arena inside ig_preq_scratch_ptr: one single-flight block per
     * aux lane (IG_ATTN_AUX_STREAM=3 runs three), so the side chain bumps its
     * own block instead of the main stream's or a sibling lane's. */
    cudaStream_t stream = (cudaStream_t) ig_launch_stream_get();

    /* f32 activations (row-major [n_tok x in_dim], rows `x_row_stride` apart)
     * -> block_q8_1_mmq rows of padded width; D4 ig-layout for Q8_0 weights
     * (float scale per 32). */
    quantize_mmq_q8_1_cuda((const float *) x_dev, nullptr, y, GGML_TYPE_Q8_0,
                           /*ne00*/ in_dim, /*s01*/ x_row_stride, /*s02*/ 1, /*s03*/ 1,
                           /*ne0*/ ne10_padded, /*ne1*/ (int64_t) n_tok, /*ne2*/ 1, /*ne3*/ 1,
                           /*stream*/ stream);

    const int64_t s01 = in_dim / 32;                        /* weight row stride in blocks */
    const int64_t s1  = out_row_stride;                     /* dst row stride in floats */
    const int64_t s12 = (int64_t) n_tok * (ne10_padded / 32) * 9; /* y channel stride in ints (36 B / 32 vals) */
    const int64_t s02 = (int64_t) out_dim * (in_dim / 32);  /* weight channel stride in blocks */
    const int64_t s2  = (int64_t) n_tok * out_row_stride;    /* dst channel stride in floats */

    const mmq_args args = {
        /*x*/ (const char *) w_dev,
        /*type_x*/ GGML_TYPE_Q8_0,
        /*y*/ (const int *) y,
        /*ids_dst*/ nullptr,
        /*expert_bounds*/ nullptr,
        /*dst*/ (float *) out_dev,
        /*y_scale*/ nullptr,
        /*ncols_x*/ in_dim,
        /*nrows_x*/ out_dim,
        /*ncols_dst*/ n_tok,
        /*stride_row_x*/ s01,
        /*ncols_y*/ n_tok,
        /*nrows_dst*/ s1,
        /*nchannels_x*/ 1, /*nchannels_y*/ 1,
        /*stride_channel_x*/ s02, /*stride_channel_y*/ s12, /*stride_channel_dst*/ s2,
        /*nsamples_x*/ 1, /*nsamples_y*/ 1,
        /*stride_sample_x*/ s02, /*stride_sample_y*/ s12, /*stride_sample_dst*/ s2,
        /*ncols_max*/ n_tok};

    mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, args, stream);
    return 1;
}

/* ---------------------------------------------------------------------------
 * WP1a (round 4): stream-K reduction ownership - prewarm and bitwise gate.
 *
 * Prewarm: allocate and zero this launch stream's tile_done slice once, outside
 * any capture (ig_lane_prewarm calls this for the main stream and, under its
 * redirect, for every aux lane). The kernel keeps the slice all-zero from then
 * on: each reducing block clears every slot it consumed.
 *
 * Gate (IG_MMQ_STREAM_K_SELFTEST=1): one-shot, on the first dense MMQ call.
 * The same GEMM is run four times on one deterministic synthetic decode shape
 * and the dst bytes are compared:
 *   A  two-launch path (mul_mat_q + mul_mat_q_stream_k_fixup)        [shipped]
 *   B  in-kernel fold, the tile's last split reduces                 [WP1a]
 *   B2 the fold once more - two replays must agree, which is what
 *      catches a handshake slot that was not reset
 *   C  two-launch path with the partial order REVERSED               [negative]
 * A == B bitwise is the numerics gate (F-3 of the WP1 doc); A != C is the
 * proof that this comparison can fail at all. The shape is fixed on purpose:
 * 4096x4096 with 8 tokens is the decode class where every q8_0 GEMM is split
 * over 148 blocks (ntiles = 32), so a tile really does have several partials
 * and the negative cannot come out equal by accident.
 * ------------------------------------------------------------------------- */

#define DS_MMQ_ST_SELFTEST_OUT 4096u
#define DS_MMQ_ST_SELFTEST_IN  4096u
#define DS_MMQ_ST_SELFTEST_TOK 8u

/* Called by ig_kernels.cu's ig_lane_prewarm (and therefore outside capture). */
extern "C" int ig_mmq_stream_k_prewarm(void) {
    const int id = ggml_cuda_get_device();
    if (id < 0 || id >= GGML_CUDA_MAX_DEVICES) return 0;
    const int nsm = ggml_cuda_info().devices[id].nsm;
    int * p = nullptr;
    /* keyed by the launch stream the MMQ entries use (nullptr = the legacy
     * default stream, which is what the grouped entries pass). */
    const int ok = ig_mmq_stream_k_done(id, (cudaStream_t) ig_launch_stream_get(),
                                        nsm > 0 ? nsm : 1, &p);
    return ok && p != nullptr;
}

static int ig_mmq_selftest_armed(void) {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char * s = getenv("IG_MMQ_STREAM_K_SELFTEST");
    cached = (s != nullptr && s[0] == '1' && s[1] == '\0') ? 1 : 0;
    return cached;
}

static uint32_t ig_mmq_st_rand(uint32_t * s) {
    *s = (*s)*1664525u + 1013904223u;
    return *s >> 8;
}

/* q8_0 weight rows: half d = 1.0h (finite), 32 pseudo-random int8 per block. */
static void ig_mmq_st_fill_w(char * w, size_t nblocks) {
    uint32_t s = 0x5bd1e995u;
    for (size_t b = 0; b < nblocks; b++) {
        char * blk = w + b*sizeof(block_q8_0);
        blk[0] = 0x00;
        blk[1] = 0x3C;
        for (int q = 0; q < 32; q++) {
            blk[2 + q] = (char) (int8_t) (uint8_t) (ig_mmq_st_rand(&s) & 0xFFu);
        }
    }
}

static void ig_mmq_st_fill_x(float * x, size_t n) {
    uint32_t s = 0x12345678u;
    for (size_t i = 0; i < n; i++) {
        const int32_t v = (int32_t) (ig_mmq_st_rand(&s) % 20001u) - 10000;
        x[i] = (float) v / 10000.0f;
    }
}

static size_t ig_mmq_st_diff(const void * a, const void * b, size_t n) {
    const unsigned char * pa = (const unsigned char *) a;
    const unsigned char * pb = (const unsigned char *) b;
    size_t d = 0;
    for (size_t i = 0; i < n; i++) {
        if (pa[i] != pb[i]) d++;
    }
    return d;
}

static int ig_mmq_stream_k_selftest(void) {
    const uint32_t out_dim = DS_MMQ_ST_SELFTEST_OUT;
    const uint32_t in_dim  = DS_MMQ_ST_SELFTEST_IN;
    const uint32_t n_tok   = DS_MMQ_ST_SELFTEST_TOK;
    const size_t w_bytes = (size_t) out_dim * (in_dim / 32u) * sizeof(block_q8_0);
    const size_t x_bytes = (size_t) n_tok * in_dim * sizeof(float);
    const size_t d_bytes = (size_t) n_tok * out_dim * sizeof(float);

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &cap) != cudaSuccess ||
        cap != cudaStreamCaptureStatusNone) {
        printf("IG_MMQ_STREAM_K_SELFTEST verdict=SKIP reason=capturing\n");
        return 0;
    }

    const int id  = ggml_cuda_get_device();
    const int nsm = (id >= 0 && id < GGML_CUDA_MAX_DEVICES) ? ggml_cuda_info().devices[id].nsm : 0;
    int * done = nullptr;
    /* Without the slice the fold would silently be the two-launch path and the
     * comparison would be vacuous, so demand it up front. */
    if (!ig_mmq_stream_k_done(id, (cudaStream_t) ig_launch_stream_get(), nsm > 0 ? nsm : 1, &done) ||
        done == nullptr) {
        printf("IG_MMQ_STREAM_K_SELFTEST verdict=SKIP reason=no_handshake_slice\n");
        return 0;
    }

    char *   hw = (char *)  malloc(w_bytes);
    float *  hx = (float *) malloc(x_bytes);
    float *  ha = (float *) malloc(d_bytes);
    float *  hb = (float *) malloc(d_bytes);
    float *  hc = (float *) malloc(d_bytes);
    float *  hd = (float *) malloc(d_bytes);
    int *    hk = (int *)   malloc((size_t) (nsm > 0 ? nsm : 1) * sizeof(int));
    /* declared before the first goto: C++ forbids jumping over an init */
    int      counters_zero = 0;
    size_t   neg_diff = 0, replay_diff = 0, fold_diff = 0;
    const char * verdict = "FAIL";
    void * dw = nullptr;
    void * dx = nullptr;
    void * da = nullptr;
    void * db = nullptr;
    void * dc = nullptr;
    void * dd = nullptr;
    int ok = hw != nullptr && hx != nullptr && ha != nullptr && hb != nullptr && hc != nullptr &&
             hd != nullptr && hk != nullptr;
    ok = ok && cudaMalloc(&dw, w_bytes) == cudaSuccess && cudaMalloc(&dx, x_bytes) == cudaSuccess &&
         cudaMalloc(&da, d_bytes) == cudaSuccess && cudaMalloc(&db, d_bytes) == cudaSuccess &&
         cudaMalloc(&dc, d_bytes) == cudaSuccess && cudaMalloc(&dd, d_bytes) == cudaSuccess;
    if (!ok) {
        printf("IG_MMQ_STREAM_K_SELFTEST verdict=SKIP reason=alloc\n");
        goto done_out;
    }

    ig_mmq_st_fill_w(hw, (size_t) out_dim * (in_dim / 32u));
    ig_mmq_st_fill_x(hx, (size_t) n_tok * in_dim);
    ok = cudaMemcpy(dw, hw, w_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(dx, hx, x_bytes, cudaMemcpyHostToDevice) == cudaSuccess;

    /* A: shipped two-launch path */
    ig_mmq_fold_force(0);
    ig_mmq_reduce_reverse(0);
    ok = ok && ig_mmq_q8_0_impl(da, dw, dx, in_dim, out_dim, n_tok, in_dim, out_dim) == 1;
    /* B: in-kernel fold, then B2 = the same fold replayed */
    ig_mmq_fold_force(1);
    ok = ok && ig_mmq_q8_0_impl(db, dw, dx, in_dim, out_dim, n_tok, in_dim, out_dim) == 1;
    ok = ok && ig_mmq_q8_0_impl(dc, dw, dx, in_dim, out_dim, n_tok, in_dim, out_dim) == 1;
    /* C: negative - two-launch path, reduction order reversed */
    ig_mmq_fold_force(0);
    ig_mmq_reduce_reverse(1);
    ok = ok && ig_mmq_q8_0_impl(dd, dw, dx, in_dim, out_dim, n_tok, in_dim, out_dim) == 1;
    ig_mmq_fold_force(-1);
    ig_mmq_reduce_reverse(0);

    ok = ok && cudaMemcpy(ha, da, d_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(hb, db, d_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(hc, dc, d_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(hd, dd, d_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(hk, done, (size_t) (nsm > 0 ? nsm : 1) * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess;

    if (!ok) {
        printf("IG_MMQ_STREAM_K_SELFTEST verdict=SKIP reason=launch\n");
        goto done_out;
    }

    counters_zero = 1;
    for (int i = 0; i < (nsm > 0 ? nsm : 1); i++) {
        if (hk[i] != 0) counters_zero = 0;
    }
    neg_diff    = ig_mmq_st_diff(ha, hd, d_bytes);
    replay_diff = ig_mmq_st_diff(hb, hc, d_bytes);
    fold_diff   = ig_mmq_st_diff(ha, hb, d_bytes);

    if (fold_diff == 0 && replay_diff == 0 && counters_zero == 1) {
        verdict = neg_diff != 0 ? "PASS" : "NO_NEGATIVE";
    }
    printf("IG_MMQ_STREAM_K_SELFTEST shape=%ux%ux%u bytes=%zu fold_diff_bytes=%zu "
           "neg_diff_bytes=%zu replay_diff_bytes=%zu counters_zero=%d verdict=%s\n",
           out_dim, in_dim, n_tok, d_bytes, fold_diff, neg_diff, replay_diff, counters_zero, verdict);

done_out:
    if (dw != nullptr) (void) cudaFree(dw);
    if (dx != nullptr) (void) cudaFree(dx);
    if (da != nullptr) (void) cudaFree(da);
    if (db != nullptr) (void) cudaFree(db);
    if (dc != nullptr) (void) cudaFree(dc);
    if (dd != nullptr) (void) cudaFree(dd);
    free(hw);
    free(hx);
    free(ha);
    free(hb);
    free(hc);
    free(hd);
    free(hk);
    return 0;
}

extern "C" int ig_mmq_q8_0(
        void * out_dev,
        const void * w_dev,
        const void * x_dev,
        uint32_t in_dim,
        uint32_t out_dim,
        uint32_t n_tok) {
    /* WP1a gate: one-shot, only when the payload asks for it. */
    static int selftest_ran = 0;
    if (!selftest_ran && ig_mmq_selftest_armed()) {
        selftest_ran = 1;
        (void) ig_mmq_stream_k_selftest();
    }
    return ig_mmq_q8_0_impl(out_dev, w_dev, x_dev, in_dim, out_dim, n_tok,
                            (int64_t) in_dim, (int64_t) out_dim);
}

/* Strided-row twin of ig_mmq_q8_0 (SO-4'' / IG_DENSE_MMQ): the banked
 * o-projection's rows are (token, bank) pairs, so bank b owns rows
 * b, b+n_bank, ... of both x and dst. Serving one bank per launch therefore
 * needs a row stride on both sides; every other argument keeps the dense
 * entry's meaning (weight row-major [out_dim][in_dim] Q8_0, dst row-major
 * [n_tok][out_dim] at `out_row_stride`). Two guards, both hard refusals so a
 * mis-wired caller can never read the wrong bytes:
 *   - a stride narrower than the row (rows would overlap);
 *   - x_row_stride % 4 != 0: the MMQ activation quantizer reads x through
 *     float4 at (row*stride + i0)/4, so an unaligned row base would silently
 *     truncate the index and quantize the wrong elements. */
extern "C" int ig_mmq_q8_0_strided(
        void * out_dev,
        const void * w_dev,
        const void * x_dev,
        uint32_t in_dim,
        uint32_t out_dim,
        uint32_t n_tok,
        uint32_t x_row_stride,
        uint32_t out_row_stride) {
    if (x_row_stride < in_dim || out_row_stride < out_dim) return 0;
    if (x_row_stride % 4u != 0u) return 0;
    return ig_mmq_q8_0_impl(out_dev, w_dev, x_dev, in_dim, out_dim, n_tok,
                            (int64_t) x_row_stride, (int64_t) out_row_stride);
}

/* K3: grouped (MoE) Q8_0 GEMM via upstream MMQ's ids_dst/expert_bounds path.
 * Contract (ported from llama.cpp ggml_cuda_mul_mat_id's MMQ dispatch):
 *   w_dev                : expert weight base, CONTIGUOUS [n_expert][out_dim][in_dim] Q8_0
 *   x_dev                : original activations [n_tok][in_dim] f32
 *   ids_src1_inv[i*n_used+slot] : compact row of (token i, slot)
 *   ids_dst[compact_row] : original row (token*n_used+slot)
 *   expert_bounds[e..e+1] : compact row range of expert e (all n_expert entries)
 *   ncols_max            : max expert group size -> grid ntx
 * dst row stride = out_dim. */
/* S4-lite-K2 (a): explicit-J grouped MoE launch. The automatic sweep
 * (mul_mat_q_switch_J) picks the smallest J that covers ncols_max in a single
 * tile - right for dense GEMM, degenerate for a MoE group whose per-expert
 * column count is ~1: with ids_dst, every tile whose base column is past
 * col_diff exits at the jt*J >= col_diff guard, so a narrow J leaves only the
 * non-empty tiles doing work while a J spanning the whole padded column budget
 * pays a full K loop for a handful of real columns. MoE callers pass the tile
 * width explicitly (j_force); ncols_max still sizes the grid
 * (ntx = ceil(ncols_max/J)), so all real columns stay covered and no compact
 * row can be dropped. j_force must name a config the type has on this arch,
 * otherwise the launch refuses (returns 0 and the caller falls back). */
#define DS_MMQ_LAUNCH_J_CASE(J_) \
    case J_: \
        if (fallback) { \
            launch_mul_mat_q<type, J_, true>(ctx, args, 0); \
        } else { \
            launch_mul_mat_q<type, J_, false>(ctx, args, 0); \
        } \
        return true;

template <ggml_type type>
static bool ig_mmq_launch_grouped_j(ggml_backend_cuda_context & ctx, const mmq_args & args,
                                    bool fallback, int cc, int j_force) {
    if (ggml_cuda_mmq_get_config(type, j_force, fallback, cc).type == GGML_TYPE_COUNT) {
        return false;
    }
    switch (j_force) {
        DS_MMQ_LAUNCH_J_CASE(8)
        DS_MMQ_LAUNCH_J_CASE(16)
        DS_MMQ_LAUNCH_J_CASE(24)
        DS_MMQ_LAUNCH_J_CASE(32)
        DS_MMQ_LAUNCH_J_CASE(48)
        DS_MMQ_LAUNCH_J_CASE(64)
        DS_MMQ_LAUNCH_J_CASE(128)
        default:
            return false;
    }
}
#undef DS_MMQ_LAUNCH_J_CASE

/* j_force == 0 keeps the upstream automatic J sweep (K3 behavior, byte for
 * byte); j_force > 0 is the K2 grouped-MoE tile width. */
extern "C" int ig_mmq_q8_0_grouped_j(
        void * out_dev,
        const void * w_dev,
        const void * x_dev,
        const void * ids_src1_inv_dev,
        const void * ids_dst_dev,
        const void * expert_bounds_dev,
        uint32_t in_dim,
        uint32_t out_dim,
        uint32_t n_tok,
        uint32_t n_used,
        uint32_t n_expert,
        uint32_t ncols_max,
        uint32_t n_valid_rows,
        uint32_t j_force) {
    if (in_dim == 0 || in_dim % 32u != 0 || out_dim == 0 ||
        n_tok == 0 || n_used == 0 || n_expert == 0 || ncols_max == 0 ||
        n_valid_rows == 0 || n_valid_rows > n_tok * n_used ||
        ncols_max > n_valid_rows) {
        return 0;
    }
    if (j_force != 0u && (j_force % 8u != 0u || j_force > 128u)) return 0;

    const int  id       = ggml_cuda_get_device();
    const int  cc       = ggml_cuda_info().devices[id].cc;
    const int  nsm      = ggml_cuda_info().devices[id].nsm;
    const bool fallback = out_dim % 128 != 0;

    const int64_t ne10_padded = (int64_t) ((in_dim + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING) * MATRIX_ROW_PADDING;
    /* W-C: compact rows are the valid pairs only; masked pairs carry -1 in
     * ids_src1_inv and the scatter contraction skips them, so both the
     * activation scratch and the GEMM walk size to this count. */
    const int64_t nrows       = (int64_t) n_valid_rows;

    const int J_max = ggml_cuda_mmq_get_J_max(GGML_TYPE_Q8_0, fallback, cc, (int) ncols_max);
    /* the J-wide y tile may be read up to J-2 entries past the last row */
    const int J_tail = j_force != 0u && (int) j_force > J_max ? (int) j_force : J_max;
    const size_t y_bytes = (size_t) nrows * (size_t) (ne10_padded / QK8_1_MMQ) * sizeof(block_q8_1_mmq)
                         + (size_t) J_tail * sizeof(block_q8_1_mmq);
    const size_t fixup_bytes = (size_t) (nsm > 0 ? nsm : 1) * 128u * 128u * sizeof(float);

    char * arena = (char *) ig_preq_scratch_ptr(y_bytes + fixup_bytes);
    if (arena == nullptr) return 0;

    ig_mmq_pool pool(arena);
    ggml_backend_cuda_context ctx;
    ctx.pool_ptr = &pool;

    char * y = (char *) pool.alloc(y_bytes, nullptr);

    quantize_scatter_mmq_q8_1_cuda((const float *) x_dev, (const int32_t *) ids_src1_inv_dev, y,
                                   GGML_TYPE_Q8_0, /*ne00*/ in_dim, /*stride_token*/ in_dim,
                                   /*ne0*/ ne10_padded, /*n_tokens*/ (int64_t) n_tok,
                                   /*nrows_dst*/ nrows, /*n_expert_used*/ (int) n_used, /*stream*/ 0);

    const int64_t s01 = in_dim / 32;
    const int64_t s02 = (int64_t) out_dim * (in_dim / 32);
    const int64_t s1  = out_dim;

    const mmq_args args = {
        /*x*/ (const char *) w_dev,
        /*type_x*/ GGML_TYPE_Q8_0,
        /*y*/ (const int *) y,
        /*ids_dst*/ (const int32_t *) ids_dst_dev,
        /*expert_bounds*/ (const int32_t *) expert_bounds_dev,
        /*dst*/ (float *) out_dev,
        /*y_scale*/ nullptr,
        /*ncols_x*/ in_dim,
        /*nrows_x*/ out_dim,
        /*ncols_dst*/ nrows,
        /*stride_row_x*/ s01,
        /*ncols_y*/ nrows,
        /*nrows_dst*/ s1,
        /*nchannels_x*/ (int64_t) n_expert,
        /*nchannels_y*/ (int64_t) n_expert,
        /*stride_channel_x*/ s02,
        /*stride_channel_y*/ 0,
        /*stride_channel_dst*/ 0,
        /*nsamples_x*/ 1,
        /*nsamples_y*/ 1,
        /*stride_sample_x*/ s02,
        /*stride_sample_y*/ 0,
        /*stride_sample_dst*/ 0,
        /*ncols_max*/ (int64_t) ncols_max};

    if (j_force != 0u) {
        return ig_mmq_launch_grouped_j<GGML_TYPE_Q8_0>(ctx, args, fallback, cc, (int) j_force) ? 1 : 0;
    }
    mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, args, 0);
    return 1;
}

/* K3 entry point kept byte for byte: automatic J sweep (j_force = 0). */
extern "C" int ig_mmq_q8_0_grouped(
        void * out_dev,
        const void * w_dev,
        const void * x_dev,
        const void * ids_src1_inv_dev,
        const void * ids_dst_dev,
        const void * expert_bounds_dev,
        uint32_t in_dim,
        uint32_t out_dim,
        uint32_t n_tok,
        uint32_t n_used,
        uint32_t n_expert,
        uint32_t ncols_max,
        uint32_t n_valid_rows) {
    return ig_mmq_q8_0_grouped_j(out_dev, w_dev, x_dev, ids_src1_inv_dev, ids_dst_dev,
                                 expert_bounds_dev, in_dim, out_dim, n_tok, n_used, n_expert,
                                 ncols_max, n_valid_rows, 0u);
}

/* K3 (A): grouped (MoE) MXFP4 GEMM via the same upstream ids_dst/expert_bounds
 * path. The activation layout follows the type's MMQ config for the running
 * arch, queried through ggml_cuda_mmq_get_sram_layout():
 *   - Q8_1 (ampere class; this is what sm_100/B200 resolves to, because
 *     GGML_CUDA_CC_BLACKWELL is 1200 and sm_100 has no blackwell config in
 *     this vendored tree): activations are q8_1, byte layout identical to
 *     Q8_0, so this branch mirrors ig_mmq_q8_0_grouped;
 *   - FP4 (cc >= 1200 consumer Blackwell): activations are block_fp4_mmq
 *     (256 values / 144 B).
 * Weight layout: contiguous [n_expert][out_dim][in_dim] MXFP4 (17 B per 32
 * values), channel stride out_dim*(in_dim/32) blocks. dst row stride = out_dim.
 * Returns 0 on arg/scratch failure so the caller keeps the legacy kernel. */
/* j_force == 0 keeps the automatic J sweep; j_force > 0 pins the tile width
 * (S4-lite-K2 (a); see ig_mmq_launch_grouped_j). */
extern "C" int ig_mmq_mxfp4_grouped_j(
        void * out_dev,
        const void * w_dev,
        const void * x_dev,
        const void * ids_src1_inv_dev,
        const void * ids_dst_dev,
        const void * expert_bounds_dev,
        uint32_t in_dim,
        uint32_t out_dim,
        uint32_t n_tok,
        uint32_t n_used,
        uint32_t n_expert,
        uint32_t ncols_max,
        uint32_t n_valid_rows,
        uint32_t j_force) {
    if (in_dim == 0 || in_dim % QK_MXFP4 != 0 || out_dim == 0 ||
        n_tok == 0 || n_used == 0 || n_expert == 0 || ncols_max == 0 ||
        n_valid_rows == 0 || n_valid_rows > n_tok * n_used ||
        ncols_max > n_valid_rows) {
        return 0;
    }
    if (j_force != 0u && (j_force % 8u != 0u || j_force > 128u)) return 0;

    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const int nsm = ggml_cuda_info().devices[id].nsm;
    const bool fallback = out_dim % 128 != 0;

    const int64_t ne10_padded = (int64_t) ((in_dim + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING) * MATRIX_ROW_PADDING;
    /* W-C: same valid-row contraction as the Q8_0 grouped entry. */
    const int64_t nrows       = (int64_t) n_valid_rows;

    const int J_max = ggml_cuda_mmq_get_J_max(GGML_TYPE_MXFP4, fallback, cc, (int) ncols_max);
    /* the J-wide y tile may be read up to J-2 entries past the last row */
    const int J_tail = j_force != 0u && (int) j_force > J_max ? (int) j_force : J_max;
    const bool fp4_layout =
        ggml_cuda_mmq_get_sram_layout(GGML_TYPE_MXFP4, J_max, fallback, cc) == GGML_CUDA_MMQ_SRAM_LAYOUT_FP4;
    const int64_t act_block = fp4_layout ? QK_FP4_MMQ : QK8_1_MMQ;
    const size_t  act_bytes = fp4_layout ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_bytes = (size_t) nrows * (size_t) (ne10_padded / act_block) * act_bytes
                         + (size_t) J_tail * act_bytes;
    const size_t fixup_bytes = (size_t) (nsm > 0 ? nsm : 1) * 128u * 128u * sizeof(float);

    char * arena = (char *) ig_preq_scratch_ptr(y_bytes + fixup_bytes);
    if (arena == nullptr) return 0;

    ig_mmq_pool pool(arena);
    ggml_backend_cuda_context ctx;
    ctx.pool_ptr = &pool;

    char * y = (char *) pool.alloc(y_bytes, nullptr);

    if (fp4_layout) {
        quantize_scatter_mmq_fp4_cuda((const float *) x_dev, (const int32_t *) ids_src1_inv_dev, y, nullptr,
                                      GGML_TYPE_MXFP4, /*use_aligned_float8*/ false,
                                      /*ne00*/ in_dim, /*stride_token*/ in_dim,
                                      /*ne0*/ ne10_padded, /*n_tokens*/ (int64_t) n_tok,
                                      /*nrows_dst*/ nrows, /*n_expert_used*/ (int) n_used, /*stream*/ 0);
    } else {
        quantize_scatter_mmq_q8_1_cuda((const float *) x_dev, (const int32_t *) ids_src1_inv_dev, y,
                                       GGML_TYPE_MXFP4,
                                       /*ne00*/ in_dim, /*stride_token*/ in_dim,
                                       /*ne0*/ ne10_padded, /*n_tokens*/ (int64_t) n_tok,
                                       /*nrows_dst*/ nrows, /*n_expert_used*/ (int) n_used, /*stream*/ 0);
    }

    const int64_t s01 = in_dim / QK_MXFP4;                        /* weight row stride in blocks */
    const int64_t s02 = (int64_t) out_dim * (in_dim / QK_MXFP4); /* weight channel stride in blocks */
    const int64_t s1  = out_dim;                                  /* dst row stride in floats */

    const mmq_args args = {
        /*x*/ (const char *) w_dev,
        /*type_x*/ GGML_TYPE_MXFP4,
        /*y*/ (const int *) y,
        /*ids_dst*/ (const int32_t *) ids_dst_dev,
        /*expert_bounds*/ (const int32_t *) expert_bounds_dev,
        /*dst*/ (float *) out_dev,
        /*y_scale*/ nullptr,
        /*ncols_x*/ in_dim,
        /*nrows_x*/ out_dim,
        /*ncols_dst*/ nrows,
        /*stride_row_x*/ s01,
        /*ncols_y*/ nrows,
        /*nrows_dst*/ s1,
        /*nchannels_x*/ (int64_t) n_expert,
        /*nchannels_y*/ (int64_t) n_expert,
        /*stride_channel_x*/ s02,
        /*stride_channel_y*/ 0,
        /*stride_channel_dst*/ 0,
        /*nsamples_x*/ 1,
        /*nsamples_y*/ 1,
        /*stride_sample_x*/ s02,
        /*stride_sample_y*/ 0,
        /*stride_sample_dst*/ 0,
        /*ncols_max*/ (int64_t) ncols_max};

    if (j_force != 0u) {
        return ig_mmq_launch_grouped_j<GGML_TYPE_MXFP4>(ctx, args, fallback, cc, (int) j_force) ? 1 : 0;
    }
    mul_mat_q_case<GGML_TYPE_MXFP4>(ctx, args, 0);
    return 1;
}

/* K3 entry point kept byte for byte: automatic J sweep (j_force = 0). */
extern "C" int ig_mmq_mxfp4_grouped(
        void * out_dev,
        const void * w_dev,
        const void * x_dev,
        const void * ids_src1_inv_dev,
        const void * ids_dst_dev,
        const void * expert_bounds_dev,
        uint32_t in_dim,
        uint32_t out_dim,
        uint32_t n_tok,
        uint32_t n_used,
        uint32_t n_expert,
        uint32_t ncols_max,
        uint32_t n_valid_rows) {
    return ig_mmq_mxfp4_grouped_j(out_dev, w_dev, x_dev, ids_src1_inv_dev, ids_dst_dev,
                                  expert_bounds_dev, in_dim, out_dim, n_tok, n_used, n_expert,
                                  ncols_max, n_valid_rows, 0u);
}

/* ---- selftest: same shape ladder as the legacy q8_0 selftest plus the hc
 * narrow-out shapes, so both paths are comparable on real hardware. The
 * CPU reference mirrors MMQ semantics: per-32 activation scale d = 1/(127/
 * amax) with roundf (no clamp - amax normalization keeps |q| <= 127), float
 * scale product, dequantized f16 weight scale. */
static uint32_t mmq_test_rand_state = 0x1234abcdu;
static float mmq_test_randf(void) {
    mmq_test_rand_state = mmq_test_rand_state * 1664525u + 1013904223u;
    return (float) (mmq_test_rand_state >> 8) / (float) (1u << 24) * 2.0f - 1.0f;
}

static float mmq_f16_to_f32_host(uint16_t h) {
    uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t man  = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x400) == 0) { man <<= 1; exp--; }
            man &= 0x3FF;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint16_t mmq_f32_to_f16_bits(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp   = (int32_t) ((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t man  = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        man = (man | 0x800000u) >> (1 - exp);
        return (uint16_t) (sign | (man >> 13));
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (man >> 13));
}

static int ig_mmq_selftest_one(uint32_t in_dim, uint32_t n_tok, uint32_t out_dim) {
    const uint32_t blocks = in_dim / 32u;
    unsigned char * w   = (unsigned char *) malloc((uint64_t) out_dim * blocks * 34u);
    float * wf          = (float *) malloc((uint64_t) out_dim * in_dim * sizeof(float));
    float * x           = (float *) malloc((uint64_t) n_tok * in_dim * sizeof(float));
    float * ref         = (float *) calloc((uint64_t) n_tok * out_dim, sizeof(float));
    float * gpu         = (float *) malloc((uint64_t) n_tok * out_dim * sizeof(float));

    for (uint64_t i = 0; i < (uint64_t) n_tok * in_dim; i++) x[i] = mmq_test_randf();
    for (uint32_t r = 0; r < out_dim; r++) {
        for (uint32_t b = 0; b < blocks; b++) {
            float amax = 0.0f, vals[32];
            for (int i = 0; i < 32; i++) {
                vals[i] = mmq_test_randf() * 0.1f;
                float a = fabsf(vals[i]);
                if (a > amax) amax = a;
            }
            float scale = amax / 127.0f;
            unsigned char * blk = w + ((uint64_t) r * blocks + b) * 34u;
            uint16_t s16 = mmq_f32_to_f16_bits(scale);
            blk[0] = (unsigned char) (s16 & 0xFF);
            blk[1] = (unsigned char) (s16 >> 8);
            float s = mmq_f16_to_f32_host(s16);
            for (int i = 0; i < 32; i++) {
                int qi = scale > 0.0f ? (int) lrintf(vals[i] / scale) : 0;
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                blk[2 + i] = (unsigned char) (int8_t) qi;
                wf[(uint64_t) r * in_dim + b * 32u + i] = s * (float) qi;
            }
        }
    }

    /* reference activation quantization per MMQ quantize_mmq_q8_1: threads
     * cover 4 consecutive values, amax/sum exchanged across 8 lanes (32
     * values), q = roundf(x * 127/amax), d = amax/127 (via 1/(127/amax)). */
    int8_t * xq = (int8_t *) malloc((uint64_t) n_tok * in_dim);
    float * xd  = (float *) malloc((uint64_t) n_tok * blocks * sizeof(float));
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t b = 0; b < blocks; b++) {
            const float * xb = x + (uint64_t) t * in_dim + b * 32u;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(xb[i]));
            const float d_inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            const float d     = amax > 0.0f ? 1.0f / d_inv : 0.0f;
            xd[(uint64_t) t * blocks + b] = d;
            for (int i = 0; i < 32; i++)
                xq[(uint64_t) t * in_dim + b * 32u + i] = (int8_t) lrintf(xb[i] * d_inv);
        }
    }
    for (uint32_t t = 0; t < n_tok; t++)
        for (uint32_t r = 0; r < out_dim; r++) {
            float acc = 0.0f;
            for (uint32_t b = 0; b < blocks; b++) {
                const unsigned char * blk = w + ((uint64_t) r * blocks + b) * 34u;
                uint16_t s16 = (uint16_t) (blk[0] | (blk[1] << 8));
                int32_t dot = 0;
                for (int i = 0; i < 32; i++)
                    dot += (int32_t) (int8_t) blk[2 + i]
                         * (int32_t) xq[(uint64_t) t * in_dim + b * 32u + i];
                acc += mmq_f16_to_f32_host(s16) * xd[(uint64_t) t * blocks + b] * (float) dot;
            }
            ref[(uint64_t) t * out_dim + r] = acc;
        }

    void * w_dev = NULL, * x_dev = NULL, * out_dev = NULL;
    const uint64_t w_bytes = (uint64_t) out_dim * blocks * 34u;
    const uint64_t x_bytes = (uint64_t) n_tok * in_dim * sizeof(float);
    const uint64_t o_bytes = (uint64_t) n_tok * out_dim * sizeof(float);
    int ok = cudaMalloc(&w_dev, w_bytes) == cudaSuccess &&
         cudaMalloc(&x_dev, x_bytes) == cudaSuccess &&
         cudaMalloc(&out_dev, o_bytes) == cudaSuccess &&
         cudaMemcpy(w_dev, w, w_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(x_dev, x, x_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
         ig_mmq_q8_0(out_dev, w_dev, x_dev, in_dim, out_dim, n_tok) &&
         cudaDeviceSynchronize() == cudaSuccess &&
         cudaMemcpy(gpu, out_dev, o_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    float maxd = 0.0f, maxref = 0.0f;
    if (ok) {
        for (uint64_t i = 0; i < (uint64_t) n_tok * out_dim; i++) {
            float d = fabsf(gpu[i] - ref[i]);
            if (d > maxd) maxd = d;
            float a = fabsf(ref[i]);
            if (a > maxref) maxref = a;
        }
        ok = maxd <= 2e-3f * (maxref > 1.0f ? maxref : 1.0f);
    } else {
        fprintf(stderr, "ig-mmq-selftest: launch failed (in_dim=%u n_tok=%u out_dim=%u): %s\n",
                in_dim, n_tok, out_dim, cudaGetErrorString(cudaGetLastError()));
    }
    fprintf(stderr, "ig-mmq-selftest in_dim=%u n_tok=%u out_dim=%u: %s (max abs diff %.2e, max |ref| %.2e)\n",
            in_dim, n_tok, out_dim, ok ? "PASS" : "FAIL", (double) maxd, (double) maxref);
    if (w_dev) cudaFree(w_dev);
    if (x_dev) cudaFree(x_dev);
    if (out_dev) cudaFree(out_dev);
    free(w); free(wf); free(x); free(xq); free(xd); free(ref); free(gpu);
    return ok;
}

extern "C" int ig_mmq_selftest(void) {
    /* decode GEMV (J=8), tiled partial tiles, mma batch, narrow-out
     * fallback (64/24) incl. the hc_attn production shape, and a
     * padded-row case (4256 -> 4608) for the quantize tail guard. */
    return ig_mmq_selftest_one(4096, 1, 512) &&
           ig_mmq_selftest_one(4256, 9, 512) &&
           ig_mmq_selftest_one(4096, 16, 512) &&
           ig_mmq_selftest_one(4096, 16, 64) &&
           ig_mmq_selftest_one(16384, 2, 24) &&
           ig_mmq_selftest_one(4256, 40, 512);
}
/* K3 S1': grouped (MoE) Q8_0 GEMM vs the host reference. Exercises the
 * whole grouped contract: the scatter activation quantization (one physical
 * row per token, replicated to its n_used compact rows), the upstream
 * ids_dst/expert_bounds channel walk, and the output scatter back to the
 * original (token, slot) rows. The id tables mirror dsv4::moe_mmq_group
 * (compact rows grouped by expert id, pair order preserved in a group). */
static int ig_mmq_grouped_selftest_one(
        uint32_t in_dim, uint32_t n_tok, uint32_t out_dim,
        uint32_t n_used, uint32_t n_expert, uint32_t mask) {
    const uint32_t blocks = in_dim / 32u;
    const uint32_t npair  = n_tok * n_used;
    const uint64_t ids_bytes = ((uint64_t) npair + 256u) * sizeof(int32_t); /* +J tile tail */

    unsigned char * w   = (unsigned char *) malloc((uint64_t) n_expert * out_dim * blocks * 34u);
    float * x           = (float *) malloc((uint64_t) n_tok * in_dim * sizeof(float));
    float * ref         = (float *) calloc((uint64_t) npair * out_dim, sizeof(float));
    float * gpu         = (float *) malloc((uint64_t) npair * out_dim * sizeof(float));
    uint32_t * eop      = (uint32_t *) malloc((uint64_t) npair * sizeof(uint32_t));
    int32_t * ids_dst   = (int32_t *) calloc((uint64_t) npair + 256u, sizeof(int32_t));
    int32_t * ids_inv   = (int32_t *) calloc(npair, sizeof(int32_t));
    int32_t * bounds    = (int32_t *) calloc((uint64_t) n_expert + 1u, sizeof(int32_t));
    uint32_t * counts   = (uint32_t *) calloc(n_expert, sizeof(uint32_t));
    uint32_t * cursor   = (uint32_t *) malloc((uint64_t) n_expert * sizeof(uint32_t));

    for (uint64_t i = 0; i < (uint64_t) n_tok * in_dim; i++) x[i] = mmq_test_randf();
    for (uint32_t e = 0; e < n_expert; e++) {
        for (uint32_t r = 0; r < out_dim; r++) {
            for (uint32_t b = 0; b < blocks; b++) {
                float amax = 0.0f, vals[32];
                for (int i = 0; i < 32; i++) {
                    vals[i] = mmq_test_randf() * 0.1f;
                    float a = fabsf(vals[i]);
                    if (a > amax) amax = a;
                }
                float scale = amax / 127.0f;
                unsigned char * blk = w + (((uint64_t) e * out_dim + r) * blocks + b) * 34u;
                uint16_t s16 = mmq_f32_to_f16_bits(scale);
                blk[0] = (unsigned char) (s16 & 0xFF);
                blk[1] = (unsigned char) (s16 >> 8);
                for (int i = 0; i < 32; i++) {
                    int qi = scale > 0.0f ? (int) lrintf(vals[i] / scale) : 0;
                    if (qi > 127) qi = 127;
                    if (qi < -127) qi = -127;
                    blk[2 + i] = (unsigned char) (int8_t) qi;
                }
            }
        }
    }
    uint32_t n_valid = 0;
    for (uint32_t p = 0; p < npair; p++) {
        if (mask && (p % 3u) == 0u) { eop[p] = 0xFFFFFFFFu; continue; } /* W-C mask */
        eop[p] = (uint32_t) ((mmq_test_randf() + 1.0f) * 0.5f * (float) n_expert);
        if (eop[p] >= n_expert) eop[p] = n_expert - 1u;
        counts[eop[p]]++;
        n_valid++;
    }
    int32_t acc = 0;
    for (uint32_t e = 0; e < n_expert; e++) {
        bounds[e] = acc;
        acc += (int32_t) counts[e];
        cursor[e] = (uint32_t) bounds[e];
    }
    bounds[n_expert] = acc;
    for (uint32_t p = 0; p < npair; p++) {
        if (mask && eop[p] == 0xFFFFFFFFu) { ids_inv[p] = -1; continue; }
        const uint32_t c = cursor[eop[p]]++;
        ids_dst[c] = (int32_t) p;
        ids_inv[p] = (int32_t) c;
    }
    uint32_t ncols_max = 0;
    for (uint32_t e = 0; e < n_expert; e++) {
        if (counts[e] > ncols_max) ncols_max = counts[e];
    }

    /* host reference: activation quantized once per physical token row
     * (MMQ q8_1), every pair reads its own expert's weight rows. Masked
     * pairs keep the calloc zeros in ref and are never written by the GEMM. */
    int8_t * xq = (int8_t *) malloc((uint64_t) n_tok * in_dim);
    float * xd  = (float *) malloc((uint64_t) n_tok * blocks * sizeof(float));
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t b = 0; b < blocks; b++) {
            const float * xb = x + (uint64_t) t * in_dim + b * 32u;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(xb[i]));
            const float d_inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            xd[(uint64_t) t * blocks + b] = amax > 0.0f ? 1.0f / d_inv : 0.0f;
            for (int i = 0; i < 32; i++)
                xq[(uint64_t) t * in_dim + b * 32u + i] = (int8_t) lrintf(xb[i] * d_inv);
        }
    }
    for (uint32_t p = 0; p < npair; p++) {
        if (mask && eop[p] == 0xFFFFFFFFu) continue;
        const uint32_t t = p / n_used;
        const uint32_t e = eop[p];
        for (uint32_t r = 0; r < out_dim; r++) {
            float sum = 0.0f;
            for (uint32_t b = 0; b < blocks; b++) {
                const unsigned char * blk = w + (((uint64_t) e * out_dim + r) * blocks + b) * 34u;
                uint16_t s16 = (uint16_t) (blk[0] | (blk[1] << 8));
                int32_t dot = 0;
                for (int i = 0; i < 32; i++)
                    dot += (int32_t) (int8_t) blk[2 + i]
                         * (int32_t) xq[(uint64_t) t * in_dim + b * 32u + i];
                sum += mmq_f16_to_f32_host(s16) * xd[(uint64_t) t * blocks + b] * (float) dot;
            }
            ref[(uint64_t) p * out_dim + r] = sum;
        }
    }

    void * w_dev = NULL, * x_dev = NULL, * out_dev = NULL;
    void * inv_dev = NULL, * dst_dev = NULL, * bnd_dev = NULL;
    const uint64_t w_bytes = (uint64_t) n_expert * out_dim * blocks * 34u;
    const uint64_t x_bytes = (uint64_t) n_tok * in_dim * sizeof(float);
    const uint64_t o_bytes = (uint64_t) npair * out_dim * sizeof(float);
    int ok = cudaMalloc(&w_dev, w_bytes) == cudaSuccess &&
         cudaMalloc(&x_dev, x_bytes) == cudaSuccess &&
         cudaMalloc(&out_dev, o_bytes) == cudaSuccess &&
         cudaMalloc(&inv_dev, (uint64_t) npair * 4u) == cudaSuccess &&
         cudaMalloc(&dst_dev, ids_bytes) == cudaSuccess &&
         cudaMalloc(&bnd_dev, ((uint64_t) n_expert + 1u) * 4u) == cudaSuccess &&
         cudaMemcpy(w_dev, w, w_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(x_dev, x, x_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(inv_dev, ids_inv, (uint64_t) npair * 4u, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(dst_dev, ids_dst, ids_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(bnd_dev, bounds, ((uint64_t) n_expert + 1u) * 4u, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemset(out_dev, 0, o_bytes) == cudaSuccess &&
         ig_mmq_q8_0_grouped(out_dev, w_dev, x_dev, inv_dev, dst_dev, bnd_dev,
                             in_dim, out_dim, n_tok, n_used, n_expert, ncols_max, n_valid) &&
         cudaDeviceSynchronize() == cudaSuccess &&
         cudaMemcpy(gpu, out_dev, o_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    float maxd = 0.0f, maxref = 0.0f;
    if (ok) {
        for (uint64_t i = 0; i < (uint64_t) npair * out_dim; i++) {
            float d = fabsf(gpu[i] - ref[i]);
            if (d > maxd) maxd = d;
            float a = fabsf(ref[i]);
            if (a > maxref) maxref = a;
        }
        ok = maxd <= 2e-3f * (maxref > 1.0f ? maxref : 1.0f);
    } else {
        fprintf(stderr, "ig-mmq-grouped-selftest: launch failed (in_dim=%u n_tok=%u out_dim=%u n_used=%u n_expert=%u): %s\n",
                in_dim, n_tok, out_dim, n_used, n_expert, cudaGetErrorString(cudaGetLastError()));
    }
    fprintf(stderr, "ig-mmq-grouped-selftest in_dim=%u n_tok=%u out_dim=%u n_used=%u n_expert=%u ncols_max=%u: %s (max abs diff %.2e, max |ref| %.2e)\n",
            in_dim, n_tok, out_dim, n_used, n_expert, ncols_max,
            ok ? "PASS" : "FAIL", (double) maxd, (double) maxref);
    if (w_dev) cudaFree(w_dev);
    if (x_dev) cudaFree(x_dev);
    if (out_dev) cudaFree(out_dev);
    if (inv_dev) cudaFree(inv_dev);
    if (dst_dev) cudaFree(dst_dev);
    if (bnd_dev) cudaFree(bnd_dev);
    free(w); free(x); free(ref); free(gpu); free(eop); free(ids_dst);
    free(ids_inv); free(bounds); free(counts); free(cursor); free(xq); free(xd);
    return ok;
}

extern "C" int ig_mmq_grouped_selftest(void) {
    /* shared-input MoE at decode/prefill widths (n_used>1), a wide and a
     * narrow out_dim (fallback path), and the single-expert/single-token
     * degenerate case. */
    return ig_mmq_grouped_selftest_one(4096, 1, 512, 6, 4, 0) &&
           ig_mmq_grouped_selftest_one(4096, 16, 512, 6, 8, 0) &&
           ig_mmq_grouped_selftest_one(4096, 16, 64, 6, 8, 0) &&
           ig_mmq_grouped_selftest_one(4096, 2, 512, 1, 1, 0) &&
           /* W-C masked: every third pair is -1 (padding) and must keep its
            * output row zero while the valid compact rows still match. */
           ig_mmq_grouped_selftest_one(4096, 1, 512, 6, 4, 1) &&
           ig_mmq_grouped_selftest_one(4096, 16, 512, 6, 8, 1) &&
           ig_mmq_grouped_selftest_one(4096, 16, 64, 6, 8, 1) &&
           ig_mmq_grouped_selftest_one(4096, 2, 512, 1, 1, 1);
}

/* K3 selftest: MXFP4 grouped GEMM vs the host reference. Same grouped
 * contract as above, but the weights are MXFP4 blocks (17 B: one E8M0
 * exponent + 16 interleaved E2M1 nibbles, low = j / high = j+16) and - on
 * the arch this targets (sm_100/B200) - activations use the q8_1 layout, so
 * the reference dequantizes E2M1 (kvalues_fp4 is the doubled table) times
 * 2^(e-127). The FP4 activation layout (cc >= 1200) is not covered by this
 * reference: the entry then skips with a note instead of failing. */
static const float mmq_e2m1f[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static int ig_mmq_mxfp4_selftest_one(
        uint32_t in_dim, uint32_t n_tok, uint32_t out_dim,
        uint32_t n_used, uint32_t n_expert, uint32_t mask,
        uint32_t ncols_arg, uint32_t j_force) {
    const uint32_t blocks = in_dim / 32u;
    const uint32_t npair  = n_tok * n_used;
    const uint64_t ids_bytes = ((uint64_t) npair + 256u) * sizeof(int32_t); /* +J tile tail */

    unsigned char * w   = (unsigned char *) malloc((uint64_t) n_expert * out_dim * blocks * 17u);
    float * x           = (float *) malloc((uint64_t) n_tok * in_dim * sizeof(float));
    float * ref         = (float *) calloc((uint64_t) npair * out_dim, sizeof(float));
    float * gpu         = (float *) malloc((uint64_t) npair * out_dim * sizeof(float));
    uint32_t * eop      = (uint32_t *) malloc((uint64_t) npair * sizeof(uint32_t));
    int32_t * ids_dst   = (int32_t *) calloc((uint64_t) npair + 256u, sizeof(int32_t));
    int32_t * ids_inv   = (int32_t *) calloc(npair, sizeof(int32_t));
    int32_t * bounds    = (int32_t *) calloc((uint64_t) n_expert + 1u, sizeof(int32_t));
    uint32_t * counts   = (uint32_t *) calloc(n_expert, sizeof(uint32_t));
    uint32_t * cursor   = (uint32_t *) malloc((uint64_t) n_expert * sizeof(uint32_t));

    for (uint64_t i = 0; i < (uint64_t) n_tok * in_dim; i++) x[i] = mmq_test_randf();
    for (uint32_t e = 0; e < n_expert; e++) {
        for (uint32_t r = 0; r < out_dim; r++) {
            for (uint32_t b = 0; b < blocks; b++) {
                unsigned char * blk = w + (((uint64_t) e * out_dim + r) * blocks + b) * 17u;
                /* E8M0 exponent kept mild so the dequant stays finite/representable */
                blk[0] = (unsigned char) (124 + (int) ((mmq_test_randf() + 1.0f) * 3.0f));
                for (int i = 0; i < 16; i++) {
                    const unsigned lo = (unsigned) ((mmq_test_randf() + 1.0f) * 8.0f) & 0xFu;
                    const unsigned hi = (unsigned) ((mmq_test_randf() + 1.0f) * 8.0f) & 0xFu;
                    blk[1 + i] = (unsigned char) (lo | (hi << 4));
                }
            }
        }
    }
    uint32_t n_valid = 0;
    for (uint32_t p = 0; p < npair; p++) {
        if (mask && (p % 3u) == 0u) { eop[p] = 0xFFFFFFFFu; continue; } /* W-C mask */
        eop[p] = (uint32_t) ((mmq_test_randf() + 1.0f) * 0.5f * (float) n_expert);
        if (eop[p] >= n_expert) eop[p] = n_expert - 1u;
        counts[eop[p]]++;
        n_valid++;
    }
    int32_t acc = 0;
    for (uint32_t e = 0; e < n_expert; e++) {
        bounds[e] = acc;
        acc += (int32_t) counts[e];
        cursor[e] = (uint32_t) bounds[e];
    }
    bounds[n_expert] = acc;
    for (uint32_t p = 0; p < npair; p++) {
        if (mask && eop[p] == 0xFFFFFFFFu) { ids_inv[p] = -1; continue; }
        const uint32_t c = cursor[eop[p]]++;
        ids_dst[c] = (int32_t) p;
        ids_inv[p] = (int32_t) c;
    }
    uint32_t ncols_max = 0;
    for (uint32_t e = 0; e < n_expert; e++) {
        if (counts[e] > ncols_max) ncols_max = counts[e];
    }
    /* K2 calling convention: the caller only knows the padded column budget
     * (n_tok*n_used), not the per-expert maximum, so it passes that budget as
     * ncols_max together with an explicit tile width. Cover that here: the
     * grid (ntx = ceil(ncols_max/J)) must still span every compact row, i.e.
     * the covered column count has to reach the true maximum group. */
    if (ncols_arg != 0u) {
        if (ncols_arg > n_valid) ncols_arg = n_valid;
        ncols_max = ncols_arg;
    }

    /* host reference: q8_1 activations (same as the Q8_0 grouped test) and
     * MXFP4 weights dequantized as e2m1[code] * 2^(e-127). */
    int8_t * xq = (int8_t *) malloc((uint64_t) n_tok * in_dim);
    float * xd  = (float *) malloc((uint64_t) n_tok * blocks * sizeof(float));
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t b = 0; b < blocks; b++) {
            const float * xb = x + (uint64_t) t * in_dim + b * 32u;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(xb[i]));
            const float d_inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            xd[(uint64_t) t * blocks + b] = amax > 0.0f ? 1.0f / d_inv : 0.0f;
            for (int i = 0; i < 32; i++)
                xq[(uint64_t) t * in_dim + b * 32u + i] = (int8_t) lrintf(xb[i] * d_inv);
        }
    }
    for (uint32_t p = 0; p < npair; p++) {
        if (mask && eop[p] == 0xFFFFFFFFu) continue;
        const uint32_t t = p / n_used;
        const uint32_t e = eop[p];
        for (uint32_t r = 0; r < out_dim; r++) {
            float sum = 0.0f;
            for (uint32_t b = 0; b < blocks; b++) {
                const unsigned char * blk = w + (((uint64_t) e * out_dim + r) * blocks + b) * 17u;
                const int eb = (int) blk[0];
                const float wscale = eb <= 0 ? 0.0f : ldexpf(1.0f, eb - 127);
                float dot = 0.0f;
                for (int i = 0; i < 16; i++) {
                    const unsigned char q = blk[1 + i];
                    dot += mmq_e2m1f[q & 0x0Fu] * (float) xq[(uint64_t) t * in_dim + b * 32u + i];
                    dot += mmq_e2m1f[q >> 4]     * (float) xq[(uint64_t) t * in_dim + b * 32u + 16 + i];
                }
                sum += wscale * xd[(uint64_t) t * blocks + b] * dot;
            }
            ref[(uint64_t) p * out_dim + r] = sum;
        }
    }

    void * w_dev = NULL, * x_dev = NULL, * out_dev = NULL;
    void * inv_dev = NULL, * dst_dev = NULL, * bnd_dev = NULL;
    const uint64_t w_bytes = (uint64_t) n_expert * out_dim * blocks * 17u;
    const uint64_t x_bytes = (uint64_t) n_tok * in_dim * sizeof(float);
    const uint64_t o_bytes = (uint64_t) npair * out_dim * sizeof(float);
    int ok = cudaMalloc(&w_dev, w_bytes) == cudaSuccess &&
         cudaMalloc(&x_dev, x_bytes) == cudaSuccess &&
         cudaMalloc(&out_dev, o_bytes) == cudaSuccess &&
         cudaMalloc(&inv_dev, (uint64_t) npair * 4u) == cudaSuccess &&
         cudaMalloc(&dst_dev, ids_bytes) == cudaSuccess &&
         cudaMalloc(&bnd_dev, ((uint64_t) n_expert + 1u) * 4u) == cudaSuccess &&
         cudaMemcpy(w_dev, w, w_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(x_dev, x, x_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(inv_dev, ids_inv, (uint64_t) npair * 4u, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(dst_dev, ids_dst, ids_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(bnd_dev, bounds, ((uint64_t) n_expert + 1u) * 4u, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemset(out_dev, 0, o_bytes) == cudaSuccess &&
         ig_mmq_mxfp4_grouped_j(out_dev, w_dev, x_dev, inv_dev, dst_dev, bnd_dev,
                                in_dim, out_dim, n_tok, n_used, n_expert, ncols_max, n_valid,
                                j_force) &&
         cudaDeviceSynchronize() == cudaSuccess &&
         cudaMemcpy(gpu, out_dev, o_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    float maxd = 0.0f, maxref = 0.0f;
    if (ok) {
        for (uint64_t i = 0; i < (uint64_t) npair * out_dim; i++) {
            float d = fabsf(gpu[i] - ref[i]);
            if (d > maxd) maxd = d;
            float a = fabsf(ref[i]);
            if (a > maxref) maxref = a;
        }
        ok = maxd <= 2e-3f * (maxref > 1.0f ? maxref : 1.0f);
    } else {
        fprintf(stderr, "ig-mmq-mxfp4-selftest: launch failed (in_dim=%u n_tok=%u out_dim=%u n_used=%u n_expert=%u): %s\n",
                in_dim, n_tok, out_dim, n_used, n_expert, cudaGetErrorString(cudaGetLastError()));
    }
    fprintf(stderr, "ig-mmq-mxfp4-selftest in_dim=%u n_tok=%u out_dim=%u n_used=%u n_expert=%u ncols_max=%u n_valid=%u j_force=%u: %s (max abs diff %.2e, max |ref| %.2e)\n",
            in_dim, n_tok, out_dim, n_used, n_expert, ncols_max, n_valid, j_force,
            ok ? "PASS" : "FAIL", (double) maxd, (double) maxref);
    if (w_dev) cudaFree(w_dev);
    if (x_dev) cudaFree(x_dev);
    if (out_dev) cudaFree(out_dev);
    if (inv_dev) cudaFree(inv_dev);
    if (dst_dev) cudaFree(dst_dev);
    if (bnd_dev) cudaFree(bnd_dev);
    free(w); free(x); free(ref); free(gpu); free(eop); free(ids_dst);
    free(ids_inv); free(bounds); free(counts); free(cursor); free(xq); free(xd);
    return ok;
}

extern "C" int ig_mmq_mxfp4_selftest(void) {
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    const int J = ggml_cuda_mmq_get_J_max(GGML_TYPE_MXFP4, false, cc, 64);
    if (ggml_cuda_mmq_get_sram_layout(GGML_TYPE_MXFP4, J, false, cc) != GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1) {
        fprintf(stderr, "ig-mmq-mxfp4-selftest: FP4 activation layout (cc >= 1200) not covered by the q8_1 reference - skipped\n");
        return 1;
    }
    return ig_mmq_mxfp4_selftest_one(4096, 16, 2048, 6, 8, 0, 0, 0) &&   /* gate/up production shape */
           ig_mmq_mxfp4_selftest_one(2048, 16, 4096, 6, 4, 0, 0, 0) &&   /* down production shape */
           ig_mmq_mxfp4_selftest_one(4096, 16, 64, 6, 8, 0, 0, 0) &&     /* narrow out (fallback path) */
           ig_mmq_mxfp4_selftest_one(4096, 2, 512, 1, 1, 0, 0, 0) &&     /* single-expert degenerate */
           /* W-C masked: same -1 padding contract on the FP4 fallback arm. */
           ig_mmq_mxfp4_selftest_one(4096, 16, 2048, 6, 8, 1, 0, 0) &&
           ig_mmq_mxfp4_selftest_one(2048, 16, 4096, 6, 4, 1, 0, 0) &&
           ig_mmq_mxfp4_selftest_one(4096, 16, 64, 6, 8, 1, 0, 0) &&
           ig_mmq_mxfp4_selftest_one(4096, 2, 512, 1, 1, 1, 0, 0) &&
           /* S4-lite-K2 (a): explicit J with the padded column budget as
            * ncols_max - the exact MoE calling convention (the per-expert
            * maximum is unknown to the caller, so J is pinned instead of
            * letting the sweep widen the tile to the whole budget). */
           ig_mmq_mxfp4_selftest_one(4096, 16, 2048, 6, 8, 0, 96, 8) &&
           ig_mmq_mxfp4_selftest_one(2048, 16, 4096, 6, 4, 0, 64, 8) &&
           ig_mmq_mxfp4_selftest_one(4096, 16, 2048, 6, 8, 1, 96, 8) &&
           ig_mmq_mxfp4_selftest_one(2048, 16, 4096, 6, 4, 1, 64, 8) &&
           ig_mmq_mxfp4_selftest_one(4096, 16, 2048, 6, 8, 0, 96, 16) &&
           ig_mmq_mxfp4_selftest_one(4096, 16, 2048, 6, 8, 0, 96, 32) &&
           ig_mmq_mxfp4_selftest_one(4096, 16, 64, 6, 8, 0, 96, 8) &&   /* fallback tile */
           /* ill-formed / unsupported J must refuse so the caller can fall
            * back to the legacy kernel instead of aborting in the switch. */
           ig_mmq_mxfp4_grouped_j(NULL, NULL, NULL, NULL, NULL, NULL, 4096, 2048, 16, 6, 8,
                                  96, 96, 7) == 0 &&
           ig_mmq_mxfp4_grouped_j(NULL, NULL, NULL, NULL, NULL, NULL, 4096, 2048, 16, 6, 8,
                                  96, 96, 999) == 0;
}

/* ---- V2 real-machine microbenchmark: production shapes from
 * the S13b-0 audit table, legacy ig_q8_0_matmul vs the MMQ port, CUDA-event
 * timed. Pure perf harness - correctness is the selftest's job above, so
 * the weight/activation builders emit cheap random data (fixed f16 scale +
 * random int8 quants, random f32 activations) with no host reference. */
extern "C" int ig_q8_0_matmul(void * out_dev, const void * w_dev, const void * x_dev,
                              uint32_t in_dim, uint32_t out_dim, uint32_t n_tok);

/* Returns the average time per call (µs); returns <0 on failure. Each path warms up separately and
 * is then timed as a whole; sequential execution shares the preq scratch arena (consumed in call
 * order within the same stream, so it is safe). */
static double mmq_bench_one(uint32_t in_dim, uint32_t out_dim, uint32_t n_tok,
                            int use_mmq, int iters) {
    const uint32_t blocks = in_dim / 32u;
    const uint64_t w_bytes = (uint64_t) out_dim * blocks * 34u;
    const uint64_t x_bytes = (uint64_t) n_tok * in_dim * sizeof(float);
    const uint64_t o_bytes = (uint64_t) n_tok * out_dim * sizeof(float);

    unsigned char * w = (unsigned char *) malloc(w_bytes);
    float * x         = (float *) malloc(x_bytes);
    if (!w || !x) { free(w); free(x); return -1.0; }
    /* Fixed f16 scale=0.01 bit pattern + random int8: pure performance load, values are meaningless */
    const uint16_t s16 = mmq_f32_to_f16_bits(0.01f);
    for (uint64_t i = 0; i < w_bytes; i += 34u) {
        w[i]     = (unsigned char) (s16 & 0xFF);
        w[i + 1] = (unsigned char) (s16 >> 8);
        for (int q = 0; q < 32; q++) w[i + 2u + q] = (unsigned char) (int) (mmq_test_randf() * 100.0f);
    }
    for (uint64_t i = 0; i < (uint64_t) n_tok * in_dim; i++) x[i] = mmq_test_randf();

    void * w_dev = NULL, * x_dev = NULL, * out_dev = NULL;
    double us = -1.0;
    if (cudaMalloc(&w_dev, w_bytes) == cudaSuccess &&
        cudaMalloc(&x_dev, x_bytes) == cudaSuccess &&
        cudaMalloc(&out_dev, o_bytes) == cudaSuccess &&
        cudaMemcpy(w_dev, w, w_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(x_dev, x, x_bytes, cudaMemcpyHostToDevice) == cudaSuccess) {
        int ok = 1;
        for (int i = 0; i < 3 && ok; i++) /* warmup (includes the first-round lazy scratch warm-up) */
            ok = use_mmq ? ig_mmq_q8_0(out_dev, w_dev, x_dev, in_dim, out_dim, n_tok)
                         : ig_q8_0_matmul(out_dev, w_dev, x_dev, in_dim, out_dim, n_tok);
        cudaError_t e = cudaDeviceSynchronize();
        if (ok && e == cudaSuccess) {
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            cudaEventRecord(ev0);
            for (int i = 0; i < iters; i++)
                if (!(use_mmq ? ig_mmq_q8_0(out_dev, w_dev, x_dev, in_dim, out_dim, n_tok)
                              : ig_q8_0_matmul(out_dev, w_dev, x_dev, in_dim, out_dim, n_tok))) { ok = 0; break; }
            cudaEventRecord(ev1);
            if (ok && cudaEventSynchronize(ev1) == cudaSuccess) {
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                us = (double) ms * 1000.0 / (double) iters;
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
        } else if (ok) {
            fprintf(stderr, "ig-mmq-bench: warmup sync failed (in=%u out=%u t=%u mmq=%d): %s\n",
                    in_dim, out_dim, n_tok, use_mmq, cudaGetErrorString(e));
        }
    }
    if (w_dev) cudaFree(w_dev);
    if (x_dev) cudaFree(x_dev);
    if (out_dev) cudaFree(out_dev);
    free(w);
    free(x);
    return us;
}

extern "C" int ig_mmq_bench(int iters) {
    static const struct { const char * name; uint32_t in_dim, out_dim; } shapes[] = {
        {"q_a",         4096,  1024},
        {"q_b",         1024, 32768},
        {"kv_comp",     4096,   512},
        {"idx_kv_gate", 4096,   128},
        {"idx_q_b",     1024,  8192},
        {"idx_proj",    4096,    64},
        {"attn_output", 8192,  4096},
    };
    static const uint32_t toks[] = {1, 16, 64};
    if (iters <= 0) iters = 100;
    int failures = 0;
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        for (size_t t = 0; t < sizeof(toks) / sizeof(toks[0]); t++) {
            const uint32_t in_dim = shapes[s].in_dim, out_dim = shapes[s].out_dim, n_tok = toks[t];
            const double legacy = mmq_bench_one(in_dim, out_dim, n_tok, 0, iters);
            const double mmq    = mmq_bench_one(in_dim, out_dim, n_tok, 1, iters);
            if (legacy < 0.0 || mmq < 0.0) {
                failures++;
                fprintf(stderr, "ig-mmq-bench name=%s in=%u out=%u t=%u: FAIL (legacy %.1f, mmq %.1f)\n",
                        shapes[s].name, in_dim, out_dim, n_tok, legacy, mmq);
                continue;
            }
            printf("ig-mmq-bench name=%s in=%u out=%u t=%u legacy_us=%.2f mmq_us=%.2f speedup=%.3f\n",
                   shapes[s].name, in_dim, out_dim, n_tok, legacy, mmq, legacy / mmq);
            fflush(stdout);
        }
    }
    return failures == 0;
}
