/* ig-mhc glue (K2-4): extern "C" surface over the vendored FlashInfer
 * mhc TUs (cuda/mhc-kernels/{mhc_pre_big_fuse.cu,mhc_post.cu}, upstream
 * flashinfer-ai/flashinfer main csrc/mhc/, Apache-2.0) — the DSV4
 * domain-C mHC (mixture-of-hyper-connections, HC = 4) pair selected in
 * K0-3. The vendored TUs stay verbatim; their #include "tvm_ffi_utils.h"
 * picks up the shim next to them (TensorView/CHECK/DeviceGuard subset —
 * the real header would drag the whole tvm-ffi C++ runtime closure).
 * Every ig-side adaptation lives here.
 *
 * Wrappers:
 *   ig_mhc_pre_big_fuse         pre-map: (dot_mix, sqrsum) from the
 *                               control GEMM (+ optional split-K halves,
 *                               num_splits in {1,2,4,8,16}, the kernel
 *                               sums the splits) ->
 *                               rstd = rsqrt(sqrsum/(4H) + rms_eps) ->
 *                               sigmoid(pre)+pre_eps / sigmoid(post)*mult /
 *                               Sinkhorn(comb, sinkhorn_repeat iters), and
 *                               layer_input = sum_j pre[j]*residual[j] (bf16)
 *   ig_mhc_pre_big_fuse_prenorm same without the sqrsum input: the kernel
 *                               computes the residual sum of squares itself
 *   ig_mhc_post                 post-map: out[t][i] = x[t]*post[t][i] +
 *                               sum_j comb[t][j][i]*residual[t][j] (bf16)
 *
 * Layouts (upstream contract, all contiguous row-major):
 *   residual      [T, 4, H] bf16    4 residual streams
 *   dot_mix       [T, 24] f32 (splits=1) / [S, T, 24] f32 (split halves)
 *   sqrsum        [T] f32 (splits=1) / [S, T] f32
 *   mhc_scale     [3]  f32          affine scales: pre / post / comb
 *   mhc_base      [24] f32          affine bases: pre[4] | post[4] | comb[16]
 *   post_mix      [T, 4] f32        out
 *   comb_mix      [T, 4, 4] f32     out, [stream j][slot i]
 *   layer_input   [T, H] bf16       out
 *   x             [T, H] bf16       post
 *   out           [T, 4, H] bf16    post
 *
 * Every upstream TVM_FFI_ICHECK constraint (which aborts, not returns)
 * is pre-checked here; a refused call surfaces as 0 so the Rust layer
 * can Err before anything launches (comp-kernels glue convention).
 * Shapes are glue-constructed so the upstream shape checks hold by
 * construction; the ds ABI carries T/H explicitly instead.
 */

#include "mhc-kernels/tvm_ffi_utils.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

/* Vendored entry points (defined in the verbatim TUs; signatures must
 * match the two mhc-kernels .cu files exactly). */
namespace flashinfer::mhc {
void mhc_pre_big_fuse(TensorView post_mix, TensorView comb_mix, TensorView layer_input,
                      TensorView dot_mix, TensorView sqrsum, TensorView residual,
                      TensorView mhc_scale, TensorView mhc_base, int64_t K, double rms_eps,
                      double mhc_pre_eps, double mhc_sinkhorn_eps, double mhc_post_mult_value,
                      int64_t sinkhorn_repeat, int64_t num_splits, int64_t block_size);
void mhc_pre_big_fuse_with_prenorm(TensorView post_mix, TensorView comb_mix,
                                   TensorView layer_input, TensorView dot_mix,
                                   TensorView residual, TensorView mhc_scale,
                                   TensorView mhc_base, double rms_eps, double mhc_pre_eps,
                                   double mhc_sinkhorn_eps, double mhc_post_mult_value,
                                   int64_t sinkhorn_repeat, int64_t block_size);
void mhc_post_on_stream(TensorView out, TensorView x, TensorView residual,
                        TensorView post_layer_mix, TensorView comb_res_mix, cudaStream_t stream);
}  // namespace flashinfer::mhc

namespace fmhc = flashinfer::mhc;

/* ---- wrappers ---------------------------------------------------------- */

static DLDevice cur_device()
{
    int dev = 0;
    cudaGetDevice(&dev); /* best effort: stays 0 on failure */
    return DLDevice{kDLCUDA, dev};
}

extern "C" int ig_mhc_pre_big_fuse(
    void *post_mix, void *comb_mix, void *layer_input, const void *dot_mix,
    const void *sqrsum, const void *residual, const void *mhc_scale, const void *mhc_base,
    int64_t total_tokens, int64_t H, int64_t K, double rms_eps, double mhc_pre_eps,
    double mhc_sinkhorn_eps, double mhc_post_mult_value, int64_t sinkhorn_repeat,
    int64_t num_splits, int64_t block_size)
{
    if (!post_mix || !comb_mix || !layer_input || !dot_mix || !sqrsum || !residual
        || !mhc_scale || !mhc_base)
        return 0;
    if (total_tokens < 0)
        return 0;
    if (total_tokens == 0)
        return 1; /* upstream early-out: nothing to launch */
    if (H < 1 || (H % 8) != 0) /* kVecWidth */
        return 0;
    if (K != 4 * H) /* DSV4: RMS over the whole [4, H] residual (upstream
                       with_prenorm hardcodes kHc4*H; keep the plain path
                       on the same semantic so both agree) */
        return 0;
    if (sinkhorn_repeat < 1)
        return 0;
    if (num_splits != 1 && num_splits != 2 && num_splits != 4 && num_splits != 8
        && num_splits != 16)
        return 0;

    DLDevice const dv = cur_device();
    TensorView v_post(post_mix, {total_tokens, 4}, dl_float32, dv);
    TensorView v_comb(comb_mix, {total_tokens, 4, 4}, dl_float32, dv);
    TensorView v_layer(layer_input, {total_tokens, H}, dl_bfloat16, dv);
    TensorView v_res(residual, {total_tokens, 4, H}, dl_bfloat16, dv);
    TensorView v_scale(mhc_scale, {3}, dl_float32, dv);
    TensorView v_base(mhc_base, {24}, dl_float32, dv);
    if (num_splits == 1) {
        TensorView v_dot(dot_mix, {total_tokens, 24}, dl_float32, dv);
        TensorView v_sq(sqrsum, {total_tokens}, dl_float32, dv);
        fmhc::mhc_pre_big_fuse(v_post, v_comb, v_layer, v_dot, v_sq, v_res, v_scale, v_base, K,
                               rms_eps, mhc_pre_eps, mhc_sinkhorn_eps, mhc_post_mult_value,
                               sinkhorn_repeat, num_splits, block_size);
    } else {
        TensorView v_dot(dot_mix, {num_splits, total_tokens, 24}, dl_float32, dv);
        TensorView v_sq(sqrsum, {num_splits, total_tokens}, dl_float32, dv);
        fmhc::mhc_pre_big_fuse(v_post, v_comb, v_layer, v_dot, v_sq, v_res, v_scale, v_base, K,
                               rms_eps, mhc_pre_eps, mhc_sinkhorn_eps, mhc_post_mult_value,
                               sinkhorn_repeat, num_splits, block_size);
    }
    return cudaGetLastError() == cudaSuccess;
}

extern "C" int ig_mhc_pre_big_fuse_prenorm(
    void *post_mix, void *comb_mix, void *layer_input, const void *dot_mix,
    const void *residual, const void *mhc_scale, const void *mhc_base, int64_t total_tokens,
    int64_t H, double rms_eps, double mhc_pre_eps, double mhc_sinkhorn_eps,
    double mhc_post_mult_value, int64_t sinkhorn_repeat, int64_t block_size)
{
    if (!post_mix || !comb_mix || !layer_input || !dot_mix || !residual || !mhc_scale
        || !mhc_base)
        return 0;
    if (total_tokens < 0)
        return 0;
    if (total_tokens == 0)
        return 1;
    if (H < 1 || (H % 8) != 0)
        return 0;
    if (sinkhorn_repeat < 1)
        return 0;

    DLDevice const dv = cur_device();
    TensorView v_post(post_mix, {total_tokens, 4}, dl_float32, dv);
    TensorView v_comb(comb_mix, {total_tokens, 4, 4}, dl_float32, dv);
    TensorView v_layer(layer_input, {total_tokens, H}, dl_bfloat16, dv);
    TensorView v_dot(dot_mix, {total_tokens, 24}, dl_float32, dv);
    TensorView v_res(residual, {total_tokens, 4, H}, dl_bfloat16, dv);
    TensorView v_scale(mhc_scale, {3}, dl_float32, dv);
    TensorView v_base(mhc_base, {24}, dl_float32, dv);
    fmhc::mhc_pre_big_fuse_with_prenorm(v_post, v_comb, v_layer, v_dot, v_res, v_scale, v_base,
                                        rms_eps, mhc_pre_eps, mhc_sinkhorn_eps,
                                        mhc_post_mult_value, sinkhorn_repeat, block_size);
    return cudaGetLastError() == cudaSuccess;
}

static int mhc_post_on(
    void *out, const void *x, const void *residual, const void *post_layer_mix,
    const void *comb_res_mix, int64_t total_tokens, int64_t H, cudaStream_t stream)
{
    if (!out || !x || !residual || !post_layer_mix || !comb_res_mix)
        return 0;
    if (total_tokens < 0)
        return 0;
    if (total_tokens == 0)
        return 1;
    if (H < 1) /* H % 8 not required: scalar fallback arm */
        return 0;

    DLDevice const dv = cur_device();
    TensorView v_out(out, {total_tokens, 4, H}, dl_bfloat16, dv);
    TensorView v_x(x, {total_tokens, H}, dl_bfloat16, dv);
    TensorView v_res(residual, {total_tokens, 4, H}, dl_bfloat16, dv);
    TensorView v_post(post_layer_mix, {total_tokens, 4}, dl_float32, dv);
    TensorView v_comb(comb_res_mix, {total_tokens, 4, 4}, dl_float32, dv);
    fmhc::mhc_post_on_stream(v_out, v_x, v_res, v_post, v_comb, stream);
    return cudaGetLastError() == cudaSuccess;
}

extern "C" int ig_mhc_post(
    void *out, const void *x, const void *residual, const void *post_layer_mix,
    const void *comb_res_mix, int64_t total_tokens, int64_t H)
{
    return mhc_post_on(out, x, residual, post_layer_mix, comb_res_mix, total_tokens, H, nullptr);
}

extern "C" int ig_mhc_post_on_stream(
    void *out, const void *x, const void *residual, const void *post_layer_mix,
    const void *comb_res_mix, int64_t total_tokens, int64_t H, void *stream)
{
    if (!stream) {
        return 0;
    }
    try {
        return mhc_post_on(out, x, residual, post_layer_mix, comb_res_mix,
                           total_tokens, H, static_cast<cudaStream_t>(stream));
    } catch (...) {
        return 0;
    }
}

/* K2-5c slot-pool <-> compact-row bridge kernels (ig_mhc_pool_gather /
 * ig_mhc_gather_pack_bf16 / ig_mhc_unpack_scatter_bf16) live in
 * ig_kernels.cu next to the pack/unpack pair: they need device launch
 * syntax, and this TU must stay host-only so the sandbox g++ -fsyntax-only
 * gate keeps covering it (sandbox-verify step 6). */

/* ---- selftest ----------------------------------------------------------- */

namespace {

uint32_t lcg_state = 0xC0FFEEu;
float lcg_randf()
{
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (float)(lcg_state >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f;
}

/* bf16 round-trip: mirrors the kernels' __float2bfloat16_rn stores
 * (host side of cuda_bf16.h provides the same rounding). */
float bf16rt(float x)
{
    return __bfloat162float(__float2bfloat16_rn(x));
}

struct DevBuf {
    void *p = nullptr;
    bool alloc(size_t bytes)
    {
        return p == nullptr && cudaMalloc(&p, bytes ? bytes : 1) == cudaSuccess;
    }
    ~DevBuf()
    {
        if (p)
            cudaFree(p);
    }
};

bool upload_f32(const std::vector<float> &h, void *dev)
{
    return cudaMemcpy(dev, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice)
        == cudaSuccess;
}

/* host f32 values are already bf16-quantized (bf16rt at generation), so
 * the __float2bfloat16_rn here is exact and device + twin see identical
 * element values (comp-kernels selftest convention). */
bool upload_bf16(const std::vector<float> &h, void *dev)
{
    std::vector<__nv_bfloat16> q(h.size());
    for (size_t i = 0; i < h.size(); ++i)
        q[i] = __float2bfloat16_rn(h[i]);
    return cudaMemcpy(dev, q.data(), q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice)
        == cudaSuccess;
}

bool download_bf16(const void *dev, std::vector<float> &h)
{
    std::vector<__nv_bfloat16> q(h.size());
    if (cudaMemcpy(q.data(), dev, q.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost)
        != cudaSuccess)
        return false;
    for (size_t i = 0; i < h.size(); ++i)
        h[i] = __bfloat162float(q[i]);
    return true;
}

bool download_f32(void const *dev, std::vector<float> &h)
{
    return cudaMemcpy(h.data(), dev, h.size() * sizeof(float), cudaMemcpyDeviceToHost)
        == cudaSuccess;
}

/* ---- mhc_post twin (EXACT: every op is a per-element f32 mul + ordered
 * fmaf chain + one bf16 round — the kernel's combine_pair uses explicit
 * fmaf so there is no reduction-order ambiguity) ------------------------ */

void post_twin(const std::vector<float> &x, const std::vector<float> &res,
               const std::vector<float> &post, const std::vector<float> &comb, int64_t T,
               int64_t H, std::vector<float> &out)
{
    for (int64_t t = 0; t < T; ++t)
        for (int64_t i = 0; i < 4; ++i)
            for (int64_t h = 0; h < H; ++h) {
                float acc = x[(size_t)t * H + h] * post[(size_t)t * 4 + i];
                for (int j = 0; j < 4; ++j)
                    acc = std::fmaf(res[((size_t)t * 4 + j) * H + h],
                                    comb[(size_t)t * 16 + j * 4 + i], acc);
                out[((size_t)t * 4 + i) * H + h] = bf16rt(acc);
            }
}

/* ---- mhc_pre twin (write_token_metadata + write_layer_input) ----------
 * Approx-math deltas covered by tolerance: rsqrtf/expf/div approx on
 * device vs sqrt/expf/div on host, and (for prenorm) the device f32
 * block-tree sum of squares vs the host f64 reference. Everything else
 * — sinkhorn iteration structure, butterfly column-sum order, the
 * fmaf-ordered layer accumulation, the bf16 store — is mirrored. */
void pre_twin_token(const float *y, const float *scale, const float *base, double sq,
                    const float *res, int64_t H, double rms_eps, double pre_eps,
                    double sinkhorn_eps, double mult, int repeat, float *pre4, float *post4,
                    float *comb16, float *layer)
{
    float const rstd = 1.0f / std::sqrt((float)sq / (float)(4 * H) + (float)rms_eps);

    for (int lane = 0; lane < 4; ++lane) {
        float v = y[lane] * rstd * scale[0] + base[lane];
        pre4[lane] = 1.0f / (1.0f + std::exp(-v)) + (float)pre_eps;

        v = y[4 + lane] * rstd * scale[1] + base[4 + lane];
        post4[lane] = 1.0f / (1.0f + std::exp(-v)) * (float)mult;
    }

    float cm[4][4];
    for (int lane = 0; lane < 4; ++lane)
        for (int k = 0; k < 4; ++k)
            cm[lane][k] = y[8 + lane * 4 + k] * rstd * scale[2] + base[8 + lane * 4 + k];

    /* first pass: row softmax-max, exp, row normalize (+eps after), then
     * column normalize via the kernel's butterfly order */
    for (int lane = 0; lane < 4; ++lane) {
        float row_max = std::fmax(std::fmax(cm[lane][0], cm[lane][1]),
                                  std::fmax(cm[lane][2], cm[lane][3]));
        for (int k = 0; k < 4; ++k)
            cm[lane][k] = std::exp(cm[lane][k] - row_max);
        float row_sum = cm[lane][0] + cm[lane][1] + cm[lane][2] + cm[lane][3];
        for (int k = 0; k < 4; ++k)
            cm[lane][k] = cm[lane][k] / row_sum + (float)sinkhorn_eps;
    }
    for (int k = 0; k < 4; ++k) {
        float col[4];
        for (int lane = 0; lane < 4; ++lane)
            col[lane] = (cm[lane][k] + cm[lane ^ 1][k])
                      + (cm[lane ^ 2][k] + cm[(lane ^ 2) ^ 1][k]);
        for (int lane = 0; lane < 4; ++lane)
            cm[lane][k] /= (col[lane] + (float)sinkhorn_eps);
    }
    /* repeat passes: row normalize (eps inside the divisor), column
     * normalize — exactly the kernel loop from it = 1 */
    for (int it = 1; it < repeat; ++it) {
        for (int lane = 0; lane < 4; ++lane) {
            float row_sum = cm[lane][0] + cm[lane][1] + cm[lane][2] + cm[lane][3]
                          + (float)sinkhorn_eps;
            for (int k = 0; k < 4; ++k)
                cm[lane][k] /= row_sum;
        }
        for (int k = 0; k < 4; ++k) {
            float col[4];
            for (int lane = 0; lane < 4; ++lane)
                col[lane] = (cm[lane][k] + cm[lane ^ 1][k])
                          + (cm[lane ^ 2][k] + cm[(lane ^ 2) ^ 1][k]);
            for (int lane = 0; lane < 4; ++lane)
                cm[lane][k] /= (col[lane] + (float)sinkhorn_eps);
        }
    }

    for (int lane = 0; lane < 4; ++lane)
        for (int k = 0; k < 4; ++k)
            comb16[lane * 4 + k] = cm[lane][k];

    /* layer input: acc = sum_j fma(pre[j], res[j][h], acc), bf16 store */
    for (int64_t h = 0; h < H; ++h) {
        float acc = 0.0f;
        for (int j = 0; j < 4; ++j)
            acc = std::fmaf(pre4[j], res[(size_t)j * H + h], acc);
        layer[h] = bf16rt(acc);
    }
}

}  // namespace

/* mhc_pre selftest: 4 cases (production sinkhorn_repeat = 20 / minimal 1;
 * DSV4 hidden 7168 / small 512; block auto-256 / 512 / 128; splits 1/2/4;
 * plain vs prenorm) vs the host twin, plus a plain-vs-prenorm device
 * cross-check on identical inputs (the two sqrsum sources differ by the
 * f32 block-tree vs the f64 host reference — bf16/f32 tolerances), plus
 * T = 0 no-op calls of both entries. */
extern "C" int ig_mhc_pre_selftest(void)
{
    double const rms_eps = 1e-6, pre_eps = 1e-6, sinkhorn_eps = 1e-6, mult = 1.0;

    struct P
    {
        int64_t T, H, bs;
        int repeat, splits;
        bool prenorm;
    };
    P const cases[] = {
        {33, 7168, 0, 20, 1, false},   /* auto bs=256; DSV4 hidden size */
        {33, 7168, 0, 20, 1, true},    /* prenorm auto bs=128; cross-check vs case 0 */
        {33, 7168, 512, 20, 2, false}, /* splits=2 + bs=512 arm */
        {17, 512, 128, 1, 4, false},   /* small H, repeat=1, bs=128, splits=4 */
    };

    /* cross-check anchor: case 0 device outputs */
    std::vector<float> x_post, x_comb, x_layer;
    bool have_anchor = false;

    float max_mix = 0.0f, max_layer = 0.0f;

    for (P const &c : cases) {
        lcg_state = 0xC0FFEEu; /* identical inputs for case 0/1 (same T, H) */

        int64_t const T = c.T, H = c.H, S = c.splits;
        /* stderr (unbuffered) everywhere in the selftests: stdout is
         * block-buffered under cargo test redirection — k2v4 round 2
         * failed with ZERO stdout diagnostics (the whole clump only
         * lands at process exit, and is lost entirely on abort), so
         * every setup path prints its own reason now. */
        std::fprintf(stderr,
                     "ig_mhc_pre_selftest: case T=%lld H=%lld S=%lld bs=%lld rep=%d "
                     "prenorm=%d\n",
                     (long long)T, (long long)H, (long long)S, (long long)c.bs, c.repeat,
                     (int)c.prenorm);

        std::vector<float> res((size_t)T * 4 * H);
        for (auto &v : res)
            v = bf16rt(lcg_randf() * 1.5f);
        std::vector<float> scale(3), base(24);
        for (auto &v : scale)
            v = lcg_randf() * 0.5f + 1.0f; /* [0.5, 1.5) */
        for (auto &v : base)
            v = lcg_randf();

        /* dot halves / sqrsum halves: twin mirrors the kernel's split
         * accumulation order ((0 + s0) + s1 ...) in f32 */
        std::vector<float> dot((size_t)S * T * 24), sq((size_t)S * T);
        for (int64_t s = 0; s < S; ++s)
            for (int64_t t = 0; t < T; ++t)
                for (int c24 = 0; c24 < 24; ++c24)
                    dot[((size_t)s * T + t) * 24 + c24] = lcg_randf() * 1.5f;
        for (int64_t s = 0; s < S; ++s)
            for (int64_t t = 0; t < T; ++t)
                sq[(size_t)s * T + t] = lcg_randf() * 4.0f + 1.0f; /* positive-ish */

        /* the f64 sum of squares the prenorm kernel computes on device
         * (f32 block tree) and the plain path takes as sqrsum input */
        std::vector<double> sq_full(T);
        for (int64_t t = 0; t < T; ++t) {
            double s = 0.0;
            for (size_t i = (size_t)t * 4 * H; i < (size_t)(t + 1) * 4 * H; ++i)
                s += (double)res[i] * (double)res[i];
            sq_full[t] = s;
        }
        /* plain path uploads the f64 reference rounded to f32 */
        std::vector<float> sq_up(T);
        for (int64_t t = 0; t < T; ++t)
            sq_up[t] = (float)sq_full[t];

        DevBuf d_res, d_dot, d_sq, d_scale, d_base, d_post, d_comb, d_layer;
        if (!d_res.alloc(res.size() * 2) || !d_dot.alloc(dot.size() * 4)
            || !d_scale.alloc(12) || !d_base.alloc(96)
            || !d_post.alloc((size_t)T * 4 * 4) || !d_comb.alloc((size_t)T * 16 * 4)
            || !d_layer.alloc((size_t)T * H * 2)) {
            std::fprintf(stderr, "ig_mhc_pre_selftest: case T=%lld alloc failed (%s)\n",
                         (long long)T, cudaGetErrorString(cudaGetLastError()));
            return 0;
        }
        if (!upload_bf16(res, d_res.p) || !upload_f32(scale, d_scale.p)
            || !upload_f32(base, d_base.p) || !upload_f32(dot, d_dot.p)) {
            std::fprintf(stderr, "ig_mhc_pre_selftest: case T=%lld upload failed (%s)\n",
                         (long long)T, cudaGetErrorString(cudaGetLastError()));
            return 0;
        }

        int rc;
        if (c.prenorm) {
            rc = ig_mhc_pre_big_fuse_prenorm(d_post.p, d_comb.p, d_layer.p, d_dot.p, d_res.p,
                                             d_scale.p, d_base.p, T, H, rms_eps, pre_eps,
                                             sinkhorn_eps, mult, c.repeat, c.bs);
        } else {
            /* sq.size() = S*T floats: round-2 bug was sq_up.size()*4
             * (T*4 bytes) — the S>1 cases copied 2-4x past the end of
             * the allocation (heap-pool padding absorbed it, but it is
             * an overflow nonetheless). */
            if (!d_sq.alloc(sq.size() * 4)
                || !upload_f32(S == 1 ? sq_up : sq, d_sq.p)) {
                std::fprintf(stderr, "ig_mhc_pre_selftest: case T=%lld S=%lld d_sq failed (%s)\n",
                             (long long)T, (long long)S,
                             cudaGetErrorString(cudaGetLastError()));
                return 0;
            }
            rc = ig_mhc_pre_big_fuse(d_post.p, d_comb.p, d_layer.p, d_dot.p, d_sq.p, d_res.p,
                                     d_scale.p, d_base.p, T, H, 4 * H, rms_eps, pre_eps,
                                     sinkhorn_eps, mult, c.repeat, S, c.bs);
        }
        if (!rc) {
            /* last-error at this point separates the three refusal
             * modes: "no error" = a glue validation reject; a launch
             * error would have aborted inside the vendored ICHECK, so
             * anything non-zero here is a STALE error from an earlier
             * API call that nobody consumed. */
            std::fprintf(stderr,
                         "ig_mhc_pre_selftest: case T=%lld H=%lld prenorm=%d rejected/failed "
                         "(last err: %s)\n",
                         (long long)T, (long long)H, (int)c.prenorm,
                         cudaGetErrorString(cudaGetLastError()));
            return 0;
        }

        std::vector<float> post((size_t)T * 4), comb((size_t)T * 16), layer((size_t)T * H);
        if (!download_f32(d_post.p, post) || !download_f32(d_comb.p, comb)
            || !download_bf16(d_layer.p, layer)) {
            std::fprintf(stderr, "ig_mhc_pre_selftest: case T=%lld download failed (%s)\n",
                         (long long)T, cudaGetErrorString(cudaGetLastError()));
            return 0;
        }

        /* twin */
        std::vector<float> y(24), res_tok(4 * (size_t)H), t_pre(4), t_post(4), t_comb(16),
            t_layer((size_t)H);
        for (int64_t t = 0; t < T; ++t) {
            for (int c24 = 0; c24 < 24; ++c24) {
                float v = 0.0f; /* mirror the kernel's split s-loop accumulation */
                for (int64_t s = 0; s < S; ++s)
                    v += dot[((size_t)s * T + t) * 24 + c24];
                y[c24] = v;
            }
            double sq_t = 0.0;
            if (c.prenorm) {
                sq_t = sq_full[t]; /* device computes the f32 tree of the same values */
            } else if (S == 1) {
                sq_t = sq_up[t]; /* exactly the uploaded f32 */
            } else {
                float v = 0.0f;
                for (int64_t s = 0; s < S; ++s)
                    v += sq[(size_t)s * T + t];
                sq_t = v;
            }
            for (size_t i = 0; i < res_tok.size(); ++i)
                res_tok[i] = res[(size_t)t * 4 * H + i];
            pre_twin_token(y.data(), scale.data(), base.data(), sq_t, res_tok.data(), H,
                           rms_eps, pre_eps, sinkhorn_eps, mult, c.repeat, t_pre.data(),
                           t_post.data(), t_comb.data(), t_layer.data());
            for (int i = 0; i < 4; ++i) {
                float d = std::fabs(post[(size_t)t * 4 + i] - t_post[i]);
                if (d > max_mix)
                    max_mix = d;
            }
            for (int i = 0; i < 16; ++i) {
                float d = std::fabs(comb[(size_t)t * 16 + i] - t_comb[i]);
                if (d > max_mix)
                    max_mix = d;
            }
            for (int64_t h = 0; h < H; ++h) {
                float const r = t_layer[h], d = std::fabs(layer[(size_t)t * H + h] - r);
                if (d > max_layer)
                    max_layer = d;
                if (d > 0.01f * (1.0f + std::fabs(r))) {
                    std::fprintf(stderr,
                                 "ig_mhc_pre_selftest: FAIL layer T=%lld prenorm=%d t=%lld "
                                 "h=%lld dev=%f ref=%f\n",
                                 (long long)T, (int)c.prenorm, (long long)t, (long long)h,
                                 layer[(size_t)t * H + h], r);
                    return 0;
                }
            }
            for (int i = 0; i < 4; ++i)
                if (std::fabs(post[(size_t)t * 4 + i] - t_post[i]) > 2e-4f) {
                    std::fprintf(stderr,
                                 "ig_mhc_pre_selftest: FAIL post_mix T=%lld prenorm=%d t=%lld "
                                 "i=%d dev=%f ref=%f\n",
                                 (long long)T, (int)c.prenorm, (long long)t, i,
                                 post[(size_t)t * 4 + i], t_post[i]);
                    return 0;
                }
            /* all 16 comb entries gate (round-2 gap: only the first
             * lane row was hard-gated while max_mix tracked all 16 —
             * a real mismatch in lanes 1-3 would have passed) */
            for (int i = 0; i < 16; ++i)
                if (std::fabs(comb[(size_t)t * 16 + i] - t_comb[i]) > 2e-4f) {
                    std::fprintf(stderr,
                                 "ig_mhc_pre_selftest: FAIL comb_mix T=%lld prenorm=%d t=%lld "
                                 "i=%d dev=%f ref=%f\n",
                                 (long long)T, (int)c.prenorm, (long long)t, i,
                                 comb[(size_t)t * 16 + i], t_comb[i]);
                    return 0;
                }
        }

        /* plain-vs-prenorm cross-check on identical inputs (case 1 vs 0):
         * the two sqrsum sources (uploaded f64-rounded f32 vs device f32
         * block tree) differ at ~1e-7 rel, so the same tolerances apply */
        if (c.prenorm && have_anchor && x_post.size() == post.size()) {
            for (size_t i = 0; i < post.size(); ++i)
                if (std::fabs(post[i] - x_post[i]) > 2e-4f) {
                    std::fprintf(stderr,
                                 "ig_mhc_pre_selftest: FAIL prenorm-vs-plain post_mix @%zu "
                                 "(dev=%f ref=%f)\n",
                                 i, post[i], x_post[i]);
                    return 0;
                }
            for (size_t i = 0; i < comb.size(); ++i)
                if (std::fabs(comb[i] - x_comb[i]) > 2e-4f) {
                    std::fprintf(stderr,
                                 "ig_mhc_pre_selftest: FAIL prenorm-vs-plain comb_mix @%zu "
                                 "(dev=%f ref=%f)\n",
                                 i, comb[i], x_comb[i]);
                    return 0;
                }
            for (size_t i = 0; i < layer.size(); ++i) {
                float const r = x_layer[i], d = std::fabs(layer[i] - r);
                if (d > 0.01f * (1.0f + std::fabs(r))) {
                    std::fprintf(stderr,
                                 "ig_mhc_pre_selftest: FAIL prenorm-vs-plain layer @%zu "
                                 "(dev=%f ref=%f)\n",
                                 i, layer[i], r);
                    return 0;
                }
            }
        }
        if (!c.prenorm && T == 33 && H == 7168) {
            x_post = post;
            x_comb = comb;
            x_layer = layer;
            have_anchor = true;
        }
    }

    /* T = 0 no-op: both entries must accept and not launch */
    {
        DevBuf d_scale, d_base;
        if (!d_scale.alloc(12) || !d_base.alloc(96)) {
            std::fprintf(stderr, "ig_mhc_pre_selftest: T=0 alloc failed (%s)\n",
                         cudaGetErrorString(cudaGetLastError()));
            return 0;
        }
        int const rc1 = ig_mhc_pre_big_fuse(d_scale.p, d_scale.p, d_scale.p, d_scale.p,
                                            d_scale.p, d_scale.p, d_scale.p, d_base.p, 0, 7168,
                                            4 * 7168, rms_eps, pre_eps, sinkhorn_eps, mult, 20,
                                            1, 0);
        int const rc2 = ig_mhc_pre_big_fuse_prenorm(d_scale.p, d_scale.p, d_scale.p, d_scale.p,
                                                    d_scale.p, d_scale.p, d_base.p, 0, 7168,
                                                    rms_eps, pre_eps, sinkhorn_eps, mult, 20, 0);
        if (!rc1 || !rc2) {
            std::fprintf(stderr, "ig_mhc_pre_selftest: FAIL T=0 no-op (rc=%d/%d)\n", rc1, rc2);
            return 0;
        }
    }

    std::fprintf(stderr, "ig_mhc_pre_selftest: 4-case + prenorm cross + T0 PASS "
                         "(max_mix_diff=%.2e max_layer_diff=%.2e)\n",
                 (double)max_mix, (double)max_layer);
    return 1;
}

/* mhc_post selftest: one case per launch arm of launch_bf16_hc4 —
 * token_vec<4,3>/<4,4>/<1,4>/<1,8>, split_vec<160,1280>, the static-H
 * persistent arms 4096 / 7168 (T >= 4096) and the 7168 vec plan (T <
 * 4096), plus the scalar fallback (H not divisible by 8) — against a
 * host twin that is bitwise-identical by construction (explicit fmaf
 * chain, no reduction), so the comparison is EXACT. */
extern "C" int ig_mhc_post_selftest(void)
{
    struct Q
    {
        int64_t T, H;
        const char *arm;
    };
    Q const cases[] = {
        {33, 512, "token_vec<4,3>"},
        {7, 2048, "token_vec<4,4>"},
        {64, 4096, "persistent-4096"},
        {9, 7168, "token_vec<1,4>@7168"},
        {4100, 7168, "persistent-7168"},
        {2, 16384, "token_vec<1,8>"},
        {2, 16400, "split_vec<160,1280>"},
        {5, 514, "scalar"},
    };

    float max_diff = 0.0f;

    for (Q const &c : cases) {
        lcg_state = 0xC0FFEEu;
        int64_t const T = c.T, H = c.H;

        std::vector<float> x((size_t)T * H), res((size_t)T * 4 * H);
        for (auto &v : x)
            v = bf16rt(lcg_randf());
        for (auto &v : res)
            v = bf16rt(lcg_randf());
        std::vector<float> post((size_t)T * 4), comb((size_t)T * 16);
        for (auto &v : post)
            v = lcg_randf() * 0.5f + 0.5f; /* [0.5, 1.5): production-ish magnitudes */
        for (auto &v : comb)
            v = lcg_randf() * 0.5f + 0.5f;

        DevBuf d_x, d_res, d_post, d_comb, d_out;
        if (!d_x.alloc(x.size() * 2) || !d_res.alloc(res.size() * 2) || !d_post.alloc(16 * T)
            || !d_comb.alloc(64 * T) || !d_out.alloc(res.size() * 2)) {
            std::fprintf(stderr, "ig_mhc_post_selftest: case T=%lld alloc failed (%s)\n",
                         (long long)T, cudaGetErrorString(cudaGetLastError()));
            return 0;
        }
        if (!upload_bf16(x, d_x.p) || !upload_bf16(res, d_res.p) || !upload_f32(post, d_post.p)
            || !upload_f32(comb, d_comb.p)) {
            std::fprintf(stderr, "ig_mhc_post_selftest: case T=%lld upload failed (%s)\n",
                         (long long)T, cudaGetErrorString(cudaGetLastError()));
            return 0;
        }

        if (!ig_mhc_post(d_out.p, d_x.p, d_res.p, d_post.p, d_comb.p, T, H)) {
            std::fprintf(stderr,
                         "ig_mhc_post_selftest: case T=%lld H=%lld (%s) rejected/failed\n",
                         (long long)T, (long long)H, c.arm);
            return 0;
        }

        std::vector<float> out((size_t)T * 4 * H);
        if (!download_bf16(d_out.p, out)) {
            std::fprintf(stderr, "ig_mhc_post_selftest: download failed (%s)\n",
                         cudaGetErrorString(cudaGetLastError()));
            return 0;
        }

        std::vector<float> ref(out.size());
        post_twin(x, res, post, comb, T, H, ref);

        for (size_t i = 0; i < out.size(); ++i) {
            float const d = std::fabs(out[i] - ref[i]);
            if (d > max_diff)
                max_diff = d;
            if (d != 0.0f) { /* EXACT: any diff is a real bug */
                std::fprintf(stderr, "ig_mhc_post_selftest: FAIL %s @%zu dev=%f ref=%f\n",
                             c.arm, i, out[i], ref[i]);
                return 0;
            }
        }
    }

    std::fprintf(stderr, "ig_mhc_post_selftest: 8-arm EXACT PASS (max_diff=%.2e)\n",
                 (double)max_diff);
    return 1;
}
