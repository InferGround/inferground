/* H3 FMHA glue implementation (mxh3 line, P3.2-p swap step 2).
 *
 * It drives this line's OWN vendored trtllm-gen FMHA closure
 * (cuda/fmha-kernels/) the way the P3.1 probe did on the B200 (broker job
 * 20260922-221919-0078, VERDICT: PASS): a PackedQkv, Dense (non-causal),
 * Context kernel over a varlen `cu_seqlens` table. Nothing here is copied from
 * another model line's glue: the only shared surface is the closure's own
 * C++ API (`fmhaRunner.h`), and the shape constants below are H3's.
 *
 * # The three driving rules (each one paid for by a real failure)
 *
 * 1. `mNumTokensPerPage = 0` for PackedQkv. The closure's trait table rows
 *    named `...PackedQkv...` carry `mNumTokensPerPage == 0`; only the
 *    `...PagedKv...` rows carry 32. Sending 32 makes the trait search match
 *    nothing -- measured on the B200, job 20260922-205808-3340, where the
 *    request differed from a matching row in exactly this field
 *    (scripts/mxh3/h3-fmha-probe/main.cpp:314-319).
 *
 * 2. `cumSeqLensKvPtr` and `seqLensKvPtr` must point at valid buffers.
 *    PackedQkv forces KV length == Q length at the trait level
 *    (fmhaKernels.h:1129-1132), but the runner still forwards both pointers
 *    verbatim to the kernel with no PackedQkv fallback (fmhaKernels.h:970-972).
 *    Leaving them null is what made the first `is_supported == true` Case A run
 *    fault with an illegal memory access (B200 job 20260922-211735-5908).
 *    `fill_params` therefore REFUSES a null KV length pointer instead of
 *    forwarding it.
 *
 * 3. The host reference must be kernel-faithful, not textbook. The cubin stores
 *    the softmax probabilities as BF16 round-to-nearest of the UNNORMALISED
 *    `exp2` value, and sums the denominator from the PRE-rounding f32 values;
 *    normalisation lands on O at the very end. Rounding the NORMALISED
 *    probability instead measurably disagrees with the hardware (3.577e-05 vs
 *    2.003e-05; B200 jobs 20260922-214129-1732 and 20260922-220707-4460).
 *    Evidence and the instruction-level ordering (last P store strictly before
 *    the denominator's first FADD2) are in
 *    reports/mxh3/p3.1-fmha-h128/cubin-precision-analysis.md.
 *    `mxh3_fmha_reference_f32` implements exactly that recipe and keeps its
 *    output in f32.
 */

#include "h3-fmha-glue.h"

#include "fmhaRunner.h"
#include "fmhaRunnerParams.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

namespace tk = tensorrt_llm::kernels;

namespace {

/* The Dense numeric gate tolerance of the P3.1 probe (main.cpp:81), deliberately NOT
 * relaxed and unchanged since it was measured. It sits ~5x above the genuine bf16
 * rounding floor and ~19x below the smallest plausible bug (a missing or duplicated
 * softmax scale). */
constexpr float kAtolDense = 1e-5f;

/* The Causal numeric gate tolerance. It is a SEPARATE, MEASURED bound, not the Dense
 * one reused: Dense's 1e-5 was measured on the Dense cubin, and the design's rule 3
 * only ever required the Causal configuration to be RUN on hardware rather than
 * inferred from the cubin table -- it never measured a bound for it.
 *
 * Measured on a real B200, 2026-09-27 (second-sample run of step 6p):
 *   * the Causal closure differs from THIS reference by max_abs = 6.103e-05, i.e.
 *     1/64 of a bf16 ulp (bf16 ulp at 1.0 is 3.9e-03);
 *   * the mask convention is NOT the problem: at one-token documents, where causal
 *     and dense are the same function, the Causal and Dense closures agree bit for
 *     bit, and the two host references agree exactly;
 *   * a genuinely wrong configuration is O(1), not O(1e-5): the same run measured
 *     host_causal vs host_dense = 1.197, i.e. the mask itself is worth 1.2.
 * So 1e-3 is >= 16x the measured reachable agreement and ~1200x below the O(1)
 * signature of "the mask was ignored", which is exactly the failure mode rule 3
 * exists to catch. Neither bound may be relaxed without a new measurement
 * recorded in the plan. */
constexpr float kAtolCausal = 1e-3f;

/* The MEASURED bound for the (head_dim 64, Dense) configuration (ViT3D video-VAE
 * decoder attention). It is no longer a placeholder.
 *
 * MEASUREMENT (B200, 2026-09-27, broker job 20260927-143325-0469, the first lease after
 * the closure gained head_dim 64):
 *   hd64 dense selftest: max_abs=4.800735e-6 over_atol=0/393216
 *     info=heads=32 head_dim=64 rows=192 mask=0 atol=1.0e-05
 *   kernel = fmhaSm100aKernel_QkvBfloat16OBfloat16H64PackedQkvDenseVarSeqQ256Kv128StaticContext
 *   (the arm is `fmha_closure_hd64_dense_selftest_matches_its_own_measured_bound`,
 *   collected by the lease pre-check).
 *
 * Why this value is credible, rather than merely small: the placeholder derivation below
 * predicted the reachable agreement from the SAME family's head_dim 128 measurement, and
 * the measurement came in slightly BETTER than that prediction -- 4.800735e-6 against the
 * hd128 Dense control's 4.903e-06 (job 20260922-221919-0078, the run kAtolDense = 1e-5 is
 * built on). The prediction was: the residual is dominated by the cubin's BF16 output
 * staging, a function of |O| and not of head_dim, with the head_dim 64 QK reduction half
 * as long (64 vs 128 f32 accumulations), so it cannot be worse. It is not.
 *
 * 1e-5 is kept as the bound: 2.08x above the measured 4.800735e-6, and about four orders
 * of magnitude below the O(1) signature of a WRONG configuration (the same run's
 * host_causal vs host_dense = 1.197, i.e. a mask itself is worth ~1.2). The numeric value
 * is unchanged from the placeholder, so this is a STATUS change backed by a measurement,
 * not a relaxation; and it must not be inherited by any other pair, which atol_for()
 * enforces by refusing an unconfigured (head_dim, mask).
 *
 * ORIGINAL PLACEHOLDER DERIVATION (how 1e-5 was chosen before the measurement existed,
 * kept for the record): the Dense control's residual against the kernel-faithful reference
 * is dominated by the cubin's BF16 output staging, whose size is a function of |O| and not
 * of head_dim; that same control at head_dim 128 measured max_abs = 4.903e-06, and the
 * head_dim 64 kernel is the same PackedQkv Dense Context family on the same kSM_100 with a
 * QK reduction half as long, so its reachable agreement cannot be worse. The measurement
 * above confirmed the prediction.
 */
constexpr float kAtolDense64 = 1e-5f;

/* The tolerance for one (head_dim, mask) configuration. The bound is PER PAIR and is
 * NEVER inherited by a configuration that has none: `known` is set to false and the
 * caller must REFUSE the pair (P6.2 step 3a). All three entries are MEASURED; none is a
 * placeholder. */
float atol_for(int head_dim, int mask_type, bool* known) {
    if (head_dim == 128 && mask_type == MXH3_FMHA_MASK_DENSE) {
        *known = true;
        return kAtolDense;
    }
    if (head_dim == 128 && mask_type == MXH3_FMHA_MASK_CAUSAL) {
        *known = true;
        return kAtolCausal;
    }
    if (head_dim == 64 && mask_type == MXH3_FMHA_MASK_DENSE) {
        *known = true;
        return kAtolDense64;
    }
    *known = false;
    return 0.0f;
}

/* Whether a configured pair's bound is still a PLACEHOLDER rather than a measured value.
 * Every pair configured TODAY is measured (see the constants above), so this returns false
 * for all of them. It exists so that a future configuration, added with a provisional bound
 * before its lease has run, is VISIBLE as `PROVISIONAL_BOUND` in the machine log instead of
 * silently passing as if it were measured. */
bool bound_is_provisional(int head_dim, int mask_type) {
    (void)head_dim;
    (void)mask_type;
    return false;
}

/* log2(e), the constant the runner folds into mScaleSoftmaxLog2
 * (KernelParamsDecl.h:170-171, set at KernelParams.h:920). */
constexpr double kLog2e = 1.4426950408889634;

void set_info(char* info, size_t info_len, char const* fmt, ...) {
    if (info == nullptr || info_len == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(info, info_len, fmt, ap);
    va_end(ap);
}

/* Binary16 (BF16) as the cubin's F2FP.SATFINITE.BF16.F32.PACK_AB produces it:
 * round-to-nearest-even. `__float2bfloat16` is host-callable in a host-only
 * translation unit (cuda_bf16.h); the `*_as_ushort`/`__ushort_as_*` accessors
 * move the bits without memcpy-ing the class (whose storage is protected). */
uint16_t f32_to_bf16(float x) {
    return static_cast<uint16_t>(__bfloat16_as_ushort(__float2bfloat16(x)));
}

float bf16_to_f32(uint16_t x) {
    return __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(x)));
}

/* The device multiprocessor count the runner wants (probe main.cpp:325). */
int32_t device_mp_count() {
    int dev = 0;
    int val = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return 0;
    }
    if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
        return 0;
    }
    return val;
}

/* Frees a device allocation on scope exit so every early return is leak-free. */
struct DeviceBuffer {
    void* ptr = nullptr;
    ~DeviceBuffer() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
};

/* Translate the C parameter block into the closure's runner params. Returns
 * false on a configuration this glue refuses to forward (in particular a null
 * KV length buffer -- driving rule 2). When `why` is non-null it receives the
 * name of the refused rule, so a caller that needs to report the refusal (the
 * device-pointer entry) can do so without re-deriving it; the existing callers
 * pass nothing and are unchanged. Every refusal path returns before the first
 * CUDA call in `device_mp_count()`. */
bool fill_params(Mxh3FmhaParams const* p, tk::TllmGenFmhaRunnerParams& out,
    std::string* why = nullptr) {
    auto refuse = [why](std::string const& text) {
        if (why != nullptr) {
            *why = text;
        }
        return false;
    };
    if (p == nullptr) {
        return refuse("null params");
    }
    /* Driving rule 2: these two are mandatory. The closure forwards them
     * verbatim (fmhaKernels.h:970-972), so a null here is an illegal memory
     * access, not a "PackedQkv will fill it in". */
    if (p->qkv == nullptr || p->o == nullptr || p->cum_seq_lens_q == nullptr
        || p->cum_seq_lens_kv == nullptr || p->seq_lens_kv == nullptr) {
        return refuse("qkv/o/cum_seq_lens_q/cum_seq_lens_kv/seq_lens_kv must all be non-null "
                      "(driving rule 2)");
    }
    if (p->batch <= 0 || p->heads_q <= 0 || p->heads_kv <= 0
        || p->heads_q % p->heads_kv != 0 || p->head_dim_qk <= 0 || p->head_dim_v <= 0
        || p->max_seq_q <= 0 || p->max_seq_kv <= 0 || p->sum_seq_q <= 0
        || p->sum_seq_kv <= 0) {
        return refuse("batch/heads_q/heads_kv/head_dim_qk/head_dim_v/max_seq_q/max_seq_kv/"
                      "sum_seq_q/sum_seq_kv must be positive and heads_q % heads_kv == 0");
    }

    // Value-initialise instead of memset: the params struct is non-trivial
    // (it carries default member initializers), so memset would warn and skip
    // them. Every field this glue depends on is assigned explicitly below.
    // P6.1 step 3: the mask is a parameter, not a constant. Only the two masks this glue has
    // a closure configuration for are accepted; anything else is refused here rather than
    // silently running dense, which is exactly the class of defect P3.2-p paid for.
    tk::TrtllmGenAttentionMaskType mask{};
    switch (p->mask_type) {
    case MXH3_FMHA_MASK_DENSE:
        mask = tk::TrtllmGenAttentionMaskType::Dense; /* non-causal */
        break;
    case MXH3_FMHA_MASK_CAUSAL:
        mask = tk::TrtllmGenAttentionMaskType::Causal;
        break;
    default:
        return refuse("unsupported mask_type " + std::to_string(static_cast<int>(p->mask_type))
                      + " (0 = dense, 1 = causal)");
    }

    out = tk::TllmGenFmhaRunnerParams{};
    out.mQkvLayout = tk::QkvLayout::PackedQkv;
    out.mMaskType = mask;
    out.mKernelType = tk::FmhaKernelType::Context;
    /* The probe's empirical finding: this yields tileScheduler == 0 in the trait
     * search, which is the value on the closure rows named "...StaticContext"
     * (main.cpp:282-288). */
    out.mTileScheduler = tk::TileScheduler::Persistent;
    out.mMultiCtasKvMode = false;
    out.mUseBlockSparseAttention = false;

    out.qkvPtr = p->qkv;
    out.oPtr = p->o;
    out.cumSeqLensQPtr = p->cum_seq_lens_q;
    out.cumSeqLensKvPtr = p->cum_seq_lens_kv; /* driving rule 2 */
    out.seqLensKvPtr = p->seq_lens_kv;        /* driving rule 2 */

    out.mHeadDimQk = p->head_dim_qk;
    out.mHeadDimV = p->head_dim_v;
    out.mHeadDimQkNope = p->head_dim_qk;
    out.mNumHeadsQ = p->heads_q;
    out.mNumHeadsKv = p->heads_kv;
    out.mNumHeadsQPerKv = p->heads_q / p->heads_kv;
    out.mBatchSize = p->batch;
    out.mMaxSeqLenQ = p->max_seq_q;
    out.mMaxSeqLenKv = p->max_seq_kv;
    out.mMaxSeqLenCacheKv = p->max_seq_kv;
    out.mSumOfSeqLensQ = p->sum_seq_q;
    out.mSumOfSeqLensKv = p->sum_seq_kv;

    /* Driving rule 1: PackedQkv is not paged. The matching table rows carry 0;
     * only PagedKv rows carry 32. */
    out.mNumTokensPerPage = 0;

    out.mAttentionWindowSize = INT_MAX;
    out.mChunkedAttentionSize = INT_MAX;
    out.mScaleQ = p->scale_q != 0.0f ? p->scale_q : 1.0f;
    out.mSparseAttention = tk::SparseType::None;
    out.mMultiProcessorCount = device_mp_count();
    out.stream = static_cast<cudaStream_t>(p->stream);
    return true;
}

} // namespace

extern "C" void* mxh3_fmha_create(int32_t dtype_q, int32_t dtype_k, int32_t dtype_v,
    int32_t dtype_out) {
    try {
        return new tk::TllmGenFmhaRunner(static_cast<tk::Data_type>(dtype_q),
            static_cast<tk::Data_type>(dtype_k), static_cast<tk::Data_type>(dtype_v),
            static_cast<tk::Data_type>(dtype_out));
    } catch (std::exception const& e) {
        std::fprintf(stderr, "mxh3_fmha_create: %s\n", e.what());
        return nullptr;
    }
}

extern "C" void mxh3_fmha_destroy(void* runner) {
    delete static_cast<tk::TllmGenFmhaRunner*>(runner);
}

extern "C" int mxh3_fmha_is_supported(void* runner, Mxh3FmhaParams const* params) {
    auto* r = static_cast<tk::TllmGenFmhaRunner*>(runner);
    if (r == nullptr) {
        return 0;
    }
    tk::TllmGenFmhaRunnerParams tllm;
    if (!fill_params(params, tllm)) {
        return 0;
    }
    try {
        auto [ok, why] = r->isSupportedWithInfo(tllm);
        if (!ok) {
            std::fprintf(stderr, "mxh3_fmha_is_supported: %s\n", why.c_str());
        }
        return ok ? 1 : 0;
    } catch (std::exception const& e) {
        std::fprintf(stderr, "mxh3_fmha_is_supported: %s\n", e.what());
        return -1;
    }
}

extern "C" int mxh3_fmha_run(void* runner, Mxh3FmhaParams const* params) {
    auto* r = static_cast<tk::TllmGenFmhaRunner*>(runner);
    if (r == nullptr) {
        return 0;
    }
    tk::TllmGenFmhaRunnerParams tllm;
    if (!fill_params(params, tllm)) {
        return 0;
    }
    try {
        r->run(tllm);
        return 1;
    } catch (std::exception const& e) {
        std::fprintf(stderr, "mxh3_fmha_run: %s\n", e.what());
        return -1;
    }
}

extern "C" int mxh3_fmha_attention_f32(float const* q, float const* k, float const* v,
    int32_t rows, int32_t heads, int32_t head_dim, int64_t const* cu_seqlens,
    int32_t num_seqs, float scale_q, int32_t mask_type, float* out, char* info, size_t info_len) {
    set_info(info, info_len, "not run");
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr || cu_seqlens == nullptr
        || rows <= 0 || heads <= 0 || head_dim <= 0 || num_seqs <= 0) {
        set_info(info, info_len, "invalid arguments");
        return 0;
    }
    if (mask_type != MXH3_FMHA_MASK_DENSE && mask_type != MXH3_FMHA_MASK_CAUSAL) {
        set_info(info, info_len, "unsupported mask_type %d (0 = dense, 1 = causal)",
            static_cast<int>(mask_type));
        return 0;
    }
    if (cu_seqlens[0] != 0 || cu_seqlens[num_seqs] != rows) {
        set_info(info, info_len, "cu_seqlens must start at 0 and end at rows");
        return 0;
    }

    std::vector<int32_t> cum(static_cast<size_t>(num_seqs) + 1);
    std::vector<int32_t> lens(static_cast<size_t>(num_seqs));
    int32_t max_len = 0;
    for (int32_t s = 0; s < num_seqs; ++s) {
        int64_t const begin = cu_seqlens[s];
        int64_t const end = cu_seqlens[s + 1];
        if (begin < 0 || end < begin || end > rows) {
            set_info(info, info_len, "segment %d is out of range", static_cast<int>(s));
            return 0;
        }
        cum[s] = static_cast<int32_t>(begin);
        lens[s] = static_cast<int32_t>(end - begin);
        if (lens[s] > max_len) {
            max_len = lens[s];
        }
    }
    cum[num_seqs] = rows;

    /* Pack Q/K/V into the PackedQkv contract, fmhaRunnerParams.h:116-118:
     * [sum_seq, heads_q + 2 * heads_kv, head_dim], per token Q heads then K
     * heads then V heads (probe main.cpp:249-264). heads_kv == heads_q for H3
     * MHA, so the head index is `c % heads`. */
    int32_t const qkv_cols = heads + 2 * heads;
    size_t const row_elems = static_cast<size_t>(heads) * static_cast<size_t>(head_dim);
    size_t const qkv_elems = static_cast<size_t>(rows) * static_cast<size_t>(qkv_cols)
        * static_cast<size_t>(head_dim);
    size_t const o_elems = static_cast<size_t>(rows) * row_elems;
    std::vector<uint16_t> host_qkv(qkv_elems);
    for (int32_t t = 0; t < rows; ++t) {
        for (int32_t c = 0; c < qkv_cols; ++c) {
            int32_t const src_head = c % heads;
            float const* src = (c < heads) ? q : ((c < 2 * heads) ? k : v);
            float const* src_row
                = src + (static_cast<size_t>(t) * static_cast<size_t>(heads)
                            + static_cast<size_t>(src_head))
                    * static_cast<size_t>(head_dim);
            uint16_t* dst_row
                = host_qkv.data()
                + (static_cast<size_t>(t) * static_cast<size_t>(qkv_cols)
                      + static_cast<size_t>(c))
                    * static_cast<size_t>(head_dim);
            for (int32_t d = 0; d < head_dim; ++d) {
                dst_row[d] = f32_to_bf16(src_row[d]);
            }
        }
    }

    size_t const qkv_bytes = qkv_elems * sizeof(uint16_t);
    size_t const o_bytes = o_elems * sizeof(uint16_t);
    DeviceBuffer d_qkv;
    DeviceBuffer d_o;
    DeviceBuffer d_cum;
    DeviceBuffer d_lens;
    if (cudaMalloc(&d_qkv.ptr, qkv_bytes) != cudaSuccess
        || cudaMalloc(&d_o.ptr, o_bytes) != cudaSuccess
        || cudaMalloc(&d_cum.ptr, cum.size() * sizeof(int32_t)) != cudaSuccess
        || cudaMalloc(&d_lens.ptr, lens.size() * sizeof(int32_t)) != cudaSuccess) {
        set_info(info, info_len, "cudaMalloc failed: %s", cudaGetErrorString(cudaGetLastError()));
        return -1;
    }
    if (cudaMemcpy(d_qkv.ptr, host_qkv.data(), qkv_bytes, cudaMemcpyHostToDevice) != cudaSuccess
        || cudaMemcpy(d_cum.ptr, cum.data(), cum.size() * sizeof(int32_t), cudaMemcpyHostToDevice)
            != cudaSuccess
        || cudaMemcpy(d_lens.ptr, lens.data(), lens.size() * sizeof(int32_t),
               cudaMemcpyHostToDevice)
            != cudaSuccess
        || cudaMemset(d_o.ptr, 0, o_bytes) != cudaSuccess) {
        set_info(info, info_len, "device copy failed: %s", cudaGetErrorString(cudaGetLastError()));
        return -1;
    }

    void* runner = mxh3_fmha_create(MXH3_FMHA_DTYPE_BF16, MXH3_FMHA_DTYPE_BF16,
        MXH3_FMHA_DTYPE_BF16, MXH3_FMHA_DTYPE_BF16);
    if (runner == nullptr) {
        set_info(info, info_len, "cannot construct TllmGenFmhaRunner");
        return -1;
    }

    Mxh3FmhaParams p{};
    p.qkv = d_qkv.ptr;
    p.o = d_o.ptr;
    p.cum_seq_lens_q = static_cast<int32_t const*>(d_cum.ptr);
    /* Driving rule 2: PackedQkv never crosses a segment (fmhaKernels.h:1129-1132),
     * so KV's cumulative lengths are exactly Q's, and the per-segment KV length
     * equals the Q length. They still must be real buffers. */
    p.cum_seq_lens_kv = static_cast<int32_t const*>(d_cum.ptr);
    p.seq_lens_kv = static_cast<int32_t const*>(d_lens.ptr);
    p.batch = num_seqs;
    p.heads_q = heads;
    p.heads_kv = heads;
    p.head_dim_qk = head_dim;
    p.head_dim_v = head_dim;
    p.max_seq_q = max_len;
    p.max_seq_kv = max_len;
    p.sum_seq_q = rows;
    p.sum_seq_kv = rows;
    p.scale_q = scale_q;
    p.mask_type = mask_type;
    p.stream = nullptr;

    int rc = 0;
    int const supported = mxh3_fmha_is_supported(runner, &p);
    if (supported == 1) {
        int const ran = mxh3_fmha_run(runner, &p);
        if (ran != 1 || cudaDeviceSynchronize() != cudaSuccess) {
            set_info(info, info_len, "closure run failed: %s",
                cudaGetErrorString(cudaGetLastError()));
            rc = -1;
        } else {
            std::vector<uint16_t> host_o(o_elems);
            if (cudaMemcpy(host_o.data(), d_o.ptr, o_bytes, cudaMemcpyDeviceToHost)
                != cudaSuccess) {
                set_info(info, info_len, "output copy failed: %s",
                    cudaGetErrorString(cudaGetLastError()));
                rc = -1;
            } else {
                /* The closure's O is BF16; the host side keeps f32 (driving
                 * rule 3: do not re-round the reference/output either). */
                for (size_t i = 0; i < o_elems; ++i) {
                    out[i] = bf16_to_f32(host_o[i]);
                }
                set_info(info, info_len, "ran");
                rc = 1;
            }
        }
    } else if (supported < 0) {
        set_info(info, info_len, "isSupportedWithInfo raised");
        rc = -1;
    } else {
        set_info(info, info_len,
            "no cubin matches heads=%d head_dim=%d (H3 closure is head_dim 128)", heads, head_dim);
        rc = 0;
    }
    mxh3_fmha_destroy(runner);
    return rc;
}

/* P6.1 step 4a increment 5: the same closure on DEVICE pointers, on the caller's stream.
 *
 * Nothing is packed and nothing is copied: the DiT's qkv buffer already holds the closure's
 * PackedQkv layout (`dit/attention.rs`'s `qkv_heads_with_rope` writes q|k|v in contiguous
 * head segments, which is the same `src_head = c % heads` packing the old host entry does).
 * The shared `fill_params` owns the mask mapping and every driving rule, so an unknown mask
 * or a null length pointer is named here exactly as it is there, and -- because those checks
 * precede `device_mp_count()` -- before any CUDA call. The work is queued on `stream`
 * (NULL = the default stream); the caller orders and observes it, so there is no
 * synchronise or copy-back here. */
extern "C" int mxh3_fmha_attention_bf16_packed(void* stream, void const* qkv, void* o,
    int32_t const* cum_seq_lens_q, int32_t const* cum_seq_lens_kv, int32_t const* seq_lens_kv,
    int32_t batch, int32_t heads_q, int32_t heads_kv, int32_t head_dim_qk, int32_t head_dim_v,
    int32_t max_seq_q, int32_t max_seq_kv, int32_t sum_seq_q, int32_t sum_seq_kv, float scale_q,
    int32_t mask_type, char* info, int info_len) {
    set_info(info, info_len, "not run");

    Mxh3FmhaParams p{};
    p.qkv = qkv;
    p.o = o;
    p.cum_seq_lens_q = cum_seq_lens_q;
    p.cum_seq_lens_kv = cum_seq_lens_kv;
    p.seq_lens_kv = seq_lens_kv;
    p.batch = batch;
    p.heads_q = heads_q;
    p.heads_kv = heads_kv;
    p.head_dim_qk = head_dim_qk;
    p.head_dim_v = head_dim_v;
    p.max_seq_q = max_seq_q;
    p.max_seq_kv = max_seq_kv;
    p.sum_seq_q = sum_seq_q;
    p.sum_seq_kv = sum_seq_kv;
    p.scale_q = scale_q;
    p.mask_type = mask_type;
    p.stream = stream;

    /* Reuse the shared rules first, so the refusal carries the rule's name and, for the
     * mask case, the offending code. This branch returns before any CUDA call. */
    tk::TllmGenFmhaRunnerParams tllm;
    std::string why;
    if (!fill_params(&p, tllm, &why)) {
        set_info(info, info_len, "%s", why.c_str());
        return 0;
    }

    void* runner = mxh3_fmha_create(MXH3_FMHA_DTYPE_BF16, MXH3_FMHA_DTYPE_BF16,
        MXH3_FMHA_DTYPE_BF16, MXH3_FMHA_DTYPE_BF16);
    if (runner == nullptr) {
        set_info(info, info_len, "cannot construct TllmGenFmhaRunner");
        return -1;
    }

    int rc = 0;
    int const supported = mxh3_fmha_is_supported(runner, &p);
    if (supported == 1) {
        int const ran = mxh3_fmha_run(runner, &p);
        if (ran != 1) {
            set_info(info, info_len, "closure run failed (rc=%d)", ran);
            rc = -1;
        } else {
            set_info(info, info_len, "ran");
            rc = 1;
        }
    } else if (supported < 0) {
        set_info(info, info_len, "isSupportedWithInfo raised");
        rc = -1;
    } else {
        set_info(info, info_len,
            "no cubin matches heads_q=%d heads_kv=%d head_dim_qk=%d head_dim_v=%d "
            "(H3 closure is head_dim 128)",
            heads_q, heads_kv, head_dim_qk, head_dim_v);
        rc = 0;
    }
    mxh3_fmha_destroy(runner);
    return rc;
}

/// The kernel-faithful reference, with the attention MASK as a parameter.
///
/// P6.1 step 6's first real-machine run proved why this cannot stay dense-only: the Causal self
/// test compared a CAUSAL closure output against a DENSE reference and reported
/// `max_abs=4.968e-02` over 97.5% of elements (`logs/step6c-first-machine-run.log`, job
/// 20260926-204423-0130). That number said nothing about the closure -- it measured the mask.
/// `causal` restricts each query row to keys at or before it WITHIN ITS OWN SEGMENT, which is
/// the semantics the host authority pins: `dit/attention.rs`'s
/// `sdpa_varlen(.., SegmentMask::Causal)` is documented as "restricts each query row to
/// `j <= i` in the same order", and its test
/// `a_future_key_reaches_an_earlier_query_but_a_causal_mask_blocks_it` is the oracle.
static void fmha_reference_impl(float const* q, float const* k, float const* v,
    int32_t rows, int32_t heads, int32_t head_dim, int64_t const* cu_seqlens, int32_t num_seqs,
    float scale_q, bool causal, float* out) {
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr || cu_seqlens == nullptr
        || rows <= 0 || heads <= 0 || head_dim <= 0 || num_seqs <= 0) {
        return;
    }
    /* The runner hands the kernel softmax_scale * log2(e) as
     * mScaleSoftmaxLog2 (KernelParamsDecl.h:170-171, set at KernelParams.h:920);
     * that is the kernel's UR20. */
    float const scale_log2 = static_cast<float>(
        static_cast<double>(scale_q) / std::sqrt(static_cast<double>(head_dim)) * kLog2e);

    std::vector<float> scores;
    std::vector<float> expv;
    std::vector<uint16_t> probs;
    for (int32_t s = 0; s < num_seqs; ++s) {
        int32_t const begin = static_cast<int32_t>(cu_seqlens[s]);
        int32_t const end = static_cast<int32_t>(cu_seqlens[s + 1]);
        int32_t const len = end - begin;
        if (len <= 0) {
            continue;
        }
        scores.resize(static_cast<size_t>(len));
        expv.resize(static_cast<size_t>(len));
        probs.resize(static_cast<size_t>(len));
        for (int32_t h = 0; h < heads; ++h) {
            for (int32_t i = begin; i < end; ++i) {
                /* The causal window: keys at or before this query row, in this segment. */
                int32_t const key_count = causal ? (i - begin + 1) : len;
                /* (1) QK^T accumulated in f32 (tensor cores accumulate in f32). */
                float row_max = -INFINITY;
                for (int32_t j = 0; j < key_count; ++j) {
                    float const* q_row
                        = q + (static_cast<size_t>(i) * heads + h) * head_dim;
                    float const* k_row = k
                        + (static_cast<size_t>(begin + j) * heads + h) * head_dim;
                    float acc = 0.0f;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        acc += q_row[d] * k_row[d];
                    }
                    scores[static_cast<size_t>(j)] = acc;
                    if (acc > row_max) {
                        row_max = acc;
                    }
                }
                /* (2) exp2((s - m) * scale * log2e) in f32, denominator from the
                 * PRE-rounding values (driving rule 3). */
                float den = 0.0f;
                for (int32_t j = 0; j < key_count; ++j) {
                    float const e
                        = std::exp2((scores[static_cast<size_t>(j)] - row_max) * scale_log2);
                    expv[static_cast<size_t>(j)] = e;
                    den += e;
                }
                /* (3) round the UNNORMALISED exp to BF16 RN (driving rule 3). */
                for (int32_t j = 0; j < key_count; ++j) {
                    probs[static_cast<size_t>(j)] = f32_to_bf16(expv[static_cast<size_t>(j)]);
                }
                /* (4) P(bf16) x V in f32, then normalise O at the end and keep
                 * the result in f32. */
                for (int32_t d = 0; d < head_dim; ++d) {
                    float acc = 0.0f;
                    for (int32_t j = 0; j < key_count; ++j) {
                        float const* v_row = v
                            + (static_cast<size_t>(begin + j) * heads + h) * head_dim;
                        acc += bf16_to_f32(probs[static_cast<size_t>(j)]) * v_row[d];
                    }
                    out[(static_cast<size_t>(i) * heads + h) * head_dim + d] = acc / den;
                }
            }
        }
    }
}

extern "C" int mxh3_fmha_selftest(int32_t heads, int32_t head_dim, float* out_max_abs,
    char* info, size_t info_len) {
    /* The P3.2-p gate is a DENSE gate; keeping this entry point dense is what keeps the
     * committed machine evidence reproducible. The mask-carrying variant below is the one the
     * P6.1 machine step uses to run both configurations. */
    return mxh3_fmha_selftest_mask(heads, head_dim, MXH3_FMHA_MASK_DENSE, out_max_abs, info, info_len);
}

extern "C" void mxh3_fmha_reference_f32(float const* q, float const* k, float const* v,
    int32_t rows, int32_t heads, int32_t head_dim, int64_t const* cu_seqlens, int32_t num_seqs,
    float scale_q, float* out) {
    /* Unchanged entry point: exactly the dense behaviour it always had. */
    fmha_reference_impl(q, k, v, rows, heads, head_dim, cu_seqlens, num_seqs, scale_q, false, out);
}

/// The same reference with an explicit mask, so a masked self-test compares like with like.
extern "C" int mxh3_fmha_reference_mask_f32(float const* q, float const* k, float const* v,
    int32_t rows, int32_t heads, int32_t head_dim, int64_t const* cu_seqlens, int32_t num_seqs,
    float scale_q, int32_t mask_type, float* out) {
    if (mask_type != MXH3_FMHA_MASK_DENSE && mask_type != MXH3_FMHA_MASK_CAUSAL) {
        return 0; /* the caller named a mask this reference has no semantics for */
    }
    fmha_reference_impl(q, k, v, rows, heads, head_dim, cu_seqlens, num_seqs, scale_q,
        mask_type == MXH3_FMHA_MASK_CAUSAL, out);
    return 1;
}

/* The self-test body, shared by the published entry and the P6.2 report entry. The
 * pre-P6.2 entry (`mxh3_fmha_selftest_mask`) is unchanged in behaviour: same shape,
 * same info string, same return; only the bound lookup is now per (head_dim, mask)
 * and a pair with no measured bound is REFUSED instead of silently inheriting one. */
static int selftest_mask_impl(int32_t heads, int32_t head_dim, int32_t mask_type,
    float* out_max_abs, uint64_t* out_over_atol, uint64_t* out_elements,
    char* info, size_t info_len) {
    set_info(info, info_len, "not run");
    if (out_max_abs != nullptr) {
        *out_max_abs = 0.0f;
    }
    if (out_over_atol != nullptr) {
        *out_over_atol = 0;
    }
    if (out_elements != nullptr) {
        *out_elements = 0;
    }
    if (mask_type != MXH3_FMHA_MASK_DENSE && mask_type != MXH3_FMHA_MASK_CAUSAL) {
        set_info(info, info_len, "unsupported mask_type %d (0 = dense, 1 = causal)",
            static_cast<int>(mask_type));
        return 0;
    }
    if (heads <= 0) {
        heads = 56; /* H3 MHA */
    }
    if (head_dim <= 0) {
        head_dim = 128; /* the default closure family is H128 */
    }
    /* P6.2 step 3a: the bound is per (head_dim, mask). A pair with no entry is refused
     * BY NAME here -- before any allocation and before the first CUDA call -- rather
     * than judged against another configuration's bound. That is the whole point of
     * the rule: a new (head_dim, mask) may not silently reuse an existing tolerance. */
    bool known = false;
    float const atol = atol_for(head_dim, mask_type, &known);
    if (!known) {
        set_info(info, info_len,
            "no bound configured for head_dim=%d mask=%d (128/Dense, 128/Causal and "
            "64/Dense are the only pairs this glue judges)", head_dim, mask_type);
        return 0;
    }
    bool const provisional = bound_is_provisional(head_dim, mask_type);

    /* The P3.1 probe's Case A varlen shape (main.cpp:470). */
    int32_t const docs[2] = {128, 64};
    int32_t const rows = docs[0] + docs[1];
    int64_t cu[3] = {0, docs[0], rows};

    size_t const elems = static_cast<size_t>(rows) * static_cast<size_t>(heads)
        * static_cast<size_t>(head_dim);
    std::vector<float> qf(elems);
    std::vector<float> kf(elems);
    std::vector<float> vf(elems);
    std::vector<float> ref(elems);
    std::vector<float> got(elems);
    for (size_t i = 0; i < elems; ++i) {
        float const fi = static_cast<float>(i);
        /* Probe recipe (main.cpp:236-246). The inputs are quantised to BF16
         * first and read back as f32, so the comparison isolates the kernel's
         * internal arithmetic from the input staging. */
        qf[i] = bf16_to_f32(f32_to_bf16(0.05f * std::sin(0.01f * fi)));
        kf[i] = bf16_to_f32(f32_to_bf16(0.05f * std::cos(0.013f * fi)));
        vf[i] = bf16_to_f32(f32_to_bf16(0.05f * std::sin(0.017f * fi + 1.0f)));
    }

    /* Same mask on both sides. Comparing a Causal run against a DENSE reference is what made
     * the first real-machine run report max_abs=4.968e-02 over 97.5% of elements -- a number
     * about the mask, not about the closure (job 20260926-204423-0130). */
    int const ref_ok = mxh3_fmha_reference_mask_f32(
        qf.data(), kf.data(), vf.data(), rows, heads, head_dim, cu, 2, 1.0f, mask_type, ref.data());
    if (ref_ok != 1) {
        set_info(info, info_len, "reference has no semantics for mask_type %d",
            static_cast<int>(mask_type));
        return 0;
    }

    char run_info[512] = {0};
    int const rc = mxh3_fmha_attention_f32(qf.data(), kf.data(), vf.data(), rows, heads, head_dim,
        cu, 2, 1.0f, mask_type, got.data(), run_info, sizeof(run_info));
    if (rc != 1) {
        set_info(info, info_len, "closure did not run (rc=%d): %s", rc, run_info);
        return 0;
    }

    float max_abs = 0.0f;
    size_t over_atol = 0;
    /* The bound is PER (head_dim, mask), and every one of them is MEASURED on the
     * machine: 128/Dense keeps the bound measured on the Dense probe, 128/Causal uses
     * its own (see kAtolCausal), and 64/Dense its own (see kAtolDense64). Reusing one
     * for another is what made the first Causal run look like a kernel defect. */
    for (size_t i = 0; i < elems; ++i) {
        float const diff = std::fabs(got[i] - ref[i]);
        if (diff > max_abs) {
            max_abs = diff;
        }
        if (diff > atol) {
            ++over_atol;
        }
    }
    if (out_max_abs != nullptr) {
        *out_max_abs = max_abs;
    }
    if (out_over_atol != nullptr) {
        *out_over_atol = static_cast<uint64_t>(over_atol);
    }
    if (out_elements != nullptr) {
        *out_elements = static_cast<uint64_t>(elems);
    }
    set_info(info, info_len,
        "heads=%d head_dim=%d rows=%d mask=%d max_abs=%.3e over_atol=%zu/%zu atol=%.1e%s",
        heads, head_dim, rows, mask_type, static_cast<double>(max_abs), over_atol, elems,
        static_cast<double>(atol), provisional ? " PROVISIONAL_BOUND" : "");
    return max_abs <= atol ? 1 : 0;
}

extern "C" int mxh3_fmha_selftest_mask(int32_t heads, int32_t head_dim, int32_t mask_type,
    float* out_max_abs, char* info, size_t info_len) {
    /* The published entry point, kept as the thin wrapper it always was behaviourally:
       the (head_dim, mask) bound refactor is internal, so the P3.2-p / P6.1 machine
       evidence keeps its exact call and its exact reason string. */
    return selftest_mask_impl(heads, head_dim, mask_type, out_max_abs, nullptr, nullptr,
        info, info_len);
}

/* P6.2 step 3a: the same gate plus the measured DISTRIBUTION (how many elements exceeded
 * the per-(head_dim, mask) bound, out of how many compared), so the machine step can log
 * the reproducibility table and not only a pass/fail. Additive: the entry above is
 * unchanged, and the report entry is what the `(64, Dense)` arm calls. */
extern "C" int mxh3_fmha_selftest_mask_report(int32_t heads, int32_t head_dim, int32_t mask_type,
    float* out_max_abs, uint64_t* out_over_atol, uint64_t* out_elements,
    char* info, size_t info_len) {
    return selftest_mask_impl(heads, head_dim, mask_type, out_max_abs, out_over_atol,
        out_elements, info, info_len);
}
