/* ig-fmha glue (K2-3): extern "C" surface over the vendored TRT-LLM
 * trtllm-gen FMHA runner (cuda/fmha-kernels/fmhaRunner.cpp + the 87 SM100
 * cubins embedded by cubin/cubinAggregator.cpp). The runner and its option
 * pipeline stay verbatim; every ig-side adaptation lives here.
 *
 * Buffer contracts (mirrors trtllmGen_fmha_export/KernelParams.h with
 * mIsTrtllmLayout, i.e. the TRT-LLM engine layout):
 *   q          [sum_seq_q, heads_q, head_dim_qk] packed (var-seq, no padding)
 *   o          [sum_seq_q, heads_q, head_dim_v] packed
 *   kv_pool    paged pool of blocks, block = [heads_kv, tokens_per_page, dim]
 *              laid out linearly (token row stride = dim, block stride =
 *              heads_kv * tokens_per_page * dim); K blocks and V blocks live
 *              in the same pool and are addressed through the two halves of
 *              the page table (kvCacheUtils.h: "Shape [B, W, 2, M], where 2
 *              is table for K and V")
 *   page_idx   TRT-LLM layout (uses_shared_paged_kv_idx = 0, default):
 *              [batch, 2, max_pages_per_seq] int32, [:, 0, :] = physical K
 *              blocks, [:, 1, :] = physical V blocks. Shared single-table
 *              layout (uses_shared_paged_kv_idx = 1, required for
 *              sparse_type = DynamicTokenSparse: the FlashInfer DSV4
 *              production path feeds the trtllm-gen sparse-MLA cubins a
 *              [batch, max_pages_per_seq] table with K/V sharing one index,
 *              MLA latent K==V): one row per pool token with
 *              tokens_per_page = 1
 *   sliding_kv_pool  DSV4 dynamic-token-sparse MLA sliding-window pool base
 *              (same P1 row layout as kv_pool); required for
 *              sparse_type = DynamicTokenSparse(2), where attention_window
 *              MUST equal the kernel tileSizeKv (128)
 *
 * Softmax scale = 1 / (sqrt(head_dim_qk) * scale_q) - pass scale_q = 1.0
 * for plain attention.
 *
 * Returns follow the ds glue convention: 1 ok, 0 refused/failed (upstream
 * TLLM_CHECK/TLLM_THROW are caught at this boundary, never escaping into
 * Rust panics).
 */

#include "fmhaRunner.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace tk = tensorrt_llm::kernels;

/* Data_type (multiHeadAttentionCommon.h): 1=FP16 2=FP32 6=BF16 8=E4M3. */
typedef struct DsFmhaParams {
    /* ---- buffers ---- */
    void const* q;                  /* [sum_q, heads_q, head_dim_qk] */
    void const* kv_pool;            /* paged pool base (K and V blocks) */
    void const* sliding_kv_pool;    /* sparse MLA SWA pool, NULL unless dynamic sparse */
    int32_t const* page_idx;        /* [batch, 2, max_pages] K/V halves */
    int32_t const* seq_lens_kv;     /* [batch] */
    int32_t const* cum_seq_lens_q;  /* [batch + 1] */
    int32_t const* cum_seq_lens_kv; /* [batch + 1] (sparse: heads_kv * (batch + 1)) */
    int32_t const* sparse_topk_lens;/* [sum_q] per-token dynamic KV len, dynamic sparse only */
    void* o;                        /* [sum_q, heads_q, head_dim_v] */
    void* softmax_stats;            /* float2 partial stats (chunked prefill), else NULL */
    void const* attention_sinks;    /* float [heads_q] per-head sink logits (post-scale
                                     * domain, same as legacy sinks[h]: consumed as
                                     * exp(sink - scaled_max) in the softmax denominator),
                                     * NULL = no sinks */
    void* mc_scratch;               /* multiCtasKv partial-O scratch, NULL if disabled */
    void* mc_counter;               /* multiCtasKv atomic counters, NULL if disabled */
    /* ---- dims ---- */
    int32_t batch;
    int32_t heads_q;
    int32_t heads_kv;
    int32_t head_dim_qk;
    int32_t head_dim_v;
    int32_t max_seq_q;
    int32_t max_seq_kv;             /* must be > 0 for generation kernels */
    int32_t sum_seq_q;
    int32_t sum_seq_kv;
    int32_t max_pages_per_seq;      /* page-table width per sequence */
    int32_t tokens_per_page;        /* 32 dense paged; 1 sparse pool */
    int32_t num_pages_in_pool;      /* <= 0 -> INT_MAX (upstream "no bound check") */
    int32_t mp_count;               /* <= 0 -> queried from the device */
    /* ---- mode ---- */
    int32_t kernel_type;            /* FmhaKernelType: 0 ctx, 1 gen(auto), 2 swaps, 3 keeps */
    int32_t mask_type;              /* TrtllmGenAttentionMaskType: 0 dense .. 4 sw-custom */
    int32_t tile_scheduler;         /* 0 static, 1 persistent */
    int32_t multi_ctas_kv;          /* bool; needs mc_scratch + mc_counter */
    int32_t sparse_type;            /* 0 none, 1 static, 2 dynamic */
    int32_t sparse_topk;            /* topK for token sparse */
    int32_t uses_shared_paged_kv_idx; /* 1 = page_idx is the shared single-table
                                       * [batch, max_pages_per_seq] layout (K/V
                                       * share one index — MLA latent K==V;
                                       * FlashInfer/vLLM layout, what the DSV4
                                       * sparse-MLA cubins consume in the
                                       * FlashInfer production path); 0 (default)
                                       * = TRT-LLM two-half [batch, 2, m] */
    int32_t attention_window;       /* <= 0 -> INT_MAX (disabled); dynamic sparse: 128 */
    int32_t chunked_size;           /* <= 0 -> INT_MAX (disabled) */
    float scale_q;                  /* extra Q scale (softmax uses 1/(sqrt(d)*scale_q)) */
    void* stream;                   /* cudaStream_t */
} DsFmhaParams;

/* cudaDeviceGetAttribute takes an enum, not int (no implicit int->enum
 * in C++), so each attribute gets its own accessor passing the constant. */
static int ig_fmha_mp_count()
{
    int dev = 0, val = 0;
    if (cudaGetDevice(&dev) != cudaSuccess
        || cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
    {
        return 0;
    }
    return val;
}

static int ig_fmha_cc_major()
{
    int dev = 0, val = 0;
    if (cudaGetDevice(&dev) != cudaSuccess
        || cudaDeviceGetAttribute(&val, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
    {
        return 0;
    }
    return val;
}

static int ig_fmha_to_tllm(DsFmhaParams const* p, tk::TllmGenFmhaRunnerParams& out)
{
    if (!p || !p->q || !p->kv_pool || !p->o || !p->page_idx || !p->seq_lens_kv ||
        p->batch <= 0 || p->heads_q <= 0 || p->heads_kv <= 0 ||
        p->heads_q % p->heads_kv != 0 || p->sum_seq_q <= 0 || p->max_seq_kv <= 0 ||
        p->max_pages_per_seq <= 0 || p->tokens_per_page <= 0)
    {
        return 0;
    }

    std::memset(&out, 0, sizeof(out));
    /* DSV4 paths are all paged; Q is always a separate packed buffer. */
    out.mQkvLayout = tk::QkvLayout::PagedKv;
    out.mMaskType = static_cast<tk::TrtllmGenAttentionMaskType>(p->mask_type);
    out.mKernelType = static_cast<tk::FmhaKernelType>(p->kernel_type);
    out.mTileScheduler = static_cast<tk::TileScheduler>(p->tile_scheduler);
    out.mMultiCtasKvMode = p->multi_ctas_kv != 0;
    out.mUseBlockSparseAttention = false;
    out.mUsesSharedPagedKvIdx = p->uses_shared_paged_kv_idx != 0;

    out.qPtr = p->q;
    out.kPtr = p->kv_pool;
    out.vPtr = p->kv_pool;
    out.kvPtr = p->kv_pool;
    out.slidingWindowKvPoolBasePtr = p->sliding_kv_pool;
    out.kvPageIdxPtr = p->page_idx;
    out.seqLensKvPtr = p->seq_lens_kv;
    out.cumSeqLensQPtr = p->cum_seq_lens_q;
    out.cumSeqLensKvPtr = p->cum_seq_lens_kv;
    out.ptrSparseMlaTopKLens = p->sparse_topk_lens;
    out.multiCtasKvCounterPtr = static_cast<int32_t*>(p->mc_counter);
    out.multiCtasKvScratchPtr = p->mc_scratch;
    out.softmaxStatsPtr = static_cast<float2*>(p->softmax_stats);
    out.attentionSinksPtr = static_cast<float const*>(p->attention_sinks);
    out.oPtr = p->o;

    out.mHeadDimQk = p->head_dim_qk;
    out.mHeadDimV = p->head_dim_v;
    out.mHeadDimQkNope = p->head_dim_qk; /* MLA-only (rope split), unused for 512/512 */
    out.mNumHeadsQ = p->heads_q;
    out.mNumHeadsKv = p->heads_kv;
    out.mNumHeadsQPerKv = p->heads_q / p->heads_kv;
    out.mBatchSize = p->batch;
    out.mMaxSeqLenCacheKv = p->max_seq_kv;
    out.mMaxSeqLenQ = p->max_seq_q > 0 ? p->max_seq_q : 1;
    out.mMaxSeqLenKv = p->max_seq_kv;
    out.mAttentionWindowSize = p->attention_window > 0 ? p->attention_window : INT_MAX;
    out.mChunkedAttentionSize = p->chunked_size > 0 ? p->chunked_size : INT_MAX;
    out.mSumOfSeqLensQ = p->sum_seq_q;
    /* >= 0 passes through verbatim (sparse MLA passes 0 like FlashInfer's
     * value-initialized RunnerParams; decode PagedKv kernels do not consume
     * it); < 0 keeps the legacy batch*max_seq_kv auto fallback. */
    out.mSumOfSeqLensKv = p->sum_seq_kv >= 0 ? p->sum_seq_kv : p->batch * p->max_seq_kv;
    out.mMaxNumPagesPerSeqKv = p->max_pages_per_seq;
    out.mNumTokensPerPage = p->tokens_per_page;
    out.mNumPagesInMemPool = p->num_pages_in_pool > 0 ? p->num_pages_in_pool : INT_MAX;
    out.mMultiProcessorCount = p->mp_count > 0 ? p->mp_count : ig_fmha_mp_count();
    out.mScaleQ = p->scale_q != 0.0f ? p->scale_q : 1.0f;
    out.mSparseAttention = static_cast<tk::SparseType>(p->sparse_type);
    out.mSparseTopK = p->sparse_topk;
    out.stream = static_cast<cudaStream_t>(p->stream);
    return 1;
}

extern "C" void* ig_fmha_create(int dtype_q, int dtype_k, int dtype_v, int dtype_out)
{
    try
    {
        return new tk::TllmGenFmhaRunner(static_cast<tk::Data_type>(dtype_q),
            static_cast<tk::Data_type>(dtype_k), static_cast<tk::Data_type>(dtype_v),
            static_cast<tk::Data_type>(dtype_out));
    }
    catch (std::exception const& e)
    {
        std::fprintf(stderr, "ig_fmha_create: %s\n", e.what());
        return nullptr;
    }
}

extern "C" void ig_fmha_destroy(void* runner)
{
    delete static_cast<tk::TllmGenFmhaRunner*>(runner);
}

/* 1 = a precompiled cubin (or NVRTC path) matches the configuration. Pure
 * heuristic pipeline (FmhaAutoTuner) - no device buffers are touched, so a
 * probe with placeholder pointers is safe. */
extern "C" int ig_fmha_is_supported(void* runner, DsFmhaParams const* params)
{
    auto* r = static_cast<tk::TllmGenFmhaRunner*>(runner);
    if (!r)
    {
        return 0;
    }
    tk::TllmGenFmhaRunnerParams tllm;
    if (!ig_fmha_to_tllm(params, tllm))
    {
        return 0;
    }
    try
    {
        auto [ok, info] = r->isSupportedWithInfo(tllm);
        if (!ok)
        {
            std::fprintf(stderr, "ig_fmha_is_supported: %s\n", info.c_str());
        }
        return ok ? 1 : 0;
    }
    catch (std::exception const& e)
    {
        std::fprintf(stderr, "ig_fmha_is_supported: %s\n", e.what());
        return 0;
    }
}

/* Pro-only read-only observation of the same public selection pipeline.
 * No kernel, option default, runner state, or allocation is changed here. */
extern "C" int ig_pro_fmha_describe(void* runner, DsFmhaParams const* params,
                                    unsigned char* output, size_t capacity)
{
    auto* r = static_cast<tk::TllmGenFmhaRunner*>(runner);
    if (!r || !output || capacity == 0) return 0;
    output[0] = 0;
    tk::TllmGenFmhaRunnerParams tllm;
    if (!ig_fmha_to_tllm(params, tllm)) return 0;
    try
    {
        auto [ok, info] = r->isSupportedWithInfo(tllm);
        if (!ok || info.size() + 1 > capacity) return 0;
        std::memcpy(output, info.c_str(), info.size() + 1);
        return 1;
    }
    catch (std::exception const& e)
    {
        std::fprintf(stderr, "ig_pro_fmha_describe: %s\n", e.what());
        return 0;
    }
}

extern "C" int ig_pro_fmha_workspace(void* runner, DsFmhaParams const* params,
                                      uint64_t* fields, size_t count)
{
    if (!runner || !fields || count != 16) return 0;
    std::memset(fields, 0, count * sizeof(uint64_t));
    tk::TllmGenFmhaRunnerParams converted;
    if (!ig_fmha_to_tllm(params, converted)) return 0;
    try
    {
        auto const values = static_cast<tk::TllmGenFmhaRunner*>(runner)->proWorkspace(converted);
        std::memcpy(fields, values.data(), sizeof(values));
        return 1;
    }
    catch (std::exception const& error)
    {
        std::fprintf(stderr, "ig_pro_fmha_workspace: %s\n", error.what());
        return 0;
    }
}

extern "C" int ig_fmha_run(void* runner, DsFmhaParams const* params)
{
    auto* r = static_cast<tk::TllmGenFmhaRunner*>(runner);
    if (!r)
    {
        return 0;
    }
    tk::TllmGenFmhaRunnerParams tllm;
    if (!ig_fmha_to_tllm(params, tllm))
    {
        return 0;
    }
    try
    {
        r->run(tllm);
        return 1;
    }
    catch (std::exception const& e)
    {
        std::fprintf(stderr, "ig_fmha_run: %s\n", e.what());
        return 0;
    }
}

/* ---------------------------------------------------------------------------
 * Selftest (B200 lane): dense causal paged MTP decode (2 draft tokens per
 * batch), BF16 H512 GQA (heads_kv = 4, numHeadsQPerKv = 32) - the exact
 * "PagedKvCausalP32MultiCtasKvGmemSepVarSeqQ64Kv128StaticGroupedKeepsAbForGen"
 * cubin - against a host twin that gathers K/V rows through both page-table
 * halves, plus an isSupported probe of the DSV4 dynamic-token-sparse decode
 * configuration (dual-pool P1), whose full numeric twin lands with the K2-5
 * engine integration.
 *
 * Why this exact shape (k2v3 rounds 4-5 root cause chain, all verified on
 * the host probe against the closed-source .a - never trust isSupported
 * alone, see below):
 *  1. The autotuner picks Swaps kernels when grouped numTokensQ
 *     (= maxSeqQ * numHeadsQPerKv) <= 32, Keeps otherwise (disassembled
 *     heuristic; also stated in FmhaKernelType::Generation docs). All dense
 *     decode cubins in the 87-variant set are Keeps, Swaps only exists as
 *     NVRTC JIT - and checkIfKernelExist() short-circuits to TRUE on the
 *     NVRTC path (fmhaKernels.h shouldUseNvrtc), so supported=1 does NOT
 *     prove a cubin hit (round-5 false positive: hkv=8/16:1 passed the
 *     gate, then run() JIT-failed on libnvrtc/cuda.h).
 *  2. Keeps needs the disassembled gate mTileSizeQ / mNumHeadsQPerKv > 1
 *     for groupsTokensHeadsQ=1 (round-4 killer: MLA-style hkv=1 gave
 *     128/128 = 1; hkv=2 gives Q64/64 = 1 - both die).
 *  => heads_kv=4 + MTP 2 tokens: grouped numTokensQ = 2*32 = 64 > 32
 *     (Keeps) and tileSizeQ=64 / numHeadsQPerKv=32 = 2 > 1 (Grouped) ->
 *     probe-verified cubin hit through the full run() path.
 *
 * Causal spec-decoding mask (fmhaReduction.cu: seqLenKv -= (maxSeqLenQ-1) -
 * ctaIdxQ): Q token i attends kv[0 .. kvLen - N + i], i.e. the first draft
 * token sees kvLen - 1 KV rows, the last sees all kvLen.
 *
 * The autotuner also upgrades multiCtasKvMode to GmemReductionWithSepKernel
 * for these shapes, so run() requires the partial-reduction scratch pool
 * (partialStats float2 tiles, then partialO bf16 tiles per
 * fmhaReduction.cu) and the per-CTA counter - both allocated below with
 * generous upper bounds.
 * ------------------------------------------------------------------------ */

static uint32_t lcg_state = 0xF00D5EEDu;
static float lcg_randf()
{
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (float) (lcg_state >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f;
}

extern "C" int ig_fmha_selftest(void)
{
    constexpr int kB = 4, kHq = 128, kHkv = 4, kDim = 512;
    constexpr int kQTok = 2; /* MTP draft tokens per batch (see header note) */
    constexpr int kPage = 32, kPages = 128; /* 128 physical blocks * 32 tok */
    int const kvLens[kB] = {352, 1300, 33, 2000};
    int const maxKv = 2000;
    int const maxBlocks = (maxKv + kPage - 1) / kPage; /* 63 */
    constexpr int kDtypeBf16 = 6;                      /* Data_type::DATA_TYPE_BF16 */

    if (ig_fmha_cc_major() != 10)
    {
        std::fprintf(stderr, "ig_fmha_selftest: needs SM100 (B200), skipping\n");
        return 0;
    }

    size_t const poolElems = (size_t) kPages * kHkv * kPage * kDim; /* block = [Hkv, page, dim] */
    size_t const qElems = (size_t) kB * kQTok * kHq * kDim;
    std::vector<__nv_bfloat16> poolH(poolElems), qH(qElems), oH(qElems);
    for (auto& v : poolH)
    {
        v = __float2bfloat16_rn(lcg_randf());
    }
    for (auto& v : qH)
    {
        v = __float2bfloat16_rn(lcg_randf() * 0.05f);
    }
    /* Page table: distinct physical blocks for the K and V halves so the
     * twin genuinely validates both indirections (K: x, V: x + 64 mod 128). */
    std::vector<int32_t> pageIdxH((size_t) kB * 2 * maxBlocks);
    for (int b = 0; b < kB; ++b)
    {
        for (int blk = 0; blk < maxBlocks; ++blk)
        {
            int32_t const kPage_ = (b * 31 + blk) % kPages;
            pageIdxH[(b * 2 + 0) * maxBlocks + blk] = kPage_;
            pageIdxH[(b * 2 + 1) * maxBlocks + blk] = (kPage_ + kPages / 2) % kPages;
        }
    }
    int cumQ[kB + 1], cumKv[kB + 1];
    cumQ[0] = cumKv[0] = 0;
    for (int b = 0; b < kB; ++b)
    {
        cumQ[b + 1] = cumQ[b] + kQTok;
        cumKv[b + 1] = cumKv[b] + kvLens[b];
    }

    /* multiCtasKv partial-reduction scratch. Upper bound (fmhaReduction.cu
     * layout [B, headCtas, ctasQ, ctasKv, tileQ] float2, then the same tile
     * count * headDimPerCta(256) * 2B partialO): 4*4*4*16*128 float2 = 1 MiB
     * stats + 64 MiB partialO. 96 MiB leaves ample slack; B200 has 180 GB. */
    size_t const mcScratchBytes = (size_t) 96 << 20;
    size_t const mcCounterBytes = 4096 * sizeof(int32_t);

    void *poolD = nullptr, *qD = nullptr, *oD = nullptr, *pageIdxD = nullptr,
         *seqLensD = nullptr, *cumQD = nullptr, *cumKvD = nullptr, *mcScratchD = nullptr,
         *mcCounterD = nullptr;
    bool ok = cudaMalloc(&poolD, poolElems * sizeof(__nv_bfloat16)) == cudaSuccess
        && cudaMalloc(&qD, qElems * sizeof(__nv_bfloat16)) == cudaSuccess
        && cudaMalloc(&oD, qElems * sizeof(__nv_bfloat16)) == cudaSuccess
        && cudaMalloc(&pageIdxD, pageIdxH.size() * sizeof(int32_t)) == cudaSuccess
        && cudaMalloc(&seqLensD, kB * sizeof(int32_t)) == cudaSuccess
        && cudaMalloc(&cumQD, (kB + 1) * sizeof(int32_t)) == cudaSuccess
        && cudaMalloc(&cumKvD, (kB + 1) * sizeof(int32_t)) == cudaSuccess
        && cudaMalloc(&mcScratchD, mcScratchBytes) == cudaSuccess
        && cudaMalloc(&mcCounterD, mcCounterBytes) == cudaSuccess
        && cudaMemcpy(poolD, poolH.data(), poolElems * sizeof(__nv_bfloat16),
               cudaMemcpyHostToDevice) == cudaSuccess
        && cudaMemcpy(qD, qH.data(), qElems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice)
               == cudaSuccess
        && cudaMemcpy(pageIdxD, pageIdxH.data(), pageIdxH.size() * sizeof(int32_t),
               cudaMemcpyHostToDevice) == cudaSuccess
        && cudaMemcpy(seqLensD, kvLens, kB * sizeof(int32_t), cudaMemcpyHostToDevice)
               == cudaSuccess
        && cudaMemcpy(cumQD, cumQ, (kB + 1) * sizeof(int32_t), cudaMemcpyHostToDevice)
               == cudaSuccess
        && cudaMemcpy(cumKvD, cumKv, (kB + 1) * sizeof(int32_t), cudaMemcpyHostToDevice)
               == cudaSuccess;
    if (!ok)
    {
        std::fprintf(stderr, "ig_fmha_selftest: alloc/copy failed\n");
        return 0;
    }
    /* The closed-source cubin consumes the counters as arrival slots; start
     * them at zero like the upstream dispatcher's zeroed workspace. */
    cudaMemset(mcCounterD, 0, mcCounterBytes);

    void* runner = ig_fmha_create(kDtypeBf16, kDtypeBf16, kDtypeBf16, kDtypeBf16);
    if (!runner)
    {
        return 0;
    }

    /* ---- dense causal paged MTP decode (PagedKvCausalP32 ... GroupedKeepsAbForGen) ---- */
    DsFmhaParams p{};
    p.q = qD;
    p.kv_pool = poolD;
    p.sliding_kv_pool = nullptr;
    p.page_idx = (int32_t const*) pageIdxD;
    p.seq_lens_kv = (int32_t const*) seqLensD;
    p.cum_seq_lens_q = (int32_t const*) cumQD;
    p.cum_seq_lens_kv = (int32_t const*) cumKvD;
    p.sparse_topk_lens = nullptr;
    p.o = oD;
    p.softmax_stats = nullptr;
    p.mc_scratch = mcScratchD; /* autotuner upgrades to GmemReductionWithSepKernel */
    p.mc_counter = mcCounterD;
    p.batch = kB;
    p.heads_q = kHq;
    p.heads_kv = kHkv;
    p.head_dim_qk = kDim;
    p.head_dim_v = kDim;
    p.max_seq_q = kQTok; /* MTP spec-decoding semantics (grouped family is selected by heads_kv) */
    p.max_seq_kv = maxKv;
    p.sum_seq_q = kB * kQTok;
    p.sum_seq_kv = cumKv[kB];
    p.max_pages_per_seq = maxBlocks;
    p.tokens_per_page = kPage;
    p.num_pages_in_pool = kPages;
    p.mp_count = 0;
    p.kernel_type = 1; /* Generation: heuristic picks Swaps/Keeps (128 > 16 -> Keeps) */
    p.mask_type = 0;   /* Dense: engine decode semantics; cubin path rewrites to Causal */
    p.tile_scheduler = 1;
    p.multi_ctas_kv = 0;
    p.sparse_type = 0;
    p.sparse_topk = 0;
    p.uses_shared_paged_kv_idx = 0; /* dense twin stays on the TRT-LLM [B,2,M] layout */
    p.attention_window = 0;
    p.chunked_size = 0;
    p.scale_q = 1.0f;
    p.stream = nullptr;

    int pass = 0;
    /* Host twin: causal MTP decode over the paged pool. Q token i attends
     * kv[0 .. kvLen - kQTok + i] (causal spec-decoding, see header note).
     * When sinks != nullptr the softmax denominator gains
     * exp(sinks[h] - m) - post-scale domain, matching both the vendored
     * reduction kernel (fmhaReduction.cu: sumVal += exp2f(sink*M_LOG2E -
     * maxVal*softmaxScaleLog2)) and the legacy stack (dsv4_kernels.inc:
     * m = sinks[h] against s = dot*rs*scale). */
    auto twin = [&](std::vector<__nv_bfloat16> const& outH, float const* sinks,
                    int const (&kvL)[kB], int maxKvL, std::vector<int32_t> const& pgIdx,
                    int maxBlocksL) {
        float const scale = 1.0f / std::sqrt((float) kDim);
        float maxDiff = 0.0f;
        int bad = 0;
        std::vector<float> scores(maxKvL), probs(maxKvL);
        for (int b = 0; b < kB && bad < 8; ++b)
        {
            int const kvLen = kvL[b];
            for (int i = 0; i < kQTok; ++i)
            {
                int const effKv = kvLen - kQTok + i + 1;
                for (int h = 0; h < kHq; ++h)
                {
                    int const hkvIdx = h / (kHq / kHkv); /* GQA: 16 Q heads share a KV head */
                    __nv_bfloat16 const* qRowH
                        = &qH[((size_t) (b * kQTok + i) * kHq + h) * kDim];
                    /* bf16 dot in fp32: K rows gathered via the K half of the page table. */
                    float m = -1e30f;
                    for (int t = 0; t < effKv; ++t)
                    {
                        int32_t const pg = pgIdx[(b * 2 + 0) * maxBlocksL + t / kPage];
                        __nv_bfloat16 const* kRow
                            = &poolH[((size_t) (pg * kHkv + hkvIdx) * kPage + t % kPage) * kDim];
                        float s = 0.0f;
                        for (int d = 0; d < kDim; ++d)
                        {
                            s += __bfloat162float(qRowH[d]) * __bfloat162float(kRow[d]);
                        }
                        scores[t] = s * scale;
                        m = scores[t] > m ? scores[t] : m;
                    }
                    float z = 0.0f;
                    for (int t = 0; t < effKv; ++t)
                    {
                        probs[t] = std::exp(scores[t] - m);
                        z += probs[t];
                    }
                    if (sinks)
                    {
                        z += std::exp(sinks[h] - m);
                    }
                    for (int t = 0; t < effKv; ++t)
                    {
                        probs[t] /= z;
                    }
                    for (int d = 0; d < kDim; ++d)
                    {
                        float acc = 0.0f;
                        for (int t = 0; t < effKv; ++t)
                        {
                            int32_t const pg = pgIdx[(b * 2 + 1) * maxBlocksL + t / kPage];
                            __nv_bfloat16 const* vRow
                                = &poolH[((size_t) (pg * kHkv + hkvIdx) * kPage + t % kPage) * kDim];
                            acc += probs[t] * __bfloat162float(vRow[d]);
                        }
                        float const dev = __bfloat162float(
                            outH[((size_t) (b * kQTok + i) * kHq + h) * kDim + d]);
                        float const diff = std::fabs(dev - acc);
                        maxDiff = diff > maxDiff ? diff : maxDiff;
                        if (!(diff <= 3e-2f * std::fmax(1.0f, std::fabs(acc))) && bad < 8)
                        {
                            if (bad == 0)
                            {
                                std::fprintf(stderr,
                                    "ig_fmha_selftest: MISMATCH b=%d i=%d h=%d d=%d dev=%f "
                                    "ref=%f sink=%s\n",
                                    b, i, h, d, dev, acc, sinks ? "on" : "off");
                            }
                            ++bad;
                        }
                    }
                }
            }
        }
        return std::make_pair(maxDiff, bad);
    };

    do
    {
        if (!ig_fmha_is_supported(runner, &p))
        {
            break;
        }
        if (!ig_fmha_run(runner, &p) || cudaDeviceSynchronize() != cudaSuccess
            || cudaMemcpy(oH.data(), oD, qElems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost)
                != cudaSuccess)
        {
            std::fprintf(stderr, "ig_fmha_selftest: run/copyback failed: %s\n",
                cudaGetErrorString(cudaGetLastError()));
            break;
        }

        auto const [maxDiff, bad] = twin(oH, nullptr, kvLens, maxKv, pageIdxH, maxBlocks);
        if (bad)
        {
            break;
        }
        std::printf("ig_fmha_selftest: dense GQA MTP decode PASS (max_diff=%.4g)\n", maxDiff);
        pass = 1;
    } while (false);

    /* ---- K2-5a F1: attention-sink injection ----
     * Criterion 1 (channel consumed): same inputs, sink=null vs sink=[val]
     * must produce different outputs. Criterion 2 (math): host twin with the
     * sink term z += exp(sink[h] - m). This shape upgrades to
     * GmemReductionWithSepKernel, so this exercises the fmhaReduction.cu
     * consumption point. */
    std::vector<float> sinksH;
    float* sinksD = nullptr;
    if (pass)
    {
        sinksH.resize(kHq);
        for (int h = 0; h < kHq; ++h)
        {
            sinksH[h] = 0.5f + (h % 8) * 0.25f; /* 0.5 .. 2.25, clearly visible */
        }
        if (cudaMalloc(&sinksD, kHq * sizeof(float)) != cudaSuccess
            || cudaMemcpy(sinksD, sinksH.data(), kHq * sizeof(float), cudaMemcpyHostToDevice)
                != cudaSuccess)
        {
            std::fprintf(stderr, "ig_fmha_selftest: sink alloc/copy failed\n");
            pass = 0;
        }
    }
    if (pass)
    {
        std::vector<__nv_bfloat16> const oH0(oH); /* sink-less run-1 reference */
        p.attention_sinks = sinksD;
        bool const ok = ig_fmha_run(runner, &p) && cudaDeviceSynchronize() == cudaSuccess
            && cudaMemcpy(oH.data(), oD, qElems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost)
                == cudaSuccess;
        p.attention_sinks = nullptr;
        if (!ok)
        {
            std::fprintf(stderr, "ig_fmha_selftest: sink run failed: %s\n",
                cudaGetErrorString(cudaGetLastError()));
            pass = 0;
        }
        else
        {
            float move = 0.0f;
            for (size_t i = 0; i < qElems; ++i)
            {
                float const d = std::fabs(
                    __bfloat162float(oH[i]) - __bfloat162float(oH0[i]));
                move = d > move ? d : move;
            }
            if (move == 0.0f)
            {
                std::fprintf(stderr,
                    "ig_fmha_selftest: sink NOT consumed (reduction path, outputs identical)\n");
                pass = 0;
            }
            else
            {
                auto const [md, bad] = twin(oH, sinksH.data(), kvLens, maxKv, pageIdxH, maxBlocks);
                if (bad)
                {
                    pass = 0;
                }
                else
                {
                    std::printf(
                        "ig_fmha_selftest: sink injection (reduction path) PASS "
                        "(max_diff=%.4g, sink_move=%.4g)\n",
                        md, move);
                }
            }
        }
    }

    /* ---- K2-5a F1 probe: sink injection, short-KV path (no gmem reduction
     * expected: all kvLens <= 128 -> numCtasKv = 1) ----
     * Open question: whether the non-reduction cubin consumes
     * ptrAttentionSinks. Verdict is printed, NOT pass-gated - "not consumed"
     * means the engine falls back to external lse math for this shape. A
     * numeric MISMATCH with sinks consumed, however, is a real failure. */
    if (pass)
    {
        int const kvLens1[kB] = {32, 64, 33, 100};
        int const maxKv1 = 100;
        int const maxBlocks1 = (maxKv1 + kPage - 1) / kPage; /* 4 */
        std::vector<int32_t> pageIdx1((size_t) kB * 2 * maxBlocks1);
        for (int b = 0; b < kB; ++b)
        {
            for (int blk = 0; blk < maxBlocks1; ++blk)
            {
                int32_t const pg = (b * 7 + blk) % kPages;
                pageIdx1[(b * 2 + 0) * maxBlocks1 + blk] = pg;
                pageIdx1[(b * 2 + 1) * maxBlocks1 + blk] = (pg + kPages / 2) % kPages;
            }
        }
        int cumKv1[kB + 1];
        cumKv1[0] = 0;
        for (int b = 0; b < kB; ++b)
        {
            cumKv1[b + 1] = cumKv1[b] + kvLens1[b];
        }
        DsFmhaParams p1 = p;
        p1.max_seq_kv = maxKv1;
        p1.sum_seq_kv = cumKv1[kB];
        p1.max_pages_per_seq = maxBlocks1;
        bool const up = cudaMemcpy(seqLensD, kvLens1, kB * sizeof(int32_t),
                              cudaMemcpyHostToDevice) == cudaSuccess
            && cudaMemcpy(cumKvD, cumKv1, (kB + 1) * sizeof(int32_t), cudaMemcpyHostToDevice)
                == cudaSuccess
            && cudaMemcpy(pageIdxD, pageIdx1.data(), pageIdx1.size() * sizeof(int32_t),
                   cudaMemcpyHostToDevice)
                == cudaSuccess;
        std::vector<__nv_bfloat16> oH0s(qElems), oH1s(qElems);
        bool ran = up && ig_fmha_is_supported(runner, &p1);
        if (ran)
        {
            p1.attention_sinks = nullptr;
            ran = ig_fmha_run(runner, &p1) && cudaDeviceSynchronize() == cudaSuccess
                && cudaMemcpy(oH0s.data(), oD, qElems * sizeof(__nv_bfloat16),
                      cudaMemcpyDeviceToHost)
                    == cudaSuccess;
        }
        if (ran)
        {
            p1.attention_sinks = sinksD;
            ran = ig_fmha_run(runner, &p1) && cudaDeviceSynchronize() == cudaSuccess
                && cudaMemcpy(oH1s.data(), oD, qElems * sizeof(__nv_bfloat16),
                      cudaMemcpyDeviceToHost)
                    == cudaSuccess;
            p1.attention_sinks = nullptr;
        }
        if (!ran)
        {
            std::printf(
                "ig_fmha_selftest: short-KV sink probe INCONCLUSIVE (run failed: %s)\n",
                cudaGetErrorString(cudaGetLastError()));
        }
        else
        {
            float move = 0.0f;
            for (size_t i = 0; i < qElems; ++i)
            {
                float const d = std::fabs(
                    __bfloat162float(oH1s[i]) - __bfloat162float(oH0s[i]));
                move = d > move ? d : move;
            }
            if (move == 0.0f)
            {
                std::printf(
                    "ig_fmha_selftest: short-KV sink probe: NOT consumed "
                    "(engine must use external lse math for this shape)\n");
            }
            else
            {
                auto const [md, bad] = twin(oH1s, sinksH.data(), kvLens1, maxKv1, pageIdx1, maxBlocks1);
                if (bad)
                {
                    std::fprintf(stderr,
                        "ig_fmha_selftest: short-KV sink MISMATCH (consumed but wrong math)\n");
                    pass = 0;
                }
                else
                {
                    std::printf(
                        "ig_fmha_selftest: sink injection (short-KV path) PASS "
                        "(max_diff=%.4g, sink_move=%.4g)\n",
                        md, move);
                }
            }
        }
    }

    /* ---- DSV4 dynamic-token-sparse decode probe (dual-pool P1) ----
     * The 87-cubin set must resolve the real DSV4 decode configuration;
     * pointers are placeholders (is_supported never dereferences them).
     * Single Q token: the sliding-window KV pool requires mSingleTokenQPerCta
     * (checkFmhaOptions), i.e. the SWA-pool sparse path is a 1-token probe.
     * Inherited mc_scratch/mc_counter are harmless (probe never launches). */
    if (pass)
    {
        DsFmhaParams sp = p;
        sp.sliding_kv_pool = poolD;
        sp.sparse_topk_lens = (int32_t const*) seqLensD; /* shape probe only */
        sp.heads_kv = 1; /* DSV4 sparse MLA is 128:1 (unlike the dense GQA probe) */
        sp.batch = 2;
        sp.max_seq_q = 1;
        sp.max_seq_kv = 1024;
        sp.sum_seq_q = 2;
        sp.sum_seq_kv = 2048;
        sp.max_pages_per_seq = 512; /* = topK index width */
        sp.tokens_per_page = 1;     /* compressed pool: one token per page */
        sp.num_pages_in_pool = 4096;
        sp.mask_type = 0;           /* MLA gen kernels use the dense mask */
        sp.sparse_type = 2;         /* DynamicTokenSparse */
        sp.sparse_topk = 512;
        sp.attention_window = 128;  /* must equal tileSizeKv (checkFmhaOptions) */
        if (!ig_fmha_is_supported(runner, &sp))
        {
            std::fprintf(stderr, "ig_fmha_selftest: DSV4 sparse decode config NOT supported\n");
            pass = 0;
        }
        else
        {
            std::printf("ig_fmha_selftest: DSV4 sparse decode config supported\n");
        }
    }

    ig_fmha_destroy(runner);
    cudaFree(sinksD);
    cudaFree(poolD);
    cudaFree(qD);
    cudaFree(oD);
    cudaFree(pageIdxD);
    cudaFree(seqLensD);
    cudaFree(cumQD);
    cudaFree(cumKvD);
    cudaFree(mcScratchD);
    cudaFree(mcCounterD);
    return pass;
}
