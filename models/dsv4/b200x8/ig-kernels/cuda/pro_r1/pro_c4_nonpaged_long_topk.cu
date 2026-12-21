// SPDX-License-Identifier: Apache-2.0
// SGLang topk_v2 over the long nonpaged C4 logits: the kernels and the dispatch of
// TopKKernel<true>::plan and TopKKernel<true>::launch, with the raw selected indices
// (TopKMode::INDICES) as output. Built with the cluster widths SGLang's JIT probe compiles in
// on B200 (-DSGL_TOPK_V2_MAX_C8_OCC2=33 -DSGL_TOPK_V2_MAX_C16_OCC1=7).
#include "pro_c4_nonpaged_long.h"

#include <cuda_runtime.h>
#include <deepseek_v4/topk_v2.cuh>
// SGLang's own occupancy probe: the cluster widths compiled in must match the device.
#include <occupancy/cluster_probe.cuh>

#include <algorithm>

static_assert(SUPPORT_CLUSTER && sglang::kNumPersistentClusters == 33 && sglang::kMaxCluster16BatchSize == 7);
static_assert(DS_C4_NPL_TOPK <= sglang::kMaxTopK);
// Blocks of more than kClusterMaxBatch rows take topk_v2's non-cluster levels.
static_assert(DS_C4_NPL_MAX_ROWS > sglang::kClusterMaxBatch);

namespace {
using sglang::TopKMode;
constexpr TopKMode kMode = TopKMode::INDICES;

// Built against SGLang 1.0.0's topk_v2 with -DSGL_TOPK_MODE=1 (vendor/sglang/1.0.0, exact: the
// selected values are torch.topk's) this is the same dispatch; its small-batch cluster kernels
// keep their tie staging in dynamic shared memory. 297e54f's kernels take none and keep an
// arbitrary part of a threshold bin with more than kMaxNumTie members.
#ifdef SGL_TOPK_MODE
static_assert(SGL_TOPK_MODE == 1);
constexpr int kClusterSmem = static_cast<int>(sglang::kMaxTopK * sizeof(int32_t));
#else
constexpr int kClusterSmem = 0;
#endif

// One cudaLaunchKernelEx as host::LaunchKernel(grid, kBlockSize, stream, smem)
// .config({.use_pdl = true, .cluster_dim = cluster}) issues it (PDL first, then the cluster).
template <typename Kernel>
cudaError_t launch(Kernel kernel, dim3 grid, const dim3* cluster, cudaStream_t stream,
                   const sglang::TopKPagedParams& params, int smem = 0) {
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    unsigned count = 1;
    if (cluster) {
        attrs[1].id = cudaLaunchAttributeClusterDimension;
        attrs[1].val.clusterDim = {cluster->x, cluster->y, cluster->z};
        count = 2;
    }
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = sglang::kBlockSize;
    config.stream = stream;
    config.dynamicSmemBytes = smem;
    config.attrs = attrs;
    config.numAttrs = count;
    return cudaLaunchKernelEx(&config, kernel, params);
}

// TopKKernel<true>::launch<INDICES>(params, max_seq_len) under SUPPORT_CLUSTER, max_seq_len
// being the logits view's width (SGLang's scores.size(1)).
cudaError_t launch_topk(const sglang::TopKPagedParams& params, uint32_t max_seq_len, cudaStream_t stream) {
    using namespace sglang;
    const auto batch_size = params.batch_size;
    const bool use_cluster = max_seq_len > params.static_cluster_floor && batch_size <= kClusterMaxBatch;
    if (use_cluster) {
        if (batch_size <= kMaxCluster16BatchSize) {
            constexpr uint32_t kClusterSize = 16;
            const dim3 cluster{1, kClusterSize};
            return launch(topk_small_batch_cluster_kernel<true, kMode, kClusterSize, 1>,
                          dim3{batch_size, kClusterSize}, &cluster, stream, params, kClusterSmem);
        }
        constexpr uint32_t kClusterSize = 8;
        const dim3 cluster{1, kClusterSize};
        if (batch_size <= kNumPersistentClusters)
            return launch(topk_small_batch_cluster_kernel<true, kMode, kClusterSize, 2>,
                          dim3{batch_size, kClusterSize}, &cluster, stream, params, kClusterSmem);
        const uint32_t num_clusters = std::min(batch_size, kNumPersistentClusters);
        if (const auto status = launch(topk_persistent_cluster_kernel<true, kClusterSize>,
                                       dim3{num_clusters, kClusterSize}, &cluster, stream, params);
            status != cudaSuccess)
            return status;
        return launch(topk_main_kernel<true, /*kLevel=*/3, kMode>, dim3{batch_size}, nullptr, stream, params);
    }
    if (max_seq_len <= kReg2MaxSeqLen)
        return launch(topk_main_kernel<true, /*kLevel=*/0, kMode>, dim3{batch_size}, nullptr, stream, params);
    if (max_seq_len <= kReg4MaxSeqLen)
        return launch(topk_main_kernel<true, /*kLevel=*/1, kMode>, dim3{batch_size}, nullptr, stream, params);
    return launch(topk_main_kernel<true, /*kLevel=*/2, kMode>, dim3{batch_size}, nullptr, stream, params);
}
}  // namespace

// Resolve every TopK kernel this bridge may launch on the current context, allow the
// non-portable 16-block clusters as SGLang does on its first launch per device, and require
// the device's cluster capacity to equal the compiled-in widths.
extern "C" int ds_pro_c4_npl_topk_prepare() {
    try {
        if (sglang::get_max_active_clusters(8, 2) != sglang::kNumPersistentClusters
            || sglang::get_max_active_clusters(16, 1) != sglang::kMaxCluster16BatchSize)
            return cudaErrorNotSupported;
    } catch (...) {
        return cudaErrorNotSupported;
    }
    const auto small16 = reinterpret_cast<const void*>(sglang::topk_small_batch_cluster_kernel<true, kMode, 16, 1>);
    if (const auto status = cudaFuncSetAttribute(small16, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        status != cudaSuccess)
        return status;
    const auto small8 = reinterpret_cast<const void*>(sglang::topk_small_batch_cluster_kernel<true, kMode, 8, 2>);
    if (kClusterSmem > 0) {
        for (const void* kernel : {small16, small8}) {
            if (const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kClusterSmem);
                status != cudaSuccess)
                return status;
        }
    }
    const void* kernels[] = {
        small16,
        small8,
        reinterpret_cast<const void*>(sglang::topk_persistent_cluster_kernel<true, 8>),
        reinterpret_cast<const void*>(sglang::topk_main_kernel<true, 0, kMode>),
        reinterpret_cast<const void*>(sglang::topk_main_kernel<true, 1, kMode>),
        reinterpret_cast<const void*>(sglang::topk_main_kernel<true, 2, kMode>),
        reinterpret_cast<const void*>(sglang::topk_main_kernel<true, 3, kMode>),
        reinterpret_cast<const void*>(sglang::topk_plan_cluster),
    };
    cudaFuncAttributes attr{};
    for (const void* kernel : kernels) {
        if (const auto status = cudaFuncGetAttributes(&attr, kernel); status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

// One row block: SGLang's plan_topk_v2 over the block's lengths (TopKKernel<true>::plan with
// the internal threshold heuristic: a plan only for 34..512 rows), then its topk_v2 launch.
// `scores` is the block's [rows, max_seq_len] logits view with row stride `score_stride`;
// `ids` receives [rows, 1024] raw indices.
extern "C" int ds_pro_c4_npl_topk(const float* scores, int64_t score_stride, const int32_t* live,
                                  int32_t* ids, int32_t* plan, uint32_t rows, uint32_t max_seq_len,
                                  void* stream) {
    using namespace sglang;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (!scores || !live || !ids || !plan || rows < 1 || score_stride % 4 || score_stride < max_seq_len)
        return cudaErrorInvalidValue;
    auto* metadata = reinterpret_cast<PlanItem*>(plan);
    if (rows > kNumPersistentClusters && rows <= kClusterMaxBatch) {
        const auto* seq_lens = reinterpret_cast<const uint32_t*>(live);
        auto batch_size = rows;
        int32_t static_threshold = -1;
        void* args[] = {&seq_lens, &metadata, &batch_size, &static_threshold};
        if (const auto status = cudaLaunchKernel(reinterpret_cast<const void*>(topk_plan_cluster), 1, kBlockSize,
                                                 args, 0, cuda_stream);
            status != cudaSuccess)
            return status;
    }
    const TopKPagedParams params{
        .scores = scores,
        .seq_lens = live,
        .page_table = nullptr,
        .page_indices = ids,
        .raw_indices = nullptr,
        .metadata = metadata,
        .score_stride = score_stride,
        .page_table_stride = 0,
        .topk = DS_C4_NPL_TOPK,
        .page_bits = 6,
        .static_cluster_floor = TopKKernel<true>::get_static_cluster_floor(rows),
        .batch_size = rows,
        .out_stride = DS_C4_NPL_TOPK,
        .token_seq_lens = nullptr,
        .out_offsets = nullptr,
        .pool_bits = 0,
        .out_cols = DS_C4_NPL_TOPK,
    };
    return launch_topk(params, max_seq_len, cuda_stream);
}
