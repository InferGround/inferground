// SPDX-License-Identifier: Apache-2.0
#include "pro_c4_nonpaged_8192.h"
#include <deepseek_v4/topk_v2.cuh>

// TopKKernel<true>::plan skips batches larger than kClusterMaxBatch.
// Its transform chooses level 0 at max_seq_len=2048 and page-table output.
static_assert(DS_C4_NP_QUERIES > sglang::kClusterMaxBatch);
static_assert(DS_C4_NP_KEYS <= sglang::kReg2MaxSeqLen);

namespace {
template <sglang::TopKMode Mode>
int launch_topk(const ig_c4_np_buffers* b, const float* scores, int32_t* logical, void* stream) {
    const sglang::TopKPagedParams params{
        .scores = scores,
        .seq_lens = static_cast<const int32_t*>(b->live.data),
        .page_table = static_cast<const int32_t*>(b->row_table.data),
        .page_indices = static_cast<int32_t*>(b->physical.data),
        .raw_indices = logical,
        .metadata = nullptr,
        .score_stride = DS_C4_NP_KEYS,
        .page_table_stride = DS_C4_NP_TABLE,
        .topk = DS_C4_NP_TOPK,
        .page_bits = 6,
        .static_cluster_floor = 30720,
        .batch_size = DS_C4_NP_QUERIES,
        .out_stride = DS_C4_NP_TOPK,
        .token_seq_lens = nullptr,
        .out_offsets = nullptr,
        .pool_bits = 0,
        .out_cols = DS_C4_NP_TOPK,
    };
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t launch{};
    launch.gridDim = DS_C4_NP_QUERIES;
    launch.blockDim = sglang::kBlockSize;
    launch.stream = static_cast<cudaStream_t>(stream);
    launch.attrs = &pdl;
    launch.numAttrs = 1;
    return cudaLaunchKernelEx(&launch, sglang::topk_main_kernel<true, 0, Mode>, params);
}

// SGLang 297e54fd's combine_topk_swa_indices, specialized for request 0,
// pos=token, gather_start=0, compressed_base=0 and swa_base=2048.
constexpr int kCombineRowsPerBlock = 2;
constexpr int kWarpThreads = 32;

__host__ __device__ constexpr int capped(int value, int limit) {
    return value < limit ? value : limit;
}

__global__ void combine_bf16_indices(const int32_t* logical, int32_t* indices,
                                      int32_t* lengths) {
    const int row = blockIdx.x * kCombineRowsPerBlock + threadIdx.x / kWarpThreads;
    const int lane = threadIdx.x % kWarpThreads;
    const int causal = row + 1;
    const int live_c4 = causal / 4;
    const int topk_len = capped(live_c4, DS_C4_NP_TOPK);
    const int swa_len = capped(causal, DS_C4_NP_SWA_WINDOW);
    const int length = topk_len + swa_len;
    const int swa_first = DS_C4_NP_KEYS + causal - swa_len;

    for (int col = lane; col < DS_C4_NP_BF16_WIDTH; col += kWarpThreads) {
        int index = -1;
        if (col < topk_len) {
            const int id = logical[row * DS_C4_NP_TOPK + col];
            // Keep -1 holes in the scanned prefix. Mask malformed C ABI
            // inputs too, so attention can never read outside the causal KV.
            if (id >= 0 && id < live_c4) index = id;
        } else if (col < length) {
            index = swa_first + col - topk_len;
        }
        indices[row * DS_C4_NP_BF16_WIDTH + col] = index;
    }
    if (lane == 0) lengths[row] = length;
}
}  // namespace

extern "C" int ds_pro_c4_np_topk(const ig_c4_np_buffers* b, const float* scores, void* stream) {
    return launch_topk<sglang::TopKMode::PAGE_TABLE>(b, scores, nullptr, stream);
}

extern "C" int ds_pro_c4_np_topk_dual(const ig_c4_np_buffers* b, const float* scores,
                                      int32_t* logical, void* stream) {
    return launch_topk<sglang::TopKMode::DUAL_OUTPUT>(b, scores, logical, stream);
}

extern "C" int ds_pro_c4_np_launch_bf16_indices(const ig_c4_np_span* logical,
                                                const ig_c4_np_span* indices,
                                                const ig_c4_np_span* lengths, void* stream) {
    static_assert(DS_C4_NP_QUERIES % kCombineRowsPerBlock == 0);
    static_assert(DS_C4_NP_BF16_WIDTH % 128 == 0);
    cudaLaunchConfig_t launch{};
    launch.gridDim = DS_C4_NP_QUERIES / kCombineRowsPerBlock;
    launch.blockDim = kCombineRowsPerBlock * kWarpThreads;
    launch.stream = static_cast<cudaStream_t>(stream);
    return cudaLaunchKernelEx(&launch, combine_bf16_indices,
                              static_cast<const int32_t*>(logical->data),
                              static_cast<int32_t*>(indices->data),
                              static_cast<int32_t*>(lengths->data));
}
