// Direct Engram row gather for the DSV41F Rust engine.
//
// DeepEP-V2's engram_fetch issues every row read as an NCCL GIN (GDAKI) RDMA get. On this
// host the GPU-attached NICs are down, so those reads crawl. DeepEP's hybrid symmetric
// memory already maps all eight intra-node storage segments into each process and grants
// the local GPU access (deep_ep/csrc/kernels/comm/symmetric.hpp:201-262), and its SF shards
// are LSA (NVLink) addressable. This kernel reads both directly and writes DeepEP's exact
// receive layouts:
//   rows: recv + (layer * entries_per_token * capacity + entry) * hidden
//   sf  : out_sf + layer * sf_layer_stride + token * sf_token_stride
//                + (slot * packs + p) * sf_hidden_stride
// with entry = token * entries_per_token + slot, owner rank = row / rows_per_rank,
// local row = row % rows_per_rank, storage byte offset = (layer_prefix + local) * hidden,
// SF shard = row / sf_rows_per_shard, SF row = sf_layer_row_offset + row % sf_rows_per_shard
// (deep_ep/include/deep_ep/layout/engram/workspace.cuh:50-73). Negative rows are skipped,
// as DeepEP skips them.
#include <cstdint>
#include <cuda_runtime.h>

namespace {
constexpr int kMaxLayers = 2;
constexpr int kRanks = 8;

struct Params {
    const int* indices;
    int num_tokens;
    int entries_per_token;
    int capacity;
    int hidden;                       // bytes per row, multiple of 16
    int packs;                        // int32 SF packs per row
    const uint8_t* const* storages;   // device array [kRanks]
    const int32_t* const* sf_shards;  // device array [kRanks]
    int64_t rows_per_rank[kMaxLayers];
    int64_t layer_prefix_rows[kMaxLayers];
    int64_t sf_rows_per_shard[kMaxLayers];
    int64_t sf_layer_row_offset[kMaxLayers];
    uint8_t* recv;
    int32_t* out_sf;
    int sf_token_stride, sf_hidden_stride, sf_layer_stride;
    int layers;
    int row_shift;                    // diagnostic negative control only; 0 in production
};

__global__ void __launch_bounds__(256) gather_kernel(const Params p) {
    const int lanes_per_row = p.hidden / 16;
    const int64_t entries = static_cast<int64_t>(p.num_tokens) * p.entries_per_token;
    const int64_t work = static_cast<int64_t>(p.layers) * entries * lanes_per_row;
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < work;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int lane = static_cast<int>(i % lanes_per_row);
        const int64_t flat = i / lanes_per_row;
        const int layer = static_cast<int>(flat / entries);
        const int64_t entry = flat % entries;
        const int raw = __ldg(p.indices + layer * entries + entry);
        if (raw < 0)
            continue;
        const int row = p.row_shift == 0 ? raw
            : static_cast<int>((raw + p.row_shift) % (p.rows_per_rank[layer] * kRanks));
        const int64_t owner = row / p.rows_per_rank[layer];
        const int64_t local = row % p.rows_per_rank[layer];
        const auto* src = reinterpret_cast<const uint4*>(
            p.storages[owner] + (p.layer_prefix_rows[layer] + local) * p.hidden) + lane;
        auto* dst = reinterpret_cast<uint4*>(
            p.recv + (static_cast<int64_t>(layer) * p.entries_per_token * p.capacity + entry) * p.hidden) + lane;
        *dst = *src;
        if (lane == 0) {
            const int64_t shard = row / p.sf_rows_per_shard[layer];
            const int64_t sf_row = p.sf_layer_row_offset[layer] + row % p.sf_rows_per_shard[layer];
            const int32_t* sf_src = p.sf_shards[shard] + sf_row * p.packs;
            const int64_t token = entry / p.entries_per_token;
            const int slot = static_cast<int>(entry % p.entries_per_token);
            int32_t* sf_dst = p.out_sf + static_cast<int64_t>(layer) * p.sf_layer_stride + token * p.sf_token_stride;
            for (int k = 0; k < p.packs; ++k)
                sf_dst[(slot * p.packs + k) * static_cast<int64_t>(p.sf_hidden_stride)] = sf_src[k];
        }
    }
}
}  // namespace

extern "C" int d41f_r11_engram_gather(
    const int* indices, int num_tokens, int entries_per_token, int capacity, int hidden, int packs,
    const void* storages, const void* sf_shards, const int64_t* rows_per_rank, const int64_t* layer_prefix_rows,
    const int64_t* sf_rows_per_shard, const int64_t* sf_layer_row_offset, int layers, void* recv, void* out_sf,
    int sf_token_stride, int sf_hidden_stride, int sf_layer_stride, int num_sms, int row_shift, cudaStream_t stream) {
    if (layers <= 0 || layers > kMaxLayers || hidden % 16 != 0 || num_tokens <= 0)
        return -1;
    Params p{};
    p.indices = indices;
    p.num_tokens = num_tokens;
    p.entries_per_token = entries_per_token;
    p.capacity = capacity;
    p.hidden = hidden;
    p.packs = packs;
    p.storages = static_cast<const uint8_t* const*>(storages);
    p.sf_shards = static_cast<const int32_t* const*>(sf_shards);
    for (int l = 0; l < layers; ++l) {
        p.rows_per_rank[l] = rows_per_rank[l];
        p.layer_prefix_rows[l] = layer_prefix_rows[l];
        p.sf_rows_per_shard[l] = sf_rows_per_shard[l];
        p.sf_layer_row_offset[l] = sf_layer_row_offset[l];
    }
    p.recv = static_cast<uint8_t*>(recv);
    p.out_sf = static_cast<int32_t*>(out_sf);
    p.sf_token_stride = sf_token_stride;
    p.sf_hidden_stride = sf_hidden_stride;
    p.sf_layer_stride = sf_layer_stride;
    p.layers = layers;
    p.row_shift = row_shift;
    const int64_t work = static_cast<int64_t>(layers) * num_tokens * entries_per_token * (hidden / 16);
    const int64_t wanted = (work + 255) / 256;
    const int blocks = static_cast<int>(wanted < num_sms * 8LL ? wanted : num_sms * 8LL);
    gather_kernel<<<blocks, 256, 0, stream>>>(p);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
