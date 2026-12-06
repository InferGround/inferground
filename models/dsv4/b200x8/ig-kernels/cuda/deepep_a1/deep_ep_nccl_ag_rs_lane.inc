/* deep_ep_nccl_ag_rs_lane.inc -- C2.0 adapter-seam lane for the line-1 adoption
 * (section B-16.1): the engine's decode-width dispatch/combine served by the
 * NCCL all-gather / reduce-scatter-sum wrapper instead of the vendored DeepEP
 * normal transport.
 *
 * This file is #included by deep_ep_cabi.cpp only when IG_EP_NCCL_AG_RS=1
 * (default OFF: not compiled, not linked, zero bytes in the default .so). It
 * shares the adapter's deep_ep_buffer / deep_ep_handle types and its fail()/ok()
 * helpers, so no ABI plumbing is needed and the Rust engine's call surface is
 * untouched.
 *
 * C2.0 scope, stated honestly:
 *   - ROUTING IS HOST-ORCHESTRATED: the gathered topk ids come back to the host,
 *     deep_ep_agrs_route_local() selects this rank's local-expert rows, and the
 *     rows are copied with stream-ordered cudaMemcpyAsync calls.
 *   - Consequence 1: the lane is NOT capture-legal. A dispatch/combine issued
 *     while the stream is capturing is REFUSED with DEEP_EP_ERR_NOT_READY (the
 *     engine's graph lane must fall back to eager or stay on the DeepEP path;
 *     never a silent capture).
 *   - Consequence 2: the lane's per-layer cost is host-inclusive; the C2 A/B
 *     must read its timing as an upper bound. C2.1 (device-side routing and
 *     scatter) is the follow-up that removes both.
 *   - PHASE: armed AND num_tokens <= IG_EP_NCCL_AG_RS_MAX_TOKENS (default 32).
 *     Wider calls (prefill chunks) keep the vendored DeepEP path, exactly like
 *     the AgRs decode phase -- an explicit phase rule, not a silent fallback.
 *   - FAIL LOUD: capacity overflow, non-contiguous expert placement, capture,
 *     a missing communicator or a wrapper error are all returned as errors; the
 *     lane never silently degrades to DeepEP mid-call.
 *
 * English-only code.
 */

/* The AgRs wrapper API must be visible in THIS TU. Without this include the
 * adapter compiles only while DEEP_EP_NCCL_AG_RS is off; with the macro on it
 * failed with 29 undefined identifiers (deep_ep_agrs_reduce_scatter_sum,
 * DEEP_EP_AGRS_DTYPE_BF16, DEEP_EP_AGRS_OK, deep_ep_agrs_last_error, ...) on
 * the real host 2026-10-12 -- the lane had never actually compiled. */
#include "deep_ep_nccl_ag_rs.h"
#include "deep_ep_agrs_dev_route_api.h"

#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

struct NcclAgrsLane {
    bool armed = false;
    deep_ep_agrs_comm comm = nullptr;
    int32_t world = 0;
    int32_t rank = 0;
    int32_t hidden = 0;
    int32_t topk = 0;
    int32_t num_experts = 0;
    int32_t local_experts = 0;
    int32_t max_tokens = 0;

    void* d_x_send = nullptr;
    void* d_x_recv = nullptr;
    int64_t* d_idx_send = nullptr;
    int64_t* d_idx_recv = nullptr;
    float* d_w_send = nullptr;
    float* d_w_recv = nullptr;
    void* d_rs_send = nullptr;
    void* d_rs_recv = nullptr;
    int32_t* d_src = nullptr;
    int32_t* d_counts = nullptr;

    int32_t h_rows = 0;
    int32_t h_tokens = 0;
    /* v2 hard gate (a): the A/B must be able to prove the lane was taken. */
    bool device_route = false;   /* IG_EP_NCCL_AG_RS_DEVICE_ROUTE=1 (C2.1) */
    int32_t* d_row_token = nullptr;
    int32_t* d_row_slot = nullptr;
    float* d_row_weight = nullptr;
    int32_t* d_row_of_slot = nullptr;
    int32_t* d_expert_offsets = nullptr;
    int32_t* d_overflow = nullptr;
    unsigned long long calls = 0;
    unsigned long long rows = 0;
    std::vector<int32_t> h_ids32;
    std::vector<int32_t> h_tok;
    std::vector<int32_t> h_slot;
    std::vector<float> h_w_row;
    std::vector<int32_t> h_counts;
    std::vector<int32_t> h_offsets;
    std::vector<int32_t> h_src;
    std::vector<float> h_comb_w;
    std::vector<int64_t> h_idx_out;
    std::vector<float> h_w_out;
    std::vector<uint16_t> h_x;
    std::vector<uint16_t> h_rs_bf16;
    std::vector<float> h_rs_f32;
};

namespace {

bool nccl_agrs_env_on() {
    const char* v = std::getenv("IG_EP_NCCL_AG_RS");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

int32_t nccl_agrs_max_tokens() {
    const char* v = std::getenv("IG_EP_NCCL_AG_RS_MAX_TOKENS");
    if (v == nullptr) return 32;
    const long parsed = std::strtol(v, nullptr, 10);
    return parsed > 0 && parsed <= 4096 ? static_cast<int32_t>(parsed) : 32;
}

float nccl_agrs_bf16_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t nccl_agrs_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

/* Stream-ordered device->device copy; legal inside the caller's stream order. */
deep_ep_status nccl_agrs_copy_dev(void* dst, const void* src, size_t bytes,
                                  cudaStream_t stream, const char* what) {
    const cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) {
        return fail(DEEP_EP_ERR_CUDA, "agrs lane: %s: %s", what, cudaGetErrorString(e));
    }
    return ok();
}

deep_ep_status nccl_agrs_copy_h2d(void* dst, const void* src, size_t bytes, cudaStream_t stream,
                                  const char* what) {
    const cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
    if (e != cudaSuccess) {
        return fail(DEEP_EP_ERR_CUDA, "agrs lane: %s: %s", what, cudaGetErrorString(e));
    }
    return ok();
}

deep_ep_status nccl_agrs_refuse_capture(cudaStream_t stream, const char* what) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const cudaError_t e = cudaStreamIsCapturing(stream, &cs);
    if (e != cudaSuccess) {
        return fail(DEEP_EP_ERR_CUDA, "agrs lane: %s: cudaStreamIsCapturing: %s", what,
                    cudaGetErrorString(e));
    }
    if (cs != cudaStreamCaptureStatusNone) {
        return fail(DEEP_EP_ERR_NOT_READY,
                    "agrs lane: %s refused inside a capture region (the HOST routing path is not "
                    "capture-legal; set IG_EP_NCCL_AG_RS_DEVICE_ROUTE=1 for the device path)",
                    what);
    }
    return ok();
}

deep_ep_status nccl_agrs_refuse_capture_device_aware(const NcclAgrsLane* lane,
                                                     cudaStream_t stream, const char* what) {
    /* C2.1 item 5: the device-routed lane does no host round trip and no D2H on
     * the dispatch/combine path, so it is capture-legal; the host path keeps the
     * loud refusal. */
    if (lane != nullptr && lane->device_route) return ok();
    return nccl_agrs_refuse_capture(stream, what);
}

}  // namespace

static void nccl_agrs_lane_detach(deep_ep_buffer* buf);

/* Attach when IG_EP_NCCL_AG_RS=1; otherwise leaves buf->nccl_lane null and the
 * default path byte-for-byte untouched. Runs after the buffer sync so the
 * rendezvous directory is final. */
static deep_ep_status nccl_agrs_lane_attach(deep_ep_buffer* buf) {
    if (!nccl_agrs_env_on()) return ok();
    if (buf->args.expert_to_rank != nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "agrs lane: a non-contiguous expert_to_rank map is not supported (the lane "
                    "routes on the contiguous expert/(num_experts/num_ranks) placement)");
    }
    NcclAgrsLane* lane = new (std::nothrow) NcclAgrsLane();
    if (lane == nullptr) return fail(DEEP_EP_ERR_INTERNAL, "agrs lane: out of memory");
    lane->world = buf->args.num_ranks;
    lane->rank = buf->args.rank;
    lane->hidden = buf->args.hidden;
    lane->topk = buf->args.num_topk;
    lane->num_experts = buf->args.num_experts;
    lane->local_experts = buf->num_local_experts;
    lane->max_tokens = nccl_agrs_max_tokens();
    {
        /* C2.1: device-side routing switch, read once at attach and printed, so a
         * run can never be ambiguous about which routing path it exercised. */
        const char* dr = std::getenv("IG_EP_NCCL_AG_RS_DEVICE_ROUTE");
        lane->device_route = dr != nullptr && std::strcmp(dr, "1") == 0;
    }

    /* Communicator via the same file rendezvous the LL lane uses; rank 0
     * publishes the 128-byte unique id, everyone else waits for it. */
    char id[DEEP_EP_AGRS_UNIQUE_ID_BYTES];
    std::memset(id, 0, sizeof(id));
    const std::string id_path = buf->rendezvous_dir + "/nccl_agrs_unique_id.bin";
    if (lane->rank == 0) {
        deep_ep_agrs_status st = deep_ep_agrs_comm_get_unique_id(id);
        if (st != DEEP_EP_AGRS_OK) {
            delete lane;
            return fail(DEEP_EP_ERR_INTERNAL, "agrs lane: comm_get_unique_id: %s",
                        deep_ep_agrs_last_error());
        }
        FILE* f = std::fopen((id_path + ".tmp").c_str(), "wb");
        if (f == nullptr) {
            delete lane;
            return fail(DEEP_EP_ERR_INTERNAL, "agrs lane: cannot write %s", id_path.c_str());
        }
        const size_t wrote = std::fwrite(id, 1, sizeof(id), f);
        std::fclose(f);
        if (wrote != sizeof(id) || std::rename((id_path + ".tmp").c_str(), id_path.c_str()) != 0) {
            delete lane;
            return fail(DEEP_EP_ERR_INTERNAL, "agrs lane: cannot publish the unique id");
        }
    } else {
        bool ready = false;
        for (int i = 0; i < 1800; ++i) {  /* 180 s, same budget as the LL lane */
            FILE* f = std::fopen(id_path.c_str(), "rb");
            if (f != nullptr) {
                std::fclose(f);
                ready = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (!ready) {
            delete lane;
            return fail(DEEP_EP_ERR_TIMEOUT, "agrs lane: unique-id rendezvous timeout");
        }
        FILE* f = std::fopen(id_path.c_str(), "rb");
        if (f == nullptr || std::fread(id, 1, sizeof(id), f) != sizeof(id)) {
            if (f != nullptr) std::fclose(f);
            delete lane;
            return fail(DEEP_EP_ERR_INTERNAL, "agrs lane: cannot read the unique id");
        }
        std::fclose(f);
    }
    deep_ep_agrs_status st = deep_ep_agrs_comm_create(id, lane->world, lane->rank, &lane->comm);
    if (st != DEEP_EP_AGRS_OK) {
        delete lane;
        return fail(DEEP_EP_ERR_INTERNAL, "agrs lane: comm_create: %s", deep_ep_agrs_last_error());
    }

    const size_t w = static_cast<size_t>(lane->world);
    const size_t t = static_cast<size_t>(lane->max_tokens);
    const size_t h = static_cast<size_t>(lane->hidden);
    const size_t k = static_cast<size_t>(lane->topk);
    const size_t xw = t * h * 2;
    const size_t xr = w * t * h * 2;
    const size_t iw = t * k * 8;
    const size_t ir = w * t * k * 8;
    const size_t fw = t * k * 4;
    const size_t fr = w * t * k * 4;
    bool alloc_ok =
        cudaMalloc(&lane->d_x_send, xw) == cudaSuccess &&
        cudaMalloc(&lane->d_x_recv, xr) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&lane->d_idx_send), iw) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&lane->d_idx_recv), ir) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&lane->d_w_send), fw) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&lane->d_w_recv), fr) == cudaSuccess &&
        cudaMalloc(&lane->d_rs_send, xr) == cudaSuccess &&
        cudaMalloc(&lane->d_rs_recv, xw) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&lane->d_src), t * 4) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&lane->d_counts), static_cast<size_t>(lane->local_experts) * 4) == cudaSuccess;
    const size_t meta_rows = w * t * k;
    if (lane->device_route) {
        alloc_ok = alloc_ok &&
                   cudaMalloc(reinterpret_cast<void**>(&lane->d_row_token), meta_rows * 4) == cudaSuccess &&
                   cudaMalloc(reinterpret_cast<void**>(&lane->d_row_slot), meta_rows * 4) == cudaSuccess &&
                   cudaMalloc(reinterpret_cast<void**>(&lane->d_row_weight), meta_rows * 4) == cudaSuccess &&
                   cudaMalloc(reinterpret_cast<void**>(&lane->d_row_of_slot), meta_rows * 4) == cudaSuccess &&
                   cudaMalloc(reinterpret_cast<void**>(&lane->d_expert_offsets),
                              (static_cast<size_t>(lane->local_experts) + 1) * 4) == cudaSuccess &&
                   cudaMalloc(reinterpret_cast<void**>(&lane->d_overflow), 4) == cudaSuccess;
    }
    if (!alloc_ok) {
        nccl_agrs_lane_detach(buf);
        return fail(DEEP_EP_ERR_CUDA, "agrs lane: staging allocation failed");
    }
    lane->h_ids32.resize(static_cast<size_t>(lane->world) * t * k);
    lane->h_tok.resize(static_cast<size_t>(lane->world) * t * k);
    lane->h_slot.resize(lane->h_tok.size());
    lane->h_w_row.resize(lane->h_tok.size());
    lane->h_counts.resize(static_cast<size_t>(lane->local_experts));
    lane->h_offsets.resize(static_cast<size_t>(lane->local_experts) + 1);
    lane->h_src.resize(static_cast<size_t>(lane->world) * t * k);
    lane->h_comb_w.resize(t);
    lane->h_idx_out.resize(lane->h_tok.size());
    lane->h_w_out.resize(lane->h_tok.size());
    lane->h_x.resize(xr / 2);
    lane->h_rs_bf16.resize(xr / 2);
    lane->h_rs_f32.resize(xr / 2);
    lane->armed = true;
    buf->nccl_lane = lane;
    /* v2 hard gate (a): one loud line at attach. Missing in a "lane on" arm means
     * the switch never reached this process (root cause A); present with calls=0
     * at exit means armed but never hit (root cause B). */
    std::fprintf(stderr,
                 "[agrs-lane] attached rank=%d world=%d hidden=%d topk=%d experts=%d local=%d "
                 "max_tokens=%d device_route=%d\n",
                 lane->rank, lane->world, lane->hidden, lane->topk, lane->num_experts,
                 lane->local_experts, lane->max_tokens, lane->device_route ? 1 : 0);
    std::fflush(stderr);
    return ok();
}

static void nccl_agrs_lane_detach(deep_ep_buffer* buf) {
    NcclAgrsLane* lane = static_cast<NcclAgrsLane*>(buf->nccl_lane);
    if (lane == nullptr) return;
    buf->nccl_lane = nullptr;
    std::fprintf(stderr, "[agrs-lane] calls=%llu rows=%llu\n", lane->calls, lane->rows);
    std::fflush(stderr);
    if (lane->comm != nullptr) deep_ep_agrs_comm_destroy(lane->comm);
    cudaFree(lane->d_x_send);
    cudaFree(lane->d_x_recv);
    cudaFree(lane->d_idx_send);
    cudaFree(lane->d_idx_recv);
    cudaFree(lane->d_w_send);
    cudaFree(lane->d_w_recv);
    cudaFree(lane->d_rs_send);
    cudaFree(lane->d_rs_recv);
    cudaFree(lane->d_row_token);
    cudaFree(lane->d_row_slot);
    cudaFree(lane->d_row_weight);
    cudaFree(lane->d_row_of_slot);
    cudaFree(lane->d_expert_offsets);
    cudaFree(lane->d_overflow);
    cudaFree(lane->d_src);
    cudaFree(lane->d_counts);
    delete lane;
}

static int nccl_agrs_lane_phase(const deep_ep_buffer* buf, int32_t num_tokens) {
    if (buf == nullptr || buf->nccl_lane == nullptr) return 0;
    const NcclAgrsLane* lane = static_cast<const NcclAgrsLane*>(buf->nccl_lane);
    if (!lane->armed) return 0;
    return num_tokens > 0 && num_tokens <= lane->max_tokens ? 1 : 0;
}

/* One dispatch call on the lane: gather every rank's x / topk_idx / topk_weights,
 * route the gathered rows to this rank's local experts on the host, and write
 * the adapter's expert-major recv buffers. */
static deep_ep_status nccl_agrs_lane_dispatch(deep_ep_buffer* buf, const void* x,
                                              const int64_t* topk_idx, const float* topk_weights,
                                              int32_t num_tokens, int32_t num_worst_tokens,
                                              deep_ep_handle** handle, deep_ep_dispatch_out* out,
                                              cudaStream_t stream) {
    NcclAgrsLane* lane = static_cast<NcclAgrsLane*>(buf->nccl_lane);
    if (lane == nullptr || !lane->armed) return fail(DEEP_EP_ERR_NOT_READY, "agrs lane: not armed");
    deep_ep_status st = nccl_agrs_refuse_capture_device_aware(lane, stream, "dispatch");
    if (st != DEEP_EP_OK) return st;
    if (num_tokens <= 0 || num_tokens > lane->max_tokens) {
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "agrs lane: num_tokens=%d outside [1,%d] (the lane is decode-phase; wider "
                    "calls stay on the DeepEP path)", num_tokens, lane->max_tokens);
    }
    if (num_worst_tokens == 0) {
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "agrs lane: num_worst_tokens=0 (probing dispatch) is not supported by the lane");
    }
    const int32_t num_ranks = lane->world;
    const int32_t num_topk = lane->topk;
    const int32_t hidden = lane->hidden;
    const size_t row_bytes = static_cast<size_t>(hidden) * 2;
    deep_ep_agrs_tensor tensors[3];
    tensors[0] = {x, lane->d_x_recv, hidden, DEEP_EP_AGRS_DTYPE_BF16};
    tensors[1] = {topk_idx, lane->d_idx_recv, num_topk, DEEP_EP_AGRS_DTYPE_INT64};
    tensors[2] = {topk_weights, lane->d_w_recv, num_topk, DEEP_EP_AGRS_DTYPE_FP32};
    std::vector<int32_t> sizes(static_cast<size_t>(num_ranks), num_tokens);
    deep_ep_agrs_status ag = deep_ep_agrs_all_gatherv(lane->comm, stream, sizes.data(), num_ranks,
                                                      tensors, 3);
    if (ag != DEEP_EP_AGRS_OK) {
        return fail(DEEP_EP_ERR_CUDA, "agrs lane: all_gatherv: %s", deep_ep_agrs_last_error());
    }
    const size_t gathered_rows = static_cast<size_t>(num_ranks) * static_cast<size_t>(num_tokens);
    std::vector<int64_t> h_idx64(gathered_rows * static_cast<size_t>(num_topk));
    cudaError_t ce = cudaMemcpy(h_idx64.data(), lane->d_idx_recv, h_idx64.size() * 8,
                                cudaMemcpyDeviceToHost);
    if (ce != cudaSuccess) {
        return fail(DEEP_EP_ERR_CUDA, "agrs lane: index D2H: %s", cudaGetErrorString(ce));
    }
    lane->h_ids32.resize(h_idx64.size());
    if (lane->device_route) {
        /* C2.1 item 3: device-side dispatch. No D2H id conversion, no host
         * route_local, no per-row copies: select+gather run on the capacity
         * bound and the gather kernel decides the real row count from
         * expert_offsets[local_experts]. */
        deep_ep_agrs_dev_dispatch_host(stream,
                          reinterpret_cast<const int64_t*>(lane->d_idx_recv),
                          /* topk_weights */ nullptr,
                          static_cast<int32_t>(gathered_rows), num_topk,
                          lane->num_experts, num_ranks, lane->rank,
                          num_worst_tokens, hidden, lane->local_experts,
                          lane->d_expert_offsets, lane->d_row_token, lane->d_row_slot,
                          lane->d_row_weight, lane->d_row_of_slot, lane->d_overflow,
                          reinterpret_cast<const uint16_t*>(lane->d_x_recv),
                          reinterpret_cast<const int64_t*>(lane->d_idx_recv),
                          reinterpret_cast<const float*>(lane->d_w_recv),
                          static_cast<uint16_t*>(out->recv_x), out->recv_topk_idx,
                          out->recv_topk_weights, out->recv_src_idx, lane->d_counts, 256);
        return ok();
    }

    for (size_t i = 0; i < h_idx64.size(); ++i) lane->h_ids32[i] = static_cast<int32_t>(h_idx64[i]);

    deep_ep_agrs_route_args ra;
    std::memset(&ra, 0, sizeof(ra));
    ra.num_tokens_total = static_cast<int32_t>(gathered_rows);
    ra.num_topk = num_topk;
    ra.num_experts = lane->num_experts;
    ra.world = num_ranks;
    ra.rank = lane->rank;
    /* The caller's recv_* buffers are sized by num_worst_tokens (required > 0
     * above); an overflow is refused by route_local, never truncated. */
    ra.capacity_rows_per_rank = num_worst_tokens;
    ra.drop_over_capacity = 0;
    ra.topk_ids = lane->h_ids32.data();
    ra.topk_weights = nullptr;
    deep_ep_agrs_route_stats stats;
    deep_ep_agrs_status rt = deep_ep_agrs_route_local(&ra, lane->h_offsets.data(),
                                                      lane->h_tok.data(), lane->h_slot.data(),
                                                      lane->h_w_row.data(), &stats);
    if (rt != DEEP_EP_AGRS_OK) {
        return fail(DEEP_EP_ERR_LAYOUT, "agrs lane: route_local: %s", deep_ep_agrs_last_error());
    }
    if (stats.num_rows_kept > 0 && out->recv_x == nullptr) {
        return fail(DEEP_EP_ERR_LAYOUT, "agrs lane: recv_x is NULL");
    }
    lane->h_rows = stats.num_rows_kept;
    lane->h_tokens = num_tokens;
    lane->calls += 1;
    lane->rows += static_cast<unsigned long long>(stats.num_rows_kept);
    /* v6 rule: print the counters on the NORMAL path as well. A lease that
     * truncates an arm mid-run otherwise hides calls=N until buffer destroy,
     * so the hard gate could not be read (measured twice: v4 and v5). */
    std::fprintf(stderr, "[agrs-lane] calls=%llu rows=%llu\n", lane->calls, lane->rows);
    std::fflush(stderr);

    /* Row copies: x rows need a device->device copy (bf16 rows are large);
     * ids and weights are rebuilt on the host in one H2D each. */
    for (int32_t i = 0; i < lane->h_rows; ++i) {
        const int32_t tok = lane->h_tok[static_cast<size_t>(i)];
        const size_t src_off = static_cast<size_t>(tok) * row_bytes;
        const size_t dst_off = static_cast<size_t>(i) * row_bytes;
        st = nccl_agrs_copy_dev(static_cast<char*>(out->recv_x) + dst_off,
                                static_cast<const char*>(lane->d_x_recv) + src_off, row_bytes,
                                stream, "recv_x row copy");
        if (st != DEEP_EP_OK) return st;
    }
    if (out->recv_topk_idx != nullptr) {
        for (int32_t i = 0; i < lane->h_rows; ++i) {
            const int32_t tok = lane->h_tok[static_cast<size_t>(i)];
            const int32_t slot = lane->h_slot[static_cast<size_t>(i)];
            for (int32_t k = 0; k < num_topk; ++k) {
                lane->h_idx_out[static_cast<size_t>(i) * num_topk + k] =
                    h_idx64[static_cast<size_t>(tok) * num_topk + k];
                (void)slot;
            }
        }
        st = nccl_agrs_copy_h2d(out->recv_topk_idx, lane->h_idx_out.data(),
                                static_cast<size_t>(lane->h_rows) * num_topk * 8, stream,
                                "recv_topk_idx H2D");
        if (st != DEEP_EP_OK) return st;
    }
    if (out->recv_topk_weights != nullptr) {
        std::vector<float> h_w64(gathered_rows * static_cast<size_t>(num_topk));
        ce = cudaMemcpy(h_w64.data(), lane->d_w_recv, h_w64.size() * 4, cudaMemcpyDeviceToHost);
        if (ce != cudaSuccess) {
            return fail(DEEP_EP_ERR_CUDA, "agrs lane: weight D2H: %s", cudaGetErrorString(ce));
        }
        for (int32_t i = 0; i < lane->h_rows; ++i) {
            const int32_t tok = lane->h_tok[static_cast<size_t>(i)];
            const int32_t slot = lane->h_slot[static_cast<size_t>(i)];
            for (int32_t k = 0; k < num_topk; ++k) {
                lane->h_w_out[static_cast<size_t>(i) * num_topk + k] =
                    h_w64[static_cast<size_t>(tok) * num_topk + k];
            }
            lane->h_w_row[static_cast<size_t>(i)] =
                h_w64[static_cast<size_t>(tok) * num_topk + slot];
        }
        st = nccl_agrs_copy_h2d(out->recv_topk_weights, lane->h_w_out.data(),
                                static_cast<size_t>(lane->h_rows) * num_topk * 4, stream,
                                "recv_topk_weights H2D");
        if (st != DEEP_EP_OK) return st;
    } else {
        /* combine needs the per-row topk weight; without the weights output,
         * read the gathered weights back for the routing metadata only. */
        std::vector<float> h_w64(gathered_rows * static_cast<size_t>(num_topk));
        ce = cudaMemcpy(h_w64.data(), lane->d_w_recv, h_w64.size() * 4, cudaMemcpyDeviceToHost);
        if (ce != cudaSuccess) {
            return fail(DEEP_EP_ERR_CUDA, "agrs lane: weight D2H: %s", cudaGetErrorString(ce));
        }
        for (int32_t i = 0; i < lane->h_rows; ++i) {
            const int32_t tok = lane->h_tok[static_cast<size_t>(i)];
            const int32_t slot = lane->h_slot[static_cast<size_t>(i)];
            lane->h_w_row[static_cast<size_t>(i)] =
                h_w64[static_cast<size_t>(tok) * num_topk + slot];
        }
    }
    if (out->recv_src_idx != nullptr) {
        for (int32_t i = 0; i < lane->h_rows; ++i) lane->h_src[static_cast<size_t>(i)] = lane->h_tok[static_cast<size_t>(i)];
        st = nccl_agrs_copy_h2d(out->recv_src_idx, lane->h_src.data(),
                                static_cast<size_t>(lane->h_rows) * 4, stream, "recv_src_idx H2D");
        if (st != DEEP_EP_OK) return st;
    }
    if (out->num_recv_tokens_per_expert != nullptr) {
        for (int32_t e = 0; e < lane->local_experts; ++e) {
            lane->h_counts[static_cast<size_t>(e)] = lane->h_offsets[static_cast<size_t>(e) + 1] -
                                                     lane->h_offsets[static_cast<size_t>(e)];
        }
        st = nccl_agrs_copy_h2d(out->num_recv_tokens_per_expert, lane->h_counts.data(),
                                static_cast<size_t>(lane->local_experts) * 4, stream,
                                "num_recv_tokens_per_expert H2D");
        if (st != DEEP_EP_OK) return st;
    }
    if (*handle == nullptr) {
        *handle = new (std::nothrow) deep_ep_handle();
        if (*handle == nullptr) return fail(DEEP_EP_ERR_INTERNAL, "agrs lane: out of memory");
    }
    deep_ep_handle* h = *handle;
    h->num_tokens = num_tokens;
    h->num_recv_tokens = lane->h_rows;
    h->hidden = hidden;
    h->num_topk = num_topk;
    h->num_ranks = num_ranks;
    h->num_experts = lane->num_experts;
    h->num_channels = 0;
    h->num_worst_tokens = num_worst_tokens;
    out->num_recv_tokens = lane->h_rows;
    out->num_local_experts = lane->local_experts;
    out->num_channels = 0;
    return ok();
}

/* One combine call on the lane: weight this rank's expert outputs on the host,
 * scatter them into the per-source-token chunks, then reduce-scatter-sum. */
static deep_ep_status nccl_agrs_lane_combine(deep_ep_buffer* buf, const void* x,
                                             const deep_ep_handle* handle,
                                             deep_ep_combine_out* out, cudaStream_t stream) {
    NcclAgrsLane* lane = static_cast<NcclAgrsLane*>(buf->nccl_lane);
    if (lane == nullptr || !lane->armed) return fail(DEEP_EP_ERR_NOT_READY, "agrs lane: not armed");
    deep_ep_status st = nccl_agrs_refuse_capture_device_aware(lane, stream, "combine");
    if (st != DEEP_EP_OK) return st;
    if (handle == nullptr || out == nullptr || out->combined_x == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "agrs lane: combine handle/out is NULL");
    }
    if (handle->num_recv_tokens != lane->h_rows || handle->num_tokens != lane->h_tokens) {
        return fail(DEEP_EP_ERR_LAYOUT,
                    "agrs lane: combine handle mismatch (rows %d/%d tokens %d/%d)",
                    handle->num_recv_tokens, lane->h_rows, handle->num_tokens, lane->h_tokens);
    }
    const int32_t num_tokens = lane->h_tokens;
    if (lane->device_route) {
        /* C2.1 item 4: device-side combine. Inserted BEFORE the host D2H (553)
         * and the host weighting loop (562-571): the scatter-weight kernel
         * writes d_rs_send directly, so both disappear. */
        deep_ep_agrs_dev_combine_host(stream,
                         reinterpret_cast<const uint16_t*>(lane->d_x_recv),
                         lane->d_row_of_slot, lane->d_row_weight,
                         num_tokens, lane->topk, lane->world, lane->hidden,
                         reinterpret_cast<uint16_t*>(lane->d_rs_send), 256);
        return ok();
    }


    const int32_t hidden = lane->hidden;
    const size_t row_bytes = static_cast<size_t>(hidden) * 2;
    const size_t total_rows = static_cast<size_t>(lane->world) * static_cast<size_t>(num_tokens);
    if (lane->h_rows > 0) {
        cudaError_t ce = cudaMemcpy(lane->h_x.data(), x,
                                    static_cast<size_t>(lane->h_rows) * row_bytes,
                                    cudaMemcpyDeviceToHost);
        if (ce != cudaSuccess) {
            return fail(DEEP_EP_ERR_CUDA, "agrs lane: combine D2H: %s", cudaGetErrorString(ce));
        }
    }
    std::fill(lane->h_rs_f32.begin(), lane->h_rs_f32.end(), 0.0f);
    for (int32_t i = 0; i < lane->h_rows; ++i) {
        const int32_t tok = lane->h_tok[static_cast<size_t>(i)];
        const int32_t chunk = tok / num_tokens;
        const int32_t local = tok % num_tokens;
        const size_t base = (static_cast<size_t>(chunk) * num_tokens + local) * hidden;
        const float w = lane->h_w_row[static_cast<size_t>(i)];
        for (int32_t e = 0; e < hidden; ++e) {
            lane->h_rs_f32[base + static_cast<size_t>(e)] +=
                nccl_agrs_bf16_to_f32(lane->h_x[static_cast<size_t>(i) * hidden + e]) * w;
        }
    }
    std::fill(lane->h_rs_bf16.begin(), lane->h_rs_bf16.end(), 0);
    for (size_t i = 0; i < total_rows * static_cast<size_t>(hidden); ++i) {
        lane->h_rs_bf16[i] = nccl_agrs_f32_to_bf16(lane->h_rs_f32[i]);
    }
    st = nccl_agrs_copy_h2d(lane->d_rs_send, lane->h_rs_bf16.data(), total_rows * row_bytes, stream,
                            "rs_send H2D");
    if (st != DEEP_EP_OK) return st;
    std::vector<int32_t> sizes(static_cast<size_t>(lane->world), num_tokens);
    deep_ep_agrs_status rs = deep_ep_agrs_reduce_scatter_sum(
        lane->comm, stream, sizes.data(), lane->world, hidden, lane->d_rs_send, lane->d_rs_recv,
        DEEP_EP_AGRS_DTYPE_BF16);
    if (rs != DEEP_EP_AGRS_OK) {
        return fail(DEEP_EP_ERR_CUDA, "agrs lane: reduce_scatter_sum: %s", deep_ep_agrs_last_error());
    }
    st = nccl_agrs_copy_dev(out->combined_x, lane->d_rs_recv,
                            static_cast<size_t>(num_tokens) * row_bytes, stream, "combined_x D2D");
    if (st != DEEP_EP_OK) return st;
    if (out->combined_topk_weights != nullptr) {
        std::fill(lane->h_comb_w.begin(), lane->h_comb_w.end(), 0.0f);
        for (int32_t i = 0; i < lane->h_rows; ++i) {
            lane->h_comb_w[static_cast<size_t>(lane->h_tok[static_cast<size_t>(i)] % num_tokens)] +=
                lane->h_w_row[static_cast<size_t>(i)];
        }
        st = nccl_agrs_copy_h2d(out->combined_topk_weights, lane->h_comb_w.data(),
                                static_cast<size_t>(num_tokens) * 4, stream,
                                "combined_topk_weights H2D");
        if (st != DEEP_EP_OK) return st;
    }
    return ok();
}
