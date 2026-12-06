/* deep_ep_ll_cabi.cpp -- InferGround C ABI low-latency (LL) adapter over
 * DeepEP v1.2.1 (A2.11 first step).
 *
 * This is the LL half of our C ABI. It owns an NVSHMEM symmetric RDMA buffer
 * laid out by the upstream LowLatencyLayout, a workspace, and the ping-pong
 * parity, then wraps the upstream host entry points
 * deep_ep::internode_ll::{clean_low_latency_buffer,dispatch,combine}
 * (internode_ll.cu:29/337/920). The upstream file is compiled verbatim by
 * deep_ep_ll_kernels.cu; no upstream source is modified.
 *
 * The host orchestration mirrors upstream csrc/deep_ep.cpp low_latency_* /
 * clean_low_latency_buffer (:1067-1330) without the torch/pybind Buffer type,
 * exactly as the validated P4 probe driver did (a measured run).
 *
 * Default OFF: this TU is only compiled/linked when IG_EP_LL=1. When the
 * switch is unset neither this file nor deep_ep_ll_kernels.cu is built, and the
 * normal non-LL ABI is byte-for-byte unchanged.
 *
 * English-only code.
 */
#include "deep_ep_cabi.h"

#include <nvshmem.h>
#include <nvshmemx.h>

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include "api.cuh"
#include "config.hpp"
#include "configs.cuh"

namespace {

thread_local std::string g_ll_last_error = "ok";

deep_ep_status ll_fail(deep_ep_status status, const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    g_ll_last_error = buf;
    return status;
}

deep_ep_status ll_ok() {
    g_ll_last_error = "ok";
    return DEEP_EP_OK;
}

constexpr int kNumMaxTopk = 11;
constexpr int kLlRendezvousTimeoutSecs = 180;

bool hidden_supported(int32_t hidden) {
    switch (hidden) {
        case 2048:
        case 2560:
        case 4096:
        case 5120:
        case 6144:
        case 7168:
        case 8192:
            return true;
        default:
            return false;
    }
}

bool read_file(const std::string& path, std::vector<uint8_t>* out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n <= 0) {
        std::fclose(f);
        return false;
    }
    out->resize(static_cast<size_t>(n));
    size_t got = std::fread(out->data(), 1, out->size(), f);
    std::fclose(f);
    return got == out->size();
}

bool wait_file(const std::string& path, int timeout_s) {
    for (int i = 0; i < timeout_s * 10; ++i) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (f != nullptr) {
            std::fclose(f);
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

/* Result of the last combine pre-launch guard, exposed for the smoke report. */
struct LlGuardInfo {
    int32_t optin_smem = -1;
    int32_t num_threads = -1;
    int32_t blocks_per_sm = -1;
    int32_t grid = -1;
    int32_t device_sms = -1;
    int32_t rc = -1;
};
LlGuardInfo g_guard_info;

/* Kernel-side helpers implemented in deep_ep_ll_kernels.cu (which includes the
 * upstream internode_ll.cu and therefore owns the template instantiations). */
extern "C" int deep_ep_ll_guard_combine(int hidden, int num_experts, int num_device_sms,
                                        int num_combined_tokens, int* out);
extern "C" int deep_ep_ll_ibgda_diag_launch(int* d_out);

}  // namespace

struct deep_ep_ll_handle {
    int32_t num_tokens = 0;
    int32_t hidden = 0;
    int32_t num_topk = 0;
    int32_t num_local_experts = 0;
    int32_t* src_info = nullptr;
    int64_t* layout_range = nullptr;
};

struct deep_ep_ll_buffer {
    deep_ep_ll_init_args args = {};
    std::string rendezvous_dir;
    void* rdma = nullptr;
    size_t rdma_bytes = 0;
    void* workspace = nullptr;
    deep_ep::LowLatencyLayout* layout = nullptr;
    int num_device_sms = 0;
    int num_local_experts = 0;
    int cur = 0;
    bool nvshmem_ready = false;
};

namespace {

/* Full argument validation. Touches no CUDA/NVSHMEM state so the CPU gate can
 * exercise it on a GPU-free host. */
deep_ep_status validate_init_args(const deep_ep_ll_init_args* args) {
    if (args == nullptr) return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll create: args is NULL");
    if (args->num_ranks < 2) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll create: num_ranks=%d must be >= 2", args->num_ranks);
    }
    if (args->rank < 0 || args->rank >= args->num_ranks) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll create: rank=%d out of [0,%d)", args->rank,
                       args->num_ranks);
    }
    if (args->device_id < 0) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll create: device_id=%d must be >= 0", args->device_id);
    }
    if (args->num_experts <= 0 || args->num_experts % args->num_ranks != 0) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG,
                       "ll create: num_experts=%d must be positive and divisible by num_ranks=%d",
                       args->num_experts, args->num_ranks);
    }
    if (!hidden_supported(args->hidden)) {
        return ll_fail(DEEP_EP_ERR_UNSUPPORTED_HIDDEN,
                       "ll create: hidden=%d not in {2048,2560,4096,5120,6144,7168,8192}",
                       args->hidden);
    }
    if (args->num_max_dispatch_tokens_per_rank < 1) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll create: num_max=%d must be >= 1",
                       args->num_max_dispatch_tokens_per_rank);
    }
    /* Upstream TMA requirement (deep_ep.cpp:1149). */
    if ((args->num_ranks * args->num_max_dispatch_tokens_per_rank) % 4 != 0) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG,
                       "ll create: (num_ranks*num_max)=%d must be a multiple of 4 (TMA)",
                       args->num_ranks * args->num_max_dispatch_tokens_per_rank);
    }
    const int32_t e_local = args->num_experts / args->num_ranks;
    if (args->num_qps_per_rank != 0 && args->num_qps_per_rank != e_local) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG,
                       "ll create: num_qps_per_rank=%d must equal num_experts/num_ranks=%d",
                       args->num_qps_per_rank, e_local);
    }
    if (args->num_rdma_bytes < 0) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll create: num_rdma_bytes=%lld must be >= 0",
                       static_cast<long long>(args->num_rdma_bytes));
    }
    return ll_ok();
}

void destroy_buffer(deep_ep_ll_buffer* buf) {
    if (buf == nullptr) return;
    if (buf->nvshmem_ready) {
        nvshmem_barrier_all();
        if (buf->rdma != nullptr) nvshmem_free(buf->rdma);
        buf->rdma = nullptr;
        buf->nvshmem_ready = false;
    } else if (buf->rdma != nullptr) {
        cudaFree(buf->rdma);
        buf->rdma = nullptr;
    }
    if (buf->workspace != nullptr) {
        cudaFree(buf->workspace);
        buf->workspace = nullptr;
    }
    delete buf->layout;
    buf->layout = nullptr;
    delete buf;
}

}  // namespace

extern "C" {

deep_ep_status deep_ep_ll_rdma_size_hint(int32_t num_max_dispatch_tokens_per_rank, int32_t hidden,
                                         int32_t num_ranks, int32_t num_experts,
                                         int64_t* out_num_rdma_bytes) {
    if (out_num_rdma_bytes == nullptr) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll size hint: out_num_rdma_bytes is NULL");
    }
    *out_num_rdma_bytes = 0;
    if (num_max_dispatch_tokens_per_rank < 1) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll size hint: num_max=%d must be >= 1",
                       num_max_dispatch_tokens_per_rank);
    }
    if (!hidden_supported(hidden)) {
        return ll_fail(DEEP_EP_ERR_UNSUPPORTED_HIDDEN, "ll size hint: hidden=%d unsupported", hidden);
    }
    if (num_ranks < 1 || num_experts <= 0) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll size hint: num_ranks=%d num_experts=%d", num_ranks,
                       num_experts);
    }
    *out_num_rdma_bytes =
        static_cast<int64_t>(deep_ep::get_low_latency_rdma_size_hint(
            num_max_dispatch_tokens_per_rank, hidden, num_ranks, num_experts));
    return ll_ok();
}

deep_ep_status deep_ep_ll_buffer_create(const deep_ep_ll_init_args* args, const char* rendezvous_dir,
                                        deep_ep_ll_buffer** out) {
    if (out == nullptr) return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll create: out is NULL");
    *out = nullptr;
    deep_ep_status st = validate_init_args(args);
    if (st != DEEP_EP_OK) return st;
    if (rendezvous_dir == nullptr || rendezvous_dir[0] == '\0') {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll create: rendezvous_dir is NULL or empty");
    }

    const int32_t e_local = args->num_experts / args->num_ranks;
    const int32_t num_qps = args->num_qps_per_rank == 0 ? e_local : args->num_qps_per_rank;

    cudaError_t ce = cudaSetDevice(args->device_id);
    if (ce != cudaSuccess) {
        return ll_fail(DEEP_EP_ERR_CUDA, "ll create: cudaSetDevice(%d): %s", args->device_id,
                       cudaGetErrorString(ce));
    }

    /* NVSHMEM low-latency bootstrap environment (upstream buffer.py:96-121).
     * Explicit values already present in the environment win. */
    char qps[32];
    std::snprintf(qps, sizeof(qps), "%d", num_qps);
    setenv("NVSHMEM_IB_ENABLE_IBGDA", "1", 0);
    setenv("NVSHMEM_IBGDA_NUM_RC_PER_PE", qps, 0);
    setenv("NVSHMEM_DISABLE_P2P", args->allow_nvlink_for_low_latency_mode ? "0" : "1", 0);
    setenv("NVSHMEM_QP_DEPTH", "1024", 0);
    setenv("NVSHMEM_MAX_TEAMS", "7", 0);
    setenv("NVSHMEM_DISABLE_NVLS", "1", 0);
    setenv("NVSHMEM_CUMEM_GRANULARITY", "536870912", 0);
    setenv("NVSHMEM_DISABLE_MNNVL", "1", 0);

    std::string uid_path = std::string(rendezvous_dir) + "/ll_uid.bin";
    std::string uid_tmp = std::string(rendezvous_dir) + "/ll_uid.tmp";
    std::vector<uint8_t> root;
    if (args->rank == 0) {
        nvshmemx_uniqueid_t id;
        nvshmemx_get_uniqueid(&id);
        root.resize(sizeof(id));
        std::memcpy(root.data(), &id, sizeof(id));
        FILE* f = std::fopen(uid_tmp.c_str(), "wb");
        if (f == nullptr) {
            return ll_fail(DEEP_EP_ERR_CUDA, "ll create: cannot write %s", uid_tmp.c_str());
        }
        size_t wrote = std::fwrite(root.data(), 1, root.size(), f);
        std::fclose(f);
        if (wrote != root.size() || std::rename(uid_tmp.c_str(), uid_path.c_str()) != 0) {
            return ll_fail(DEEP_EP_ERR_CUDA, "ll create: cannot publish %s", uid_path.c_str());
        }
    } else {
        if (!wait_file(uid_path, kLlRendezvousTimeoutSecs)) {
            return ll_fail(DEEP_EP_ERR_TIMEOUT, "ll create: timed out waiting for %s", uid_path.c_str());
        }
        if (!read_file(uid_path, &root)) {
            return ll_fail(DEEP_EP_ERR_CUDA, "ll create: cannot read %s", uid_path.c_str());
        }
    }
    if (root.size() != sizeof(nvshmemx_uniqueid_t)) {
        return ll_fail(DEEP_EP_ERR_CUDA, "ll create: unique id size mismatch (%zu)", root.size());
    }
    nvshmemx_uniqueid_t rid;
    std::memcpy(&rid, root.data(), sizeof(rid));
    nvshmemx_init_attr_t attr;
    nvshmemx_set_attr_uniqueid_args(args->rank, args->num_ranks, &rid, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);
    nvshmem_barrier_all();
    if (nvshmem_my_pe() != args->rank) {
        nvshmem_finalize();
        return ll_fail(DEEP_EP_ERR_CUDA, "ll create: nvshmem_my_pe()=%d != rank=%d", nvshmem_my_pe(),
                       args->rank);
    }

    deep_ep_ll_buffer* buf = new (std::nothrow) deep_ep_ll_buffer();
    if (buf == nullptr) {
        nvshmem_finalize();
        return ll_fail(DEEP_EP_ERR_INTERNAL, "ll create: out of host memory");
    }
    buf->args = *args;
    buf->rendezvous_dir = rendezvous_dir;
    buf->num_local_experts = e_local;
    buf->nvshmem_ready = true;

    if (args->num_device_sms > 0) {
        buf->num_device_sms = args->num_device_sms;
    } else {
        cudaDeviceProp prop{};
        ce = cudaGetDeviceProperties(&prop, args->device_id);
        if (ce != cudaSuccess) {
            deep_ep_ll_buffer_destroy(buf);
            return ll_fail(DEEP_EP_ERR_CUDA, "ll create: cudaGetDeviceProperties: %s",
                           cudaGetErrorString(ce));
        }
        buf->num_device_sms = prop.multiProcessorCount;
    }

    int64_t rdma_bytes = args->num_rdma_bytes;
    if (rdma_bytes == 0) {
        rdma_bytes = static_cast<int64_t>(deep_ep::get_low_latency_rdma_size_hint(
            args->num_max_dispatch_tokens_per_rank, args->hidden, args->num_ranks, args->num_experts));
    }
    buf->rdma_bytes = static_cast<size_t>(rdma_bytes);
    buf->rdma = nvshmem_align(NUM_BUFFER_ALIGNMENT_BYTES, buf->rdma_bytes);
    if (buf->rdma == nullptr) {
        deep_ep_ll_buffer_destroy(buf);
        return ll_fail(DEEP_EP_ERR_CUDA, "ll create: nvshmem_align(%zu) failed", buf->rdma_bytes);
    }
    ce = cudaMemset(buf->rdma, 0, buf->rdma_bytes);
    if (ce != cudaSuccess) {
        deep_ep_ll_buffer_destroy(buf);
        return ll_fail(DEEP_EP_ERR_CUDA, "ll create: cudaMemset(rdma): %s", cudaGetErrorString(ce));
    }

    ce = cudaMalloc(&buf->workspace, NUM_WORKSPACE_BYTES);
    if (ce != cudaSuccess) {
        deep_ep_ll_buffer_destroy(buf);
        return ll_fail(DEEP_EP_ERR_CUDA, "ll create: cudaMalloc(workspace): %s", cudaGetErrorString(ce));
    }
    ce = cudaMemset(buf->workspace, 0, NUM_WORKSPACE_BYTES);
    if (ce != cudaSuccess) {
        deep_ep_ll_buffer_destroy(buf);
        return ll_fail(DEEP_EP_ERR_CUDA, "ll create: cudaMemset(workspace): %s", cudaGetErrorString(ce));
    }

    buf->layout = new (std::nothrow) deep_ep::LowLatencyLayout(
        buf->rdma, args->num_max_dispatch_tokens_per_rank, args->hidden, args->num_ranks, args->num_experts);
    if (buf->layout == nullptr) {
        deep_ep_ll_buffer_destroy(buf);
        return ll_fail(DEEP_EP_ERR_INTERNAL, "ll create: LowLatencyLayout alloc failed");
    }
    if (buf->layout->total_bytes > buf->rdma_bytes) {
        deep_ep_ll_buffer_destroy(buf);
        return ll_fail(DEEP_EP_ERR_LAYOUT, "ll create: layout %zu > rdma_bytes %zu",
                       buf->layout->total_bytes, buf->rdma_bytes);
    }

    *out = buf;
    return ll_ok();
}

deep_ep_status deep_ep_ll_buffer_sync(deep_ep_ll_buffer* buf) {
    if (buf == nullptr || !buf->nvshmem_ready) {
        return ll_fail(DEEP_EP_ERR_NOT_READY, "ll sync: buffer is NULL or not created");
    }
    nvshmem_barrier_all();
    return ll_ok();
}

deep_ep_status deep_ep_ll_buffer_destroy(deep_ep_ll_buffer* buf) {
    if (buf == nullptr) return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll destroy: buffer is NULL");
    bool ready = buf->nvshmem_ready;
    destroy_buffer(buf);
    if (ready) {
        nvshmem_finalize();
    }
    return ll_ok();
}

deep_ep_status deep_ep_ll_clean_buffer(deep_ep_ll_buffer* buf, cudaStream_t stream) {
    if (buf == nullptr || !buf->nvshmem_ready || buf->layout == nullptr) {
        return ll_fail(DEEP_EP_ERR_NOT_READY, "ll clean: buffer is NULL or not created");
    }
    try {
        auto m0 = buf->layout->buffers[0].clean_meta();
        auto m1 = buf->layout->buffers[1].clean_meta();
        deep_ep::internode_ll::clean_low_latency_buffer(m0.first, m0.second, m1.first, m1.second, stream);
    } catch (const std::exception& e) {
        return ll_fail(DEEP_EP_ERR_INTERNAL, "ll clean: %s", e.what());
    }
    return ll_ok();
}

deep_ep_status deep_ep_ll_dispatch(deep_ep_ll_buffer* buf, const void* x, const int64_t* topk_idx,
                                   int32_t num_tokens, int32_t num_topk, int32_t use_fp8,
                                   int32_t async_finish, int32_t return_recv_hook,
                                   deep_ep_ll_handle** handle, deep_ep_ll_dispatch_out* out,
                                   cudaStream_t stream) {
    if (buf == nullptr || !buf->nvshmem_ready || buf->layout == nullptr) {
        return ll_fail(DEEP_EP_ERR_NOT_READY, "ll dispatch: buffer is NULL or not created");
    }
    if (x == nullptr || topk_idx == nullptr || handle == nullptr || out == nullptr ||
        out->packed_recv_x == nullptr || out->packed_recv_count == nullptr ||
        out->packed_recv_src_info == nullptr || out->packed_recv_layout_range == nullptr) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll dispatch: NULL tensor or out field");
    }
    if (return_recv_hook != 0) {
        return ll_fail(DEEP_EP_ERR_UNSUPPORTED_DTYPE,
                       "ll dispatch: return_recv_hook is not supported in this step (A2.11 R4)");
    }
    if (num_tokens < 1 || num_tokens > buf->args.num_max_dispatch_tokens_per_rank) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll dispatch: num_tokens=%d out of [1,%d]", num_tokens,
                       buf->args.num_max_dispatch_tokens_per_rank);
    }
    if (num_topk < 1 || num_topk > kNumMaxTopk) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll dispatch: num_topk=%d out of [1,%d]", num_topk,
                       kNumMaxTopk);
    }

    if (*handle == nullptr) {
        *handle = new (std::nothrow) deep_ep_ll_handle();
        if (*handle == nullptr) return ll_fail(DEEP_EP_ERR_INTERNAL, "ll dispatch: handle alloc failed");
    }
    deep_ep_ll_handle* h = *handle;
    h->num_tokens = num_tokens;
    h->hidden = buf->args.hidden;
    h->num_topk = num_topk;
    h->num_local_experts = buf->num_local_experts;
    h->src_info = out->packed_recv_src_info;
    h->layout_range = out->packed_recv_layout_range;

    deep_ep::LowLatencyBuffer cur = buf->layout->buffers[buf->cur];
    deep_ep::LowLatencyBuffer nxt = buf->layout->buffers[buf->cur ^ 1];
    buf->cur ^= 1;

    try {
        deep_ep::internode_ll::dispatch(
            out->packed_recv_x, out->packed_recv_x_scales, out->packed_recv_src_info,
            out->packed_recv_layout_range, out->packed_recv_count, nullptr, nullptr,
            cur.dispatch_rdma_recv_data_buffer, cur.dispatch_rdma_recv_count_buffer,
            cur.dispatch_rdma_send_buffer, x, topk_idx, nxt.clean_meta().first, nxt.clean_meta().second,
            num_tokens, buf->args.hidden, buf->args.num_max_dispatch_tokens_per_rank, num_topk,
            buf->args.num_experts, buf->args.rank, buf->args.num_ranks, use_fp8 != 0, false, false,
            buf->workspace, buf->num_device_sms, stream,
            LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE);
    } catch (const std::exception& e) {
        return ll_fail(DEEP_EP_ERR_INTERNAL, "ll dispatch: %s", e.what());
    }

    if (!async_finish) {
        cudaError_t ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) {
            return ll_fail(DEEP_EP_ERR_CUDA, "ll dispatch: stream sync: %s", cudaGetErrorString(ce));
        }
    }
    out->num_local_experts = buf->num_local_experts;
    out->num_max_dispatch_tokens_per_rank = buf->args.num_max_dispatch_tokens_per_rank;
    return ll_ok();
}

deep_ep_status deep_ep_ll_combine(deep_ep_ll_buffer* buf, const void* x, const int64_t* topk_idx,
                                  const float* topk_weights, const deep_ep_ll_handle* handle,
                                  int32_t num_tokens, int32_t num_topk, int32_t use_logfmt,
                                  int32_t zero_copy, int32_t async_finish, int32_t return_recv_hook,
                                  void* out_combined_x, cudaStream_t stream) {
    if (buf == nullptr || !buf->nvshmem_ready || buf->layout == nullptr) {
        return ll_fail(DEEP_EP_ERR_NOT_READY, "ll combine: buffer is NULL or not created");
    }
    if (x == nullptr || topk_idx == nullptr || topk_weights == nullptr || handle == nullptr ||
        out_combined_x == nullptr) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll combine: NULL tensor or out");
    }
    if (return_recv_hook != 0) {
        return ll_fail(DEEP_EP_ERR_UNSUPPORTED_DTYPE,
                       "ll combine: return_recv_hook is not supported in this step (A2.11 R4)");
    }
    if (zero_copy != 0 && use_logfmt != 0) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll combine: zero_copy and use_logfmt are exclusive");
    }
    if (num_tokens < 1 || num_tokens > buf->args.num_max_dispatch_tokens_per_rank) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll combine: num_tokens=%d out of [1,%d]", num_tokens,
                       buf->args.num_max_dispatch_tokens_per_rank);
    }
    if (num_topk < 1 || num_topk > kNumMaxTopk) {
        return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll combine: num_topk=%d out of [1,%d]", num_topk,
                       kNumMaxTopk);
    }

    /* Pre-launch guard: opt-in the combine dynamic shared memory and assert the
     * cooperative occupancy covers the grid before the launch is attempted. */
    int guard[4] = {-1, -1, -1, -1};
    int guard_rc = deep_ep_ll_guard_combine(buf->args.hidden, buf->args.num_experts, buf->num_device_sms,
                                            num_tokens, guard);
    g_guard_info.optin_smem = guard[0];
    g_guard_info.num_threads = guard[1];
    g_guard_info.blocks_per_sm = guard[2];
    g_guard_info.grid = guard[3];
    g_guard_info.device_sms = buf->num_device_sms;
    g_guard_info.rc = guard_rc;
    if (guard_rc != 0) {
        return ll_fail(DEEP_EP_ERR_CUDA, "ll combine: guard rc=%d (opt-in/%s)", guard_rc,
                       cudaGetErrorString(static_cast<cudaError_t>(guard_rc)));
    }
    if (guard[2] < 1 || guard[2] * buf->num_device_sms < guard[3]) {
        return ll_fail(DEEP_EP_ERR_LAYOUT,
                       "ll combine: occupancy %d blocks/SM * %d SM < grid %d (cooperative launch would fail)",
                       guard[2], buf->num_device_sms, guard[3]);
    }

    deep_ep::LowLatencyBuffer cur = buf->layout->buffers[buf->cur];
    deep_ep::LowLatencyBuffer nxt = buf->layout->buffers[buf->cur ^ 1];
    buf->cur ^= 1;

    try {
        deep_ep::internode_ll::combine(
            out_combined_x, cur.combine_rdma_recv_data_buffer, cur.combine_rdma_recv_flag_buffer,
            cur.combine_rdma_send_buffer, x, topk_idx, topk_weights, handle->src_info,
            handle->layout_range, nullptr, nxt.clean_meta().first, nxt.clean_meta().second, num_tokens,
            buf->args.hidden, buf->args.num_max_dispatch_tokens_per_rank, num_topk, buf->args.num_experts,
            buf->args.rank, buf->args.num_ranks, use_logfmt != 0, buf->workspace, buf->num_device_sms,
            stream, LOW_LATENCY_SEND_PHASE | LOW_LATENCY_RECV_PHASE, zero_copy != 0);
    } catch (const std::exception& e) {
        return ll_fail(DEEP_EP_ERR_INTERNAL, "ll combine: %s", e.what());
    }

    if (!async_finish) {
        cudaError_t ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) {
            return ll_fail(DEEP_EP_ERR_CUDA, "ll combine: stream sync: %s", cudaGetErrorString(ce));
        }
    }
    return ll_ok();
}

deep_ep_status deep_ep_ll_handle_get_shapes(const deep_ep_ll_handle* handle, int32_t* num_tokens,
                                            int32_t* hidden, int32_t* num_topk,
                                            int32_t* num_local_experts) {
    if (handle == nullptr) return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll get_shapes: handle is NULL");
    if (num_tokens != nullptr) *num_tokens = handle->num_tokens;
    if (hidden != nullptr) *hidden = handle->hidden;
    if (num_topk != nullptr) *num_topk = handle->num_topk;
    if (num_local_experts != nullptr) *num_local_experts = handle->num_local_experts;
    return ll_ok();
}

void deep_ep_ll_handle_destroy(deep_ep_ll_handle* handle) {
    delete handle;
}

deep_ep_status deep_ep_ll_ibgda_diag(deep_ep_ll_buffer* buf, int32_t* out4) {
    if (buf == nullptr || !buf->nvshmem_ready) {
        return ll_fail(DEEP_EP_ERR_NOT_READY, "ll ibgda diag: buffer is NULL or not created");
    }
    if (out4 == nullptr) return ll_fail(DEEP_EP_ERR_INVALID_ARG, "ll ibgda diag: out4 is NULL");
    int* d_out = nullptr;
    cudaError_t ce = cudaMalloc(&d_out, 4 * sizeof(int));
    if (ce != cudaSuccess) {
        return ll_fail(DEEP_EP_ERR_CUDA, "ll ibgda diag: cudaMalloc: %s", cudaGetErrorString(ce));
    }
    int rc = deep_ep_ll_ibgda_diag_launch(d_out);
    if (rc == 0) {
        ce = cudaMemcpy(out4, d_out, 4 * sizeof(int), cudaMemcpyDeviceToHost);
        if (ce != cudaSuccess) rc = static_cast<int>(ce);
    }
    cudaFree(d_out);
    if (rc != 0) {
        return ll_fail(DEEP_EP_ERR_CUDA, "ll ibgda diag: launch rc=%d", rc);
    }
    return ll_ok();
}

deep_ep_status deep_ep_ll_combine_guard_info(int32_t* optin_smem, int32_t* num_threads,
                                             int32_t* blocks_per_sm, int32_t* grid,
                                             int32_t* device_sms, int32_t* rc) {
    if (optin_smem != nullptr) *optin_smem = g_guard_info.optin_smem;
    if (num_threads != nullptr) *num_threads = g_guard_info.num_threads;
    if (blocks_per_sm != nullptr) *blocks_per_sm = g_guard_info.blocks_per_sm;
    if (grid != nullptr) *grid = g_guard_info.grid;
    if (device_sms != nullptr) *device_sms = g_guard_info.device_sms;
    if (rc != nullptr) *rc = g_guard_info.rc;
    return ll_ok();
}

const char* deep_ep_ll_last_error(void) {
    return g_ll_last_error.c_str();
}

const char* deep_ep_ll_version(void) {
    return "DeepEP v1.2.1 9af0e0d0 + ig-ll-cabi a2.11-1";
}

}  // extern "C"
