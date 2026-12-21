// DeepEP low-latency expert transport (legacy internode_ll kernels over NVSHMEM).
//
// The session mirrors DeepEP's legacy Buffer in low-latency mode (buffers/legacy.py and
// csrc/legacy/buffer.hpp at 099d5f2) with the parameters SGLang's `deepep` backend serves
// decode with: 128 tokens per rank, FP8 dispatch with rounded UE8M0 scales, BF16 combine
// with the router weights applied in the kernel, NVLink P2P between the eight local ranks.
// Unlike the Buffer, every output is caller-owned or preallocated here, and both phases run
// on the caller's compute stream (DeepEP's hook mode does the same), so a call allocates
// nothing and makes no host synchronisation.
#include "transport_ll.h"

#include <cuda_runtime.h>
#include <nccl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "csrc/legacy/config.hpp"

extern "C" {
int r10_nvshmem_uid_bytes(void);
int r10_nvshmem_get_uid(void *out);
int r10_nvshmem_init(const void *uid, int rank, int ranks);
void *r10_nvshmem_alloc(size_t bytes, size_t alignment);
int r10_nvshmem_all_p2p(void *symmetric);
void r10_nvshmem_barrier(void);
}

namespace {
namespace ll = deep_ep::legacy::internode_ll;
using deep_ep::legacy::LowLatencyLayout;
using deep_ep::topk_idx_t;

constexpr int ranks = 8;
constexpr int experts = 256;
constexpr int local_experts = experts / ranks;
constexpr int hidden = 6144;
constexpr int topk = 8;
constexpr int max_tokens = R10_EP_LL_MAX_TOKENS;
constexpr int slab_rows = ranks * max_tokens;
constexpr int phases = LEGACY_LOW_LATENCY_SEND_PHASE | LEGACY_LOW_LATENCY_RECV_PHASE;

thread_local char last_error[512] = {};
std::mutex process_mutex;
bool opened = false;

int fail(const char *message) noexcept {
    std::snprintf(last_error, sizeof(last_error), "%s", message);
    return 1;
}

void require(bool condition, const char *message) {
    if (!condition) throw std::invalid_argument(message);
}

void check_cuda(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

void check_nccl(ncclResult_t code) {
    if (code != ncclSuccess) throw std::runtime_error(ncclGetErrorString(code));
}

int64_t heap_bytes() {
    return static_cast<int64_t>(
        deep_ep::legacy::get_low_latency_rdma_size_hint(max_tokens, hidden, ranks, experts));
}

// DeepEP's low-latency NVSHMEM environment (deep_ep/buffers/legacy.py, Buffer.__init__ with
// low_latency_mode and num_qps_per_rank = local experts, as SGLang constructs it), plus the
// transport environment of the SGLang reference run on this host (no remote transport and
// no NIC: every peer is NVLink P2P). Values a stage sets explicitly win.
void nvshmem_environment() {
    const std::string depth = std::to_string(std::max(1024, 2 * (max_tokens + 1)));
    const std::string qps = std::to_string(local_experts);
    const char *pairs[][2] = {
        {"NVSHMEM_DISABLE_P2P", "0"},
        {"NVSHMEM_IB_ENABLE_IBGDA", "1"},
        {"NVSHMEM_IBGDA_NUM_RC_PER_PE", qps.c_str()},
        {"NVSHMEM_QP_DEPTH", depth.c_str()},
        {"NVSHMEM_MAX_TEAMS", "7"},
        {"NVSHMEM_DISABLE_NVLS", "1"},
        {"NVSHMEM_CUMEM_GRANULARITY", "536870912"},
        {"NVSHMEM_DISABLE_MNNVL", "1"},
        {"NVSHMEM_REMOTE_TRANSPORT", "none"},
        {"NVSHMEM_HCA_LIST", "mlx5_99"},
        {"NVSHMEM_ENABLE_NIC_PE_MAPPING", "1"},
    };
    for (const auto &pair : pairs) setenv(pair[0], pair[1], 0);
}

// NVSHMEM prints its warnings (for example the IBGDA NIC-mapping fallback, which is expected
// with no NIC) to stdout, which is the worker's response channel; route the process's stdout
// to stderr while NVSHMEM initialises. The worker writes no response during startup.
class StdoutToStderr {
public:
    StdoutToStderr() {
        std::fflush(stdout);
        saved_ = dup(STDOUT_FILENO);
        if (saved_ < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
            throw std::runtime_error("cannot route stdout to stderr for NVSHMEM initialisation");
    }
    ~StdoutToStderr() {
        std::fflush(stdout);
        if (saved_ >= 0) {
            dup2(saved_, STDOUT_FILENO);
            close(saved_);
        }
    }
    StdoutToStderr(const StdoutToStderr &) = delete;
    StdoutToStderr &operator=(const StdoutToStderr &) = delete;

private:
    int saved_ = -1;
};

// Negative control: zero every combined row, so a gate that reads the verify logits
// must see the low-latency output change.
bool zero_combine() {
    static const bool enabled = [] {
        const char *value = std::getenv("IG_MIMO26F_DEBUG_LL_ZERO_COMBINE");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}
}  // namespace

struct r10_ep_ll {
    int rank = -1;
    int sms = 0;
    void *heap = nullptr;
    void *workspace = nullptr;
    int *src_info = nullptr;
    int64_t *layout_range = nullptr;
    void *combined = nullptr;
    int buffer_index = 0;
    int64_t rows = -1;  // rows of the dispatched round awaiting its combine, -1 when idle
    cudaStream_t stream = nullptr;
    bool poisoned = false;
    std::thread::id owner = std::this_thread::get_id();
};

namespace {
cudaStream_t admitted(r10_ep_ll *session, void *raw, int64_t rows) {
    require(session && !session->poisoned && session->owner == std::this_thread::get_id(),
            "A healthy low-latency session is used on its opening actor");
    require(raw != nullptr, "An explicit non-default CUDA stream is required");
    require(rows >= 0 && rows <= max_tokens, "Rows exceed the low-latency token capacity");
    return static_cast<cudaStream_t>(raw);
}
}  // namespace

extern "C" __attribute__((visibility("default")))
const char *r10_ep_ll_last_error() {
    return last_error;
}

extern "C" __attribute__((visibility("default")))
int64_t r10_ep_ll_heap_bytes(void) {
    return heap_bytes();
}

extern "C" __attribute__((visibility("default")))
int r10_ep_ll_open(int rank, void *communicator, r10_ep_ll **out) {
    if (!out) return fail("Session output pointer is required");
    *out = nullptr;
    try {
        require(rank >= 0 && rank < ranks && communicator, "Invalid EP8 rank or communicator");
        std::lock_guard lock(process_mutex);
        require(!opened, "This process already opened a low-latency session");
        int device = -1;
        check_cuda(cudaGetDevice(&device));
        require(device == rank, "The current CUDA device is not the rank's device");
        auto comm = static_cast<ncclComm_t>(communicator);
        int count = 0, actual_rank = -1;
        check_nccl(ncclCommCount(comm, &count));
        check_nccl(ncclCommUserRank(comm, &actual_rank));
        require(count == ranks && actual_rank == rank, "NCCL communicator does not match EP8");
        opened = true;  // NVSHMEM initialises once per process, even when a later step fails

        const StdoutToStderr quiet;
        nvshmem_environment();
        const int uid_bytes = r10_nvshmem_uid_bytes();
        std::vector<uint8_t> uid(uid_bytes, 0);
        if (rank == 0) require(r10_nvshmem_get_uid(uid.data()) == 0, "NVSHMEM unique id failed");
        {
            cudaStream_t stream = nullptr;
            void *staging = nullptr;
            check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            check_cuda(cudaMalloc(&staging, uid_bytes));
            check_cuda(cudaMemcpyAsync(staging, uid.data(), uid_bytes, cudaMemcpyHostToDevice, stream));
            check_nccl(ncclBroadcast(staging, staging, uid_bytes, ncclUint8, 0, comm, stream));
            check_cuda(cudaMemcpyAsync(uid.data(), staging, uid_bytes, cudaMemcpyDeviceToHost, stream));
            check_cuda(cudaStreamSynchronize(stream));
            check_cuda(cudaFree(staging));
            check_cuda(cudaStreamDestroy(stream));
        }
        require(r10_nvshmem_init(uid.data(), rank, ranks) == rank, "NVSHMEM initialisation failed");

        auto session = std::make_unique<r10_ep_ll>();
        session->rank = rank;
        check_cuda(cudaDeviceGetAttribute(&session->sms, cudaDevAttrMultiProcessorCount, rank));
        const auto bytes = heap_bytes();
        session->heap = r10_nvshmem_alloc(static_cast<size_t>(bytes), LEGACY_NUM_BUFFER_ALIGNMENT_BYTES);
        require(session->heap != nullptr, "NVSHMEM symmetric allocation failed");
        require(r10_nvshmem_all_p2p(session->heap) == 1,
                "Every peer must be reachable through NVLink P2P");
        check_cuda(cudaMemset(session->heap, 0, static_cast<size_t>(bytes)));
        check_cuda(cudaMalloc(&session->workspace, LEGACY_NUM_WORKSPACE_BYTES));
        check_cuda(cudaMemset(session->workspace, 0, LEGACY_NUM_WORKSPACE_BYTES));
        check_cuda(cudaMalloc(reinterpret_cast<void **>(&session->src_info),
                              sizeof(int) * local_experts * slab_rows));
        check_cuda(cudaMalloc(reinterpret_cast<void **>(&session->layout_range),
                              sizeof(int64_t) * local_experts * ranks));
        check_cuda(cudaMalloc(&session->combined, sizeof(uint16_t) * max_tokens * hidden));
        check_cuda(cudaDeviceSynchronize());
        r10_nvshmem_barrier();
        check_cuda(cudaDeviceSynchronize());
        *out = session.release();
        return 0;
    } catch (const std::exception &error) {
        return fail(error.what());
    } catch (...) {
        return fail("Unexpected low-latency open exception");
    }
}

extern "C" __attribute__((visibility("default")))
int r10_ep_ll_dispatch(r10_ep_ll *session, void *raw_stream, int64_t rows, const void *x,
                       const void *ids, void *recv_fp8, void *recv_scales, void *recv_counts) {
    bool submitted = false;
    try {
        const auto stream = admitted(session, raw_stream, rows);
        require(session->rows < 0, "A low-latency round is still waiting for its combine");
        require((rows == 0 || (x && ids)) && recv_fp8 && recv_scales && recv_counts,
                "Dispatch pointers are required");
        LowLatencyLayout layout(session->heap, max_tokens, hidden, ranks, experts);
        require(static_cast<int64_t>(layout.total_bytes) <= heap_bytes(), "Low-latency layout overflow");
        auto buffer = layout.buffers[session->buffer_index];
        auto next = layout.buffers[session->buffer_index ^= 1];
        auto clean = next.clean_meta();
        submitted = true;
        ll::dispatch(recv_fp8, recv_scales, session->src_info, session->layout_range,
                     static_cast<int *>(recv_counts), nullptr, nullptr, nullptr,
                     buffer.dispatch_rdma_recv_data_buffer, buffer.dispatch_rdma_recv_count_buffer,
                     buffer.dispatch_rdma_send_buffer, x, static_cast<const topk_idx_t *>(ids),
                     clean.first, clean.second, static_cast<int>(rows), hidden, max_tokens, topk,
                     experts, session->rank, ranks, true, true, true, session->workspace,
                     session->sms, stream, phases);
        check_cuda(cudaGetLastError());
        session->rows = rows;
        session->stream = stream;
        return 0;
    } catch (const std::exception &error) {
        if (submitted && session) session->poisoned = true;
        return fail(error.what());
    } catch (...) {
        if (submitted && session) session->poisoned = true;
        return fail("Unexpected low-latency dispatch exception");
    }
}

extern "C" __attribute__((visibility("default")))
int r10_ep_ll_combine(r10_ep_ll *session, void *raw_stream, int64_t rows, const void *expert_rows,
                      const void *ids, const void *weights, r5_ep_matrix *out) {
    bool submitted = false;
    try {
        require(out != nullptr, "Combine output pointer is required");
        *out = {};
        const auto stream = admitted(session, raw_stream, rows);
        require(session->rows == rows && session->stream == stream,
                "Combine must consume the dispatched round on its stream");
        require(expert_rows && (rows == 0 || (ids && weights)), "Combine pointers are required");
        LowLatencyLayout layout(session->heap, max_tokens, hidden, ranks, experts);
        auto buffer = layout.buffers[session->buffer_index];
        auto next = layout.buffers[session->buffer_index ^= 1];
        auto clean = next.clean_meta();
        submitted = true;
        ll::combine(session->combined, buffer.combine_rdma_recv_data_buffer,
                    buffer.combine_rdma_recv_flag_buffer, buffer.combine_rdma_send_buffer,
                    expert_rows, static_cast<const topk_idx_t *>(ids),
                    static_cast<const float *>(weights), session->src_info, session->layout_range,
                    nullptr, nullptr, clean.first, clean.second, static_cast<int>(rows), hidden,
                    max_tokens, topk, experts, session->rank, ranks, false, session->workspace,
                    session->sms, stream, phases, false);
        check_cuda(cudaGetLastError());
        session->rows = -1;
        const auto bytes = static_cast<uint64_t>(rows) * hidden * sizeof(uint16_t);
        if (zero_combine() && rows) check_cuda(cudaMemsetAsync(session->combined, 0, bytes, stream));
        *out = {rows ? session->combined : nullptr, bytes, rows, hidden, hidden, 1};
        return 0;
    } catch (const std::exception &error) {
        if (submitted && session) session->poisoned = true;
        return fail(error.what());
    } catch (...) {
        if (submitted && session) session->poisoned = true;
        return fail("Unexpected low-latency combine exception");
    }
}
