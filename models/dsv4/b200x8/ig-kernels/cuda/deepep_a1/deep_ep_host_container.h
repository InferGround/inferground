#ifndef DEEP_EP_HOST_CONTAINER_H
#define DEEP_EP_HOST_CONTAINER_H
/* deep_ep_host_container.h -- self-written DeepEP host container (C++).
 *
 * Replaces upstream csrc/deep_ep.cpp's Buffer for the intranode path. Legacy
 * cudaIpc* is deliberately not used: on B200 cudaIpcOpenMemHandle fails with
 * cudaErrorInvalidValue. Cross-process device memory is instead shared with
 * CUDA VMM POSIX_FD handles plus pidfd_getfd, the path already validated by
 * ig-ep-cli (see models/dsv4/b200x8/ig-engine/src/bin/ig-ep-cli.rs and the VMM block
 * in models/dsv4/b200x8/ig-kernels/cuda/ig_kernels.cu).
 *
 * Region layout of one rank's own allocation, matching upstream Buffer:
 *   [ num_nvl_bytes ][ barrier signals ][ buffer ptrs ][ barrier sig ptrs ]
 * Peer ranks map this whole region and read the peer's barrier signals at
 * peer_base + num_nvl_bytes; the two pointer arrays live in the local rank's
 * own region and are published to the device by sync().
 *
 * The pure arithmetic and the handshake framing are exposed so the CPU-side
 * test can exercise them without a GPU.
 */
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace deep_ep_a1 {

/* Metadata region sizes, matching upstream deep_ep.cpp. */
struct HostLayout {
    size_t num_nvl_bytes;
    size_t barrier_signal_bytes;       /* NUM_MAX_NVL_PEERS * sizeof(int) */
    size_t buffer_ptr_bytes;           /* NUM_MAX_NVL_PEERS * sizeof(void*) */
    size_t barrier_signal_ptr_bytes;   /* NUM_MAX_NVL_PEERS * sizeof(int*) */
    size_t total_bytes;
    size_t barrier_signal_offset;      /* base + offset = this rank's signals */
    size_t buffer_ptrs_gpu_offset;     /* base + offset = void* array */
    size_t barrier_signal_ptrs_gpu_offset;
};

/* Round value up to the next multiple of alignment (alignment must be a power
 * of two and non-zero). Exposed for the CPU-side layout test. */
size_t align_up(size_t value, size_t alignment);

/* Pure layout computation; performs no allocation and touches no device. */
HostLayout host_layout(size_t num_nvl_bytes);

/* One unix-socket handshake message {rank, pid, fd, flags}. The flags word
 * carries the per-rank switch bitmap (bit 0 = IG_EP_AGRS); exchange() asserts
 * that every rank of the group reports the same word, so a split switch matrix
 * fails loud instead of deadlocking on mismatched collectives (W1 C9). Framing
 * is separated from the exchange loop so it can be verified over a socketpair
 * on CPU. */
size_t host_handshake_msg_size();
bool host_handshake_send(int sock, int rank, int32_t pid, int fd, int32_t flags);
bool host_handshake_recv(int sock, int* rank_out, int32_t* pid_out, int* fd_out,
                         int32_t* flags_out);

/* RAII-free host container: init -> sync -> (use) -> destroy. All methods
 * return 0 on failure and 1 on success; error() carries the last detail. */
class HostContainer {
public:
    HostContainer();
    ~HostContainer();
    HostContainer(const HostContainer&) = delete;
    HostContainer& operator=(const HostContainer&) = delete;

    /* Allocate the local VMM region, workspace and mapped counters.
     * Requires a CUDA device; never called by the CPU-only test. flags is this
     * rank's switch bitmap, exchanged and asserted against every peer. */
    int init(int rank, int num_ranks, int device_id, size_t num_nvl_bytes, int32_t flags = 0);
    /* Exchange {pid, fd} with every peer, import and map their regions. */
    int exchange(const char* rendezvous_dir);
    /* exchange() + publish the pointer arrays to the device. */
    int sync(const char* rendezvous_dir);
    /* Device barrier over the intranode runtime kernel. */
    int barrier(cudaStream_t stream);
    /* Barrier, unmap every peer, free workspace/counters/stream. Idempotent. */
    int destroy();

    bool ready() const { return ready_; }
    int rank() const { return rank_; }
    int num_ranks() const { return num_ranks_; }
    int num_nvl_ranks() const { return num_nvl_ranks_; }
    int nvl_rank() const { return nvl_rank_; }
    size_t num_nvl_bytes() const { return layout_.num_nvl_bytes; }
    void** buffer_ptrs_gpu() const { return buffer_ptrs_gpu_; }
    int** barrier_signal_ptrs_gpu() const { return barrier_signal_ptrs_gpu_; }
    void* workspace() const { return workspace_; }
    int* moe_recv_counter_mapped() const { return moe_recv_counter_mapped_; }
    int* moe_recv_expert_counter_mapped() const { return moe_recv_expert_counter_mapped_; }
    int* moe_recv_counter_host() const { return moe_recv_counter_host_; }
    /* Host-side view of one mapped region base (device virtual address). The
     * AgRs staging pointer is derived as buffer_ptr(rank) + staging offset. */
    void* buffer_ptr(int peer) const { return buffer_ptrs_[peer]; }
    int32_t flags() const { return flags_; }
    int32_t peer_flags(int peer) const { return peer_flags_[peer]; }
    bool flags_consistent() const { return flags_consistent_; }
    int* moe_recv_expert_counter_host() const { return moe_recv_expert_counter_host_; }
    cudaStream_t stream() const { return stream_; }
    const char* error() const { return error_; }
    void set_error_text(const char* text);

private:
    int rank_ = -1;
    int num_ranks_ = 0;
    int device_id_ = -1;
    int32_t flags_ = 0;
    int32_t peer_flags_[8] = {};
    bool flags_consistent_ = false;
    int nvl_rank_ = 0;
    int num_nvl_ranks_ = 0;
    bool ready_ = false;
    HostLayout layout_ = {};
    void* own_ptr_ = nullptr;
    int own_fd_ = -1;
    void* buffer_ptrs_[8] = {};
    int* barrier_signal_ptrs_[8] = {};
    void** buffer_ptrs_gpu_ = nullptr;
    int** barrier_signal_ptrs_gpu_ = nullptr;
    void* workspace_ = nullptr;
    int* moe_recv_counter_host_ = nullptr;
    int* moe_recv_counter_mapped_ = nullptr;
    int* moe_recv_expert_counter_host_ = nullptr;
    int* moe_recv_expert_counter_mapped_ = nullptr;
    cudaStream_t stream_ = nullptr;
    bool own_mapped_ = false;
    char error_[512] = {0};
};

} // namespace deep_ep_a1

#endif /* DEEP_EP_HOST_CONTAINER_H */
