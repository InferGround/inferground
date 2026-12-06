/* deep_ep_host_container.cpp -- self-written DeepEP host container.
 *
 * Cross-process device memory is shared with CUDA VMM POSIX_FD handles and
 * pidfd_getfd, the same technique as the validated ig-ep-cli path. Legacy
 * cudaIpc* is intentionally absent.
 *
 * Everything here is host code. It is compiled against the upstream v1.2.1
 * headers (available only in the build cache) and is never executed by the
 * CPU-only A1 test.
 */
#include "deep_ep_host_container.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif

#include "api.cuh"
#include "configs.cuh"

namespace deep_ep_a1 {

namespace {

constexpr int kNumMaxNvlPeers = NUM_MAX_NVL_PEERS;

#ifndef SYS_pidfd_open
#define SYS_pidfd_open 434
#endif
#ifndef SYS_pidfd_getfd
#define SYS_pidfd_getfd 438
#endif

int64_t now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000 + ts.tv_nsec / 1000000;
}

/* --- CUDA VMM registry (dptr -> allocation handle, size, shareable fd) --- */
constexpr int kMaxVmmEntries = 64;
struct VmmEntry {
    CUdeviceptr dptr;
    CUmemGenericAllocationHandle mem;
    size_t size;
    int fd;
};
VmmEntry g_vmm_slots[kMaxVmmEntries];
int g_vmm_count = 0;

bool cu_ok(CUresult result, const char* what) {
    if (result == CUDA_SUCCESS) return true;
    const char* name = "?";
    const char* desc = "unknown";
    cuGetErrorName(result, &name);
    cuGetErrorString(result, &desc);
    fprintf(stderr, "deep_ep_a1: %s: %s (%d: %s)\n", what, name, static_cast<int>(result), desc);
    return false;
}

bool vmm_register(CUdeviceptr dptr, CUmemGenericAllocationHandle mem, size_t size, int fd) {
    if (g_vmm_count >= kMaxVmmEntries) return false;
    g_vmm_slots[g_vmm_count++] = {dptr, mem, size, fd};
    return true;
}

bool vmm_lookup(CUdeviceptr dptr, CUmemGenericAllocationHandle* mem, size_t* size, int* fd) {
    for (int i = 0; i < g_vmm_count; ++i) {
        if (g_vmm_slots[i].dptr == dptr) {
            *mem = g_vmm_slots[i].mem;
            *size = g_vmm_slots[i].size;
            *fd = g_vmm_slots[i].fd;
            return true;
        }
    }
    return false;
}

void vmm_erase(CUdeviceptr dptr) {
    for (int i = 0; i < g_vmm_count; ++i) {
        if (g_vmm_slots[i].dptr == dptr) {
            g_vmm_slots[i] = g_vmm_slots[g_vmm_count - 1];
            --g_vmm_count;
            return;
        }
    }
}

size_t vmm_granularity(int device) {
    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    size_t gran = 0;
    if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)
            != CUDA_SUCCESS
        || gran == 0) {
        gran = 4096;
    }
    return gran;
}

/* Owner side: allocate device-resident memory and export a POSIX_FD handle. */
bool vmm_alloc(int device, size_t bytes, void** out_ptr, int* out_fd) {
    if (out_ptr == nullptr || out_fd == nullptr) return false;
    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    const size_t gran = vmm_granularity(device);
    const size_t size = align_up(bytes, gran);
    CUmemGenericAllocationHandle mem;
    if (!cu_ok(cuMemCreate(&mem, size, &prop, 0), "cuMemCreate")) return false;
    CUdeviceptr dptr = 0;
    if (!cu_ok(cuMemAddressReserve(&dptr, size, 0, 0, 0), "cuMemAddressReserve")) {
        cuMemRelease(mem);
        return false;
    }
    if (!cu_ok(cuMemMap(dptr, size, 0, mem, 0), "cuMemMap")) {
        cuMemAddressFree(dptr, size);
        cuMemRelease(mem);
        return false;
    }
    CUmemAccessDesc access;
    memset(&access, 0, sizeof(access));
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (!cu_ok(cuMemSetAccess(dptr, size, &access, 1), "cuMemSetAccess")) {
        cuMemUnmap(dptr, size);
        cuMemAddressFree(dptr, size);
        cuMemRelease(mem);
        return false;
    }
    int fd = -1;
    if (!cu_ok(cuMemExportToShareableHandle(&fd, mem, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0),
               "cuMemExportToShareableHandle")) {
        cuMemUnmap(dptr, size);
        cuMemAddressFree(dptr, size);
        cuMemRelease(mem);
        return false;
    }
    if (!vmm_register(dptr, mem, size, fd)) {
        close(fd);
        cuMemUnmap(dptr, size);
        cuMemAddressFree(dptr, size);
        cuMemRelease(mem);
        return false;
    }
    *out_ptr = reinterpret_cast<void*>(dptr);
    *out_fd = fd;
    return true;
}

/* Peer side: import a pidfd_getfd-duplicated POSIX_FD handle and map it. The
 * osHandle argument must be the fd value itself, not the address of the fd
 * variable (CUDA_ERROR_UNKNOWN otherwise; see the ig_kernels.cu note). */
bool vmm_open_fd(int device, int fd, size_t bytes, void** out_ptr) {
    if (fd < 0 || out_ptr == nullptr) return false;
    CUmemGenericAllocationHandle mem;
    if (!cu_ok(cuMemImportFromShareableHandle(
                   &mem, reinterpret_cast<void*>(static_cast<uintptr_t>(fd)),
                   CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR),
               "cuMemImportFromShareableHandle")) {
        close(fd);
        return false;
    }
    const size_t gran = vmm_granularity(device);
    const size_t size = align_up(bytes, gran);
    CUdeviceptr dptr = 0;
    if (!cu_ok(cuMemAddressReserve(&dptr, size, 0, 0, 0), "cuMemAddressReserve")) {
        close(fd);
        cuMemRelease(mem);
        return false;
    }
    if (!cu_ok(cuMemMap(dptr, size, 0, mem, 0), "cuMemMap")) {
        close(fd);
        cuMemAddressFree(dptr, size);
        cuMemRelease(mem);
        return false;
    }
    CUmemAccessDesc access;
    memset(&access, 0, sizeof(access));
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (!cu_ok(cuMemSetAccess(dptr, size, &access, 1), "cuMemSetAccess")) {
        close(fd);
        cuMemUnmap(dptr, size);
        cuMemAddressFree(dptr, size);
        cuMemRelease(mem);
        return false;
    }
    if (!vmm_register(dptr, mem, size, -1)) {
        close(fd);
        cuMemUnmap(dptr, size);
        cuMemAddressFree(dptr, size);
        cuMemRelease(mem);
        return false;
    }
    close(fd); /* driver holds its own reference after import */
    *out_ptr = reinterpret_cast<void*>(dptr);
    return true;
}

bool vmm_close(void* ptr, size_t bytes) {
    (void)bytes; /* mapping size is authoritative in the registry */
    if (ptr == nullptr) return false;
    const CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(ptr);
    CUmemGenericAllocationHandle mem;
    size_t size = 0;
    int fd = -1;
    if (!vmm_lookup(dptr, &mem, &size, &fd)) return false;
    if (!cu_ok(cuMemUnmap(dptr, size), "cuMemUnmap")) return false;
    if (!cu_ok(cuMemAddressFree(dptr, size), "cuMemAddressFree")) return false;
    cu_ok(cuMemRelease(mem), "cuMemRelease");
    if (fd >= 0) close(fd);
    vmm_erase(dptr);
    return true;
}

/* pidfd_getfd requires ptrace access to the target process; siblings started
 * by mpirun are rejected under yama.ptrace_scope=1 unless we opt in. */
int pidfd_getfd_dup(int32_t pid, int fd) {
    int pidfd = static_cast<int>(syscall(SYS_pidfd_open, static_cast<pid_t>(pid), 0));
    if (pidfd < 0) {
        fprintf(stderr, "deep_ep_a1: pidfd_open(%d): %s\n", pid, strerror(errno));
        return -1;
    }
    int myfd = static_cast<int>(syscall(SYS_pidfd_getfd, pidfd, fd, 0));
    const int err = errno;
    close(pidfd);
    if (myfd < 0) {
        fprintf(stderr, "deep_ep_a1: pidfd_getfd(pid=%d fd=%d): %s\n", pid, fd, strerror(err));
        return -1;
    }
    return myfd;
}

/* sun_path holds 108 bytes. The A2.4 arm tree (job id + arm + rep + epdir +
 * deepep) overflows it, and snprintf then silently drops the rank suffix, so
 * every rank binds and connects to the SAME socket path and the fd exchange
 * crosses wires. Map the rendezvous dir to a fixed short /tmp path that every
 * rank of the same run derives identically. */
void short_sock_dir(const char* dir, char* out, size_t outlen) {
    uint32_t h = 2166136261u;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(dir); *p != 0; ++p) {
        h = (h ^ static_cast<uint32_t>(*p)) * 16777619u;
    }
    snprintf(out, outlen, "/tmp/ig-ep-a1-%08x", h);
    mkdir(out, 0700);
}

/* Exchange {pid, fd, flags} with every other rank over one unix socket per
 * rank. The client/server split avoids SCM_RIGHTS, which failed on this driver.
 * Every peer must report the same flags word as this rank (W1 C9: a split
 * switch matrix would otherwise pair DeepEP with AgRs and deadlock). */
bool exchange_pidfd(int rank, int npes, const char* dir, int32_t own_pid, int own_fd,
                    int32_t own_flags, int* out_fds, int32_t* out_flags) {
    if (dir == nullptr || out_fds == nullptr || out_flags == nullptr || npes <= 0
        || npes > kNumMaxNvlPeers) {
        return false;
    }
    if (rank < 0 || rank >= npes) return false;
    for (int i = 0; i < npes; ++i) {
        out_fds[i] = -1;
        out_flags[i] = 0;
    }
    out_fds[rank] = own_fd;
    out_flags[rank] = own_flags;

#ifdef PR_SET_PTRACER
    prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
#endif

    char sdir[64];
    short_sock_dir(dir, sdir, sizeof(sdir));
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s/sock_%d", sdir, rank);
    unlink(addr.sun_path);

    int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (lfd < 0) return false;
    if (bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        close(lfd);
        unlink(addr.sun_path);
        return false;
    }
    if (listen(lfd, npes) != 0) {
        close(lfd);
        unlink(addr.sun_path);
        return false;
    }

    char ready[512];
    snprintf(ready, sizeof(ready), "%s/ready_%d", dir, rank);
    int rf = open(ready, O_CREAT | O_WRONLY, 0600);
    if (rf >= 0) close(rf);

    const int64_t deadline = now_ms() + 60000;
    bool all_ready = false;
    while (now_ms() < deadline) {
        all_ready = true;
        for (int p = 0; p < npes; ++p) {
            char rp[512];
            snprintf(rp, sizeof(rp), "%s/ready_%d", dir, p);
            struct stat st;
            if (stat(rp, &st) != 0) {
                all_ready = false;
                break;
            }
        }
        if (all_ready) break;
        usleep(20000);
    }
    if (!all_ready) {
        fprintf(stderr, "deep_ep_a1: exchange: peer ready timeout under %s\n", dir);
        close(lfd);
        unlink(addr.sun_path);
        return false;
    }

    /* Client role: connect to every server with p > rank. */
    for (int p = rank + 1; p < npes; ++p) {
        struct sockaddr_un pa;
        memset(&pa, 0, sizeof(pa));
        pa.sun_family = AF_UNIX;
        snprintf(pa.sun_path, sizeof(pa.sun_path), "%s/sock_%d", sdir, p);
        int cfd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (cfd < 0) {
            close(lfd);
            unlink(addr.sun_path);
            return false;
        }
        if (connect(cfd, reinterpret_cast<struct sockaddr*>(&pa), sizeof(pa)) != 0) {
            fprintf(stderr, "deep_ep_a1: exchange: connect sock_%d: %s\n", p, strerror(errno));
            close(cfd);
            close(lfd);
            unlink(addr.sun_path);
            return false;
        }
        if (!host_handshake_send(cfd, rank, own_pid, own_fd, own_flags)) {
            close(cfd);
            close(lfd);
            unlink(addr.sun_path);
            return false;
        }
        int pr = -1;
        int32_t pp = 0;
        int pf = -1;
        int32_t pflags = 0;
        if (!host_handshake_recv(cfd, &pr, &pp, &pf, &pflags) || pr != p) {
            close(cfd);
            close(lfd);
            unlink(addr.sun_path);
            return false;
        }
        close(cfd);
        if (pflags != own_flags) {
            fprintf(stderr,
                    "deep_ep_a1: exchange: peer %d flags=0x%x != own flags=0x%x (rank %d): "
                    "the switch matrix must be identical on every rank\n",
                    p, static_cast<unsigned>(pflags), static_cast<unsigned>(own_flags), rank);
            close(lfd);
            unlink(addr.sun_path);
            return false;
        }
        out_flags[p] = pflags;
        if (pf < 0) {
            close(lfd);
            unlink(addr.sun_path);
            return false;
        }
        const int myfd = pidfd_getfd_dup(pp, pf);
        if (myfd < 0) {
            close(lfd);
            unlink(addr.sun_path);
            return false;
        }
        out_fds[p] = myfd;
    }

    /* Server role: accept rank peers with p < rank, identify by message head. */
    for (int p = 0; p < rank; ++p) {
        int afd = accept(lfd, nullptr, nullptr);
        if (afd < 0) {
            close(lfd);
            unlink(addr.sun_path);
            return false;
        }
        int pr = -1;
        int32_t pp = 0;
        int pf = -1;
        int32_t pflags = 0;
        if (!host_handshake_recv(afd, &pr, &pp, &pf, &pflags) || pr < 0 || pr >= rank) {
            close(afd);
            close(lfd);
            unlink(addr.sun_path);
            return false;
        }
        if (!host_handshake_send(afd, rank, own_pid, own_fd, own_flags)) {
            close(afd);
            close(lfd);
            unlink(addr.sun_path);
            return false;
        }
        close(afd);
        if (pflags != own_flags) {
            fprintf(stderr,
                    "deep_ep_a1: exchange: peer %d flags=0x%x != own flags=0x%x (rank %d): "
                    "the switch matrix must be identical on every rank\n",
                    pr, static_cast<unsigned>(pflags), static_cast<unsigned>(own_flags), rank);
            close(lfd);
            unlink(addr.sun_path);
            return false;
        }
        out_flags[pr] = pflags;
        if (pf < 0) {
            close(lfd);
            unlink(addr.sun_path);
            return false;
        }
        const int myfd = pidfd_getfd_dup(pp, pf);
        if (myfd < 0) {
            close(lfd);
            unlink(addr.sun_path);
            return false;
        }
        out_fds[pr] = myfd;
    }

    close(lfd);
    unlink(addr.sun_path);
    rmdir(sdir);
    return true;
}

} // namespace

size_t align_up(size_t value, size_t alignment) {
    if (alignment == 0) return value;
    return (value + alignment - 1) / alignment * alignment;
}

HostLayout host_layout(size_t num_nvl_bytes) {
    HostLayout layout = {};
    layout.num_nvl_bytes = num_nvl_bytes;
    layout.barrier_signal_bytes = static_cast<size_t>(kNumMaxNvlPeers) * sizeof(int);
    layout.buffer_ptr_bytes = static_cast<size_t>(kNumMaxNvlPeers) * sizeof(void*);
    layout.barrier_signal_ptr_bytes = static_cast<size_t>(kNumMaxNvlPeers) * sizeof(int*);
    layout.barrier_signal_offset = num_nvl_bytes;
    layout.buffer_ptrs_gpu_offset = num_nvl_bytes + layout.barrier_signal_bytes;
    layout.barrier_signal_ptrs_gpu_offset =
        num_nvl_bytes + layout.barrier_signal_bytes + layout.buffer_ptr_bytes;
    layout.total_bytes = num_nvl_bytes + layout.barrier_signal_bytes + layout.buffer_ptr_bytes
                       + layout.barrier_signal_ptr_bytes;
    return layout;
}

size_t host_handshake_msg_size() {
    return 4 * sizeof(int32_t);
}

bool host_handshake_send(int sock, int rank, int32_t pid, int fd, int32_t flags) {
    int32_t msg[4] = {static_cast<int32_t>(rank), pid, static_cast<int32_t>(fd), flags};
    const char* buf = reinterpret_cast<const char*>(msg);
    size_t left = sizeof(msg);
    while (left > 0) {
        ssize_t n = send(sock, buf, left, 0);
        if (n <= 0) return false;
        buf += n;
        left -= static_cast<size_t>(n);
    }
    return true;
}

bool host_handshake_recv(int sock, int* rank_out, int32_t* pid_out, int* fd_out,
                         int32_t* flags_out) {
    int32_t msg[4] = {0, 0, 0, 0};
    size_t got = 0;
    while (got < sizeof(msg)) {
        ssize_t n = recv(sock, reinterpret_cast<char*>(msg) + got, sizeof(msg) - got, 0);
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    *rank_out = msg[0];
    *pid_out = msg[1];
    *fd_out = msg[2];
    *flags_out = msg[3];
    return true;
}

HostContainer::HostContainer() = default;

HostContainer::~HostContainer() {
    if (own_ptr_ != nullptr) destroy();
}

void HostContainer::set_error_text(const char* text) {
    if (text == nullptr) {
        error_[0] = '\0';
        return;
    }
    snprintf(error_, sizeof(error_), "%s", text);
}

int HostContainer::init(int rank, int num_ranks, int device_id, size_t num_nvl_bytes,
                       int32_t flags) {
    if (rank < 0 || num_ranks < 2 || num_ranks > kNumMaxNvlPeers || rank >= num_ranks) {
        set_error_text("host container: bad rank/world");
        return 0;
    }
    rank_ = rank;
    num_ranks_ = num_ranks;
    device_id_ = device_id;
    flags_ = flags;
    peer_flags_[rank] = flags;
    nvl_rank_ = rank % kNumMaxNvlPeers;
    num_nvl_ranks_ = num_ranks < kNumMaxNvlPeers ? num_ranks : kNumMaxNvlPeers;
    layout_ = host_layout(num_nvl_bytes);

    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) {
        char buf[512];
        snprintf(buf, sizeof(buf), "host container: cudaSetDevice(%d): %s", device_id,
                 cudaGetErrorString(err));
        set_error_text(buf);
        return 0;
    }

    int fd = -1;
    void* ptr = nullptr;
    if (!vmm_alloc(device_id, layout_.total_bytes, &ptr, &fd)) {
        set_error_text("host container: vmm_alloc failed");
        return 0;
    }
    own_ptr_ = ptr;
    own_fd_ = fd;
    uint8_t* base = static_cast<uint8_t*>(own_ptr_);
    buffer_ptrs_[nvl_rank_] = own_ptr_;
    barrier_signal_ptrs_[nvl_rank_] =
        reinterpret_cast<int*>(base + layout_.barrier_signal_offset);
    buffer_ptrs_gpu_ = reinterpret_cast<void**>(base + layout_.buffer_ptrs_gpu_offset);
    barrier_signal_ptrs_gpu_ =
        reinterpret_cast<int**>(base + layout_.barrier_signal_ptrs_gpu_offset);

    err = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        char buf[512];
        snprintf(buf, sizeof(buf), "host container: cudaStreamCreate: %s", cudaGetErrorString(err));
        set_error_text(buf);
        return 0;
    }
    err = cudaMemsetAsync(barrier_signal_ptrs_[nvl_rank_], 0, layout_.barrier_signal_bytes, stream_);
    if (err != cudaSuccess) {
        set_error_text("host container: memset barrier signals failed");
        return 0;
    }

    err = cudaMalloc(&workspace_, NUM_WORKSPACE_BYTES);
    if (err != cudaSuccess) {
        set_error_text("host container: workspace cudaMalloc failed");
        return 0;
    }
    err = cudaMemsetAsync(workspace_, 0, NUM_WORKSPACE_BYTES, stream_);
    if (err != cudaSuccess) {
        set_error_text("host container: workspace memset failed");
        return 0;
    }

    err = cudaMallocHost(reinterpret_cast<void**>(&moe_recv_counter_host_), sizeof(int),
                         cudaHostAllocMapped);
    if (err != cudaSuccess) {
        set_error_text("host container: cudaMallocHost counter failed");
        return 0;
    }
    *moe_recv_counter_host_ = -1;
    err = cudaHostGetDevicePointer(reinterpret_cast<void**>(&moe_recv_counter_mapped_),
                                   moe_recv_counter_host_, 0);
    if (err != cudaSuccess) {
        set_error_text("host container: cudaHostGetDevicePointer counter failed");
        return 0;
    }

    err = cudaMallocHost(reinterpret_cast<void**>(&moe_recv_expert_counter_host_),
                         sizeof(int) * NUM_MAX_LOCAL_EXPERTS, cudaHostAllocMapped);
    if (err != cudaSuccess) {
        set_error_text("host container: cudaMallocHost expert counter failed");
        return 0;
    }
    for (int i = 0; i < NUM_MAX_LOCAL_EXPERTS; ++i) moe_recv_expert_counter_host_[i] = -1;
    err = cudaHostGetDevicePointer(reinterpret_cast<void**>(&moe_recv_expert_counter_mapped_),
                                   moe_recv_expert_counter_host_, 0);
    if (err != cudaSuccess) {
        set_error_text("host container: cudaHostGetDevicePointer expert counter failed");
        return 0;
    }

    own_mapped_ = true;
    return 1;
}

int HostContainer::exchange(const char* rendezvous_dir) {
    if (!own_mapped_ || own_fd_ < 0) {
        set_error_text("host container: exchange before init");
        return 0;
    }
    if (rendezvous_dir == nullptr) {
        set_error_text("host container: null rendezvous dir");
        return 0;
    }
    int fds[kNumMaxNvlPeers];
    int32_t peer_flags[kNumMaxNvlPeers] = {};
    if (!exchange_pidfd(rank_, num_ranks_, rendezvous_dir,
                        static_cast<int32_t>(getpid()), own_fd_, flags_, fds, peer_flags)) {
        set_error_text("host container: peer fd exchange failed (or the per-rank switch matrix "
                       "differs across the group; IG_EP_AGRS must be identical on all ranks)");
        return 0;
    }
    for (int p = 0; p < num_ranks_; ++p) {
        peer_flags_[p] = peer_flags[p];
        if (peer_flags[p] != flags_) {
            set_error_text("host container: per-rank switch matrix differs across the group");
            return 0;
        }
    }
    flags_consistent_ = true;
    for (int p = 0; p < num_ranks_; ++p) {
        if (p == rank_) continue;
        void* peer = nullptr;
        if (!vmm_open_fd(device_id_, fds[p], layout_.total_bytes, &peer)) {
            char buf[512];
            snprintf(buf, sizeof(buf), "host container: import peer %d failed", p);
            set_error_text(buf);
            return 0;
        }
        buffer_ptrs_[p] = peer;
        barrier_signal_ptrs_[p] =
            reinterpret_cast<int*>(static_cast<uint8_t*>(peer) + layout_.barrier_signal_offset);
    }
    return 1;
}

int HostContainer::sync(const char* rendezvous_dir) {
    if (ready_) {
        set_error_text("host container: already synced");
        return 0;
    }
    if (!exchange(rendezvous_dir)) return 0;

    cudaError_t err = cudaMemcpy(buffer_ptrs_gpu_, buffer_ptrs_,
                                 sizeof(void*) * kNumMaxNvlPeers, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        set_error_text("host container: copy buffer ptrs failed");
        return 0;
    }
    err = cudaMemcpy(barrier_signal_ptrs_gpu_, barrier_signal_ptrs_,
                     sizeof(int*) * kNumMaxNvlPeers, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        set_error_text("host container: copy barrier signal ptrs failed");
        return 0;
    }
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        set_error_text("host container: sync device failed");
        return 0;
    }
    ready_ = true;
    return 1;
}

int HostContainer::barrier(cudaStream_t stream) {
    if (!own_mapped_) {
        set_error_text("host container: barrier before init");
        return 0;
    }
    deep_ep::intranode::barrier(barrier_signal_ptrs_gpu_, nvl_rank_, num_nvl_ranks_, stream);
    return 1;
}

int HostContainer::destroy() {
    if (own_ptr_ == nullptr) return 1; /* already destroyed */
    if (ready_) {
        barrier(stream_);
    }
    cudaDeviceSynchronize();

    for (int p = 0; p < num_ranks_; ++p) {
        if (p == rank_) continue;
        if (buffer_ptrs_[p] != nullptr) {
            vmm_close(buffer_ptrs_[p], layout_.total_bytes);
            buffer_ptrs_[p] = nullptr;
        }
    }
    if (own_ptr_ != nullptr) {
        vmm_close(own_ptr_, layout_.total_bytes);
        own_ptr_ = nullptr;
    }
    if (workspace_ != nullptr) {
        cudaFree(workspace_);
        workspace_ = nullptr;
    }
    if (moe_recv_counter_host_ != nullptr) {
        cudaFreeHost(moe_recv_counter_host_);
        moe_recv_counter_host_ = nullptr;
    }
    if (moe_recv_expert_counter_host_ != nullptr) {
        cudaFreeHost(moe_recv_expert_counter_host_);
        moe_recv_expert_counter_host_ = nullptr;
    }
    if (stream_ != nullptr) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    ready_ = false;
    own_mapped_ = false;
    return 1;
}

} // namespace deep_ep_a1
