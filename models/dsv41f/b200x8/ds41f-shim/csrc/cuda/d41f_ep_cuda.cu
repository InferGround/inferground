/* d41f_ep_cuda.cu - the cudaIpc body of the EP transport, and the dispatch /
 * combine row kernels.
 *
 * What this file is
 * -----------------
 * The device EP transport of the 8-GPU port: an early feasibility check established that neither of the two
 * reusable transports is available here (DeepEP's kernels need the unshipped
 * host Buffer class; NVSHMEM has no headers on the node), so the transport is
 * cudaIpc/P2P over one segment per rank, and the pointer array the port's
 * mega-MoE ABI calls `sym_buffer_ptrs` is built by opening all eight segments
 * and indexing them by rank.
 *
 * The host orchestration (validation, the routing exchange, the receive plan,
 * the barriers) is in csrc/d41f_ep_ops.cpp and is shared with the host body.
 * This file supplies only what needs a device: allocate/free with cudaMalloc,
 * produce/open/release an IPC handle, peer-copy, and the row kernels. That
 * split is what makes the GPU-free proof meaningful: the same plan, the same
 * exchange and the same row-address helpers run in both bodies, so the only
 * untested part is the CUDA API surface itself.
 *
 * What is deliberately slow
 * -------------------------
 * The row kernels are one block per (token, slot) and one block per
 * (source rank, token) key, copying scalar f32. combine's scatter is
 * O(keys * expanded rows) because it re-derives each key's row list from the
 * row metadata instead of having dispatch build a compact index. The device transport is a
 * correctness skeleton (the plan says "it does not have to be fast"); stage 3
 * replaces the copy with a device-side all-to-all and a compact index.
 *
 * Fixed points that must not drift
 * -------------------------------
 *   * A rank's expanded row r is at ptrs[rank] + layout.data_offset +
 *     r*layout.row_stride, and its metadata at meta_offset + r*meta_stride.
 *     Both come from d41f_ep_row_ptr / d41f_ep_meta_ptr in the shared header --
 *     the same functions the host body uses.
 *   * Row order within a local expert is (src_token_global, slot) ascending,
 *     which is what the sender's ordinal means; combine's partial sums rows in
 *     ascending row index, which is the same order.
 *   * The reduction is a plain add: no multiply appears in combine, so no FMA
 *     contraction can change the last bits relative to the f32 reference.
 */
#define D41F_EP_DEVICE 1

#include <cuda.h>
#include <cuda_runtime.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <map>
#include <mutex>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "d41f_abi.h"
#include "d41f_abi_ep.h"
#include "d41f_ep_internal.h"
#include "d41f_internal.h"

namespace {

constexpr int32_t kThreads = 256;

int32_t fail(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

int32_t cuda_fail(int32_t code, const char *what, cudaError_t error) {
    return fail(code, "EP transport: %s failed: %s (device status %d)", what,
                cudaGetErrorString(error), (int)error);
}

/* The cudaIpc handle payload. The device ordinal is carried alongside the
 * 64-byte handle so the opener can enable peer access to the right device:
 * cudaIpcOpenMemHandle does not report which device a handle belongs to, and
 * cudaPointerGetAttributes on the mapped pointer reports the importing device
 * rather than the exporting one, so this ordinal is the only source for the
 * peer's device. The build-time rule that makes it trustworthy is
 * d41f_ep_handle_device_check (d41f_ep_internal.h). */
typedef struct cuda_peer_handle {
    int32_t device;
    int32_t reserved;
    uint8_t handle[64];
} cuda_peer_handle;

/* --- cuMem VMM segments (DS41F_EP_VMM=1) -----------------------------------
 *
 * DeepInfer's MegaMoE buffer is torch symmetric memory: cuMemCreate'd physical
 * memory exported as a shareable handle and cuMemMap'ped into every peer. This
 * body builds the segments the same way instead of cudaMalloc + cudaIpc. The
 * exporter keeps a POSIX file descriptor open; a peer takes a duplicate with
 * pidfd_getfd (the job supervisor is every rank's parent, and PR_SET_PTRACER
 * grants it and its descendants that access), imports it and maps it.
 * Off by default: the cudaIpc body above is the delivered path. */

bool vmm_enabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("DS41F_EP_VMM");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

constexpr int32_t kVmmMagic = 0x564d4d31; /* "VMM1" */

struct VmmMapping {
    CUmemGenericAllocationHandle handle;
    size_t size;
    int exported_fd;
};

std::mutex &vmm_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::map<uintptr_t, VmmMapping> &vmm_mappings() {
    static std::map<uintptr_t, VmmMapping> mappings;
    return mappings;
}

/* The device payload, sized like cuda_peer_handle so the shared exchange and its
 * length check are unchanged: `reserved` carries the magic, and the 64-byte
 * handle area carries (pid, fd, size). */
typedef struct vmm_peer_payload {
    int32_t pid;
    int32_t fd;
    int64_t size;
    uint8_t unused[48];
} vmm_peer_payload;

int32_t cu_fail(int32_t code, const char *what, CUresult result) {
    const char *text = nullptr;
    cuGetErrorString(result, &text);
    return fail(code, "EP transport (VMM): %s failed: %s (%d)", what, text ? text : "?",
                (int)result);
}

CUmemAllocationProp vmm_prop(int device) {
    CUmemAllocationProp prop;
    std::memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    return prop;
}

/* Reserve, map and grant this device read/write access to `size` bytes of `handle`. */
int32_t vmm_map_local(CUmemGenericAllocationHandle handle, size_t size, size_t alignment,
                      void **base) {
    int device = -1;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaGetDevice", error);
    }
    CUdeviceptr ptr = 0;
    CUresult result = cuMemAddressReserve(&ptr, size, alignment, 0, 0);
    if (result != CUDA_SUCCESS) {
        return cu_fail(D41F_ERR_BACKEND, "cuMemAddressReserve", result);
    }
    result = cuMemMap(ptr, size, 0, handle, 0);
    if (result != CUDA_SUCCESS) {
        cuMemAddressFree(ptr, size);
        return cu_fail(D41F_ERR_BACKEND, "cuMemMap", result);
    }
    CUmemAccessDesc access;
    std::memset(&access, 0, sizeof(access));
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    result = cuMemSetAccess(ptr, size, &access, 1);
    if (result != CUDA_SUCCESS) {
        cuMemUnmap(ptr, size);
        cuMemAddressFree(ptr, size);
        return cu_fail(D41F_ERR_BACKEND, "cuMemSetAccess", result);
    }
    *base = reinterpret_cast<void *>(ptr);
    return D41F_OK;
}

int32_t vmm_segment_alloc(int64_t bytes, void **base) {
    int device = -1;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaGetDevice", error);
    }
    const CUmemAllocationProp prop = vmm_prop(device);
    size_t granularity = 0;
    CUresult result = cuMemGetAllocationGranularity(&granularity, &prop,
                                                    CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
    if (result != CUDA_SUCCESS || granularity == 0) {
        return cu_fail(D41F_ERR_BACKEND, "cuMemGetAllocationGranularity", result);
    }
    const size_t size = ((size_t)bytes + granularity - 1) / granularity * granularity;
    CUmemGenericAllocationHandle handle = 0;
    result = cuMemCreate(&handle, size, &prop, 0);
    if (result != CUDA_SUCCESS) {
        return cu_fail(D41F_ERR_BACKEND, "cuMemCreate", result);
    }
    void *mapped = nullptr;
    const int32_t status = vmm_map_local(handle, size, granularity, &mapped);
    if (status != D41F_OK) {
        cuMemRelease(handle);
        return status;
    }
    /* Peers duplicate the exported descriptor with pidfd_getfd; Yama scope 1 lets
     * the supervisor and its descendants (the sibling ranks) do so. */
    if (prctl(PR_SET_PTRACER, getppid(), 0, 0, 0) != 0) {
        return fail(D41F_ERR_BACKEND, "EP transport (VMM): PR_SET_PTRACER failed: errno %d",
                    errno);
    }
    std::lock_guard<std::mutex> lock(vmm_mutex());
    vmm_mappings()[reinterpret_cast<uintptr_t>(mapped)] = VmmMapping{handle, size, -1};
    *base = mapped;
    return D41F_OK;
}

int32_t vmm_handle_get(const void *base, uint8_t *blob, int32_t *blob_len) {
    std::lock_guard<std::mutex> lock(vmm_mutex());
    auto found = vmm_mappings().find(reinterpret_cast<uintptr_t>(base));
    if (found == vmm_mappings().end()) {
        return fail(D41F_ERR_INVALID, "EP transport (VMM): handle_get for an unknown segment");
    }
    if (found->second.exported_fd < 0) {
        int fd = -1;
        const CUresult result = cuMemExportToShareableHandle(
            &fd, found->second.handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
        if (result != CUDA_SUCCESS) {
            return cu_fail(D41F_ERR_BACKEND, "cuMemExportToShareableHandle", result);
        }
        found->second.exported_fd = fd;
    }
    int device = -1;
    const cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaGetDevice", error);
    }
    cuda_peer_handle payload;
    std::memset(&payload, 0, sizeof(payload));
    payload.device = device;
    payload.reserved = kVmmMagic;
    vmm_peer_payload peer;
    std::memset(&peer, 0, sizeof(peer));
    peer.pid = (int32_t)getpid();
    peer.fd = found->second.exported_fd;
    peer.size = (int64_t)found->second.size;
    static_assert(sizeof(peer) == sizeof(payload.handle), "VMM payload must fill the handle area");
    std::memcpy(payload.handle, &peer, sizeof(peer));
    const int32_t length = (int32_t)sizeof(payload);
    std::memcpy(blob, &length, sizeof(length));
    std::memcpy(blob + sizeof(length), &payload, sizeof(payload));
    *blob_len = length;
    return D41F_OK;
}

int32_t vmm_handle_open(const cuda_peer_handle &payload, int64_t bytes, void **ptr) {
    if (payload.reserved != kVmmMagic) {
        return fail(D41F_ERR_INVALID,
                    "EP transport (VMM): the peer published a cudaIpc handle; every rank needs "
                    "the same DS41F_EP_VMM");
    }
    vmm_peer_payload peer;
    std::memcpy(&peer, payload.handle, sizeof(peer));
    if (peer.size < bytes) {
        return fail(D41F_ERR_INVALID, "EP transport (VMM): peer segment is %lld bytes, need %lld",
                    (long long)peer.size, (long long)bytes);
    }
    const int pidfd = (int)syscall(SYS_pidfd_open, peer.pid, 0);
    if (pidfd < 0) {
        return fail(D41F_ERR_BACKEND, "EP transport (VMM): pidfd_open(%d) failed: errno %d",
                    (int)peer.pid, errno);
    }
    const int local = (int)syscall(SYS_pidfd_getfd, pidfd, peer.fd, 0);
    const int getfd_errno = errno;
    close(pidfd);
    if (local < 0) {
        return fail(D41F_ERR_BACKEND,
                    "EP transport (VMM): pidfd_getfd(pid %d, fd %d) failed: errno %d",
                    (int)peer.pid, (int)peer.fd, getfd_errno);
    }
    CUmemGenericAllocationHandle handle = 0;
    CUresult result = cuMemImportFromShareableHandle(
        &handle, reinterpret_cast<void *>((uintptr_t)local), CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    close(local);
    if (result != CUDA_SUCCESS) {
        return cu_fail(D41F_ERR_BACKEND, "cuMemImportFromShareableHandle", result);
    }
    const CUmemAllocationProp prop = vmm_prop(payload.device);
    size_t granularity = 0;
    result = cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
    if (result != CUDA_SUCCESS || granularity == 0) {
        cuMemRelease(handle);
        return cu_fail(D41F_ERR_BACKEND, "cuMemGetAllocationGranularity", result);
    }
    void *mapped = nullptr;
    const int32_t status = vmm_map_local(handle, (size_t)peer.size, granularity, &mapped);
    if (status != D41F_OK) {
        cuMemRelease(handle);
        return status;
    }
    std::lock_guard<std::mutex> lock(vmm_mutex());
    vmm_mappings()[reinterpret_cast<uintptr_t>(mapped)] = VmmMapping{handle, (size_t)peer.size, -1};
    *ptr = mapped;
    return D41F_OK;
}

/* Unmap and release a segment or peer mapping this body created. */
int32_t vmm_release(void *base) {
    VmmMapping mapping;
    {
        std::lock_guard<std::mutex> lock(vmm_mutex());
        auto found = vmm_mappings().find(reinterpret_cast<uintptr_t>(base));
        if (found == vmm_mappings().end()) {
            return fail(D41F_ERR_INVALID, "EP transport (VMM): release of an unknown mapping");
        }
        mapping = found->second;
        vmm_mappings().erase(found);
    }
    const CUdeviceptr ptr = reinterpret_cast<CUdeviceptr>(base);
    CUresult result = cuMemUnmap(ptr, mapping.size);
    if (result == CUDA_SUCCESS) result = cuMemAddressFree(ptr, mapping.size);
    if (result == CUDA_SUCCESS) result = cuMemRelease(mapping.handle);
    if (mapping.exported_fd >= 0) close(mapping.exported_fd);
    return result == CUDA_SUCCESS ? D41F_OK : cu_fail(D41F_ERR_BACKEND, "cuMem release", result);
}

/* --- backend operations -------------------------------------------------- */

int32_t ep_select_device(int32_t device) {
    if (device < 0) {
        return D41F_OK;
    }
    cudaError_t error = cudaSetDevice(device);
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaSetDevice", error);
    }
    int32_t current = -1;
    error = cudaGetDevice(&current);
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaGetDevice", error);
    }
    if (current != device) {
        return fail(D41F_ERR_BACKEND, "EP transport: asked for device %d and got %d", (int)device,
                    (int)current);
    }
    return D41F_OK;
}

int32_t ep_segment_alloc(const char *session_dir, int32_t rank, int64_t bytes, void **base) {
    (void)session_dir;
    (void)rank;
    if (base == nullptr || bytes <= 0) {
        return fail(D41F_ERR_INVALID, "EP transport: cuda segment_alloc with %lld bytes",
                    (long long)bytes);
    }
    if (vmm_enabled()) {
        return vmm_segment_alloc(bytes, base);
    }
    void *device_base = nullptr;
    const cudaError_t error = cudaMalloc(&device_base, (size_t)bytes);
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaMalloc", error);
    }
    *base = device_base;
    return D41F_OK;
}

int32_t ep_segment_free(void *base, int64_t bytes) {
    (void)bytes;
    if (base == nullptr) {
        return D41F_OK;
    }
    if (vmm_enabled()) {
        return vmm_release(base);
    }
    const cudaError_t error = cudaFree(base);
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaFree", error);
    }
    return D41F_OK;
}

int32_t ep_handle_get(const void *base, int64_t bytes, int32_t rank, uint8_t *blob,
                      int32_t blob_cap, int32_t *blob_len) {
    (void)bytes;
    if (base == nullptr || blob == nullptr || blob_len == nullptr ||
        blob_cap < (int32_t)sizeof(cuda_peer_handle) + 4) {
        return fail(D41F_ERR_INVALID, "EP transport: cuda handle_get buffer is %d bytes, needs %d",
                    (int)blob_cap, (int32_t)sizeof(cuda_peer_handle) + 4);
    }
    if (vmm_enabled()) {
        return vmm_handle_get(base, blob, blob_len);
    }
    /* The device this handle names must be the device the segment was allocated
     * on, and the two numbers are both measurable here, where the handle is
     * built: cudaPointerGetAttributes reports where cudaMalloc put the segment,
     * cudaGetDevice reports what this process believes. A handle built from the
     * second alone would publish the process's state as if it were the
     * allocation's, which is the class of defect this check turns into a named
     * failure at the publisher instead of a peer's refusal later. */
    cudaPointerAttributes allocated;
    std::memset(&allocated, 0, sizeof(allocated));
    cudaError_t error = cudaPointerGetAttributes(&allocated, base);
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaPointerGetAttributes(segment)", error);
    }
    if (allocated.type != cudaMemoryTypeDevice) {
        return fail(D41F_ERR_BACKEND,
                    "EP transport: rank %d's segment has memory type %d, not device memory",
                    (int)rank, (int)allocated.type);
    }
    int32_t device = -1;
    error = cudaGetDevice(&device);
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaGetDevice", error);
    }
    const int32_t placed = (int32_t)allocated.device;
    const int32_t status = d41f_ep_handle_device_check(device, placed);
    if (status != D41F_OK) {
        return status;
    }
    cuda_peer_handle payload;
    std::memset(&payload, 0, sizeof(payload));
    payload.device = placed;
    error = cudaIpcGetMemHandle(reinterpret_cast<cudaIpcMemHandle_t *>(payload.handle),
                                const_cast<void *>(base));
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaIpcGetMemHandle", error);
    }
    const int32_t length = (int32_t)sizeof(payload);
    std::memcpy(blob, &length, sizeof(length));
    std::memcpy(blob + sizeof(length), &payload, sizeof(payload));
    *blob_len = length;
    return D41F_OK;
}

int32_t ep_handle_open(const char *session_dir, const uint8_t *blob, int32_t blob_len,
                       int64_t bytes, void **ptr) {
    (void)session_dir;
    if (blob == nullptr || ptr == nullptr || blob_len != (int32_t)sizeof(cuda_peer_handle)) {
        return fail(D41F_ERR_INVALID,
                    "EP transport: cuda handle is %d bytes, expected %d; the peer published a "
                    "handle from another transport",
                    (int)blob_len, (int32_t)sizeof(cuda_peer_handle));
    }
    cuda_peer_handle payload;
    std::memcpy(&payload, blob, sizeof(payload));
    if (vmm_enabled()) {
        return vmm_handle_open(payload, bytes, ptr);
    }
    /* Peer access is enabled explicitly rather than left to the lazy flag, so a
     * topology that does not support it fails here with the device ordinal in
     * the message instead of at the first store. Already-enabled is success. */
    const cudaError_t peer = cudaDeviceEnablePeerAccess(payload.device, 0);
    if (peer != cudaSuccess && peer != cudaErrorPeerAccessAlreadyEnabled) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaDeviceEnablePeerAccess", peer);
    }
    void *mapped = nullptr;
    const cudaError_t error = cudaIpcOpenMemHandle(
        &mapped, *reinterpret_cast<const cudaIpcMemHandle_t *>(payload.handle),
        cudaIpcMemLazyEnablePeerAccess);
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaIpcOpenMemHandle", error);
    }
    cudaPointerAttributes attributes;
    std::memset(&attributes, 0, sizeof(attributes));
    const cudaError_t described = cudaPointerGetAttributes(&attributes, mapped);
    if (described != cudaSuccess) {
        cudaIpcCloseMemHandle(mapped);
        return cuda_fail(D41F_ERR_BACKEND, "cudaPointerGetAttributes", described);
    }
    if (attributes.type != cudaMemoryTypeDevice) {
        cudaIpcCloseMemHandle(mapped);
        return fail(D41F_ERR_BACKEND,
                    "EP transport: the handle of a peer on device %d mapped memory of type %d, "
                    "not device memory",
                    (int)payload.device, (int)attributes.type);
    }
    int32_t current = -1;
    const cudaError_t current_error = cudaGetDevice(&current);
    if (current_error != cudaSuccess) {
        cudaIpcCloseMemHandle(mapped);
        return cuda_fail(D41F_ERR_BACKEND, "cudaGetDevice", current_error);
    }
    /* The two device numbers are judged by the shared rule, not compared here:
     * the handle names the exporter's device, while an IPC-mapped pointer is
     * attributed to the context that mapped it in this process. See
     * d41f_ep_mapping_device_check for why those are different quantities. */
    const int32_t status =
        d41f_ep_mapping_device_check((int32_t)attributes.device, payload.device, current);
    if (status != D41F_OK) {
        cudaIpcCloseMemHandle(mapped);
        return status;
    }
    *ptr = mapped;
    return D41F_OK;
}

int32_t ep_handle_close(void *ptr, int64_t bytes) {
    (void)bytes;
    if (ptr == nullptr) {
        return D41F_OK;
    }
    if (vmm_enabled()) {
        return vmm_release(ptr);
    }
    const cudaError_t error = cudaIpcCloseMemHandle(ptr);
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaIpcCloseMemHandle", error);
    }
    return D41F_OK;
}

int32_t ep_read_i64(const void *src, int64_t count, int64_t *dst) {
    if (src == nullptr || dst == nullptr || count < 0) {
        return fail(D41F_ERR_INVALID, "EP transport: read_i64 with a null pointer");
    }
    const cudaError_t error =
        cudaMemcpy(dst, src, (size_t)count * sizeof(int64_t), cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaMemcpy(device->host, topk_idx)", error);
    }
    return D41F_OK;
}

int32_t ep_copy_to_segment(void *dst, const void *src, int64_t bytes) {
    if (src == nullptr || (dst == nullptr && bytes > 0)) {
        return fail(D41F_ERR_INVALID, "EP transport: copy_to_segment with a null pointer");
    }
    const cudaError_t error = cudaMemcpy(dst, src, (size_t)bytes, cudaMemcpyHostToDevice);
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaMemcpy(host->segment)", error);
    }
    return D41F_OK;
}

int32_t ep_copy_from_segment(void *dst, const void *src, int64_t bytes) {
    if (dst == nullptr || src == nullptr) {
        return fail(D41F_ERR_INVALID, "EP transport: copy_from_segment with a null pointer");
    }
    const cudaError_t error = cudaMemcpy(dst, src, (size_t)bytes, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaMemcpy(segment->host)", error);
    }
    return D41F_OK;
}

int32_t ep_sync(void *stream) {
    cudaError_t error;
    if (stream == nullptr) {
        error = cudaDeviceSynchronize();
    } else {
        error = cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream));
    }
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "stream synchronize", error);
    }
    return D41F_OK;
}

/* --- pattern kernels ----------------------------------------------------- */

__global__ void pattern_fill_kernel(uint64_t *words, int64_t count, int32_t rank, int32_t round) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (int64_t)gridDim.x * blockDim.x) {
        words[i] = d41f_ep_pattern_word(rank, round, i);
    }
}

__global__ void pattern_check_kernel(const uint64_t *words, int64_t count, int32_t rank,
                                     int32_t round, unsigned long long *first_bad) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (int64_t)gridDim.x * blockDim.x) {
        if (words[i] != d41f_ep_pattern_word(rank, round, i)) {
            atomicMin(first_bad, (unsigned long long)i);
        }
    }
}

int32_t ep_pattern_fill(void *base, int64_t bytes, int32_t rank, int32_t round) {
    if (base == nullptr || bytes <= 0 || bytes % 8 != 0) {
        return fail(D41F_ERR_INVALID,
                    "EP transport: segment of %lld bytes is not a whole number of 8-byte words",
                    (long long)bytes);
    }
    const int64_t words = bytes / 8;
    int32_t blocks = (int32_t)((words + kThreads - 1) / kThreads);
    if (blocks > 65535) {
        blocks = 65535;
    }
    pattern_fill_kernel<<<blocks, kThreads>>>(static_cast<uint64_t *>(base), words, rank, round);
    return ep_sync(nullptr);
}

int32_t ep_pattern_check(const int64_t *ptrs, int32_t num_ranks, int64_t bytes, int32_t round,
                         int32_t *bad_rank, int64_t *bad_offset, uint64_t *expected,
                         uint64_t *actual) {
    if (ptrs == nullptr || bad_rank == nullptr || bad_offset == nullptr || expected == nullptr ||
        actual == nullptr) {
        return fail(D41F_ERR_INVALID, "EP transport: pattern_check with a null pointer");
    }
    *bad_rank = -1;
    *bad_offset = -1;
    unsigned long long *device_bad = nullptr;
    cudaError_t error = cudaMalloc(&device_bad, sizeof(unsigned long long));
    if (error != cudaSuccess) {
        return cuda_fail(D41F_ERR_BACKEND, "cudaMalloc(pattern check)", error);
    }
    const int64_t words = bytes / 8;
    int32_t blocks = (int32_t)((words + kThreads - 1) / kThreads);
    if (blocks > 65535) {
        blocks = 65535;
    }
    int32_t status = D41F_OK;
    for (int32_t rank = 0; rank < num_ranks && status == D41F_OK; ++rank) {
        error = cudaMemset(device_bad, 0xFF, sizeof(unsigned long long));
        if (error != cudaSuccess) {
            status = cuda_fail(D41F_ERR_BACKEND, "cudaMemset(pattern check)", error);
            break;
        }
        pattern_check_kernel<<<blocks, kThreads>>>((const uint64_t *)(uintptr_t)ptrs[rank], words,
                                                   rank, round, device_bad);
        status = ep_sync(nullptr);
        if (status != D41F_OK) {
            break;
        }
        unsigned long long first = 0;
        error = cudaMemcpy(&first, device_bad, sizeof(first), cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) {
            status = cuda_fail(D41F_ERR_BACKEND, "cudaMemcpy(pattern check)", error);
            break;
        }
        if (first != ~0ULL) {
            uint64_t word = 0;
            error = cudaMemcpy(&word, (const uint64_t *)(uintptr_t)ptrs[rank] + first,
                               sizeof(word), cudaMemcpyDeviceToHost);
            if (error != cudaSuccess) {
                status = cuda_fail(D41F_ERR_BACKEND, "cudaMemcpy(pattern word)", error);
                break;
            }
            *bad_rank = rank;
            *bad_offset = (int64_t)first * 8;
            *expected = d41f_ep_pattern_word(rank, round, (int64_t)first);
            *actual = word;
            status = D41F_ERR_BACKEND;
        }
    }
    cudaFree(device_bad);
    return status;
}

/* --- dispatch / combine kernels ------------------------------------------ */

__global__ void dispatch_kernel(const int64_t *ptrs, d41f_ep_layout layout, const float *x,
                                const int64_t *topk_idx, const float *topk_weights, int32_t rank,
                                int32_t num_tokens, int32_t num_topk) {
    const int32_t item = (int32_t)blockIdx.x;
    if (item >= num_tokens * num_topk) {
        return;
    }
    const int64_t my_base = ptrs[rank];
    const int32_t *plan_dst = (const int32_t *)(uintptr_t)(my_base + layout.plan_dst_offset);
    const int32_t *plan_row = (const int32_t *)(uintptr_t)(my_base + layout.plan_row_offset);
    const int32_t dst = plan_dst[item];
    if (dst < 0) {
        return;
    }
    const int32_t row = plan_row[item];
    const int32_t token = item / num_topk;
    const int32_t slot = item % num_topk;
    const int64_t dst_base = ptrs[dst];
    if (threadIdx.x == 0) {
        d41f_ep_row_meta *meta =
            (d41f_ep_row_meta *)(uintptr_t)d41f_ep_meta_ptr(dst_base, &layout, row);
        d41f_ep_meta_store(meta, &layout, rank, token, slot, (int32_t)topk_idx[item],
                           topk_weights[item]);
    }
    float *dst_row = (float *)(uintptr_t)d41f_ep_row_ptr(dst_base, &layout, row);
    const float *src_row = x + (int64_t)token * layout.hidden;
    for (int32_t h = (int32_t)threadIdx.x; h < (int32_t)layout.hidden; h += (int32_t)blockDim.x) {
        dst_row[h] = src_row[h];
    }
}

__global__ void combine_clear_kernel(int64_t flags_base, int32_t slots) {
    int32_t *flags = (int32_t *)(uintptr_t)flags_base;
    for (int32_t i = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x); i < slots;
         i += (int32_t)(gridDim.x * blockDim.x)) {
        flags[i] = 0;
    }
}

__global__ void combine_scatter_kernel(const int64_t *ptrs, d41f_ep_layout layout,
                                       const float *expert_out, int32_t rank) {
    /* One block per (source rank, source token) key. The key's partial is the
     * sum of its rows on this rank in expanded order -- local expert ascending,
     * then that expert's rows in ascending slot -- and the result goes into the
     * source rank's segment at [token][this rank]; only this rank writes that
     * slot, so no atomics and no ordering race.
     *
     * The loop is bounded by the header's counts/offsets, NOT by total_rows.
     * Alignment padding sits between experts and its metadata is never written
     * by dispatch, so a scan over every row would read stale bytes and could
     * add a previous dispatch's row to this token's partial. The host body has
     * always iterated counts/offsets; this kernel now does the same, and the
     * two bodies differ only in who executes the loop. */
    const int32_t key = (int32_t)blockIdx.x;
    const int32_t src = key / (int32_t)layout.max_tokens_per_rank;
    const int32_t token = key % (int32_t)layout.max_tokens_per_rank;
    if (src >= (int32_t)layout.num_ranks) {
        return;
    }
    const int64_t my_base = ptrs[rank];
    const int32_t *counts = (const int32_t *)(uintptr_t)(my_base + layout.counts_offset);
    const int32_t *offsets = (const int32_t *)(uintptr_t)(my_base + layout.offsets_offset);
    const int32_t local_experts = (int32_t)layout.num_local_experts;
    bool has_rows = false;
    for (int32_t h = (int32_t)threadIdx.x; h < (int32_t)layout.hidden;
         h += (int32_t)blockDim.x) {
        float acc = 0.0f;
        bool mine = false;
        for (int32_t expert = 0; expert < local_experts; ++expert) {
            const int32_t count = counts[expert];
            const int32_t start = offsets[expert];
            for (int32_t slot = 0; slot < count; ++slot) {
                const int32_t row = start + slot;
                const d41f_ep_row_meta *meta =
                    (const d41f_ep_row_meta *)(uintptr_t)d41f_ep_meta_ptr(my_base, &layout, row);
                if ((int32_t)meta->src_rank != src || (int32_t)meta->token != token) {
                    continue;
                }
                const float *values;
                if (expert_out != nullptr) {
                    values = expert_out + (int64_t)row * layout.hidden;
                } else {
                    values = (const float *)(uintptr_t)d41f_ep_row_ptr(my_base, &layout, row);
                }
                acc = D41F_EP_ADD(acc, values[h]);
                mine = true;
            }
        }
        if (mine) {
            float *partial = (float *)(uintptr_t)d41f_ep_combine_ptr(ptrs[src], &layout, token,
                                                                     rank);
            partial[h] = acc;
            has_rows = true;
        }
    }
    if (threadIdx.x == 0 && has_rows) {
        int32_t *flag =
            (int32_t *)(uintptr_t)d41f_ep_combine_flag_ptr(ptrs[src], &layout, token, rank);
        *flag = 1;
    }
}

__global__ void combine_reduce_kernel(int64_t my_base, d41f_ep_layout layout, const float *bias,
                                      float *y, int32_t num_tokens) {
    const int32_t token = (int32_t)blockIdx.x;
    if (token >= num_tokens) {
        return;
    }
    const int32_t *flags = (const int32_t *)(uintptr_t)(my_base + layout.combine_flags_offset);
    for (int32_t h = (int32_t)threadIdx.x; h < (int32_t)layout.hidden;
         h += (int32_t)blockDim.x) {
        y[(int64_t)token * layout.hidden + h] =
            d41f_ep_reduce_element(my_base, &layout, flags, bias, token, h);
    }
}

int32_t ep_dispatch_rows(const d41f_ep_backend *self, const d41f_ep_dispatch_job *job,
                         void *stream) {
    (void)self;
    if (job->num_tokens <= 0 || job->num_topk <= 0) {
        return fail(D41F_ERR_INVALID, "EP transport: dispatch with %d tokens and %d top-k",
                    (int)job->num_tokens, (int)job->num_topk);
    }
    const int32_t blocks = job->num_tokens * job->num_topk;
    dispatch_kernel<<<blocks, kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        job->ptrs, job->layout, job->x, job->topk_idx, job->topk_weights, job->rank,
        job->num_tokens, job->num_topk);
    return ep_sync(stream);
}

int32_t ep_combine_clear(const d41f_ep_backend *self, const d41f_ep_combine_job *job) {
    (void)self;
    const int64_t slots =
        job->layout.max_tokens_per_rank * job->layout.num_ranks;
    if (slots <= 0 || slots > 0x7FFFFFFF) {
        return fail(D41F_ERR_INVALID, "EP transport: combine flag region has %lld slots",
                    (long long)slots);
    }
    const int32_t blocks = (int32_t)((slots + kThreads - 1) / kThreads);
    combine_clear_kernel<<<blocks, kThreads>>>(
        job->ptrs[job->rank] + job->layout.combine_flags_offset, (int32_t)slots);
    return ep_sync(nullptr);
}

int32_t ep_combine_scatter(const d41f_ep_backend *self, const d41f_ep_combine_job *job,
                           void *stream) {
    (void)self;
    const int32_t blocks =
        (int32_t)(job->layout.num_ranks * job->layout.max_tokens_per_rank);
    if (blocks <= 0) {
        return fail(D41F_ERR_INVALID, "EP transport: combine has no keys");
    }
    combine_scatter_kernel<<<blocks, kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        job->ptrs, job->layout, job->expert_out, job->rank);
    return ep_sync(stream);
}

int32_t ep_combine_reduce(const d41f_ep_backend *self, const d41f_ep_combine_job *job,
                          void *stream) {
    (void)self;
    combine_reduce_kernel<<<job->num_tokens, kThreads, 0,
                            reinterpret_cast<cudaStream_t>(stream)>>>(
        job->ptrs[job->rank], job->layout, job->bias, job->y, job->num_tokens);
    return ep_sync(stream);
}

const d41f_ep_backend kCudaBackend = {
    D41F_EP_MODE_CUDA_IPC,
    ep_select_device,
    ep_segment_alloc,
    ep_segment_free,
    ep_handle_get,
    ep_handle_open,
    ep_handle_close,
    ep_read_i64,
    ep_copy_to_segment,
    ep_copy_from_segment,
    ep_sync,
    ep_pattern_fill,
    ep_pattern_check,
    ep_dispatch_rows,
    ep_combine_clear,
    ep_combine_scatter,
    ep_combine_reduce,
};

} // namespace

const d41f_ep_backend *d41f_ep_cuda_backend(void) { return &kCudaBackend; }

/* The only definitions of these entries in a build that compiles this file.
 * build.rs passes -DD41F_EP_DEVICE=1 to the C++ translation units in that case,
 * so csrc/d41f_ep_ops.cpp defines neither a host body nor a refusal. */

extern "C" int32_t d41f_ep_peer_mode(void) { return D41F_EP_MODE_CUDA_IPC; }

extern "C" int32_t d41f_ep_peer_create(const d41f_ep_peer_config *config,
                                       d41f_ep_peer_set *out) {
    return d41f_ep_int_peer_create(d41f_ep_cuda_backend(), config, 0, out);
}

extern "C" int32_t d41f_ep_peer_create_sized(const d41f_ep_peer_config *config,
                                             int64_t segment_bytes, d41f_ep_peer_set *out) {
    return d41f_ep_int_peer_create(d41f_ep_cuda_backend(), config, segment_bytes, out);
}

extern "C" int32_t d41f_ep_peer_destroy(d41f_ep_peer_set *set) {
    return d41f_ep_int_peer_destroy(d41f_ep_cuda_backend(), set);
}

extern "C" int32_t d41f_ep_peer_barrier(d41f_ep_peer_set *set, const char *phase) {
    return d41f_ep_int_barrier(d41f_ep_cuda_backend(), set, phase);
}

extern "C" int32_t d41f_ep_peer_selftest(d41f_ep_peer_set *set, int32_t rounds) {
    return d41f_ep_int_selftest(d41f_ep_cuda_backend(), set, rounds);
}

extern "C" int32_t d41f_ep_dispatch(const d41f_ep_dispatch_args *args, void *stream) {
    return d41f_ep_int_dispatch(d41f_ep_cuda_backend(),
                                const_cast<d41f_ep_dispatch_args *>(args), stream);
}

extern "C" int32_t d41f_ep_combine(const d41f_ep_combine_args *args, void *stream) {
    return d41f_ep_int_combine(d41f_ep_cuda_backend(),
                               const_cast<d41f_ep_combine_args *>(args), stream);
}
