/* Cold-path CUDA VMM for rank-ordered direct-peer MegaMoE buffers. */
#include "native-megamoe-abi.h"

#include <cuda.h>
#include <array>
#include <cstdio>
#include <limits>
#include <new>

namespace {
thread_local char error[384];

int fail(const char* operation, CUresult code = CUDA_SUCCESS) {
    if (code == CUDA_SUCCESS) {
        std::snprintf(error, sizeof(error), "%s", operation);
    } else {
        const char* detail = nullptr;
        cuGetErrorString(code, &detail);
        std::snprintf(error, sizeof(error), "%s: %s (%d)", operation,
                      detail ? detail : "CUDA driver error", static_cast<int>(code));
    }
    return 1;
}

struct Mapping {
    CUdeviceptr address = 0;
    bool mapped = false;
};

struct Handle {
    CUmemGenericAllocationHandle value = 0;
    bool valid = false;
    ~Handle() { if (valid) cuMemRelease(value); }
};

int remove_mapping(Mapping& mapping, size_t size) {
    if (mapping.mapped) {
        if (auto code = cuMemUnmap(mapping.address, size); code != CUDA_SUCCESS)
            return fail("cuMemUnmap", code);
        mapping.mapped = false;
    }
    if (mapping.address) {
        if (auto code = cuMemAddressFree(mapping.address, size); code != CUDA_SUCCESS)
            return fail("cuMemAddressFree", code);
        mapping.address = 0;
    }
    return 0;
}

int map_allocation(Mapping& mapping, size_t size, CUdevice device,
                   CUmemGenericAllocationHandle allocation) {
    if (auto code = cuMemAddressReserve(&mapping.address, size, 0, 0, 0); code != CUDA_SUCCESS)
        return fail("cuMemAddressReserve", code);
    auto code = cuMemMap(mapping.address, size, 0, allocation, 0);
    if (code == CUDA_SUCCESS) {
        mapping.mapped = true;
        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        code = cuMemSetAccess(mapping.address, size, &access, 1);
        if (code == CUDA_SUCCESS) return 0;
    }
    if (remove_mapping(mapping, size)) return 1;
    return fail("CUDA peer mapping/access", code);
}
}  // namespace

struct ds_mm_vmm {
    CUcontext context = nullptr;
    CUdevice device = 0;
    int32_t rank = -1;
    size_t bytes = 0;
    CUstream zero_stream = nullptr;
    bool zero_complete = false;
    std::array<Mapping, DS_MM_EP_RANKS> maps{};
};

namespace {
bool has_owner_context(const ds_mm_vmm* owner) {
    CUcontext current = nullptr;
    return owner && cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == owner->context;
}
}  // namespace

extern "C" const char* ds_mm_vmm_last_error(void) { return error; }

extern "C" int ds_mm_vmm_create(int32_t device, int32_t rank, uint64_t bytes,
                                ds_mm_vmm** owner, int* export_fd, uint64_t* mapped_bytes) {
    if (!owner || !export_fd || !mapped_bytes || !bytes || device < 0 ||
        rank < 0 || rank >= DS_MM_EP_RANKS)
        return fail("Invalid MegaMoE local VMM arguments");
    *owner = nullptr;
    *export_fd = -1;
    *mapped_bytes = 0;
    CUcontext context = nullptr;
    CUdevice selected = -1;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context ||
        cuCtxGetDevice(&selected) != CUDA_SUCCESS || selected != device)
        return fail("Select the original native CUDA owner context first");
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    size_t granularity = 0;
    auto code = cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (code != CUDA_SUCCESS) return fail("cuMemGetAllocationGranularity", code);
    if (!granularity || bytes > std::numeric_limits<size_t>::max() - (granularity - 1))
        return fail("MegaMoE workspace byte count overflow");
    const size_t size = (static_cast<size_t>(bytes) + granularity - 1) / granularity * granularity;
    Handle allocation;
    code = cuMemCreate(&allocation.value, size, &prop, 0);
    if (code != CUDA_SUCCESS) return fail("cuMemCreate", code);
    allocation.valid = true;
    auto* out = new (std::nothrow) ds_mm_vmm;
    if (!out) return fail("Allocate host MegaMoE VMM owner");
    out->context = context;
    out->device = device;
    out->rank = rank;
    out->bytes = size;
    if (map_allocation(out->maps[rank], size, device, allocation.value)) {
        // A rollback failure returns the partial owner for an explicit close.
        if (out->maps[rank].address) *owner = out;
        else delete out;
        return 1;
    }
    code = cuMemExportToShareableHandle(export_fd, allocation.value,
                                        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
    if (code != CUDA_SUCCESS) {
        if (remove_mapping(out->maps[rank], size)) *owner = out;
        else delete out;
        return fail("cuMemExportToShareableHandle", code);
    }
    *owner = out;
    *mapped_bytes = size;
    return 0;
}

extern "C" int ds_mm_vmm_map_peer(ds_mm_vmm* owner, int32_t rank, int32_t peer_device,
                                  int fd, uint64_t mapped_bytes) {
    if (!has_owner_context(owner) || rank < 0 || rank >= DS_MM_EP_RANKS ||
        rank == owner->rank || peer_device < 0 || peer_device == owner->device || fd < 0 ||
        owner->maps[rank].address || mapped_bytes != owner->bytes)
        return fail("Invalid MegaMoE remote VMM arguments or owner context");
    int atomic = 0;
    auto code = cuDeviceGetP2PAttribute(&atomic, CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED,
                                        owner->device, peer_device);
    if (code != CUDA_SUCCESS || !atomic) return fail("Peer native atomics unavailable", code);
    Handle allocation;
    code = cuMemImportFromShareableHandle(&allocation.value,
        reinterpret_cast<void*>(static_cast<intptr_t>(fd)), CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    if (code != CUDA_SUCCESS) return fail("cuMemImportFromShareableHandle", code);
    allocation.valid = true;
    CUmemAllocationProp prop{};
    code = cuMemGetAllocationPropertiesFromHandle(&prop, allocation.value);
    if (code != CUDA_SUCCESS) return fail("cuMemGetAllocationPropertiesFromHandle", code);
    if (prop.location.type != CU_MEM_LOCATION_TYPE_DEVICE || prop.location.id != peer_device)
        return fail("Imported allocation does not belong to the agreed peer GPU");
    return map_allocation(owner->maps[rank], owner->bytes, owner->device, allocation.value);
}

extern "C" int ds_mm_vmm_zero_local(ds_mm_vmm* owner, void* stream) {
    if (!has_owner_context(owner) || !stream || !owner->maps[owner->rank].mapped || owner->zero_stream)
        return fail("Invalid MegaMoE initial zero arguments");
    const auto code = cuMemsetD8Async(owner->maps[owner->rank].address, 0, owner->bytes,
                                      static_cast<CUstream>(stream));
    if (code != CUDA_SUCCESS) return fail("cuMemsetD8Async", code);
    owner->zero_stream = static_cast<CUstream>(stream);
    return 0;
}

extern "C" int ds_mm_vmm_complete_zero(ds_mm_vmm* owner) {
    if (!has_owner_context(owner) || !owner->zero_stream)
        return fail("Local MegaMoE buffer has no queued initialization");
    const auto code = cuStreamSynchronize(owner->zero_stream);
    if (code != CUDA_SUCCESS) return fail("Wait for initial MegaMoE zero", code);
    owner->zero_complete = true;
    return 0;
}

extern "C" int ds_mm_vmm_ready(ds_mm_vmm* owner, ds_mm_peer_map* peer_map) {
    if (!has_owner_context(owner) || !peer_map || !owner->zero_complete)
        return fail("Local MegaMoE buffer has not completed initialization");
    for (const auto& map : owner->maps) {
        if (!map.mapped) return fail("Rank-ordered peer map incomplete");
    }
    for (int rank = 0; rank < DS_MM_EP_RANKS; ++rank)
        peer_map->addresses[rank] = owner->maps[rank].address;
    peer_map->mapped_bytes = owner->bytes;
    peer_map->device = owner->device;
    peer_map->ep_rank = owner->rank;
    return 0;
}

extern "C" int ds_mm_vmm_close(ds_mm_vmm* owner) {
    if (!owner) return 0;
    if (!has_owner_context(owner)) return fail("Close MegaMoE mappings on their CUDA owner context");
    for (auto& map : owner->maps) {
        if (remove_mapping(map, owner->bytes)) return 1;
    }
    delete owner;
    return 0;
}
