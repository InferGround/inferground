// NVSHMEM bootstrap for the low-latency DeepEP transport.
//
// Compiled with relocatable device code and device-linked with NVSHMEM's static device
// library together with DeepEP's legacy low-latency kernels, so that the device state those
// kernels read is the one this initialisation fills (as DeepEP's own runtime_nvshmem does).
// Single node only: every peer must be reachable through NVLink P2P; r10_nvshmem_all_p2p
// lets the caller refuse anything else.
#include <cstring>

#include <nvshmem.h>
#include <nvshmemx.h>

extern "C" {

int r10_nvshmem_uid_bytes(void) { return static_cast<int>(sizeof(nvshmemx_uniqueid_t)); }

int r10_nvshmem_get_uid(void *out) {
    nvshmemx_uniqueid_t id;
    const int rc = nvshmemx_get_uniqueid(&id);
    std::memcpy(out, &id, sizeof(id));
    return rc;
}

// Returns the PE index, or -1 on failure.
int r10_nvshmem_init(const void *uid, int rank, int ranks) {
    nvshmemx_uniqueid_t id;
    std::memcpy(&id, uid, sizeof(id));
    nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
    if (nvshmemx_set_attr_uniqueid_args(rank, ranks, &id, &attr) != 0) return -1;
    if (nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr) != 0) return -1;
    if (nvshmem_n_pes() != ranks) return -1;
    nvshmem_barrier_all();
    return nvshmem_my_pe();
}

void *r10_nvshmem_alloc(size_t bytes, size_t alignment) { return nvshmem_align(alignment, bytes); }

// 1 when every PE maps `symmetric` through NVLink P2P (the only path this transport admits).
int r10_nvshmem_all_p2p(void *symmetric) {
    const int pes = nvshmem_n_pes(), me = nvshmem_my_pe();
    for (int pe = 0; pe < pes; ++pe) {
        if (pe != me && nvshmem_ptr(symmetric, pe) == nullptr) return 0;
    }
    return 1;
}

void r10_nvshmem_barrier(void) { nvshmem_barrier_all(); }

}  // extern "C"
