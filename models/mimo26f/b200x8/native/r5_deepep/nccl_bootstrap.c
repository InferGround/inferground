#include <cuda_runtime_api.h>
#include <nccl.h>

#include <stddef.h>
#include <string.h>

enum { ep8_ranks = 8, unique_id_bytes = 128 };
_Static_assert(sizeof(ncclUniqueId) == unique_id_bytes, "NCCL ID ABI changed");

int r5_ep_nccl_unique_id(void *output, size_t length) {
    if (!output || length != unique_id_bytes) return -1;
    ncclUniqueId id;
    ncclResult_t result = ncclGetUniqueId(&id);
    if (result == ncclSuccess) memcpy(output, &id, sizeof(id));
    return result;
}

int r5_ep_nccl_open(int rank, const void *input, size_t length, void **output) {
    if (!output) return -1;
    *output = NULL;
    if (rank < 0 || rank >= ep8_ranks || !input || length != unique_id_bytes) return -1;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device != rank) return -2;
    ncclUniqueId id;
    memcpy(&id, input, sizeof(id));
    ncclComm_t comm = NULL;
    ncclResult_t result = ncclCommInitRank(&comm, ep8_ranks, id, rank);
    if (result == ncclSuccess) *output = comm;
    return result;
}

int r5_ep_nccl_abort(void *communicator) {
    if (!communicator) return -1;
    return ncclCommAbort((ncclComm_t)communicator);
}
