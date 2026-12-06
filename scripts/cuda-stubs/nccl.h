/* nccl.h stub for the CPU-only sandbox gate (scripts/cuda-stubs/).
 *
 * PURPOSE: let the route-c0 lane TU (models/dsv4/b200x8/ig-kernels/cuda/route_c0/
 * deep_ep_nccl_ag_rs.cpp) and its GPU-free gate compile and LINK on a host with
 * no NCCL installed, so the offline gate can prove:
 *   - the default-off switch calls zero NCCL symbols,
 *   - the argument/scale assertions turn red on bad input,
 *   - the issued call sequence matches vLLM 0.29.0 (see trace op codes below).
 *
 * PROVENANCE: the declarations and enum values are transcribed verbatim from
 * vLLM 0.29.0, which the survey adopted as the call-surface reference:
 *   vllm/distributed/device_communicators/pynccl_wrapper.py:90-336
 * plus the public NCCL 2.x names. NOT a shipped header: the real build includes
 * /usr/include/nccl.h and links the system libnccl (see
 * scripts/dsv4/route-c0-build.sh). Keep this stub in sync with the symbol list
 * in deep_ep_nccl_ag_rs.cpp; a symbol added there must land here or the
 * CPU-only build leg stops compiling (that is the intended fail-loud).
 *
 * English-only code.
 */
#ifndef DEEP_EP_CUDA_STUB_NCCL_H
#define DEEP_EP_CUDA_STUB_NCCL_H

#include <stddef.h>
#include <stdint.h>

typedef struct CUstream_st* cudaStream_t; /* CUDA runtime opaque stream */

typedef enum {
    ncclSuccess = 0,
    ncclUnhandledCudaError = 1,
    ncclSystemError = 2,
    ncclInternalError = 3,
    ncclInvalidArgument = 4,
    ncclInvalidUsage = 5,
    ncclRemoteError = 6,
    ncclInProgress = 7,
    ncclNumResults = 8
} ncclResult_t;

typedef struct ncclComm* ncclComm_t;

/* NCCL_UID_LENGTH == 128; layout is opaque to callers. */
typedef struct {
    char internal[128];
} ncclUniqueId;

typedef enum {
    ncclInt8 = 0,
    ncclChar = 0,
    ncclUint8 = 1,
    ncclInt32 = 2,
    ncclInt = 2,
    ncclUint32 = 3,
    ncclInt64 = 4,
    ncclUint64 = 5,
    ncclFloat16 = 6,
    ncclHalf = 6,
    ncclFloat32 = 7,
    ncclFloat = 7,
    ncclFloat64 = 8,
    ncclDouble = 8,
    ncclBfloat16 = 9,
    ncclFloat8e4m3 = 10,
    ncclNumTypes = 11
} ncclDataType_t;

typedef enum {
    ncclSum = 0,
    ncclProd = 1,
    ncclMax = 2,
    ncclMin = 3,
    ncclAvg = 4,
    ncclNumOps = 5
} ncclRedOp_t;

#ifdef __cplusplus
extern "C" {
#endif

const char* ncclGetErrorString(ncclResult_t result);
ncclResult_t ncclGetVersion(int* version);
ncclResult_t ncclGetUniqueId(ncclUniqueId* uniqueId);
ncclResult_t ncclCommInitRank(ncclComm_t* comm, int nranks, ncclUniqueId commId, int rank);
ncclResult_t ncclCommDestroy(ncclComm_t comm);
ncclResult_t ncclCommAbort(ncclComm_t comm);
ncclResult_t ncclGroupStart(void);
ncclResult_t ncclGroupEnd(void);
ncclResult_t ncclAllReduce(const void* sendbuff, void* recvbuff, size_t count,
                           ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm,
                           cudaStream_t stream);
ncclResult_t ncclBroadcast(const void* sendbuff, void* recvbuff, size_t count,
                           ncclDataType_t datatype, int root, ncclComm_t comm,
                           cudaStream_t stream);
ncclResult_t ncclReduce(const void* sendbuff, void* recvbuff, size_t count,
                        ncclDataType_t datatype, ncclRedOp_t op, int root, ncclComm_t comm,
                        cudaStream_t stream);
ncclResult_t ncclAllGather(const void* sendbuff, void* recvbuff, size_t sendcount,
                           ncclDataType_t datatype, ncclComm_t comm, cudaStream_t stream);
ncclResult_t ncclReduceScatter(const void* sendbuff, void* recvbuff, size_t recvcount,
                               ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm,
                               cudaStream_t stream);

/* --- stub introspection (only meaningful when route-c0-nccl-stub.c is linked) --- */
#define NCCL_STUB_OP_NONE           0
#define NCCL_STUB_OP_GROUP_START    1
#define NCCL_STUB_OP_GROUP_END      2
#define NCCL_STUB_OP_BROADCAST      3
#define NCCL_STUB_OP_REDUCE         4
#define NCCL_STUB_OP_ALLGATHER      5
#define NCCL_STUB_OP_REDUCESCATTER  6
#define NCCL_STUB_OP_GET_UNIQUE_ID  7
#define NCCL_STUB_OP_COMM_INIT      8
#define NCCL_STUB_OP_COMM_ABORT     9
#define NCCL_STUB_OP_COMM_DESTROY   10
#define NCCL_STUB_OP_GET_VERSION    11
#define NCCL_STUB_OP_ALLREDUCE      12

/* 1-based call index; op 0 = NCCL_STUB_OP_NONE past the end. */
int nccl_stub_call_count(void);
void nccl_stub_reset(void);
int nccl_stub_op(int index);
const char* nccl_stub_op_name(int op);
/* Slots: 0 = count, 1 = root, 2 = datatype, 3 = redop, 4 = world/nranks or rank
 * (comm init), 5 = rank (comm init) or stream pointer id. Unused slots = -1. */
long long nccl_stub_arg(int index, int slot);
/* Return rc instead of ncclSuccess on the 1-based call index (0 disables). */
void nccl_stub_fail_at(int index, int rc);
void nccl_stub_set_version(int version);

#ifdef __cplusplus
}
#endif

#endif /* DEEP_EP_CUDA_STUB_NCCL_H */
