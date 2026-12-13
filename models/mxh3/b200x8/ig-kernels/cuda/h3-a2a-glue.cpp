/*
 * H3 Ulysses all-to-all glue: the transport half of USP=8.
 *
 * Provenance, stated the way this line requires it. The Ulysses exchange is the ONE
 * piece of this line's parallelism with no upstream implementation to port into Rust:
 * vllm-omni and SGLang both drive it through `torch.distributed.all_to_all_single`, and
 * on the NCCL backend that call is a grouped `ncclSend`/`ncclRecv` pair loop over the
 * per-peer split sizes (torch's ProcessGroupNCCL::alltoall_base). This file is that
 * mechanism, in this line's own host TU: a thin split all-to-all over host buffers with
 * device staging, so the layout logic that decides WHO sends WHAT stays in Rust where
 * `dit/sp.rs` already judges it (report `reports/mxh3/p5.3-a-a2a-plan/`).
 *
 * It deliberately contains no layout arithmetic: the caller passes the send/recv counts
 * per peer (the plan's `send` and `recv`) and receives a buffer it can scatter itself.
 * That is what makes "the protocol is wrong" and "the transport is wrong" separable
 * failures, which is the fallback the P5.1 contract card asks for.
 *
 * Device staging is intentional at this stage: the gate is about the exchange and the
 * seam, not about the fabric's peak (that is P6). The timings the caller records
 * therefore include the host<->device copies, and are labelled that way.
 *
 * Bootstrap of the NCCL unique id: rank 0 writes it to the file named by
 * MXH3_NCCL_ID_FILE, every other rank polls for that file. No MPI, no rendezvous
 * service -- which keeps the eight processes launched by a plain shell runner.
 */

#include <cuda_runtime.h>
#include <nccl.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

void set_info(char* info, int info_len, const std::string& text) {
    if (info == nullptr || info_len <= 0) {
        return;
    }
    std::snprintf(info, static_cast<size_t>(info_len), "%s", text.c_str());
}

std::string nccl_error(ncclResult_t result) {
    return std::string(ncclGetErrorString(result));
}

std::string cuda_error(cudaError_t result) {
    return std::string(cudaGetErrorString(result));
}

/// Wait for the rank-0 process to publish the unique id.
bool read_unique_id(const char* path, ncclUniqueId* id, std::string* why) {
    for (int attempt = 0; attempt < 600; ++attempt) {
        FILE* file = std::fopen(path, "rb");
        if (file != nullptr) {
            size_t got = std::fread(id, 1, sizeof(ncclUniqueId), file);
            std::fclose(file);
            if (got == sizeof(ncclUniqueId)) {
                return true;
            }
            *why = "the unique-id file is shorter than ncclUniqueId";
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    *why = std::string("timed out waiting for the unique-id file ") + path;
    return false;
}

bool write_unique_id(const char* path, const ncclUniqueId* id, std::string* why) {
    FILE* file = std::fopen(path, "wb");
    if (file == nullptr) {
        *why = std::string("cannot create the unique-id file ") + path;
        return false;
    }
    size_t put = std::fwrite(id, 1, sizeof(ncclUniqueId), file);
    std::fclose(file);
    if (put != sizeof(ncclUniqueId)) {
        *why = "short write of the unique id";
        return false;
    }
    return true;
}

} // namespace

extern "C" {

/// Create this process's communicator: one device (the rank's own), one stream.
///
/// `device` selects the local CUDA device explicitly rather than inheriting
/// CUDA_VISIBLE_DEVICES, because the eight processes are launched by one shell and the
/// broker hands out a device set, not per-process visibility.
void* mxh3_a2a_create(int rank, int world, int device, char* info, int info_len) {
    if (rank < 0 || world <= 0 || rank >= world || device < 0) {
        set_info(info, info_len, "mxh3_a2a_create: rank/world/device out of range");
        return nullptr;
    }
    const char* path = std::getenv("MXH3_NCCL_ID_FILE");
    if (path == nullptr || *path == '\0') {
        set_info(info, info_len, "mxh3_a2a_create: MXH3_NCCL_ID_FILE is not set");
        return nullptr;
    }
    int devices = 0;
    cudaError_t cuda = cudaGetDeviceCount(&devices);
    if (cuda != cudaSuccess) {
        set_info(info, info_len, "mxh3_a2a_create: " + cuda_error(cuda));
        return nullptr;
    }
    if (device >= devices) {
        set_info(info, info_len, "mxh3_a2a_create: device " + std::to_string(device)
            + " of " + std::to_string(devices));
        return nullptr;
    }
    cuda = cudaSetDevice(device);
    if (cuda != cudaSuccess) {
        set_info(info, info_len, "mxh3_a2a_create: cudaSetDevice: " + cuda_error(cuda));
        return nullptr;
    }

    ncclUniqueId id;
    std::string why;
    if (rank == 0) {
        ncclResult_t got = ncclGetUniqueId(&id);
        if (got != ncclSuccess) {
            set_info(info, info_len, "mxh3_a2a_create: ncclGetUniqueId: " + nccl_error(got));
            return nullptr;
        }
        if (!write_unique_id(path, &id, &why)) {
            set_info(info, info_len, "mxh3_a2a_create: " + why);
            return nullptr;
        }
    } else if (!read_unique_id(path, &id, &why)) {
        set_info(info, info_len, "mxh3_a2a_create: " + why);
        return nullptr;
    }

    ncclComm_t* comm = new ncclComm_t();
    ncclResult_t created = ncclCommInitRank(comm, world, id, rank);
    if (created != ncclSuccess) {
        set_info(info, info_len, "mxh3_a2a_create: ncclCommInitRank: " + nccl_error(created));
        delete comm;
        return nullptr;
    }
    return static_cast<void*>(comm);
}

void mxh3_a2a_destroy(void* handle) {
    auto* comm = static_cast<ncclComm_t*>(handle);
    if (comm == nullptr) {
        return;
    }
    ncclCommDestroy(*comm);
    delete comm;
}

/// One split all-to-all: `send_counts[peer]` elements to each peer, `recv_counts[peer]`
/// elements from each peer, both in PEER ORDER and both concatenated in peer order.
///
/// The caller's buffers are host buffers; this function stages them through the device
/// because that is where NCCL sends from. `elapsed_ms` receives the host-staged wall time
/// (copies included), which is what the caller records for G-3 -- not judged.
///
/// The grouped send/recv pair loop is the mechanism `all_to_all_single` uses on NCCL;
/// it is also why the counts must be identical on both sides of every pair.
int mxh3_a2a_all_to_all(void* handle, const float* sendbuf, float* recvbuf,
    const int* send_counts, const int* recv_counts, int world, float* elapsed_ms,
    char* info, int info_len) {
    auto* comm = static_cast<ncclComm_t*>(handle);
    if (comm == nullptr || sendbuf == nullptr || recvbuf == nullptr || send_counts == nullptr
        || recv_counts == nullptr || world <= 0) {
        set_info(info, info_len, "mxh3_a2a_all_to_all: bad arguments");
        return 1;
    }
    long long send_elems = 0;
    long long recv_elems = 0;
    for (int peer = 0; peer < world; ++peer) {
        if (send_counts[peer] < 0 || recv_counts[peer] < 0) {
            set_info(info, info_len, "mxh3_a2a_all_to_all: negative split size");
            return 1;
        }
        send_elems += send_counts[peer];
        recv_elems += recv_counts[peer];
    }

    auto started = std::chrono::steady_clock::now();
    cudaStream_t stream = nullptr;
    cudaError_t cuda = cudaStreamCreate(&stream);
    if (cuda != cudaSuccess) {
        set_info(info, info_len, "mxh3_a2a_all_to_all: cudaStreamCreate: " + cuda_error(cuda));
        return 1;
    }
    float* device_send = nullptr;
    float* device_recv = nullptr;
    if (send_elems > 0) {
        cuda = cudaMalloc(reinterpret_cast<void**>(&device_send),
            static_cast<size_t>(send_elems) * sizeof(float));
        if (cuda != cudaSuccess) {
            set_info(info, info_len, "mxh3_a2a_all_to_all: cudaMalloc(send): " + cuda_error(cuda));
            cudaStreamDestroy(stream);
            return 1;
        }
        cuda = cudaMemcpyAsync(device_send, sendbuf,
            static_cast<size_t>(send_elems) * sizeof(float), cudaMemcpyHostToDevice, stream);
        if (cuda != cudaSuccess) {
            set_info(info, info_len, "mxh3_a2a_all_to_all: cudaMemcpyAsync(send): " + cuda_error(cuda));
            cudaFree(device_send);
            cudaStreamDestroy(stream);
            return 1;
        }
    }
    if (recv_elems > 0) {
        cuda = cudaMalloc(reinterpret_cast<void**>(&device_recv),
            static_cast<size_t>(recv_elems) * sizeof(float));
        if (cuda != cudaSuccess) {
            set_info(info, info_len, "mxh3_a2a_all_to_all: cudaMalloc(recv): " + cuda_error(cuda));
            if (device_send != nullptr) {
                cudaFree(device_send);
            }
            cudaStreamDestroy(stream);
            return 1;
        }
    }

    ncclResult_t collective = ncclGroupStart();
    if (collective == ncclSuccess) {
        long long send_offset = 0;
        long long recv_offset = 0;
        for (int peer = 0; peer < world; ++peer) {
            if (send_counts[peer] > 0) {
                collective = ncclSend(device_send + send_offset, send_counts[peer], ncclFloat,
                    peer, *comm, stream);
                if (collective != ncclSuccess) {
                    break;
                }
            }
            send_offset += send_counts[peer];
        }
        for (int peer = 0; peer < world && collective == ncclSuccess; ++peer) {
            if (recv_counts[peer] > 0) {
                collective = ncclRecv(device_recv + recv_offset, recv_counts[peer], ncclFloat,
                    peer, *comm, stream);
                if (collective != ncclSuccess) {
                    break;
                }
            }
            recv_offset += recv_counts[peer];
        }
    }
    if (collective == ncclSuccess) {
        collective = ncclGroupEnd();
    }
    if (collective == ncclSuccess && recv_elems > 0) {
        cuda = cudaMemcpyAsync(recvbuf, device_recv,
            static_cast<size_t>(recv_elems) * sizeof(float), cudaMemcpyDeviceToHost, stream);
        if (cuda != cudaSuccess) {
            set_info(info, info_len, "mxh3_a2a_all_to_all: cudaMemcpyAsync(recv): " + cuda_error(cuda));
            collective = ncclSystemError;
        }
    }
    if (collective == ncclSuccess) {
        cuda = cudaStreamSynchronize(stream);
        if (cuda != cudaSuccess) {
            set_info(info, info_len, "mxh3_a2a_all_to_all: cudaStreamSynchronize: " + cuda_error(cuda));
            collective = ncclSystemError;
        }
    }
    if (collective == ncclSuccess) {
        ncclResult_t async_error = ncclSuccess;
        ncclCommGetAsyncError(*comm, &async_error);
        if (async_error != ncclSuccess) {
            set_info(info, info_len, "mxh3_a2a_all_to_all: async: " + nccl_error(async_error));
            collective = async_error;
        }
    }

    if (device_send != nullptr) {
        cudaFree(device_send);
    }
    if (device_recv != nullptr) {
        cudaFree(device_recv);
    }
    cudaStreamDestroy(stream);

    if (collective != ncclSuccess) {
        if (info != nullptr && info_len > 0 && info[0] == '\0') {
            set_info(info, info_len, "mxh3_a2a_all_to_all: " + nccl_error(collective));
        }
        return 1;
    }
    if (elapsed_ms != nullptr) {
        auto finished = std::chrono::steady_clock::now();
        *elapsed_ms = std::chrono::duration<float, std::milli>(finished - started).count();
    }
    return 0;
}

/// A barrier the ranks can hold at a known point (used to separate exchange time from
/// attention time in G-3). Implemented as an all-to-all of zero elements.
/// Device-resident all-gather: NCCL reads/writes the caller's CUDA buffers directly.
///
/// Every rank contributes the same `send_elems` bf16 elements; the output is the rank-
/// ordered concatenation, which is exactly the row-block layout the head-parallel qkv
/// path wants. No H2D/D2H, no host pack.
int mxh3_a2a_all_gather_bf16_dev(void* handle, const void* sendbuf, void* recvbuf,
    long long send_elems, int world, void* stream_raw, float* elapsed_ms,
    char* info, int info_len) {
    auto* comm = static_cast<ncclComm_t*>(handle);
    if (comm == nullptr || sendbuf == nullptr || recvbuf == nullptr || world <= 0
        || send_elems < 0) {
        set_info(info, info_len, "mxh3_a2a_all_gather_bf16_dev: bad arguments");
        return 1;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_raw);
    auto started = std::chrono::steady_clock::now();
    ncclResult_t collective = ncclAllGather(sendbuf, recvbuf, send_elems,
        ncclBfloat16, *comm, stream);
    if (collective != ncclSuccess) {
        set_info(info, info_len, "mxh3_a2a_all_gather_bf16_dev: " + nccl_error(collective));
        return 1;
    }
    cudaError_t cuda = cudaStreamSynchronize(stream);
    if (cuda != cudaSuccess) {
        set_info(info, info_len, "mxh3_a2a_all_gather_bf16_dev: " + cuda_error(cuda));
        return 1;
    }
    ncclResult_t async_error = ncclSuccess;
    ncclCommGetAsyncError(*comm, &async_error);
    if (async_error != ncclSuccess) {
        set_info(info, info_len, "mxh3_a2a_all_gather_bf16_dev async: " + nccl_error(async_error));
        return 1;
    }
    if (elapsed_ms != nullptr) {
        *elapsed_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - started).count();
    }
    return 0;
}

/// Device-resident split all-to-all: same peer-order counts as the host entry point, but
/// both buffers are CUDA pointers and the NCCL calls run on the supplied stream.
int mxh3_a2a_all_to_all_bf16_dev(void* handle, const void* sendbuf, void* recvbuf,
    const int* send_counts, const int* recv_counts, int world, void* stream_raw,
    float* elapsed_ms, char* info, int info_len) {
    auto* comm = static_cast<ncclComm_t*>(handle);
    if (comm == nullptr || sendbuf == nullptr || recvbuf == nullptr || send_counts == nullptr
        || recv_counts == nullptr || world <= 0) {
        set_info(info, info_len, "mxh3_a2a_all_to_all_bf16_dev: bad arguments");
        return 1;
    }
    long long send_elems = 0;
    long long recv_elems = 0;
    for (int peer = 0; peer < world; ++peer) {
        if (send_counts[peer] < 0 || recv_counts[peer] < 0) {
            set_info(info, info_len, "mxh3_a2a_all_to_all_bf16_dev: negative split size");
            return 1;
        }
        send_elems += send_counts[peer];
        recv_elems += recv_counts[peer];
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_raw);
    // Equal split sizes are the standard 37,760/8 case: NCCL's fused AllToAll avoids the
    // 2*world grouped Send/Recv calls (measured 8.7 s on the first grouped prototype).
    bool equal = true;
    for (int peer = 0; peer < world; ++peer) {
        if (send_counts[peer] != send_counts[0] || recv_counts[peer] != recv_counts[0]) {
            equal = false;
            break;
        }
    }
    auto started = std::chrono::steady_clock::now();
    ncclResult_t collective = ncclSuccess;
    if (equal) {
        collective = ncclAlltoAll(sendbuf, recvbuf, static_cast<size_t>(send_counts[0]),
            ncclBfloat16, *comm, stream);
    } else {
        collective = ncclGroupStart();
        if (collective == ncclSuccess) {
            long long send_offset = 0;
            long long recv_offset = 0;
            for (int peer = 0; peer < world; ++peer) {
                if (send_counts[peer] > 0) {
                    collective = ncclSend(static_cast<const char*>(sendbuf) + send_offset * 2,
                        send_counts[peer], ncclBfloat16, peer, *comm, stream);
                    if (collective != ncclSuccess) {
                        break;
                    }
                }
                send_offset += send_counts[peer];
            }
            for (int peer = 0; peer < world && collective == ncclSuccess; ++peer) {
                if (recv_counts[peer] > 0) {
                    collective = ncclRecv(static_cast<char*>(recvbuf) + recv_offset * 2,
                        recv_counts[peer], ncclBfloat16, peer, *comm, stream);
                    if (collective != ncclSuccess) {
                        break;
                    }
                }
                recv_offset += recv_counts[peer];
            }
        }
        if (collective == ncclSuccess) {
            collective = ncclGroupEnd();
        }
    }
    if (collective != ncclSuccess) {
        set_info(info, info_len, "mxh3_a2a_all_to_all_bf16_dev: " + nccl_error(collective));
        return 1;
    }
    cudaError_t cuda = cudaStreamSynchronize(stream);
    if (cuda != cudaSuccess) {
        set_info(info, info_len, "mxh3_a2a_all_to_all_bf16_dev: " + cuda_error(cuda));
        return 1;
    }
    ncclResult_t async_error = ncclSuccess;
    ncclCommGetAsyncError(*comm, &async_error);
    if (async_error != ncclSuccess) {
        set_info(info, info_len, "mxh3_a2a_all_to_all_bf16_dev async: " + nccl_error(async_error));
        return 1;
    }
    if (elapsed_ms != nullptr) {
        *elapsed_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - started).count();
    }
    (void)send_elems;
    (void)recv_elems;
    return 0;
}

/// R1 S2: equal-split bf16 all-to-all enqueued on `stream` with NO host synchronization, the way
/// SGLang's torch.distributed.all_to_all_single(equal splits) runs inside the block (one
/// ncclAlltoAll; torch 2.14 links it). `count` is the element count per peer. Errors that NCCL
/// reports asynchronously surface at the caller's next synchronization point.
int mxh3_a2a_all_to_all_equal_bf16_async(void* handle, const void* sendbuf, void* recvbuf,
    long long count, void* stream_raw, char* info, int info_len) {
    auto* comm = static_cast<ncclComm_t*>(handle);
    if (comm == nullptr || sendbuf == nullptr || recvbuf == nullptr || count <= 0) {
        set_info(info, info_len, "mxh3_a2a_all_to_all_equal_bf16_async: bad arguments");
        return 1;
    }
    ncclResult_t collective = ncclAlltoAll(sendbuf, recvbuf, static_cast<size_t>(count), ncclBfloat16,
        *comm, static_cast<cudaStream_t>(stream_raw));
    if (collective != ncclSuccess) {
        set_info(info, info_len, "mxh3_a2a_all_to_all_equal_bf16_async: " + nccl_error(collective));
        return 1;
    }
    return 0;
}

/// R4: a list of bf16 point-to-point transfers enqueued on `stream` as ONE NCCL group (ncclGroupStart, the
/// sends and receives in list order, ncclGroupEnd), with no host synchronization. Op i is a receive when
/// `is_recv[i]` is non-zero, else a send; `ptrs[i]` is its device buffer, `counts[i]` (> 0) its element count,
/// `peers[i]` the other rank. Every rank must issue its groups in the same order and list the transfers to /
/// from each peer in the same order as that peer lists the matching ones (the caller's plan does both).
int mxh3_a2a_p2p_group_bf16(void* handle, int n, const int* is_recv, const int* peers, void* const* ptrs,
    const long long* counts, void* stream_raw, char* info, int info_len) {
    auto* comm = static_cast<ncclComm_t*>(handle);
    if (comm == nullptr || n <= 0 || is_recv == nullptr || peers == nullptr || ptrs == nullptr || counts == nullptr) {
        set_info(info, info_len, "mxh3_a2a_p2p_group_bf16: bad arguments");
        return 1;
    }
    int world = 0;
    if (ncclCommCount(*comm, &world) != ncclSuccess) {
        set_info(info, info_len, "mxh3_a2a_p2p_group_bf16: ncclCommCount failed");
        return 1;
    }
    for (int i = 0; i < n; ++i) {
        if (ptrs[i] == nullptr || counts[i] <= 0 || peers[i] < 0 || peers[i] >= world) {
            set_info(info, info_len, "mxh3_a2a_p2p_group_bf16: bad transfer " + std::to_string(i));
            return 1;
        }
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_raw);
    ncclResult_t collective = ncclGroupStart();
    for (int i = 0; i < n && collective == ncclSuccess; ++i) {
        collective = is_recv[i]
            ? ncclRecv(ptrs[i], static_cast<size_t>(counts[i]), ncclBfloat16, peers[i], *comm, stream)
            : ncclSend(ptrs[i], static_cast<size_t>(counts[i]), ncclBfloat16, peers[i], *comm, stream);
    }
    // close the group even after a failed call, so the communicator does not stay inside it
    ncclResult_t ended = ncclGroupEnd();
    if (collective == ncclSuccess) collective = ended;
    if (collective != ncclSuccess) {
        set_info(info, info_len, "mxh3_a2a_p2p_group_bf16: " + nccl_error(collective));
        return 1;
    }
    return 0;
}

/// SGLang's sp-group all_gather(dim=0) of the final layer's [rows, 128] fp32 logits (one
/// ncclAllGather; R1 S3a). `count` is the element count each rank contributes.
int mxh3_a2a_all_gather_f32_async(void* handle, const void* sendbuf, void* recvbuf,
    long long count, void* stream_raw, char* info, int info_len) {
    auto* comm = static_cast<ncclComm_t*>(handle);
    if (comm == nullptr || sendbuf == nullptr || recvbuf == nullptr || count <= 0) {
        set_info(info, info_len, "mxh3_a2a_all_gather_f32_async: bad arguments");
        return 1;
    }
    ncclResult_t collective = ncclAllGather(sendbuf, recvbuf, static_cast<size_t>(count), ncclFloat32,
        *comm, static_cast<cudaStream_t>(stream_raw));
    if (collective != ncclSuccess) {
        set_info(info, info_len, "mxh3_a2a_all_gather_f32_async: " + nccl_error(collective));
        return 1;
    }
    return 0;
}

/// SGLang's TP-group all_reduce (sum) of a bf16 buffer: torch.distributed.all_reduce on the
/// ProcessGroupNCCL comm is one ncclAllReduce(ncclBfloat16, ncclSum) (R1 S4c: the Qwen3-VL text
/// encoder's o_proj / down_proj, `ncclDevKernel_AllReduce_Sum_bf16_RING_LL` in the SGLang trace).
/// `sendbuf` may equal `recvbuf` (in place).
int mxh3_a2a_all_reduce_sum_bf16_async(void* handle, const void* sendbuf, void* recvbuf,
    long long count, void* stream_raw, char* info, int info_len) {
    auto* comm = static_cast<ncclComm_t*>(handle);
    if (comm == nullptr || sendbuf == nullptr || recvbuf == nullptr || count <= 0) {
        set_info(info, info_len, "mxh3_a2a_all_reduce_sum_bf16_async: bad arguments");
        return 1;
    }
    ncclResult_t collective = ncclAllReduce(sendbuf, recvbuf, static_cast<size_t>(count), ncclBfloat16,
        ncclSum, *comm, static_cast<cudaStream_t>(stream_raw));
    if (collective != ncclSuccess) {
        set_info(info, info_len, "mxh3_a2a_all_reduce_sum_bf16_async: " + nccl_error(collective));
        return 1;
    }
    return 0;
}

/// Pack q/k/v sections `[rows, local]` into one `[rows, 3*local]` bf16 buffer.
///
/// The head-parallel path computes q/k/v into three contiguous sections; the all-gather
/// wants one contiguous `[own_rows, 3*local]` block. Three 2-D copies, no kernel.
int mxh3_a2a_pack_qkv_bf16_dev(void* handle, const void* q, const void* k, const void* v,
    void* out, int rows, int local, void* stream_raw, float* elapsed_ms,
    char* info, int info_len) {
    auto* comm = static_cast<ncclComm_t*>(handle);
    if (comm == nullptr || q == nullptr || k == nullptr || v == nullptr || out == nullptr
        || rows <= 0 || local <= 0) {
        set_info(info, info_len, "mxh3_a2a_pack_qkv_bf16_dev: bad arguments");
        return 1;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_raw);
    const size_t dst_pitch = static_cast<size_t>(local) * 3 * 2;
    const size_t src_pitch = static_cast<size_t>(local) * 2;
    const size_t width = static_cast<size_t>(local) * 2;
    const size_t height = static_cast<size_t>(rows);
    auto started = std::chrono::steady_clock::now();
    const void* sources[3] = {q, k, v};
    for (int section = 0; section < 3; ++section) {
        cudaError_t cuda = cudaMemcpy2DAsync(
            static_cast<char*>(out) + static_cast<size_t>(section) * local * 2,
            dst_pitch,
            sources[section],
            src_pitch,
            width,
            height,
            cudaMemcpyDeviceToDevice,
            stream);
        if (cuda != cudaSuccess) {
            set_info(info, info_len, "mxh3_a2a_pack_qkv_bf16_dev: " + cuda_error(cuda));
            return 1;
        }
    }
    cudaError_t cuda = cudaStreamSynchronize(stream);
    if (cuda != cudaSuccess) {
        set_info(info, info_len, "mxh3_a2a_pack_qkv_bf16_dev: " + cuda_error(cuda));
        return 1;
    }
    if (elapsed_ms != nullptr) {
        *elapsed_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - started).count();
    }
    return 0;
}

/// Scatter the inverse blocks `[world, own_rows, local]` into `[own_rows, inner]` columns.
///
/// `cudaMemcpy2DAsync` is the whole kernel: each peer's block is a contiguous
/// `[own_rows, local]` matrix and the destination has pitch `inner*2` bytes.
int mxh3_a2a_scatter_heads_bf16_dev(void* handle, const void* blocks, void* out,
    int world, int own_rows, int local, void* stream_raw, float* elapsed_ms,
    char* info, int info_len) {
    auto* comm = static_cast<ncclComm_t*>(handle);
    if (comm == nullptr || blocks == nullptr || out == nullptr || world <= 0
        || own_rows <= 0 || local <= 0) {
        set_info(info, info_len, "mxh3_a2a_scatter_heads_bf16_dev: bad arguments");
        return 1;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_raw);
    const size_t block_bytes = static_cast<size_t>(own_rows) * local * 2;
    const size_t dst_pitch = static_cast<size_t>(world) * local * 2;
    auto started = std::chrono::steady_clock::now();
    for (int peer = 0; peer < world; ++peer) {
        cudaError_t cuda = cudaMemcpy2DAsync(
            static_cast<char*>(out) + static_cast<size_t>(peer) * local * 2,
            dst_pitch,
            static_cast<const char*>(blocks) + static_cast<size_t>(peer) * block_bytes,
            static_cast<size_t>(local) * 2,
            static_cast<size_t>(local) * 2,
            static_cast<size_t>(own_rows),
            cudaMemcpyDeviceToDevice,
            stream);
        if (cuda != cudaSuccess) {
            set_info(info, info_len, "mxh3_a2a_scatter_heads_bf16_dev: " + cuda_error(cuda));
            return 1;
        }
    }
    cudaError_t cuda = cudaStreamSynchronize(stream);
    if (cuda != cudaSuccess) {
        set_info(info, info_len, "mxh3_a2a_scatter_heads_bf16_dev: " + cuda_error(cuda));
        return 1;
    }
    if (elapsed_ms != nullptr) {
        *elapsed_ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - started).count();
    }
    return 0;
}

int mxh3_a2a_barrier(void* handle, int world, char* info, int info_len) {
    auto* comm = static_cast<ncclComm_t*>(handle);
    if (comm == nullptr || world <= 0) {
        set_info(info, info_len, "mxh3_a2a_barrier: bad arguments");
        return 1;
    }
    cudaStream_t stream = nullptr;
    cudaError_t cuda = cudaStreamCreate(&stream);
    if (cuda != cudaSuccess) {
        set_info(info, info_len, "mxh3_a2a_barrier: cudaStreamCreate: " + cuda_error(cuda));
        return 1;
    }
    // A real rendezvous (R1 S4): a one-element all-reduce every rank must join, then a synchronize.
    // (The former empty ncclGroupStart/End pair enqueued nothing, so no rank ever waited.)
    float* token = nullptr;
    cuda = cudaMalloc(reinterpret_cast<void**>(&token), sizeof(float));
    ncclResult_t collective = ncclSuccess;
    if (cuda == cudaSuccess) {
        cuda = cudaMemsetAsync(token, 0, sizeof(float), stream);
    }
    if (cuda == cudaSuccess) {
        collective = ncclAllReduce(token, token, 1, ncclFloat32, ncclSum, *comm, stream);
    }
    if (cuda == cudaSuccess && collective == ncclSuccess) {
        cuda = cudaStreamSynchronize(stream);
    }
    if (token != nullptr) {
        cudaFree(token);
    }
    cudaStreamDestroy(stream);
    if (collective != ncclSuccess || cuda != cudaSuccess) {
        set_info(info, info_len, "mxh3_a2a_barrier failed");
        return 1;
    }
    return 0;
}

} // extern "C"
