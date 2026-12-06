// Direct-gather variant of the pinned DeepEP Engram ABI used by the DSV41F Rust engine.
// Identical entry points and layouts; only the hot path changes: fetch gathers rows
// directly from the eight intra-node storage segments (imported here through the
// same pid/fd handles DeepEP exchanges) and SFs from the LSA-mapped SF shards, instead
// of issuing NCCL GIN RDMA gets; wait only returns the receive pointer. Source of the
// original: the earlier GIN-fetch build of this ABI (probe.cpp).
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/prctl.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <c10/cuda/CUDAGuard.h>
#include <deep_ep/common/exception.cuh>
#include "csrc/buffers/engram.hpp"

namespace {
using deep_ep::engram::EngramBuffer;
constexpr int ranks = 8;
constexpr int hidden = 256;
constexpr int entries_per_token = 24;
constexpr int sf_packs = 2;
constexpr int reserved_qp_depth = 256;
#ifdef D41F_ENGRAM_CANARY
const std::vector<int> local_rows{256, 384};
#else
const std::vector<int> local_rows{48'000'800, 48'002'112};
#endif

struct Owner {
    std::unique_ptr<EngramBuffer> buffer;
    int capacity;
    int qps;
    int qp_depth;
    int rank = -1;
    int device = 0;
    int num_sms = 148;
    int row_shift = 0;
    std::vector<std::pair<int, int>> handles;
    std::vector<CUdeviceptr> mapped;
    std::vector<CUmemGenericAllocationHandle> imported;
    std::vector<size_t> mapped_bytes;
    void* storages_dev = nullptr;
    void* sf_shards_dev = nullptr;
    // `D41F_R11_ENGRAM_DI_FETCH=1`: the NVLink stand-in fetch the DeepInfer reference
    // uses on this host. Its Triton kernel (`tools/dsv41f/engram-fetch/r11_nvl_engram.py`) reads
    // every layer's rows from per-layer peer bases and the SFs from a full per-GPU replica of
    // the gathered table (`sf.clone()` in its `write`), one launch per layer. The two cubins are
    // loaded from their cubin directories at init (no binary is embedded in the source).
    bool di_fetch = false;
    CUmodule di_module[2] = {nullptr, nullptr};
    CUfunction di_function[2] = {nullptr, nullptr};  // [aligned, generic]
    void* di_bases[2] = {nullptr, nullptr};          // per layer: int64[ranks] peer row bases
    void* di_sf_full[2] = {nullptr, nullptr};        // per layer: int32[ranks * rows, sf_packs]
};

void drv(CUresult result, const char* what) {
    if (result != CUDA_SUCCESS) {
        const char* text = nullptr;
        cuGetErrorString(result, &text);
        throw std::runtime_error(std::string(what) + ": " + (text ? text : "unknown CUDA driver error"));
    }
}

void rt(cudaError_t result, const char* what) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(result));
}

// The stand-in fetch cubins: [aligned, generic], each `<dir>/kernel.cubin` with a pinned sha256
// (`tools/dsv41f/engram-fetch/regenerate.py` rebuilds both with Triton 3.8.0).
constexpr const char* fetch_cubin_env[2] = {"DS41F_R11_NATIVE_ENGRAM_FETCH_ALIGNED_DIR",
                                            "DS41F_R11_NATIVE_ENGRAM_FETCH_GENERIC_DIR"};
constexpr const char* fetch_cubin_sha256[2] = {
    "10880445e97baff8f4f9b05d4b8124379a920552d9b8f0365801c151c2a63779",
    "b6e28a7ab21663c6d18e0543ad8c0e2796f0e83bba7dafb745bfb83f45c21d28"};

// FIPS 180-4 SHA-256 of a byte buffer, lowercase hex.
std::string sha256_hex(const std::vector<unsigned char>& data) {
    static const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::vector<unsigned char> message(data);
    const uint64_t bits = static_cast<uint64_t>(data.size()) * 8;
    message.push_back(0x80);
    while (message.size() % 64 != 56)
        message.push_back(0);
    for (int shift = 56; shift >= 0; shift -= 8)
        message.push_back(static_cast<unsigned char>(bits >> shift));
    const auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    for (size_t block = 0; block < message.size(); block += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(message[block + 4 * i]) << 24) | (uint32_t(message[block + 4 * i + 1]) << 16) |
                   (uint32_t(message[block + 4 * i + 2]) << 8) | uint32_t(message[block + 4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t v[8];
        std::copy(h, h + 8, v);
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
            const uint32_t ch = (v[4] & v[5]) ^ (~v[4] & v[6]);
            const uint32_t t1 = v[7] + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
            const uint32_t maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            const uint32_t t2 = s0 + maj;
            v[7] = v[6]; v[6] = v[5]; v[5] = v[4]; v[4] = v[3] + t1;
            v[3] = v[2]; v[2] = v[1]; v[1] = v[0]; v[0] = t1 + t2;
        }
        for (int i = 0; i < 8; ++i)
            h[i] += v[i];
    }
    char text[65];
    for (int i = 0; i < 8; ++i)
        std::snprintf(text + 8 * i, 9, "%08x", h[i]);
    return std::string(text, 64);
}

// Read one stand-in fetch cubin and refuse it unless its sha256 is the pinned one.
std::vector<unsigned char> load_fetch_cubin(int variant) {
    const char* dir = std::getenv(fetch_cubin_env[variant]);
    if (!dir || !*dir)
        throw std::runtime_error(std::string("D41F_R11_ENGRAM_DI_FETCH=1 needs ") + fetch_cubin_env[variant]);
    const std::string path = std::string(dir) + "/kernel.cubin";
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (!file)
        throw std::runtime_error(path + ": cannot open the Engram fetch cubin");
    std::vector<unsigned char> bytes;
    unsigned char chunk[65536];
    for (size_t got; (got = std::fread(chunk, 1, sizeof(chunk), file)) > 0;)
        bytes.insert(bytes.end(), chunk, chunk + got);
    std::fclose(file);
    const std::string actual = sha256_hex(bytes);
    if (actual != fetch_cubin_sha256[variant])
        throw std::runtime_error(path + ": sha256 " + actual + " is not the pinned " + fetch_cubin_sha256[variant]);
    return bytes;
}

// Map peer rank storage (pid, fd) into this process and grant the local device access.
CUdeviceptr import_storage(Owner& owner, int pid, int fd, size_t bytes) {
    int local_fd = fd;
    if (pid != getpid()) {
        const int pidfd = static_cast<int>(syscall(SYS_pidfd_open, pid, 0));
        if (pidfd < 0)
            throw std::runtime_error("pidfd_open failed for a peer Engram storage");
        local_fd = static_cast<int>(syscall(SYS_pidfd_getfd, pidfd, fd, 0));
        close(pidfd);
        if (local_fd < 0)
            throw std::runtime_error("pidfd_getfd failed for a peer Engram storage");
    }
    CUmemGenericAllocationHandle handle;
    drv(cuMemImportFromShareableHandle(&handle, reinterpret_cast<void*>(static_cast<uintptr_t>(local_fd)),
                                       CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR), "cuMemImportFromShareableHandle");
    if (pid != getpid())
        close(local_fd);
    CUdeviceptr address = 0;
    drv(cuMemAddressReserve(&address, bytes, 1ULL << 21, 0, 0), "cuMemAddressReserve");
    drv(cuMemMap(address, bytes, 0, handle, 0), "cuMemMap");
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = owner.device;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    drv(cuMemSetAccess(address, bytes, &access, 1), "cuMemSetAccess");
    owner.imported.push_back(handle);
    owner.mapped.push_back(address);
    owner.mapped_bytes.push_back(bytes);
    return address;
}

template <typename F>
int status(F operation) noexcept {
    try {
        operation();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "DSV41F Engram ABI probe: %s\n", error.what());
        return -1;
    } catch (...) {
        return -1;
    }
}

auto stream_guard(void* stream, int device) {
    return c10::cuda::CUDAStreamGuard(
        at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), device));
}

void nccl_check(ncclResult_t result) {
    if (result != ncclSuccess)
        throw std::runtime_error(ncclGetErrorString(result));
}

void set_nccl_env(const char* name, const std::string& value) {
    if (setenv(name, value.c_str(), 1) != 0)
        throw std::runtime_error(std::string("could not set ") + name);
}
} // namespace

extern "C" int d41f_r11_engram_gather(
    const int* indices, int num_tokens, int entries_per_token, int capacity, int hidden, int packs,
    const void* storages, const void* sf_shards, const int64_t* rows_per_rank, const int64_t* layer_prefix_rows,
    const int64_t* sf_rows_per_shard, const int64_t* sf_layer_row_offset, int layers, void* recv, void* out_sf,
    int sf_token_stride, int sf_hidden_stride, int sf_layer_stride, int num_sms, int row_shift, cudaStream_t stream);

extern "C" {
struct d41f_engram_probe_plan {
    int64_t gpu_bytes;
    int64_t storage_bytes;
    int qps;
    int qp_depth;
    int restrict_rd_atomic;
};

struct d41f_engram_probe_layout {
    int sf_token_stride;
    int sf_column_stride;
    int sf_layer_stride;
    int64_t sf_bytes;
    int64_t request_bytes;
};

int d41f_engram_probe_nccl_id(uint8_t* bytes, int size) noexcept {
    return status([&] {
        ncclUniqueId id{};
        if (size != sizeof(id))
            throw std::runtime_error("unexpected NCCL unique ID size");
        nccl_check(ncclGetUniqueId(&id));
        std::memcpy(bytes, &id, sizeof(id));
    });
}

int d41f_engram_probe_comm_open(const uint8_t* bytes, int size, int rank, int64_t* output) noexcept {
    return status([&] {
        ncclUniqueId id{};
        if (size != sizeof(id))
            throw std::runtime_error("unexpected NCCL unique ID size");
        int version = 0;
        nccl_check(ncclGetVersion(&version));
        if (version != NCCL_VERSION(2, 32, 3))
            throw std::runtime_error("expected the pinned NCCL 2.32.3 runtime");
        std::memcpy(&id, bytes, sizeof(id));
        ncclComm_t comm = nullptr;
        nccl_check(ncclCommInitRank(&comm, ranks, id, rank));
        ncclCommProperties props = NCCL_COMM_PROPERTIES_INITIALIZER;
        const auto property_status = ncclCommQueryProperties(comm, &props);
        if (property_status != ncclSuccess || ncclTeamLsa(comm).nRanks != ranks || props.ginMinStride != 1) {
            ncclCommAbort(comm);
            nccl_check(property_status);
            throw std::runtime_error("Engram requires one eight-rank NVLink domain with GIN stride one");
        }
        *output = reinterpret_cast<int64_t>(comm);
    });
}

int d41f_engram_probe_comm_close(int64_t comm) noexcept {
    return status([&] { nccl_check(ncclCommAbort(reinterpret_cast<ncclComm_t>(comm))); });
}

int d41f_engram_probe_all_gather_i32(int64_t comm, const void* send, void* recv,
                                     size_t count, void* stream) noexcept {
    return status([&] {
        nccl_check(ncclAllGather(send, recv, count, ncclInt32, reinterpret_cast<ncclComm_t>(comm),
                                static_cast<cudaStream_t>(stream)));
    });
}

int d41f_engram_probe_configure_gin(const d41f_engram_probe_plan* plan, int device) noexcept {
    return status([&] {
        cudaDeviceProp props{};
        CUDA_RUNTIME_CHECK(cudaGetDeviceProperties(&props, device));
        // The reference includes all local mappings and a 4-GiB safety window.
        constexpr int64_t window_alignment = 1LL << 32;
        const auto local_ranks = deep_ep::get_env<int>("EP_NUM_MAX_LOCAL_RANKS", 16);
        const int64_t registered = plan->gpu_bytes + plan->storage_bytes * local_ranks + window_alignment;
        if (registered > props.totalGlobalMem)
            set_nccl_env("NCCL_WIN_STRIDE", std::to_string(deep_ep::math::align(registered, window_alignment)));
        if (plan->restrict_rd_atomic)
            set_nccl_env("NCCL_GIN_GDAKI_MAX_QP_RD_ATOMIC", "8");
        set_nccl_env("NCCL_GIN_TYPE", "3");
    });
}

int d41f_engram_probe_allow_local_imports(int enable) noexcept {
    return status([&] {
        // Restrict Yama delegation to this job supervisor and its descendants.
        const auto supervisor = getppid();
        if (supervisor <= 1 || prctl(PR_SET_PTRACER, enable ? supervisor : 0, 0, 0, 0) != 0)
            throw std::runtime_error("could not set the canary process import scope");
    });
}

int d41f_engram_probe_geometry(int tokens, int rdma_peers, int qps,
                              d41f_engram_probe_layout* result) noexcept {
    if (!result || tokens <= 0 || tokens > 65536 || rdma_peers <= 0 || rdma_peers > ranks || qps != 4)
        return -1;
    const int cols = deep_ep::math::align(tokens, deep_ep::kNumAlignedSFPacks);
    const int layer_stride = entries_per_token * sf_packs * cols;
    *result = {1, cols, layer_stride,
               static_cast<int64_t>(local_rows.size() * layer_stride * sizeof(deep_ep::sf_pack_t)),
               static_cast<int64_t>(local_rows.size() * rdma_peers * qps * sizeof(ncclGinRequest_t))};
    return 0;
}

int d41f_engram_probe_plan_on_comm(int64_t comm, int capacity, float nic_read_mpps,
                                  d41f_engram_probe_plan* plan) noexcept {
    return status([&] {
        const auto [gpu, storage] = EngramBuffer::calculate_storage_size(
            comm, local_rows, hidden, 1, capacity, entries_per_token, sf_packs);
        // The stand-in gathers over NVLink and never issues DeepEP's GIN reads, so the
        // QP plan of a capacity above 16384 tokens (12 restricted QPs at 64K) stays at the
        // 16384-token plan (4 QPs, depth 32768). Buffer sizes above use the real capacity.
        const auto [qps, qp_depth, restrict_rd_atomic] = EngramBuffer::get_theoretical_config(
            comm, local_rows.size(), std::min(capacity, 16384), entries_per_token, nic_read_mpps, 16);
        *plan = {gpu, storage, qps, qp_depth, restrict_rd_atomic};
    });
}

int d41f_engram_probe_shared_handle(int64_t bytes, int cpu, int* pid, int* fd) noexcept {
    return status([&] {
        const auto [owner_pid, owner_fd] = EngramBuffer::create_shared_handle(bytes, cpu);
        *pid = owner_pid;
        *fd = owner_fd;
    });
}

int d41f_engram_probe_init(const char* deep_ep_root, const char* nccl_root, int rank,
                          int64_t comm, const int* pids, const int* fds, int capacity,
                          const d41f_engram_probe_plan* plan, int cpu, int timeout_seconds,
                          int device, void* stream, void** output) noexcept {
    return status([&] {
        auto guard = stream_guard(stream, device);
        deep_ep::init_jit(deep_ep_root, nccl_root);
        deep_ep::symmetric::shared_comm_t handles;
        for (int peer = 0; peer < ranks; ++peer)
            handles.emplace_back(pids[peer], fds[peer]);
        auto owner = std::make_unique<Owner>(Owner{nullptr, capacity, plan->qps, plan->qp_depth});
        owner->rank = rank;
        owner->device = device;
        // Import the seven peer storage segments while Rust's same-job import scope is open.
        // This precedes the collective EngramBuffer construction, so no rank can leave init (and
        // revoke its PR_SET_PTRACER scope) before every rank has finished importing from it.
        std::vector<const void*> storages(ranks, nullptr);
        for (int peer = 0; peer < ranks; ++peer)
            if (peer != rank)
                storages[peer] = reinterpret_cast<const void*>(
                    import_storage(*owner, pids[peer], fds[peer], static_cast<size_t>(plan->storage_bytes)));
        owner->buffer = std::make_unique<EngramBuffer>(
            rank, ranks, comm, handles, plan->gpu_bytes, plan->storage_bytes, cpu, true,
            std::nullopt, plan->qps, plan->qp_depth, timeout_seconds, true);
        owner->buffer->set_config(local_rows, hidden, 1, capacity, entries_per_token, sf_packs);
        owner->handles = std::vector<std::pair<int, int>>(handles.begin(), handles.end());
        {
            const auto& context = *owner->buffer->context;
            if (context.num_rdma_storage_bytes != plan->storage_bytes)
                throw std::runtime_error("direct Engram storage size differs from the plan");
            storages[rank] = context.local_rdma_storage_ptr;
            const int64_t total_rows = local_rows[0] + local_rows[1];
            const auto sf_shard_bytes = deep_ep::math::align<int64_t>(
                total_rows * context.num_rdma_ranks * sf_packs * sizeof(deep_ep::sf_pack_t),
                deep_ep::kNumAllocationAlignmentBytes);
            void* local_sf = deep_ep::math::advance_ptr(context.buffer, context.num_gpu_buffer_bytes - sf_shard_bytes);
            if (context.num_nvl_ranks != ranks)
                throw std::runtime_error("direct Engram needs SF shards on all eight NVLink ranks");
            std::vector<const void*> shards(ranks, nullptr);
            for (int peer = 0; peer < ranks; ++peer)
                shards[peer] = context.get_sym_ptr(local_sf, peer);
            rt(cudaMalloc(&owner->storages_dev, ranks * sizeof(void*)), "cudaMalloc storages");
            rt(cudaMalloc(&owner->sf_shards_dev, ranks * sizeof(void*)), "cudaMalloc shards");
            rt(cudaMemcpy(owner->storages_dev, storages.data(), ranks * sizeof(void*), cudaMemcpyHostToDevice), "copy storages");
            rt(cudaMemcpy(owner->sf_shards_dev, shards.data(), ranks * sizeof(void*), cudaMemcpyHostToDevice), "copy shards");
            if (const char* di = std::getenv("D41F_R11_ENGRAM_DI_FETCH"); di && std::strcmp(di, "1") == 0) {
                owner->di_fetch = true;
                int64_t prefix = 0;
                for (size_t layer = 0; layer < local_rows.size(); ++layer) {
                    std::vector<int64_t> bases(ranks);
                    for (int peer = 0; peer < ranks; ++peer)
                        bases[peer] = static_cast<int64_t>(reinterpret_cast<uintptr_t>(storages[peer])) + prefix * hidden;
                    rt(cudaMalloc(&owner->di_bases[layer], ranks * sizeof(int64_t)), "cudaMalloc DeepInfer fetch bases");
                    rt(cudaMemcpy(owner->di_bases[layer], bases.data(), ranks * sizeof(int64_t), cudaMemcpyHostToDevice),
                       "copy DeepInfer fetch bases");
                    prefix += local_rows[layer];
                }
                for (int variant = 0; variant < 2; ++variant) {
                    const std::vector<unsigned char> image = load_fetch_cubin(variant);
                    drv(cuModuleLoadData(&owner->di_module[variant], image.data()), "cuModuleLoadData Engram fetch");
                    drv(cuModuleGetFunction(&owner->di_function[variant], owner->di_module[variant], "_fetch_kernel"),
                        "cuModuleGetFunction _fetch_kernel");
                }
            }
        }
        rt(cudaDeviceGetAttribute(&owner->num_sms, cudaDevAttrMultiProcessorCount, device), "SM count");
        if (const char* shift = std::getenv("D41F_R11_ENGRAM_ROW_SHIFT"))
            owner->row_shift = std::atoi(shift);
        *output = owner.release();
    });
}

int d41f_engram_probe_write(void* handle, void* const* weight, void* const* gathered_sf,
                           int device, void* stream) noexcept {
    return status([&] {
        auto guard = stream_guard(stream, device);
        auto& owner = *static_cast<Owner*>(handle);
        const at::Device target(at::kCUDA, device);
        const auto options = at::TensorOptions().device(target);
        std::vector<at::Tensor> weights, scales;
        for (size_t layer = 0; layer < local_rows.size(); ++layer) {
            weights.push_back(at::for_blob(weight[layer], {local_rows[layer], hidden})
                                  .target_device(target)
                                  .options(options.dtype(at::kFloat8_e4m3fn))
                                  .make_tensor());
            scales.push_back(at::from_blob(gathered_sf[layer], {ranks * local_rows[layer], sf_packs},
                                           options.dtype(at::kInt)));
        }
        owner.buffer->write(weights, scales);
        if (owner.di_fetch) {
            for (size_t layer = 0; layer < local_rows.size(); ++layer) {
                const size_t bytes = static_cast<size_t>(ranks) * local_rows[layer] * sf_packs * sizeof(int32_t);
                if (!owner.di_sf_full[layer])
                    rt(cudaMalloc(&owner.di_sf_full[layer], bytes), "cudaMalloc DeepInfer full SF replica");
                rt(cudaMemcpyAsync(owner.di_sf_full[layer], gathered_sf[layer], bytes, cudaMemcpyDeviceToDevice,
                                   static_cast<cudaStream_t>(stream)), "copy DeepInfer full SF replica");
            }
        }
    });
}

int d41f_engram_probe_fetch(void* handle, int* indices, int tokens, void* packed_sf,
                           void* gin_requests, int device, void* stream) noexcept {
    return status([&] {
        (void)gin_requests;
        auto guard = stream_guard(stream, device);
        const auto& owner = *static_cast<Owner*>(handle);
        const auto& context = *owner.buffer->context;
        const int peers = context.num_ranks / context.gin_min_stride;
        d41f_engram_probe_layout layout{};
        if (tokens > owner.capacity || d41f_engram_probe_geometry(tokens, peers, owner.qps, &layout))
            throw std::runtime_error("fetch geometry exceeds the probe capacity");
        if (!owner.storages_dev || !owner.sf_shards_dev || device != owner.device)
            throw std::runtime_error("direct Engram fetch before write");
        if (owner.di_fetch) {
            if (layout.sf_token_stride != 1 || owner.row_shift != 0 || !owner.di_sf_full[0] || !owner.di_sf_full[1])
                throw std::runtime_error("DeepInfer Engram fetch needs unit SF token stride, no row shift and a written table");
            int num_entries = tokens * entries_per_token;
            int sf_hidden_stride = layout.sf_column_stride;
            // Triton's specialisation: both integers divisible by 16 select the aligned build; any
            // other shape runs the generic build, which assumes nothing about them.
            const int variant = (num_entries % 16 == 0 && sf_hidden_stride % 16 == 0) ? 0 : 1;
            const unsigned grid = static_cast<unsigned>((num_entries + 63) / 64);
            for (size_t layer = 0; layer < local_rows.size(); ++layer) {
                CUdeviceptr idx = reinterpret_cast<CUdeviceptr>(indices + layer * static_cast<int64_t>(num_entries));
                CUdeviceptr bases = reinterpret_cast<CUdeviceptr>(owner.di_bases[layer]);
                CUdeviceptr out = reinterpret_cast<CUdeviceptr>(deep_ep::math::advance_ptr(
                    context.buffer, static_cast<int64_t>(layer) * owner.capacity * entries_per_token * hidden));
                CUdeviceptr sf = reinterpret_cast<CUdeviceptr>(owner.di_sf_full[layer]);
                CUdeviceptr out_sf = reinterpret_cast<CUdeviceptr>(
                    static_cast<int32_t*>(packed_sf) + layer * static_cast<int64_t>(layout.sf_layer_stride));
                int rows_per_rank = local_rows[layer];
                CUdeviceptr global_scratch = 0, profile_scratch = 0;
                void* params[] = {&idx, &bases, &out, &sf, &out_sf, &num_entries, &rows_per_rank, &sf_hidden_stride,
                                  &global_scratch, &profile_scratch};
                drv(cuLaunchKernel(owner.di_function[variant], grid, 1, 1, 128, 1, 1, 0,
                                   static_cast<CUstream>(stream), params, nullptr),
                    "cuLaunchKernel DeepInfer _fetch_kernel");
            }
            return;
        }
        const int64_t rows_per_rank[2] = {local_rows[0], local_rows[1]};
        const int64_t prefix[2] = {0, local_rows[0]};
        if (d41f_r11_engram_gather(indices, tokens, entries_per_token, owner.capacity, hidden, sf_packs,
                                   owner.storages_dev, owner.sf_shards_dev, rows_per_rank, prefix,
                                   rows_per_rank, prefix, 2, context.buffer, packed_sf,
                                   layout.sf_token_stride, layout.sf_column_stride, layout.sf_layer_stride,
                                   owner.num_sms, owner.row_shift, static_cast<cudaStream_t>(stream)) != 0)
            throw std::runtime_error("direct Engram gather launch failed");
    });
}

int d41f_engram_probe_wait(void* handle, int layer, int tokens, void* gin_requests,
                          int device, void* stream, void** weight) noexcept {
    return status([&] {
        (void)gin_requests;
        (void)stream;
        const auto& owner = *static_cast<Owner*>(handle);
        if (layer < 0 || static_cast<size_t>(layer) >= local_rows.size() || tokens <= 0 || tokens > owner.capacity
            || device != owner.device)
            throw std::runtime_error("invalid layer or token count for fetch wait");
        const auto& context = *owner.buffer->context;
        // The gather ran on the caller's stream; stream order already makes the rows visible.
        *weight = deep_ep::math::advance_ptr(
            context.buffer, static_cast<int64_t>(layer) * owner.capacity * entries_per_token * hidden);
    });
}

int d41f_engram_probe_close(void* handle, int device, void* stream) noexcept {
    return status([&] {
        auto guard = stream_guard(stream, device);
        auto* owner = static_cast<Owner*>(handle);
        rt(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)), "direct Engram close sync");
        for (size_t i = 0; i < owner->mapped.size(); ++i) {
            drv(cuMemUnmap(owner->mapped[i], owner->mapped_bytes[i]), "cuMemUnmap");
            drv(cuMemAddressFree(owner->mapped[i], owner->mapped_bytes[i]), "cuMemAddressFree");
            drv(cuMemRelease(owner->imported[i]), "cuMemRelease");
        }
        if (owner->storages_dev) cudaFree(owner->storages_dev);
        if (owner->sf_shards_dev) cudaFree(owner->sf_shards_dev);
        for (int layer = 0; layer < 2; ++layer) {
            if (owner->di_bases[layer]) cudaFree(owner->di_bases[layer]);
            if (owner->di_sf_full[layer]) cudaFree(owner->di_sf_full[layer]);
            if (owner->di_module[layer]) cuModuleUnload(owner->di_module[layer]);
        }
        owner->buffer->destroy();
        delete owner;
    });
}
} // extern "C"
