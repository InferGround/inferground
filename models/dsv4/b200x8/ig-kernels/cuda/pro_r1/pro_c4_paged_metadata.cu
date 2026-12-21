// SPDX-License-Identifier: Apache-2.0
#include "pro_c4_paged_metadata.h"

#include <cuda.h>
#include <cuda_runtime.h>
// Compile the fixed SGLang scheduler and TopK kernels directly.
#include <deepseek_v4/paged_mqa_metadata.cuh>
#include <deepseek_v4/topk_v2.cuh>

// DS_PRO_C4_LONG=1 builds the long-geometry instance (tables of 4096 pages, 262144 C4 entries
// per row, pro_geometry.rs LONG_TABLE_PAGES / LONG_C4_ENTRIES) with SGLang's topk_v2 cluster
// dispatch. Without it this file builds the unchanged short instance (37 pages, level 0).
#ifndef DS_PRO_C4_LONG
#define DS_PRO_C4_LONG 0
#endif
#if DS_PRO_C4_LONG
// SGLang's own occupancy probe: the cluster widths topk_v2 is compiled for must match the device.
#include <occupancy/cluster_probe.cuh>
#endif

#include <array>
#include <limits>
#include <new>
#include <thread>

namespace {
constexpr uint32_t kMaxRows = 32;
constexpr uint32_t kSm = 148;
constexpr uint32_t kPageBits = 6;
#if DS_PRO_C4_LONG
constexpr uint32_t kTable = 4096;
constexpr uint32_t kLive = kTable << kPageBits;
constexpr uint32_t kLogitsStride = kLive;
#else
constexpr uint32_t kTable = 37;
constexpr uint32_t kLive = kTable << kPageBits;
constexpr uint32_t kLogitsStride = 2560;
#endif
constexpr uint32_t kTop = 1024;
constexpr uint32_t kStaticFloor = 30720;
constexpr uint32_t kClusterThreshold = 32768;
#if DS_PRO_C4_LONG
// topk_v2 TopKKernel::launch sees max_seq_len = kLive (the score width, as SGLang's
// table_pages * 64). kLive exceeds every static cluster floor, so each row count of this
// bridge takes the cluster branch: rows <= 7 the non-portable 16-block small-batch kernel,
// rows <= 33 the 8-block small-batch kernel, 34..512 the persistent pool plus level 3.
// The cluster widths are the values SGLang's JIT probe compiles in on B200
// (-DSGL_TOPK_V2_MAX_C8_OCC2=33 -DSGL_TOPK_V2_MAX_C16_OCC1=7); bind probes them again.
static_assert(kLive == 262144 && kLogitsStride % sglang::kSplitKV == 0);
static_assert(SUPPORT_CLUSTER && sglang::kNumPersistentClusters == 33 && sglang::kMaxCluster16BatchSize == 7);
static_assert(kMaxRows <= sglang::kClusterMaxBatch && kLive > kStaticFloor);

// Built against SGLang 1.0.0's topk_v2 with -DSGL_TOPK_MODE=1 (vendor/sglang/1.0.0, exact: the
// selected values are torch.topk's) this is the same dispatch; its small-batch cluster kernels
// keep their tie staging in dynamic shared memory. 297e54f's kernels take none and keep an
// arbitrary part of a threshold bin with more than kMaxNumTie members.
#ifdef SGL_TOPK_MODE
static_assert(SGL_TOPK_MODE == 1);
constexpr int kClusterSmem = static_cast<int>(sglang::kMaxTopK * sizeof(int32_t));
#else
constexpr int kClusterSmem = 0;
#endif
#else
static_assert(kLive == 2368 && kLive <= sglang::kReg2MaxSeqLen && kLive < kStaticFloor);
#endif
static_assert(kMaxRows <= sglang::kTinyMax && sglang::kSplitKV == 256);

using Buffers = DsProC4PagedBuffers;
using Span = DsProC4PagedSpan;

struct Extent {
    Span span;
    uint64_t bytes;
    uintptr_t alignment;
};

std::array<Extent, 6> extents(uint32_t rows, const Buffers& b) {
    return {{
        {b.live_i32, uint64_t{rows} * sizeof(int32_t), 4},
        {b.table_i32, uint64_t{rows} * kTable * sizeof(int32_t), 4},
        {b.logits_f32, uint64_t{rows} * kLogitsStride * sizeof(float), 16},
        {b.schedule_i32, uint64_t{kSm + 1} * 2 * sizeof(int32_t), 8},
        {b.topk_plan_i32, uint64_t{rows + 1} * 2 * sizeof(int32_t), 8},
        {b.physical_i32, uint64_t{rows} * kTop * sizeof(int32_t), 4},
    }};
}

CUresult resident(const Span& span, CUcontext context) {
    std::array attributes{
        CU_POINTER_ATTRIBUTE_CONTEXT, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
        CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, CU_POINTER_ATTRIBUTE_RANGE_SIZE,
    };
    CUcontext owner{};
    unsigned int memory_type{};
    CUdeviceptr base{};
    size_t extent{};
    void* out[] = {&owner, &memory_type, &base, &extent};
    const auto ptr = reinterpret_cast<CUdeviceptr>(span.data);
    const auto status = cuPointerGetAttributes(attributes.size(), attributes.data(), out, ptr);
    if (status != CUDA_SUCCESS) return status;
    if (owner != context || memory_type != CU_MEMORYTYPE_DEVICE || ptr < base ||
        ptr - base > extent || span.bytes > extent - (ptr - base))
        return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

// The dynamic SGLang planner selects 32768 and zero cluster items when all
// lengths are <=2368. Fill the inactive slots deterministically as well.
// The level-0 kernel itself does not consume the plan.
__global__ void initialize_short_topk_plan(uint32_t* plan, uint32_t words) {
    const auto word = threadIdx.x;
    if (word < words) plan[word] = word == 0 ? kClusterThreshold : 0;
}

#if DS_PRO_C4_LONG
// SGLang TopKKernel::get_static_cluster_floor (B200 branch) for this bind's row count.
uint32_t static_cluster_floor(uint32_t rows) {
    return sglang::TopKKernel<true>::get_static_cluster_floor(rows);
}

// One cudaLaunchKernelEx as host::LaunchKernel(grid, kBlockSize, stream, smem)
// .config({.use_pdl = true, .cluster_dim = cluster}) issues it (PDL first, then the cluster).
template <typename Kernel>
cudaError_t launch_topk(Kernel kernel, dim3 grid, const dim3* cluster, cudaStream_t stream,
                        const sglang::TopKPagedParams& params, int smem = 0) {
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    unsigned count = 1;
    if (cluster) {
        attrs[1].id = cudaLaunchAttributeClusterDimension;
        attrs[1].val.clusterDim = {cluster->x, cluster->y, cluster->z};
        count = 2;
    }
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = sglang::kBlockSize;
    config.stream = stream;
    config.dynamicSmemBytes = smem;
    config.attrs = attrs;
    config.numAttrs = count;
    return cudaLaunchKernelEx(&config, kernel, params);
}

// TopKKernel<true>::launch<Mode> under SUPPORT_CLUSTER with max_seq_len = kLive. Its
// non-cluster tail (levels 0-2) is unreachable here: kLive passes every static floor and
// the bridge never binds more than kClusterMaxBatch rows.
template <sglang::TopKMode Mode>
cudaError_t launch_long_topk(const sglang::TopKPagedParams& params, cudaStream_t stream) {
    using namespace sglang;
    const auto batch_size = params.batch_size;
    if (!(kLive > params.static_cluster_floor && batch_size <= kClusterMaxBatch)) return cudaErrorInvalidValue;
    if (batch_size <= kMaxCluster16BatchSize) {
        constexpr uint32_t kClusterSize = 16;
        const dim3 cluster{1, kClusterSize};
        return launch_topk(topk_small_batch_cluster_kernel<true, Mode, kClusterSize, 1>,
                           dim3{batch_size, kClusterSize}, &cluster, stream, params, kClusterSmem);
    }
    constexpr uint32_t kClusterSize = 8;
    const dim3 cluster{1, kClusterSize};
    if (batch_size <= kNumPersistentClusters)
        return launch_topk(topk_small_batch_cluster_kernel<true, Mode, kClusterSize, 2>,
                           dim3{batch_size, kClusterSize}, &cluster, stream, params, kClusterSmem);
    const uint32_t num_clusters = std::min(batch_size, kNumPersistentClusters);
    if (const auto status = launch_topk(topk_persistent_cluster_kernel<true, kClusterSize>,
                                        dim3{num_clusters, kClusterSize}, &cluster, stream, params);
        status != cudaSuccess)
        return status;
    return launch_topk(topk_main_kernel<true, /*kLevel=*/3, Mode>, dim3{batch_size}, nullptr, stream, params);
}

// The shared memory a small-batch cluster kernel is launched with.
CUresult allow_cluster_smem(const void* kernel) {
    if (kClusterSmem > 0 &&
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kClusterSmem) != cudaSuccess)
        return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_SUCCESS;
}

// Resolve every kernel the long dispatch may launch for `rows` on this context before
// capture, allow the non-portable 16-block clusters as SGLang does on first launch, and
// require the device's cluster capacity to equal the compiled-in widths.
CUresult prepare_long(uint32_t rows) {
    try {
        if (sglang::get_max_active_clusters(8, 2) != sglang::kNumPersistentClusters ||
            sglang::get_max_active_clusters(16, 1) != sglang::kMaxCluster16BatchSize)
            return CUDA_ERROR_NOT_SUPPORTED;
    } catch (...) {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    using sglang::TopKMode;
    const void* small16[] = {
        reinterpret_cast<const void*>(sglang::topk_small_batch_cluster_kernel<true, TopKMode::PAGE_TABLE, 16, 1>),
        reinterpret_cast<const void*>(sglang::topk_small_batch_cluster_kernel<true, TopKMode::INDICES, 16, 1>),
    };
    const void* small8[] = {
        reinterpret_cast<const void*>(sglang::topk_small_batch_cluster_kernel<true, TopKMode::PAGE_TABLE, 8, 2>),
        reinterpret_cast<const void*>(sglang::topk_small_batch_cluster_kernel<true, TopKMode::INDICES, 8, 2>),
    };
    const void* others[] = {
        reinterpret_cast<const void*>(sglang::topk_persistent_cluster_kernel<true, 8>),
        reinterpret_cast<const void*>(sglang::topk_main_kernel<true, 3, TopKMode::PAGE_TABLE>),
        reinterpret_cast<const void*>(sglang::topk_main_kernel<true, 3, TopKMode::INDICES>),
        reinterpret_cast<const void*>(sglang::topk_plan_cluster),
    };
    cudaFuncAttributes attr{};
    for (const void* kernel : small16) {
        // Widths above 8 are non-portable; SGLang allows them on the first launch per device.
        if (rows <= sglang::kMaxCluster16BatchSize &&
            cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess)
            return CUDA_ERROR_NOT_SUPPORTED;
        if (const auto status = allow_cluster_smem(kernel); status != CUDA_SUCCESS) return status;
        if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess) return CUDA_ERROR_NOT_SUPPORTED;
    }
    for (const void* kernel : small8) {
        if (const auto status = allow_cluster_smem(kernel); status != CUDA_SUCCESS) return status;
        if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess) return CUDA_ERROR_NOT_SUPPORTED;
    }
    for (const void* kernel : others) {
        if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess) return CUDA_ERROR_NOT_SUPPORTED;
    }
    return CUDA_SUCCESS;
}
#endif
}  // namespace

struct DsProC4PagedPlan {
    Buffers buffers{};
    uint32_t rows{};
    CUcontext context{};
    std::thread::id thread{};
};

extern "C" int ds_pro_c4_paged_validate_rows(uint32_t rows, const Buffers* buffers) {
    if (!buffers || rows < 1 || rows > kMaxRows) return CUDA_ERROR_INVALID_VALUE;
    const auto dimensions = extents(rows, *buffers);
    for (size_t index = 0; index < dimensions.size(); ++index) {
        const auto& part = dimensions[index];
        const auto start = reinterpret_cast<uintptr_t>(part.span.data);
        if (!start || part.span.bytes != part.bytes || start % part.alignment ||
            part.bytes > std::numeric_limits<uintptr_t>::max() - start)
            return CUDA_ERROR_INVALID_VALUE;
        for (size_t earlier = 0; earlier < index; ++earlier) {
            const auto& prior = dimensions[earlier];
            const auto base = reinterpret_cast<uintptr_t>(prior.span.data);
            if (start < base + prior.bytes && base < start + part.bytes)
                return CUDA_ERROR_INVALID_VALUE;
        }
    }
    return CUDA_SUCCESS;
}

extern "C" int ds_pro_c4_paged_validate(const Buffers* buffers) {
    return ds_pro_c4_paged_validate_rows(kMaxRows, buffers);
}

extern "C" int ds_pro_c4_paged_bind_rows(DsProC4PagedPlan** output, uint32_t rows, const Buffers* buffers) {
    if (!output) return CUDA_ERROR_INVALID_VALUE;
    *output = nullptr;
    if (const auto status = ds_pro_c4_paged_validate_rows(rows, buffers); status != CUDA_SUCCESS) return status;
    CUcontext context{};
    if (const auto status = cuCtxGetCurrent(&context); status != CUDA_SUCCESS) return status;
    if (!context) return CUDA_ERROR_INVALID_CONTEXT;
    CUdevice device{};
    if (const auto status = cuCtxGetDevice(&device); status != CUDA_SUCCESS) return status;
    int major{}, minor{}, sms{};
    if (const auto status = cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
        status != CUDA_SUCCESS) return status;
    if (const auto status = cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
        status != CUDA_SUCCESS) return status;
    if (const auto status = cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
        status != CUDA_SUCCESS) return status;
    if (major != 10 || minor != 0 || sms != static_cast<int>(kSm)) return CUDA_ERROR_NOT_SUPPORTED;
    for (const auto& part : extents(rows, *buffers)) {
        if (const auto status = resident(part.span, context); status != CUDA_SUCCESS) return status;
    }
    // Resolve both CUDA Runtime kernel symbols on this context before capture.
    cudaFuncAttributes attr{};
    const auto schedule = sglang::paged_mqa_metadata_tiny_kernel;
#if DS_PRO_C4_LONG
    if (const auto status = prepare_long(rows); status != CUDA_SUCCESS) return status;
#else
    const auto topk = sglang::topk_main_kernel<true, 0, sglang::TopKMode::PAGE_TABLE>;
    const auto topk_raw = sglang::topk_main_kernel<true, 0, sglang::TopKMode::INDICES>;
#endif
    if (const auto status = cudaFuncGetAttributes(&attr, schedule); status != cudaSuccess) return status;
#if !DS_PRO_C4_LONG
    if (const auto status = cudaFuncGetAttributes(&attr, topk); status != cudaSuccess) return status;
    if (const auto status = cudaFuncGetAttributes(&attr, topk_raw); status != cudaSuccess) return status;
#endif
    if (const auto status = cudaFuncGetAttributes(&attr, initialize_short_topk_plan); status != cudaSuccess)
        return status;
    auto* plan = new (std::nothrow) DsProC4PagedPlan{*buffers, rows, context, std::this_thread::get_id()};
    if (!plan) return CUDA_ERROR_OUT_OF_MEMORY;
    *output = plan;
    return CUDA_SUCCESS;
}

extern "C" int ds_pro_c4_paged_bind(DsProC4PagedPlan** output, const Buffers* buffers) {
    return ds_pro_c4_paged_bind_rows(output, kMaxRows, buffers);
}

namespace {
CUresult owner(const DsProC4PagedPlan* plan) {
    if (!plan || plan->thread != std::this_thread::get_id()) return CUDA_ERROR_INVALID_VALUE;
    CUcontext current{};
    const auto status = cuCtxGetCurrent(&current);
    if (status != CUDA_SUCCESS) return status;
    return current == plan->context ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT;
}
}  // namespace

extern "C" int ds_pro_c4_paged_init_topk(DsProC4PagedPlan* plan, void* stream) {
    if (reinterpret_cast<uintptr_t>(stream) <= 1) return CUDA_ERROR_INVALID_VALUE;
    if (const auto status = owner(plan); status != CUDA_SUCCESS) return status;
    auto* metadata = static_cast<uint32_t*>(plan->buffers.topk_plan_i32.data);
    auto words = (plan->rows + 1) * 2;
    void* args[] = {&metadata, &words};
    return cudaLaunchKernel(reinterpret_cast<const void*>(initialize_short_topk_plan),
                            1, 128, args, 0, reinterpret_cast<cudaStream_t>(stream));
}

extern "C" int ds_pro_c4_paged_schedule(DsProC4PagedPlan* plan, void* stream) {
    if (reinterpret_cast<uintptr_t>(stream) <= 1) return CUDA_ERROR_INVALID_VALUE;
    if (const auto status = owner(plan); status != CUDA_SUCCESS) return status;
    const auto& b = plan->buffers;
    cudaLaunchConfig_t config{};
    config.gridDim = 1;
    config.blockDim = sglang::kTinyBlock;
    config.stream = reinterpret_cast<cudaStream_t>(stream);
    const sglang::MetadataParams params{
        .batch_size = plan->rows,
        .num_sm = kSm,
        .context_lens = static_cast<const uint32_t*>(b.live_i32.data),
        .schedule_metadata = static_cast<uint32_t*>(b.schedule_i32.data),
    };
#if DS_PRO_C4_LONG
    if (const auto status = cudaLaunchKernelEx(&config, sglang::paged_mqa_metadata_tiny_kernel, params);
        status != cudaSuccess)
        return status;
    // SGLang TopKKernel<true>::plan(seq_lens, metadata, -1): only batches the persistent
    // pool serves get a plan; smaller ones leave the plan words untouched.
    if (plan->rows <= sglang::kNumPersistentClusters || plan->rows > sglang::kClusterMaxBatch)
        return cudaSuccess;
    const auto* seq_lens = static_cast<const uint32_t*>(b.live_i32.data);
    auto* metadata = static_cast<sglang::PlanItem*>(b.topk_plan_i32.data);
    auto batch_size = plan->rows;
    int32_t static_threshold = -1;
    void* args[] = {&seq_lens, &metadata, &batch_size, &static_threshold};
    return cudaLaunchKernel(reinterpret_cast<const void*>(sglang::topk_plan_cluster), 1, sglang::kBlockSize,
                            args, 0, reinterpret_cast<cudaStream_t>(stream));
#else
    return cudaLaunchKernelEx(&config, sglang::paged_mqa_metadata_tiny_kernel, params);
#endif
}

namespace {
template <sglang::TopKMode Mode>
int enqueue_topk(DsProC4PagedPlan* plan, void* stream) {
    if (reinterpret_cast<uintptr_t>(stream) <= 1) return CUDA_ERROR_INVALID_VALUE;
    if (const auto status = owner(plan); status != CUDA_SUCCESS) return status;
    const auto& b = plan->buffers;
    const sglang::TopKPagedParams params{
        .scores = static_cast<const float*>(b.logits_f32.data),
        .seq_lens = static_cast<const int32_t*>(b.live_i32.data),
        .page_table = Mode == sglang::TopKMode::PAGE_TABLE
            ? static_cast<const int32_t*>(b.table_i32.data) : nullptr,
        .page_indices = static_cast<int32_t*>(b.physical_i32.data),
        .raw_indices = nullptr,
        .metadata = static_cast<const sglang::PlanItem*>(b.topk_plan_i32.data),
        .score_stride = kLogitsStride,
        .page_table_stride = Mode == sglang::TopKMode::PAGE_TABLE ? kTable : 0,
        .topk = kTop,
        .page_bits = kPageBits,
#if DS_PRO_C4_LONG
        .static_cluster_floor = static_cluster_floor(plan->rows),
#else
        .static_cluster_floor = kStaticFloor,
#endif
        .batch_size = plan->rows,
        .out_stride = kTop,
        .token_seq_lens = nullptr,
        .out_offsets = nullptr,
        .pool_bits = 0,
#if DS_PRO_C4_LONG
        .out_cols = kTop,
    };
    return launch_long_topk<Mode>(params, reinterpret_cast<cudaStream_t>(stream));
#else
        .out_cols = 0,
    };
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = plan->rows;
    config.blockDim = sglang::kBlockSize;
    config.stream = reinterpret_cast<cudaStream_t>(stream);
    config.attrs = &attr;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config,
        sglang::topk_main_kernel<true, 0, Mode>, params);
#endif
}
}  // namespace

extern "C" int ds_pro_c4_paged_topk(DsProC4PagedPlan* plan, void* stream) {
    return enqueue_topk<sglang::TopKMode::PAGE_TABLE>(plan, stream);
}

extern "C" int ds_pro_c4_paged_topk_raw(DsProC4PagedPlan* plan, void* stream) {
    return enqueue_topk<sglang::TopKMode::INDICES>(plan, stream);
}

extern "C" int ds_pro_c4_paged_unbind(DsProC4PagedPlan* plan) {
    if (const auto status = owner(plan); status != CUDA_SUCCESS) return status;
    delete plan;
    return CUDA_SUCCESS;
}
#if DS_PRO_C4_LONG

extern "C" int ds_pro_c4_paged_geometry(uint32_t* table_pages, uint32_t* logits_stride) {
    if (!table_pages || !logits_stride) return CUDA_ERROR_INVALID_VALUE;
    *table_pages = kTable;
    *logits_stride = kLogitsStride;
    return CUDA_SUCCESS;
}
#endif
