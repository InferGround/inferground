// SPDX-License-Identifier: Apache-2.0
#include "pro_paged_mqa_aot.h"

#include <cuda.h>

#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <thread>

// DS_PRO_C4_LONG=1 builds the long-geometry instance: arenas up to 65536 pages and tables up
// to 4096 pages (pro_geometry.rs LONG_TABLE_PAGES). The cubin is the same for both.
#ifndef DS_PRO_C4_LONG
#define DS_PRO_C4_LONG 0
#endif

namespace {
#if DS_PRO_C4_LONG
constexpr uint32_t kMaxArenaPages = 65536;
constexpr uint32_t kMaxTablePages = 4096;
#else
constexpr uint32_t kMaxArenaPages = 2048;
constexpr uint32_t kMaxTablePages = 64;
#endif
constexpr uint32_t kHeads = 64;
constexpr uint32_t kDim = 128;
constexpr uint32_t kPageTokens = 64;
constexpr uint32_t kPageBytes = kPageTokens * (kDim + sizeof(float));
constexpr uint32_t kSplit = 256;
constexpr uint32_t kSm = 148;
constexpr uint32_t kBlockThreads = 384;
constexpr int kSharedBytes = 220160;
constexpr const char* kScore =
    "_ZN9deep_gemm22sm100_paged_mqa_logitsILj1ELj64ELj128ELj64ELb0ELb1ELb0ELj3ELj5ELj256"
    "ELj16ELj128ELj256EN7cutlass12float_e4m3_tEffLj2EEEvjjjPKjPT13_S4_S4_S4_14CUtensorMap_stS7_S7_S7_S7_";

using Shape = DsProPagedMqaShape;
using Buffers = DsProPagedMqaBuffers;
using Span = DsProPagedMqaSpan;

struct Extent {
    Span span;
    uint64_t size;
    uintptr_t alignment;
};

std::array<Extent, 7> extents(const Shape& s, const Buffers& b) {
    return {{
        {b.q_fp8, uint64_t{s.batch} * kHeads * kDim, 16},
        {b.kv_u8, uint64_t{s.arena_pages} * kPageBytes, 16},
        {b.weights_f32, uint64_t{s.batch} * kHeads * sizeof(float), 16},
        {b.live_i32, uint64_t{s.batch} * sizeof(uint32_t), 4},
        {b.table_i32, uint64_t{s.batch} * s.table_pages * sizeof(uint32_t), 4},
        {b.schedule_i32, uint64_t{kSm + 1} * 2 * sizeof(uint32_t), 4},
        {b.logits_f32, uint64_t{s.batch} * s.logits_stride * sizeof(float), 16},
    }};
}

CUdeviceptr device_ptr(const void* pointer) {
    return reinterpret_cast<CUdeviceptr>(pointer);
}

CUresult resident(const Span& span, CUcontext context) {
    constexpr std::array attributes{
        CU_POINTER_ATTRIBUTE_CONTEXT, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
        CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, CU_POINTER_ATTRIBUTE_RANGE_SIZE,
    };
    auto requested = attributes;
    CUcontext owner{};
    unsigned int memory_type{};
    CUdeviceptr base{};
    size_t extent{};
    void* out[] = {&owner, &memory_type, &base, &extent};
    const auto ptr = device_ptr(span.data);
    const auto status = cuPointerGetAttributes(requested.size(), requested.data(), out, ptr);
    if (status != CUDA_SUCCESS) return status;
    if (owner != context || memory_type != CU_MEMORYTYPE_DEVICE || ptr < base ||
        ptr - base > extent || span.bytes > extent - (ptr - base))
        return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

template <size_t Rank>
CUresult encode(CUtensorMap& map, CUtensorMapDataType type, void* address,
                const std::array<cuuint64_t, Rank>& global,
                const std::array<cuuint64_t, Rank - 1>& stride,
                const std::array<cuuint32_t, Rank>& box,
                CUtensorMapSwizzle swizzle) {
    std::array<cuuint32_t, Rank> unit;
    unit.fill(1);
    return cuTensorMapEncodeTiled(
        &map, type, Rank, address, global.data(), stride.data(), box.data(), unit.data(),
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
}  // namespace

struct DsProPagedMqa {
    CUmodule cubin{};
    CUfunction score{};
    CUcontext context{};
    std::thread::id owner{std::this_thread::get_id()};
    size_t plans{};
};

struct DsProPagedMqaPlan {
    DsProPagedMqa* module{};
    Shape shape{};
    Buffers buffers{};
    CUtensorMap q{}, kv{}, scales{}, weights{};
};

namespace {
CUresult owns(const DsProPagedMqa& module) {
    CUcontext context{};
    auto status = cuCtxGetCurrent(&context);
    if (status != CUDA_SUCCESS) return status;
    return context == module.context && module.owner == std::this_thread::get_id()
        ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT;
}

CUresult check_device(CUcontext& context) {
    auto status = cuCtxGetCurrent(&context);
    if (status != CUDA_SUCCESS) return status;
    if (!context) return CUDA_ERROR_INVALID_CONTEXT;
    CUdevice device{};
    if ((status = cuCtxGetDevice(&device)) != CUDA_SUCCESS) return status;
    int major{}, minor{}, sms{}, shared{};
    if ((status = cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device)) != CUDA_SUCCESS ||
        (status = cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device)) != CUDA_SUCCESS ||
        (status = cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device)) != CUDA_SUCCESS ||
        (status = cuDeviceGetAttribute(&shared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device)) != CUDA_SUCCESS)
        return status;
    if (major != 10 || minor != 0 || sms != kSm || shared < kSharedBytes)
        return CUDA_ERROR_NOT_SUPPORTED;
    return CUDA_SUCCESS;
}

CUresult make_descriptors(DsProPagedMqaPlan& plan) {
    const auto& s = plan.shape;
    const auto& b = plan.buffers;
    constexpr auto swizzle = CU_TENSOR_MAP_SWIZZLE_128B;
    constexpr auto plain = CU_TENSOR_MAP_SWIZZLE_NONE;
    auto status = encode<2>(plan.q, CU_TENSOR_MAP_DATA_TYPE_UINT8, b.q_fp8.data,
        {kDim, uint64_t{s.batch} * kHeads}, {kDim}, {kDim, 128}, swizzle);
    if (status != CUDA_SUCCESS) return status;
    status = encode<3>(plan.kv, CU_TENSOR_MAP_DATA_TYPE_UINT8, b.kv_u8.data,
        {kDim, kPageTokens, s.arena_pages}, {kDim, kPageBytes}, {kDim, kPageTokens, 1}, swizzle);
    if (status != CUDA_SUCCESS) return status;
    auto* scales = reinterpret_cast<void*>(device_ptr(b.kv_u8.data) + kDim * kPageTokens);
    status = encode<2>(plan.scales, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, scales,
        {kPageTokens, s.arena_pages}, {kPageBytes}, {kPageTokens, 1}, plain);
    if (status != CUDA_SUCCESS) return status;
    return encode<2>(plan.weights, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, b.weights_f32.data,
        {kHeads, s.batch}, {kHeads * sizeof(float)}, {kHeads, 2}, plain);
}
}  // namespace

extern "C" int ds_pro_paged_mqa_validate(const Shape* s, const Buffers* b) {
    if (!s || !b || s->batch < 1 || s->batch > 32 ||
        s->arena_pages < 1 || s->arena_pages > kMaxArenaPages ||
        s->table_pages < 1 || s->table_pages > kMaxTablePages ||
        s->logits_stride != ((s->table_pages * kPageTokens + kSplit - 1) / kSplit) * kSplit)
        return CUDA_ERROR_INVALID_VALUE;
    const auto spans = extents(*s, *b);
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto& e = spans[i];
        const auto p = reinterpret_cast<uintptr_t>(e.span.data);
        if (!p || e.span.bytes != e.size || p % e.alignment ||
            e.size > std::numeric_limits<uintptr_t>::max() - p)
            return CUDA_ERROR_INVALID_VALUE;
        for (size_t j = 0; j < i; ++j) {
            const auto q = reinterpret_cast<uintptr_t>(spans[j].span.data);
            if (p < q + spans[j].size && q < p + e.size)
                return CUDA_ERROR_INVALID_VALUE;
        }
    }
    return CUDA_SUCCESS;
}

extern "C" int ds_pro_paged_mqa_open(DsProPagedMqa** output, const void* cubin, size_t bytes) {
    if (!output) return CUDA_ERROR_INVALID_VALUE;
    *output = nullptr;
    if (!cubin || bytes < 64 || std::memcmp(cubin, "\x7f" "ELF", 4) != 0)
        return CUDA_ERROR_INVALID_VALUE;
    auto owner = std::unique_ptr<DsProPagedMqa>(new (std::nothrow) DsProPagedMqa);
    if (!owner) return CUDA_ERROR_OUT_OF_MEMORY;
    auto status = check_device(owner->context);
    if (status != CUDA_SUCCESS) return status;
    status = cuModuleLoadData(&owner->cubin, cubin);
    if (status != CUDA_SUCCESS) return status;
    status = cuModuleGetFunction(&owner->score, owner->cubin, kScore);
    if (status == CUDA_SUCCESS)
        status = cuFuncSetAttribute(owner->score, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kSharedBytes);
    if (status != CUDA_SUCCESS) {
        cuModuleUnload(owner->cubin);
        return status;
    }
    *output = owner.release();
    return CUDA_SUCCESS;
}

extern "C" int ds_pro_paged_mqa_bind(DsProPagedMqaPlan** output, DsProPagedMqa* module,
                                     const Shape* shape, const Buffers* buffers) {
    if (!output) return CUDA_ERROR_INVALID_VALUE;
    *output = nullptr;
    if (!module) return CUDA_ERROR_INVALID_VALUE;
    auto status = owns(*module);
    if (status != CUDA_SUCCESS) return status;
    status = static_cast<CUresult>(ds_pro_paged_mqa_validate(shape, buffers));
    if (status != CUDA_SUCCESS) return status;
    for (const auto& e : extents(*shape, *buffers)) {
        status = resident(e.span, module->context);
        if (status != CUDA_SUCCESS) return status;
    }
    auto plan = std::unique_ptr<DsProPagedMqaPlan>(new (std::nothrow) DsProPagedMqaPlan);
    if (!plan) return CUDA_ERROR_OUT_OF_MEMORY;
    plan->module = module;
    plan->shape = *shape;
    plan->buffers = *buffers;
    status = make_descriptors(*plan);
    if (status != CUDA_SUCCESS) return status;
    ++module->plans;
    *output = plan.release();
    return CUDA_SUCCESS;
}

extern "C" int ds_pro_paged_mqa_enqueue(DsProPagedMqaPlan* plan, void* stream) {
    if (!plan || reinterpret_cast<uintptr_t>(stream) <= 1) return CUDA_ERROR_INVALID_VALUE;
    const auto status = owns(*plan->module);
    if (status != CUDA_SUCCESS) return status;
    auto& s = plan->shape;
    auto& b = plan->buffers;
    void* absent_indices = nullptr;
    void* arguments[] = {
        &s.batch, &s.logits_stride, &s.table_pages, &b.live_i32.data, &b.logits_f32.data,
        &b.table_i32.data, &absent_indices, &b.schedule_i32.data,
        &plan->q, &plan->scales, &plan->kv, &plan->scales, &plan->weights,
    };
    return cuLaunchKernel(plan->module->score, kSm, 1, 1, kBlockThreads, 1, 1, kSharedBytes,
                          static_cast<CUstream>(stream), arguments, nullptr);
}

extern "C" int ds_pro_paged_mqa_unbind(DsProPagedMqaPlan* plan) {
    if (!plan) return CUDA_ERROR_INVALID_VALUE;
    const auto status = owns(*plan->module);
    if (status != CUDA_SUCCESS) return status;
    --plan->module->plans;
    delete plan;
    return CUDA_SUCCESS;
}

#if DS_PRO_C4_LONG
extern "C" int ds_pro_paged_mqa_limits(uint32_t* arena_pages, uint32_t* table_pages) {
    if (!arena_pages || !table_pages) return CUDA_ERROR_INVALID_VALUE;
    *arena_pages = kMaxArenaPages;
    *table_pages = kMaxTablePages;
    return CUDA_SUCCESS;
}

#endif
extern "C" int ds_pro_paged_mqa_close(DsProPagedMqa* module) {
    if (!module || module->plans != 0) return CUDA_ERROR_INVALID_VALUE;
    auto status = owns(*module);
    if (status != CUDA_SUCCESS) return status;
    status = cuModuleUnload(module->cubin);
    if (status == CUDA_SUCCESS) delete module;
    return status;
}
