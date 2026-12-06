// SPDX-License-Identifier: MIT
// Host-only launch adapter for the pinned SGLang/DeepGEMM B200 WoA path.
#include "pro_wo_a_bmm.h"
#include <cuda.h>
#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <thread>

namespace {
constexpr uint32_t kGroups = 16, kN = 1024, kK = 4096, kSm = 148;
// Build as a separate adapter with its own single-entry cubin.
#if defined(DS_PRO_WOA_M8192)
constexpr int kShared[] = {208700};
constexpr uint32_t kLoadM[] = {120};
constexpr uint32_t kScaleM[] = {256};
constexpr uint32_t kScaleN[] = {128};
constexpr uint32_t kStoreM[] = {16};
constexpr const char* kFunctions[] = {
    "_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implILN4cute4UMMA5MajorE0ELS3_0ELj128ELj128ELj128ELj0ELj1024ELj4096ELj240ELj128ELj128ELj16ELj128ELj128ELj128ELj6ELj2ELj128ELj128ELj2ELb1ELj148ELb1ELb1ELNS_8GemmTypeE4ELb0EN7cutlass12float_e4m3_tES6_NS5_10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb1EEEvPijjjT28_14CUtensorMap_stSD_SD_SD_SD_",
};

int tactic(uint32_t m) { return m == 8192 ? 0 : -1; }
#else
constexpr uint32_t kScaleM[] = {128, 128, 128, 128, 128};
constexpr int kShared[] = {230204, 223036, 224060, 213820, 205116};
constexpr uint32_t kLoadM[] = {8, 16, 32, 64, 128};
constexpr uint32_t kScaleN[] = {128, 128, 128, 128, 256};
constexpr uint32_t kStoreM[] = {16, 16, 16, 16, 128};
constexpr const char* kFunctions[] = {
    "_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implILN4cute4UMMA5MajorE0ELS3_0ELj128ELj128ELj128ELj0ELj1024ELj4096ELj16ELj128ELj128ELj16ELj128ELj128ELj128ELj12ELj2ELj128ELj128ELj2ELb1ELj148ELb1ELb1ELNS_8GemmTypeE4ELb0EN7cutlass12float_e4m3_tES6_NS5_10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb1EEEvPijjjT28_14CUtensorMap_stSD_SD_SD_SD_",
    "_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implILN4cute4UMMA5MajorE0ELS3_0ELj128ELj128ELj128ELj0ELj1024ELj4096ELj32ELj128ELj128ELj16ELj128ELj128ELj128ELj11ELj2ELj128ELj128ELj2ELb1ELj148ELb1ELb1ELNS_8GemmTypeE4ELb0EN7cutlass12float_e4m3_tES6_NS5_10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb1EEEvPijjjT28_14CUtensorMap_stSD_SD_SD_SD_",
    "_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implILN4cute4UMMA5MajorE0ELS3_0ELj128ELj128ELj128ELj0ELj1024ELj4096ELj64ELj128ELj128ELj16ELj128ELj128ELj128ELj10ELj2ELj128ELj128ELj2ELb1ELj148ELb1ELb1ELNS_8GemmTypeE4ELb0EN7cutlass12float_e4m3_tES6_NS5_10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb1EEEvPijjjT28_14CUtensorMap_stSD_SD_SD_SD_",
    "_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implILN4cute4UMMA5MajorE0ELS3_0ELj128ELj128ELj128ELj0ELj1024ELj4096ELj128ELj128ELj128ELj16ELj128ELj128ELj128ELj8ELj2ELj128ELj128ELj2ELb1ELj148ELb1ELb1ELNS_8GemmTypeE4ELb0EN7cutlass12float_e4m3_tES6_NS5_10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb1EEEvPijjjT28_14CUtensorMap_stSD_SD_SD_SD_",
    "_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implILN4cute4UMMA5MajorE0ELS3_0ELj128ELj128ELj128ELj0ELj1024ELj4096ELj128ELj256ELj128ELj16ELj128ELj128ELj128ELj5ELj2ELj128ELj128ELj2ELb0ELj148ELb0ELb1ELNS_8GemmTypeE4ELb0EN7cutlass12float_e4m3_tES6_NS5_10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb1EEEvPijjjT28_14CUtensorMap_stSD_SD_SD_SD_",
};

int tactic(uint32_t m) {
    switch (m) {
        // Pinned SM100 batched 1D1D selector, with M left dynamic in both images.
        case 1: case 2: case 4: case 8: case 12: case 16: return 0;
        case 24: case 32: return 1;
        case 64: return 2;
        case 128: return 3;
        case 1024: return 4;
        default: return -1;
    }
}
#endif
uint32_t aligned_rows(uint32_t m) { return (m + 3) / 4 * 4; }

template <size_t Rank>
CUresult encode(CUtensorMap& map, CUtensorMapDataType type, const DsProWoASpan& span,
                const std::array<cuuint64_t, Rank>& global,
                const std::array<cuuint64_t, Rank - 1>& stride,
                const std::array<cuuint32_t, Rank>& box, CUtensorMapSwizzle swizzle) {
    std::array<cuuint32_t, Rank> unit;
    unit.fill(1);
    return cuTensorMapEncodeTiled(&map, type, Rank, span.data, global.data(), stride.data(),
        box.data(), unit.data(), CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

struct Epilogue {
    uint32_t* sfd = nullptr;
    uint32_t sfd_stride = 0, shape_m = 0, shape_n = 0;
    float alpha = 1.0f;
};
static_assert(sizeof(Epilogue) == 24 && offsetof(Epilogue, alpha) == 20);

CUresult resident(const DsProWoASpan& span, CUcontext context) {
    CUcontext actual{};
    unsigned memory_type{};
    CUdeviceptr base{};
    size_t extent{};
    std::array attrs{CU_POINTER_ATTRIBUTE_CONTEXT, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                     CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, CU_POINTER_ATTRIBUTE_RANGE_SIZE};
    void* result[] = {&actual, &memory_type, &base, &extent};
    auto ptr = reinterpret_cast<CUdeviceptr>(span.data);
    const auto status = cuPointerGetAttributes(attrs.size(), attrs.data(), result, ptr);
    if (status != CUDA_SUCCESS) return status;
    return actual == context && memory_type == CU_MEMORYTYPE_DEVICE && ptr >= base &&
           ptr - base <= extent && span.bytes <= extent - (ptr - base)
           ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
}

struct DsProWoABmm {
    CUmodule module{};
    CUcontext context{};
    std::thread::id owner{std::this_thread::get_id()};
    std::array<CUfunction, std::size(kFunctions)> functions{};
};

extern "C" int ds_pro_wo_a_bmm_validate(uint32_t m, const DsProWoABmmBuffers* b) {
    if (!b || tactic(m) < 0) return CUDA_ERROR_INVALID_VALUE;
    const DsProWoASpan spans[] = {b->a, b->sa, b->b, b->sb, b->d};
    const uint64_t expected[] = {m * kGroups * kK, kGroups * 8 * aligned_rows(m) * 4,
        kGroups * kN * kK, kGroups * 8 * kN * 4, m * kGroups * kN * 2};
    for (size_t i = 0; i < std::size(spans); ++i) {
        const auto p = reinterpret_cast<uintptr_t>(spans[i].data);
        if (!p || p % 16 || spans[i].bytes != expected[i] ||
            spans[i].bytes > std::numeric_limits<uintptr_t>::max() - p)
            return CUDA_ERROR_INVALID_VALUE;
        for (size_t j = 0; j < i; ++j) {
            const auto q = reinterpret_cast<uintptr_t>(spans[j].data);
            if (p < q + spans[j].bytes && q < p + spans[i].bytes)
                return CUDA_ERROR_INVALID_VALUE;
        }
    }
    return CUDA_SUCCESS;
}

extern "C" int ds_pro_wo_a_bmm_open(DsProWoABmm** output, const void* cubin, size_t bytes) {
    if (!output) return CUDA_ERROR_INVALID_VALUE;
    *output = nullptr;
    if (!cubin || bytes < 64 || std::memcmp(cubin, "\x7f" "ELF", 4))
        return CUDA_ERROR_INVALID_VALUE;
    auto module = std::unique_ptr<DsProWoABmm>(new (std::nothrow) DsProWoABmm);
    if (!module) return CUDA_ERROR_OUT_OF_MEMORY;
    auto status = cuCtxGetCurrent(&module->context);
    if (status != CUDA_SUCCESS) return status;
    if (!module->context) return CUDA_ERROR_INVALID_CONTEXT;
    CUdevice device{};
    if ((status = cuCtxGetDevice(&device)) != CUDA_SUCCESS) return status;
    int major{}, minor{}, sms{}, shared{};
    if ((status = cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device)) != CUDA_SUCCESS ||
        (status = cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device)) != CUDA_SUCCESS ||
        (status = cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device)) != CUDA_SUCCESS ||
        (status = cuDeviceGetAttribute(&shared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device)) != CUDA_SUCCESS)
        return status;
    if (major != 10 || minor != 0 || sms != kSm || shared < kShared[0]) return CUDA_ERROR_NOT_SUPPORTED;
    if ((status = cuModuleLoadData(&module->module, cubin)) != CUDA_SUCCESS) return status;
    for (size_t i = 0; i < module->functions.size(); ++i) {
        status = cuModuleGetFunction(&module->functions[i], module->module, kFunctions[i]);
        if (status == CUDA_SUCCESS)
            status = cuFuncSetAttribute(module->functions[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kShared[i]);
        if (status != CUDA_SUCCESS) {
            cuModuleUnload(module->module);
            return status;
        }
    }
    *output = module.release();
    return CUDA_SUCCESS;
}

extern "C" int ds_pro_wo_a_bmm_enqueue(DsProWoABmm* module, uint32_t m,
                                      const DsProWoABmmBuffers* b, void* stream) {
    if (!module || reinterpret_cast<uintptr_t>(stream) <= 1 || ds_pro_wo_a_bmm_validate(m, b) != CUDA_SUCCESS)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext context{};
    auto status = cuCtxGetCurrent(&context);
    if (status != CUDA_SUCCESS) return status;
    if (context != module->context || std::this_thread::get_id() != module->owner)
        return CUDA_ERROR_INVALID_CONTEXT;
    for (const auto span : {b->a, b->sa, b->b, b->sb, b->d}) {
        if ((status = resident(span, context)) != CUDA_SUCCESS) return status;
    }
    const int id = tactic(m);
    const uint32_t aligned = aligned_rows(m);
    CUtensorMap a{}, sa{}, weight{}, sb{}, d{};
    constexpr auto swizzle = CU_TENSOR_MAP_SWIZZLE_128B;
    constexpr auto plain = CU_TENSOR_MAP_SWIZZLE_NONE;
    if ((status = encode<3>(a, CU_TENSOR_MAP_DATA_TYPE_UINT8, b->a,
                          {kK, m, kGroups}, {kGroups * kK, kK}, {128, kLoadM[id], 1}, swizzle)) != CUDA_SUCCESS ||
        (status = encode<3>(weight, CU_TENSOR_MAP_DATA_TYPE_UINT8, b->b,
                           {kK, kN, kGroups}, {kK, kN * kK}, {128, 128, 1}, swizzle)) != CUDA_SUCCESS ||
        (status = encode<2>(sa, CU_TENSOR_MAP_DATA_TYPE_INT32, b->sa,
                           {aligned, 8 * kGroups}, {aligned * 4}, {kScaleM[id], 1}, plain)) != CUDA_SUCCESS ||
        (status = encode<2>(sb, CU_TENSOR_MAP_DATA_TYPE_INT32, b->sb,
                           {kN, 8 * kGroups}, {kN * 4}, {kScaleN[id], 1}, plain)) != CUDA_SUCCESS ||
        (status = encode<3>(d, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, b->d,
                           {kN, m, kGroups}, {kN * kGroups * 2, kN * 2}, {64, kStoreM[id], 1}, swizzle)) != CUDA_SUCCESS)
        return status;
    int* grouped_layout = nullptr;
    uint32_t n = kN, k = kK;
    Epilogue epilogue{};
    void* args[] = {&grouped_layout, &m, &n, &k, &epilogue, &a, &weight, &sa, &sb, &d};
    CUlaunchAttribute attrs[2]{};
    attrs[0].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    attrs[0].value.clusterDim = {2, 1, 1};
#if defined(DS_PRO_WOA_M8192)
    // Match SGLANG_DEEPGEMM_PDL for the exact wide producer.
    attrs[1].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attrs[1].value.programmaticStreamSerializationAllowed = 1;
    constexpr unsigned attr_count = 2;
#else
    constexpr unsigned attr_count = 1;
#endif
    CUlaunchConfig config{};
    config.gridDimX = kSm;
    config.gridDimY = config.gridDimZ = 1;
    config.blockDimX = 256;
    config.blockDimY = config.blockDimZ = 1;
    config.sharedMemBytes = kShared[id];
    config.hStream = static_cast<CUstream>(stream);
    config.attrs = attrs;
    config.numAttrs = attr_count;
    return cuLaunchKernelEx(&config, module->functions[id], args, nullptr);
}

extern "C" int ds_pro_wo_a_bmm_close(DsProWoABmm* module) {
    if (!module) return CUDA_ERROR_INVALID_VALUE;
    CUcontext context{};
    const auto status = cuCtxGetCurrent(&context);
    if (status != CUDA_SUCCESS) return status;
    if (context != module->context || std::this_thread::get_id() != module->owner)
        return CUDA_ERROR_INVALID_CONTEXT;
    const auto unload = cuModuleUnload(module->module);
    if (unload == CUDA_SUCCESS) delete module;
    return unload;
}
