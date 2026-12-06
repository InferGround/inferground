// S1 W-D: C ABI shell around vendored DeepGEMM (SM100 FP8/FP4 1D1D GEMM).
//
// The DeepGEMM host launcher is reused verbatim. Only its torch inputs are
// replaced: torch_shim/ gives the launcher an opaque (pointer, dtype,
// sizes, strides) tensor, so no libtorch and no Python interpreter are
// linked. The device kernel itself is JIT-compiled by DeepJIT on the B200
// from deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh.
//
// Vendor source is pinned (DeepGEMM 057ca59); the GEMM path does not include
// deep_gemm/impls/smxx_layout.cuh, so the M0-probe one-line SF-pack fix is
// not needed here. Host packed UE8M0 scale factors come from W-B.
//
// English-only code (gate: scripts/check-code-english.sh).

#include "deep_gemm_cabi.h"

#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include <torch/python.h>

#include "csrc/runtime/jit.hpp"
#include "csrc/runtime/runtime.hpp"
#include "csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp"

namespace {

thread_local std::string g_error;
bool g_ready = false;
// S1 M8: DeepJIT caches compiled kernels in Runtime::mem_cache keyed by the
// source hash only, so a CUfunction loaded into one card's CUDA context cannot
// be launched from another (CUDA_ERROR_INVALID_HANDLE). Keep one JIT runtime per
// card and rebind deep_gemm::jit before each launch, so a single process that
// switches cards (card_ffn -> set_device) keeps working.
std::string g_package_root;
int g_jit_device = -1;
std::unordered_map<int, std::shared_ptr<deep_jit::Runtime<deep_jit::CUDA>>> g_jit_by_device;

// S1 M8 teardown fix. DeepGEMM's host runtime (deep_gemm::runtime) owns a
// self-managed cuBLASLt handle; ~Runtime calls cublasLtDestroy, and in CUDA
// 13.0 that runs cublasLtShutdownCtx and double-frees during __cxa_finalize.
// The M8 teardown backtrace is exactly:
//   __cxa_finalize -> ~LazyInit<deep_gemm::Runtime> -> ~Runtime ->
//   cublasLtDestroy -> cublasLtShutdownCtx -> free -> "double free or
//   corruption (!prev)".
// Keep one reference in a leaked holder so the global LazyInit's destructor
// cannot run ~Runtime at process exit. Harmless: the process is exiting and
// the OS reclaims the address space.
std::shared_ptr<deep_gemm::Runtime>* g_dg_runtime_keepalive = nullptr;

void keep_dg_runtime_alive() {
    if (g_dg_runtime_keepalive == nullptr)
        g_dg_runtime_keepalive =
            new std::shared_ptr<deep_gemm::Runtime>(deep_gemm::runtime.get());
}

int fail(const std::string& message) {
    g_error = message;
    return DG_ERR_RUNTIME;
}

int ensure_jit_device() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess)
        return fail("dg_gemm_1d1d: cudaGetDevice failed");
    if (device == g_jit_device and g_ready)
        return DG_OK;
    const auto iterator = g_jit_by_device.find(device);
    if (iterator != g_jit_by_device.end()) {
        const auto runtime = iterator->second;
        deep_gemm::jit =
            deep_jit::LazyInit<deep_jit::Runtime<deep_jit::CUDA>>([runtime] { return runtime; });
    } else {
        deep_gemm::init_jit(g_package_root);
        deep_gemm::jit->default_compiler_options.arch = "100a";
        g_jit_by_device[device] = deep_gemm::jit.get();
    }
    g_jit_device = device;
    return DG_OK;
}

c10::ScalarType to_scalar_type(const int32_t dtype) {
    switch (dtype) {
        case DG_DTYPE_F8_E4M3: return c10::kFloat8_e4m3fn;
        case DG_DTYPE_FP4:     return c10::kInt8;  // kPackedFP4
        case DG_DTYPE_INT32:   return c10::kInt;
        case DG_DTYPE_BF16:    return c10::kBFloat16;
        case DG_DTYPE_F32:     return c10::kFloat;
        default:               return c10::ScalarType::Float;
    }
}

torch::Tensor as_tensor(const dg_tensor* t) {
    if (t == nullptr or t->data == nullptr)
        throw std::runtime_error("null tensor");
    if (t->ndim < 1 or t->ndim > 3)
        throw std::runtime_error("tensor rank must be 1..3");
    const std::vector<int64_t> sizes(t->sizes, t->sizes + t->ndim);
    const std::vector<int64_t> strides(t->strides, t->strides + t->ndim);
    return torch::Tensor(t->data, to_scalar_type(t->dtype), sizes, strides);
}

}  // namespace

extern "C" const char* dg_last_error(void) {
    return g_error.c_str();
}

extern "C" int dg_init(const char* package_root) {
    try {
        if (package_root == nullptr or *package_root == 0)
            return fail("dg_init: package_root is empty");
        // The DeepJIT disk cache is read at Runtime construction, so the env
        // must be set before init_jit installs the lazy constructor.
        if (const char* cache = std::getenv("DS_GEMM_CACHE"); cache != nullptr and *cache != 0)
            setenv("JIT_CACHE_DIR", cache, 1);
        g_package_root = package_root;
        deep_gemm::init_jit(package_root);
        // Force the architecture-specific SM100 target. DeepJIT emits
        // --gpu-architecture=sm_<arch> for --cubin, which keeps .target
        // sm_100a (verified: tcgen05.mma.kind::f8f6f4 accepted by ptxas).
        deep_gemm::jit->default_compiler_options.arch = "100a";
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess)
            return fail("dg_init: cudaGetDevice failed");
        g_jit_by_device[device] = deep_gemm::jit.get();
        g_jit_device = device;
        g_ready = true;
        g_error.clear();
        return DG_OK;
    } catch (const std::exception& e) {
        return fail(std::string("dg_init: ") + e.what());
    }
}

extern "C" int dg_mk_alignment(void) {
    // heuristics_runtime is a LazyInit (installed by init_jit); operator->
    // throws when unset, so fall back to the SM100 default 128.
    try {
        return static_cast<int>(
            deep_gemm::heuristics_runtime->get_mk_alignment_for_contiguous_layout());
    } catch (...) {
        return 128;
    }
}

extern "C" int dg_gemm_1d1d(const dg_tensor* a, const dg_tensor* sfa,
                            const dg_tensor* b, const dg_tensor* sfb,
                            const dg_tensor* d, const dg_tensor* masked_m,
                            int32_t num_groups, int32_t m, int32_t n, int32_t k,
                            int32_t expected_m, int32_t gran_k_a, int32_t gran_k_b,
                            int32_t masked, void* stream) {
    try {
        if (not g_ready)
            return fail("dg_gemm_1d1d: dg_init was not called");
        if (num_groups < 1 or m < 1 or n < 1 or k < 1)
            return fail("dg_gemm_1d1d: non-positive shape");

        // S1 M8: rebind deep_gemm::jit to the current card before touching the
        // cached kernels (no-op when the device did not change).
        if (ensure_jit_device() != DG_OK)
            return DG_ERR_RUNTIME;
        // Keep the DeepGEMM host runtime alive past process exit (teardown fix).
        keep_dg_runtime_alive();

        if (const char* dbg = std::getenv("DG_DEBUG_DEVICE"); dbg != nullptr and *dbg != 0) {
            int current = 0;
            cudaGetDevice(&current);
            std::fprintf(stderr,
                         "[dg-debug] dev=%d g_jit_device=%d stream_slot=%p jit=%p\n",
                         current, g_jit_device,
                         reinterpret_cast<void*>(at::cuda::current_stream_slot()),
                         static_cast<void*>(deep_gemm::jit.get().get()));
        }

        const auto tensor_a = as_tensor(a);
        const auto tensor_sfa = as_tensor(sfa);
        const auto tensor_b = as_tensor(b);
        const auto tensor_sfb = as_tensor(sfb);
        const auto tensor_d = as_tensor(d);
        const auto epilogue = std::make_shared<deep_gemm::IdentityEpilogue>();
        const std::string compiled_dims = "";

        // Honor the caller stream: the DeepGEMM launchers read the current
        // stream through the shim when no explicit stream is set.
        cudaStream_t previous = at::cuda::current_stream_slot();
        if (stream != nullptr)
            at::cuda::current_stream_slot() = static_cast<cudaStream_t>(stream);

        if (masked != 0) {
            if (masked_m == nullptr)
                return fail("dg_gemm_1d1d: masked_m is required when masked=1");
            const auto tensor_m = as_tensor(masked_m);
            deep_gemm::sm100_m_grouped_fp8_fp4_gemm_masked_1d1d(
                tensor_a, tensor_sfa, tensor_b, tensor_sfb, tensor_d, tensor_m,
                num_groups, m, n, k, expected_m, gran_k_a, gran_k_b,
                cute::UMMA::Major::K, cute::UMMA::Major::K, compiled_dims, epilogue);
        } else {
            if (num_groups != 1)
                return fail("dg_gemm_1d1d: dense path requires num_groups=1");
            deep_gemm::sm100_fp8_fp4_gemm_1d1d(
                tensor_a, tensor_sfa, tensor_b, tensor_sfb, std::nullopt, tensor_d,
                m, n, k, gran_k_a, gran_k_b,
                cute::UMMA::Major::K, cute::UMMA::Major::K, compiled_dims, epilogue);
        }

        at::cuda::current_stream_slot() = previous;
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
            return fail(std::string("dg_gemm_1d1d: CUDA error: ") + cudaGetErrorString(err));
        g_error.clear();
        return DG_OK;
    } catch (const std::exception& e) {
        return fail(std::string("dg_gemm_1d1d: ") + e.what());
    }
}

extern "C" int dg_gemm_contiguous_1d1d(const dg_tensor* a, const dg_tensor* sfa,
                                       const dg_tensor* b, const dg_tensor* sfb,
                                       const dg_tensor* d, const dg_tensor* m_indices,
                                       int32_t num_groups, int32_t m, int32_t n, int32_t k,
                                       int32_t gran_k_a, int32_t gran_k_b, void* stream) {
    try {
        if (not g_ready)
            return fail("dg_gemm_contiguous_1d1d: dg_init was not called");
        if (num_groups < 1 or m < 1 or n < 1 or k < 1)
            return fail("dg_gemm_contiguous_1d1d: non-positive shape");
        if (m_indices == nullptr)
            return fail("dg_gemm_contiguous_1d1d: m_indices is required");

        // The masked/contiguous m-grouped launcher fixes BLOCK_M to the
        // contiguous-layout alignment (SM100 = 128). The flattened 2D TMA
        // store overruns the next group when total M is not a multiple of it
        // (same contract as dg_gemm_1d1d masked, upstream issue #15).
        if (m % dg_mk_alignment() != 0)
            return fail("dg_gemm_contiguous_1d1d: m is not a multiple of dg_mk_alignment()");

        if (ensure_jit_device() != DG_OK)
            return DG_ERR_RUNTIME;
        // Keep the DeepGEMM host runtime alive past process exit (teardown fix).
        keep_dg_runtime_alive();

        const auto tensor_a = as_tensor(a);
        const auto tensor_sfa = as_tensor(sfa);
        const auto tensor_b = as_tensor(b);
        const auto tensor_sfb = as_tensor(sfb);
        const auto tensor_d = as_tensor(d);
        const auto tensor_m = as_tensor(m_indices);
        const auto epilogue = std::make_shared<deep_gemm::IdentityEpilogue>();
        const std::string compiled_dims = "";

        cudaStream_t previous = at::cuda::current_stream_slot();
        if (stream != nullptr)
            at::cuda::current_stream_slot() = static_cast<cudaStream_t>(stream);

        deep_gemm::sm100_m_grouped_fp8_fp4_gemm_contiguous_1d1d(
            tensor_a, tensor_sfa, tensor_b, tensor_sfb, tensor_d, tensor_m,
            num_groups, m, n, k, gran_k_a, gran_k_b,
            cute::UMMA::Major::K, cute::UMMA::Major::K, compiled_dims,
            false, false, std::nullopt, epilogue);

        at::cuda::current_stream_slot() = previous;
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
            return fail(std::string("dg_gemm_contiguous_1d1d: CUDA error: ") + cudaGetErrorString(err));
        g_error.clear();
        return DG_OK;
    } catch (const std::exception& e) {
        return fail(std::string("dg_gemm_contiguous_1d1d: ") + e.what());
    }
}
