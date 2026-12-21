#include "d41f_abi.h"
#include "d41f_abi_lib.h"
#include "d41f_internal.h"
#include "d41f_graph_probe.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/torch.h>
#include <torch/version.h>

#include <atomic>
#include <climits>
#include <cstdio>
#include <dlfcn.h>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <link.h>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <cuda_runtime.h>

#include <cstdlib>

#include <deep_jit/backend/cuda/kernel.hpp>

#include "apis/gemm.hpp"
#include "apis/hyperconnection.hpp"
#include "apis/mega_gate.hpp"
#include "apis/mega_moe.hpp"

#ifdef D41F_WITH_NATIVE_PAGED_INDEX
#include "apis/attention.hpp"
#include "cuda_kernels/config.h"
#include "cuda_kernels/v3/topk_select.h"
#include "cuda_kernels/v3_fp32/topk_select.h"
#endif

namespace {

void set_error(const std::string &message) {
    d41f_internal_set_error(message.c_str());
}

/* One line before and one after a prenorm-GEMM vendor call, plus the exception
 * text on failure, all behind DS41F_HC_PRENORM_TRACE (off by default, so a
 * production call pays one static initialisation and nothing else).
 *
 * Why it exists: the first device run of the prenorm GEMM's parity test failed
 * with "vendor chain 0" -- the partials were right and a later call in the chain
 * returned OK without writing. A stderr trace says which call ran, with which
 * geometry and pointers, without changing the ABI or the return codes. */
bool hc_prenorm_trace_enabled() {
    static const bool enabled = std::getenv("DS41F_HC_PRENORM_TRACE") != nullptr;
    return enabled;
}

/* Wraps a caller descriptor without taking ownership. Sizes and strides are
 * copied from the ABI descriptor; the gate has already checked that the last
 * stride is 1 and that the row stride covers the row extent. */
torch::Tensor wrap(const d41f_tensor *tensor, torch::ScalarType dtype) {
    std::vector<int64_t> sizes(tensor->shape, tensor->shape + tensor->ndim);
    std::vector<int64_t> strides(tensor->stride, tensor->stride + tensor->ndim);
    return torch::from_blob(tensor->data, sizes, strides,
                            torch::TensorOptions().dtype(dtype).device(torch::kCUDA));
}

#if TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR == 14 && TORCH_VERSION_PATCH == 1
// Read the build note from the mapped CUDA ELF. Its file path alone does not
// identify the original copy implementation.
bool has_reference_torch_cuda_build_id(const dl_phdr_info &library) {
    constexpr unsigned char note[] = {
        4, 0, 0, 0, 20, 0, 0, 0, NT_GNU_BUILD_ID, 0, 0, 0, 'G', 'N', 'U', 0,
        0x34, 0xc5, 0x65, 0xc9, 0x78, 0x66, 0x24, 0x73, 0x23, 0x32,
        0x74, 0x64, 0x2e, 0xcc, 0xe4, 0x26, 0x49, 0x56, 0x12, 0x02,
    };
    for (size_t i = 0; i < library.dlpi_phnum; ++i) {
        const auto &header = library.dlpi_phdr[i];
        if (header.p_type == PT_NOTE && header.p_filesz == sizeof(note)
            && std::memcmp(reinterpret_cast<const void *>(library.dlpi_addr + header.p_vaddr),
                           note, sizeof(note)) == 0)
            return true;
    }
    return false;
}

struct IndexCastLibraries {
    bool coherent = true;
    bool torch_cuda_build = false;
    const char *torch_cuda = nullptr;
    const char *torch_cpu = nullptr;
    const char *c10 = nullptr;
    const char *c10_cuda = nullptr;
    const char *cudart = nullptr;
    const char *torch_nvshmem = nullptr;
    const char *nvshmem = nullptr;
    const char *nccl = nullptr;
};

int check_index_cast_library(dl_phdr_info *info, size_t, void *data) {
    auto &loaded = *static_cast<IndexCastLibraries *>(data);
    const std::string_view mapped(info->dlpi_name);
    const std::string_view name = mapped.substr(mapped.find_last_of('/') + 1);
    if (!(name.starts_with("libtorch") || name.starts_with("libc10")
          || name.starts_with("libcudart.so") || name.starts_with("libnvshmem_host.so")
          || name.starts_with("libnccl.so")))
        return 0;
    // Torch's ELF RPATH can report an absolute path containing ../.. .
    char canonical[PATH_MAX];
    if (!::realpath(info->dlpi_name, canonical)) {
        loaded.coherent = false;
        return 0;
    }
    const std::string_view path(canonical);
    // The reference DeepInfer environment's library directories (each ending in '/') are
    // deployment paths: DS41F_REFERENCE_{TORCH,CU13,NVSHMEM,NCCL}_LIB_DIR. An unset
    // directory makes the libraries incoherent, so the original cast stays refused.
    const auto directory = [](const char *name) {
        const char *value = std::getenv(name);
        return std::string_view(value ? value : "");
    };
    const std::string_view torch = directory("DS41F_REFERENCE_TORCH_LIB_DIR");
    const std::string_view cu130 = directory("DS41F_REFERENCE_CU13_LIB_DIR");
    const std::string_view nvshmem = directory("DS41F_REFERENCE_NVSHMEM_LIB_DIR");
    const std::string_view nccl = directory("DS41F_REFERENCE_NCCL_LIB_DIR");
    if (torch.empty() || cu130.empty() || nvshmem.empty() || nccl.empty())
        loaded.coherent = false;

    if (name.starts_with("libtorch") || name.starts_with("libc10")) {
        loaded.coherent &= path.starts_with(torch);
        if (name == "libtorch_cuda.so") {
            loaded.torch_cuda = info->dlpi_name;
            loaded.torch_cuda_build = has_reference_torch_cuda_build_id(*info);
        } else if (name == "libtorch_cpu.so") {
            loaded.torch_cpu = info->dlpi_name;
        } else if (name == "libc10.so") {
            loaded.c10 = info->dlpi_name;
        } else if (name == "libc10_cuda.so") {
            loaded.c10_cuda = info->dlpi_name;
        } else if (name == "libtorch_nvshmem.so") {
            loaded.torch_nvshmem = info->dlpi_name;
        }
    } else if (name.starts_with("libcudart.so")) {
        loaded.coherent &= path.starts_with(cu130);
        loaded.cudart = info->dlpi_name;
    } else if (name.starts_with("libnvshmem_host.so")) {
        loaded.coherent &= path.starts_with(nvshmem);
        loaded.nvshmem = info->dlpi_name;
    } else if (name.starts_with("libnccl.so")) {
        loaded.coherent &= path.starts_with(nccl);
        loaded.nccl = info->dlpi_name;
    }
    return 0;
}

bool reference_index_cast_libraries_loaded() {
    static const bool verified = [] {
        IndexCastLibraries loaded;
        dl_iterate_phdr(check_index_cast_library, &loaded);
        if (!loaded.coherent || !loaded.torch_cuda_build || !loaded.torch_cuda || !loaded.torch_cpu
            || !loaded.c10 || !loaded.c10_cuda || !loaded.cudart || !loaded.torch_nvshmem
            || !loaded.nvshmem || !loaded.nccl)
            return false;
        std::fprintf(stderr, "DS41F_R10_OBSERVED_ORIGINAL_INDEX_CAST_LIBRARIES "
            "torch=2.14.1+cu130 build_id=34c565c978662473233274642ecce42649561202 "
            "libtorch_cuda=%s libtorch_cpu=%s libc10=%s libc10_cuda=%s libcudart=%s "
            "libtorch_nvshmem=%s libnvshmem_host=%s libnccl=%s\n",
            loaded.torch_cuda, loaded.torch_cpu, loaded.c10, loaded.c10_cuda, loaded.cudart,
            loaded.torch_nvshmem, loaded.nvshmem, loaded.nccl);
        return true;
    }();
    return verified;
}
#endif
}  // namespace

extern "C" void d41f_original_index_weights_bf16_drop(void *owner) {
    delete static_cast<torch::Tensor *>(owner);
}

extern "C" int32_t d41f_original_index_weights_bf16(
    const d41f_tensor *source, d41f_tensor *output, void **owner, void *stream) {
#if TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR == 14 && TORCH_VERSION_PATCH == 1
    if (!source || !source->data || !output || !owner || *owner || !stream)
        return D41F_ERR_INVALID;
    const auto rows = source->shape[0];
    if (!(rows == 1 || rows == 8 || rows == 16 || rows == 32 || rows == 128 || rows == 512
          || rows == 1024) || source->ndim != 2 || source->dtype != D41F_DTYPE_F32
        || source->shape[1] != 32 || source->stride[0] != 1056 || source->stride[1] != 1
        || reinterpret_cast<uintptr_t>(source->data) % 128 != 0)
        return D41F_ERR_SHAPE;
    try {
        if (!d41f_original_dg_profile_active() || !reference_index_cast_libraries_loaded()) {
            set_error("original index BF16 cast requires the verified DeepInfer Torch/driver libraries");
            return D41F_ERR_UNSUPPORTED;
        }
        const auto device = c10::cuda::current_device();
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
            static_cast<cudaStream_t>(stream), device));
        // This is the same _to_copy and TensorIterator path as the Python
        // .bfloat16() on the last 32 columns of the merged projection.
        auto result = wrap(source, at::kFloat).to(at::kBFloat16);
        if (!result.is_cuda() || result.get_device() != device || result.scalar_type() != at::kBFloat16
            || result.dim() != 2 || result.size(0) != rows || result.size(1) != 32
            || !result.is_contiguous() || result.stride(1) != 1)
            throw std::runtime_error("unexpected BF16 index weight destination");
        // An M=1 view is dense already, so Preserve may retain its unused
        // leading stride. Carry the stride returned by the original allocator.
        const auto row_stride = result.stride(0);
        if (row_stride != 32 && !(rows == 1 && row_stride == 1056))
            throw std::runtime_error("unexpected BF16 index weight row stride");
        auto tensor = std::make_unique<torch::Tensor>(std::move(result));
        *output = d41f_tensor{tensor->data_ptr(), {rows, 32}, {row_stride, 1}, 2, D41F_DTYPE_BF16};
        *owner = tensor.release();
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("original index weight BF16 cast: ") + error.what());
        return D41F_ERR_BACKEND;
    }
#else
    (void)source;
    (void)output;
    (void)owner;
    (void)stream;
    set_error("original index BF16 cast requires compile-time PyTorch 2.14.1");
    return D41F_ERR_UNSUPPORTED;
#endif
}

extern "C" int32_t d41f_gemm_fp8_block(const d41f_tensor *a, const d41f_tensor *sfa,
                                       const d41f_tensor *b, const d41f_tensor *sfb,
                                       d41f_tensor *d, int32_t recipe_gran_m_a,
                                       int32_t recipe_gran_n_b, int32_t recipe_gran_k,
                                       void *stream) {
    const int32_t status = d41f_int_block_gemm_validate(a, sfa, b, sfb, d, recipe_gran_m_a,
                                                       recipe_gran_n_b, recipe_gran_k, nullptr,
                                                       nullptr, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    if (d41f_backend_ready() == 0u) {
        set_error("fp8 block gemm: the vendor backend is not initialised (call d41f_backend_init "
                  "with deep_gemm_root, cutlass_include and cuda_home first)");
        return D41F_ERR_BACKEND;
    }

    try {
        auto ta = wrap(a, torch::kFloat8_e4m3fn);
        auto tsfa = wrap(sfa, torch::kFloat);
        auto tb = wrap(b, torch::kFloat8_e4m3fn);
        auto tsfb = wrap(sfb, torch::kFloat);
        auto td = wrap(d, d->dtype == D41F_DTYPE_BF16 ? torch::kBFloat16 : torch::kFloat);

        // Pin the caller's stream instead of trusting torch's current stream.
        auto guard_stream =
            at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), ta.get_device());
        c10::cuda::CUDAStreamGuard guard(guard_stream);

        // Shape is [M, K] @ [N, K].T, i.e. the NT kernel; `compiled_dims="nk"`
        // is the default for it. `disable_ue8m0_cast=false` lets DeepGEMM
        // truncate the f32 scales to their ue8m0 exponent (the same truncation
        // V4.1 already applied when it rounded the scales at cast time).
        deep_gemm::gemm::fp8_fp4_gemm_nt(
            {ta, tsfa}, {tb, tsfb}, td, std::nullopt,
            std::make_optional(std::make_tuple(static_cast<int>(recipe_gran_m_a),
                                              static_cast<int>(recipe_gran_n_b),
                                              static_cast<int>(recipe_gran_k))),
            std::nullopt, std::nullopt, "nk", false, std::nullopt, nullptr);
    } catch (const std::exception &error) {
        set_error(std::string("fp8 block gemm: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error("fp8 block gemm: non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
    return D41F_OK;
}

/* The same NT kernel with the weight's post-transform per-row word table.
 *
 * `wrap(sfb, torch::kInt)` is the only difference from the block binding. The
 * pair transform sees an f32 sfa and an int32 sfb: it packs the f32 side to
 * int32 and checks the int32 side's MN-major layout, returning it unchanged
 * (vendor/DeepGEMM/csrc/apis/layout.hpp:47-66). That is the reference's own
 * call at linear.py:165, whose load-time transform already broadcast the block
 * scales onto every row. */
extern "C" int32_t d41f_gemm_fp8_block_row_sf(
    const d41f_tensor *a, const d41f_tensor *sfa, const d41f_tensor *b,
    const d41f_tensor *sfb, d41f_tensor *d, int32_t recipe_gran_mn_a,
    int32_t recipe_gran_mn_b, int32_t recipe_gran_k, void *stream) {
    const int32_t status = d41f_int_block_gemm_row_sf_validate(
        a, sfa, b, sfb, d, recipe_gran_mn_a, recipe_gran_mn_b, recipe_gran_k, nullptr, nullptr,
        nullptr);
    if (status != D41F_OK) {
        return status;
    }
    if (d41f_backend_ready() == 0u) {
        set_error("fp8 row-sf gemm: the vendor backend is not initialised (call d41f_backend_init "
                  "with deep_gemm_root, cutlass_include and cuda_home first)");
        return D41F_ERR_BACKEND;
    }

    try {
        auto ta = wrap(a, torch::kFloat8_e4m3fn);
        auto tsfa = wrap(sfa, torch::kFloat);
        auto tb = wrap(b, torch::kFloat8_e4m3fn);
        auto tsfb = wrap(sfb, torch::kInt);
        auto td = wrap(d, d->dtype == D41F_DTYPE_BF16 ? torch::kBFloat16 : torch::kFloat);

        // Pin the caller's stream instead of trusting torch's current stream.
        auto guard_stream =
            at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), ta.get_device());
        c10::cuda::CUDAStreamGuard guard(guard_stream);

        deep_gemm::gemm::fp8_fp4_gemm_nt(
            {ta, tsfa}, {tb, tsfb}, td, std::nullopt,
            std::make_optional(std::make_tuple(static_cast<int>(recipe_gran_mn_a),
                                              static_cast<int>(recipe_gran_mn_b),
                                              static_cast<int>(recipe_gran_k))),
            std::nullopt, std::nullopt, "nk", false, std::nullopt, nullptr);
    } catch (const std::exception &error) {
        set_error(std::string("fp8 row-sf gemm: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error("fp8 row-sf gemm: non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
    return D41F_OK;
}

/* GD7 T1: the block GEMM on already-packed activation scale factors.
 *
 * The only difference from the block binding above is the activation's second
 * operand: `wrap(sfa, torch::kInt)` instead of `torch::kFloat`. DeepGEMM's pair
 * transform applies its two per-tensor transforms independently
 * (vendor/DeepGEMM/csrc/apis/layout.hpp:60-66). For the int32 sfa with gran_mn 1
 * and gran_k 32 it takes the `sf.scalar_type() == torch::kInt` branch
 * (layout.hpp:57-59), which *checks* the MN-major TMA-aligned word layout and
 * returns the tensor unchanged: no `transpose_and_pack_fp32_into_ue8m0` launch.
 * The f32 sfb keeps its own transform, which is the weight-side pack this item
 * does not touch (see the header's note).
 *
 * Everything after the transform is the same code path: both forms are int32
 * words by the time `sm100_fp8_fp4_gemm_1d1d` dispatches (gemm.hpp:123-129), so
 * a call that reaches the kernel with the same words runs the same kernel on the
 * same operands and produces the same bits. */
extern "C" int32_t d41f_gemm_fp8_block_packed(
    const d41f_tensor *a, const d41f_tensor *sfa, const d41f_tensor *b,
    const d41f_tensor *sfb, d41f_tensor *d, int32_t recipe_gran_mn_a,
    int32_t recipe_gran_mn_b, int32_t recipe_gran_k, void *stream) {
    const int32_t status = d41f_int_block_gemm_packed_validate(
        a, sfa, b, sfb, d, recipe_gran_mn_a, recipe_gran_mn_b, recipe_gran_k, nullptr, nullptr,
        nullptr);
    if (status != D41F_OK) {
        return status;
    }
    if (d41f_backend_ready() == 0u) {
        set_error("fp8 packed gemm: the vendor backend is not initialised (call "
                  "d41f_backend_init with deep_gemm_root, cutlass_include and cuda_home first)");
        return D41F_ERR_BACKEND;
    }

    try {
        auto ta = wrap(a, torch::kFloat8_e4m3fn);
        auto tsfa = wrap(sfa, torch::kInt);
        auto tb = wrap(b, torch::kFloat8_e4m3fn);
        // The gate has already tied the sfb dtype to the recipe, so this is a
        // translation of a form the caller named, not a guess.
        auto tsfb = wrap(sfb, sfb->dtype == D41F_DTYPE_I32 ? torch::kInt : torch::kFloat);
        auto td = wrap(d, d->dtype == D41F_DTYPE_BF16 ? torch::kBFloat16 : torch::kFloat);

        // Pin the caller's stream instead of trusting torch's current stream.
        auto guard_stream =
            at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), ta.get_device());
        c10::cuda::CUDAStreamGuard guard(guard_stream);

        deep_gemm::gemm::fp8_fp4_gemm_nt(
            {ta, tsfa}, {tb, tsfb}, td, std::nullopt,
            std::make_optional(std::make_tuple(static_cast<int>(recipe_gran_mn_a),
                                              static_cast<int>(recipe_gran_mn_b),
                                              static_cast<int>(recipe_gran_k))),
            std::nullopt, std::nullopt, "nk", false, std::nullopt, nullptr);
    } catch (const std::exception &error) {
        set_error(std::string("fp8 packed gemm: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error("fp8 packed gemm: non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
    return D41F_OK;
}

/* ---------------------------------------------------------------------------
 * The standalone MXFP8 activation cast has NO vendor
 * binding, on purpose, and this comment is the evidence trail.
 *
 * The entry `d41f_cast_fp8_block` is defined by d41f_lib_ops.cpp in every build,
 * including DS41F_WITH_VENDOR=1. It is not a stub standing in for a kernel: the
 * pinned vendor tree has no standalone cast to call.
 *
 *   * The per-token cast V4.1 uses is `deep_gemm.per_token_cast`
 *     (deepinfer/model_executor/layers/linear.py:17-25), which lives in
 *     DeepGEMM's *Python/TileLang* layer. Only `vendor/DeepGEMM/csrc` and
 *     `vendor/DeepGEMM/deep_gemm/include` are vendored here
 *     (`vendor/DeepGEMM/deep_gemm/` holds `include/` alone), so that entry point
 *     does not exist in this tree: `grep -rn per_token vendor/DeepGEMM` has no
 *     cast hit at all.
 *   * `vendor/DeepGEMM/csrc/apis/` exposes GEMMs (`gemm.hpp`), the MoE family
 *     (`mega_gate.hpp`, `mega_moe.hpp`), einsum, mHC, attention, and the layout
 *     transforms (`layout.hpp`). It has no cast.
 *   * The two casts that do exist are folded inside kernels and are already
 *     bound by their own groups: FlashMLA's `fused_norm_rope_attn_rope_cast_*`
 *     (this file) and the mega-MoE epilogue inside
 *     `sm100_fp8_fp4_mega_moe`. Neither can be asked to cast an
 *     arbitrary activation buffer, and calling one for its cast would mean
 *     fabricating the norm/rope/attention or the whole MoE around it.
 *   * `layout.hpp`'s `get_mn_major_tma_aligned_packed_ue8m0_tensor` is a *scale
 *     packer*, not a cast: it takes fp32 scale factors that already exist and
 *     lays them out for TMA. It cannot produce the scales either.
 *
 * So binding anything here would be a fake vendor call; the entry stays on the
 * host reference (f32 arithmetic, no CUDA, no torch) and the header says so.
 * Consequence for callers: `d41f_cast_fp8_block` reads and writes HOST memory.
 * A device-resident activation must be brought to the host first (the layer
 * driver's taps are host buffers), or a device cast has to be exported as a
 * kernel in its own right -- that is a new gap, not this binding.
 * ------------------------------------------------------------------------- */

/* ---------------------------------------------------------------------------
 * FlashMLA's fused norm + rope + attention +
 * rope + cast entries, `fused_norm_rope_attn_rope_cast_fwd` (prefill) and
 * `..._decode` (decode), from
 * vendor/FlashMLA/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp:32 and :190.
 *
 * Why the declarations below are transcribed instead of included: FlashMLA's
 * csrc/api ships no header for these two entries (common.h only has bf16, Arch
 * and the KU_CHECK macros), and common.h pulls <kerutils/supplemental/...> plus
 * the SM100 kernel instantiation headers, which this crate's include set does
 * not carry (build.rs owns it and stays untouched here). The declarations
 * are byte-for-byte the vendor signatures; a syntax-only compile against the
 * vendor headers keeps them honest.
 *
 * In a `DS41F_WITH_FLASHMLA` build they are strong, so that the linker extracts
 * the FlashMLA objects from the archive for *every* consumer of this library - not
 * only for the package's own test binaries, which is all that a link argument on the
 * shim's build script reaches. Without this a downstream binary (the CLI, for
 * instance) links the archive but never pulls these members in, and the entry
 * reports the symbol as missing even though it was compiled.
 *
 * Otherwise they are weak: a build that links FlashMLA's objects binds the calls, and a
 * build that does not still links, with the entry reporting D41F_ERR_BACKEND
 * and naming the missing symbol instead of failing at process start.
 * ------------------------------------------------------------------------- */

extern std::vector<at::Tensor> fused_norm_rope_attn_rope_cast_fwd(
    const at::Tensor &q, const at::Tensor &kv, const at::Tensor &indices, float sm_scale, int d_v,
    const std::optional<at::Tensor> &attn_sink, const std::optional<at::Tensor> &topk_length,
    bool enable_q_norm, float rms_norm_eps, const at::Tensor &token_positions,
    bool is_rope_neox_style, uint32_t rope_dim, const at::Tensor &cos_sin_cache,
    uint32_t n_wv_group, uint32_t num_per_channels, bool use_tma_aligned_col_major_sf,
    bool round_sf, bool use_packed_ue8m0)
#ifdef DS41F_WITH_FLASHMLA
    ;
#else
    __attribute__((weak));
#endif

extern std::vector<at::Tensor> fused_norm_rope_attn_rope_cast_decode(
    const at::Tensor &q, const at::Tensor &kv, const at::Tensor &indices, float sm_scale, int d_v,
    const std::optional<at::Tensor> &attn_sink, const std::optional<at::Tensor> &topk_length,
    const std::optional<at::Tensor> &extra_kv, const std::optional<at::Tensor> &extra_indices,
    const std::optional<at::Tensor> &extra_topk_length, bool enable_q_norm, float rms_norm_eps,
    const at::Tensor &token_positions, bool is_rope_neox_style, uint32_t rope_dim,
    const at::Tensor &cos_sin_cache, uint32_t n_wv_group, uint32_t num_per_channels,
    bool use_tma_aligned_col_major_sf, bool round_sf, bool use_packed_ue8m0)
#ifdef DS41F_ORIGINAL_FLASHMLA_PATH
    ;
#else
    __attribute__((weak));
#endif

#ifdef DS41F_ORIGINAL_FLASHMLA_PATH
extern "C" int Py_IsInitialized(void);
#endif

namespace {

#ifdef DS41F_ORIGINAL_FLASHMLA_PATH
std::atomic<uint64_t> original_mla_prefill_enqueues{0};
std::atomic<uint64_t> original_mla_decode_enqueues{0};
std::atomic<uint64_t> original_mla_sparse_without_lengths{0};

const char *original_mla_path() {
    static const char *const path = []() -> const char * {
        Dl_info prefill{}, decode{};
        if (Py_IsInitialized() != 0 ||
            dladdr(reinterpret_cast<void *>(fused_norm_rope_attn_rope_cast_fwd), &prefill) == 0 ||
            dladdr(reinterpret_cast<void *>(fused_norm_rope_attn_rope_cast_decode), &decode) == 0 ||
            !prefill.dli_fname || !decode.dli_fname ||
            std::string_view(prefill.dli_fname) != DS41F_ORIGINAL_FLASHMLA_PATH ||
            std::string_view(decode.dli_fname) != DS41F_ORIGINAL_FLASHMLA_PATH) {
            return nullptr;
        }
        return prefill.dli_fname;
    }();
    return path;
}
#endif

/* Stream discipline, identical to d41f_gemm_fp8_block above: pin the caller's
 * stream rather than trusting torch's current stream. */
std::optional<at::cuda::CUDAStream> mla_stream(void *stream, const torch::Tensor &like) {
    if (stream == nullptr) {
        return std::nullopt;
    }
    return at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), like.get_device());
}

std::optional<at::Tensor> mla_optional(const d41f_tensor *tensor, torch::ScalarType dtype) {
    if (tensor == nullptr) {
        return std::nullopt;
    }
    return wrap(tensor, dtype);
}

/* The vendor allocates its own outputs and returns them; the caller's buffers
 * are the ABI's contract, so the values are copied into them. The scale-factor
 * view the vendor builds has exactly the strides this ABI requires
 * (stride[0] == 1, stride[2] == align4(s_q), stride[1] == words*align4(s_q)),
 * so the copy is a straight element-wise copy. */
void mla_copy_out(torch::Tensor &dst, const at::Tensor &src) {
    dst.copy_(src);
}

std::vector<at::Tensor> mla_prefill_on_current_stream(
    const d41f_mla_prefill_fused_args *args, const at::Tensor &tq) {
    auto kv = wrap(args->kv, torch::kBFloat16);
    auto indices = wrap(args->indices, torch::kInt32);
    auto positions = wrap(args->token_positions, torch::kInt32);
    auto cos_sin = wrap(args->cos_sin_cache, torch::kFloat);
    auto sink = mla_optional(args->attn_sink, torch::kFloat);
    auto length = mla_optional(args->topk_length, torch::kInt32);
#ifdef DS41F_ORIGINAL_FLASHMLA_PATH
    TORCH_CHECK(original_mla_path(), "Original FlashMLA prefill symbol ownership changed");
#endif
    auto outputs = fused_norm_rope_attn_rope_cast_fwd(
        tq, kv, indices, args->sm_scale, args->d_v, sink, length,
        args->enable_q_norm != 0, args->rms_norm_eps, positions,
        args->is_rope_neox_style != 0, static_cast<uint32_t>(args->rope_dim), cos_sin,
        static_cast<uint32_t>(args->n_wv_group), static_cast<uint32_t>(args->num_per_channels),
        args->use_tma_aligned_col_major_sf != 0, args->round_sf != 0,
        args->use_packed_ue8m0 != 0);
#ifdef DS41F_ORIGINAL_FLASHMLA_PATH
    original_mla_prefill_enqueues.fetch_add(1, std::memory_order_relaxed);
#endif
    return outputs;
}

}  // namespace

extern "C" const char *d41f_mla_original_owner(uint64_t *prefill, uint64_t *decode, uint64_t *sparse_without_lengths) {
    if (!prefill || !decode || !sparse_without_lengths) return nullptr;
#ifdef DS41F_ORIGINAL_FLASHMLA_PATH
    *prefill = original_mla_prefill_enqueues.load(std::memory_order_relaxed);
    *decode = original_mla_decode_enqueues.load(std::memory_order_relaxed);
    *sparse_without_lengths = original_mla_sparse_without_lengths.load(std::memory_order_relaxed);
    return original_mla_path();
#else
    *prefill = 0;
    *decode = 0;
    *sparse_without_lengths = 0;
    return nullptr;
#endif
}

extern "C" int32_t d41f_mla_prefill_fused(const d41f_mla_prefill_fused_args *args, void *stream) {
    d41f_mla_geometry geometry{};
    const int32_t status = d41f_int_mla_prefill_validate(args, &geometry);
    if (status != D41F_OK) {
        return status;
    }
    if (fused_norm_rope_attn_rope_cast_fwd == nullptr) {
        set_error("mla prefill: the FlashMLA entry fused_norm_rope_attn_rope_cast_fwd is not "
                  "linked into this process; build FlashMLA (PIN 2e5429fc) and link it");
        return D41F_ERR_BACKEND;
    }

    try {
        auto tq = wrap(args->q, torch::kBFloat16);
        auto tout_fp8 = wrap(args->out_fp8, torch::kFloat8_e4m3fn);
        auto tout_sf = wrap(args->out_sf, torch::kInt32);
        auto tlse = mla_optional(args->lse, torch::kFloat);

        auto guard_stream = mla_stream(stream, tq);
        std::optional<c10::cuda::CUDAStreamGuard> guard;
        if (guard_stream.has_value()) {
            guard.emplace(*guard_stream);
        }

        const auto result = mla_prefill_on_current_stream(args, tq);
        if (result.size() != 4) {
            set_error("mla prefill: the vendor returned " + std::to_string(result.size()) +
                  " tensors, expected 4 (fp8, sf, max_logits, lse)");
            return D41F_ERR_BACKEND;
        }
        mla_copy_out(tout_fp8, result[0]);
        mla_copy_out(tout_sf, result[1]);
        if (tlse.has_value()) {
            mla_copy_out(*tlse, result[3]);
        }
    } catch (const std::exception &error) {
        set_error(std::string("mla prefill: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error("mla prefill: non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
    return D41F_OK;
}

namespace {

std::vector<at::Tensor> mla_decode_on_current_stream(
    const d41f_mla_decode_fused_args *args, const at::Tensor &tq) {
    auto tkv = wrap(args->kv, torch::kFloat8_e4m3fn);
    auto tindices = wrap(args->indices, torch::kInt32);
    auto tpositions = wrap(args->token_positions, torch::kInt32);
    auto tcos_sin = wrap(args->cos_sin_cache, torch::kFloat);
    auto tsink = mla_optional(args->attn_sink, torch::kFloat);
    auto tlength = mla_optional(args->topk_length, torch::kInt32);
    // The FP4 extra cache is a byte-row tensor (288 or 528 B); the vendor
    // detects the format from the last extent and dequantises accordingly.
    auto textra_kv = mla_optional(args->extra_kv, torch::kByte);
    auto textra_indices = mla_optional(args->extra_indices, torch::kInt32);
    auto textra_length = mla_optional(args->extra_topk_length, torch::kInt32);
#ifdef DS41F_ORIGINAL_FLASHMLA_PATH
    TORCH_CHECK(original_mla_path(), "Original FlashMLA decode symbol ownership changed");
#endif
    auto outputs = fused_norm_rope_attn_rope_cast_decode(
        tq, tkv, tindices, args->sm_scale, args->d_v, tsink, tlength, textra_kv,
        textra_indices, textra_length, args->enable_q_norm != 0, args->rms_norm_eps,
        tpositions, args->is_rope_neox_style != 0, static_cast<uint32_t>(args->rope_dim),
        tcos_sin, static_cast<uint32_t>(args->n_wv_group),
        static_cast<uint32_t>(args->num_per_channels),
        args->use_tma_aligned_col_major_sf != 0, args->round_sf != 0,
        args->use_packed_ue8m0 != 0);
#ifdef DS41F_ORIGINAL_FLASHMLA_PATH
    original_mla_decode_enqueues.fetch_add(1, std::memory_order_relaxed);
    if (textra_kv && !textra_length) {
        original_mla_sparse_without_lengths.fetch_add(1, std::memory_order_relaxed);
    }
#endif
    return outputs;
}

struct MlaCaptureContext {
    std::vector<at::Tensor> outputs;
    const void *owner;
    void *stream;
    int device;
    uint64_t handle;
};
thread_local std::optional<MlaCaptureContext> mla_capture_context;
thread_local uint64_t next_mla_handle = 1;

struct MlaPrefillContext {
    at::Tensor fp8;
    at::Tensor sf;
    at::Tensor lse;
    void *stream;
    int device;
    uint64_t handle;
};
thread_local std::optional<MlaPrefillContext> mla_prefill_context;

d41f_tensor mla_output_descriptor(const at::Tensor &tensor, int device,
                                  at::ScalarType dtype, int32_t abi_dtype, int ndim) {
    TORCH_CHECK(tensor.defined() && tensor.is_cuda() && tensor.get_device() == device &&
                tensor.scalar_type() == dtype && tensor.dim() == ndim &&
                tensor.storage_offset() == 0,
                "Unexpected FlashMLA output device, dtype, rank or offset");
    d41f_tensor desc{};
    desc.data = tensor.data_ptr();
    desc.ndim = ndim;
    desc.dtype = abi_dtype;
    TORCH_CHECK(desc.data && reinterpret_cast<uintptr_t>(desc.data) % 32 == 0,
                "FlashMLA output requires a 32-byte aligned address");
    uint64_t span = 1;
    const uint64_t storage_elems = tensor.storage().nbytes() / tensor.element_size();
    for (int i = 0; i < ndim; ++i) {
        const auto extent = tensor.size(i);
        const auto stride = tensor.stride(i);
        TORCH_CHECK(extent > 0 && stride > 0 && span <= storage_elems &&
                    static_cast<uint64_t>(extent - 1) <= (storage_elems - span) / stride,
                    "FlashMLA output descriptor exceeds its storage");
        span += static_cast<uint64_t>(extent - 1) * stride;
        desc.shape[i] = extent;
        desc.stride[i] = stride;
    }
    return desc;
}

}  // namespace

extern "C" int32_t d41f_mla_prefill_fused_owned(
    const d41f_mla_prefill_fused_args *args, void *stream, d41f_tensor outputs[3],
    uint64_t *handle) {
    if (!args || !stream || !outputs || !handle || args->out_fp8 || args->out_sf ||
        args->lse || mla_prefill_context || next_mla_handle == 0) {
        set_error("mla prefill owned context requires no caller output or live prefill owner");
        return D41F_ERR_INVALID;
    }
    d41f_mla_geometry geometry{};
    const int32_t status = d41f_int_mla_prefill_validate_inputs(args, &geometry);
    if (status != D41F_OK) return status;
    if (fused_norm_rope_attn_rope_cast_fwd == nullptr) {
        set_error("mla prefill owned context requires the linked FlashMLA prefill entry");
        return D41F_ERR_BACKEND;
    }
    try {
        const int device = c10::cuda::current_device();
        const auto raw_stream = static_cast<cudaStream_t>(stream);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusInvalidated;
        TORCH_CHECK(cudaStreamIsCapturing(raw_stream, &capture) == cudaSuccess &&
                    capture == cudaStreamCaptureStatusNone,
                    "FlashMLA prefill owned outputs require an eager stream");
        const c10::cuda::CUDAStreamGuard guard(at::cuda::getStreamFromExternal(raw_stream, device));
        const auto tq = wrap(args->q, torch::kBFloat16);
        TORCH_CHECK(tq.get_device() == device, "FlashMLA prefill query device differs");
        auto result = mla_prefill_on_current_stream(args, tq);
        TORCH_CHECK(result.size() == 4, "Unexpected FlashMLA prefill output count");
        d41f_tensor desc[3]{
            mla_output_descriptor(result[0], device, at::kFloat8_e4m3fn, D41F_DTYPE_FP8_E4M3, 3),
            mla_output_descriptor(result[1], device, at::kInt, D41F_DTYPE_I32, 3),
            mla_output_descriptor(result[3], device, at::kFloat, D41F_DTYPE_F32, 2),
        };
        const int32_t output_status = d41f_int_mla_validate_outputs(
            &desc[0], &desc[1], &desc[2], &geometry);
        if (output_status != D41F_OK) return output_status;
        TORCH_CHECK(!result[0].is_alias_of(result[1]) &&
                    !result[0].is_alias_of(result[3]) &&
                    !result[1].is_alias_of(result[3]),
                    "FlashMLA prefill outputs must have independent storage");
        const uint64_t id = next_mla_handle++;
        mla_prefill_context.emplace(MlaPrefillContext{
            std::move(result[0]), std::move(result[1]), std::move(result[3]), stream, device, id});
        for (int i = 0; i < 3; ++i) outputs[i] = desc[i];
        *handle = id;
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("mla prefill owned context: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error("mla prefill owned context: non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
}

extern "C" int32_t d41f_mla_prefill_release_owned(uint64_t handle, void *stream) {
    if (!mla_prefill_context || handle != mla_prefill_context->handle ||
        stream != mla_prefill_context->stream) {
        set_error("mla prefill release requires the live context handle and its eager stream");
        return D41F_ERR_INVALID;
    }
    try {
        const int device = c10::cuda::current_device();
        TORCH_CHECK(device == mla_prefill_context->device, "FlashMLA prefill release device differs");
        const c10::cuda::CUDAStreamGuard guard(at::cuda::getStreamFromExternal(
            static_cast<cudaStream_t>(stream), device));
        // FlashMLA and S13 enqueue on this stream. The caching allocator can
        // reuse these allocations on it after S13's last read.
        mla_prefill_context.reset();
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("mla prefill release: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error("mla prefill release: non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
}

extern "C" int32_t d41f_mla_decode_fused(const d41f_mla_decode_fused_args *args, void *stream) {
    d41f_mla_geometry geometry{};
    const int32_t status = d41f_int_mla_decode_validate(args, &geometry);
    if (status != D41F_OK) {
        return status;
    }
    if (fused_norm_rope_attn_rope_cast_decode == nullptr) {
        set_error("mla decode: the FlashMLA entry fused_norm_rope_attn_rope_cast_decode is not "
                  "linked into this process; build FlashMLA (PIN 2e5429fc) and link it");
        return D41F_ERR_BACKEND;
    }

    try {
        auto tq = wrap(args->q, torch::kBFloat16);
        auto tout_fp8 = wrap(args->out_fp8, torch::kFloat8_e4m3fn);
        auto tout_sf = wrap(args->out_sf, torch::kInt32);
        auto tlse = mla_optional(args->lse, torch::kFloat);

        auto guard_stream = mla_stream(stream, tq);
        std::optional<c10::cuda::CUDAStreamGuard> guard;
        if (guard_stream.has_value()) {
            guard.emplace(*guard_stream);
        }

        const auto result = mla_decode_on_current_stream(args, tq);
        if (result.size() != 3) {
            set_error("mla decode: the vendor returned " + std::to_string(result.size()) +
                  " tensors, expected 3 (fp8, sf, lse)");
            return D41F_ERR_BACKEND;
        }
        mla_copy_out(tout_fp8, result[0]);
        mla_copy_out(tout_sf, result[1]);
        if (tlse.has_value()) {
            mla_copy_out(*tlse, result[2]);
        }
    } catch (const std::exception &error) {
        set_error(std::string("mla decode: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error("mla decode: non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_mla_decode_fused_owned(
    const d41f_mla_decode_fused_args *args, void *stream, int32_t retain_lse,
    d41f_tensor outputs[3], uint64_t *handle) {
    if (!args || !stream || !outputs || !handle || args->out_fp8 || args->out_sf ||
        args->lse || (retain_lse != 0 && retain_lse != 1) || mla_capture_context ||
        next_mla_handle == 0) {
        set_error("mla decode owned context requires one live owner and no caller output");
        return D41F_ERR_INVALID;
    }
    d41f_mla_geometry geometry{};
    const int32_t input_status = d41f_int_mla_decode_validate_inputs(args, &geometry);
    if (input_status != D41F_OK) return input_status;
    if (fused_norm_rope_attn_rope_cast_decode == nullptr) {
        set_error("mla decode owned context requires the linked FlashMLA decode entry");
        return D41F_ERR_BACKEND;
    }
    try {
        const int device = c10::cuda::current_device();
        const void *owner = d41f_graph_model_capture_owner(stream, device);
        const char *original_value = std::getenv("DS41F_R10_ORIGINAL_MLA_OWNERS");
        const bool original = original_value && std::strcmp(original_value, "1") == 0;
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusInvalidated;
        TORCH_CHECK(cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &capture) == cudaSuccess,
                    "FlashMLA original output owner cannot inspect its stream");
        if (!owner && !(original && capture == cudaStreamCaptureStatusNone)) {
            set_error("mla decode owned outputs require the original eager stream or active Torch model capture owner");
            return D41F_ERR_INVALID;
        }
#ifdef DS41F_ORIGINAL_FLASHMLA_PATH
        if (original) TORCH_CHECK(original_mla_path(), "Original FlashMLA output owner library changed");
#else
        TORCH_CHECK(!original, "Original FlashMLA output ownership requires the fixed reference library");
#endif
        const c10::cuda::CUDAStreamGuard guard(at::cuda::getStreamFromExternal(
            static_cast<cudaStream_t>(stream), device));
        const auto tq = wrap(args->q, torch::kBFloat16);
        TORCH_CHECK(tq.get_device() == device, "FlashMLA query device changed during capture");
        auto result = mla_decode_on_current_stream(args, tq);
        TORCH_CHECK(result.size() == 3, "Unexpected FlashMLA decode output count");
        d41f_tensor desc[3]{
            mla_output_descriptor(result[0], device, at::kFloat8_e4m3fn, D41F_DTYPE_FP8_E4M3, 3),
            mla_output_descriptor(result[1], device, at::kInt, D41F_DTYPE_I32, 3),
            {},
        };
        if (retain_lse) {
            desc[2] = mla_output_descriptor(result[2], device, at::kFloat, D41F_DTYPE_F32, 2);
        }
        TORCH_CHECK(!result[0].is_alias_of(result[1]) &&
                    !result[0].is_alias_of(result[2]) &&
                    !result[1].is_alias_of(result[2]),
                    "FlashMLA outputs must have independent storage");
        const int32_t output_status = d41f_int_mla_validate_outputs(
            &desc[0], &desc[1], retain_lse ? &desc[2] : nullptr, &geometry);
        if (output_status != D41F_OK) return output_status;
        if (!retain_lse) result.pop_back();
        const uint64_t id = next_mla_handle++;
        mla_capture_context.emplace(MlaCaptureContext{std::move(result), owner, stream, device, id});
        for (int i = 0; i < 3; ++i) outputs[i] = desc[i];
        *handle = id;
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("mla decode owned context: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error("mla decode owned context: non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
}

extern "C" int32_t d41f_mla_decode_release_owned(uint64_t handle, void *stream) {
    if (!mla_capture_context || handle != mla_capture_context->handle || !stream) {
        set_error("mla decode release requires the live context handle and its capture stream");
        return D41F_ERR_INVALID;
    }
    try {
        const int device = c10::cuda::current_device();
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusInvalidated;
        if (device != mla_capture_context->device || stream != mla_capture_context->stream
            || d41f_graph_model_capture_owner(stream, device) != mla_capture_context->owner
            || (mla_capture_context->owner == nullptr &&
                (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &capture) != cudaSuccess
                 || capture != cudaStreamCaptureStatusNone))) {
            set_error("mla decode release requires its original device, stream and eager or capture owner");
            return D41F_ERR_INVALID;
        }
        const c10::cuda::CUDAStreamGuard guard(at::cuda::getStreamFromExternal(
            static_cast<cudaStream_t>(stream), device));
        mla_capture_context.reset();
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("mla decode release: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error("mla decode release: non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
}

/* ========================================================================= *
 * The fused gate, the fused MoE and the
 * symmetric-buffer handle.
 *
 * Upstream: vendor/DeepGEMM/csrc/apis/mega_gate.hpp:152 bf16_mega_gate and
 * csrc/apis/mega_moe.hpp:155 fp8_fp4_mega_moe / :285 bf16_mega_moe.
 *
 * The handle is plain cudaMalloc: the vendor never allocates the symmetric
 * buffer either -- its Python side (`userbuffer.allocate_sym_buffer`, the
 * reference's allocator) does exactly this plus the layout arithmetic, and that
 * Python module is not in this tree. What the Python side actually contributes
 * is the BYTE COUNT, and that lives in header code we do have
 * (deep_gemm/include/deep_gemm/layout/mega_moe.cuh:345-456), which is why the
 * count is ported to d41f_lib_ops.cpp and pinned there rather than guessed here.
 * ========================================================================= */

namespace {

void set_error_string(const std::string &message) {
    d41f_internal_set_error(message.c_str());
}

/* Rank-local slice of the symmetric buffer. The MoE kernel takes the whole
 * range as one tensor and carves it up itself; only the base and the byte count
 * matter at this boundary. */
torch::Tensor wrap_sym_buffer(const d41f_sym_buffer *buffer) {
    return torch::from_blob(buffer->base, {buffer->num_bytes},
                            torch::TensorOptions().dtype(torch::kByte).device(torch::kCUDA));
}

torch::Tensor wrap_3d(const d41f_tensor *tensor, torch::ScalarType dtype) {
    std::vector<int64_t> sizes(tensor->shape, tensor->shape + tensor->ndim);
    std::vector<int64_t> strides(tensor->stride, tensor->stride + tensor->ndim);
    return torch::from_blob(tensor->data, sizes, strides,
                            torch::TensorOptions().dtype(dtype).device(torch::kCUDA));
}

torch::Tensor wrap_2d(const d41f_tensor *tensor, torch::ScalarType dtype) {
    return wrap_3d(tensor, dtype);
}

std::optional<torch::Tensor> wrap_optional_2d(const d41f_tensor *tensor, torch::ScalarType dtype) {
    if (tensor == nullptr) {
        return std::nullopt;
    }
    return wrap_2d(tensor, dtype);
}

/* The ABI spells a length-N vector as an [N, 1] descriptor so the shared 2-D
 * gate applies (see d41f_abi_lib.h). The vendor's optional vectors are TRUE 1-D
 * and it asserts on the exact shape:
 *   check_dense(bias.value(), {num_routed_experts}, torch::kFloat);  mega_gate.hpp:117
 *   check_dense(mask.value(), {num_tokens}, torch::kBool);           mega_gate.hpp:113
 *   check_dense(logical_count.value(), {num_logical_experts}, kInt); mega_gate.hpp:196
 * so the trailing unit extent must be squeezed here. Passing [N, 1] straight
 * through trips DG_HOST_ASSERT at mega_gate.hpp:89 with a message that says only
 * `tensor.sizes() == shape` -- it does not name the argument, so the caller sees
 * an anonymous assertion failure. Translating at this boundary is what keeps the
 * error attributable.
 */
std::optional<torch::Tensor> wrap_optional_vector(const d41f_tensor *tensor,
                                                  torch::ScalarType dtype) {
    if (tensor == nullptr) {
        return std::nullopt;
    }
    /* The ABI gate has already established ndim == 2 and shape[1] == 1. */
    return torch::from_blob(tensor->data, {tensor->shape[0]}, {tensor->stride[0]},
                            torch::TensorOptions().dtype(dtype).device(torch::kCUDA));
}

/* One line per tensor the vendor will inspect: name, rank, sizes, strides,
 * dtype and contiguity. Printed to stderr on the failure path (and whenever
 * DS41F_MOE_DUMP=1) because a DG_HOST_ASSERT names neither the tensor nor the
 * rank it wanted -- `t.dim() == N` is all you get, and the N is a template
 * parameter that never reaches the message. */
void dump_tensor(const char *name, const d41f_tensor *tensor, const char *expected_rank) {
    if (tensor == nullptr) {
        std::fprintf(stderr, "  %-22s <null> (expected %s-D)\n", name, expected_rank);
        return;
    }
    std::fprintf(stderr, "  %-22s dim=%d sizes=[", name, static_cast<int>(tensor->ndim));
    for (int i = 0; i < tensor->ndim; ++i) {
        std::fprintf(stderr, "%s%lld", i == 0 ? "" : ",", static_cast<long long>(tensor->shape[i]));
    }
    std::fprintf(stderr, "] strides=[");
    for (int i = 0; i < tensor->ndim; ++i) {
        std::fprintf(stderr, "%s%lld", i == 0 ? "" : ",", static_cast<long long>(tensor->stride[i]));
    }
    std::fprintf(stderr, "] dtype=%d expected_rank=%s", static_cast<int>(tensor->dtype), expected_rank);
    if (tensor->ndim >= 2) {
        std::fprintf(stderr, " last_stride=%lld", static_cast<long long>(tensor->stride[tensor->ndim - 1]));
    }
    std::fprintf(stderr, "\n");
}

/* Every tensor of the fp8/fp4 call, with the rank the vendor will demand for it.
 *
 * The expected ranks are read off the vendor's own checks:
 *   check_weights_layout_3d -> get_logical_shape<3>  (mega_moe.hpp:187-188)
 *   check_weights_layout_2d -> get_logical_shape<2>  (mega_moe.hpp:211-212)
 * so a mismatch shows up here as `dim=X expected_rank=Y`, which is exactly the
 * pair DG_HOST_ASSERT at utils/layout.hpp:51 refuses to give. */
void dump_moe_call(const char *stage, const d41f_mega_moe_args *args,
                   const d41f_moe_weight_sf *weight_sf) {
    std::fprintf(stderr, "DS41F_MOE_DUMP %s\n", stage);
    std::fprintf(stderr, "  num_locality_domains=%d (is_localized triggers on size(0) == this)\n",
                 deep_gemm::locality_domain::get_num_locality_domains());
    dump_tensor("l1_weights", args->l1_weights, "3");
    dump_tensor("l2_weights", args->l2_weights, "3");
    dump_tensor("shared_l1_weights", args->shared_l1_weights, "2");
    dump_tensor("shared_l2_weights", args->shared_l2_weights, "2");
    dump_tensor("l1_weights_sf", weight_sf != nullptr ? weight_sf->l1_weights_sf : nullptr, "3");
    dump_tensor("l2_weights_sf", weight_sf != nullptr ? weight_sf->l2_weights_sf : nullptr, "3");
    dump_tensor("shared_l1_weights_sf",
                weight_sf != nullptr ? weight_sf->shared_l1_weights_sf : nullptr, "2");
    dump_tensor("shared_l2_weights_sf",
                weight_sf != nullptr ? weight_sf->shared_l2_weights_sf : nullptr, "2");
    dump_tensor("y", args->y, "2");
    std::fprintf(stderr, "  num_experts=%d num_topk=%d rank_idx=%d num_sym_ranks=%d block_m=%d\n",
                 static_cast<int>(args->num_experts), static_cast<int>(args->num_topk),
                 static_cast<int>(args->rank_idx), static_cast<int>(args->num_sym_ranks),
                 weight_sf != nullptr ? static_cast<int>(weight_sf->block_m) : -1);
    std::fflush(stderr);
}

bool dump_requested() {
    const char *flag = std::getenv("DS41F_MOE_DUMP");
    return flag != nullptr && flag[0] != '\0' && flag[0] != '0';
}

/* E3 switch: DS41F_MOE_FAST_STAGE=1 selects the one-copy shared-expert staging
 * below; absent, "0" or any other spelling keeps the historical per-token loop.
 * Default OFF until its GPU A/B has run; the deploy flip is then this default, not a rewrite. Read once per process
 * (the getenv result is static), so an A/B needs two processes, not two calls. */
bool fast_stage_enabled() {
    /* On by default after the GPU A/B: the two arms produced bit-identical
     * L00/L02/L13/L39 t12_moe_out taps and logits,
     * and the s18 host class fell from 411.0 ms to 51.3 ms. "0" restores the
     * historical loop, byte-for-byte. */
    static const char *const flag = std::getenv("DS41F_MOE_FAST_STAGE");
    if (flag == nullptr) return true;
    return flag[0] == '1' && flag[1] == '\0';
}

/* E3: write the shared expert's activation scale factors with ONE indexed copy.
 *
 * The loop this replaces issues `tokens` (512 at p0) `narrow` + `copy_` pairs per
 * layer to move 40 int32 words each, i.e. 512 TensorIterator dispatches for one
 * layer's worth of 160-byte rows (the only O(tokens) host loop left in this
 * entry, ~20,480 dispatches per forward). Every
 * destination word lies inside ONE dense page region, so a single indexed copy
 * over a precomputed slot list writes exactly the same bytes.
 *
 * The destination is the vendor's own `shared_l1_acts_sf` view, [pitch, words]
 * with strides (1, pitch) (apis/mega_moe.hpp:114-120). In row-major order those
 * same bytes are a dense [words, pitch] array where element (w, r) sits at
 * w*pitch + r -- exactly `pages.t()` -- so the copy below writes through that
 * view into the storage the kernel will read.
 *
 * Nothing is hard-coded about the geometry:
 *   - `pitch` is read from the view. It comes from
 *     layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank) =
 *     ceil(num_max_tokens_per_rank / 8) * 128 (layout/mega_moe.cuh:37-40), so it
 *     tracks the buffer capacity, not `tokens`.
 *   - `sf_block_m` = align(BLOCK_M, 128) is the page size; BLOCK_M is the
 *     vendor-selected weight block (`weight_sf->block_m`, checked by the caller)
 *     and moves with `tokens`.
 *   - The four input regions (x / x_sf / topk_idx / topk_weights) also move with
 *     num_max_tokens_per_rank, and their byte offsets are exposed by
 *     d41f_abi_lib.h:457-468. This path never computes them: it reuses the views
 *     the vendor closure already built, which is the only route that cannot
 *     disagree with what the kernel will slice.
 *
 * Slot index -- the per-token loop's expression, verbatim:
 *   page     = token / block_m;
 *   in_block = token % block_m;
 *   slot     = page * sf_block_m + (in_block & ~127) + (in_block & 31) * 4
 *              + ((in_block >> 5) & 3);
 *
 * Invariants that make the one-copy form equal to the loop:
 *   I1 same words at the same addresses: the formula above is the loop's, and it
 *      is the vendor read side's transform_sf_token_idx
 *      (impls/sm100_fp8_fp4_mega_moe.cuh:144-149) and write side's
 *      get_shared_sf_row_idx (epilogue/sm100_mega_mhc.cuh:116-122).
 *   I2 the slot is injective within a page (a bijection onto the 4x32 UTCCP
 *      transpose of rows < BLOCK_M) and pages are disjoint blocks of sf_block_m
 *      rows, so no two tokens name the same row. index_copy_ with a duplicated
 *      index would write in unspecified order.
 *   I3 zero_() has already run: it clears the holes and dead rows this copy does
 *      not touch, so the page is byte-identical to the loop's result.
 *   I4 the index is rebuilt from (tokens, block_m, sf_block_m) on every call.
 *      `tokens` changes BLOCK_M, and a cached index would then rewrite the wrong
 *      rows.
 * With the switch at 0 the original loop runs and is byte-identical to before
 * this change; the old path stays as the A/B control.
 *
 * Cost: nothing per layer after the first call - the slot index is cached per
 * shape (see [shared_acts_sf_slot_index]), so this path now also works inside a
 * CUDA graph capture. */
torch::Tensor shared_acts_sf_slot_index(const torch::Tensor &pages, int64_t tokens, int64_t block_m,
                                        int64_t sf_block_m);

void stage_shared_acts_sf_indexed(const torch::Tensor &pages, const torch::Tensor &x_sf_rows,
                                  int64_t tokens, int64_t block_m, int64_t sf_block_m) {
    if (tokens <= 0) {
        return;
    }
    pages.t().index_copy_(1, shared_acts_sf_slot_index(pages, tokens, block_m, sf_block_m),
                          x_sf_rows.narrow(0, 0, tokens).t());
}

/* The device slot index for one (tokens, block_m, sf_block_m) shape, built once.
 *
 * The values are a pure function of that triple, so the old per-layer
 * `from_blob(pageable host vector).to(device)` can be replaced by a cache: that
 * copy is a pageable H2D, which torch refuses inside a CUDA graph capture
 * ("Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the
 * CPU tensor is pinned", raised from copy_kernel_cuda), and it was the one thing
 * keeping the capture-and-replay arm (7B-1) from getting past `s18_moe`. After the
 * first (warm) call the captured step performs no H2D at all.
 *
 * The cache is keyed by the shape and the device, holds at most a handful of 4 KB
 * tensors, and is guarded because the shim is called from the rank's thread. */
torch::Tensor shared_acts_sf_slot_index(const torch::Tensor &pages, int64_t tokens, int64_t block_m,
                                        int64_t sf_block_m) {
    struct Key {
        int64_t tokens;
        int64_t block_m;
        int64_t sf_block_m;
        int device;
        bool operator==(const Key &other) const {
            return tokens == other.tokens and block_m == other.block_m and
                   sf_block_m == other.sf_block_m and device == other.device;
        }
    };
    static std::mutex mutex;
    static std::vector<std::pair<Key, torch::Tensor>> cache;
    const Key key{tokens, block_m, sf_block_m, pages.get_device()};
    {
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto &entry : cache) {
            if (entry.first == key) {
                return entry.second;
            }
        }
    }
    std::vector<int64_t> slot_values(static_cast<size_t>(tokens));
    for (int64_t token = 0; token < tokens; ++token) {
        const int64_t in_block = token % block_m;
        const int64_t page = token / block_m;
        slot_values[static_cast<size_t>(token)] =
            page * sf_block_m + (in_block & ~static_cast<int64_t>(127)) + (in_block & 31) * 4 +
            ((in_block >> 5) & 3);
    }
    auto slot = torch::from_blob(slot_values.data(), {tokens},
                                 torch::TensorOptions().dtype(torch::kInt64))
                    .to(pages.device(), torch::kInt64);
    {
        std::lock_guard<std::mutex> lock(mutex);
        cache.emplace_back(key, slot);
    }
    return slot;
}

/* Keeps the decision-relevant geometry inside the shim's 256-byte error slot.
 * DG_HOST_ASSERT messages are long expression dumps that get cut mid-clause, so
 * the shape of the call goes first and stays readable even when truncated. */
std::string gate_context(int64_t tokens, int64_t hidden, int64_t experts, int64_t topk) {
    return "moe gate [tokens=" + std::to_string(tokens) + " hidden=" + std::to_string(hidden) +
           " experts=" + std::to_string(experts) + " topk=" + std::to_string(topk) + "]: ";
}

}  // namespace

extern "C" int32_t d41f_sym_buffer_create(const d41f_sym_buffer_config *config, d41f_sym_buffer *out,
                                          void *stream) {
    (void)stream;
    if (out == nullptr) {
        set_error_string("sym_buffer create: output handle is null");
        return D41F_ERR_INVALID;
    }
    int64_t num_bytes = 0;
    const int32_t status = d41f_int_sym_buffer_validate(config, &num_bytes);
    if (status != D41F_OK) {
        return status;
    }
    void *base = nullptr;
    const cudaError_t error = cudaMalloc(&base, static_cast<size_t>(num_bytes));
    if (error != cudaSuccess) {
        set_error_string(std::string("sym_buffer create: cudaMalloc(") + std::to_string(num_bytes) +
                         ") failed: " + cudaGetErrorString(error));
        return D41F_ERR_BACKEND;
    }
    out->base = base;
    out->num_bytes = num_bytes;
    out->config = *config;
    out->is_allocated = 1;
    return D41F_OK;
}

extern "C" int32_t d41f_sym_buffer_destroy(d41f_sym_buffer *buffer, void *stream) {
    (void)stream;
    if (buffer == nullptr) {
        set_error_string("sym_buffer destroy: handle is null");
        return D41F_ERR_INVALID;
    }
    if (buffer->is_allocated == 0) {
        /* A zeroed handle is the documented "not allocated" value, so a second
         * destroy is a no-op rather than an error. */
        buffer->base = nullptr;
        buffer->num_bytes = 0;
        return D41F_OK;
    }
    if (buffer->base == nullptr) {
        set_error_string("sym_buffer destroy: is_allocated is set but base is null; the handle was "
                         "not produced by d41f_sym_buffer_create");
        return D41F_ERR_INVALID;
    }
    const cudaError_t error = cudaFree(buffer->base);
    if (error != cudaSuccess) {
        set_error_string(std::string("sym_buffer destroy: cudaFree failed: ") +
                         cudaGetErrorString(error));
        return D41F_ERR_BACKEND;
    }
    buffer->base = nullptr;
    buffer->num_bytes = 0;
    buffer->is_allocated = 0;
    return D41F_OK;
}

static int32_t launch_moe_gate(const d41f_moe_gate_args *args, const d41f_tensor *force_random,
                               const d41f_tensor *image_bias, const d41f_tensor *image_mask, void *stream) {
    int64_t tokens = 0, hidden_size = 0, experts = 0, physical_topk = 0;
    const int32_t status =
        d41f_int_moe_gate_validate(args, &tokens, &hidden_size, &experts, &physical_topk);
    if (status != D41F_OK) {
        return status;
    }
    if (d41f_backend_ready() == 0u) {
        set_error_string("moe gate: the vendor backend is not initialised (call d41f_backend_init "
                         "with deep_gemm_root, cutlass_include and cuda_home first)");
        return D41F_ERR_BACKEND;
    }
    const auto vector = [](const d41f_tensor *t, int dtype, int64_t rows) {
        return t && t->data && t->ndim == 2 && t->dtype == dtype && t->shape[0] == rows &&
            t->shape[1] == 1 && t->stride[0] == 1 && t->stride[1] == 1;
    };
    if (force_random && (!args->to_physical_map || !args->logical_count ||
        !vector(force_random, D41F_DTYPE_U8, tokens) ||
        (image_mask && (!vector(image_mask, D41F_DTYPE_U8, tokens) ||
                       !vector(image_bias, D41F_DTYPE_F32, experts))) ||
        (!image_mask && image_bias))) {
        set_error("Original MegaGate requires the native Bool routing tensor and EPLB map");
        return D41F_ERR_SHAPE;
    }
    try {
        auto x = wrap_2d(args->x, torch::kBFloat16);
        auto weight = wrap_2d(args->weight, torch::kBFloat16);
        /* 1-D, not [N, 1]: see wrap_optional_vector. */
        auto bias = wrap_optional_vector(args->bias, torch::kFloat);
        auto mask = wrap_optional_vector(args->mask, torch::kBool);
        auto topk_idx = wrap_2d(args->topk_idx, torch::kInt64);
        auto topk_weights = wrap_2d(args->topk_weights, torch::kFloat);
        /* The EPLB logical->physical map. Plumbed rather than dropped: an
         * accepted-then-ignored map would silently route to logical ids on an
         * EP run, which is a numerics bug with no failure signature. */
        std::optional<torch::Tensor> to_physical_map, logical_count;
        if (args->to_physical_map != nullptr) {
            to_physical_map = wrap_2d(args->to_physical_map, torch::kInt);
            logical_count = wrap_optional_vector(args->logical_count, torch::kInt);
        }

        auto guard_stream = at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream),
                                                            x.get_device());
        c10::cuda::CUDAStreamGuard guard(guard_stream);

        /* norm_topk_prob is not a vendor argument: the kernel always normalises.
         * The ABI gate has already rejected a caller that asked for 0. */
        deep_gemm::mega_gate::bf16_mega_gate(
            x, weight, static_cast<int>(args->num_topk), args->shared_as_routed != 0,
            static_cast<int>(args->num_shared_experts),
            args->routed_scaling_factor, static_cast<int>(args->ep_rank), "sqrtsoftplus", mask,
            bias,
            wrap_optional_vector(image_bias, torch::kFloat),
            wrap_optional_vector(image_mask, torch::kBool), std::nullopt,
            to_physical_map, logical_count,
            /* unmapped_topk_idx, force_random */
            std::nullopt, wrap_optional_vector(force_random, torch::kBool),
            std::make_optional(std::make_tuple(topk_idx, topk_weights)));
    } catch (const std::exception &error) {
        set_error_string(gate_context(tokens, hidden_size, experts, args->num_topk) + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error_string("moe gate: non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_moe_gate(const d41f_moe_gate_args *args, void *stream) {
    return launch_moe_gate(args, nullptr, nullptr, nullptr, stream);
}

// The production gate for a batch with image rows. DeepInfer ranks image tokens
// with the layer's e_score_correction_bias_vl instead of the text bias (mlp.py:232-236,
// 389-390); MegaGate takes both and a per-token image mask.
extern "C" int32_t d41f_moe_gate_image(const d41f_moe_gate_args *args, const d41f_tensor *image_bias,
                                       const d41f_tensor *image_mask, void *stream) {
    if (!image_bias || !image_mask) {
        set_error("The image gate requires the image bias and the per-token image mask");
        return D41F_ERR_INVALID;
    }
    return launch_moe_gate(args, nullptr, image_bias, image_mask, stream);
}

extern "C" int32_t d41f_original_moe_eplb_step(
    d41f_tensor *expert_count, d41f_tensor *window, int32_t index, int64_t ep_comm,
    float *ratio, void *stream) {
    constexpr int64_t ranks = 8, layers = 40, per_rank = 48, interval = 128;
    const auto matrix = [](const d41f_tensor *t, int64_t rows, int64_t cols, int dtype) {
        return t && t->data && t->ndim == 2 && t->dtype == dtype &&
            t->shape[0] == rows && t->shape[1] == cols && t->stride[0] == cols && t->stride[1] == 1;
    };
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusInvalidated;
    if (!(matrix(expert_count, layers, per_rank, D41F_DTYPE_I32) &&
          matrix(window, interval, layers, D41F_DTYPE_I64)) ||
        index < 0 || index >= interval || !ep_comm || !ratio || !stream ||
        cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) {
        set_error("Original EPLB requires its full fixed lifetime tables and an eager EP8 stream");
        return D41F_ERR_INVALID;
    }
    try {
        auto count = wrap_2d(expert_count, torch::kInt);
        auto tokens = wrap_2d(window, torch::kLong);
        auto guard_stream = at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), count.get_device());
        c10::cuda::CUDAStreamGuard guard(guard_stream);
        auto step = tokens.select(0, index);
        at::sum_out(step, count, at::IntArrayRef{1}, false, torch::kLong);
        std::optional<torch::Tensor> mean_cpu, max_cpu;
        if (index + 1 == interval) {
            // The pinned main EP communicator belongs to the same loaded
            // NCCL as Torch. The NCCL ABI names signed 64-bit integers 4.
            using AllGather = int (*)(const void *, void *, size_t, int, void *, cudaStream_t);
            static const auto all_gather = reinterpret_cast<AllGather>(dlsym(RTLD_DEFAULT, "ncclAllGather"));
            constexpr int nccl_int64 = 4;
            auto gathered = torch::zeros({ranks, interval, layers}, tokens.options());
            if (!all_gather || all_gather(tokens.data_ptr(), gathered.data_ptr(), interval * layers,
                                         nccl_int64, reinterpret_cast<void *>(ep_comm),
                                         static_cast<cudaStream_t>(stream)) != 0) {
                set_error("Original EPLB NCCL Int64 all-gather failed");
                return D41F_ERR_BACKEND;
            }
            auto floats = gathered.to(torch::kFloat);
            const auto cpu = torch::Device(torch::kCPU);
            mean_cpu = floats.mean(at::IntArrayRef{0}).sum().to(cpu, torch::kFloat, /*non_blocking=*/true);
            max_cpu = std::get<0>(floats.max(0)).sum().to(cpu, torch::kFloat, /*non_blocking=*/true);
        }
        count.zero_();
        if (mean_cpu) {
            // The Python sampler post-function consumes these only on a flush.
            if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) != cudaSuccess) {
                set_error("Original EPLB flush did not complete");
                return D41F_ERR_BACKEND;
            }
            ratio[0] = mean_cpu->item<float>();
            ratio[1] = max_cpu->item<float>();
        }
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error_string(std::string("Original EPLB step: ") + error.what());
    } catch (...) {
        set_error("Original EPLB step: non-standard vendor exception");
    }
    return D41F_ERR_BACKEND;
}

extern "C" int32_t d41f_original_moe_gate(
    const d41f_moe_gate_args *args, const d41f_tensor *force_random,
    const d41f_tensor *image_bias, const d41f_tensor *image_mask, void *stream) {
    if (!force_random || !stream || d41f_original_dg_profile_active() != 1) {
        set_error("Original MegaGate requires qualified runtime and force_random metadata");
        return D41F_ERR_INVALID;
    }
    return launch_moe_gate(args, force_random, image_bias, image_mask, stream);
}

extern "C" int32_t d41f_mega_moe(const d41f_mega_moe_args *args, void *stream) {
    int64_t tokens = 0, hidden_size = 0, inter = 0, experts_per_rank = 0;
    const int32_t status =
        d41f_int_mega_moe_validate(args, &tokens, &hidden_size, &inter, &experts_per_rank);
    if (status != D41F_OK) {
        return status;
    }
    if (d41f_backend_ready() == 0u) {
        set_error_string("mega_moe: the vendor backend is not initialised (call d41f_backend_init "
                         "with deep_gemm_root, cutlass_include and cuda_home first)");
        return D41F_ERR_BACKEND;
    }
    const d41f_sym_buffer_config &config = args->sym_buffer->config;
    const bool with_sf = config.with_sf == 1;

    try {
        auto y = wrap_2d(args->y, torch::kBFloat16);
        auto topk_idx = wrap_2d(args->topk_idx, torch::kInt64);
        auto topk_weights = wrap_2d(args->topk_weights, torch::kFloat);
        auto sym_buffer = wrap_sym_buffer(args->sym_buffer);
        std::vector<int64_t> sym_buffer_ptrs(args->sym_buffer_ptrs,
                                             args->sym_buffer_ptrs + args->num_sym_ranks);

        auto guard_stream = at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream),
                                                            y.get_device());
        c10::cuda::CUDAStreamGuard guard(guard_stream);

        const std::optional<float> clamp =
            args->activation_clamp >= 0.0f ? std::make_optional(args->activation_clamp)
                                           : std::nullopt;

        if (with_sf) {
            /* The scale factors live in their own entry (d41f_mega_moe_fp8) so
             * that this validated bf16 argument struct stays byte-identical for callers
             * that mirror it. */
            set_error_string("mega_moe: with_sf is 1; call d41f_mega_moe_fp8, which carries the "
                             "weight scale factors");
            return D41F_ERR_UNSUPPORTED;
        }

        auto x = wrap_2d(args->x, torch::kBFloat16);
        auto l1 = wrap_3d(args->l1_weights, torch::kBFloat16);
        auto l2 = wrap_3d(args->l2_weights, torch::kBFloat16);
        std::optional<torch::Tensor> shared_l1, shared_l2;
        if (args->shared_l1_weights != nullptr) {
            /* 2-D: see the fp8 entry. */
            shared_l1 = wrap_2d(args->shared_l1_weights, torch::kBFloat16);
            shared_l2 = wrap_2d(args->shared_l2_weights, torch::kBFloat16);
        }
        deep_gemm::mega::bf16_mega_moe(y, l1, l2, shared_l1, shared_l2, std::nullopt, sym_buffer,
                                       sym_buffer_ptrs, static_cast<int>(args->rank_idx),
                                       static_cast<int>(config.num_max_tokens_per_rank),
                                       static_cast<int>(args->num_experts),
                                       static_cast<int>(args->num_topk), "swiglu", clamp,
                                       args->fast_math != 0);
    } catch (const std::exception &error) {
        set_error_string(std::string("mega_moe: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error_string("mega_moe: non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
    return D41F_OK;
}

/* Pins the ported size formula against the vendor header's own arithmetic. Pure
 * host code (no device, no kernel launch), so the on-device parity test can
 * call it before any GPU work: it walks the same candidate BLOCK_M loop the
 * vendor does and builds a real layout::MegaMoEBuffer to ask for its byte count.
 * Any transcription error in d41f_lib_ops.cpp shows up here as a mismatch. */
extern "C" int32_t d41f_sym_buffer_size_vendor(const d41f_sym_buffer_config *config,
                                               int64_t *num_bytes, void *stream) {
    (void)stream;
    if (num_bytes == nullptr) {
        set_error_string("sym_buffer size vendor: num_bytes pointer is null");
        return D41F_ERR_INVALID;
    }
    const int32_t status = d41f_int_sym_buffer_validate(config, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    try {
        const bool with_sf = config->with_sf == 1;
        const auto num_experts_per_rank = config->num_experts / config->num_ranks;
        const auto num_active_topk =
            std::min(config->num_topk, num_experts_per_rank);
        const auto num_max_routed_tokens =
            config->num_max_tokens_per_rank * config->num_ranks * num_active_topk;
        int num_ring_tokens = 0;
        for (const auto block_m : deep_gemm::layout::kCandidateBlockM) {
            const auto num_pool_blocks =
                deep_gemm::math::ceil_div(num_max_routed_tokens, block_m) + num_experts_per_rank;
            const auto num_live = deep_gemm::sched::get_num_max_live_pool_blocks(
                num_pool_blocks, config->num_sms, config->hidden, config->intermediate_hidden);
            num_ring_tokens = std::max(num_ring_tokens, num_live * block_m);
        }
        num_ring_tokens = deep_gemm::math::align(num_ring_tokens,
                                                 deep_gemm::layout::kLCMCandidateBlockM);
        int num_sf_ring_tokens = 0;
        if (with_sf) {
            for (const auto block_m : deep_gemm::layout::kCandidateBlockM) {
                num_sf_ring_tokens =
                    std::max(num_sf_ring_tokens,
                             static_cast<int>(deep_gemm::layout::get_num_sf_ring_tokens(
                                 num_ring_tokens, block_m)));
            }
        }
        const deep_gemm::layout::MegaMoEBuffer buffer(
            nullptr, config->hidden, config->intermediate_hidden, config->num_ranks,
            config->num_experts, config->num_max_tokens_per_rank, config->num_topk,
            num_ring_tokens, num_sf_ring_tokens, with_sf, config->num_shared_experts);
        *num_bytes = buffer.get_num_bytes();
    } catch (const std::exception &error) {
        set_error_string(std::string("sym_buffer size vendor: ") + error.what());
        return D41F_ERR_BACKEND;
    }
    return D41F_OK;
}

// ===========================================================================
// Vision: the biased bf16 GEMM, and the missing aligner activation.
//
// `d41f_gemm_nt_bf16_bias` has TWO sources, and which one runs is decided by
// `bias`, exactly as upstream decides it (vit.py:39-47):
//
//   * bias == NULL  -> `d41f_gemm_nt_bf16` itself, i.e. DeepGEMM's
//     `deep_gemm::gemm::bf16_gemm_nt`. The call is a forward, so the bytes are
//     the existing entry's bytes by construction.
//   * bias != NULL  -> `at::addmm(bias, a, b.T)`, the same call upstream makes
//     at vit.py:40 (`torch.addmm(bias, x, w.T)`), i.e. cuBLASLt with the BIAS
//     epilogue: f32 accumulation, the bias added to the accumulator, one cast to
//     the bf16 output. This is not a second implementation of upstream's
//     arithmetic; it is the identical function.
//
// WHY NOT DeepGEMM's epilogue for the bias: the pinned tree has none.
//   * `vendor/DeepGEMM/csrc/apis/epilogue_class.hpp` registers exactly four
//     epilogue classes -- Identity, Alpha, FP8CastWithClamp and
//     BF16StochasticRounding. None of them adds a per-column vector.
//   * `vendor/DeepGEMM/csrc/jit_kernels/impls/smxx_cublaslt.hpp`
//     (`call_cublaslt_api`) builds its cublasLtMatmulDesc with TRANSA, TRANSB,
//     SCALE_TYPE, the SM count and the FP4/FP8 scale modes only. Neither
//     CUBLASLT_MATMUL_DESC_BIAS_POINTER nor CUBLASLT_EPILOGUE_BIAS appears
//     anywhere under vendor/DeepGEMM (grep: no hit), and the call passes `d` as
//     both C and D with beta = accumulate ? 1 : 0.
//   * `bf16_gemm_nt`'s `c` argument (apis/gemm.hpp:488-494) is a full [M, N]
//     accumulate matrix (`early_return` copies it into `d`, apis/gemm.hpp:41-52).
//     Broadcasting a [N] bias through it would need an [M, N] materialisation,
//     i.e. a second pass -- the double rounding this entry exists to avoid.
//
// KNOWN TWO-SOURCE DIFFERENCE, stated on purpose: the NULL path (DeepGEMM) and
// the non-NULL path (cuBLASLt) do not share a summation order, so their bf16
// outputs are NOT guaranteed to agree for the same (M, N, K) and the same bias.
// The on-device checks that bound this are
// `cuda_parity_bf16_gemm_bias_zero_matches_the_null_bias_path` (bias == 0 must
// be byte-for-byte the NULL path; if cuBLASLt's order ever changes a bf16, that
// is where it shows) and
// `cuda_parity_bf16_gemm_bias_nonzero_matches_the_host_reference` (bias != 0
// against the oracle, one bf16 output quantum).
//
// The routing mirrors upstream's own split -- biased layers through addmm, the
// rest through deep_gemm (vit.py:39-47) -- so the vision tower is consistent
// with upstream rather than internally single-source, which is the property
// parity cares about.
// ===========================================================================

extern "C" int32_t d41f_gemm_nt_bf16_bias(const d41f_tensor *a, const d41f_tensor *b,
                                          const d41f_tensor *bias, d41f_tensor *d, void *stream) {
    const int32_t status =
        d41f_int_bf16_gemm_bias_validate(a, b, bias, d, nullptr, nullptr, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    if (bias == nullptr) {
        // The NULL path IS the existing entry; the call is the proof.
        return d41f_gemm_nt_bf16(a, b, d, stream);
    }
    if (d41f_backend_ready() == 0u) {
        set_error("bf16 gemm with bias: the vendor backend is not initialised (call "
                  "d41f_backend_init first)");
        return D41F_ERR_BACKEND;
    }

    try {
        auto ta = wrap(a, torch::kBFloat16);         // [M, K]
        auto tb = wrap(b, torch::kBFloat16);         // [N, K]
        auto t_bias = wrap(bias, torch::kBFloat16);  // [N]
        auto td = wrap(d, torch::kBFloat16);         // [M, N]

        // Pin the caller's stream instead of trusting torch's current stream.
        auto guard_stream =
            at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), ta.get_device());
        c10::cuda::CUDAStreamGuard guard(guard_stream);

        // beta = alpha = 1 (the defaults): D = bias + A @ B^T. ATen routes this
        // shape to `gemm_and_bias` (ATen/cuda/CUDABlas.h:94), i.e. cuBLASLt with
        // the BIAS epilogue, when the dtypes are uniform and the bias is the [N]
        // vector. The result is a fresh contiguous bf16 tensor, so it is copied
        // into the caller's buffer once.
        const auto result = at::addmm(t_bias, ta, tb.t());
        td.copy_(result);
    } catch (const std::exception &error) {
        set_error(std::string("bf16 gemm with bias: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error("bf16 gemm with bias: non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
    return D41F_OK;
}

// `d41f_gelu` has no vendored kernel either: `grep -rn gelu` over
// vendor/DeepGEMM, vendor/DeepEP and vendor/FlashMLA has no hit at all. Unlike
// the bias epilogue, a device path does exist here without one: ATen's GELU is
// already the exact function upstream calls (nn.GELU, approximate='none'), so
// this binding drives libtorch's kernel on the caller's stream. The arithmetic
// is the same as the host reference by construction -- bf16 decoded exactly,
// the formula in f32 (opmath_type<BFloat16> is float) and one RNE cast back.
// The f32 temporary is deliberate: it makes the opmath type explicit instead of
// relying on the out-variant's dispatch.
extern "C" int32_t d41f_gelu(const d41f_tensor *x, d41f_tensor *y, void *stream) {
    const int32_t status = d41f_int_gelu_validate(x, y, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    if (d41f_backend_ready() == 0u) {
        set_error("gelu: the vendor backend is not initialised (call d41f_backend_init first)");
        return D41F_ERR_BACKEND;
    }

    try {
        auto tx = wrap(x, torch::kBFloat16);
        auto ty = wrap(y, torch::kBFloat16);

        // Pin the caller's stream instead of trusting torch's current stream.
        auto guard_stream =
            at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), tx.get_device());
        c10::cuda::CUDAStreamGuard guard(guard_stream);

        const auto activated = at::gelu(tx.to(torch::kFloat));
        ty.copy_(activated.to(torch::kBFloat16));
    } catch (const std::exception &error) {
        set_error(std::string("gelu: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error("gelu: non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
    return D41F_OK;
}

// ===========================================================================
// The mHC prenorm GEMM.
//
// Upstream: mhc_ops.py:105-118 (`deep_gemm.tf32_hc_prenorm_gemm(a, fn, out_mul,
// sqr_sum, num_splits=16)`). Vendor entry:
// vendor/DeepGEMM/csrc/apis/hyperconnection.hpp:10-51, which dispatches on the
// device's arch major to sm90/sm100_tf32_hc_prenorm_gemm and JIT-compiles a
// kernel keyed on (n, k, block sizes, num_splits, swizzle mode, stages).
//
// The kernel is exactly the split-K producer the mHC reduce consumes:
//   * its grid is `num_splits * ceil_div(m, block_m)`, and block b computes
//     m-block b / num_splits over K-block range b % num_splits, so a split is a
//     contiguous run of 64-wide K blocks (`kNumKBlocksPerSplit` in
//     deep_gemm/include/deep_gemm/impls/sm100_tf32_hc_prenorm_gemm.cuh);
//   * the epilogue TMA-stores the f32 tile into `d[split, :, :]`, i.e. the
//     rank-3 [S, m, n] layout the vendor asserts with get_shape<3>(d);
//   * the cast-and-reduce warps square A (bf16 widened to f32) as they stage it
//     and write one f32 `sqr_sum[split, m]` per token: the sum of squares is
//     over the same K range as the dot products, and over A, not over `fn`.
// The 16x reduction and the RMSNorm are NOT here: they are
// d41f_mhc_reduce_partials_and_rmsnorm's job (csrc/mhc_ops.cpp), which is why
// this entry stops at the partials.
//
// Layout folding: the vendor accepts rank 3 / rank 2 only, while the mHC
// consumer names the same bytes [S, tokens, 1, cols] / [S, tokens, 1]. The gate
// has already established that the unit extent is exactly 1 and that both
// tensors are dense, so the from_blob below is a re-spelling of one buffer, not
// a reinterpretation of its contents.
// ===========================================================================

extern "C" int32_t d41f_hc_prenorm_gemm(const d41f_tensor *a, const d41f_tensor *fn,
                                        d41f_tensor *out_mul_splitted,
                                        d41f_tensor *sqrsum_splitted, int32_t num_splits,
                                        int32_t splits_layout, void *stream) {
    int64_t tokens = 0;
    int64_t cols = 0;
    int64_t depth = 0;
    const int32_t status = d41f_int_hc_prenorm_gemm_validate(
        a, fn, out_mul_splitted, sqrsum_splitted, num_splits, splits_layout, &tokens, &cols,
        &depth);
    if (status != D41F_OK) {
        return status;
    }
    if (d41f_backend_ready() == 0u) {
        set_error("hc prenorm gemm: the vendor backend is not initialised (call d41f_backend_init "
                  "with deep_gemm_root, cutlass_include and cuda_home first)");
        return D41F_ERR_BACKEND;
    }
    const bool trace = hc_prenorm_trace_enabled();
    if (trace) {
        std::fprintf(stderr,
                     "HC_PRENORM before: tokens=%lld cols=%lld k=%lld splits=%d layout=%d "
                     "a=%p fn=%p d=%p s=%p\n",
                     static_cast<long long>(tokens), static_cast<long long>(cols),
                     static_cast<long long>(depth), static_cast<int>(num_splits),
                     static_cast<int>(splits_layout), a->data, fn->data,
                     out_mul_splitted->data, sqrsum_splitted->data);
        std::fflush(stderr);
    }

    try {
        auto ta = wrap(a, torch::kBFloat16);
        auto tb = wrap(fn, torch::kFloat);

        const auto options_f32 =
            torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA);
        // Rank 3 / rank 2, dense: the shapes the vendor's get_shape<3>(d) and
        // get_shape<2>(sqr_sum) assert. The strides are the dense ones the gate
        // verified, spelled explicitly so no caller stride can leak in.
        torch::Tensor td = torch::from_blob(out_mul_splitted->data,
                                            {static_cast<int64_t>(num_splits), tokens, cols},
                                            {tokens * cols, cols, 1}, options_f32);
        torch::Tensor ts = torch::from_blob(sqrsum_splitted->data,
                                            {static_cast<int64_t>(num_splits), tokens},
                                            {tokens, 1}, options_f32);

        // Pin the caller's stream instead of trusting torch's current stream.
        auto guard_stream =
            at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), ta.get_device());
        c10::cuda::CUDAStreamGuard guard(guard_stream);

        // num_splits is passed as a value, never as nullopt: nullopt would make
        // the vendor expect rank-2 `d` and rank-1 `sqr_sum` (the single-split
        // spelling), i.e. a different contract over the same buffers.
        deep_gemm::hyperconnection::tf32_hc_prenorm_gemm(
            ta, tb, td, ts, std::make_optional(static_cast<int>(num_splits)));
    } catch (const std::exception &error) {
        if (trace) {
            std::fprintf(stderr, "HC_PRENORM threw: %s\n", error.what());
            std::fflush(stderr);
        }
        set_error(std::string("hc prenorm gemm: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        if (trace) {
            std::fprintf(stderr, "HC_PRENORM threw: non-standard exception\n");
            std::fflush(stderr);
        }
        set_error("hc prenorm gemm: non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
    if (trace) {
        /* The kernel is asynchronous: this line means the call returned, not
         * that the buffers hold results. Read them only after the stream is
         * synchronised (the parity test's D2H copy does that). */
        std::fprintf(stderr, "HC_PRENORM after: splits=%d d=%p s=%p\n",
                     static_cast<int>(num_splits), out_mul_splitted->data,
                     sqrsum_splitted->data);
        std::fflush(stderr);
    }
    return D41F_OK;
}

// ===========================================================================
// The WV einsum.
//
// Binds deep_gemm::einsum::fp8_einsum("bhr,hdr->bhd") (vendor/DeepGEMM/csrc/
// apis/einsum.hpp:251-299), the call upstream makes at deepinfer/.../attn.py:
// 215-221. Both scale-factor operands are the kernel-ready int32 packed ue8m0
// tensors the producers already hold, so the vendor's transform only checks
// their layout and returns them unchanged (csrc/apis/layout.hpp:64-66); no
// repack, no copy, and the output pair is written straight into the caller's
// buffers.
//
// The gate runs first, on the host, before any device object exists: a rejected
// call never builds a from_blob view and never touches the stream.
// ===========================================================================

#include "apis/einsum.hpp"

extern "C" int32_t d41f_fp8_einsum(const d41f_fp8_einsum_args *args, void *stream) {
    int64_t tokens = 0, groups = 0, out_dim = 0, contract_dim = 0;
    const int32_t status =
        d41f_int_fp8_einsum_validate(args, &tokens, &groups, &out_dim, &contract_dim);
    if (status != D41F_OK) {
        return status;
    }
    if (d41f_backend_ready() == 0u) {
        set_error("fp8 einsum: the vendor backend is not initialised (call d41f_backend_init "
                  "with deep_gemm_root, cutlass_include and cuda_home first)");
        return D41F_ERR_BACKEND;
    }

    try {
        auto ta = wrap(args->a, torch::kFloat8_e4m3fn);
        auto tsfa = wrap(args->sfa, torch::kInt);
        auto tb = wrap(args->b, torch::kFloat8_e4m3fn);
        auto tsfb = wrap(args->sfb, torch::kInt);
        auto td = wrap(args->d, torch::kFloat8_e4m3fn);
        auto tsfd = wrap(args->sfd, torch::kInt);

        // Pin the caller's stream instead of trusting torch's current stream.
        auto guard_stream =
            at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), ta.get_device());
        c10::cuda::CUDAStreamGuard guard(guard_stream);

        // The FP8 output pair is the only output form this entry exposes: it is
        // what `use_fp8_einsum_output` selects for layer 0 (attn.py:204-212).
        std::variant<torch::Tensor, std::pair<torch::Tensor, torch::Tensor>> d =
            std::make_pair(td, tsfd);
        deep_gemm::einsum::fp8_einsum(
            "bhr,hdr->bhd", {ta, tsfa}, {tb, tsfb}, d, std::nullopt,
            std::make_tuple(static_cast<int>(args->recipe_gran_mn_a),
                            static_cast<int>(args->recipe_gran_mn_b),
                            static_cast<int>(args->recipe_gran_k)),
            nullptr);
    } catch (const std::exception &error) {
        set_error(std::string("fp8 einsum: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error("fp8 einsum: non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_original_sym_moe_shared_sf(
    const d41f_sym_buffer *buffer, d41f_tensor *out, void *stream) {
    if (!buffer || !out || !stream || !buffer->base || buffer->is_allocated != 1 ||
        buffer->config.with_sf != 1 || buffer->config.num_shared_experts != 1 ||
        d41f_int_sym_buffer_validate(&buffer->config, nullptr) != D41F_OK ||
        d41f_original_dg_profile_active() != 1) {
        set_error("Original shared MegaMoE SF requires a live vendor symmetric handle and stream");
        return D41F_ERR_INVALID;
    }
    const auto &config = buffer->config;
    try {
        auto sym = wrap_sym_buffer(buffer);
        auto guard_stream = at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), sym.get_device());
        c10::cuda::CUDAStreamGuard guard(guard_stream);
        const auto [bytes, slice] = deep_gemm::mega::get_symm_buffer_size_for_mega_moe(
            config.num_ranks, config.num_experts, config.num_max_tokens_per_rank, config.num_topk,
            config.hidden, config.intermediate_hidden, "fp8xfp4", "swiglu", config.num_shared_experts);
        if (sym.nbytes() != static_cast<size_t>(bytes)) {
            set_error("Original shared MegaMoE SF size differs from the engine owner");
            return D41F_ERR_SHAPE;
        }
        auto shared = std::get<5>(slice(sym));
        *out = {};
        out->data = shared.data_ptr();
        out->ndim = 2;
        out->dtype = D41F_DTYPE_I32;
        for (int d = 0; d < 2; ++d) {
            out->shape[d] = shared.size(d);
            out->stride[d] = shared.stride(d);
        }
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error_string(std::string("Original shared MegaMoE SF: ") + error.what());
    } catch (...) {
        set_error("Original shared MegaMoE SF: non-standard vendor exception");
    }
    return D41F_ERR_BACKEND;
}

/* The fp8/fp4 fused MoE.
 *
 * Same call as the bf16 path plus the weight scale factors, which go in the
 * same tuple as their weight
 * (vendor/DeepGEMM/csrc/apis/mega_moe.hpp:155 fp8_fp4_mega_moe). */
namespace {

bool matches_moe_input(const d41f_tensor &input, const at::Tensor &target, int32_t dtype) {
    return input.data == target.data_ptr() && input.ndim == 2 && input.dtype == dtype &&
           input.shape[0] == target.size(0) && input.shape[1] == target.size(1) &&
           input.stride[0] == target.stride(0) && input.stride[1] == target.stride(1);
}

int32_t mega_moe_fp8(const d41f_mega_moe_args *args, const d41f_moe_weight_sf *weight_sf,
                     void *stream, bool direct_inputs, const d41f_tensor *original_shared_sf,
                     const d41f_tensor *original_expert_count) {
    int64_t tokens = 0, hidden_size = 0, inter = 0, experts_per_rank = 0;
    const int32_t status = d41f_int_mega_moe_fp8_validate(args, weight_sf, &tokens, &hidden_size,
                                                          &inter, &experts_per_rank);
    if (status != D41F_OK) {
        return status;
    }
    if (d41f_backend_ready() == 0u) {
        set_error_string("mega_moe (fp8/fp4): the vendor backend is not initialised (call "
                         "d41f_backend_init first)");
        return D41F_ERR_BACKEND;
    }
    const d41f_sym_buffer_config &config = args->sym_buffer->config;
    try {
        if (original_shared_sf) {
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusInvalidated;
            if (!stream || d41f_original_dg_profile_active() != 1 ||
                cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &capture) != cudaSuccess ||
                capture == cudaStreamCaptureStatusInvalidated ||
                (capture == cudaStreamCaptureStatusActive &&
                 !d41f_graph_model_capture_owner(stream, c10::cuda::current_device()))) {
                set_error("Original MegaMoE direct inputs require the installed eager or Torch graph stream");
                return D41F_ERR_INVALID;
            }
        } else if (direct_inputs) {
            // `DS41F_R11_DIRECT_MOE_INPUTS=1`: every verify bucket graph's capture
            // (1..=192 rows), not only the width-one one; the views are sliced to `tokens`.
            const auto* r11 = std::getenv("DS41F_R11_DIRECT_MOE_INPUTS");
            const bool r11_width = r11 && std::string_view(r11) == "1" && tokens >= 1 && tokens <= 192;
            bool admitted = (tokens == 1 || r11_width) &&
                            d41f_graph_model_capture_owner(stream, c10::cuda::current_device());
            const auto* prefill = std::getenv("DS41F_R10_PREFILL_MOE_DIRECT_SYM_INPUTS");
            if (tokens == 1024 && stream && prefill && std::string_view(prefill) == "1") {
                cudaStreamCaptureStatus capture = cudaStreamCaptureStatusInvalidated;
                admitted = cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &capture) == cudaSuccess
                    && capture == cudaStreamCaptureStatusNone;
            }
            if (!admitted || config.num_ranks != 8 || config.num_experts != 384 ||
                config.num_max_tokens_per_rank != 1024 || config.num_topk != 6 ||
                config.hidden != 5120 || config.intermediate_hidden != 2304 ||
                config.num_shared_experts != 1 || config.num_sms != 148 || config.with_sf != 1) {
                set_error("MegaMoE direct inputs require the fixed B200 width-one capture or N1024 eager prefill");
                return D41F_ERR_INVALID;
            }
        }
        auto y = wrap_2d(args->y, torch::kBFloat16);
        auto sym_buffer = wrap_sym_buffer(args->sym_buffer);
        std::vector<int64_t> sym_buffer_ptrs(args->sym_buffer_ptrs,
                                             args->sym_buffer_ptrs + args->num_sym_ranks);
        auto guard_stream = at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream),
                                                            y.get_device());
        c10::cuda::CUDAStreamGuard guard(guard_stream);

        /* The descriptors already carry the vendor's strides -- MN-major
         * (stride[1] == 1), pitch = stride[-1] -- and the gate has checked them
         * against check_sf_layout. from_blob must therefore copy the strides
         * rather than compact the tensor. */
        /* DeepGEMM spells packed FP4 as torch::kInt8
         * (csrc/utils/math.hpp:11 `kPackedFP4 = torch::kInt8`) and doubles the
         * last extent to recover the logical K (layout.hpp:57-63), so the ABI's
         * FP4 label maps onto kInt8 with the already-halved K extent. */
        const auto weight_type =
            args->l1_weights->dtype == D41F_DTYPE_FP4 ? torch::kInt8 : torch::kFloat8_e4m3fn;
        auto l1 = wrap_3d(args->l1_weights, weight_type);
        auto l2 = wrap_3d(args->l2_weights, weight_type);
        auto l1_sf = wrap_3d(weight_sf->l1_weights_sf, torch::kInt);
        auto l2_sf = wrap_3d(weight_sf->l2_weights_sf, torch::kInt);
        std::optional<std::tuple<torch::Tensor, torch::Tensor>> shared_l1_pair, shared_l2_pair;
        if (args->shared_l1_weights != nullptr) {
            /* 2-D: the shared expert is a plain (N, K) matrix, and the vendor
             * checks it with check_weights_layout_2d (mega_moe.hpp:211). */
            shared_l1_pair = std::make_tuple(wrap_2d(args->shared_l1_weights, torch::kFloat8_e4m3fn),
                                             wrap_2d(weight_sf->shared_l1_weights_sf, torch::kInt));
            shared_l2_pair = std::make_tuple(wrap_2d(args->shared_l2_weights, torch::kFloat8_e4m3fn),
                                             wrap_2d(weight_sf->shared_l2_weights_sf, torch::kInt));
        }
        const std::optional<float> clamp =
            args->activation_clamp >= 0.0f ? std::make_optional(args->activation_clamp)
                                           : std::nullopt;
        /* Stage the activations into the symmetric buffer.
         *
         * The vendor does not take x / x_sf / topk_idx / topk_weights as arguments: it
         * slices them out of the buffer it is handed (mega_moe.hpp:252-256, the same
         * `slice_input_buffers` closure used here) and the kernels dereference those
         * views. The ABI's fields are ordinary tensors, so an entry that does not copy
         * them leaves the kernel reading whatever the buffer was created with. A fresh
         * `d41f_sym_buffer_create` is `cudaMalloc` memory, so the layer's mixed-expert
         * output came back all zeros while the step returned D41F_OK - invisible to
         * every shape gate, and 25 steps of "ok".
         *
         * Same stream as the kernel (the guard above is active), so the copies are
         * ordered before it. Only the first `tokens` rows of each view are live; the
         * buffer is sized for num_max_tokens_per_rank. */
        const auto [required_bytes, slice_inputs] = deep_gemm::mega::get_symm_buffer_size_for_mega_moe(
            static_cast<int>(args->num_sym_ranks), static_cast<int>(args->num_experts),
            static_cast<int>(config.num_max_tokens_per_rank), static_cast<int>(args->num_topk),
            static_cast<int>(hidden_size), static_cast<int>(inter),
            "fp8xfp4", "swiglu", static_cast<int>(config.num_shared_experts));
        /* A named refusal, not the vendor's assertion: `DG_HOST_ASSERT` throws
         * `DGException` unqualified, and this translation unit is `extern "C"`, so the
         * macro does not compile here (the first build of this fix said so). The
         * numbers matter more than the macro anyway - a buffer created for another
         * geometry is the failure this can hit. */
        if (sym_buffer.nbytes() < static_cast<size_t>(required_bytes)) {
            set_error("mega_moe (fp8/fp4): sym buffer holds " +
                      std::to_string(static_cast<long long>(sym_buffer.nbytes())) +
                      " bytes, this geometry's vendor layout needs " +
                      std::to_string(static_cast<long long>(required_bytes)));
            return D41F_ERR_SHAPE;
        }
        auto staged = slice_inputs(sym_buffer);
        if (direct_inputs) {
            if (sym_buffer.nbytes() != static_cast<size_t>(required_bytes) ||
                !matches_moe_input(*args->x, std::get<0>(staged).narrow(0, 0, tokens), D41F_DTYPE_FP8_E4M3) ||
                !matches_moe_input(*args->x_sf, std::get<1>(staged).narrow(0, 0, tokens), D41F_DTYPE_I32) ||
                !matches_moe_input(*args->topk_idx, std::get<2>(staged).narrow(0, 0, tokens), D41F_DTYPE_I64) ||
                !matches_moe_input(*args->topk_weights, std::get<3>(staged).narrow(0, 0, tokens), D41F_DTYPE_F32)) {
                set_error("MegaMoE direct input descriptors must exactly match all vendor destination views");
                return D41F_ERR_SHAPE;
            }
        } else {
            std::get<0>(staged).narrow(0, 0, tokens).copy_(wrap_2d(args->x, torch::kFloat8_e4m3fn));
            std::get<1>(staged).narrow(0, 0, tokens).copy_(wrap_2d(args->x_sf, torch::kInt));
            std::get<2>(staged).narrow(0, 0, tokens).copy_(wrap_2d(args->topk_idx, torch::kInt64));
            std::get<3>(staged).narrow(0, 0, tokens).copy_(wrap_2d(args->topk_weights, torch::kFloat32));
        }
        /* The shared expert's activation scale-factor PAGES. A fourth input the
         * kernel reads from the buffer and does not derive from `x_sf`.
         *
         * Upstream stages it from the caller side: `SymmBuffer` exposes
         * `shared_l1_acts_sf` for exactly this (deep_gemm/mega/__init__.py:88-93),
         * and `tests/test_mega_moe.py:163` builds it with
         * `_to_shared_mega_moe_sf_layout(x_sf, block_m, pitch)` before `:197` copies
         * it in. That function's index is
         *   `(m // 128) * 128 + (m % 32) * 4 + (m % 128) // 32`
         * inside a page of `align(block_m, 128)` rows, i.e. the same UTCCP 4x32
         * transpose the weight tables use, applied to the TOKEN axis.
         *
         * Leaving it unwritten is not a shape error and not a refusal: `cudaMalloc`
         * contents are multiplied into every shared-expert activation, which on a
         * fresh allocation is exponent 0 (2^-127), so the shared expert silently
         * contributes nothing. The layer run measured exactly that: the kernel's MoE
         * output was 0.69 of the reference's in rms and 0.71-correlated with its own
         * oracle, with the missing energy in the shared term. */
        std::optional<torch::Tensor> expert_count;
        if (original_shared_sf) {
            if (config.num_shared_experts != 1 ||
                !matches_moe_input(*original_shared_sf, std::get<5>(staged), D41F_DTYPE_I32)) {
                set_error("Original mHC shared SF must exactly match the vendor full-capacity view");
                return D41F_ERR_SHAPE;
            }
            if (!original_expert_count || !original_expert_count->data ||
                original_expert_count->ndim != 2 || original_expert_count->dtype != D41F_DTYPE_I32 ||
                original_expert_count->shape[0] != experts_per_rank || original_expert_count->shape[1] != 1 ||
                original_expert_count->stride[0] != 1 || original_expert_count->stride[1] != 1) {
                set_error("Original MegaMoE requires the live per-layer EPLB expert-count span");
                return D41F_ERR_SHAPE;
            }
            expert_count = wrap_optional_vector(original_expert_count, torch::kInt);
        } else if (config.num_shared_experts > 0) {
            auto shared_acts_sf = std::get<5>(staged);  // [pitch, hidden/128], strides (1, pitch)
            auto x_sf_rows = wrap_2d(args->x_sf, torch::kInt);
            const int64_t sf_block_m =
                (static_cast<int64_t>(weight_sf->block_m) + 127) / 128 * 128;
            const int64_t in_page_rows = shared_acts_sf.size(0);
            if (sf_block_m <= 0 || in_page_rows < sf_block_m) {
                set_error("mega_moe (fp8/fp4): the shared scale-factor pages hold " +
                          std::to_string(static_cast<long long>(in_page_rows)) +
                          " rows, but BLOCK_M " + std::to_string(weight_sf->block_m) +
                          " needs pages of " + std::to_string(static_cast<long long>(sf_block_m)));
                return D41F_ERR_SHAPE;
            }
            /* Zero first: the rows beyond the live tokens are read by the M-major SF
             * tile even though their accumulators are discarded, and a run whose
             * discarded rows depend on allocator contents is not reproducible. */
            shared_acts_sf.zero_();
            if (fast_stage_enabled()) {
                /* E3: one index_copy_ replaces the 512 narrow+copy_ dispatches.
                 * Same slot formula, same page pitch (from the view), same
                 * sf_block_m, same zero_() above; see the helper's invariants. */
                stage_shared_acts_sf_indexed(shared_acts_sf, x_sf_rows, tokens,
                                             static_cast<int64_t>(weight_sf->block_m), sf_block_m);
            } else {
                for (int64_t token = 0; token < tokens; ++token) {
                    const int64_t in_block = token % weight_sf->block_m;
                    const int64_t slot = (in_block & ~static_cast<int64_t>(127)) +
                                         (in_block & 31) * 4 + ((in_block >> 5) & 3);
                    const int64_t page = token / weight_sf->block_m;
                    shared_acts_sf.narrow(0, page * sf_block_m + slot, 1)
                        .copy_(x_sf_rows.narrow(0, token, 1));
                }
            }
        }
        if (dump_requested()) {
            dump_moe_call("fp8/fp4 call", args, weight_sf);
        }
        /* MoE tile skew: the tile is the caller's. `weight_sf->block_m` is the heuristic's own
         * value or its skew tile (validated above), and the shared scale-factor pages were
         * laid out with it; the vendor would otherwise re-derive the tile from `tokens`
         * alone. Scoped to this launch. */
        struct BlockMRequest {
            int saved;
            explicit BlockMRequest(int value) : saved(deep_gemm::mega_moe_block_m_request) {
                deep_gemm::mega_moe_block_m_request = value;
            }
            ~BlockMRequest() { deep_gemm::mega_moe_block_m_request = saved; }
        } block_m_request(static_cast<int>(weight_sf->block_m));
        deep_gemm::mega::fp8_fp4_mega_moe(
            y, std::make_tuple(l1, l1_sf), std::make_tuple(l2, l2_sf), shared_l1_pair,
            shared_l2_pair, expert_count, sym_buffer, sym_buffer_ptrs,
            static_cast<int>(args->rank_idx),
            static_cast<int>(config.num_max_tokens_per_rank),
            static_cast<int>(args->num_experts), static_cast<int>(args->num_topk),
            /* the only triple the vendor accepts (mega_moe.hpp:170) */
            std::make_tuple(1, 1, 32), "swiglu", clamp, args->fast_math != 0);
    } catch (const std::exception &error) {
        dump_moe_call("fp8/fp4 call failed", args, weight_sf);
        set_error_string(std::string("mega_moe (fp8/fp4): ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error_string("mega_moe (fp8/fp4): non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_mega_moe_fp8(const d41f_mega_moe_args *args,
                                     const d41f_moe_weight_sf *weight_sf, void *stream) {
    return mega_moe_fp8(args, weight_sf, stream, false, nullptr, nullptr);
}

extern "C" int32_t d41f_mega_moe_fp8_direct_inputs(
    const d41f_mega_moe_args *args, const d41f_moe_weight_sf *weight_sf, void *stream) {
    return mega_moe_fp8(args, weight_sf, stream, true, nullptr, nullptr);
}

extern "C" int32_t d41f_mega_moe_fp8_original_inputs(
    const d41f_mega_moe_args *args, const d41f_moe_weight_sf *weight_sf,
    const d41f_tensor *shared_sf, const d41f_tensor *expert_count, void *stream) {
    if (!shared_sf || !expert_count) {
        set_error("Original MegaMoE requires the mHC shared SF result");
        return D41F_ERR_INVALID;
    }
    return mega_moe_fp8(args, weight_sf, stream, true, shared_sf, expert_count);
}

extern "C" int32_t d41f_device_bytes_equal(const d41f_byte_span *spans, size_t count,
                                            void *stream, uint8_t *equal) {
    if (!spans || count == 0 || !stream || !equal) {
        set_error("device byte comparison requires spans, a stream and an output flag");
        return D41F_ERR_INVALID;
    }
    for (size_t i = 0; i < count; ++i) {
        if (!spans[i].source || !spans[i].target || spans[i].bytes <= 0) {
            set_error("device byte comparison requires two nonempty allocations per span");
            return D41F_ERR_INVALID;
        }
    }
    try {
        const auto device = c10::cuda::current_device();
        c10::cuda::CUDAStreamGuard guard(
            c10::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), device));
        const auto options = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
        std::vector<at::Tensor> mismatches;
        mismatches.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const auto &span = spans[i];
            auto source = torch::from_blob(const_cast<void *>(span.source), {span.bytes}, options);
            auto target = torch::from_blob(const_cast<void *>(span.target), {span.bytes}, options);
            mismatches.push_back(at::any(at::ne(source, target)));
        }
        *equal = static_cast<uint8_t>(!at::any(at::stack(mismatches)).item<bool>());
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("device byte comparison: ") + error.what());
        return D41F_ERR_BACKEND;
    }
}

// Use the existing Torch device indexing operators for the dense score A/B.
extern "C" int32_t d41f_r10_gather_index_k_latent(
    const d41f_tensor *latent, const d41f_tensor *row, const d41f_tensor *output, void *stream) {
    try {
        const auto device = c10::cuda::current_device();
        c10::cuda::CUDAStreamGuard guard(
            c10::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), device));
        auto result = wrap(output, at::kBFloat16);
        at::index_select_out(result, wrap(latent, at::kBFloat16), 0, wrap(row, at::kInt));
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("gather index K latent: ") + error.what());
        return D41F_ERR_BACKEND;
    }
}

extern "C" int32_t d41f_r10_publish_index_k_row(
    const d41f_tensor *pages, int32_t page_rows, const d41f_tensor *metadata,
    const d41f_tensor *keys, const d41f_tensor *scales, const d41f_tensor *key_row,
    const d41f_tensor *scale_row, void *stream) {
    try {
        const auto device = c10::cuda::current_device();
        c10::cuda::CUDAStreamGuard guard(
            c10::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), device));
        const auto bytes = pages->shape[0] * pages->stride[0];
        const auto scale_offset = page_rows * 64;
        const auto options = torch::TensorOptions().device(torch::kCUDA);
        auto cache_keys = torch::from_blob(pages->data, {bytes / 64, 64}, options.dtype(at::kByte));
        auto *scale_base = static_cast<uint8_t *>(pages->data) + scale_offset;
        auto cache_scales = torch::from_blob(scale_base, {(bytes - scale_offset) / 4}, options.dtype(at::kInt));
        auto *indices = static_cast<int64_t *>(metadata->data);
        auto result_key = wrap(key_row, at::kByte);
        auto result_scale = wrap(scale_row, at::kInt);
        auto slot = torch::from_blob(indices + 3, {1}, options.dtype(at::kLong));
        at::index_select_out(result_key, cache_keys, 0, torch::from_blob(indices + 1, {1}, options.dtype(at::kLong)));
        at::index_select_out(result_scale, cache_scales, 0, torch::from_blob(indices + 2, {1}, options.dtype(at::kLong)));
        wrap(keys, at::kByte).index_copy_(0, slot, result_key);
        wrap(scales, at::kInt).index_copy_(0, slot, result_scale);
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("publish index K row: ") + error.what());
        return D41F_ERR_BACKEND;
    }
}

namespace deep_jit::cuda::driver {
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuLibraryGetKernel)
}

namespace {
std::shared_ptr<deep_jit::cuda::Kernel> load_native_index_transform(
    const char *folder, int device, const char *operation, int page_rows, const char *symbol = nullptr) {
    using Kernel = deep_jit::cuda::Kernel;
    static std::mutex mutex;
    static std::map<std::pair<int, std::string>, std::shared_ptr<Kernel>> kernels;
    const std::lock_guard<std::mutex> guard(mutex);
    const auto key = std::make_pair(device, std::string(folder) + (symbol ? std::string("/") + symbol : ""));
    const auto existing = kernels.find(key);
    if (existing != kernels.end())
        return existing->second;
    auto kernel = [&] {
        if (!symbol)
            return Kernel::load(folder, deep_jit::Env("DS41F_R10_INDEX_TRANSFORM"));
        using namespace deep_jit::cuda::driver;
        const auto path = std::filesystem::path(folder) / "kernel.cubin";
        CUlibrary library{};
        DJ_CUDA_DRIVER_CHECK(lazy_cuLibraryLoadFromFile(&library, path.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0));
        try {
            CUkernel entry{};
            CUfunction function{};
            DJ_CUDA_DRIVER_CHECK(lazy_cuLibraryGetKernel(&entry, library, symbol));
            DJ_CUDA_DRIVER_CHECK(lazy_cuKernelGetFunction(&function, entry));
            return std::make_shared<Kernel>(library, function);
        } catch (...) {
            lazy_cuLibraryUnload(library);
            throw;
        }
    }();
    kernels.emplace(key, kernel);
    if (page_rows > 0)
        std::fprintf(stderr, "DS41F-NATIVE-INDEX-%s device=%d page=%d\n", operation, device, page_rows);
    else
        std::fprintf(stderr, "DS41F-NATIVE-INDEX-%s device=%d\n", operation, device);
    return kernel;
}

deep_jit::cuda::LaunchOptions native_index_transform_launch(int grid, void *stream) {
    deep_jit::cuda::LaunchOptions launch{};
    launch.grid_dim = dim3(grid);
    launch.block_dim = dim3(128);
    launch.cluster_dim = dim3(1);
    launch.num_smem_bytes = 2560;
    launch.stream = static_cast<cudaStream_t>(stream);
    launch.cooperative = false;
    launch.enable_pdl = true;
    launch.nonportable_cluster_size_allowed = false;
    return launch;
}
}  // namespace

extern "C" int32_t d41f_r10_native_index_q_strided(
    const char *folder, const void *projected, const void *rope, const void *positions,
    void *packed, void *scales, int32_t rows, int32_t row_stride, void *stream) {
    if (!folder || !projected || !rope || !positions || !packed || !scales)
        return D41F_ERR_INVALID;
    // DeepInfer passes the physical stride of the index slice, including
    // the 32768 preceding attention Q columns when the weight is merged.
    if (rows <= 0 || rows > INT32_MAX / 2 || (row_stride != 4096 && row_stride != 36864))
        return D41F_ERR_SHAPE;
    try {
        int device = -1;
        if (cudaGetDevice(&device) != cudaSuccess)
            return D41F_ERR_BACKEND;
        const auto kernel = load_native_index_transform(folder, device, "Q", 0);
        const auto launch = native_index_transform_launch(rows * 2, stream);
        const auto *cos = static_cast<const float *>(rope);
        kernel->launch(launch, cos, packed, scales, positions, cos + 32, projected, 64, rows, 128, row_stride);
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("native index Q: ") + error.what());
        return D41F_ERR_BACKEND;
    }
}

extern "C" int32_t d41f_r10_native_index_q(
    const char *folder, const void *projected, const void *rope, const void *positions,
    void *packed, void *scales, int32_t rows, void *stream) {
    return d41f_r10_native_index_q_strided(folder, projected, rope, positions, packed, scales, rows, 4096, stream);
}

// Launch the pinned DeepInfer TileLang K cache specialization. A page holds its rows' 64 B of
// FP4 values, then their 4 B scales; `page_stride` is the bytes from one page to the next (the
// kernel's runtime block stride, the same for both planes): DeepInfer's interleaved 114048, or
// the compact page_rows * 68.
extern "C" int32_t d41f_r10_native_index_k(
    const char *folder, const void *projected, const void *norm, const void *rope,
    const void *positions, const void *slots, void *pages, int32_t page_rows,
    int32_t page_stride, int32_t rows, int32_t blocks, void *stream) {
    if (!folder || !projected || !norm || !rope || !positions || !slots || !pages)
        return D41F_ERR_INVALID;
    if ((page_rows != 64 && page_rows != 128) || rows <= 0 || blocks <= 0
        || page_stride < page_rows * 68 || page_stride % 16 != 0)
        return D41F_ERR_SHAPE;
    try {
        int device = -1;
        if (cudaGetDevice(&device) != cudaSuccess)
            return D41F_ERR_BACKEND;
        const auto kernel = load_native_index_transform(folder, device, "K", page_rows);
        const auto launch = native_index_transform_launch((rows + 15) / 16, stream);
        auto *cache = static_cast<uint8_t *>(pages);
        const auto *cos = static_cast<const float *>(rope);
        kernel->launch(launch, cache, cache + page_rows * 64, cos, positions, cos + 32, slots, norm,
                       projected, 64, rows, blocks, 128, 4, page_stride, 128);
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("native index K: ") + error.what());
        return D41F_ERR_BACKEND;
    }
}

// Original TileLang convert_kv_index_tl(1, 512, 128, page_rows).
extern "C" int32_t d41f_r10_native_index_convert(
    const char *folder, const void *table, const void *lengths, void *topk,
    int32_t batch, int32_t page_rows, void *stream) {
    if (!folder || !table || !lengths || !topk)
        return D41F_ERR_INVALID;
    if (batch <= 0 || batch > 192 || (page_rows != 64 && page_rows != 128))
        return D41F_ERR_SHAPE;
    try {
        int device = -1;
        if (cudaGetDevice(&device) != cudaSuccess)
            return D41F_ERR_BACKEND;
        const auto kernel = load_native_index_transform(folder, device, "CONVERT", page_rows);
        auto launch = native_index_transform_launch(1, stream);
        launch.grid_dim = dim3(1, batch);
        launch.num_smem_bytes = 0;
        kernel->launch(launch, table, lengths, topk, batch);
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("native index slot conversion: ") + error.what());
        return D41F_ERR_BACKEND;
    }
}

// Original DeepInfer load_kv_index_tl(128, 129, false).
extern "C" int32_t d41f_r10_native_swa_index(
    const char *folder, const void *offset_lengths, void *indices, int32_t batch, void *stream) {
    if (!folder || !offset_lengths || !indices)
        return D41F_ERR_INVALID;
    if (batch <= 0 || batch > 192)
        return D41F_ERR_SHAPE;
    try {
        int device = -1;
        if (cudaGetDevice(&device) != cudaSuccess)
            return D41F_ERR_BACKEND;
        const auto kernel = load_native_index_transform(folder, device, "SWA", 0);
        auto launch = native_index_transform_launch(batch, stream);
        launch.num_smem_bytes = 0;
        kernel->launch(launch, indices, offset_lengths, batch);
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("native decode SWA index: ") + error.what());
        return D41F_ERR_BACKEND;
    }
}

#ifdef D41F_WITH_NATIVE_PAGED_INDEX
namespace {

// DeepSelect api.cpp's dispatch for BF16 input, index-sorted I32, no values.
void native_index_topk(const torch::Tensor &logits, const torch::Tensor &lengths,
                       const torch::Tensor &output, cudaStream_t stream,
                       const torch::Tensor &offsets = {}) {
    const auto *prop = at::cuda::getDeviceProperties(c10::cuda::current_device());
    TopkSelectArgs args{};
    args.batch_size = logits.size(0);
    args.vocab_size = logits.size(1);
    args.topk = output.size(1);
    args.input = logits.data_ptr();
    args.output_index = output.data_ptr();
    args.end_ptr = lengths.data_ptr<int>();
    args.output_idx_offset = offsets.defined() ? offsets.data_ptr<int>() : nullptr;
    args.stride_input_batch = logits.stride(0);
    args.stride_output_index_batch = output.stride(0);
    args.sorted_index = true;
    args.idx_oob_fill_value = -1;
    args.shared_memory_size_per_sm = prop->sharedMemPerBlockOptin;
    args.stream = stream;
    using SingleWave = TopkSelectConfig<nv_bfloat16, int32_t, false, true, false,
                                       512, 512, 1, 8192, 4096, 5>;
    using MultiWave = TopkSelectConfig<nv_bfloat16, int32_t, false, true, false,
                                      512, 256, 2, 4096, 4096, 4>;
    using BlockTopK = TopkSelectConfig<nv_bfloat16, int32_t, false, true, false,
                                      4096, 512, 1, 8192, 4096, 3>;
    if (args.topk > 1024) {
        topk_select_bf16_normal::run_topk_select_kernel<BlockTopK>(args);
    } else if (args.batch_size <= prop->multiProcessorCount) {
        topk_select_bf16_normal::run_topk_select_kernel<SingleWave>(args);
    } else {
        topk_select_bf16_normal::run_topk_select_kernel<MultiWave>(args);
    }
}
} // namespace

/* Logprobs: the top logprobs of each row, as DeepInfer's sampler computes them
 * (`Sampler._prepare_top_info`: `deep_select.topk(logprobs, max_top_logprobs, sorted=True,
 * indices_type=torch.int32)`), through DeepSelect api.cpp's FP32 value-sorted dispatch for
 * `topk <= 512` and interface.py's defaults (no `end`, index fill 2147483647, value fill
 * -inf, abort on NaN). `logprobs` is [rows, vocab] F32 with a row stride that is a multiple
 * of 1024 bytes; `values` / `indices` are [rows, >= k] F32 / I32 with a row stride that is a
 * multiple of 32 bytes. Each output row holds its k largest logprobs in descending order. */
extern "C" int32_t d41f_logprob_topk(const d41f_tensor *logprobs, const d41f_tensor *values,
                                     const d41f_tensor *indices, int32_t k, void *stream) {
    try {
        if (logprobs->ndim != 2 || values->ndim != 2 || indices->ndim != 2 ||
            logprobs->dtype != D41F_DTYPE_F32 || values->dtype != D41F_DTYPE_F32 ||
            indices->dtype != D41F_DTYPE_I32)
            return D41F_ERR_SHAPE;
        const int64_t rows = logprobs->shape[0];
        if (k <= 0 || k > 512 || rows <= 0 || values->shape[0] != rows ||
            indices->shape[0] != rows || values->shape[1] < k || indices->shape[1] < k ||
            logprobs->stride[1] != 1 || values->stride[1] != 1 || indices->stride[1] != 1 ||
            logprobs->stride[0] * 4 % INPUT_STRIDE_ALIGNMENT_REQUIREMENT != 0 ||
            values->stride[0] * 4 % OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT != 0 ||
            indices->stride[0] * 4 % OUTPUT_STRIDE_ALIGNMENT_REQUIREMENT != 0 ||
            static_cast<uint64_t>(logprobs->shape[1]) >= MAX_VOCAB_SIZE)
            return D41F_ERR_SHAPE;
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess)
            return D41F_ERR_BACKEND;
        int shared_memory_per_sm = 0;
        if (cudaDeviceGetAttribute(&shared_memory_per_sm, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                   device) != cudaSuccess)
            return D41F_ERR_BACKEND;
        TopkSelectArgs args{};
        args.batch_size = static_cast<uint32_t>(rows);
        args.vocab_size = static_cast<uint32_t>(logprobs->shape[1]);
        args.topk = static_cast<uint32_t>(k);
        args.input = logprobs->data;
        args.output_value = values->data;
        args.output_index = indices->data;
        args.stride_input_batch = static_cast<uint64_t>(logprobs->stride[0]);
        args.stride_output_value_batch = static_cast<uint64_t>(values->stride[0]);
        args.stride_output_index_batch = static_cast<uint64_t>(indices->stride[0]);
        args.sorted_value = true;
        args.sorted_index = false;
        args.return_value = true;
        args.idx_oob_fill_value = 2147483647;
        args.value_oob_fill_value = -std::numeric_limits<float>::infinity();
        args.abort_when_nan_found = true;
        args.shared_memory_size_per_sm = static_cast<uint64_t>(shared_memory_per_sm);
        args.stream = static_cast<cudaStream_t>(stream);
        using SortedFp32 = TopkSelectConfig<float, int32_t, true, false, true, 512, 512, 1, 8192, 4096, 3>;
        topk_select_fp32::run_topk_select_kernel<SortedFp32>(args);
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("logprob top-k: ") + error.what());
        return D41F_ERR_BACKEND;
    }
}

namespace {
constexpr int prefill_candidate_block_size = 8;
constexpr int prefill_candidate_blocks = 2048;
constexpr int prefill_candidate_limit = prefill_candidate_block_size * prefill_candidate_blocks;

// DeepInfer's candidate_block_max_tl(L, 8) for the logits width L its block folder
// was compiled for (candidate_blocks.py:38-46, cuda/candidate_blocks.py:31-37): ceil(L / 8)
// blocks, score rows padded to 1024 bytes for DeepSelect, one reduce task per 16384 columns of a
// row pair. The frozen L = 16384 gives 2048 blocks, stride 2048 and one task, as before; a longer
// tier is DeepInfer's runtime length (max_model_len + 16, a multiple of 16). The top-k keeps
// prefill_candidate_blocks (the config's candidate_topk_blocks) at every tier.
struct CandidateGeometry {
    int blocks;
    int score_stride;
    int tasks_per_group;
};

bool candidate_context_admitted(int64_t context) {
    return context == prefill_candidate_limit
        || (context > prefill_candidate_limit && context % 16 == 0 && context <= (1 << 20) + 16);
}

// Negative control, diagnostics only (`DS41F_P3_NEGATIVE_FIRST_BLOCKS=1`): every
// row keeps its first candidate blocks instead of the top-k, which is what a 2048-block table
// without selection would read. The long-context gate requires it to lose agreement.
bool negative_first_blocks() {
    static const bool enabled = [] {
        const char *value = std::getenv("DS41F_P3_NEGATIVE_FIRST_BLOCKS");
        return value && std::string(value) == "1";
    }();
    return enabled;
}

CandidateGeometry candidate_geometry(int context) {
    constexpr int score_items = 1024 / 2;
    constexpr int tokens_per_task = 2 * 8192;
    const int blocks = (context + prefill_candidate_block_size - 1) / prefill_candidate_block_size;
    return {blocks, (blocks + score_items - 1) / score_items * score_items,
            (context + tokens_per_task - 1) / tokens_per_task};
}

struct NativePrefillCandidates {
    torch::Tensor blocks;
    torch::Tensor lens;
    torch::Tensor starts;
    torch::Tensor schedule;
    int kv_rows;
};

void select_candidate_blocks(
    const torch::Tensor &logits, const torch::Tensor &lengths, const torch::Tensor &blocks,
    const char *block_folder, int device, cudaStream_t stream) {
    const int n = logits.size(0);
    if (n <= 0 || !candidate_context_admitted(logits.size(1))
        || lengths.numel() != n || blocks.size(0) != n || blocks.size(1) != prefill_candidate_blocks)
        throw std::invalid_argument("native candidate block geometry");
    const auto geometry = candidate_geometry(static_cast<int>(logits.size(1)));
    const auto bf16 = logits.options();
    const auto block_scores = at::empty({n, geometry.score_stride}, bf16);
    const int padded_rows = (n + 3) / 4 * 4;
    const auto valid_blocks = at::empty({padded_rows}, lengths.options());
    const auto task_ids = at::empty({(n + 1) / 2 * geometry.tasks_per_group}, lengths.options());
    const auto num_tasks = at::empty({1}, lengths.options());
    const auto prepare = load_native_index_transform(
        block_folder, device, "CANDIDATE-PREPARE", 0, "_candidate_block_max_kernel");
    const auto reduce = load_native_index_transform(
        block_folder, device, "CANDIDATE-REDUCE", 0, "_candidate_block_max_kernel_1");
    auto launch = native_index_transform_launch((n + 255) / 256, stream);
    launch.num_smem_bytes = 512;
    prepare->launch(launch, num_tasks.data_ptr(), task_ids.data_ptr(), valid_blocks.data_ptr(),
                    lengths.data_ptr(), n, padded_rows);
    launch.grid_dim = dim3(148);
    launch.block_dim = dim3(1024);
    launch.num_smem_bytes = 0;
    reduce->launch(launch, block_scores.data_ptr(), logits.data_ptr(), num_tasks.data_ptr(),
                   task_ids.data_ptr(), valid_blocks.data_ptr(), static_cast<int>(logits.stride(0)), n,
                   geometry.score_stride, padded_rows);

    native_index_topk(block_scores, valid_blocks.narrow(0, 0, n), blocks, stream);
    if (negative_first_blocks()) {
        const auto first = at::arange(prefill_candidate_blocks, blocks.options()).unsqueeze(0);
        blocks.copy_(at::where(first < valid_blocks.narrow(0, 0, n).unsqueeze(1), first, at::full_like(first, -1)));
    }
}

torch::Tensor compact_candidate_lengths(
    const torch::Tensor &blocks, const torch::Tensor &lengths, const char *lens_folder,
    int device, cudaStream_t stream) {
    const int n = blocks.size(0);
    const auto lens = at::empty({n}, lengths.options());
    const auto compact = load_native_index_transform(lens_folder, device, "CANDIDATE-LENS", 0);
    auto launch = native_index_transform_launch(n, stream);
    launch.block_dim = dim3(32);
    launch.num_smem_bytes = 0;
    compact->launch(launch, blocks.data_ptr(), lens.data_ptr(), lengths.data_ptr(),
                    static_cast<int>(blocks.stride(0)), n);
    return lens;
}

// Packed prefill: logits and candidate blocks are local to each query's span (at most
// prefill_candidate_limit rows); kv_rows is the whole packed gather, which only bounds the
// absolute blocks DeepGEMM schedules, so a packed dispatch may exceed one request's limit.
// Any row count: DeepInfer's candidate kernels (candidate_blocks.py) constrain only the row
// strides; the prepare/reduce launches pad rows to 4 and pair them in tasks.
void check_prefill_candidate_rows(int64_t rows, int64_t logits_width, int kv_rows, bool packed) {
    const int64_t kv_limit = packed ? (1 << 24) : logits_width;
    if (rows <= 0 || kv_rows <= 0 || kv_rows > kv_limit)
        throw std::invalid_argument("native prefill candidate geometry");
}

// The part of the candidate state that reads every row at once: the compact lengths, the
// absolute blocks and DeepGEMM's sparse schedule, from blocks [rows, 2048] already selected
// (whole, or chunk by chunk by prefill_index_select).
NativePrefillCandidates finish_prefill_candidates(
    const torch::Tensor &blocks, const torch::Tensor &start, const torch::Tensor &end,
    int kv_rows, const char *lens_folder, int device, cudaStream_t stream,
    const torch::Tensor &lengths) {
    const auto lens = compact_candidate_lengths(blocks, lengths, lens_folder, device, stream);
    // DeepGEMM schedules absolute blocks and the restore kernel consumes local blocks.
    const auto absolute_blocks = lengths.is_same(end) ? blocks
        : blocks + at::div(start, prefill_candidate_block_size, c10::string_view("floor")).unsqueeze(1);
    const auto schedule = deep_gemm::attention::get_sparse_mqa_logits_metadata(
        start, end, kv_rows, absolute_blocks, deep_gemm::kPackedFP4, prefill_candidate_block_size, true);
    return {blocks, lens, start, schedule, kv_rows};
}

NativePrefillCandidates build_prefill_candidates(
    const torch::Tensor &logits, const torch::Tensor &start, const torch::Tensor &end,
    int kv_rows, const char *block_folder, const char *lens_folder, int device,
    cudaStream_t stream, const torch::Tensor &lengths) {
    const int n = logits.size(0);
    check_prefill_candidate_rows(n, logits.size(1), kv_rows, !lengths.is_same(end));
    const auto blocks = at::empty({n, prefill_candidate_blocks}, end.options());
    select_candidate_blocks(logits, lengths, blocks, block_folder, device, stream);
    return finish_prefill_candidates(blocks, start, end, kv_rows, lens_folder, device, stream, lengths);
}

// FNV-1a over a tensor's bytes, read back on the current stream.
uint64_t tensor_fingerprint(const torch::Tensor &tensor) {
    const auto host = tensor.contiguous().cpu();
    const auto *bytes = static_cast<const uint8_t *>(host.data_ptr());
    const size_t count = static_cast<size_t>(host.numel()) * host.element_size();
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0; i < count; ++i)
        hash = (hash ^ bytes[i]) * 1099511628211ull;
    return hash;
}
}  // namespace

// Legacy score-plane handoff used by the same-binary control.
extern "C" int32_t d41f_r10_prefill_candidates(
    const char *block_folder, const char *lens_folder, const d41f_tensor *scores,
    const d41f_tensor *valid_lens, void **state, void *stream) {
    try {
        const auto device = c10::cuda::current_device();
        const auto cuda_stream = static_cast<cudaStream_t>(stream);
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(cuda_stream, device));
        const auto end = wrap(valid_lens, at::kInt);
        const int kv_rows = scores->shape[1];
        if (kv_rows <= 0 || kv_rows > prefill_candidate_limit)
            return D41F_ERR_SHAPE;
        auto logits = at::empty({scores->shape[0], prefill_candidate_limit}, end.options().dtype(at::kBFloat16));
        logits.narrow(1, 0, kv_rows).copy_(wrap(scores, at::kBFloat16));
        *state = new NativePrefillCandidates(build_prefill_candidates(
            logits, at::zeros_like(end), end, kv_rows, block_folder, lens_folder, device, cuda_stream, end));
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("native prefill candidate schedule: ") + error.what());
        return D41F_ERR_BACKEND;
    }
}

// DeepGEMM returns compressed logits local to each query's valid span.
// The packed prefill path offsets the selected columns into its gathered cache.
// chunk_rows > 0 and below the row count: the logits plane runs in query-row chunks of that
// many rows (the last one takes the rest), as DeepInfer's indexer does (index_attn.py
// _topk_prefill): each chunk's DeepGEMM logits, candidate blocks and DeepSelect top-k are
// written to that chunk's rows of the full outputs, and the candidate state's compact lengths
// and sparse schedule are then built over all rows at once. Every row's logits, blocks and
// top-k depend on that row alone; DeepSelect picks its launch configuration by the rows of a
// call (at most the SM count: one wave), so the caller keeps every chunk on the same side of
// that bound as the whole call. chunk_rows is a multiple of 8, so each chunk starts at a
// 32-byte aligned metadata row and the candidate reduce keeps its row pairs. A plane chunk is
// freed (to the caching allocator) before the next one is allocated.
static int32_t prefill_index_select(
    const d41f_indexer_args *args, int32_t max_context_len, const char *block_folder,
    const char *lens_folder, void **candidate_state, void *stream, bool packed_requests,
    int32_t chunk_rows) {
    if ((candidate_state && (!block_folder || !lens_folder)) || (packed_requests && args && args->scores))
        return D41F_ERR_INVALID;
    // The diagnostic score plane is one whole plane: it is never chunked.
    if (chunk_rows < 0 || chunk_rows % 8 != 0 || (chunk_rows > 0 && args && args->scores))
        return D41F_ERR_INVALID;
    d41f_indexer_geometry geometry{};
    const auto result = d41f_int_indexer_validate(args, 0, &geometry);
    if (result != D41F_OK)
        return result;
    // A packed dispatch gathers several requests' KV; DeepGEMM's logits stay local to
    // each query's [start, end) span, whose length the host metadata bounds by one request.
    if (geometry.s_kv <= 0 || (!packed_requests && geometry.s_kv > max_context_len)
        || geometry.s_kv > (1 << 24))
        return D41F_ERR_SHAPE;

    try {
        const auto device = c10::cuda::current_device();
        const auto cuda_stream = static_cast<cudaStream_t>(stream);
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(cuda_stream, device));
        const auto query = std::make_tuple(wrap(args->q, deep_gemm::kPackedFP4),
                                            std::optional<torch::Tensor>(wrap(args->q_sf, at::kInt)));
        const auto kv = std::make_tuple(wrap(args->k, deep_gemm::kPackedFP4), wrap(args->k_sf, at::kInt));
        const auto end = wrap(args->cu_seq_len_k_end, at::kInt);
        // Sparse consumers read starts when restoring logical indices.
        const auto start = candidate_state && !packed_requests ? at::zeros_like(end)
            : wrap(args->cu_seq_len_k_start, at::kInt);
        const auto lengths = packed_requests ? end - start : end;
        const int64_t rows = end.size(0);
        if (chunk_rows > 0 && rows > chunk_rows) {
            const auto &q_fp = std::get<0>(query);
            const auto &q_sf = *std::get<1>(query);
            const auto weights = wrap(args->weights, at::kBFloat16);
            const auto topk = wrap(args->topk_indices, at::kInt);
            torch::Tensor blocks;
            if (candidate_state) {
                check_prefill_candidate_rows(rows, max_context_len, geometry.s_kv, packed_requests);
                blocks = at::empty({rows, prefill_candidate_blocks}, end.options());
            }
            for (int64_t first = 0; first < rows; first += chunk_rows) {
                const int64_t count = std::min<int64_t>(chunk_rows, rows - first);
                const auto chunk_start = start.narrow(0, first, count);
                const auto chunk_lengths = lengths.narrow(0, first, count);
                const auto chunk_logits = deep_gemm::attention::fp8_fp4_mqa_logits(
                    std::make_tuple(q_fp.narrow(0, first, count),
                                    std::optional<torch::Tensor>(q_sf.narrow(0, first, count))),
                    kv, weights.narrow(0, first, count), chunk_start, end.narrow(0, first, count),
                    max_context_len);
                if (candidate_state) {
                    select_candidate_blocks(chunk_logits, chunk_lengths, blocks.narrow(0, first, count),
                                            block_folder, device, cuda_stream);
                }
                native_index_topk(chunk_logits, chunk_lengths, topk.narrow(0, first, count), cuda_stream,
                                  packed_requests ? chunk_start : torch::Tensor{});
            }
            if (candidate_state) {
                *candidate_state = new NativePrefillCandidates(finish_prefill_candidates(
                    blocks, start, end, geometry.s_kv, lens_folder, device, cuda_stream, lengths));
            }
            return D41F_OK;
        }
        const auto logits = deep_gemm::attention::fp8_fp4_mqa_logits(
            query, kv, wrap(args->weights, at::kBFloat16), start, end, max_context_len);
        std::optional<NativePrefillCandidates> candidates;
        if (candidate_state) {
            candidates.emplace(build_prefill_candidates(
                logits, start, end, geometry.s_kv, block_folder, lens_folder, device, cuda_stream, lengths));
        }
        native_index_topk(logits, lengths, wrap(args->topk_indices, at::kInt), cuda_stream,
                          packed_requests ? start : torch::Tensor{});
        if (args->scores) {
            // The legacy candidate path and explicit diagnostics read a masked plane.
            const auto columns = at::arange(geometry.s_kv, end.options()).unsqueeze(0);
            auto scores = wrap(args->scores, at::kBFloat16);
            scores.copy_(logits.narrow(1, 0, geometry.s_kv));
            scores.masked_fill_(columns.ge(end.unsqueeze(1)), -std::numeric_limits<float>::infinity());
        }
        if (candidate_state)
            *candidate_state = new NativePrefillCandidates(std::move(*candidates));
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("native prefill index select: ") + error.what());
        return D41F_ERR_BACKEND;
    }
}

extern "C" int32_t d41f_r10_prefill_index_select(
    const d41f_indexer_args *args, int32_t max_context_len, int32_t chunk_rows, const char *block_folder,
    const char *lens_folder, void **candidate_state, void *stream) {
    return prefill_index_select(args, max_context_len, block_folder, lens_folder, candidate_state, stream, false,
                                chunk_rows);
}

extern "C" int32_t d41f_r10_packed_prefill_index_select(
    const d41f_indexer_args *args, int32_t max_context_len, int32_t chunk_rows, const char *block_folder,
    const char *lens_folder, void **candidate_state, void *stream) {
    return prefill_index_select(args, max_context_len, block_folder, lens_folder, candidate_state, stream, true,
                                chunk_rows);
}

extern "C" void d41f_r10_prefill_candidates_drop(void *state) {
    delete static_cast<NativePrefillCandidates *>(state);
}

// Diagnostics: FNV-1a fingerprints and element counts of a candidate state's blocks,
// compact lengths and sparse schedule (out[0..6]: blocks, count, lens, count, schedule, count),
// read back on `stream`. The chunked selection must reproduce the whole one's state exactly.
extern "C" int32_t d41f_r10_prefill_candidates_fingerprint(const void *candidate_state, uint64_t *out,
                                                           void *stream) {
    if (!candidate_state || !out)
        return D41F_ERR_INVALID;
    try {
        const auto &state = *static_cast<const NativePrefillCandidates *>(candidate_state);
        const auto device = c10::cuda::current_device();
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), device));
        const torch::Tensor parts[] = {state.blocks, state.lens, state.schedule};
        for (int i = 0; i < 3; ++i) {
            out[2 * i] = tensor_fingerprint(parts[i]);
            out[2 * i + 1] = static_cast<uint64_t>(parts[i].numel());
        }
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("native prefill candidate fingerprint: ") + error.what());
        return D41F_ERR_BACKEND;
    }
}

extern "C" int32_t d41f_r10_prefill_sparse_select(
    const void *candidate_state, const char *restore_folder, const d41f_tensor *q,
    const d41f_tensor *q_sf, const d41f_tensor *k, const d41f_tensor *k_sf,
    const d41f_tensor *weights, const d41f_tensor *output, void *stream) {
    try {
        const auto &state = *static_cast<const NativePrefillCandidates *>(candidate_state);
        const int n = q->shape[0];
        if (k->shape[0] != state.kv_rows || state.lens.numel() != n ||
            output->shape[0] != n || output->shape[1] != 512)
            return D41F_ERR_SHAPE;
        const auto device = c10::cuda::current_device();
        const auto cuda_stream = static_cast<cudaStream_t>(stream);
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(cuda_stream, device));
        const auto query = std::make_tuple(wrap(q, deep_gemm::kPackedFP4),
                                            std::optional<torch::Tensor>(wrap(q_sf, at::kInt)));
        const auto kv = std::make_tuple(wrap(k, deep_gemm::kPackedFP4), wrap(k_sf, at::kInt));
        const auto logits = deep_gemm::attention::fp8_fp4_sparse_mqa_logits(
            query, kv, wrap(weights, at::kBFloat16), state.schedule,
            prefill_candidate_blocks, prefill_candidate_block_size, true);
        native_index_topk(logits, state.lens, wrap(output, at::kInt), cuda_stream);
        const auto restore = load_native_index_transform(restore_folder, device, "CANDIDATE-RESTORE", 0);
        auto launch = native_index_transform_launch(1, stream);
        launch.grid_dim = dim3(1, n);
        launch.num_smem_bytes = prefill_candidate_blocks * sizeof(int);
        restore->launch(launch, state.blocks.data_ptr(), output->data, state.starts.data_ptr(),
                        prefill_candidate_blocks, static_cast<int>(output->stride[0]), n);
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("native prefill sparse select: ") + error.what());
        return D41F_ERR_BACKEND;
    }
}

namespace {
using PagedIndexInputs = std::tuple<int, cudaStream_t, const void *, const void *, const void *,
                                    int64_t, int32_t, int>;
using PagedSparseKey = std::tuple<const void *, int64_t, int32_t, at::ScalarType>;

struct PagedIndexSchedules {
    PagedIndexInputs inputs;
    torch::Tensor dense;
    torch::Tensor sparse;
    std::optional<PagedSparseKey> sparse_key;
    torch::Tensor candidate_blocks;
    torch::Tensor candidate_lens;
};

struct OriginalDecodeCandidates {
    const char *block_folder;
    const char *lens_folder;
    const char *restore_folder;
    d41f_tensor *conversion_lengths;
    uint8_t source;
    uint8_t compact_generated;
};
}  // namespace

extern "C" void d41f_r10_paged_index_schedules_drop(void *owner) {
    delete static_cast<PagedIndexSchedules *>(owner);
}

// The cache is the TileLang writer's packed page allocation. DeepGEMM derives
// the separate K and scale planes from the fused descriptor. A schedule owner
// belongs to one ratio, one forward, and the current stream.
static int32_t paged_index_select(
    const d41f_tensor *q, const d41f_tensor *q_sf, const d41f_tensor *weights,
    const d41f_tensor *pages, const d41f_tensor *block_table, const d41f_tensor *query_index,
    const d41f_tensor *length, const d41f_tensor *candidates, int32_t page_rows,
    int32_t max_context_len, int32_t candidate_block_size, const d41f_tensor *output,
    void **schedule_owner, uint8_t *schedule_reused, OriginalDecodeCandidates *original, void *stream) {
    if (original && (candidates || !schedule_owner || !original->block_folder
        || !original->lens_folder || !original->restore_folder || !original->conversion_lengths
        || original->source > 1 || page_rows != 128 || !candidate_context_admitted(max_context_len)
        || candidate_block_size != prefill_candidate_block_size))
        return D41F_ERR_INVALID;
    try {
        const auto device = c10::cuda::current_device();
        const auto cuda_stream = static_cast<cudaStream_t>(stream);
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(cuda_stream, device));
        const auto options = torch::TensorOptions().device(torch::kCUDA);
        const auto batch = q->shape[0];
        if (batch <= 0 || batch > 192 || output->shape[0] != batch || output->shape[1] != 512)
            return D41F_ERR_SHAPE;
        const auto q_fp4 = wrap(q, deep_gemm::kPackedFP4).view({batch, 1, 32, 64});
        const auto q_scale = wrap(q_sf, at::kInt).view({batch, 1, 32});
        const auto w = wrap(weights, at::kBFloat16);
        const auto lens = wrap(length, at::kInt).view({batch, 1});
        const auto table = wrap(block_table, at::kInt);
        const auto indices = wrap(query_index, at::kInt);
        const auto kv = torch::from_blob(pages->data, {pages->shape[0], page_rows, 1, 68},
                                         {pages->stride[0], 68, 68, 1}, options.dtype(at::kByte));

        using namespace deep_gemm::attention;
        const auto query = std::make_tuple(q_fp4, std::optional<torch::Tensor>(q_scale));
        PagedIndexSchedules *schedules = nullptr;
        const int num_sms = (schedule_owner || candidates == nullptr) ? deep_gemm::runtime->get_num_sms() : 0;
        if (schedule_owner) {
            const PagedIndexInputs inputs{device, cuda_stream, length->data, query_index->data,
                                         block_table->data, batch, page_rows, num_sms};
            schedules = static_cast<PagedIndexSchedules *>(*schedule_owner);
            if (!schedules) {
                auto owner = std::make_unique<PagedIndexSchedules>();
                owner->inputs = inputs;
                schedules = owner.release();
                *schedule_owner = schedules;
            } else if (schedules->inputs != inputs) {
                throw std::invalid_argument("paged index schedule inputs changed inside one forward");
            }
        }

        torch::Tensor blocks;
        torch::Tensor topk_lengths = lens;
        const bool original_source = original && original->source;
        if (original_source) {
            if (schedules->candidate_blocks.defined())
                throw std::invalid_argument("duplicate original decode candidate source");
            // The original per-forward state is reset at the source layer.
            schedules->candidate_blocks = at::full({batch, prefill_candidate_blocks}, -1, lens.options());
        } else if (original) {
            blocks = schedules->candidate_blocks;
            if (!blocks.defined())
                throw std::invalid_argument("missing original decode candidate source");
            original->compact_generated = !schedules->candidate_lens.defined();
            if (original->compact_generated)
                schedules->candidate_lens = compact_candidate_lengths(
                    blocks, lens, original->lens_folder, device, cuda_stream);
            topk_lengths = schedules->candidate_lens;
        } else if (candidates) {
            blocks = wrap(candidates, at::kInt);
        }

        bool reused = false;
        const auto logits = [&] {
            if (!blocks.defined()) {
                reused = schedules && schedules->dense.defined();
                const auto schedule = reused ? schedules->dense :
                    get_paged_mqa_logits_metadata(lens, page_rows, num_sms, indices);
                if (schedules && !reused)
                    schedules->dense = schedule;
                return fp8_fp4_paged_mqa_logits(query, kv, w, lens, table, schedule,
                                                max_context_len, indices);
            }
            const PagedSparseKey key{blocks.data_ptr(), blocks.size(1), candidate_block_size,
                                     q_fp4.scalar_type()};
            if (schedules && schedules->sparse_key && *schedules->sparse_key != key)
                throw std::invalid_argument("paged index sparse candidates changed inside one forward");
            reused = schedules && schedules->sparse.defined();
            const auto schedule = reused ? schedules->sparse :
                get_paged_sparse_mqa_logits_metadata(lens, table, indices, page_rows, blocks,
                                                      deep_gemm::kPackedFP4, candidate_block_size);
            if (schedules && !reused) {
                schedules->sparse = schedule;
                schedules->sparse_key = key;
            }
            return fp8_fp4_paged_sparse_mqa_logits(query, kv, w, schedule,
                                                   blocks.size(1), candidate_block_size);
        }();
        if (original_source) {
            select_candidate_blocks(logits, lens, schedules->candidate_blocks,
                                    original->block_folder, device, cuda_stream);
            original->compact_generated = 0;
        }
        native_index_topk(logits, topk_lengths, wrap(output, at::kInt), cuda_stream);
        if (original && !original_source) {
            // Decode restores logical positions with the original no-offset
            // specialization, then the caller converts them to cache slots.
            const auto restore = load_native_index_transform(
                original->restore_folder, device, "DECODE-CANDIDATE-RESTORE", 0,
                "_restore_candidate_indices_inplace_kernel");
            auto launch = native_index_transform_launch(1, stream);
            launch.grid_dim = dim3(1, batch);
            launch.num_smem_bytes = prefill_candidate_blocks * sizeof(int);
            restore->launch(launch, blocks.data_ptr(), output->data,
                            static_cast<int>(blocks.stride(0)), static_cast<int>(output->stride[0]),
                            static_cast<int>(batch));
        }
        if (original)
            *original->conversion_lengths = d41f_tensor{topk_lengths.data_ptr(), {batch}, {1}, 1, D41F_DTYPE_I32};
        if (schedule_reused)
            *schedule_reused = static_cast<uint8_t>(reused);
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("native paged index select: ") + error.what());
        return D41F_ERR_BACKEND;
    }
}

extern "C" int32_t d41f_r10_paged_index_select_original_candidates(
    const d41f_tensor *q, const d41f_tensor *q_sf, const d41f_tensor *weights,
    const d41f_tensor *pages, const d41f_tensor *block_table, const d41f_tensor *query_index,
    const d41f_tensor *length, int32_t page_rows, int32_t max_context_len,
    int32_t candidate_block_size, const d41f_tensor *output, void **schedule_owner,
    uint8_t *schedule_reused, OriginalDecodeCandidates *original, void *stream) {
    if (!original)
        return D41F_ERR_INVALID;
    return paged_index_select(q, q_sf, weights, pages, block_table, query_index,
        length, nullptr, page_rows, max_context_len, candidate_block_size, output,
        schedule_owner, schedule_reused, original, stream);
}

extern "C" int32_t d41f_r10_paged_index_select_cached(
    const d41f_tensor *q, const d41f_tensor *q_sf, const d41f_tensor *weights,
    const d41f_tensor *pages, const d41f_tensor *block_table, const d41f_tensor *query_index,
    const d41f_tensor *length, const d41f_tensor *candidates, int32_t page_rows,
    int32_t max_context_len, int32_t candidate_block_size, const d41f_tensor *output,
    void **schedule_owner, uint8_t *schedule_reused, void *stream) {
    return paged_index_select(q, q_sf, weights, pages, block_table, query_index,
        length, candidates, page_rows, max_context_len, candidate_block_size, output,
        schedule_owner, schedule_reused, nullptr, stream);
}

extern "C" int32_t d41f_r10_paged_index_select(
    const d41f_tensor *q, const d41f_tensor *q_sf, const d41f_tensor *weights,
    const d41f_tensor *pages, const d41f_tensor *block_table, const d41f_tensor *query_index,
    const d41f_tensor *length, const d41f_tensor *candidates, int32_t page_rows,
    int32_t max_context_len, int32_t candidate_block_size, const d41f_tensor *output,
    void *stream) {
    return d41f_r10_paged_index_select_cached(q, q_sf, weights, pages, block_table, query_index,
        length, candidates, page_rows, max_context_len, candidate_block_size, output,
        nullptr, nullptr, stream);
}
#endif
