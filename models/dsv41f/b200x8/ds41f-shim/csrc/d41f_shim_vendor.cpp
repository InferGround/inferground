// d41f_shim_vendor.cpp - real DeepGEMM backed entry points.
//
// Compiled only when DS41F_WITH_VENDOR=1 (the mock shim is used otherwise).
// Ownership of every pointer stays on the Rust side: from_blob wraps without a
// deleter, so nothing here frees caller memory.
//
// No exceptions cross the ABI: DeepGEMM reports errors by throwing, so every
// vendor call sits inside a try/catch whose message lands in d41f_last_error.

#include "d41f_abi.h"
#include "d41f_internal.h"
#include "d41f_graph_probe.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/torch.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "apis/gemm.hpp"
#include "apis/mega_mhc.hpp"
#include "runtime/jit.hpp"

namespace {

// There is exactly one error buffer, and it lives in d41f_shim.cpp where
// `d41f_last_error` reads it. This translation unit used to keep its own, which meant
// that any failure raised on a vendor path - including `d41f_backend_init` refusing to
// start - was stored in a buffer no caller could ever see, and the message came out
// empty. The setter and the storage are declared in d41f_shim.h for both to share.
std::atomic<bool> g_backend_ready{false};
std::atomic<bool> g_original_dg_profile{false};

void set_error(const char *message) {
    d41f_internal_set_error(message);
}

void set_error(const std::string &message) {
    set_error(message.c_str());
}

std::string non_empty(const char *value) {
    return (value != nullptr && value[0] != '\0') ? std::string(value) : std::string();
}

/* Explicit config field first, then the named environment variable. */
std::string resolve_path(const char *explicit_value, const char *env_name) {
    std::string resolved = non_empty(explicit_value);
    if (!resolved.empty()) {
        return resolved;
    }
    return non_empty(std::getenv(env_name));
}

bool is_directory(const std::string &path) {
    std::error_code error;
    return !path.empty() && std::filesystem::is_directory(path, error);
}

torch::Tensor wrap_typed(const d41f_tensor *tensor, at::ScalarType scalar_type) {
    std::vector<int64_t> sizes(tensor->shape, tensor->shape + tensor->ndim);
    std::vector<int64_t> strides(tensor->stride, tensor->stride + tensor->ndim);
    return torch::from_blob(tensor->data, sizes, strides,
                            torch::TensorOptions().dtype(scalar_type).device(torch::kCUDA));
}

struct NativeHeadLaunch {
    int load_m, load_n, store_m, store_n;
    int smem_bytes;
};

/* The instance launches with the configuration of the exemplar M it was loaded
 * for; M itself is a runtime argument (the TMA descriptors take the actual rows), so the
 * Rust admission decides which instance serves which M. */
struct NativeHead {
    std::shared_ptr<deep_jit::cuda::Kernel> kernel;
    CUcontext context;
    int smem_bytes;
    NativeHeadLaunch launch;
};

std::optional<NativeHeadLaunch> native_head_launch_config(int64_t m) {
    switch (m) {
        // One persistent instance, M a runtime argument; a packed tail dispatch
        // samples up to 8 completed prompts.
        case 1: case 2: case 3: case 4: case 5: case 6: case 7: case 8:
        case 9: case 10: case 11: case 12: case 13: case 14: case 15: case 16:
            return NativeHeadLaunch{8, 128, 16, 128, 226108};
        case 24: case 32:
            return NativeHeadLaunch{16, 128, 16, 128, 219964};
        // DeepInfer's BLOCK_M 192 instance (BN 128, BK 64, 7 stages, multicast 2 on A,
        // swap_ab). DeepGEMM sm100 get_storage_config / get_pipeline_config: load 192/2 x 128,
        // store 16 x 128, smem 16*128*4*2 + 824 + 4 + 7 * (96*64*2 + 128*64*2) = 217916.
        case 48: case 96: case 144:  // DSpark verify buckets on the BLOCK_M 192 instance
        case 192:
            return NativeHeadLaunch{96, 128, 16, 128, 217916};
        // DeepInfer's BLOCK_M 160 draft head (BN 128, BK 64, 8 stages,
        // multicast 2 on A). get_storage_config / get_pipeline_config: load 160/2 x 128,
        // store 16 x 128, smem 16*128*4*2 + 824 + 4 + 8 * (80*64*2 + 128*64*2) = 230204.
        case 160:
            return NativeHeadLaunch{80, 128, 16, 128, 230204};
        case 256: case 512: case 1024:
            return NativeHeadLaunch{128, 128, 128, 256, 230204};
        default:
            return std::nullopt;
    }
}

bool native_head_matrix(const d41f_tensor *tensor, int64_t rows, int64_t cols, int32_t dtype) {
    return tensor != nullptr && tensor->data != nullptr
        && reinterpret_cast<uintptr_t>(tensor->data) % 16 == 0
        && tensor->ndim == 2 && tensor->dtype == dtype
        && tensor->shape[0] == rows && tensor->shape[1] == cols
        && tensor->stride[0] == cols && tensor->stride[1] == 1;
}

}  // namespace

extern "C" int32_t d41f_backend_init(const d41f_backend_config *config) {
    const char *profile = std::getenv("DS41F_R10_ORIGINAL_DG_PROFILE");
    if (profile != nullptr && std::strcmp(profile, "0") != 0 && std::strcmp(profile, "1") != 0) {
        set_error("DS41F_R10_ORIGINAL_DG_PROFILE must be 0 or 1");
        return D41F_ERR_INVALID;
    }
    const bool original_profile = profile != nullptr && std::strcmp(profile, "1") == 0;
    if (g_backend_ready.load(std::memory_order_acquire)) {
        if (g_original_dg_profile.load(std::memory_order_acquire) != original_profile) {
            set_error("DeepGEMM profile cannot change after backend initialization");
            return D41F_ERR_INVALID;
        }
        return D41F_OK;
    }

    d41f_backend_config empty_config{};
    const d41f_backend_config *cfg = (config != nullptr) ? config : &empty_config;

    const std::string deep_gemm_root = resolve_path(cfg->deep_gemm_root, "DS41F_DEEPGEMM_ROOT");
    const std::string cutlass_include = resolve_path(cfg->cutlass_include, "DS41F_CUTLASS_DIR");
    const std::string cuda_home = resolve_path(cfg->cuda_home, "DS41F_CUDA_HOME");
    std::string cache_dir = resolve_path(cfg->cache_dir, "DS41F_JIT_CACHE_DIR");

    if (deep_gemm_root.empty()) {
        set_error("backend init: deep_gemm_root is unset (pass it or set DS41F_DEEPGEMM_ROOT)");
        return D41F_ERR_INVALID;
    }
    if (!is_directory(deep_gemm_root + "/include")) {
        set_error("backend init: " + deep_gemm_root + "/include is not a directory");
        return D41F_ERR_INVALID;
    }
    if (!is_directory(cutlass_include)) {
        set_error("backend init: cutlass_include is unset or not a directory");
        return D41F_ERR_INVALID;
    }
    if (!is_directory(cuda_home + "/bin")) {
        set_error("backend init: cuda_home is unset or not a toolkit root");
        return D41F_ERR_INVALID;
    }
    if (cache_dir.empty()) {
        const char *home = std::getenv("HOME");
        cache_dir = std::string((home != nullptr) ? home : "/tmp") + "/.ds41f-jit-cache";
    }
    std::error_code fs_error;
    std::filesystem::create_directories(cache_dir, fs_error);
    if (fs_error) {
        set_error("backend init: cannot create the JIT cache dir " + cache_dir + ": " + fs_error.message());
        return D41F_ERR_BACKEND;
    }

    // DeepJIT reads both of these from the process environment during
    // construction, so they must be in place before the Runtime is built.
    // A value the caller already exported wins.
    if (std::getenv("DG_JIT_CACHE_DIR") == nullptr) {
        ::setenv("DG_JIT_CACHE_DIR", cache_dir.c_str(), 1);
    }
    if (std::getenv("CUDA_HOME") == nullptr) {
        ::setenv("CUDA_HOME", cuda_home.c_str(), 1);
    }

    // Upstream builds this signature from the CUTLASS version so that a CUTLASS
    // bump invalidates the kernel cache; keep that property.
    const std::string signature = "cutlass-" + std::to_string(CUTLASS_VERSION);

    try {
        std::vector<std::filesystem::path> include_dirs = {
            std::filesystem::path(deep_gemm_root) / "include",
            std::filesystem::path(cutlass_include),
            std::filesystem::path(cuda_home) / "include",
            std::filesystem::path(cuda_home) / "include" / "cccl",
        };
        auto jit_config = deep_jit::Config(std::filesystem::absolute(deep_gemm_root), "DG", signature,
                                          include_dirs, {"deep_gemm/"});
        deep_gemm::jit = deep_jit::LazyInit<deep_jit::Runtime<deep_jit::CUDA>>([jit_config] {
            auto runtime = std::make_shared<deep_jit::Runtime<deep_jit::CUDA>>(jit_config);
            runtime->default_compiler_options.nvcc_flags->emplace_back(
                "--diag-suppress=39,161,174,177,186,940");
            runtime->default_compiler_options.nvcc_flags->emplace_back(
                "--compiler-options=-Wno-deprecated-declarations,-Wno-abi");
            return runtime;
        });
    } catch (const std::exception &error) {
        set_error(std::string("backend init: the JIT runtime rejected its config: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error("backend init: the JIT runtime threw a non-standard exception");
        return D41F_ERR_BACKEND;
    }

    if (cfg->deterministic_algorithms != 0) {
        // Skips the cuBLASLt shortcut inside bf16_gemm_nt, so the DeepGEMM
        // kernels are the ones under test (and split-K stays off).
        deep_gemm::heuristics_runtime->use_deterministic_algorithms(true);
    }

    if (original_profile) {
        try {
            // DeepInfer runtime_config.py and MLP construction set these once,
            // before creating forward factories or capturing their launches.
            const int alignment =
                deep_gemm::HeuristicsRuntime::get_theoretical_mk_alignment_for_contiguous_layout(std::nullopt);
            if (alignment != 256 || deep_gemm::jit->device.get_arch_major() != 10) {
                set_error("Original DeepInfer profile requires Blackwell MK alignment 256");
                return D41F_ERR_BACKEND;
            }
            deep_gemm::heuristics_runtime->set_mk_alignment_for_contiguous_layout(alignment);
            deep_gemm::jit->default_launch_options.enable_pdl = true;
        } catch (const std::exception &error) {
            set_error(std::string("Original DeepInfer runtime profile: ") + error.what());
            return D41F_ERR_BACKEND;
        } catch (...) {
            set_error("Original DeepInfer runtime profile: non-standard exception");
            return D41F_ERR_BACKEND;
        }
    }
    g_original_dg_profile.store(original_profile, std::memory_order_release);
    g_backend_ready.store(true, std::memory_order_release);
    return D41F_OK;
}

extern "C" uint32_t d41f_original_dg_profile_active(void) {
    if (!g_backend_ready.load(std::memory_order_acquire)
        || !g_original_dg_profile.load(std::memory_order_acquire)) {
        return 0;
    }
    try {
        return deep_gemm::heuristics_runtime->get_mk_alignment_for_contiguous_layout() == 256
            && deep_gemm::jit->default_launch_options.enable_pdl.value_or(false);
    } catch (...) {
        return 0;
    }
}

extern "C" uint32_t d41f_backend_ready(void) {
    return g_backend_ready.load(std::memory_order_acquire) ? 1u : 0u;
}

// Serving cold start: every committed DeepGEMM instance under the cache roots goes
// into the runtime's memory cache before the first launch. A cubin the runtime loads mid-run
// (cuLibraryLoadFromFile + cuKernelGetFunction) waits for the work queued on the device, and
// under DP8 lockstep the whole group waits with it (a serving diagnostic run: 10 loads over 200 ms,
// the longest 5.7 s). Uses DeepJIT's own structures only: an entry is `<root>/cache/<tag>.<key>`
// with the `.committed` marker (`DiskCache::entry`), the memory cache is keyed by `<key>`
// (`Runtime::compile`), and the first root holding a key wins, as the disk lookup picks it.
extern "C" int32_t d41f_dg_jit_preload(uint64_t *loaded, uint64_t *present, uint64_t *failed) {
    if (loaded == nullptr || present == nullptr || failed == nullptr) {
        set_error("JIT preload needs its three counters");
        return D41F_ERR_INVALID;
    }
    *loaded = *present = *failed = 0;
    if (!g_backend_ready.load(std::memory_order_acquire)) {
        set_error("JIT preload runs after d41f_backend_init");
        return D41F_ERR_INVALID;
    }
    try {
        auto &cache = deep_gemm::jit->mem_cache.cache;
        bool reason_kept = false;
        for (const auto &root : deep_gemm::jit->disk_cache.paths) {
            std::error_code error;
            const auto dir = root / "cache";
            if (!std::filesystem::is_directory(dir, error)) {
                continue;
            }
            std::vector<std::filesystem::path> entries;
            for (const auto &entry : std::filesystem::directory_iterator(dir, error)) {
                entries.push_back(entry.path());
            }
            std::sort(entries.begin(), entries.end());
            for (const auto &entry : entries) {
                const auto name = entry.filename().string();
                const auto dot = name.rfind('.');
                if (dot == std::string::npos || dot + 1 == name.size()
                    || !std::filesystem::exists(entry / deep_jit::kCommitFileName, error)
                    || !std::filesystem::is_regular_file(entry / "kernel.cubin", error)) {
                    continue;
                }
                const auto key = name.substr(dot + 1);
                if (cache.contains(key)) {
                    *present += 1;
                    continue;
                }
                try {
                    cache.emplace(key, deep_jit::CUDA::load(entry, deep_gemm::jit->env));
                    *loaded += 1;
                } catch (const std::exception &load_error) {
                    *failed += 1;
                    if (!reason_kept) {
                        set_error(std::string("JIT preload skipped ") + name + ": " + load_error.what());
                        reason_kept = true;
                    }
                } catch (...) {
                    *failed += 1;
                    if (!reason_kept) {
                        set_error(std::string("JIT preload skipped ") + name + ": non-standard exception");
                        reason_kept = true;
                    }
                }
            }
        }
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("JIT preload: ") + error.what());
    } catch (...) {
        set_error("JIT preload: non-standard exception");
    }
    return D41F_ERR_BACKEND;
}

namespace {

// `dynamic_m`: compile N and K only (`"nk"`), so one kernel serves every row count. The default
// profile otherwise compiles M too (`"mn"`), one kernel per distinct M.
int32_t gemm_nt_bf16_dims(const d41f_tensor *a, const d41f_tensor *b, d41f_tensor *d,
                          void *stream, bool dynamic_m) {
    if (a == nullptr || b == nullptr || d == nullptr) {
        return D41F_ERR_INVALID;
    }
    if (a->dtype != 1 || b->dtype != 1 || (d->dtype != 1 && d->dtype != 0)) {
        return D41F_ERR_UNSUPPORTED;
    }
    if (a->ndim != 2 || b->ndim != 2 || d->ndim != 2) {
        return D41F_ERR_SHAPE;
    }
    if (a->shape[1] != b->shape[1] || d->shape[0] != a->shape[0] || d->shape[1] != b->shape[0]) {
        return D41F_ERR_SHAPE;
    }
    if (!g_backend_ready.load(std::memory_order_acquire)) {
        set_error("bf16 gemm: backend is not initialised (call d41f_backend_init first)");
        return D41F_ERR_BACKEND;
    }

    try {
        auto ta = wrap_typed(a, torch::kBFloat16);
        auto tb = wrap_typed(b, torch::kBFloat16);
        auto td = wrap_typed(d, d->dtype == 0 ? torch::kFloat : torch::kBFloat16);

        // Pin the caller's stream instead of trusting torch's current stream.
        auto guard_stream =
            at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), ta.get_device());
        c10::cuda::CUDAStreamGuard guard(guard_stream);

        const char *compiled_dims =
            dynamic_m || g_original_dg_profile.load(std::memory_order_acquire) ? "nk" : "mn";
        deep_gemm::gemm::bf16_gemm_nt(ta, tb, td, std::nullopt, compiled_dims, std::nullopt, nullptr);
    } catch (const std::exception &error) {
        set_error(std::string("bf16 gemm: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error("bf16 gemm: non-standard exception from the vendor backend");
        return D41F_ERR_BACKEND;
    }
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_gemm_nt_bf16(const d41f_tensor *a, const d41f_tensor *b, d41f_tensor *d,
                                     void *stream) {
    return gemm_nt_bf16_dims(a, b, d, stream, false);
}

extern "C" int32_t d41f_gemm_nt_bf16_dynamic_m(const d41f_tensor *a, const d41f_tensor *b,
                                               d41f_tensor *d, void *stream) {
    return gemm_nt_bf16_dims(a, b, d, stream, true);
}

namespace {

static_assert(static_cast<uint32_t>(D41F_MEGA_MHC_BLOCK_K) == deep_gemm::layout::mega_mhc::BLOCK_K,
              "d41f_abi.h's mega mHC K block must match the vendored layout");
static_assert(static_cast<uint32_t>(D41F_MEGA_MHC_MAX_SPLITS) == deep_gemm::layout::mega_mhc::kNumMaxSplits,
              "d41f_abi.h's mega mHC split bound must match the vendored layout");

// The host half of deep_gemm::mega_mhc::mega_mhc (apis/mega_mhc.hpp) with the caller's split count in place of
// get_num_splits(). The bridge has already validated every shape, dtype, stride and overlap
// (d41f_mega_ffn::validate), and this boundary always passes the shifted state and both normalized outputs, so the
// vendored path would take the same branches: no BF16 scratch tail, and the routed SF as the primary SF when present.
// Scratch is sized for the chosen count; the per-stream split barriers are the vendored ones.
void mega_mhc_fixed_splits(const std::vector<torch::Tensor>& in, const std::vector<torch::Tensor>& out,
                           float hc_norm_eps, float rmsnorm_eps,
                           const std::optional<torch::Tensor>& gemm_sf,
                           const std::optional<torch::Tensor>& routed_sf,
                           const std::optional<torch::Tensor>& shared_sf,
                           int32_t block_m, int32_t num_splits) {
    namespace mhc_layout = deep_gemm::layout::mega_mhc;
    const auto num_tokens = static_cast<int>(in[0].size(0));
    const auto hidden = static_cast<int>(in[0].size(1));
    // The vendored function's own preconditions on these values (its DG_HOST_ASSERTs).
    const auto require = [](bool condition, const char* what) {
        if (!condition) throw std::runtime_error(std::string("fixed splits: ") + what);
    };
    require(deep_gemm::jit->device.get_arch_major() == 10, "requires SM100");
    require(num_tokens > 0 and num_tokens <= static_cast<int>(mhc_layout::kNumMaxTokens), "token count out of range");
    require(hidden > 0 and hidden % static_cast<int>(mhc_layout::kDefaultNumSplits * mhc_layout::BLOCK_K) == 0,
            "hidden is not a multiple of the default split width");
    require(num_splits >= 1 and num_splits <= static_cast<int>(mhc_layout::kNumMaxSplits) and
            num_splits <= hidden / static_cast<int>(mhc_layout::BLOCK_K), "split count out of range");
    const auto num_sms = deep_gemm::runtime->get_num_sms();
    const auto num_m_blocks = mhc_layout::Workspace<>::get_num_m_blocks(static_cast<uint32_t>(num_tokens));
    const auto num_scratch_bytes = mhc_layout::Workspace<>::get_num_scratch_bytes(
        num_m_blocks, static_cast<uint32_t>(num_splits));
    const auto scratch = torch::empty({static_cast<int64_t>(num_scratch_bytes)}, in[0].options().dtype(torch::kByte));
    const auto& split_barriers = deep_gemm::mega_mhc::get_split_barriers(in[0].options());
    const auto& primary_sf = routed_sf.has_value() ? routed_sf : gemm_sf;
    deep_gemm::sm100_mega_mhc(
        in[0], in[1], in[3], in[4], std::optional<torch::Tensor>(in[2]),
        in[5], in[6], in[7],
        hc_norm_eps, 1e-6f, 2.0f, 1e-6f, 20,
        in[8], rmsnorm_eps,
        out[0], std::optional<torch::Tensor>(out[1]), out[2], out[3],
        out[4], true, scratch, split_barriers,
        std::optional<torch::Tensor>(out[5]), primary_sf, shared_sf,
        block_m, 1.0f, num_tokens, hidden, num_splits, num_sms);
}

// num_splits 0: DeepGEMM's own per-call choice (deep_gemm::mega_mhc::mega_mhc, unchanged); otherwise that fixed count.
int32_t mega_mhc_bridge(const d41f_tensor* const* inputs, int32_t num_inputs,
                        d41f_tensor* const* outputs, int32_t num_outputs,
                        float hc_norm_eps, float rmsnorm_eps, int32_t block_m,
                        int32_t num_splits, void* stream) {
    const auto valid = d41f_mega_mhc_bridge_validate(inputs, num_inputs, outputs, num_outputs,
                                                hc_norm_eps, rmsnorm_eps, block_m);
    if (valid != D41F_OK) {
        set_error("mega mhc bridge: invalid shape, dtype, stride, scalar or overlapping output");
        return valid;
    }
    if (num_splits != 0) {
        const auto splits = d41f_mega_mhc_splits_validate(num_splits, static_cast<int32_t>(inputs[0]->shape[1]));
        if (splits != D41F_OK) return splits;
    }
    if (!g_backend_ready.load(std::memory_order_acquire)) {
        set_error("mega mhc bridge: backend is not initialized");
        return D41F_ERR_BACKEND;
    }
    cudaStreamCaptureStatus capture_status;
    if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &capture_status) != cudaSuccess ||
        capture_status == cudaStreamCaptureStatusInvalidated) {
        set_error("mega mhc bridge: invalid CUDA capture state");
        return D41F_ERR_UNSUPPORTED;
    }
    const auto admitted = d41f_graph_probe_before_mhc(inputs, outputs, num_outputs, hc_norm_eps, rmsnorm_eps,
                                                    block_m, stream, capture_status == cudaStreamCaptureStatusActive);
    if (admitted != D41F_OK) return admitted;
    try {
        std::vector<torch::Tensor> in, out;
        for (int i = 0; i < 9; ++i)
            in.push_back(wrap_typed(inputs[i], inputs[i]->dtype == 1 ? torch::kBFloat16 : torch::kFloat));
        for (int i = 0; i < num_outputs; ++i) {
            const auto scalar = outputs[i]->dtype == 1 ? torch::kBFloat16 :
                                outputs[i]->dtype == 2 ? torch::kFloat8_e4m3fn :
                                outputs[i]->dtype == 5 ? torch::kInt : torch::kFloat;
            out.push_back(wrap_typed(outputs[i], scalar));
        }
        auto guard_stream = at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), in[0].get_device());
        c10::cuda::CUDAStreamGuard guard(guard_stream);
        // Preserve full backing storage before taking each SF's logical view.
        std::optional<torch::Tensor> gemm_sf, routed_sf, shared_sf;
        if (num_outputs == 8) {
            routed_sf = out[6];
            shared_sf = out[7].narrow(0, 0, in[0].size(0));
        } else {
            gemm_sf = out[6].narrow(0, 0, in[0].size(0));
        }
        if (num_splits == 0) {
            deep_gemm::mega_mhc::mega_mhc(
                in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7],
                4, hc_norm_eps, 1e-6f, 2.0f, 1e-6f, 20, in[8], rmsnorm_eps, 1.0f,
                out[0], out[1], out[2], out[3], out[4], out[5], gemm_sf,
                routed_sf, shared_sf, block_m);
        } else {
            mega_mhc_fixed_splits(in, out, hc_norm_eps, rmsnorm_eps, gemm_sf, routed_sf, shared_sf,
                                  block_m, num_splits);
        }
    } catch (const std::exception& error) {
        d41f_graph_probe_after_mhc(false);
        set_error(std::string("mega mhc bridge: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        d41f_graph_probe_after_mhc(false);
        set_error("mega mhc bridge: non-standard vendor exception");
        return D41F_ERR_BACKEND;
    }
    d41f_graph_probe_after_mhc(true);
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_mega_mhc_bridge(const d41f_tensor* const* inputs, int32_t num_inputs,
                                     d41f_tensor* const* outputs, int32_t num_outputs,
                                     float hc_norm_eps, float rmsnorm_eps, int32_t block_m,
                                     void* stream) {
    return mega_mhc_bridge(inputs, num_inputs, outputs, num_outputs, hc_norm_eps, rmsnorm_eps, block_m, 0, stream);
}

extern "C" int32_t d41f_mega_mhc_bridge_fixed_splits(const d41f_tensor* const* inputs, int32_t num_inputs,
                                                  d41f_tensor* const* outputs, int32_t num_outputs,
                                                  float hc_norm_eps, float rmsnorm_eps, int32_t block_m,
                                                  int32_t num_splits, void* stream) {
    if (num_splits == 0) {
        set_error("mega mhc bridge: a fixed split count must be at least 1");
        return D41F_ERR_INVALID;
    }
    return mega_mhc_bridge(inputs, num_inputs, outputs, num_outputs, hc_norm_eps, rmsnorm_eps, block_m,
                           num_splits, stream);
}

extern "C" int32_t d41f_native_head_load(const void *cubin, int32_t exemplar_rows, void **owner) {
    const auto launch = native_head_launch_config(exemplar_rows);
    if (cubin == nullptr || owner == nullptr || !launch) {
        return D41F_ERR_INVALID;
    }
    *owner = nullptr;
    try {
        CUcontext context = nullptr;
        DJ_CUDA_DRIVER_CHECK(cuCtxGetCurrent(&context));
        if (context == nullptr) {
            set_error("Pinned DeepInfer head requires a current CUDA context");
            return D41F_ERR_BACKEND;
        }
        CUdevice device;
        int sms = 0;
        DJ_CUDA_DRIVER_CHECK(cuCtxGetDevice(&device));
        DJ_CUDA_DRIVER_CHECK(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
        if (sms != 148) {
            set_error("Pinned DeepInfer head requires the 148-SM reference B200");
            return D41F_ERR_BACKEND;
        }
        CUlibrary library = nullptr;
        DJ_CUDA_DRIVER_CHECK(cuLibraryLoadData(&library, cubin, nullptr, nullptr, 0, nullptr, nullptr, 0));
        std::shared_ptr<deep_jit::cuda::Kernel> kernel;
        try {
            unsigned int count = 0;
            DJ_CUDA_DRIVER_CHECK(cuLibraryGetKernelCount(&count, library));
            if (count != 1) {
                set_error("Pinned DeepInfer head cubin must contain exactly one kernel");
                cuLibraryUnload(library);
                return D41F_ERR_INVALID;
            }
            CUkernel exported;
            CUfunction function;
            DJ_CUDA_DRIVER_CHECK(cuLibraryEnumerateKernels(&exported, 1, library));
            DJ_CUDA_DRIVER_CHECK(cuKernelGetFunction(&function, exported));
            DJ_CUDA_DRIVER_CHECK(cuFuncLoad(function));
            DJ_CUDA_DRIVER_CHECK(cuFuncSetAttribute(
                function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, launch->smem_bytes));
            kernel = std::make_shared<deep_jit::cuda::Kernel>(library, function);
        } catch (...) {
            cuLibraryUnload(library);
            throw;
        }
        *owner = new NativeHead{std::move(kernel), context, launch->smem_bytes, *launch};
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("Pinned DeepInfer head load: ") + error.what());
    } catch (...) {
        set_error("Pinned DeepInfer head load: non-standard exception");
    }
    return D41F_ERR_BACKEND;
}


// Calls the original factory so each admitted M uses its original shape-specific
// layout (including swap-AB at M128). No alternate device implementation.
extern "C" int32_t d41f_original_current_hidden_projection(
    const d41f_tensor *a, const d41f_tensor *b, d41f_tensor *d, void *stream) {
    if (a == nullptr || d41f_original_dg_profile_active() != 1) {
        set_error("Original current-hidden projection requires the original DeepGEMM profile");
        return D41F_ERR_INVALID;
    }
    const int64_t m = a->shape[0];
    const char *expected_key = nullptr;
    switch (m) {
        case 1: case 8: case 16: case 32: expected_key = "3d585dd02590b7f815a3ba8e7a474928"; break;
        case 128: expected_key = "a4810e283d01779db7cb9232ac3a3f5c"; break;
        case 512: expected_key = "68a927b4f56df02e5dcfb84a19492607"; break;
        case 1024: expected_key = "8c3374387e52eedc3c6b82e496966a54"; break;
        default: break;
    }
    if (expected_key == nullptr || !native_head_matrix(a, m, 5120, D41F_DTYPE_BF16)
        || !native_head_matrix(b, 1056, 5120, D41F_DTYPE_BF16)
        || !native_head_matrix(d, m, 1056, D41F_DTYPE_F32)) {
        set_error("Original current-hidden projection requires an admitted M and dense N1056 K5120");
        return D41F_ERR_SHAPE;
    }
    const auto result = d41f_gemm_nt_bf16(a, b, d, stream);
    if (result != D41F_OK) {
        return result;
    }
    try {
        if (!deep_gemm::jit->mem_cache.cache.contains(expected_key)) {
            set_error("Original current-hidden projection did not load the pinned shape-specific cache key");
            return D41F_ERR_BACKEND;
        }
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("Original current-hidden projection cache proof: ") + error.what());
    } catch (...) {
        set_error("Original current-hidden projection cache proof: non-standard exception");
    }
    return D41F_ERR_BACKEND;
}

extern "C" int32_t d41f_native_prefill_projection_load(const void *cubin, void **owner) {
    if (cubin == nullptr || owner == nullptr) {
        return D41F_ERR_INVALID;
    }
    *owner = nullptr;
    try {
        CUcontext context = nullptr;
        DJ_CUDA_DRIVER_CHECK(cuCtxGetCurrent(&context));
        if (context == nullptr) {
            set_error("Pinned DeepInfer merged prefill projection requires a current CUDA context");
            return D41F_ERR_BACKEND;
        }
        CUdevice device;
        int sms = 0;
        DJ_CUDA_DRIVER_CHECK(cuCtxGetDevice(&device));
        DJ_CUDA_DRIVER_CHECK(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
        if (sms != 148) {
            set_error("Pinned DeepInfer merged prefill projection requires the 148-SM reference B200");
            return D41F_ERR_BACKEND;
        }
        CUlibrary library = nullptr;
        DJ_CUDA_DRIVER_CHECK(cuLibraryLoadData(&library, cubin, nullptr, nullptr, 0, nullptr, nullptr, 0));
        std::shared_ptr<deep_jit::cuda::Kernel> kernel;
        try {
            unsigned int count = 0;
            DJ_CUDA_DRIVER_CHECK(cuLibraryGetKernelCount(&count, library));
            if (count != 1) {
                set_error("Pinned DeepInfer merged prefill projection cubin must contain exactly one kernel");
                cuLibraryUnload(library);
                return D41F_ERR_INVALID;
            }
            CUkernel exported;
            CUfunction function;
            DJ_CUDA_DRIVER_CHECK(cuLibraryEnumerateKernels(&exported, 1, library));
            DJ_CUDA_DRIVER_CHECK(cuKernelGetFunction(&function, exported));
            DJ_CUDA_DRIVER_CHECK(cuFuncLoad(function));
            DJ_CUDA_DRIVER_CHECK(cuFuncSetAttribute(
                function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 217916));
            kernel = std::make_shared<deep_jit::cuda::Kernel>(library, function);
        } catch (...) {
            cuLibraryUnload(library);
            throw;
        }
        *owner = new NativeHead{std::move(kernel), context, 217916};
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("Pinned DeepInfer merged prefill projection load: ") + error.what());
    } catch (...) {
        set_error("Pinned DeepInfer merged prefill projection load: non-standard exception");
    }
    return D41F_ERR_BACKEND;
}


extern "C" int32_t d41f_native_prefill_projection_launch(
    const void *owner, const d41f_tensor *a, const d41f_tensor *b, d41f_tensor *d, void *stream) {
    constexpr int m = 1024, n = 1056, k = 5120, smem = 217916;
    if (owner == nullptr || stream == nullptr) {
        set_error("Pinned DeepInfer merged projection requires an owner and explicit stream");
        return D41F_ERR_INVALID;
    }
    const auto &projection = *static_cast<const NativeHead *>(owner);
    if (projection.smem_bytes != smem
        || !native_head_matrix(a, m, k, D41F_DTYPE_BF16)
        || !native_head_matrix(b, n, k, D41F_DTYPE_BF16)
        || !native_head_matrix(d, m, n, D41F_DTYPE_F32)) {
        set_error("Pinned DeepInfer merged projection requires dense M1024 N1056 K5120 BF16 to FP32");
        return D41F_ERR_SHAPE;
    }
    try {
        CUcontext context = nullptr;
        DJ_CUDA_DRIVER_CHECK(cuCtxGetCurrent(&context));
        if (context != projection.context) {
            set_error("Pinned DeepInfer merged projection belongs to a different CUDA context");
            return D41F_ERR_BACKEND;
        }
        auto ta = wrap_typed(a, torch::kBFloat16);
        auto tb = wrap_typed(b, torch::kBFloat16);
        auto td = wrap_typed(d, torch::kFloat);
        constexpr auto major = cute::UMMA::Major::K;
        // The committed reference specialization uses the original TMA builders.
        const auto map_a = deep_gemm::make_tma_a_desc(major, ta, m, k, 128, 64, k, 1, 128);
        const auto map_b = deep_gemm::make_tma_b_desc(major, tb, n, k, 32, 64, k, 1, 128);
        const auto map_d = deep_gemm::make_tma_cd_desc(td, m, n, 128, 64, n, 1, 128);
        const deep_gemm::EpilogueOperatorArgs epilogue{};
        const auto options = deep_jit::cuda::LaunchOptions::default_options(deep_jit::Env("DG"))
            .override_with({
                .stream = static_cast<CUstream>(stream),
                .num_smem_bytes = smem,
                .grid_dim = dim3(148, 1, 1),
                .block_dim = dim3(256, 1, 1),
                .cluster_dim = dim3(2, 1, 1),
                .enable_pdl = true,
            });
        projection.kernel->launch(options, static_cast<int *>(nullptr), uint32_t{m}, uint32_t{n},
                                  uint32_t{k}, epilogue, map_a, map_b, map_d);
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("Pinned DeepInfer merged projection launch: ") + error.what());
    } catch (...) {
        set_error("Pinned DeepInfer merged projection launch: non-standard exception");
    }
    return D41F_ERR_BACKEND;
}

extern "C" void d41f_native_prefill_projection_destroy(void *owner) {
    delete static_cast<NativeHead *>(owner);
}

extern "C" int32_t d41f_native_head_launch(const void *owner, const d41f_tensor *a,
                                            const d41f_tensor *b, d41f_tensor *d, void *stream) {
    constexpr int vocab = 129280, hidden = 5120;
    if (owner == nullptr || a == nullptr || stream == nullptr) {
        return D41F_ERR_INVALID;
    }
    const auto &head = *static_cast<const NativeHead *>(owner);
    const auto m = a->shape[0];
    const std::optional<NativeHeadLaunch> launch = head.launch;
    if (m <= 0 || !launch || launch->smem_bytes != head.smem_bytes
        || !native_head_matrix(a, m, hidden, D41F_DTYPE_BF16)
        || !native_head_matrix(b, vocab, hidden, D41F_DTYPE_BF16)
        || !native_head_matrix(d, m, vocab, D41F_DTYPE_F32)) {
        set_error("Pinned DeepInfer head requires a supported dense BF16 x BF16 to FP32 geometry");
        return D41F_ERR_SHAPE;
    }

    try {
        CUcontext context = nullptr;
        DJ_CUDA_DRIVER_CHECK(cuCtxGetCurrent(&context));
        if (context != head.context) {
            set_error("Pinned DeepInfer head is owned by a different CUDA context");
            return D41F_ERR_BACKEND;
        }
        auto ta = wrap_typed(a, torch::kBFloat16);
        auto tb = wrap_typed(b, torch::kBFloat16);
        auto td = wrap_typed(d, torch::kFloat);
        constexpr auto major = cute::UMMA::Major::K;
        constexpr int block_k = 64, swizzle = 128;
        const auto map_a = deep_gemm::make_tma_a_desc(
            major, ta, m, hidden, launch->load_m, block_k, hidden, 1, swizzle);
        const auto map_b = deep_gemm::make_tma_b_desc(
            major, tb, vocab, hidden, launch->load_n, block_k, hidden, 1, swizzle);
        const auto map_cd = deep_gemm::make_tma_cd_desc(
            td, m, vocab, launch->store_m, launch->store_n, vocab, 1, swizzle);

        // The captured Identity epilogue and ungrouped geometry need no workspace.
        const deep_gemm::EpilogueOperatorArgs epilogue{};
        const auto options = deep_jit::cuda::LaunchOptions::default_options(deep_jit::Env("DG"))
            .override_with({
                .stream = static_cast<CUstream>(stream),
                .num_smem_bytes = launch->smem_bytes,
                .grid_dim = dim3(148, 1, 1),
                .block_dim = dim3(256, 1, 1),
                .cluster_dim = dim3(2, 1, 1),
                .enable_pdl = true,
            });
        head.kernel->launch(options, static_cast<int *>(nullptr),
                            static_cast<uint32_t>(m), uint32_t{vocab}, uint32_t{hidden},
                            epilogue, map_a, map_b, map_cd);
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("Pinned DeepInfer head launch: ") + error.what());
    } catch (...) {
        set_error("Pinned DeepInfer head launch: non-standard exception");
    }
    return D41F_ERR_BACKEND;
}

extern "C" void d41f_native_head_destroy(void *owner) {
    delete static_cast<NativeHead *>(owner);
}

// The same pinned DeepInfer sm100_bf16_gemm launch with two host-side
// differences the DSpark markov head needs (`DFlash.sample_drafts`: `markov_w2(w1,
// out_acc=logits[i::5])`): the contraction length is A's own width (K = 256 for the markov
// GEMM, 5120 for the vocabulary head), and D may be a row-strided view (the logits rows of
// one draft step, pitch 5 x vocab). Accumulation (D += A B^T) is the instance's compile-time
// kWithAccumulation and needs no launch argument: the epilogue reduces into D's tensor map.
extern "C" int32_t d41f_native_head_launch_strided(const void *owner, const d41f_tensor *a,
                                                    const d41f_tensor *b, d41f_tensor *d, void *stream) {
    constexpr int vocab = 129280;
    if (owner == nullptr || a == nullptr || b == nullptr || d == nullptr || stream == nullptr) {
        return D41F_ERR_INVALID;
    }
    const auto &head = *static_cast<const NativeHead *>(owner);
    const auto m = a->shape[0];
    const auto k = a->ndim == 2 ? a->shape[1] : 0;
    const std::optional<NativeHeadLaunch> launch = m > 0 ? std::optional<NativeHeadLaunch>(head.launch) : std::nullopt;
    const bool strided_d = d->data != nullptr && reinterpret_cast<uintptr_t>(d->data) % 16 == 0
        && d->ndim == 2 && d->dtype == D41F_DTYPE_F32 && d->shape[0] == m && d->shape[1] == vocab
        && d->stride[1] == 1 && d->stride[0] >= vocab && (d->stride[0] * 4) % 16 == 0;
    if (!launch || launch->smem_bytes != head.smem_bytes || (k != 256 && k != 5120)
        || !native_head_matrix(a, m, k, D41F_DTYPE_BF16)
        || !native_head_matrix(b, vocab, k, D41F_DTYPE_BF16) || !strided_d) {
        set_error("Pinned DeepInfer strided head requires dense BF16 A/B (K 256 or 5120) and a row-strided FP32 D");
        return D41F_ERR_SHAPE;
    }
    try {
        CUcontext context = nullptr;
        DJ_CUDA_DRIVER_CHECK(cuCtxGetCurrent(&context));
        if (context != head.context) {
            set_error("Pinned DeepInfer strided head is owned by a different CUDA context");
            return D41F_ERR_BACKEND;
        }
        auto ta = wrap_typed(a, torch::kBFloat16);
        auto tb = wrap_typed(b, torch::kBFloat16);
        auto td = wrap_typed(d, torch::kFloat);
        constexpr auto major = cute::UMMA::Major::K;
        constexpr int block_k = 64, swizzle = 128;
        const auto hidden = static_cast<int>(k);
        const auto map_a = deep_gemm::make_tma_a_desc(
            major, ta, m, hidden, launch->load_m, block_k, hidden, 1, swizzle);
        const auto map_b = deep_gemm::make_tma_b_desc(
            major, tb, vocab, hidden, launch->load_n, block_k, hidden, 1, swizzle);
        const auto map_cd = deep_gemm::make_tma_cd_desc(
            td, m, vocab, launch->store_m, launch->store_n, static_cast<int>(d->stride[0]), 1, swizzle);
        const deep_gemm::EpilogueOperatorArgs epilogue{};
        const auto options = deep_jit::cuda::LaunchOptions::default_options(deep_jit::Env("DG"))
            .override_with({
                .stream = static_cast<CUstream>(stream),
                .num_smem_bytes = launch->smem_bytes,
                .grid_dim = dim3(148, 1, 1),
                .block_dim = dim3(256, 1, 1),
                .cluster_dim = dim3(2, 1, 1),
                .enable_pdl = true,
            });
        head.kernel->launch(options, static_cast<int *>(nullptr),
                            static_cast<uint32_t>(m), uint32_t{vocab}, static_cast<uint32_t>(k),
                            epilogue, map_a, map_b, map_cd);
        return D41F_OK;
    } catch (const std::exception &error) {
        set_error(std::string("Pinned DeepInfer strided head launch: ") + error.what());
    } catch (...) {
        set_error("Pinned DeepInfer strided head launch: non-standard exception");
    }
    return D41F_ERR_BACKEND;
}

extern "C" int32_t d41f_mega_mhc_ffn(const d41f_tensor* const* inputs, int32_t num_inputs,
    d41f_tensor* const* outputs, int32_t num_outputs,
    float hc_norm_eps, float rmsnorm_eps, int32_t block_m, void* stream) {
    if (num_outputs != 8) return D41F_ERR_INVALID;
    return d41f_mega_mhc_bridge(inputs,num_inputs,outputs,num_outputs,hc_norm_eps,rmsnorm_eps,block_m,stream);
}

/* Operation-order port of DeepInfer rotary_embedding.py (Apache-2.0),
 * DeepInfer 774ce244b87cc0eb8d4b94ab9f5de2ab22049f01, derived from vLLM.
 * Copyright 2023 The vLLM team.
 * Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
 * See models/dsv41f/b200x8/LICENSES/DeepInfer-RoPE-Apache-2.0.txt.
 * Only precompiled ATen CUDA F32 operators are used; no CUDA arithmetic is added. */
extern "C" int32_t d41f_rope_cache_base(d41f_tensor* output, double base, void* stream) {
    const auto valid = d41f_rope_cache_base_validate(output, base);
    if (valid != D41F_OK) {
        set_error("rope base cache: invalid output descriptor or base");
        return valid;
    }
    if (!g_backend_ready.load(std::memory_order_acquire)) {
        set_error("rope base cache: backend is not initialized");
        return D41F_ERR_BACKEND;
    }
    cudaStreamCaptureStatus capture_status;
    if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &capture_status) != cudaSuccess ||
        capture_status != cudaStreamCaptureStatusNone) {
        set_error("rope base cache: experimental producer requires eager initialization");
        return D41F_ERR_UNSUPPORTED;
    }
    try {
        auto out = wrap_typed(output, torch::kFloat);
        auto guard_stream = at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), out.get_device());
        c10::cuda::CUDAStreamGuard guard(guard_stream);
        const auto options = out.options().dtype(torch::kFloat);
        // Preserve the entire CUDA F32 producer, including scalar-base pow and polar.
        auto exponents = torch::arange(0, 64, 2, options) / 64;
        auto inverse_frequency = torch::reciprocal(torch::pow(base, exponents)) * 1.0;
        auto positions = torch::arange(out.size(0), options);
        auto frequencies = torch::outer(positions, inverse_frequency);
        auto cis = torch::polar(torch::ones_like(frequencies), frequencies);
        auto cosine = torch::real(cis) * 1.0;
        auto sine = torch::imag(cis) * 1.0;
        out.copy_(torch::cat({cosine, sine}, -1));
    } catch (const std::exception& error) {
        set_error(std::string("rope base cache: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error("rope base cache: non-standard ATen exception");
        return D41F_ERR_BACKEND;
    }
    return D41F_OK;
}

#include <cmath>
/* Operation-order port of DeepInfer rotary_embedding.py (Apache-2.0),
 * DeepInfer 774ce244b87cc0eb8d4b94ab9f5de2ab22049f01, derived from vLLM.
 * Copyright 2023 The vLLM team.
 * Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
 * See models/dsv41f/b200x8/LICENSES/DeepInfer-RoPE-Apache-2.0.txt.
 * Only precompiled ATen CUDA F32 operators are used; no CUDA arithmetic is added. */
extern "C" int32_t d41f_rope_cache_yarn(d41f_tensor* output, double base, double factor,
    double beta_fast, double beta_slow, double original_max, void* stream) {
    const auto valid = d41f_rope_cache_yarn_validate(output, base, factor, beta_fast, beta_slow, original_max);
    if (valid != D41F_OK) {
        set_error("rope yarn cache: invalid output or unqualified checkpoint parameters");
        return valid;
    }
    if (!g_backend_ready.load(std::memory_order_acquire)) {
        set_error("rope yarn cache: backend is not initialized");
        return D41F_ERR_BACKEND;
    }
    cudaStreamCaptureStatus capture_status;
    if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &capture_status) != cudaSuccess ||
        capture_status != cudaStreamCaptureStatusNone) {
        set_error("rope yarn cache: experimental producer requires eager initialization");
        return D41F_ERR_UNSUPPORTED;
    }
    try {
        auto out = wrap_typed(output, torch::kFloat);
        auto guard_stream = at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), out.get_device());
        c10::cuda::CUDAStreamGuard guard(guard_stream);
        const auto options = out.options().dtype(torch::kFloat);
        // Preserve DI's Python-double range and CUDA F32 frequency/mask operations.
        const auto correction = [&](double rotations) {
            constexpr double pi = 3.14159265358979323846;
            return (64.0 * std::log(original_max / (rotations * 2.0 * pi))) / (2.0 * std::log(base));
        };
        const double low = std::max(std::floor(correction(beta_fast)), 0.0);
        double high = std::min(std::ceil(correction(beta_slow)), 63.0);
        if (low == high) high += 0.001;
        auto exponents = torch::arange(0, 64, 2, options) / 64;
        auto position_frequencies = torch::pow(base, exponents);
        auto extrapolation = torch::reciprocal(position_frequencies);
        auto interpolation = torch::reciprocal(factor * position_frequencies);
        auto ramp = torch::clamp((torch::arange(32, options) - low) / (high - low), 0.0, 1.0);
        auto mask = (1.0 - ramp) * 1.0;
        auto inverse_frequency = interpolation * (1.0 - mask) + extrapolation * mask;
        auto positions = torch::arange(out.size(0), options);
        auto frequencies = torch::outer(positions, inverse_frequency);
        auto cis = torch::polar(torch::ones_like(frequencies), frequencies);
        auto cosine = torch::real(cis) * 1.0;
        auto sine = torch::imag(cis) * 1.0;
        out.copy_(torch::cat({cosine, sine}, -1));
    } catch (const std::exception& error) {
        set_error(std::string("rope yarn cache: ") + error.what());
        return D41F_ERR_BACKEND;
    } catch (...) {
        set_error("rope yarn cache: non-standard ATen exception");
        return D41F_ERR_BACKEND;
    }
    return D41F_OK;
}
