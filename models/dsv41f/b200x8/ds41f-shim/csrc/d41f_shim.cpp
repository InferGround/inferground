// d41f_shim.cpp - mock implementation of the d41f C ABI.
// Subsystem rules: Rust crates call the C++ shim only through the C ABI in ds41f-shim/csrc/d41f_abi.h (POD types and opaque handles, an explicit stream on every call, errors as an int32 code plus a thread-local message, no exceptions across it).
//
// The mock backend computes on host memory so the Rust side can be exercised
// without a GPU. The vendor build replaces the bodies with vendor calls behind
// DS41F_WITH_VENDOR; the ABI and its error contract must not change.

#include "d41f_abi.h"
#include "d41f_mega_ffn_validation.h"
#include "d41f_rope_base_validation.h"
#include "d41f_rope_yarn_validation.h"
#include "d41f_internal.h"

#include <cstdio>
#include <cstdlib>

namespace {
thread_local char g_last_error[256] = {0};

void set_error(const char *message) {
    std::snprintf(g_last_error, sizeof(g_last_error), "%s", message);
}

int32_t require_f32(const d41f_tensor *tensor, const char *role) {
    if (tensor->dtype != 0) {
        set_error(role);
        return D41F_ERR_UNSUPPORTED;
    }
    return D41F_OK;
}
}  // namespace

extern "C" {

void d41f_internal_set_error(const char *message) {
    if (message == nullptr) {
        return;
    }
    set_error(message);
}

uint32_t d41f_abi_version(void) {
    return D41F_ABI_VERSION;
}

size_t d41f_abi_sizeof_tensor(void) {
    return sizeof(d41f_tensor);
}

const char *d41f_backend_name(void) {
#ifdef D41F_WITH_VENDOR
    return "vendor";
#else
    return "mock";
#endif
}

const char *d41f_last_error(void) {
    return g_last_error;
}

int32_t d41f_check_tensor(const d41f_tensor *tensor) {
    if (tensor == nullptr) {
        set_error("tensor is null");
        return D41F_ERR_INVALID;
    }
    if (tensor->ndim < 1 || tensor->ndim > 4) {
        set_error("ndim out of range");
        return D41F_ERR_INVALID;
    }
    if (tensor->data == nullptr) {
        set_error("data is null");
        return D41F_ERR_INVALID;
    }
    for (int32_t i = 0; i < tensor->ndim; ++i) {
        if (tensor->shape[i] <= 0) {
            set_error("shape must be positive");
            return D41F_ERR_SHAPE;
        }
        if (tensor->stride[i] < 0) {
            set_error("stride must be non-negative");
            return D41F_ERR_INVALID;
        }
    }
    set_error("");
    return D41F_OK;
}

int32_t d41f_gemm_nt_f32(const d41f_tensor *a, const d41f_tensor *b, d41f_tensor *d, void *stream) {
    (void)stream;
    if (d41f_check_tensor(a) != D41F_OK || d41f_check_tensor(b) != D41F_OK ||
        d41f_check_tensor(d) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (a->ndim != 2 || b->ndim != 2 || d->ndim != 2) {
        set_error("gemm expects 2-D tensors");
        return D41F_ERR_SHAPE;
    }
    if (require_f32(a, "mock gemm supports f32 only") != D41F_OK ||
        require_f32(b, "mock gemm supports f32 only") != D41F_OK ||
        require_f32(d, "mock gemm supports f32 only") != D41F_OK) {
        return D41F_ERR_UNSUPPORTED;
    }
    const int64_t m = a->shape[0];
    const int64_t k = a->shape[1];
    const int64_t n = b->shape[0];
    if (b->shape[1] != k) {
        set_error("gemm inner dimensions disagree");
        return D41F_ERR_SHAPE;
    }
    if (d->shape[0] != m || d->shape[1] != n) {
        set_error("gemm output shape mismatch");
        return D41F_ERR_SHAPE;
    }

    const float *pa = static_cast<const float *>(a->data);
    const float *pb = static_cast<const float *>(b->data);
    float *pd = static_cast<float *>(d->data);
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (int64_t p = 0; p < k; ++p) {
                acc += static_cast<double>(pa[i * a->stride[0] + p * a->stride[1]]) *
                       static_cast<double>(pb[j * b->stride[0] + p * b->stride[1]]);
            }
            pd[i * d->stride[0] + j * d->stride[1]] = static_cast<float>(acc);
        }
    }
    set_error("");
    return D41F_OK;
}

int32_t d41f_topk_f32(const d41f_tensor *scores, d41f_tensor *values, d41f_tensor *indices,
                      int32_t k, void *stream) {
    (void)stream;
    if (d41f_check_tensor(scores) != D41F_OK || d41f_check_tensor(values) != D41F_OK ||
        d41f_check_tensor(indices) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (scores->ndim != 1 || values->ndim != 1 || indices->ndim != 1) {
        set_error("topk expects 1-D tensors");
        return D41F_ERR_SHAPE;
    }
    const int64_t n = scores->shape[0];
    if (k <= 0 || k > n) {
        set_error("topk k out of range");
        return D41F_ERR_SHAPE;
    }
    if (values->shape[0] != k || indices->shape[0] != k) {
        set_error("topk output length mismatch");
        return D41F_ERR_SHAPE;
    }
    if (indices->dtype != 5) {
        set_error("topk indices must be i32");
        return D41F_ERR_UNSUPPORTED;
    }

    const float *ps = static_cast<const float *>(scores->data);
    float *pv = static_cast<float *>(values->data);
    int32_t *pi = static_cast<int32_t *>(indices->data);
    char *used = static_cast<char *>(std::calloc(static_cast<size_t>(n), sizeof(char)));
    if (used == nullptr) {
        set_error("topk allocation failed");
        return D41F_ERR_BACKEND;
    }

    for (int32_t t = 0; t < k; ++t) {
        int64_t best = -1;
        for (int64_t i = 0; i < n; ++i) {
            if (used[i]) {
                continue;
            }
            if (best < 0 || ps[i * scores->stride[0]] > ps[best * scores->stride[0]]) {
                best = i;
            }
        }
        used[best] = 1;
        pv[t * values->stride[0]] = ps[best * scores->stride[0]];
        pi[t * indices->stride[0]] = static_cast<int32_t>(best);
    }
    std::free(used);
    set_error("");
    return D41F_OK;
}

int32_t d41f_mla_decode(const d41f_mla_decode_args *args, void *stream) {
    (void)stream;
    if (args == nullptr) {
        set_error("mla args is null");
        return D41F_ERR_INVALID;
    }
    if (args->q == nullptr || args->kv == nullptr || args->indices == nullptr || args->out == nullptr) {
        set_error("mla requires q, kv, indices and out");
        return D41F_ERR_INVALID;
    }
    if (d41f_check_tensor(args->q) != D41F_OK || d41f_check_tensor(args->kv) != D41F_OK ||
        d41f_check_tensor(args->indices) != D41F_OK || d41f_check_tensor(args->out) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (args->q->ndim != 4 || args->kv->ndim != 4 || args->indices->ndim != 3 ||
        args->out->ndim != 4) {
        set_error("mla expects q 4-D, kv 4-D, indices 3-D, out 4-D");
        return D41F_ERR_SHAPE;
    }
    if (args->out->shape[3] != args->d_v) {
        set_error("mla out last dim must equal d_v");
        return D41F_ERR_SHAPE;
    }
    if (args->topk_length != nullptr && d41f_check_tensor(args->topk_length) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (args->attn_sink != nullptr && d41f_check_tensor(args->attn_sink) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    set_error("mla decode requires the CUDA backend (mock build)");
    return D41F_ERR_BACKEND;
}

int32_t d41f_rope_cache_base_validate(const d41f_tensor* output, double base) {
    return d41f_rope_base::validate(output, base);
}

int32_t d41f_rope_cache_yarn_validate(const d41f_tensor* output, double base, double factor,
    double beta_fast, double beta_slow, double original_max) {
    return d41f_rope_yarn::validate(output, base, factor, beta_fast, beta_slow, original_max);
}

int32_t d41f_mega_mhc_bridge_validate(const d41f_tensor* const* inputs, int32_t num_inputs,
    d41f_tensor* const* outputs, int32_t num_outputs,
    float hc_norm_eps, float rmsnorm_eps, int32_t block_m) {
    return d41f_mega_ffn::validate(inputs,num_inputs,outputs,num_outputs,hc_norm_eps,rmsnorm_eps,block_m);
}

int32_t d41f_mega_mhc_ffn_validate(const d41f_tensor* const* inputs, int32_t num_inputs,
    d41f_tensor* const* outputs, int32_t num_outputs,
    float hc_norm_eps, float rmsnorm_eps, int32_t block_m) {
    if (num_outputs != 8) return D41F_ERR_INVALID;
    return d41f_mega_mhc_bridge_validate(inputs,num_inputs,outputs,num_outputs,hc_norm_eps,rmsnorm_eps,block_m);
}

int32_t d41f_mega_mhc_splits_validate(int32_t num_splits, int32_t hidden) {
    char message[200];
    if (hidden <= 0 || hidden % D41F_MEGA_MHC_BLOCK_K != 0) {
        std::snprintf(message, sizeof(message), "mega mhc: hidden %d is not a positive multiple of %d",
                      static_cast<int>(hidden), D41F_MEGA_MHC_BLOCK_K);
        set_error(message);
        return D41F_ERR_SHAPE;
    }
    const int32_t k_blocks = hidden / D41F_MEGA_MHC_BLOCK_K;
    const int32_t limit = k_blocks < D41F_MEGA_MHC_MAX_SPLITS ? k_blocks : D41F_MEGA_MHC_MAX_SPLITS;
    if (num_splits < 1 || num_splits > limit) {
        std::snprintf(message, sizeof(message),
                      "mega mhc: fixed split count %d is outside 1..%d (at most %d splits, "
                      "and at most hidden/%d = %d K blocks)",
                      static_cast<int>(num_splits), static_cast<int>(limit), D41F_MEGA_MHC_MAX_SPLITS,
                      D41F_MEGA_MHC_BLOCK_K, static_cast<int>(k_blocks));
        set_error(message);
        return D41F_ERR_INVALID;
    }
    return D41F_OK;
}

#ifndef D41F_WITH_VENDOR
/* Vendor-mode builds get this symbol from d41f_shim_vendor.cpp instead. */
int32_t d41f_gemm_nt_bf16(const d41f_tensor *a, const d41f_tensor *b, d41f_tensor *d,
                          void *stream) {
    (void)stream;
    if (a == nullptr || b == nullptr || d == nullptr) {
        return D41F_ERR_INVALID;
    }
    set_error("bf16 gemm requires the vendor backend");
    return D41F_ERR_BACKEND;
}

int32_t d41f_gemm_nt_bf16_dynamic_m(const d41f_tensor *a, const d41f_tensor *b, d41f_tensor *d,
                                    void *stream) {
    return d41f_gemm_nt_bf16(a, b, d, stream);
}

int32_t d41f_native_head_load(const void *, int32_t, void **) {
    set_error("Pinned DeepInfer head requires the vendor CUDA backend");
    return D41F_ERR_BACKEND;
}

int32_t d41f_native_head_launch(const void *, const d41f_tensor *, const d41f_tensor *,
                                d41f_tensor *, void *) {
    set_error("Pinned DeepInfer head requires the vendor CUDA backend");
    return D41F_ERR_BACKEND;
}

void d41f_native_head_destroy(void *) {}

int32_t d41f_native_head_launch_strided(const void *, const d41f_tensor *, const d41f_tensor *,
                                        d41f_tensor *, void *) {
    set_error("Pinned DeepInfer head requires the vendor CUDA backend");
    return D41F_ERR_BACKEND;
}

uint32_t d41f_original_dg_profile_active(void) { return 0; }
int32_t d41f_original_current_hidden_projection(const d41f_tensor *, const d41f_tensor *,
    d41f_tensor *, void *) {
    set_error("Original current-hidden projection requires the vendor CUDA backend");
    return D41F_ERR_BACKEND;
}

int32_t d41f_native_prefill_projection_load(const void *, void **) {
    set_error("Pinned DeepInfer merged projection requires the vendor CUDA backend");
    return D41F_ERR_BACKEND;
}
int32_t d41f_native_prefill_projection_launch(const void *, const d41f_tensor *,
    const d41f_tensor *, d41f_tensor *, void *) {
    set_error("Pinned DeepInfer merged projection requires the vendor CUDA backend");
    return D41F_ERR_BACKEND;
}
void d41f_native_prefill_projection_destroy(void *) {}

int32_t d41f_mega_mhc_ffn(const d41f_tensor* const* inputs, int32_t num_inputs,
    d41f_tensor* const* outputs, int32_t num_outputs,
    float hc_norm_eps, float rmsnorm_eps, int32_t block_m, void* stream) {
    (void)stream;
    const auto valid = d41f_mega_mhc_ffn_validate(inputs,num_inputs,outputs,num_outputs,
                                               hc_norm_eps,rmsnorm_eps,block_m);
    if (valid != D41F_OK) return valid;
    set_error("mega mhc ffn requires the vendor backend");
    return D41F_ERR_BACKEND;
}

int32_t d41f_mega_mhc_bridge(const d41f_tensor* const* inputs, int32_t num_inputs,
    d41f_tensor* const* outputs, int32_t num_outputs,
    float hc_norm_eps, float rmsnorm_eps, int32_t block_m, void* stream) {
    (void)stream;
    const auto valid = d41f_mega_mhc_bridge_validate(inputs,num_inputs,outputs,num_outputs,
                                                  hc_norm_eps,rmsnorm_eps,block_m);
    if (valid != D41F_OK) return valid;
    set_error("mega mhc bridge requires the vendor backend");
    return D41F_ERR_BACKEND;
}

int32_t d41f_mega_mhc_bridge_fixed_splits(const d41f_tensor* const* inputs, int32_t num_inputs,
    d41f_tensor* const* outputs, int32_t num_outputs,
    float hc_norm_eps, float rmsnorm_eps, int32_t block_m, int32_t num_splits, void* stream) {
    (void)stream;
    const auto valid = d41f_mega_mhc_bridge_validate(inputs,num_inputs,outputs,num_outputs,
                                                  hc_norm_eps,rmsnorm_eps,block_m);
    if (valid != D41F_OK) return valid;
    const auto splits = d41f_mega_mhc_splits_validate(num_splits, static_cast<int32_t>(inputs[0]->shape[1]));
    if (splits != D41F_OK) return splits;
    char message[120];
    std::snprintf(message, sizeof(message), "mega mhc bridge with %d fixed splits requires the vendor backend",
                  static_cast<int>(num_splits));
    set_error(message);
    return D41F_ERR_BACKEND;
}

int32_t d41f_rope_cache_base(d41f_tensor* output, double base, void* stream) {
    (void)stream;
    const auto valid = d41f_rope_cache_base_validate(output, base);
    if (valid != D41F_OK) return valid;
    set_error("rope base cache requires the vendor CUDA backend");
    return D41F_ERR_BACKEND;
}

int32_t d41f_rope_cache_yarn(d41f_tensor* output, double base, double factor,
    double beta_fast, double beta_slow, double original_max, void* stream) {
    (void)stream;
    const auto valid = d41f_rope_cache_yarn_validate(output, base, factor, beta_fast, beta_slow, original_max);
    if (valid != D41F_OK) return valid;
    set_error("rope yarn cache requires the vendor CUDA backend");
    return D41F_ERR_BACKEND;
}

/* The mock build has no JIT runtime to bring up; say so instead of pretending. */
int32_t d41f_backend_init(const d41f_backend_config *config) {
    (void)config;
    set_error("backend init requires the vendor backend");
    return D41F_ERR_BACKEND;
}

uint32_t d41f_backend_ready(void) {
    return 0u;
}

int32_t d41f_dg_jit_preload(uint64_t *loaded, uint64_t *present, uint64_t *failed) {
    (void)loaded;
    (void)present;
    (void)failed;
    set_error("JIT preload requires the vendor backend");
    return D41F_ERR_BACKEND;
}
#endif

}  // extern "C"
