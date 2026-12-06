// engram_ops.cpp - host reference for the Engram gate (S-E3).
//
// Upstream: tile-kernels==2.1.0 (prebuilt wheel; the source sits on the build
// host under w5g1_work/pkg/tile_kernels), driven by DeepInfer
//   tile_kernels/torch/engram.py:160-217              engram_gate_ref
//   tile_kernels/engram/engram_gate_fwd_cuda.py:13-193 engram_gate_fwd
//   tile_kernels/engram/engram_fused_weight_kernel.py:7-27 fused_weight
//   deepinfer/.../engram.py:152-161                   the call site
// Contract: csrc/d41f_abi_engram.h.
//
// The body below is the reference expression for expression, in the device
// kernel's reduction order, so a parity harness can compare it with the wheel
// at the BF16 band:
//
//   rstd_x = rsqrt(sum(x*x) / hidden + eps)
//   rstd_k = rsqrt(sum(k*k) / hidden + eps)
//   dot    = sum(x * w_fused * k) * rstd_x * rstd_k * hidden^-0.5
//   signed = copysign(sqrt(max(|dot|, clamp)), dot)
//   out    = bf16(x + sigmoid(signed) * v)
//
// where x/k are the bf16 inputs widened to f32, w_fused is the f32 product of
// the two RMSNorm weights, and v is the last kv segment. Three points are
// load-bearing and are reproduced literally:
//
//   * the reduction order is the kernel's: one warp per (token, head), lane L
//     takes vec_size = 8 contiguous elements per 256-element chunk, then the
//     32 lanes fold as a shuffle-down tree with offsets 16, 8, 4, 2, 1
//     (engram_gate_fwd_cuda.py:55-56, :120-131, :149-151);
//   * the sum is f32 all the way, and only the store rounds to BF16, once
//     (torch/engram.py:210-211). `x` is not pre-rounded; it is already BF16;
//   * an image-token row is passed through unchanged
//     (torch/engram.py:212-213). In place, the kernel simply does not store it
//     (engram_gate_fwd_cuda.py:94-100), which is the same observable.
//
// Dispatch: `d41f_engram_gate_ref` is the oracle (always compiled).
// `d41f_engram_gate` has exactly ONE definition per build, selected at build
// time by build.rs rather than by the linker:
//
//   D41F_ENGRAM_DEVICE       csrc/cuda/w6_engram_cuda.cu is compiled and is the
//                            only definition of the entry (this file then defines
//                            neither `d41f_engram_gate` nor the dispatch kind);
//   DS41F_WITH_CUDA_OPS or   a device build with no compiled kernel: the entry
//   DS41F_WITH_VENDOR        refuses with D41F_ERR_BACKEND naming the missing TU.
//   neither                  the host build: the entry runs the oracle.
//
// This replaces a weak definition that a strong one was supposed to beat at link
// time. That arrangement was not a guarantee: GNU ld resolves an archive member
// by the first member that defines the symbol, and the weak oracle body was
// always extracted because the same object also exports `..._ref`. The
// whole-model driver then ran the oracle over device buffers and died with
// SIGSEGV on the first load, with no CUDA error and no return code. A device
// build can no longer reach the host body at all, and
// `d41f_engram_gate_dispatch_kind` lets a test assert which body is linked.

#include "d41f_abi.h"
#include "d41f_abi_engram.h"
#include "d41f_internal.h"

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int64_t kLanes = 32;
constexpr int64_t kVec = 8;
constexpr int64_t kChunk = kLanes * kVec; // 256

void set_error(const char *format, ...) {
    char message[320];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
}

int32_t fail(int32_t code, const char *format, ...) {
    char message[320];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

float bf16_to_f32(uint16_t bits) {
    const uint32_t wide = static_cast<uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

// Round-to-nearest-even f32 -> bf16, the store the reference's .bfloat16() does.
uint16_t f32_to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        // NaN / Inf: keep a NaN payload and both infinities exact.
        return static_cast<uint16_t>((bits >> 16) | ((bits & 0xFFFFu) != 0));
    }
    const uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding) >> 16);
}

bool dense_3d(const d41f_tensor *t, int64_t d0, int64_t d1, int64_t d2) {
    return t->ndim == 3 && t->shape[0] == d0 && t->shape[1] == d1 && t->shape[2] == d2 &&
           t->stride[0] == d1 * d2 && t->stride[1] == d2 && t->stride[2] == 1;
}

bool dense_2d(const d41f_tensor *t, int64_t d0, int64_t d1) {
    return t->ndim == 2 && t->shape[0] == d0 && t->shape[1] == d1 && t->stride[0] == d1 &&
           t->stride[1] == 1;
}

bool overlaps(const void *a, int64_t a_bytes, const void *b, int64_t b_bytes) {
    const auto *pa = static_cast<const char *>(a);
    const auto *pb = static_cast<const char *>(b);
    return pa < pb + b_bytes && pb < pa + a_bytes;
}

struct Plan {
    int64_t tokens = 0;
    int64_t hc = 0;
    int64_t hidden = 0;
    bool has_mask = false;
    bool inplace = false;
    const uint16_t *hidden_data = nullptr;
    const uint16_t *kv_data = nullptr;
    const float *weight = nullptr;
    const uint8_t *mask = nullptr;
    uint16_t *out = nullptr;
};

int32_t validate(const d41f_engram_gate_args *args, Plan *plan) {
    if (args == nullptr) {
        return fail(D41F_ERR_INVALID, "d41f_engram_gate: args is null");
    }
    if (args->hidden == nullptr || args->kv == nullptr || args->weight_fused == nullptr) {
        return fail(D41F_ERR_INVALID,
                    "d41f_engram_gate: hidden/kv/weight_fused must be non-null");
    }
    if (args->hidden->data == nullptr || args->kv->data == nullptr ||
        args->weight_fused->data == nullptr) {
        return fail(D41F_ERR_INVALID, "d41f_engram_gate: a required tensor has a null data pointer");
    }
    if (args->hc_mult < 1 || args->hc_mult > 8) {
        return fail(D41F_ERR_UNSUPPORTED,
                    "d41f_engram_gate: hc_mult=%d outside the supported 1..8", args->hc_mult);
    }
    if (args->hidden_size < 32 || args->hidden_size % 32 != 0) {
        return fail(D41F_ERR_SHAPE,
                    "d41f_engram_gate: hidden_size=%d is not a positive multiple of 32",
                    args->hidden_size);
    }
    if (!std::isfinite(args->eps) || args->eps < 0.0f) {
        return fail(D41F_ERR_INVALID, "d41f_engram_gate: eps=%g must be finite and >= 0",
                    static_cast<double>(args->eps));
    }
    if (!std::isfinite(args->clamp_value) || args->clamp_value < 0.0f) {
        return fail(D41F_ERR_INVALID,
                    "d41f_engram_gate: clamp_value=%g must be finite and >= 0",
                    static_cast<double>(args->clamp_value));
    }
    if (args->hidden->dtype != D41F_DTYPE_BF16 || args->kv->dtype != D41F_DTYPE_BF16 ||
        args->weight_fused->dtype != D41F_DTYPE_F32) {
        return fail(D41F_ERR_UNSUPPORTED,
                    "d41f_engram_gate: expected bf16 hidden, bf16 kv, f32 weight_fused");
    }

    const int64_t tokens = args->hidden->ndim == 3 ? args->hidden->shape[0] : -1;
    if (tokens <= 0) {
        return fail(D41F_ERR_SHAPE, "d41f_engram_gate: hidden has no tokens (ndim=%d)",
                    args->hidden->ndim);
    }
    const int64_t hc = args->hc_mult;
    const int64_t hidden = args->hidden_size;
    if (!dense_3d(args->hidden, tokens, hc, hidden)) {
        return fail(D41F_ERR_SHAPE,
                    "d41f_engram_gate: hidden must be dense [%lld, %lld, %lld]",
                    static_cast<long long>(tokens), static_cast<long long>(hc),
                    static_cast<long long>(hidden));
    }
    if (args->kv->ndim != 3 || args->kv->shape[0] != tokens || args->kv->shape[1] != hc + 1 ||
        args->kv->shape[2] != hidden || args->kv->stride[0] != (hc + 1) * hidden ||
        args->kv->stride[1] != hidden || args->kv->stride[2] != 1) {
        return fail(D41F_ERR_SHAPE,
                    "d41f_engram_gate: kv must be dense [%lld, %lld, %lld]",
                    static_cast<long long>(tokens), static_cast<long long>(hc + 1),
                    static_cast<long long>(hidden));
    }
    if (!dense_2d(args->weight_fused, hc, hidden)) {
        return fail(D41F_ERR_SHAPE, "d41f_engram_gate: weight_fused must be dense [%lld, %lld]",
                    static_cast<long long>(hc), static_cast<long long>(hidden));
    }

    d41f_tensor *out = args->out;
    if (out == nullptr) {
        plan->inplace = true;
        plan->out = static_cast<uint16_t *>(args->hidden->data);
    } else {
        if (out->data == nullptr) {
            return fail(D41F_ERR_INVALID, "d41f_engram_gate: out has a null data pointer");
        }
        if (out->dtype != D41F_DTYPE_BF16 || !dense_3d(out, tokens, hc, hidden)) {
            return fail(D41F_ERR_SHAPE,
                        "d41f_engram_gate: out must be dense bf16 [%lld, %lld, %lld]",
                        static_cast<long long>(tokens), static_cast<long long>(hc),
                        static_cast<long long>(hidden));
        }
        plan->out = static_cast<uint16_t *>(out->data);
    }

    if (args->image_mask != nullptr) {
        const d41f_tensor *mask = args->image_mask;
        if (mask->data == nullptr) {
            return fail(D41F_ERR_INVALID, "d41f_engram_gate: image_mask has a null data pointer");
        }
        if (mask->dtype != D41F_DTYPE_U8 || mask->ndim != 1 || mask->shape[0] != tokens ||
            mask->stride[0] != 1) {
            return fail(D41F_ERR_SHAPE,
                        "d41f_engram_gate: image_mask must be dense u8 [%lld]",
                        static_cast<long long>(tokens));
        }
        plan->has_mask = true;
        plan->mask = static_cast<const uint8_t *>(mask->data);
    }

    const int64_t hidden_bytes = tokens * hc * hidden * 2;
    const int64_t kv_bytes = tokens * (hc + 1) * hidden * 2;
    const int64_t weight_bytes = hc * hidden * 4;
    if (!plan->inplace &&
        (overlaps(plan->out, hidden_bytes, args->kv->data, kv_bytes) ||
         overlaps(plan->out, hidden_bytes, args->weight_fused->data, weight_bytes))) {
        return fail(D41F_ERR_INVALID, "d41f_engram_gate: out overlaps an input");
    }

    plan->tokens = tokens;
    plan->hc = hc;
    plan->hidden = hidden;
    plan->hidden_data = static_cast<const uint16_t *>(args->hidden->data);
    plan->kv_data = static_cast<const uint16_t *>(args->kv->data);
    plan->weight = static_cast<const float *>(args->weight_fused->data);
    return D41F_OK;
}

// The warp tree of the kernel (`T.warp_reduce_sum`): offsets 16, 8, 4, 2, 1.
float warp_sum(float *partial) {
    for (int64_t offset = kLanes / 2; offset > 0; offset >>= 1) {
        for (int64_t lane = 0; lane < offset; ++lane) {
            partial[lane] += partial[lane + offset];
        }
    }
    return partial[0];
}

} // namespace

int32_t d41f_int_engram_gate_validate(const d41f_engram_gate_args *args, int64_t *tokens) {
    Plan plan;
    const int32_t status = validate(args, &plan);
    if (status != D41F_OK) {
        return status;
    }
    if (tokens != nullptr) {
        *tokens = plan.tokens;
    }
    return D41F_OK;
}

int32_t d41f_engram_gate_ref(const d41f_engram_gate_args *args, void *stream) {
    (void)stream;
    Plan plan;
    const int32_t status = validate(args, &plan);
    if (status != D41F_OK) {
        return status;
    }

    const int64_t tokens = plan.tokens;
    const int64_t hc = plan.hc;
    const int64_t hidden = plan.hidden;
    const float scalar = 1.0f / std::sqrt(static_cast<float>(hidden));

    for (int64_t t = 0; t < tokens; ++t) {
        for (int64_t h = 0; h < hc; ++h) {
            const int64_t x_base = (t * hc + h) * hidden;
            const int64_t k_base = (t * (hc + 1) + h) * hidden;
            const int64_t v_base = (t * (hc + 1) + hc) * hidden;
            const int64_t w_base = h * hidden;

            if (plan.has_mask && plan.mask[t] != 0) {
                if (!plan.inplace) {
                    std::memcpy(plan.out + x_base, plan.hidden_data + x_base,
                                static_cast<size_t>(hidden) * sizeof(uint16_t));
                }
                continue;
            }

            float sum_x = 0.0f, sum_k = 0.0f, sum_dot = 0.0f;
            const int64_t chunks = (hidden + kChunk - 1) / kChunk;
            for (int64_t chunk = 0; chunk < chunks; ++chunk) {
                float partial_x[kLanes] = {0.0f};
                float partial_k[kLanes] = {0.0f};
                float partial_dot[kLanes] = {0.0f};
                for (int64_t lane = 0; lane < kLanes; ++lane) {
                    const int64_t begin = chunk * kChunk + lane * kVec;
                    const int64_t end = begin + kVec < hidden ? begin + kVec : hidden;
                    for (int64_t i = begin; i < end; ++i) {
                        const float x = bf16_to_f32(plan.hidden_data[x_base + i]);
                        const float k = bf16_to_f32(plan.kv_data[k_base + i]);
                        const float w = plan.weight[w_base + i];
                        partial_x[lane] += x * x;
                        partial_k[lane] += k * k;
                        partial_dot[lane] += x * w * k;
                    }
                }
                sum_x += warp_sum(partial_x);
                sum_k += warp_sum(partial_k);
                sum_dot += warp_sum(partial_dot);
            }

            const float rstd_x = 1.0f / std::sqrt(sum_x / static_cast<float>(hidden) + args->eps);
            const float rstd_k = 1.0f / std::sqrt(sum_k / static_cast<float>(hidden) + args->eps);
            const float dot = sum_dot * rstd_x * rstd_k * scalar;
            const float magnitude = std::sqrt(std::fmax(std::fabs(dot), args->clamp_value));
            const float signed_sqrt = std::copysign(magnitude, dot);
            const float gate = 1.0f / (1.0f + std::exp(-signed_sqrt));

            for (int64_t i = 0; i < hidden; ++i) {
                const float x = bf16_to_f32(plan.hidden_data[x_base + i]);
                const float v = bf16_to_f32(plan.kv_data[v_base + i]);
                plan.out[x_base + i] = f32_to_bf16(x + gate * v);
            }
        }
    }
    return D41F_OK;
}

#if defined(D41F_ENGRAM_DEVICE)

/* csrc/cuda/w6_engram_cuda.cu is in this build: it defines `d41f_engram_gate`
 * (the two-variant launcher) and `d41f_engram_gate_dispatch_kind`. Defining
 * either here would put two bodies of the same entry in one archive, which is
 * the ambiguity this file now refuses to create. */

#elif defined(DS41F_WITH_CUDA_OPS) || defined(DS41F_WITH_VENDOR)

/* A device build with no compiled Engram gate kernel. Refuse by name: running
 * the oracle would dereference device pointers on the CPU, and the failure would
 * be a SIGSEGV rather than a return code. */
int32_t d41f_engram_gate_dispatch_kind(void) { return 0; }

int32_t d41f_engram_gate(const d41f_engram_gate_args *args, void *stream) {
    (void)args;
    (void)stream;
    return fail(D41F_ERR_BACKEND,
                "d41f_engram_gate: this is a device build with no compiled Engram gate kernel "
                "(csrc/cuda/w6_engram_cuda.cu is absent, so the host oracle is not a legal "
                "fallback: it would read device memory on the CPU)");
}

#else

/* The host build: the entry IS the oracle. */
int32_t d41f_engram_gate_dispatch_kind(void) { return 0; }

int32_t d41f_engram_gate(const d41f_engram_gate_args *args, void *stream) {
    return d41f_engram_gate_ref(args, stream);
}

#endif

