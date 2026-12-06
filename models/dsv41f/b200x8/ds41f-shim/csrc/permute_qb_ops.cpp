/* permute_qb_ops.cpp - the q_b row permutation: shared gate, host oracle and the
 * dispatching entry of a build without the device body.
 *
 * Contract: csrc/d41f_abi_permute.h (semantics, descriptor rules, the two
 * bodies). The device body is csrc/d41f_permute_qb_vendor.cu, compiled by
 * build.rs's FlashMLA branch because the vendor kernel header is nvcc-only;
 * build.rs defines `D41F_PERMUTE_QB_DEVICE=1` for the C++ translation units when
 * that object is compiled, and this file then defines neither the dispatcher nor
 * its dispatch-kind probe.
 *
 * The oracle is the byte-identity baseline: it applies `permute_q_b_proj/
 * kernel.cu`'s two copies - one whole weight row and one `int32` scale word - to
 * host memory. The gate is shared, so the two bodies cannot disagree about which
 * descriptors they accept.
 */

#include <cstdarg>
#include <cstdio>
#include <cstring>

#include "d41f_abi.h"
#include "d41f_abi_permute.h"
#include "d41f_internal.h"

namespace {

constexpr int32_t kDtypeFp8E4M3 = 2;
constexpr int32_t kDtypeI32 = 5;
constexpr int64_t kAlignRows = 4;

int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

int64_t align_up(int64_t value, int64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

/* A row-major fp8 tensor whose innermost stride is 1: `weight` or its
 * destination. The vendor kernel's row copy is a 16-byte-granular bulk copy, so
 * the row length and the row stride are both required to be multiples of 16. */
int32_t check_weight(const char *name, const d41f_tensor *tensor, int64_t rows,
                     int64_t q_lora, bool destination) {
    if (tensor->dtype != kDtypeFp8E4M3) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "q_b permute: %s dtype is %d, expected fp8_e4m3 (%d)", name,
                     static_cast<int>(tensor->dtype), kDtypeFp8E4M3);
    }
    if (tensor->ndim != 2 || tensor->shape[0] != rows || tensor->shape[1] != q_lora) {
        return failf(D41F_ERR_SHAPE,
                     "q_b permute: %s is rank %d shape [%lld, %lld]; expected [%lld, %lld]",
                     name, static_cast<int>(tensor->ndim),
                     static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(tensor->shape[1]),
                     static_cast<long long>(rows), static_cast<long long>(q_lora));
    }
    if (tensor->stride[1] != 1) {
        return failf(D41F_ERR_SHAPE,
                     "q_b permute: %s stride[1] is %lld, expected 1 (the row is K-major)", name,
                     static_cast<long long>(tensor->stride[1]));
    }
    if (tensor->stride[0] < q_lora || tensor->stride[0] % 16 != 0) {
        return failf(D41F_ERR_SHAPE,
                     "q_b permute: %s stride[0] is %lld; expected >= q_lora %lld and a "
                     "multiple of 16 (the vendor row copy is 16-byte-granular)",
                     name, static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(q_lora));
    }
    if (destination && tensor->stride[0] != q_lora) {
        return failf(D41F_ERR_SHAPE,
                     "q_b permute: %s stride[0] is %lld; a destination is written row by row "
                     "and must be contiguous (q_lora %lld)",
                     name, static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(q_lora));
    }
    return D41F_OK;
}

/* An MN-major i32 scale table: one word per (row, q_lora/128), stride[0] == 1,
 * stride[1] following the DeepGEMM alignment rule the row-SF GEMM asserts. */
int32_t check_scale(const char *name, const d41f_tensor *tensor, int64_t rows, int64_t words) {
    if (tensor->dtype != kDtypeI32) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "q_b permute: %s dtype is %d, expected i32 (%d)", name,
                     static_cast<int>(tensor->dtype), kDtypeI32);
    }
    if (tensor->ndim != 2 || tensor->shape[0] != rows || tensor->shape[1] != words) {
        return failf(D41F_ERR_SHAPE,
                     "q_b permute: %s is rank %d shape [%lld, %lld]; expected [%lld, %lld]",
                     name, static_cast<int>(tensor->ndim),
                     static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(tensor->shape[1]),
                     static_cast<long long>(rows), static_cast<long long>(words));
    }
    if (tensor->stride[0] != 1) {
        return failf(D41F_ERR_SHAPE,
                     "q_b permute: %s stride[0] is %lld; the word table is MN-major (stride[0] "
                     "== 1)",
                     name, static_cast<long long>(tensor->stride[0]));
    }
    const int64_t aligned = align_up(rows, kAlignRows);
    if (tensor->stride[1] < aligned || tensor->stride[1] % kAlignRows != 0) {
        return failf(D41F_ERR_SHAPE,
                     "q_b permute: %s stride[1] is %lld; expected >= align_up(rows, 4) = %lld and "
                     "a multiple of 4",
                     name, static_cast<long long>(tensor->stride[1]),
                     static_cast<long long>(aligned));
    }
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_int_permute_q_b_proj_validate(
    const d41f_tensor *weight, const d41f_tensor *scale, const d41f_tensor *weight_out,
    const d41f_tensor *scale_out, int32_t h_q, int32_t d_q, int64_t *rows, int64_t *words) {
    if (weight == nullptr || scale == nullptr || weight_out == nullptr || scale_out == nullptr) {
        return failf(D41F_ERR_INVALID,
                     "q_b permute: weight, scale, weight_out and scale_out must all be non-null");
    }
    const d41f_tensor *const tensors[4] = {weight, scale, weight_out, scale_out};
    for (int index = 0; index < 4; ++index) {
        if (d41f_check_tensor(tensors[index]) != D41F_OK) {
            return D41F_ERR_INVALID;
        }
    }
    if (h_q <= 0 || d_q <= 0) {
        return failf(D41F_ERR_SHAPE, "q_b permute: h_q=%d d_q=%d must be positive", h_q, d_q);
    }
    if (d_q % 16 != 0) {
        return failf(D41F_ERR_SHAPE,
                     "q_b permute: d_q=%d is not a multiple of the 16-row segment", d_q);
    }
    const int64_t expected_rows =
        static_cast<int64_t>(h_q) * static_cast<int64_t>(d_q);
    if (weight->shape[0] != expected_rows) {
        return failf(D41F_ERR_SHAPE,
                     "q_b permute: h_q*d_q = %d*%d = %lld rows, but the weight has %lld",
                     h_q, d_q, static_cast<long long>(expected_rows),
                     static_cast<long long>(weight->shape[0]));
    }
    const int64_t q_lora = weight->shape[1];
    const int64_t word_count = scale->shape[1];
    if (q_lora % 16 != 0) {
        return failf(D41F_ERR_SHAPE,
                     "q_b permute: q_lora=%lld is not a multiple of 16", 
                     static_cast<long long>(q_lora));
    }
    if (q_lora % (4 * word_count) != 0) {
        return failf(D41F_ERR_SHAPE,
                     "q_b permute: q_lora=%lld is not 4*words=%lld aligned, so the block "
                     "granularity is not recoverable",
                     static_cast<long long>(q_lora),
                     static_cast<long long>(4 * word_count));
    }
    const int64_t gran = q_lora / (4 * word_count);
    if (gran != 32 && gran != 128) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "q_b permute: recovered granularity is %lld, expected 32 or 128",
                     static_cast<long long>(gran));
    }
    int32_t code = check_weight("weight", weight, expected_rows, q_lora, false);
    if (code != D41F_OK) {
        return code;
    }
    code = check_weight("weight_out", weight_out, expected_rows, q_lora, true);
    if (code != D41F_OK) {
        return code;
    }
    code = check_scale("scale", scale, expected_rows, word_count);
    if (code != D41F_OK) {
        return code;
    }
    code = check_scale("scale_out", scale_out, expected_rows, word_count);
    if (code != D41F_OK) {
        return code;
    }
    if (weight->data == weight_out->data || scale->data == scale_out->data) {
        return failf(D41F_ERR_INVALID,
                     "q_b permute: a source and its destination share data; the kernel reads a "
                     "row and writes another row of the same table");
    }
    if (rows != nullptr) {
        *rows = expected_rows;
    }
    if (words != nullptr) {
        *words = word_count;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_permute_q_b_proj_ref(const d41f_tensor *weight,
                                             const d41f_tensor *scale,
                                             d41f_tensor *weight_out,
                                             d41f_tensor *scale_out, int32_t h_q, int32_t d_q,
                                             void *stream) {
    (void)stream;  // the oracle is host code; the stream is part of the ABI shape

    int64_t rows = 0;
    int64_t words = 0;
    const int32_t status = d41f_int_permute_q_b_proj_validate(
        weight, scale, weight_out, scale_out, h_q, d_q, &rows, &words);
    if (status != D41F_OK) {
        return status;
    }

    const auto *source = static_cast<const uint8_t *>(weight->data);
    auto *destination = static_cast<uint8_t *>(weight_out->data);
    const auto *source_words = static_cast<const int32_t *>(scale->data);
    auto *destination_words = static_cast<int32_t *>(scale_out->data);
    const int64_t q_lora = weight->shape[1];
    const int64_t d_q64 = d_q;
    const int64_t h_q64 = h_q;

    for (int64_t row = 0; row < rows; ++row) {
        const int64_t head = row / d_q64;
        const int64_t dim = row % d_q64;
        const int64_t dest = (dim % 16) + head * 16 + (dim / 16) * (h_q64 * 16);
        std::memcpy(destination + dest * weight_out->stride[0],
                    source + row * weight->stride[0], static_cast<size_t>(q_lora));
        for (int64_t word = 0; word < words; ++word) {
            destination_words[dest + word * scale_out->stride[1]] =
                source_words[row + word * scale->stride[1]];
        }
    }
    return D41F_OK;
}

#ifndef D41F_PERMUTE_QB_DEVICE
/* A build without the vendor kernel object: validate through the shared gate and
 * refuse by name. Running the oracle here would read device memory on the CPU,
 * which is a SIGSEGV rather than a status code. */
extern "C" int32_t d41f_permute_q_b_proj(const d41f_tensor *weight, const d41f_tensor *scale,
                                         d41f_tensor *weight_out, d41f_tensor *scale_out,
                                         int32_t h_q, int32_t d_q, void *stream) {
    (void)stream;
    const int32_t status = d41f_int_permute_q_b_proj_validate(
        weight, scale, weight_out, scale_out, h_q, d_q, nullptr, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    return failf(D41F_ERR_BACKEND,
                 "q_b permute has no device body in this build: compile with DS41F_WITH_VENDOR=1 "
                 "and DS41F_WITH_FLASHMLA=1 (the vendor permute_q_b_proj kernel object)");
}

extern "C" int32_t d41f_permute_q_b_proj_dispatch_kind(void) { return 0; }
#endif /* !D41F_PERMUTE_QB_DEVICE */
