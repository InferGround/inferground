// SPDX-License-Identifier: Apache-2.0
// Host wrappers of DeepGEMM's deterministic BF16 kernels for Hy4f's head, router, indexer projection,
// the projections served at the checkpoint's BF16 and absorbed bmm (bf16.h).
#include "bf16.h"

#include <stddef.h>

int hy4f_bf16_capacity_rows(void) { return HY4F_CAPACITY_ROWS; }

static TVMFFIAny tensor(DLTensor *t) { return (TVMFFIAny){.type_index = kTVMFFIDLTensorPtr, .v_ptr = t}; }

static int known_shape(int64_t n, int64_t k) {
    return k == HY4F_BF16_K && (n == HY4F_BF16_HEAD_N || n == HY4F_BF16_ROUTER_N);
}

static int known_bf16_out_shape(int64_t n, int64_t k) {
    static const int64_t shapes[][2] = {HY4F_BF16_OUT_SHAPES};
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); ++i) {
        if (shapes[i][0] == n && shapes[i][1] == k) return 1;
    }
    return 0;
}

static int shared_expert_shape(int64_t n, int64_t k) {
    return (n == HY4F_BF16_SHARED_GATE_UP_N && k == HY4F_BF16_K) ||
           (n == HY4F_BF16_SHARED_DOWN_N && k == HY4F_BF16_SHARED_DOWN_K);
}

int hy4f_bf16_out_sms_rule(int64_t sms, int64_t device_sms, int64_t n, int64_t k) {
    if (sms == device_sms) return 0;
    return sms == HY4F_BF16_SHARED_OVERLAP_SMS && shared_expert_shape(n, k) ? 0 : -1005;
}

static int misaligned(const void *p) { return (uintptr_t)p % 16 != 0; }

/* bf16_gemm_nt(a, b, d, c = None, compiled_dims = "", alpha = None), D of `out` type. */
static int gemm_nt(TVMFFISafeCallType gemm, int device, const void *a, const void *b, void *d, int64_t m, int64_t n,
                   int64_t k, DLDataType out) {
    const DLDevice target = {kDLCUDA, device};
    const DLDataType bf16 = {kDLBfloat, 16, 1};
    int64_t a_shape[] = {m, k}, a_strides[] = {k, 1};
    int64_t b_shape[] = {n, k}, b_strides[] = {k, 1};
    int64_t d_shape[] = {m, n}, d_strides[] = {n, 1};
    DLTensor ta = {(void *)a, target, 2, bf16, a_shape, a_strides, 0};
    DLTensor tb = {(void *)b, target, 2, bf16, b_shape, b_strides, 0};
    DLTensor td = {d, target, 2, out, d_shape, d_strides, 0};
    const TVMFFIAny none = {.type_index = kTVMFFINone};
    const TVMFFIAny args[] = {
        tensor(&ta), tensor(&tb), tensor(&td), none, {.type_index = kTVMFFIRawStr, .v_c_str = ""}, none,
    };
    _Static_assert(sizeof(args) / sizeof(args[0]) == 6, "bf16_gemm_nt takes 6 arguments");
    TVMFFIAny result = none;
    return gemm(NULL, args, 6, &result);
}

static int gemm_args_ok(TVMFFISafeCallType gemm, int device, const void *a, const void *b, void *d, int64_t m) {
    return gemm && device >= 0 && device < 8 && a && b && d && m >= 1 && m <= HY4F_CAPACITY_ROWS && !misaligned(a) &&
           !misaligned(b) && !misaligned(d);
}

int hy4f_bf16_gemm_nt(TVMFFISafeCallType gemm, int device, const void *a, const void *b, void *d, int64_t m,
                     int64_t n, int64_t k) {
    if (!gemm_args_ok(gemm, device, a, b, d, m) || !known_shape(n, k)) return -1001;
    return gemm_nt(gemm, device, a, b, d, m, n, k, (DLDataType){kDLFloat, 32, 1});
}

int hy4f_bf16_gemm_nt_bf16(TVMFFISafeCallType gemm, int device, const void *a, const void *b, void *d, int64_t m,
                          int64_t n, int64_t k) {
    if (!gemm_args_ok(gemm, device, a, b, d, m) || !known_bf16_out_shape(n, k)) return -1001;
    return gemm_nt(gemm, device, a, b, d, m, n, k, (DLDataType){kDLBfloat, 16, 1});
}

int hy4f_bf16_absorb_einsum_heads(TVMFFISafeCallType einsum, int device, int value_path, int64_t heads,
                                 const void *input, const void *bank, void *output, int64_t rows) {
    if (!einsum || device < 0 || device >= 8 || (value_path != 0 && value_path != 1) ||
        (heads != HY4F_BF16_DSA_HEADS && heads != HY4F_BF16_SWA_HEADS) || !input || !bank || !output ||
        rows < 1 || rows > HY4F_CAPACITY_ROWS || misaligned(input) || misaligned(bank) || misaligned(output)) {
        return -1001;
    }
    const int64_t h = heads, source = value_path ? 512 : 256, r = value_path ? 512 : 192,
                  dd = value_path ? 256 : 512;
    const DLDevice target = {kDLCUDA, device};
    const DLDataType bf16 = {kDLBfloat, 16, 1};
    int64_t a_shape[] = {rows, h, r}, a_strides[] = {h * source, source, 1};
    int64_t b_shape[] = {h, dd, r}, b_strides[] = {dd * r, r, 1};
    int64_t d_shape[] = {rows, h, dd};
    int64_t d_query[] = {dd, rows * dd, 1}, d_value[] = {h * dd, dd, 1};
    DLTensor ta = {(void *)input, target, 3, bf16, a_shape, a_strides, 0};
    DLTensor tb = {(void *)bank, target, 3, bf16, b_shape, b_strides, 0};
    DLTensor td = {output, target, 3, bf16, d_shape, value_path ? d_value : d_query, 0};
    const TVMFFIAny none = {.type_index = kTVMFFINone};
    const TVMFFIAny args[] = {
        {.type_index = kTVMFFIRawStr, .v_c_str = "bhr,hdr->bhd"}, tensor(&ta), tensor(&tb), tensor(&td), none,
        {.type_index = kTVMFFIBool, .v_int64 = 0},
    };
    _Static_assert(sizeof(args) / sizeof(args[0]) == 6, "einsum takes 6 arguments");
    TVMFFIAny result = none;
    return einsum(NULL, args, 6, &result);
}

int hy4f_bf16_absorb_einsum(TVMFFISafeCallType einsum, int device, int value_path, const void *input,
                           const void *bank, void *output, int64_t rows) {
    return hy4f_bf16_absorb_einsum_heads(einsum, device, value_path, HY4F_BF16_HEADS, input, bank, output, rows);
}

int hy4f_bf16_deterministic(TVMFFISafeCallType use, TVMFFISafeCallType get) {
    if (!use || !get) return -1001;
    const TVMFFIAny on = {.type_index = kTVMFFIBool, .v_int64 = 1};
    TVMFFIAny result = {.type_index = kTVMFFINone};
    int status = use(NULL, &on, 1, &result);
    if (status) return status;
    result = (TVMFFIAny){.type_index = kTVMFFINone};
    status = get(NULL, NULL, 0, &result);
    if (status) return status;
    return result.type_index == kTVMFFIBool && result.v_int64 == 1 ? 0 : -1006;
}

int hy4f_bf16_num_sms(TVMFFISafeCallType get_num_sms, int64_t *sms) {
    if (!get_num_sms || !sms) return -1001;
    TVMFFIAny result = {.type_index = kTVMFFINone};
    const int status = get_num_sms(NULL, NULL, 0, &result);
    if (status) return status;
    if (result.type_index != kTVMFFIInt) return -1006;
    *sms = result.v_int64;
    return 0;
}
