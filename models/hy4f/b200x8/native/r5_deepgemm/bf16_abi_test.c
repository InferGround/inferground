// SPDX-License-Identifier: Apache-2.0
// Host test of bf16.c against stand-in DeepGEMM entries (no GPU): bf16_gemm_nt's (FP32 out for head
// and router, BF16 out for the indexer projection and the projections served at the checkpoint's BF16) and
// einsum's (the absorbed bmm's two paths)
// argument count, types and order, the tensors' shapes, strides, dtypes and device, the deterministic
// switch and its read-back, DeepGEMM's SM count, the BF16-out GEMM's SM-count rule, and the refusals.
#define HY4F_CAPACITY_ROWS 4096
#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "bf16.c"

static TVMFFIAny seen[8];
static DLTensor seen_tensors[4];
static int64_t seen_shapes[4][3], seen_strides[4][3];
static int32_t seen_count;
static int calls;
static char seen_expr[32];

static int fake_gemm(void *self, const TVMFFIAny *args, int32_t n, TVMFFIAny *result) {
    assert(!self && result && result->type_index == kTVMFFINone && n <= 8);
    seen_count = n;
    memcpy(seen, args, sizeof(TVMFFIAny) * (size_t)n);
    for (int i = 0; i < 4 && i < n; ++i) {
        if (args[i].type_index == kTVMFFIRawStr && i == 0) snprintf(seen_expr, sizeof seen_expr, "%s", args[i].v_c_str);
        if (args[i].type_index != kTVMFFIDLTensorPtr) continue;
        const DLTensor *t = args[i].v_ptr;
        seen_tensors[i] = *t;
        for (int dim = 0; dim < t->ndim; ++dim) { seen_shapes[i][dim] = t->shape[dim]; seen_strides[i][dim] = t->strides[dim]; }
    }
    ++calls;
    return 0;
}

static int deterministic_state, use_calls, readback_lies;

static int fake_use(void *self, const TVMFFIAny *args, int32_t n, TVMFFIAny *result) {
    assert(!self && result && n == 1 && args[0].type_index == kTVMFFIBool);
    deterministic_state = (int)args[0].v_int64;
    ++use_calls;
    return 0;
}

static int fake_get(void *self, const TVMFFIAny *args, int32_t n, TVMFFIAny *result) {
    assert(!self && n == 0 && !args);
    *result = (TVMFFIAny){.type_index = kTVMFFIBool, .v_int64 = readback_lies ? 0 : deterministic_state};
    return 0;
}

static int64_t fake_sms = 148;

static int fake_num_sms(void *self, const TVMFFIAny *args, int32_t n, TVMFFIAny *result) {
    assert(!self && n == 0 && !args);
    *result = (TVMFFIAny){.type_index = kTVMFFIInt, .v_int64 = fake_sms};
    return 0;
}

int main(void) {
    void *const a = (void *)(uintptr_t)0x1000, *const b = (void *)(uintptr_t)0x2000, *const d = (void *)(uintptr_t)0x3000;

    // Head: one row and the full step; router: 1, 16, 17 and 4096 rows.
    const int64_t cases[][2] = {{1, HY4F_BF16_HEAD_N}, {256, HY4F_BF16_HEAD_N}, {1, HY4F_BF16_ROUTER_N},
                                {16, HY4F_BF16_ROUTER_N}, {17, HY4F_BF16_ROUTER_N}, {4096, HY4F_BF16_ROUTER_N}};
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const int64_t m = cases[i][0], n = cases[i][1], k = HY4F_BF16_K;
        calls = 0;
        assert(hy4f_bf16_gemm_nt(fake_gemm, 3, a, b, d, m, n, k) == 0);
        assert(calls == 1 && seen_count == 6);
        for (int t = 0; t < 3; ++t) {
            assert(seen[t].type_index == kTVMFFIDLTensorPtr);
            assert(seen_tensors[t].device.device_type == kDLCUDA && seen_tensors[t].device.device_id == 3);
            assert(seen_tensors[t].ndim == 2 && !seen_tensors[t].byte_offset && seen_tensors[t].dtype.lanes == 1);
        }
        // a [m, k] BF16 K-major, b [n, k] BF16 K-major, d [m, n] FP32 row-major.
        assert(seen_tensors[0].data == a && seen_tensors[0].dtype.code == kDLBfloat && seen_tensors[0].dtype.bits == 16);
        assert(seen_shapes[0][0] == m && seen_shapes[0][1] == k && seen_strides[0][0] == k && seen_strides[0][1] == 1);
        assert(seen_tensors[1].data == b && seen_tensors[1].dtype.code == kDLBfloat && seen_tensors[1].dtype.bits == 16);
        assert(seen_shapes[1][0] == n && seen_shapes[1][1] == k && seen_strides[1][0] == k && seen_strides[1][1] == 1);
        assert(seen_tensors[2].data == d && seen_tensors[2].dtype.code == kDLFloat && seen_tensors[2].dtype.bits == 32);
        assert(seen_shapes[2][0] == m && seen_shapes[2][1] == n && seen_strides[2][0] == n && seen_strides[2][1] == 1);
        // c = None, compiled_dims = "", alpha = None: the call the M-invariance step's A4 made.
        assert(seen[3].type_index == kTVMFFINone);
        assert(seen[4].type_index == kTVMFFIRawStr && !strcmp(seen[4].v_c_str, ""));
        assert(seen[5].type_index == kTVMFFINone);
    }

    // The BF16-out shapes: the indexer projection (160, 6144) and the projections the revert table can serve at
    // the checkpoint's BF16 (layer 0's, a shared expert's), each a K-major A [m, k], B [n, k] and a BF16 D [m, n].
    const int64_t bf16o[][2] = {HY4F_BF16_OUT_SHAPES};
    const int64_t want[][2] = {{160, 6144},   {4096, 2048},  {2624, 6144},  {16384, 2048}, {16384, 6144},
                               {6144, 16384}, {18432, 6144}, {6144, 18432}, {4096, 6144},  {6144, 2048}};
    assert(sizeof(bf16o) == sizeof(want));
    for (size_t s = 0; s < sizeof(bf16o) / sizeof(bf16o[0]); ++s) {
        const int64_t n = bf16o[s][0], k = bf16o[s][1];
        assert(n == want[s][0] && k == want[s][1]);
        for (int64_t m = 1; m <= 4096; m *= 16) {
            calls = 0;
            assert(hy4f_bf16_gemm_nt_bf16(fake_gemm, 2, a, b, d, m, n, k) == 0);
            assert(calls == 1 && seen_count == 6);
            assert(seen_tensors[0].data == a && seen_shapes[0][0] == m && seen_shapes[0][1] == k && seen_strides[0][0] == k);
            assert(seen_tensors[0].dtype.code == kDLBfloat && seen_tensors[0].dtype.bits == 16 && seen_strides[0][1] == 1);
            assert(seen_tensors[1].data == b && seen_shapes[1][0] == n && seen_shapes[1][1] == k && seen_strides[1][0] == k);
            assert(seen_tensors[1].dtype.code == kDLBfloat && seen_tensors[1].dtype.bits == 16 && seen_strides[1][1] == 1);
            assert(seen_tensors[2].data == d && seen_tensors[2].dtype.code == kDLBfloat && seen_tensors[2].dtype.bits == 16);
            assert(seen_shapes[2][0] == m && seen_shapes[2][1] == n && seen_strides[2][0] == n && seen_strides[2][1] == 1);
            assert(seen_tensors[2].device.device_id == 2 && seen[3].type_index == kTVMFFINone);
            assert(seen[4].type_index == kTVMFFIRawStr && !strcmp(seen[4].v_c_str, "") && seen[5].type_index == kTVMFFINone);
        }
        // Over the row capacity, a misaligned operand, and the FP32-out entry: refused.
        calls = 0;
        assert(hy4f_bf16_gemm_nt_bf16(fake_gemm, 0, a, b, d, HY4F_CAPACITY_ROWS + 1, n, k) == -1001);
        assert(hy4f_bf16_gemm_nt_bf16(fake_gemm, 0, (char *)a + 2, b, d, 8, n, k) == -1001);
        assert(hy4f_bf16_gemm_nt(fake_gemm, 0, a, b, d, 8, n, k) == -1001);
        assert(calls == 0);
    }
    calls = 0;
    // The shapes are accepted as pairs only: crossed (n, k), near misses and the FP32-out shapes refuse.
    const int64_t refused[][2] = {{HY4F_BF16_ROUTER_N, HY4F_BF16_K}, {HY4F_BF16_HEAD_N, HY4F_BF16_K}, {4096, 18432},
                                  {160, 2048},  {2624, 2048},  {16384, 18432}, {18432, 18432}, {6144, 6144},
                                  {6144, 4096}, {2624, 6143},  {2048, 4096},   {18432, 2048}};
    for (size_t s = 0; s < sizeof(refused) / sizeof(refused[0]); ++s) {
        assert(hy4f_bf16_gemm_nt_bf16(fake_gemm, 0, a, b, d, 8, refused[s][0], refused[s][1]) == -1001);
    }
    assert(hy4f_bf16_gemm_nt(fake_gemm, 0, a, b, d, 8, HY4F_BF16_INDEX_N, HY4F_BF16_K) == -1001);
    assert(hy4f_bf16_gemm_nt_bf16(fake_gemm, 0, a, b, d, 0, HY4F_BF16_INDEX_N, HY4F_BF16_K) == -1001);
    assert(hy4f_bf16_gemm_nt_bf16(fake_gemm, 0, a, b, (char *)d + 2, 8, HY4F_BF16_INDEX_N, HY4F_BF16_K) == -1001);
    assert(calls == 0);

    // The absorbed bmm: einsum("bhr,hdr->bhd", A, B, D, None, use_cublaslt = false) on the engine's layouts.
    for (int path = 0; path < 2; ++path) {
        for (int64_t rows = 1; rows <= 4096; rows *= 8) {
            calls = 0;
            assert(hy4f_bf16_absorb_einsum(fake_gemm, 5, path, a, b, d, rows) == 0);
            assert(calls == 1 && seen_count == 6 && !strcmp(seen_expr, "bhr,hdr->bhd"));
            assert(seen[4].type_index == kTVMFFINone && seen[5].type_index == kTVMFFIBool && seen[5].v_int64 == 0);
            const int64_t source = path ? 512 : 256, r = path ? 512 : 192, dd = path ? 256 : 512;
            for (int t = 1; t < 4; ++t) {
                assert(seen[t].type_index == kTVMFFIDLTensorPtr && seen_tensors[t].ndim == 3);
                assert(seen_tensors[t].dtype.code == kDLBfloat && seen_tensors[t].dtype.bits == 16);
                assert(seen_tensors[t].device.device_id == 5 && !seen_tensors[t].byte_offset);
            }
            // A: the token-major input [rows, 64, r] of rows of [64, source].
            assert(seen_tensors[1].data == a && seen_shapes[1][0] == rows && seen_shapes[1][1] == 64 && seen_shapes[1][2] == r);
            assert(seen_strides[1][0] == 64 * source && seen_strides[1][1] == source && seen_strides[1][2] == 1);
            // B: the bank [64, dd, r], contiguous.
            assert(seen_tensors[2].data == b && seen_shapes[2][0] == 64 && seen_shapes[2][1] == dd && seen_shapes[2][2] == r);
            assert(seen_strides[2][0] == dd * r && seen_strides[2][1] == r && seen_strides[2][2] == 1);
            // D: query head-major [64, rows, 512] seen as [rows, 64, 512]; value token-major [rows, 64, 256].
            assert(seen_tensors[3].data == d && seen_shapes[3][0] == rows && seen_shapes[3][1] == 64 && seen_shapes[3][2] == dd);
            if (path) assert(seen_strides[3][0] == 64 * dd && seen_strides[3][1] == dd && seen_strides[3][2] == 1);
            else assert(seen_strides[3][0] == dd && seen_strides[3][1] == rows * dd && seen_strides[3][2] == 1);
        }
    }
    calls = 0;
    assert(hy4f_bf16_absorb_einsum(fake_gemm, 0, 2, a, b, d, 8) == -1001);
    assert(hy4f_bf16_absorb_einsum(fake_gemm, 0, 0, a, b, d, 0) == -1001);
    assert(hy4f_bf16_absorb_einsum(fake_gemm, 0, 1, a, b, d, 4097) == -1001);
    assert(hy4f_bf16_absorb_einsum(fake_gemm, 0, 0, (char *)a + 2, b, d, 8) == -1001);
    assert(hy4f_bf16_absorb_einsum(NULL, 0, 0, a, b, d, 8) == -1001);
    assert(hy4f_bf16_absorb_einsum(fake_gemm, 8, 0, a, b, d, 8) == -1001);
    assert(calls == 0);

    // Refusals: rows, shapes, alignment, device, null pointers.
    calls = 0;
    assert(hy4f_bf16_gemm_nt(fake_gemm, 0, a, b, d, 0, HY4F_BF16_ROUTER_N, HY4F_BF16_K) == -1001);
    assert(hy4f_bf16_gemm_nt(fake_gemm, 0, a, b, d, 4097, HY4F_BF16_ROUTER_N, HY4F_BF16_K) == -1001);
    assert(hy4f_bf16_gemm_nt(fake_gemm, 0, a, b, d, 8, 512, HY4F_BF16_K) == -1001);
    assert(hy4f_bf16_gemm_nt(fake_gemm, 0, a, b, d, 8, HY4F_BF16_HEAD_N, 7168) == -1001);
    assert(hy4f_bf16_gemm_nt(fake_gemm, 0, (char *)a + 8, b, d, 8, HY4F_BF16_ROUTER_N, HY4F_BF16_K) == -1001);
    assert(hy4f_bf16_gemm_nt(fake_gemm, 8, a, b, d, 8, HY4F_BF16_ROUTER_N, HY4F_BF16_K) == -1001);
    assert(hy4f_bf16_gemm_nt(NULL, 0, a, b, d, 8, HY4F_BF16_ROUTER_N, HY4F_BF16_K) == -1001);
    assert(hy4f_bf16_gemm_nt(fake_gemm, 0, a, b, NULL, 8, HY4F_BF16_ROUTER_N, HY4F_BF16_K) == -1001);
    assert(calls == 0);
    assert(hy4f_bf16_capacity_rows() == 4096);

    // The deterministic switch: set on and read back; a read-back that is not on is refused.
    assert(hy4f_bf16_deterministic(fake_use, fake_get) == 0 && deterministic_state == 1 && use_calls == 1);
    readback_lies = 1;
    assert(hy4f_bf16_deterministic(fake_use, fake_get) == -1006);
    readback_lies = 0;
    assert(hy4f_bf16_deterministic(NULL, fake_get) == -1001);

    // DeepGEMM's SM count.
    int64_t sms = 0;
    assert(hy4f_bf16_num_sms(fake_num_sms, &sms) == 0 && sms == 148);
    fake_sms = 84;
    assert(hy4f_bf16_num_sms(fake_num_sms, &sms) == 0 && sms == 84);
    assert(hy4f_bf16_num_sms(NULL, &sms) == -1001);

    // The BF16-out GEMM's SM-count rule: every shape at the device's count; a shared expert's fused gate/up
    // (4096, 6144) and down (6144, 2048), and only those, also at 84 (148 less the combine's 64).
    _Static_assert(HY4F_BF16_SHARED_OVERLAP_SMS == 84, "the device's 148 SMs less the combine's 64");
    const int64_t shared[][2] = {{4096, 6144}, {6144, 2048}};
    for (size_t s = 0; s < sizeof(bf16o) / sizeof(bf16o[0]); ++s) {
        const int64_t n = bf16o[s][0], k = bf16o[s][1];
        const int is_shared = (n == shared[0][0] && k == shared[0][1]) || (n == shared[1][0] && k == shared[1][1]);
        assert(hy4f_bf16_out_sms_rule(148, 148, n, k) == 0);
        assert(hy4f_bf16_out_sms_rule(84, 148, n, k) == (is_shared ? 0 : -1005));
        // Any other lowered count, and a count above the device's, is refused for every shape.
        const int64_t other[] = {0, -84, 1, 64, 83, 85, 120, 147, 149};
        for (size_t o = 0; o < sizeof(other) / sizeof(other[0]); ++o) {
            assert(hy4f_bf16_out_sms_rule(other[o], 148, n, k) == -1005);
        }
    }
    int shared_seen = 0;
    for (size_t s = 0; s < sizeof(bf16o) / sizeof(bf16o[0]); ++s) {
        shared_seen += hy4f_bf16_out_sms_rule(84, 148, bf16o[s][0], bf16o[s][1]) == 0;
    }
    assert(shared_seen == 2);
    // Crossed pairs and near misses of the two shapes, and the FP32-out shapes, are refused at 84.
    const int64_t not_shared[][2] = {{6144, 4096}, {2048, 6144}, {4096, 2048}, {6144, 6144}, {4096, 4096},
                                     {2048, 2048}, {4096, 6143}, {6144, 2049}, {HY4F_BF16_HEAD_N, HY4F_BF16_K},
                                     {HY4F_BF16_ROUTER_N, HY4F_BF16_K}};
    for (size_t s = 0; s < sizeof(not_shared) / sizeof(not_shared[0]); ++s) {
        assert(hy4f_bf16_out_sms_rule(84, 148, not_shared[s][0], not_shared[s][1]) == -1005);
        assert(hy4f_bf16_out_sms_rule(148, 148, not_shared[s][0], not_shared[s][1]) == 0);
    }
    puts("HY4F_BF16_GEMM_ABI PASS");
    return 0;
}
