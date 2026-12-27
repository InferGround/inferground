// SPDX-License-Identifier: Apache-2.0
// Host test of clamp.c against a stand-in SGLang module entry (no GPU): the argument count, types
// and values of both calls, the shapes SGLang's kernels check, that the re-viewed scale tensors
// address exactly the bytes of the GLM layers' layouts, and the refusals.
#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "clamp.c"

static void *const stream = (void *)(uintptr_t)0x80;
static TVMFFIAny seen[8];
static DLTensor seen_tensors[4];
static int64_t seen_shapes[4][3], seen_strides[4][3];
static int32_t seen_count;
static int calls, stream_sets;

static int fake_set_stream(int32_t type, int32_t device, void *s, void **previous) {
    assert(type == kDLCUDA && device == 5);
    if (previous) { assert(s == stream); *previous = (void *)(uintptr_t)0x90; }
    ++stream_sets;
    return 0;
}

static int fake_run(void *self, const TVMFFIAny *args, int32_t n, TVMFFIAny *result) {
    assert(!self && result && result->type_index == kTVMFFINone && n <= 8);
    seen_count = n;
    memcpy(seen, args, sizeof(TVMFFIAny) * (size_t)n);
    for (int i = 0; i < n && i < 4; ++i) {
        if (args[i].type_index != kTVMFFIDLTensorPtr) continue;
        const DLTensor *t = args[i].v_ptr;
        seen_tensors[i] = *t;
        for (int d = 0; d < t->ndim; ++d) { seen_shapes[i][d] = t->shape[d]; seen_strides[i][d] = t->strides ? t->strides[d] : -1; }
    }
    ++calls;
    return 0;
}

static DLTensor view(void *data, int ndim, uint8_t code, uint8_t bits, int64_t *shape, int64_t *strides) {
    return (DLTensor){data, {kDLCUDA, 5}, ndim, {code, bits, 1}, shape, strides, 0};
}

/* Offset in elements of index idx under a shape/stride pair. */
static int64_t offset(const int64_t *strides, const int64_t *idx, int ndim) {
    int64_t o = 0;
    for (int d = 0; d < ndim; ++d) o += strides[d] * idx[d];
    return o;
}

int main(void) {
    enum { E = 32, T = 1024, N = 2048, G4 = N / 512 };
    void *const in = (void *)(uintptr_t)0x1000, *const out = (void *)(uintptr_t)0x2000;
    void *const sf = (void *)(uintptr_t)0x3000, *const mask = (void *)(uintptr_t)0x4000;

    // Decode: the GLM layer's views (decode_layer.c).
    int64_t in_shape[] = {E, T, 2 * N}, in_strides[] = {T * 2 * N, 2 * N, 1};
    int64_t out_shape[] = {E, T, N}, out_strides[] = {T * N, N, 1};
    int64_t sf_shape[] = {E, T, G4}, sf_strides[] = {T * G4, 1, T};
    int64_t mask_shape[] = {E}, mask_strides[] = {1};
    DLTensor gate = view(in, 3, kDLBfloat, 16, in_shape, in_strides);
    DLTensor act = view(out, 3, kDLFloat8_e4m3fn, 8, out_shape, out_strides);
    DLTensor act_sf = view(sf, 3, kDLInt, 32, sf_shape, sf_strides);
    DLTensor masked = view(mask, 1, kDLInt, 32, mask_shape, mask_strides);
    assert(hy4f_moe_clamp_masked(fake_run, fake_set_stream, stream, &gate, &act, &act_sf, &masked) == 0);
    assert(calls == 1 && stream_sets == 2 && seen_count == 7);
    for (int i = 0; i < 4; ++i) assert(seen[i].type_index == kTVMFFIDLTensorPtr);
    assert(seen[0].v_ptr == &gate && seen[1].v_ptr == &act && seen[3].v_ptr == &masked);
    assert(seen[4].type_index == kTVMFFIInt && seen[4].v_int64 == 8);
    assert(seen[5].type_index == kTVMFFIBool && seen[5].v_int64 == 1);
    assert(seen[6].type_index == kTVMFFIFloat && seen[6].v_float64 == 10.0);
    // The scales as SGLang allocates them: (E, N / 512, T) int32, contiguous, the same data.
    assert(seen_tensors[2].data == sf && seen_tensors[2].dtype.code == kDLInt && seen_tensors[2].dtype.bits == 32);
    assert(seen_shapes[2][0] == E && seen_shapes[2][1] == G4 && seen_shapes[2][2] == T);
    assert(seen_strides[2][0] == G4 * T && seen_strides[2][1] == T && seen_strides[2][2] == 1);
    // Every (e, t, g) of the GLM view is the same int32 as (e, g, t) of SGLang's.
    for (int64_t e = 0; e < E; e += 7)
        for (int64_t t = 0; t < T; t += 31)
            for (int64_t g = 0; g < G4; ++g) {
                const int64_t glm[] = {e, t, g}, sgl[] = {e, g, t};
                assert(offset(sf_strides, glm, 3) == offset(seen_strides[2], sgl, 3));
            }
    // Refusals: another scale layout, a width not a multiple of 512, another dtype or device.
    calls = 0;
    int64_t row_major[] = {T * G4, G4, 1};
    act_sf.strides = row_major;
    assert(hy4f_moe_clamp_masked(fake_run, fake_set_stream, stream, &gate, &act, &act_sf, &masked) == -1001);
    act_sf.strides = sf_strides;
    act.dtype.code = kDLBfloat; act.dtype.bits = 16;
    assert(hy4f_moe_clamp_masked(fake_run, fake_set_stream, stream, &gate, &act, &act_sf, &masked) == -1001);
    act.dtype.code = kDLFloat8_e4m3fn; act.dtype.bits = 8;
    ++masked.device.device_id;
    assert(hy4f_moe_clamp_masked(fake_run, fake_set_stream, stream, &gate, &act, &act_sf, &masked) == -1001);
    --masked.device.device_id;
    int64_t odd_in[] = {E, T, 2 * 1024 + 256}, odd_out[] = {E, T, 1024 + 128}, odd_sf[] = {E, T, 2};
    gate.shape = odd_in; act.shape = odd_out; act_sf.shape = odd_sf;
    assert(hy4f_moe_clamp_masked(fake_run, fake_set_stream, stream, &gate, &act, &act_sf, &masked) == -1001);
    assert(calls == 0);

    // Prefill: the GLM layer's contract of r10_silu_mul_quant (scales [width / 512][pitch]).
    const int64_t rows = 4093, width = 2048, pitch = 4096;
    calls = 0;
    assert(hy4f_moe_clamp_contig(fake_run, fake_set_stream, stream, 5, in, out, sf, rows, width) == 0);
    assert(calls == 1 && seen_count == 5);
    assert(seen_tensors[0].data == in && seen_shapes[0][0] == rows && seen_shapes[0][1] == 2 * width);
    assert(seen_strides[0][0] == 2 * width && seen_strides[0][1] == 1 && seen_tensors[0].dtype.code == kDLBfloat);
    assert(seen_tensors[1].data == out && seen_shapes[1][0] == rows && seen_shapes[1][1] == width);
    assert(seen_tensors[1].dtype.code == kDLFloat8_e4m3fn);
    assert(seen_tensors[2].data == sf && seen_shapes[2][0] == rows && seen_shapes[2][1] == width / 512);
    assert(seen_strides[2][0] == 1 && seen_strides[2][1] == pitch && seen_tensors[2].dtype.code == kDLInt);
    assert(seen[3].type_index == kTVMFFIBool && seen[3].v_int64 == 1);
    assert(seen[4].type_index == kTVMFFIFloat && seen[4].v_float64 == 10.0);
    // Row r's group word w sits at w * pitch + r, as silu_quant.cu wrote it.
    for (int64_t r = 0; r < rows; r += 97)
        for (int64_t w = 0; w < width / 512; ++w) {
            const int64_t idx[] = {r, w};
            assert(offset(seen_strides[2], idx, 2) == w * pitch + r);
        }
    calls = 0;
    assert(hy4f_moe_clamp_contig(fake_run, fake_set_stream, stream, 5, in, out, sf, rows, 2048 + 256) == -1001);
    assert(hy4f_moe_clamp_contig(fake_run, fake_set_stream, stream, 5, in, out, sf, 0, width) == -1001);
    assert(hy4f_moe_clamp_contig(fake_run, fake_set_stream, stream, 5, (char *)in + 8, out, sf, rows, width) == -1001);
    assert(hy4f_moe_clamp_contig(NULL, fake_set_stream, stream, 5, in, out, sf, rows, width) == -1001);
    assert(calls == 0);
    puts("HY4F_MOE_CLAMP_ABI PASS");
    return 0;
}
