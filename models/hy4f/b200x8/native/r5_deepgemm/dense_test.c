#include <assert.h>
#include <stdio.h>
#include "dense.c"

static int calls;

static int fixture(void *handle, const TVMFFIAny *args, int32_t count, TVMFFIAny *out) {
    assert(handle == NULL && count == 12 && out->type_index == kTVMFFINone);
    const DLTensor *t[5];
    for (int i = 0; i < 5; ++i) {
        assert(args[i].type_index == kTVMFFIDLTensorPtr);
        t[i] = args[i].v_ptr;
        assert(t[i]->ndim == 2 && t[i]->device.device_type == kDLCUDA && t[i]->device.device_id == 7);
    }
    const int64_t m = t[0]->shape[0], k = t[0]->shape[1], n = t[2]->shape[0];
    assert(t[0]->dtype.code == kDLFloat8_e4m3fn && t[0]->strides[0] == k);
    assert(t[1]->dtype.code == kDLInt && t[1]->shape[0] == m && t[1]->shape[1] == k / 512);
    assert(t[1]->strides[0] == 1 && t[1]->strides[1] == ((m + 3) & ~INT64_C(3)));
    assert(t[2]->dtype.code == kDLFloat8_e4m3fn && t[2]->shape[1] == k);
    assert(t[3]->dtype.code == kDLInt && t[3]->shape[0] == n && t[3]->shape[1] == k / 512);
    assert(t[3]->strides[0] == 1 && t[3]->strides[1] == n);
    assert(t[4]->dtype.code == kDLBfloat && t[4]->shape[0] == m && t[4]->shape[1] == n);
    for (int i = 5; i < 9; ++i) assert(args[i].type_index == kTVMFFINone);
    assert(args[9].type_index == kTVMFFIRawStr && args[9].v_c_str[0] == 0);
    assert(args[10].type_index == kTVMFFIBool && !args[10].v_int64);
    assert(args[11].type_index == kTVMFFINone);
    ++calls;
    return 91;
}

static int activation_calls;
static int64_t expected_width = 2048;
static char execution_stream, original_stream, gate_up, activated;
static void *current_stream = &original_stream;

static int test_stream(int32_t type, int32_t device, void *next, void **previous) {
    assert(type == kDLCUDA && device == 7);
    if (previous) *previous = current_stream;
    current_stream = next;
    return 0;
}

static int activation(void *handle, const TVMFFIAny *args, int32_t count, TVMFFIAny *out) {
    assert(handle == NULL && count == 3 && out->type_index == kTVMFFINone);
    assert(current_stream == &execution_stream);
    for (int i = 0; i < 2; ++i) {
        assert(args[i].type_index == kTVMFFIDLTensorPtr);
        const DLTensor *t = args[i].v_ptr;
        assert(t->ndim == 2 && t->device.device_type == kDLCUDA && t->device.device_id == 7);
        assert(t->dtype.code == kDLBfloat && t->dtype.bits == 16 && t->dtype.lanes == 1);
        assert(t->shape[0] == 32 && t->shape[1] == (i ? expected_width : 2 * expected_width));
        assert(t->strides[0] == t->shape[1] && t->strides[1] == 1);
        assert(t->data == (i ? &activated : &gate_up));
    }
    assert(args[2].type_index == kTVMFFIRawStr);
    assert(args[2].v_c_str[0] == 's' && args[2].v_c_str[4] == 0);
    ++activation_calls;
    return 92;
}

int main(void) {
    char row[5] = {0};
    void *ptrs[] = {row, row+1, row+2, row+3, row+4};
    assert(r5_deepgemm_dense(fixture, ptrs, 7, 1, 576, 6144) == 91);
    assert(r5_deepgemm_dense(fixture, ptrs, 7, 3, 2624, 6144) == 91);
    assert(r5_deepgemm_dense(fixture, ptrs, 7, 32, 16384, 2048) == 91);
    assert(r5_deepgemm_dense(fixture, ptrs, 7, 64, 6144, 16384) == 91);
    assert(r5_deepgemm_dense(fixture, ptrs, 7, 65, 4096, 6144) == -1001);
    assert(r5_deepgemm_dense(fixture, ptrs, 7, 1, 575, 6144) == -1001);
    assert(r5_deepgemm_dense(fixture, ptrs, 7, 1, 576, 6145) == -1001);
    assert(calls == 4);
    assert(r5_deepgemm_bf16_silu(activation, test_stream, &execution_stream,
                                7, 32, 2048, &gate_up, &activated) == 92);
    assert(current_stream == &original_stream && activation_calls == 1);
    assert(r5_deepgemm_bf16_silu(activation, test_stream, &execution_stream,
                                7, 32, 2048, &gate_up, &gate_up) == -1001);
    assert(r5_deepgemm_bf16_silu(activation, test_stream, &execution_stream,
                                7, 32, 2049, &gate_up, &activated) == -1001);
    assert(current_stream == &original_stream && activation_calls == 1);
    /* Hy4f's dense layer activates 18432 (gate and up split) and the bound is the GEMMs'
     * 32768; a width must be a multiple of 512, which keeps the act_and_mul kernel's precondition (a
     * multiple of its 8-BF16 vector): 18440 is one, but not of 512, and is refused. */
    expected_width = 18432;
    assert(18432 % 8 == 0 && 18432 % 512 == 0);
    assert(r5_deepgemm_bf16_silu(activation, test_stream, &execution_stream,
                                7, 32, 18432, &gate_up, &activated) == 92);
    expected_width = 32768;
    assert(r5_deepgemm_bf16_silu(activation, test_stream, &execution_stream,
                                7, 32, 32768, &gate_up, &activated) == 92);
    assert(current_stream == &original_stream && activation_calls == 3);
    assert(r5_deepgemm_bf16_silu(activation, test_stream, &execution_stream,
                                7, 32, 32768 + 512, &gate_up, &activated) == -1001);
    assert(r5_deepgemm_bf16_silu(activation, test_stream, &execution_stream,
                                7, 32, 18432 + 8, &gate_up, &activated) == -1001);
    assert(activation_calls == 3);
    puts("R5_DEEPGEMM_DENSE_ABI_CPU PASS");
}
