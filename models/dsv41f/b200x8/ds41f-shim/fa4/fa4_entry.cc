// fa4_entry.cc - the C entry of libd41f_fa4.so (d41f_abi_vision_attn_fa4.h).
//
// Compiled on the machine that generates the FA4 kernels (build-fa4.sh), together with the three
// objects gen_fa4.py exports, against that machine's TVM-FFI headers; linked against its CuTe DSL
// runtime (libcute_dsl_runtime.so) and libtvm_ffi.so. Nothing here implements a DSL runtime symbol:
// the generated objects call the user's runtime, and this file only calls the generated functions.
//
// What each generated function expects is printed in its own argument check (the object's strings):
//   __call__(mQ: Tensor([n0, n1, n2], bfloat16), mK: ..., mV: ..., mO: ..., mLSE: None,
//            softmax_scale: float32, mCuSeqlensQ: Tensor([n12], int32), mCuSeqlensK: Tensor([n13], int32),
//            mSeqUsedQ: None, mSeqUsedK: None, mPageTable: None, window_size_left: None,
//            window_size_right: None, learnable_sink: None, descale_tensors: None,
//            blocksparse_tensors: None, aux_data: Tuple[None, None], num_splits_dynamic_ptr: None,
//            tile_count_semaphore: None, virtual_batch_idx_ptr: None, num_nheads_in_l2_ptr: None,
//            mCuTotalMBlocks: None, mCuTotalSplitsMBlocks: None, mBlocksToBatchIdx: None,
//            max_seqlen_q: int32)
// 25 positional TVM-FFI arguments; tensors 16-byte aligned with a unit innermost stride, aux_data an
// ffi.Array of two Nones, the CUDA stream taken from TVM-FFI's environment (TVMFFIEnvGetStream).
//
// Variant selection, flash_attn/cute/interface.py (flash-attn-4 4.0.0b36) for this call (16 heads x
// 64, bf16, varlen, non-causal, num_splits 1, tile 128 x 128): q_stage = 2 if max_seqlen_q > 128;
// use_s_ping_pong = (q_stage == 1); is_static_persistent = max_seqlen_q <= q_stage * 128. The three
// compile keys are therefore max_seqlen <= 128, <= 256 and > 256 (first seen at 16, 160 and 320 in the
// harvest), exported as flash_attn_fwd_0, _1 and _2.

#include <tvm/ffi/c_api.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <dlpack/dlpack.h>

#include <cstdio>
#include <cstring>
#include <mutex>

#include "d41f_abi_vision_attn_fa4.h"

extern "C" {
int __tvm_ffi_flash_attn_fwd_0(void *handle, const TVMFFIAny *args, int32_t num_args, TVMFFIAny *result);
int __tvm_ffi_flash_attn_fwd_1(void *handle, const TVMFFIAny *args, int32_t num_args, TVMFFIAny *result);
int __tvm_ffi_flash_attn_fwd_2(void *handle, const TVMFFIAny *args, int32_t num_args, TVMFFIAny *result);
}

namespace {

constexpr int32_t kNumArgs = 25;
constexpr int32_t kAuxDataArg = 16;
constexpr int32_t kMaxSeqlenArg = 24;

TVMFFIAny none_any() {
    TVMFFIAny a;
    std::memset(&a, 0, sizeof(a));
    a.type_index = kTVMFFINone;
    return a;
}

TVMFFIAny tensor_any(DLTensor *t) {
    TVMFFIAny a = none_any();
    a.type_index = kTVMFFIDLTensorPtr;
    a.v_ptr = t;
    return a;
}

TVMFFIAny float_any(double v) {
    TVMFFIAny a = none_any();
    a.type_index = kTVMFFIFloat;
    a.v_float64 = v;
    return a;
}

TVMFFIAny int_any(int64_t v) {
    TVMFFIAny a = none_any();
    a.type_index = kTVMFFIInt;
    a.v_int64 = v;
    return a;
}

// Moves the raised TVM-FFI error into err.
void take_error(const char *where, char *err, size_t err_len) {
    TVMFFIObjectHandle e = nullptr;
    TVMFFIErrorMoveFromRaised(&e);
    if (e == nullptr) {
        std::snprintf(err, err_len, "%s failed (no error raised)", where);
        return;
    }
    const TVMFFIErrorCell *cell = reinterpret_cast<const TVMFFIErrorCell *>(reinterpret_cast<const char *>(e) + sizeof(TVMFFIObject));
    std::snprintf(err, err_len, "%s: %.*s: %.*s", where, static_cast<int>(cell->kind.size), cell->kind.data,
                  static_cast<int>(cell->message.size), cell->message.data);
    TVMFFIObjectDecRef(e);
}

// ffi.Array(None, None), the generated function's aux_data.
int new_aux_data(TVMFFIAny *out, char *err, size_t err_len) {
    static std::once_flag once;
    static TVMFFIObjectHandle ctor = nullptr;
    std::call_once(once, [] {
        const char name[] = "ffi.Array";
        TVMFFIByteArray n{name, sizeof(name) - 1};
        if (TVMFFIFunctionGetGlobal(&n, &ctor) != 0) {
            ctor = nullptr;
        }
    });
    if (ctor == nullptr) {
        std::snprintf(err, err_len, "TVM-FFI global ffi.Array not found");
        return -1;
    }
    TVMFFIAny items[2] = {none_any(), none_any()};
    *out = none_any();
    if (TVMFFIFunctionCall(ctor, items, 2, out) != 0) {
        take_error("ffi.Array(None, None)", err, err_len);
        return -1;
    }
    return 0;
}

DLTensor rows3(void *data, int64_t *shape, int64_t *strides, int32_t device) {
    DLTensor t;
    std::memset(&t, 0, sizeof(t));
    t.data = data;
    t.device = DLDevice{kDLCUDA, device};
    t.ndim = 3;
    t.dtype = DLDataType{kDLBfloat, 16, 1};
    t.shape = shape;
    t.strides = strides;
    t.byte_offset = 0;
    return t;
}

}  // namespace

extern "C" int32_t d41f_fa4_abi_version(void) { return D41F_FA4_ABI_VERSION; }

extern "C" int32_t d41f_fa4_variant(int32_t max_seqlen) {
    if (max_seqlen < 1) {
        return -1;
    }
    if (max_seqlen <= 128) {
        return 0;
    }
    return max_seqlen <= 256 ? 1 : 2;
}

extern "C" int32_t d41f_fa4_varlen_fwd(const d41f_fa4_args *a, char *err, size_t err_len) {
    if (a == nullptr || err == nullptr || err_len == 0) {
        return -1;
    }
    err[0] = '\0';
    const int32_t variant = d41f_fa4_variant(a->max_seqlen);
    if (variant < 0 || a->num_heads != 16 || a->head_dim != 64 || a->total < 1 || a->batch < 1) {
        std::snprintf(err, err_len, "unsupported call: heads %d, head_dim %d, total %lld, batch %lld, max_seqlen %d",
                      a->num_heads, a->head_dim, static_cast<long long>(a->total), static_cast<long long>(a->batch),
                      a->max_seqlen);
        return -1;
    }
    int64_t q_shape[3] = {a->total, a->num_heads, a->head_dim};
    int64_t q_strides[3] = {a->q_row_stride, a->head_dim, 1};
    int64_t k_strides[3] = {a->k_row_stride, a->head_dim, 1};
    int64_t v_strides[3] = {a->v_row_stride, a->head_dim, 1};
    int64_t o_strides[3] = {a->out_row_stride, a->head_dim, 1};
    DLTensor q = rows3(a->q, q_shape, q_strides, a->device);
    DLTensor k = rows3(a->k, q_shape, k_strides, a->device);
    DLTensor v = rows3(a->v, q_shape, v_strides, a->device);
    DLTensor o = rows3(a->out, q_shape, o_strides, a->device);
    int64_t cu_shape[1] = {a->batch + 1};
    int64_t cu_strides[1] = {1};
    DLTensor cu;
    std::memset(&cu, 0, sizeof(cu));
    cu.data = a->cu_seqlens;
    cu.device = DLDevice{kDLCUDA, a->device};
    cu.ndim = 1;
    cu.dtype = DLDataType{kDLInt, 32, 1};
    cu.shape = cu_shape;
    cu.strides = cu_strides;

    TVMFFIAny aux;
    if (new_aux_data(&aux, err, err_len) != 0) {
        return -1;
    }
    TVMFFIAny args[kNumArgs];
    for (int32_t i = 0; i < kNumArgs; ++i) {
        args[i] = none_any();
    }
    args[0] = tensor_any(&q);
    args[1] = tensor_any(&k);
    args[2] = tensor_any(&v);
    args[3] = tensor_any(&o);
    // args[4] mLSE: None
    args[5] = float_any(a->softmax_scale);
    args[6] = tensor_any(&cu);
    args[7] = tensor_any(&cu);
    // args[8..15]: mSeqUsedQ, mSeqUsedK, mPageTable, window_size_left, window_size_right,
    // learnable_sink, descale_tensors, blocksparse_tensors: None
    args[kAuxDataArg] = aux;
    // args[17..23]: num_splits_dynamic_ptr ... mBlocksToBatchIdx: None
    args[kMaxSeqlenArg] = int_any(a->max_seqlen);

    TVMFFIStreamHandle previous = nullptr;
    if (TVMFFIEnvSetStream(kDLCUDA, a->device, a->stream, &previous) != 0) {
        take_error("TVMFFIEnvSetStream", err, err_len);
        if (aux.type_index >= kTVMFFIStaticObjectBegin) TVMFFIObjectDecRef(aux.v_obj);
        return -1;
    }
    TVMFFIAny result = none_any();
    int rc = 0;
    switch (variant) {
        case 0: rc = __tvm_ffi_flash_attn_fwd_0(nullptr, args, kNumArgs, &result); break;
        case 1: rc = __tvm_ffi_flash_attn_fwd_1(nullptr, args, kNumArgs, &result); break;
        default: rc = __tvm_ffi_flash_attn_fwd_2(nullptr, args, kNumArgs, &result); break;
    }
    if (rc != 0) {
        char where[64];
        std::snprintf(where, sizeof(where), "flash_attn_fwd_%d", variant);
        take_error(where, err, err_len);
    }
    TVMFFIEnvSetStream(kDLCUDA, a->device, previous, nullptr);
    if (aux.type_index >= kTVMFFIStaticObjectBegin) TVMFFIObjectDecRef(aux.v_obj);
    if (result.type_index >= kTVMFFIStaticObjectBegin) TVMFFIObjectDecRef(result.v_obj);
    return rc == 0 ? 0 : -1;
}
