/* Calls the prebuilt SGLang W4A8 JIT producer with borrowed DLTensors. */
#include "native-megamoe-abi.h"

#include <tvm/ffi/c_api.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdio>
#include <new>

struct ig_mm_a8 {
    void* library;
    TVMFFISafeCallType invoke;
};

namespace {
thread_local char error[512];

int fail(const char* message) {
    std::snprintf(error, sizeof(error), "%s", message);
    return 1;
}

void take_ffi_error(const char* fallback) {
    TVMFFIObjectHandle raised = nullptr;
    TVMFFIErrorMoveFromRaised(&raised);
    if (!raised) {
        fail(fallback);
        return;
    }
    const auto message = TVMFFIErrorGetCellPtr(raised)->message;
    std::snprintf(error, sizeof(error), "%.*s",
                  static_cast<int>(std::min(message.size, sizeof(error) - 1)), message.data);
    TVMFFIObjectDecRef(raised);
}

bool borrow(const ds_mm_tensor& owner, int32_t device, DLTensor& tensor) {
    if (!owner.data || owner.ndim != 2) return false;
    DLDataType type{};
    switch (owner.dtype) {
        case DS_MM_BF16: type = {kDLBfloat, 16, 1}; break;
        case DS_MM_F32: type = {kDLFloat, 32, 1}; break;
        case DS_MM_I32: type = {kDLInt, 32, 1}; break;
        case DS_MM_I64: type = {kDLInt, 64, 1}; break;
        // The pinned JIT TensorMatcher accepts raw I8 backing or E4M3.
        case DS_MM_FP8_E4M3:
        case DS_MM_I8: type = {kDLInt, 8, 1}; break;
        default: return false;
    }
    tensor.data = owner.data;
    tensor.device = DLDevice{kDLCUDA, device};
    tensor.ndim = owner.ndim;
    tensor.dtype = type;
    tensor.shape = const_cast<int64_t*>(owner.sizes);
    tensor.strides = const_cast<int64_t*>(owner.strides);
    tensor.byte_offset = 0;
    return true;
}
}  // namespace

extern "C" const char* ds_mm_a8_last_error(void) { return error; }

extern "C" int ds_mm_a8_open(const char* path, ig_mm_a8** producer) {
    if (!path || !producer) return fail("Missing pinned SGLang W4A8 producer");
    *producer = nullptr;
    void* library = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!library) return fail(dlerror());
    auto invoke = reinterpret_cast<TVMFFISafeCallType>(dlsym(library, "__tvm_ffi_run"));
    if (!invoke) {
        const int rc = fail(dlerror());
        dlclose(library);
        return rc;
    }
    *producer = new (std::nothrow) ig_mm_a8{library, invoke};
    if (!*producer) {
        dlclose(library);
        return fail("Unable to allocate W4A8 producer host state");
    }
    return 0;
}

extern "C" int ds_mm_a8_predispatch(ig_mm_a8* producer, const ds_mm_tensor* hidden,
                                     const ds_mm_tensor* ids, const ds_mm_tensor* weights,
                                     const ds_mm_tensor* views, int32_t device,
                                     int32_t block_m, void* stream) {
    if (!producer || !hidden || !ids || !weights || !views || !stream || device < 0 || block_m <= 0)
        return fail("Invalid W4A8 producer launch");
    const ds_mm_tensor* values[] = {hidden, ids, weights, &views[0], &views[1],
                                    &views[2], &views[3], &views[4]};
    DLTensor tensors[8]{};
    TVMFFIAny args[9]{}, result{};
    for (int index = 0; index < 8; ++index) {
        if (!borrow(*values[index], device, tensors[index]))
            return fail("Invalid W4A8 producer tensor metadata");
        args[index].type_index = kTVMFFIDLTensorPtr;
        args[index].v_ptr = &tensors[index];
    }
    args[8].type_index = kTVMFFIInt;
    args[8].v_int64 = block_m;
    TVMFFIStreamHandle prior = nullptr;
    if (TVMFFIEnvSetStream(kDLCUDA, device, stream, &prior)) {
        take_ffi_error("Set W4A8 producer stream");
        return 1;
    }
    const int rc = producer->invoke(nullptr, args, 9, &result);
    if (rc) take_ffi_error("Pinned W4A8 producer launch failed");
    const int restored = TVMFFIEnvSetStream(kDLCUDA, device, prior, nullptr);
    if (restored && !rc) take_ffi_error("Restore W4A8 producer stream");
    if (rc || restored) return 1;
    if (result.type_index != kTVMFFINone) {
        if (result.type_index >= kTVMFFIStaticObjectBegin) TVMFFIObjectDecRef(result.v_obj);
        return fail("Pinned W4A8 producer must return no values");
    }
    return 0;
}

extern "C" void ds_mm_a8_close(ig_mm_a8* producer) {
    if (!producer) return;
    dlclose(producer->library);
    delete producer;
}
