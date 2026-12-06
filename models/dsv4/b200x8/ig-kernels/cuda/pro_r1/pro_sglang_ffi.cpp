// SPDX-License-Identifier: Apache-2.0
// R2 D-4a: generic caller for SGLang's pinned JIT modules (see the header).
#include "pro_sglang_ffi.h"

#include <tvm/ffi/c_api.h>
#include <tvm/ffi/extra/c_env_api.h>

#include <algorithm>
#include <cstdio>
#include <dlfcn.h>
#include <new>
#include <string>
#include <vector>

struct ig_sgl_ffi_fn {
    void* library;
    TVMFFISafeCallType invoke;
};

namespace {

thread_local char g_error[1024];

int fail(const char* message) {
    std::snprintf(g_error, sizeof(g_error), "%s", message);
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
    std::snprintf(g_error, sizeof(g_error), "%.*s",
                  static_cast<int>(std::min(message.size, sizeof(g_error) - 1)), message.data);
    TVMFFIObjectDecRef(raised);
}

}  // namespace

extern "C" const char* ds_sgl_ffi_last_error(void) { return g_error; }

extern "C" int ds_sgl_ffi_open(const char* module_path, const char* function, ig_sgl_ffi_fn** out) {
    if (!out) return fail("missing output handle");
    *out = nullptr;
    if (!module_path || !*module_path || !function || !*function) return fail("missing module path or function");
    void* library = dlopen(module_path, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!library) return fail(dlerror());
    const std::string symbol = std::string("__tvm_ffi_") + function;
    auto invoke = reinterpret_cast<TVMFFISafeCallType>(dlsym(library, symbol.c_str()));
    if (!invoke) {
        const int rc = fail(dlerror());
        dlclose(library);
        return rc;
    }
    *out = new (std::nothrow) ig_sgl_ffi_fn{library, invoke};
    if (*out) return 0;
    dlclose(library);
    return fail("out of memory");
}

extern "C" int ds_sgl_ffi_call(ig_sgl_ffi_fn* fn, int32_t device, const ig_sgl_ffi_arg* args, int32_t count,
                               void* stream) {
    if (!fn) return fail("missing function handle");
    if (count < 0 || (count > 0 && !args)) return fail("bad argument list");
    std::vector<DLTensor> tensors(static_cast<size_t>(count));
    std::vector<TVMFFIAny> packed(static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        const auto& a = args[i];
        auto& p = packed[i];
        p = TVMFFIAny{};
        switch (a.kind) {
            case DS_SGL_FFI_NONE:
                p.type_index = kTVMFFINone;
                break;
            case DS_SGL_FFI_TENSOR: {
                const auto& t = a.tensor;
                if (t.ndim < 0 || t.ndim > DS_SGL_FFI_MAX_DIMS) return fail("tensor rank out of range");
                if (t.device_type != kDLCPU && t.device_type != kDLCUDA) return fail("tensor device must be host or CUDA");
                tensors[i] = DLTensor{
                    t.data,
                    DLDevice{static_cast<DLDeviceType>(t.device_type), t.device_type == kDLCUDA ? device : 0},
                    t.ndim,
                    DLDataType{t.dtype_code, t.dtype_bits, t.dtype_lanes},
                    const_cast<int64_t*>(t.shape),
                    const_cast<int64_t*>(t.strides),
                    t.byte_offset,
                };
                p.type_index = kTVMFFIDLTensorPtr;
                p.v_ptr = &tensors[i];
                break;
            }
            case DS_SGL_FFI_INT:
                p.type_index = kTVMFFIInt;
                p.v_int64 = a.i;
                break;
            case DS_SGL_FFI_FLOAT:
                p.type_index = kTVMFFIFloat;
                p.v_float64 = a.f;
                break;
            case DS_SGL_FFI_BOOL:
                p.type_index = kTVMFFIBool;
                p.v_int64 = a.i != 0;
                break;
            default:
                return fail("unknown argument kind");
        }
    }
    TVMFFIStreamHandle prior = nullptr;
    if (TVMFFIEnvSetStream(kDLCUDA, device, stream, &prior)) {
        take_ffi_error("set SGLang module stream");
        return 1;
    }
    TVMFFIAny result{};
    const int rc = fn->invoke(nullptr, packed.data(), count, &result);
    if (rc) take_ffi_error("SGLang module call failed");
    const int restored = TVMFFIEnvSetStream(kDLCUDA, device, prior, nullptr);
    if (restored && !rc) take_ffi_error("restore SGLang module stream");
    if (rc || restored) return 1;
    if (result.type_index != kTVMFFINone) {
        if (result.type_index >= kTVMFFIStaticObjectBegin) TVMFFIObjectDecRef(result.v_obj);
        return fail("SGLang function returned a value; only enqueue-only functions are graph-safe");
    }
    return 0;
}

extern "C" void ds_sgl_ffi_close(ig_sgl_ffi_fn* fn) {
    if (!fn) return;
    dlclose(fn->library);
    delete fn;
}
