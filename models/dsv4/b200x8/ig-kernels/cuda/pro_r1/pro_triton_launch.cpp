// SPDX-License-Identifier: Apache-2.0
// R2 D-4a: driver-API launcher for SGLang's pinned Triton cubins (see header).
#include "pro_triton_launch.h"

#include <cuda.h>

#include <cstdio>
#include <new>
#include <vector>

struct ig_pro_triton_kernel {
    CUmodule module;
    CUfunction function;
    uint32_t shared_bytes;
};

namespace {

thread_local char g_error[512];

int fail(const char* message, CUresult status = CUDA_SUCCESS) {
    const char* name = nullptr;
    if (status != CUDA_SUCCESS) cuGetErrorName(status, &name);
    std::snprintf(g_error, sizeof(g_error), "%s%s%s", message, name ? ": " : "", name ? name : "");
    return status == CUDA_SUCCESS ? 1 : static_cast<int>(status);
}

}  // namespace

extern "C" const char* ds_pro_triton_last_error(void) { return g_error; }

extern "C" int ds_pro_triton_open(ig_pro_triton_kernel** out, int device, const void* cubin, uint64_t bytes,
                                  const char* name, uint32_t shared_bytes) {
    if (!out || !cubin || bytes == 0 || !name) return fail("invalid Triton cubin arguments");
    *out = nullptr;
    CUdevice dev{};
    if (auto s = cuDeviceGet(&dev, device); s != CUDA_SUCCESS) return fail("cuDeviceGet", s);
    CUcontext primary{};
    if (auto s = cuDevicePrimaryCtxRetain(&primary, dev); s != CUDA_SUCCESS) return fail("primary context", s);
    CUcontext current{};
    cuCtxGetCurrent(&current);
    if (current != primary) {
        cuDevicePrimaryCtxRelease(dev);
        return fail("the caller's current context is not the device primary context");
    }
    cuDevicePrimaryCtxRelease(dev);
    auto* kernel = new (std::nothrow) ig_pro_triton_kernel{};
    if (!kernel) return fail("out of memory");
    if (auto s = cuModuleLoadData(&kernel->module, cubin); s != CUDA_SUCCESS) {
        delete kernel;
        return fail("cuModuleLoadData", s);
    }
    if (auto s = cuModuleGetFunction(&kernel->function, kernel->module, name); s != CUDA_SUCCESS) {
        cuModuleUnload(kernel->module);
        delete kernel;
        return fail("cuModuleGetFunction", s);
    }
    kernel->shared_bytes = shared_bytes;
    if (shared_bytes > 48 * 1024) {
        if (auto s = cuFuncSetAttribute(kernel->function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                        static_cast<int>(shared_bytes));
            s != CUDA_SUCCESS) {
            cuModuleUnload(kernel->module);
            delete kernel;
            return fail("dynamic shared memory attribute", s);
        }
    }
    *out = kernel;
    return 0;
}

extern "C" int ds_pro_triton_launch(const ig_pro_triton_kernel* kernel, const uint32_t grid[3], uint32_t block_x,
                                    void* const* params, uint32_t count, void* stream) {
    if (!kernel || !grid || (count && !params) || block_x == 0) return fail("invalid Triton launch arguments");
    // Triton 3.8: runtime params, then global_scratch and profile_scratch.
    void* scratch[2] = {nullptr, nullptr};
    std::vector<void*> args(params, params + count);
    args.push_back(&scratch[0]);
    args.push_back(&scratch[1]);
    const auto s = cuLaunchKernel(kernel->function, grid[0], grid[1], grid[2], block_x, 1, 1,
                                  kernel->shared_bytes, static_cast<CUstream>(stream), args.data(), nullptr);
    if (s != CUDA_SUCCESS) return fail("cuLaunchKernel", s);
    return 0;
}

extern "C" void ds_pro_triton_close(ig_pro_triton_kernel* kernel) {
    if (!kernel) return;
    cuModuleUnload(kernel->module);
    delete kernel;
}
