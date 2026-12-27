/* CUDA runtime wrappers of Hy4f's vision tower library (P6); see vit_rt.h. */
#include "vit_rt.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <string.h>

/* A driver failure is reported as this offset plus the CUresult, so that one code space holds
 * both (cudaError_t values stay below it). */
#define DRIVER_OFFSET 100000

static int rt(cudaError_t e) { return (int)e; }

int hy4f_vit_rt_init(int32_t device, struct hy4f_vit_device_info *info) {
    if (device < 0 || !info) return HY4F_VIT_RT_EINVAL;
    memset(info, 0, sizeof(*info));
    cudaError_t e = cudaSetDevice(device);
    if (e == cudaSuccess) e = cudaFree(0);
    if (e != cudaSuccess) return rt(e);
    struct cudaDeviceProp prop;
    e = cudaGetDeviceProperties(&prop, device);
    if (e != cudaSuccess) return rt(e);
    int optin = 0, runtime = 0, driver = 0;
    if ((e = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device)) != cudaSuccess)
        return rt(e);
    if ((e = cudaRuntimeGetVersion(&runtime)) != cudaSuccess) return rt(e);
    if ((e = cudaDriverGetVersion(&driver)) != cudaSuccess) return rt(e);
    info->device = device;
    info->sm_count = prop.multiProcessorCount;
    info->cc_major = prop.major;
    info->cc_minor = prop.minor;
    info->runtime_version = runtime;
    info->driver_version = driver;
    info->total_bytes = (uint64_t)prop.totalGlobalMem;
    info->shared_optin_bytes = (uint64_t)optin;
    memcpy(info->name, prop.name, sizeof(info->name) - 1);
    if (cudaDeviceGetPCIBusId(info->pci_bus_id, (int)sizeof(info->pci_bus_id), device) != cudaSuccess)
        info->pci_bus_id[0] = 0;
    return 0;
}

int hy4f_vit_rt_stream_create(void **stream) {
    if (!stream) return HY4F_VIT_RT_EINVAL;
    cudaStream_t s = NULL;
    cudaError_t e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    *stream = e == cudaSuccess ? (void *)s : NULL;
    return rt(e);
}

int hy4f_vit_rt_stream_destroy(void *stream) {
    return stream ? rt(cudaStreamDestroy((cudaStream_t)stream)) : HY4F_VIT_RT_EINVAL;
}

int hy4f_vit_rt_stream_sync(void *stream) {
    return stream ? rt(cudaStreamSynchronize((cudaStream_t)stream)) : HY4F_VIT_RT_EINVAL;
}

int hy4f_vit_rt_malloc(size_t bytes, void **ptr) {
    if (!ptr || !bytes) return HY4F_VIT_RT_EINVAL;
    *ptr = NULL;
    return rt(cudaMalloc(ptr, bytes));
}

int hy4f_vit_rt_free(void *ptr) { return ptr ? rt(cudaFree(ptr)) : 0; }

int hy4f_vit_rt_mem_info(size_t *free_bytes, size_t *total_bytes) {
    if (!free_bytes || !total_bytes) return HY4F_VIT_RT_EINVAL;
    return rt(cudaMemGetInfo(free_bytes, total_bytes));
}

static int copy(void *dst, const void *src, size_t bytes, enum cudaMemcpyKind kind, void *stream) {
    if (!dst || !src || !bytes || !stream) return HY4F_VIT_RT_EINVAL;
    cudaError_t e = cudaMemcpyAsync(dst, src, bytes, kind, (cudaStream_t)stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize((cudaStream_t)stream);
    return rt(e);
}

int hy4f_vit_rt_h2d(void *dst, const void *src, size_t bytes, void *stream) {
    return copy(dst, src, bytes, cudaMemcpyHostToDevice, stream);
}

int hy4f_vit_rt_d2h(void *dst, const void *src, size_t bytes, void *stream) {
    return copy(dst, src, bytes, cudaMemcpyDeviceToHost, stream);
}

int hy4f_vit_rt_d2h_2d(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width,
                      size_t height, void *stream) {
    if (!dst || !src || !width || !height || dpitch < width || spitch < width || !stream)
        return HY4F_VIT_RT_EINVAL;
    cudaError_t e = cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyDeviceToHost,
                                      (cudaStream_t)stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize((cudaStream_t)stream);
    return rt(e);
}

int hy4f_vit_rt_d2d_2d(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width,
                      size_t height, void *stream) {
    if (!dst || !src || !width || !height || dpitch < width || spitch < width || !stream)
        return HY4F_VIT_RT_EINVAL;
    return rt(cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyDeviceToDevice,
                                (cudaStream_t)stream));
}

int hy4f_vit_rt_memset(void *dst, int32_t value, size_t bytes, void *stream) {
    if (!dst || !bytes || !stream) return HY4F_VIT_RT_EINVAL;
    return rt(cudaMemsetAsync(dst, value, bytes, (cudaStream_t)stream));
}

int hy4f_vit_rt_memset_d16_2d(void *dst, size_t pitch_bytes, uint16_t value, size_t width,
                             size_t height, void *stream) {
    if (!dst || !width || !height || pitch_bytes < 2 * width || pitch_bytes % 2 || (uintptr_t)dst % 2 ||
        !stream)
        return HY4F_VIT_RT_EINVAL;
    CUresult r = cuMemsetD2D16Async((CUdeviceptr)(uintptr_t)dst, pitch_bytes, value, width, height,
                                    (CUstream)stream);
    return r == CUDA_SUCCESS ? 0 : DRIVER_OFFSET + (int)r;
}

int hy4f_vit_rt_event_create(void **event) {
    if (!event) return HY4F_VIT_RT_EINVAL;
    cudaEvent_t e = NULL;
    cudaError_t r = cudaEventCreate(&e);
    *event = r == cudaSuccess ? (void *)e : NULL;
    return rt(r);
}

int hy4f_vit_rt_event_destroy(void *event) {
    return event ? rt(cudaEventDestroy((cudaEvent_t)event)) : HY4F_VIT_RT_EINVAL;
}

int hy4f_vit_rt_event_record(void *event, void *stream) {
    if (!event || !stream) return HY4F_VIT_RT_EINVAL;
    return rt(cudaEventRecord((cudaEvent_t)event, (cudaStream_t)stream));
}

int hy4f_vit_rt_event_sync(void *event) {
    return event ? rt(cudaEventSynchronize((cudaEvent_t)event)) : HY4F_VIT_RT_EINVAL;
}

int hy4f_vit_rt_event_elapsed(float *ms, void *start, void *end) {
    if (!ms || !start || !end) return HY4F_VIT_RT_EINVAL;
    return rt(cudaEventElapsedTime(ms, (cudaEvent_t)start, (cudaEvent_t)end));
}

int hy4f_vit_rt_last_error(void) { return rt(cudaGetLastError()); }

const char *hy4f_vit_rt_error_string(int32_t code) {
    if (code == 0) return "success";
    if (code == HY4F_VIT_RT_EINVAL) return "invalid argument (rejected before any CUDA call)";
    if (code < 0) return "rejected argument";
    if (code >= DRIVER_OFFSET) {
        const char *s = NULL;
        return cuGetErrorString((CUresult)(code - DRIVER_OFFSET), &s) == CUDA_SUCCESS && s ? s
                                                                                         : "CUDA driver error";
    }
    return cudaGetErrorString((cudaError_t)code);
}
