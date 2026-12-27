/* CUDA runtime wrappers of Hy4f's vision tower library (P6): device setup, allocations, copies,
 * memsets, events and memory information, behind a C ABI so that the host program (Rust) never
 * links a CUDA library and opens the driver only by loading libhy4f_vit.so.
 *
 * Every entry returns 0 on success, a negative HY4F_VIT_RT_* code for a rejected argument, or the
 * positive cudaError_t (CUresult for the driver memset) of the failing call. `stream` is a
 * cudaStream_t. Copies to the host wait for the stream; copies from pageable host memory wait
 * for the stream too, so a caller may reuse its buffer at once.
 */
#ifndef HY4F_VIT_RT_H
#define HY4F_VIT_RT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    HY4F_VIT_RT_EINVAL = -1, /* null pointer, zero size, bad pitch */
};

struct hy4f_vit_device_info {
    int32_t device;
    int32_t sm_count;
    int32_t cc_major;
    int32_t cc_minor;
    int32_t runtime_version;
    int32_t driver_version;
    uint64_t total_bytes;
    uint64_t shared_optin_bytes;
    char name[256];
    char pci_bus_id[32];
};

/* Makes `device` current on this thread and creates its primary context (cudaFree(0)). */
int hy4f_vit_rt_init(int32_t device, struct hy4f_vit_device_info *info);

int hy4f_vit_rt_stream_create(void **stream);
int hy4f_vit_rt_stream_destroy(void *stream);
int hy4f_vit_rt_stream_sync(void *stream);

int hy4f_vit_rt_malloc(size_t bytes, void **ptr);
int hy4f_vit_rt_free(void *ptr);
int hy4f_vit_rt_mem_info(size_t *free_bytes, size_t *total_bytes);

int hy4f_vit_rt_h2d(void *dst, const void *src, size_t bytes, void *stream);
int hy4f_vit_rt_d2h(void *dst, const void *src, size_t bytes, void *stream);
/* `height` rows of `width` bytes; pitches in bytes. */
int hy4f_vit_rt_d2h_2d(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width,
                      size_t height, void *stream);
int hy4f_vit_rt_d2d_2d(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width,
                      size_t height, void *stream);
int hy4f_vit_rt_memset(void *dst, int32_t value, size_t bytes, void *stream);
/* `height` rows of `width` 16-bit values set to `value`; the pitch in bytes (cuMemsetD2D16Async). */
int hy4f_vit_rt_memset_d16_2d(void *dst, size_t pitch_bytes, uint16_t value, size_t width,
                             size_t height, void *stream);

int hy4f_vit_rt_event_create(void **event);
int hy4f_vit_rt_event_destroy(void *event);
int hy4f_vit_rt_event_record(void *event, void *stream);
int hy4f_vit_rt_event_sync(void *event);
int hy4f_vit_rt_event_elapsed(float *ms, void *start, void *end);

/* cudaGetLastError (clears it). */
int hy4f_vit_rt_last_error(void);
/* The text of a code these entries returned (CUDA's own text for CUDA codes). */
const char *hy4f_vit_rt_error_string(int32_t code);

#ifdef __cplusplus
}
#endif

#endif
