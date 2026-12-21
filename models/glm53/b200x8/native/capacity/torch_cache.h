/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GLM53_TORCH_CACHE_H
#define GLM53_TORCH_CACHE_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* The libtorch caching allocator after weight loading. The weight packs run ATen operators, whose temporaries stay
 * in the allocator's cache when they are freed; nothing after start-up is as large.
 *
 * glm53_torch_cache_return: the allocator returns its cached, unused blocks to the driver (emptyCache), then takes
 * and frees, on `stream`, one large segment of `large_bytes` (more than 1 MiB: the large pool) and `small_bytes` in
 * 1 MiB small-pool blocks (a whole number of them, 1 to 64). They stay cached on that stream for the tensors later
 * allocated there (DeepEP's per-round tensors on the rank stream). The peaks restart from what is then held.
 * reserved[3]: the allocator's reserved bytes on `device` before, after emptyCache and after the reserve.
 *
 * glm53_torch_cache_stats: values[4] = reserved bytes (held from the driver, in use or cached), their peak,
 * allocated bytes (live blocks), their peak; the peaks since the last return. Reads only.
 *
 * Both: 0, -1001 refused (device or stream of another device, a size or pointer out of range), -1007 the allocator
 * threw (no device state or out of memory); whatever the reserve had taken is freed again. */
int glm53_torch_cache_return(int device, void *stream, int64_t large_bytes, int64_t small_bytes, int64_t *reserved);
int glm53_torch_cache_stats(int device, int64_t *values);

#ifdef __cplusplus
}
#endif
#endif
