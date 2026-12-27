// C ABI over SGLang's HiCache device<->host KV transfer kernels.
//
// Every entry point enqueues work on the caller's stream and returns 0 on
// success or a negative IG_KVIO_E* code; ig_kvio_last_error() describes the
// last failure on the calling thread. Nothing throws across this boundary.
//
// Buffers: "device" pointers are device addresses; host buffers must be
// pinned and mapped, and are passed as their device-accessible address.
// Index arrays (int32 or int64 row numbers) live in device memory.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DS_KVIO_OK 0
#define DS_KVIO_EINVAL -1      /* bad shape, stride, alignment or index width */
#define DS_KVIO_EUNSUPPORTED -2 /* no kernel serves this row size on this device */
#define DS_KVIO_ECUDA -3       /* a CUDA call failed */

#define DS_KVIO_KERNEL_NONE 0
#define DS_KVIO_KERNEL_TMA 1
#define DS_KVIO_KERNEL_REGISTER 2

/* One layer: copy `length` rows src[indices_src[i]] -> dst[indices_dst[i]].
 * `v_*` NULL: single buffer (MLA). Strides are bytes between rows. */
typedef struct {
  void* k_dst;
  void* v_dst;
  const void* k_src;
  const void* v_src;
  const void* indices_dst;
  const void* indices_src;
  int32_t index_bits; /* 32 or 64 */
  int64_t dst_stride_bytes;
  int64_t src_stride_bytes;
  int64_t row_bytes;  /* bytes copied per row (per K or V) */
  int64_t src_rows;   /* rows addressable in the source buffer; 0 = unknown */
  uint32_t length;
  uint32_t page_size; /* tokens per page; 0 = caller unaware of paging */
} ig_kvio_one_layer_t;

/* All layers: per-layer base pointers come from device arrays of
 * `num_layers` uint64 addresses. `v_*` NULL: single buffer (MLA). */
typedef struct {
  const void* k_ptrs_dst;
  const void* v_ptrs_dst;
  const void* k_ptrs_src;
  const void* v_ptrs_src;
  const void* indices_dst;
  const void* indices_src;
  int32_t index_bits;
  int64_t dst_stride_bytes;
  int64_t src_stride_bytes;
  int64_t row_bytes;
  uint32_t length;
  uint32_t num_layers;
  uint32_t page_size;
} ig_kvio_all_layer_t;

/* Whole-item copies (sgl-kernel's warp-per-item `transfer_kernel_impl`), for
 * pools moved as whole pages of any size (a multiple of 8 bytes): one warp
 * copies each item across `num_layers` layers starting at `start_layer`.
 * How each side's address of (layer, item) is formed: */
#define DS_KVIO_ADDR_LAYER_FIRST 0 /* base + layer * layout_dim + item * item_bytes */
#define DS_KVIO_ADDR_PAGE_FIRST 1  /* base + item * layout_dim + layer * item_bytes */
#define DS_KVIO_ADDR_TABLE 2       /* table[layer] + item * item_bytes (device uint64 table) */

typedef struct {
  int32_t src_addr; /* IG_KVIO_ADDR_* */
  int32_t dst_addr;
  const void* src_k; /* base pointer, or the uint64 table for DS_KVIO_ADDR_TABLE */
  const void* src_v; /* NULL on both sides: single buffer (MLA) */
  void* dst_k;
  void* dst_v;
  const int64_t* src_indices; /* device, `num_items` item ids */
  const int64_t* dst_indices;
  int64_t num_items;
  int64_t item_bytes;
  int64_t start_layer;
  int64_t num_layers;
  int64_t src_layout_dim; /* bytes; unused for DS_KVIO_ADDR_TABLE */
  int64_t dst_layout_dim;
} ig_kvio_items_t;

int ig_kvio_transfer_items(const ig_kvio_items_t* p, void* stream);

/* Which kernel serves `row_bytes` rows on `device` (SGLang's dispatch):
 * IG_KVIO_KERNEL_{TMA,REGISTER,NONE}, or a negative error. */
int ig_kvio_kernel_for(int64_t row_bytes, uint32_t page_size, int device);

int ig_kvio_transfer_one_layer(const ig_kvio_one_layer_t* p, void* stream);
int ig_kvio_transfer_all_layer(const ig_kvio_all_layer_t* p, void* stream);

/* Row sizes the register kernel was instantiated for at build time. */
int ig_kvio_register_row_bytes(int64_t* out, int capacity);

/* NUL-terminated description of the calling thread's last failure. */
const char* ig_kvio_last_error(void);

#ifdef __cplusplus
}
#endif
