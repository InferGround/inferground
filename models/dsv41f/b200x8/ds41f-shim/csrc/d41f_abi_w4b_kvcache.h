/* d41f_abi_w4b_kvcache.h - "kvcache" operator group.
 *
 * Group rules (on top of the d41f_abi_w4.h contract):
 *   - masks are dtype 6 (u8, values exactly 0 or 1);
 *   - factory parameters become runtime scalars and are validated against the
 *     descriptors before the first write, so a rejected call writes nothing;
 *   - copy the ABI/dtype/layout decisions the earlier groups settled (see
 *     csrc/d41f_abi_w4a_idx.h for the house style) instead of inventing new ones.
 *
 */
#ifndef D41F_ABI_W4B_KVCACHE_H
#define D41F_ABI_W4B_KVCACHE_H

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* One entry per upstream `@tilelang.jit` factory in the three modules:
 *   load_paged_kv_cache.py  load_paged_kv_cache_tl -> d41f_load_paged_kv_cache
 *   store_kv_cache.py       store_kv_cache_tl      -> d41f_store_kv_cache
 *   state_cache.py          select_state_slice_tl  -> d41f_select_state_slice
 *   state_cache.py          load_state_to_cache_tl -> d41f_load_state_to_cache
 * `store_kv_cache.py::_amax_to_ue8m0_scales` is a `T.macro` inlined into
 * `_store_kv_cache`, not a factory, so it gets no entry of its own; its
 * arithmetic lives inside d41f_store_kv_cache (see the .cpp).
 *
 * Scalar summary (the same reasoning for every entry below):
 *   - `block_size` / `feature_dim` / `num_layers` / `block_size_*` are the
 *     TileLang factory arguments. They repeat numbers the descriptors already
 *     carry, so they are passed as plain int32 and validated against the
 *     descriptor shapes and strides before anything is written;
 *   - the KVCacheFormat factory argument is a whole layout, not a number, so it
 *     is decomposed into `mode`, `sf_format` and `group_size` (codes below);
 *   - `vec` and `threads` (state_cache.load_state_to_cache_tl) only pick the
 *     device grid and never change which elements are touched, so they are not
 *     ABI scalars; the CUDA backing keeps them as its own dispatch detail.
 *
 * fp4 (e2m1) caches are out of scope for this group: their value layout packs
 * two 4-bit elements per byte while `d41f_tensor::stride` counts elements, and
 * the upstream fp4 path additionally freezes the value page strides at JIT time
 * (`fp4_value_block_stride` / `fp4_value_stride` / `fp4_scale_stride` are Python
 * constants, which leaves the `stride_kvcache_*` dynamic symbols unused there).
 * An fp4 layout is rejected with D41F_ERR_UNSUPPORTED instead of being
 * mis-addressed.
 */

/* load_paged_kv_cache_tl layout modes, derived from KVCacheFormat:
 *   is_plain_bf16 = not quantized                      -> D41F_KVCACHE_LOAD_BF16
 *   is_index      = quantized and not do_cast          -> D41F_KVCACHE_LOAD_INDEX
 *   do_cast       = quantized and do_cast (dequantize) -> D41F_KVCACHE_LOAD_DEQUANT
 */
#define D41F_KVCACHE_LOAD_BF16 0
#define D41F_KVCACHE_LOAD_INDEX 1
#define D41F_KVCACHE_LOAD_DEQUANT 2

/* store_kv_cache_tl layout modes:
 *   not is_quantized -> D41F_KVCACHE_STORE_BF16
 *   is_quantized     -> D41F_KVCACHE_STORE_FP8
 */
#define D41F_KVCACHE_STORE_BF16 0
#define D41F_KVCACHE_STORE_FP8 1

/* KVCacheFormat.sf_format. `e4m3` only occurs on the fp4 path upstream
 * (store_kv_cache asserts `sf_format != "e4m3" or (is_fp4 and elements_per_sf ==
 * 16)`), so this group accepts it only where it needs no interpretation: as an
 * opaque one-byte scale in D41F_KVCACHE_LOAD_INDEX.
 */
#define D41F_KVCACHE_SF_UE8M0 0
#define D41F_KVCACHE_SF_E4M3 1
#define D41F_KVCACHE_SF_FP32 2

/* load_paged_kv_cache.py::load_paged_kv_cache_tl(layout, block_size, fp4_*)
 *
 * Gathers compact ranges out of a paged cache into a dense tensor.
 * `load_segments[s] = (src_block_id, src_begin, src_end, dst_offset)`: for every
 * page offset `p` in `[src_begin, src_end)` with `p < block_size`,
 * `kv[dst_offset + p - src_begin] = f(kv_cache_value[src_block_id], p)`.
 * `src_block_id == -1` writes zeros (a hole in the block table).
 *
 *   load_segments    [num_segments,4] i32, contiguous.
 *   kv               [total_k, output_dim], contiguous. `output_dim` equals the
 *                    cache value page width in every mode, but the dtype says
 *                    what the copy does:
 *                      BF16    -> bf16, plain copy;
 *                      INDEX   -> same dtype as kv_cache_value, plain copy;
 *                      DEQUANT -> bf16, value * scale.
 *   kv_sf            written by INDEX only; 1-D [total_k] when the scale row has
 *                    a single element, else [total_k, sf_dim]; same dtype and
 *                    row width as kv_cache_sf. May be null in BF16/DEQUANT,
 *                    where upstream declares it and never writes it.
 *   kv_cache_value   [num_blocks, block_size, value_dim], StridedTensor: last
 *                    axis contiguous, `stride[1]` (page stride) may exceed
 *                    `value_dim`, `stride[0]` (block stride) may exceed
 *                    `block_size * stride[1]`. Pad bytes are read as spare space
 *                    and never written.
 *   kv_cache_sf      same, [num_blocks, block_size, sf_dim].
 *
 * `sf_dim` and the scale-group arithmetic matter only in DEQUANT:
 * `value_dim % group_size == 0` and `sf_dim >= value_dim / group_size`. The
 * device kernel reads past the page row for a ragged tail, so the host reference
 * rejects it. DEQUANT turns the scale of each group into fp32: a ue8m0 byte `b`
 * becomes the value of bit pattern `b << 23` and an e4m3/fp32 scale is read as
 * its own value; the destination is bf16(value * scale).
 */
int32_t d41f_load_paged_kv_cache(const d41f_tensor *load_segments, d41f_tensor *kv,
                                 d41f_tensor *kv_sf, const d41f_tensor *kv_cache_value,
                                 const d41f_tensor *kv_cache_sf, int32_t block_size,
                                 int32_t mode, int32_t sf_format, int32_t group_size,
                                 void *stream);

/* store_kv_cache.py::store_kv_cache_tl(layout, block_size, fp4_*)
 *
 * Scatters rows of `kv` into the paged cache at `slot_mapping[i]`:
 * `block = slot / block_size`, `page = slot % block_size`, `slot == -1` skips.
 *
 *   kv               [n, input_dim] bf16, StridedTensor: row pad allowed
 *                    (`stride[1] == 1`, `stride[0] >= input_dim`).
 *   kv_cache_value   [num_blocks, block_size, value_dim], StridedTensor, dtype
 *                    per mode: BF16 -> bf16 with value_dim == input_dim;
 *                    FP8 -> fp8_e4m3 with value_dim == input_dim.
 *   kv_cache_sf      [num_blocks, block_size, sf_dim], StridedTensor, written by
 *                    FP8 only (null in BF16, where upstream declares it and
 *                    never writes it). `sf_dim >= input_dim / group_size`; the
 *                    tail `[valid_groups, sf_dim)` is zero-filled, exactly like
 *                    the kernel's `sf_local ... if j < valid_groups else 0`.
 *   slot_mapping     [n] i32, contiguous. Every entry must be -1 or lie in
 *                    `[0, num_blocks * block_size)` or the call is rejected
 *                    before any write (the device only has an unchecked
 *                    T.assume here).
 *
 * FP8 quantizes per group of `group_size` channels: amax over the group,
 * `scale = max(amax, 1e-4) / 448`, `exp = ue8m0_exp_scale(scale)`, the
 * multiplier `2^exp` is applied to every channel before the e4m3 cast, and the
 * scale is stored as the ue8m0 byte `-exp + 127` (sf_format UE8M0) or as the
 * fp32 value `2^-exp` (sf_format FP32). An `e4m3` scale never reaches this entry
 * (see the codes above).
 */
int32_t d41f_store_kv_cache(const d41f_tensor *kv, d41f_tensor *kv_cache_value,
                            d41f_tensor *kv_cache_sf, const d41f_tensor *slot_mapping,
                            int32_t block_size, int32_t mode, int32_t sf_format,
                            int32_t group_size, void *stream);

/* state_cache.py::select_state_slice_tl(block_size_kvstore, block_size_inference,
 *                                       num_layers, feature_dim)
 *
 * Ring-buffer gather: copies `block_size_inference` tokens per layer out of the
 * kvstore ring into the inference ring, both indexed relative to
 * `last_hit_position`:
 *   start  = last_hit_position - block_size_inference
 *   source = (start + token) mod block_size_kvstore
 *   target = (start + token) mod block_size_inference
 *   state_tensor[layer, target, feature] = state_cache[layer, source, feature]
 * Both tensors are dtype 6, the ABI's only 8-bit code; here it carries the raw
 * bytes of the "uint8" view the upstream prim_func declares. Both may carry a
 * layer and a token pad (`stride[2] == 1`, `stride[1] >= feature_dim`,
 * `stride[0] >= shape[1] * stride[1]`); pad bytes are never touched.
 *
 * `last_hit_position` may be smaller than `block_size_inference` (the upstream
 * comment calls that out: `start` can be negative). Upstream compensates with a
 * single `+ block_size` term; the host reference uses a floored modulo, which
 * agrees with the device whenever
 * `last_hit_position + block_size_kvstore >= block_size_inference` and stays
 * inside the ring instead of depending on a truncating `%`.
 */
int32_t d41f_select_state_slice(d41f_tensor *state_tensor, const d41f_tensor *state_cache,
                                int32_t num_layers, int32_t block_size_inference,
                                int32_t block_size_kvstore, int32_t feature_dim,
                                int32_t last_hit_position, void *stream);

/* state_cache.py::load_state_to_cache_tl(block_size_kvstore, block_size_inference,
 *                                        num_layers, feature_dim, vec, threads)
 *
 * The inverse scatter: for every (token, feature) of the inference ring,
 *   source = (last_hit_position + token) mod block_size_inference
 *   target = (last_hit_position + token - block_size_inference) mod block_size_kvstore
 *   state_cache[layer, target, feature] = state_tensor[layer, source, feature]
 * Same descriptor contract as d41f_select_state_slice; `vec` and `threads` are
 * grid-only and therefore not ABI scalars.
 */
int32_t d41f_load_state_to_cache(const d41f_tensor *state_tensor, d41f_tensor *state_cache,
                                 int32_t num_layers, int32_t block_size_inference,
                                 int32_t block_size_kvstore, int32_t feature_dim,
                                 int32_t last_hit_position, void *stream);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_W4B_KVCACHE_H */
