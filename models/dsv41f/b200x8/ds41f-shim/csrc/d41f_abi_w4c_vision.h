/* d41f_abi_w4c_vision.h - "vision" operator group.
 *
 * Group rules (on top of the d41f_abi_w4.h contract):
 *   - masks are dtype 6 (u8, values exactly 0 or 1); float results that must be
 *     bit-comparable state their rounding mode in the header;
 *   - factory parameters become runtime scalars validated before the first
 *     write, so a rejected call writes nothing;
 *   - reuse the conventions the earlier groups already settled (see
 *     csrc/d41f_abi_w4b_kvcache.h for fp8/ue8m0, csrc/d41f_abi_w4b_quant.h for
 *     norm semantics) instead of inventing new ones.
 *
 * Upstream module (DeepInfer
 * deepinfer/model_executor/layers/tilelang_ops/cuda/image_embed_ops.py):
 *   replace_input_embeds_tl(hidden)                 -> d41f_vision_replace_input_embeds
 *   rgb_pad_to_patches_tl(patch_size)               -> d41f_vision_rgb_pad_to_patches
 *   batch_downsample_tl(ratio, dim, do_downsample, dtype)
 *                                                   -> d41f_vision_batch_downsample
 *
 * Cross-cutting decisions pinned from the sources
 * (deepinfer/model_executor/layers/tilelang_ops/image_embed_ops.py and the
 * wrappers next to it, models/vision_encoder/vl_aligner.py and
 * ve/prepare_tensor_input_vl.py):
 *
 *   - this ABI has no int64 dtype code. `cu_raw_bytes` upstream is int64 on
 *     purpose: prepare_tensor_input_vl.py notes that the RGB byte count can
 *     exceed 2 GiB for a 1M-token sequence at patch 14 / ratio 3, so narrowing it
 *     to i32 would be wrong. It therefore crosses the boundary as a D41F_DTYPE_U8
 *     BYTE VIEW of shape (8 * (num_imgs + 1)) with stride[0] == 1, exactly the
 *     seq_seeds convention of this tree. The four int64 tables of
 *     batch_downsample cross the same way (8 bytes per element, host-endian), so
 *     no value is narrowed and the CUDA takeover can bind the upstream int64
 *     pointers unchanged. A 2-D int64 table is the 2-D byte view (rows, 16) with
 *     stride[1] == 1 and stride[0] >= 16.
 *   - rgb_pad_to_patches keeps the upstream kernel's own dtypes: the pixels are
 *     dtype 6 (one raw byte: plain HWC RGB, no header, no row padding, no flip)
 *     and the two per-image tables plus cu_seqlens_vit are int32 (the kernel
 *     declares them int32 even though the Python wrapper receives int64).
 *   - replace_input_embeds is bf16 in/out (embed_dtype is hardcoded bf16
 *     upstream) and int32 token ids. batch_downsample's `dtype` factory argument
 *     is carried by the descriptors: the feature dtype selects the sink dtype
 *     (pool sums in f32 and rounds once to the feature dtype; the concat path is
 *     a pure dtype-width copy), so a separate dtype scalar could only disagree
 *     with the descriptors and is therefore not in the ABI.
 *   - `stream` is unused by the host reference and is last for that reason.
 */
#pragma once

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* image_embed_ops.py::replace_input_embeds_tl(hidden)
 *
 * One CTA per token upstream (grid num_tokens, 128 threads). The wrapper builds
 * `image_token_offset = torch.cumsum(input_ids == image_token_id)` (an inclusive
 * prefix count, int32), and the kernel writes, for every token t:
 *
 *   input_ids[t] == image_token_id:
 *       input_embeds[t, :] = images_embeds[image_token_offset[t] - 1, :]
 *   input_ids[t] == image_pad_token_ids[i] (i ascending, later i wins upstream):
 *       input_embeds[t, :] = image_pad_embeds[i, :]
 *
 * Tensors:
 *   input_embeds:        (num_tokens, hidden) bf16; stride[1] == 1 and
 *                        stride[0] >= hidden, row pad untouched;
 *   input_ids:           (num_tokens) int32, contiguous; in the merged-model
 *                        call site this is `mm_token_type`, not a vocabulary id;
 *   images_embeds:       (img_tokens, hidden) bf16; img_tokens == 0 is legal for
 *                        a text-only merge and then no image token may occur;
 *   image_token_offset:  (num_tokens) int32, contiguous. It must be the
 *                        canonical inclusive prefix count of the image-token
 *                        positions, i.e. offset[t] == (# image tokens at or
 *                        before t); the entry re-derives that prefix and rejects
 *                        a stale / hand-built table instead of reading a row out
 *                        of range. Rejections: a non-canonical value, a
 *                        repeated (overlapping) rank, an off-by-one zero-based
 *                        table, or a final count that disagrees with img_tokens
 *                        (which would leave an images row unused);
 *   image_pad_token_ids: (num_pad_tokens) int32 contiguous; both pad tensors are
 *                        absent (null) or present as a pair. Pad ids must be
 *                        pairwise distinct and must not equal image_token_id: a
 *                        duplicate would overwrite the same destination row from
 *                        two sources, which upstream silently resolves by order.
 *
 * hidden is a TileLang factory constant upstream and a runtime scalar here;
 * hidden >= 1 and it must equal input_embeds.shape[1] == images_embeds.shape[1].
 * Writes are bf16 bit copies of exactly `hidden` elements.
 *
 * CUDA takeover: replace_input_embeds_tl, grid num_tokens, 128 threads, one row
 * per CTA; the offset / pad validation above is a host-side pre-pass and stays.
 * Two hidden shapes are exported and bound: h4096 (the w4bcd export, 32-byte vector
 * copies) and h5120 (the w5v export, the shape the V4.1 aligner produces, 16-byte
 * vector copies). Any other hidden is D41F_ERR_UNSUPPORTED.
 *
 * Returns D41F_ERR_SHAPE for a shape / offset disagreement, D41F_ERR_UNSUPPORTED
 * for a foreign dtype or a non-row-major embedding, D41F_ERR_INVALID for a
 * malformed scalar or an unpaired / overlapping pad table.
 */
int32_t d41f_vision_replace_input_embeds(d41f_tensor *input_embeds,
                                         const d41f_tensor *input_ids,
                                         const d41f_tensor *images_embeds,
                                         const d41f_tensor *image_token_offset,
                                         const d41f_tensor *image_pad_token_ids,
                                         const d41f_tensor *image_pad_embeds,
                                         int32_t image_token_id, int32_t hidden,
                                         void *stream);

/* image_embed_ops.py::rgb_pad_to_patches_tl(patch_size)
 *
 * One CTA per output patch upstream (grid total_patches, 128 threads). Each real
 * image is center-padded into its n_vit_w*patch_size x n_vit_h*patch_size grid
 * with pad_color (already uint8-quantized) and normalized per element:
 *
 *   float_val = (float(byte) / 255.0f - mean) / std          (f32, no FMA fusion)
 *   output[patch, c, ph, pw] = bf16_rne(float_val)
 *
 * The centered offsets use Python banker's rounding of (grid - real) * 0.5:
 *
 *   gap = grid - real;  off = gap / 2;
 *   if (gap % 2 == 1 && (gap / 2) % 2 == 1) off += 1;        (round half to even)
 *
 * Patch order is row-major over the grid: for patch p of image i,
 *   local = p - cu_seqlens_vit[i]; tile_row = local / n_vit_w;
 *   tile_col = local % n_vit_w; pixel_row = tile_row * patch_size + ph;
 *   pixel_col = tile_col * patch_size + pw; src = (pixel_row - top, pixel_col - left).
 * An output element is the pad color when src falls outside the real image and
 * the raw HWC RGB byte `image_raw_concat[cu_raw_bytes[i] + (src_row * real_w +
 * src_col) * 3 + c]` otherwise. Channel order is RGB (no reversal) and the output
 * element layout is [3, patch_size, patch_size] per patch.
 *
 * Tensors:
 *   image_raw_concat:    (total_raw_bytes) dtype 6, contiguous; tightly packed
 *                        HWC RGB bytes of every image at its real resized size;
 *   cu_raw_bytes:        (num_imgs + 1) int64 as the u8 byte view
 *                        (8 * (num_imgs + 1)) with stride[0] == 1. Value rules:
 *                        cu[0] == 0, non-decreasing, and cu[i+1] - cu[i] ==
 *                        real_w[i] * real_h[i] * 3 exactly (the worker packs no
 *                        padding), so cu[num_imgs] == total_raw_bytes;
 *   image_real_sizes:    (num_imgs, 2) int32 [width, height], 1 <= real_w <=
 *                        n_vit_w * patch_size (same for h); a real image larger
 *                        than its grid is rejected, not cropped;
 *   images_spatial_crop: (num_imgs, 2) int32 [n_vit_w, n_vit_h], both >= 1;
 *   cu_seqlens_vit:      (num_imgs + 1) int32, cu[0] == 0 and cu[i+1] - cu[i] ==
 *                        n_vit_w[i] * n_vit_h[i] == seqlens_vit[i];
 *   output:              (cu_seqlens_vit[num_imgs], 3, patch_size, patch_size)
 *                        bf16, dense row-major. Every element is written, so a
 *                        sentinel-filled buffer detects a missing patch.
 *
 * patch_size is a factory constant upstream and a runtime scalar here (1..4096);
 * mean and std must be finite with std > 0, and pad_color must be finite,
 * integral and in [0, 255] (the wrapper quantized it with int(), not round()).
 * `total_patches` is derived from cu_seqlens_vit and output.shape[0]; it is not a
 * separate scalar.
 *
 * The host reference is the parity oracle: bf16 rounding is round-half-to-even
 * (`cvt.rn.bf16.f32`), and the f32 expression is evaluated as division, then
 * subtract, then division (the upstream kernel is compiled with --fmad=false so
 * the normalized value is bit-identical to the CPU reference).
 *
 * CUDA takeover: rgb_pad_to_patches_tl, grid total_patches, 128 threads; each CTA
 * decodes elem_idx -> (c, ph, pw) for 3 * patch_size^2 elements with 128-aligned
 * striding. The host pre-pass (byte-count / crop / prefix validation) stays.
 *
 * Returns D41F_ERR_SHAPE for a geometry disagreement (prefix sums, byte counts,
 * real size outside the grid, output extent), D41F_ERR_UNSUPPORTED for a foreign
 * dtype or a non-dense output, D41F_ERR_INVALID for a malformed scalar.
 */
int32_t d41f_vision_rgb_pad_to_patches(const d41f_tensor *image_raw_concat,
                                       const d41f_tensor *cu_raw_bytes,
                                       const d41f_tensor *image_real_sizes,
                                       const d41f_tensor *images_spatial_crop,
                                       const d41f_tensor *cu_seqlens_vit,
                                       d41f_tensor *output, int32_t patch_size, float mean,
                                       float std, float pad_color, void *stream);

/* image_embed_ops.py::batch_downsample_tl(ratio, dim, do_downsample, dtype)
 *
 * One CTA per output patch upstream (grid num_downsampled_patch, 256 threads).
 * With d = downsample_ratio, downsp_w(i) = ceil(w_i / d) and
 * downsp_h(i) = ceil(h_i / d), output patch p of image i = images_id[p] sits at
 * (downsp_id / downsp_w, downsp_id % downsp_w) where
 * downsp_id = p - cu_seqlen_downsp[i]; its d x d source window is
 * (downsp_hid * d + a, downsp_wid * d + b) over the image's w x h patch grid
 * (rows outside the grid read zero).
 *
 *   do_downsample == 1 (mean pool):
 *       valid = min(d, h - downsp_hid*d) * min(d, w - downsp_wid*d)   (>= 1)
 *       sum   = f32 sum over the d*d window, zeros included, in (a, b) order
 *       images_embeds_sum[p, k] = cast_to_dtype(sum * (1.0f / valid))
 *     The accumulator is always f32; the sink is the feature dtype, so bf16
 *     features round once with RNE at the store ("dtype-dependent sink").
 *   do_downsample == 0 (channel concat):
 *       images_embeds[p, k, a, b] = feature[cu_seqlen[i] + (hid * w + wid), k]
 *                                   or the zero of the feature dtype
 *     A pure dtype-width copy: no arithmetic and no rounding.
 *
 * Tensors:
 *   images_feature:       (num_patches, dim) f32 or bf16, stride[1] == 1 and
 *                         stride[0] >= dim;
 *   images_id:            (num_downsampled_patch) int64 as the u8 byte view
 *                         (8 * num_downsampled_patch), stride[0] == 1. Value
 *                         rules: 0 <= id[p] < num_img and p must lie inside
 *                         [cu_seqlen_downsp[id[p]], cu_seqlen_downsp[id[p]+1]);
 *   images_spatial_crop:  (num_img, 2) int64 as the 2-D u8 byte view (num_img,
 *                         16), stride[1] == 1, stride[0] >= 16. [n_vit_w,
 *                         n_vit_h], both >= 0; (0, 0) placeholder rows for
 *                         cached images are legal and produce no output patch;
 *   cu_seqlen_downsp:     (num_img + 1) int64 u8 byte view, cu[0] == 0 and
 *                         cu[i+1] - cu[i] == downsp_w(i) * downsp_h(i) ==
 *                         ceil(w_i/d) * ceil(h_i/d), cu[num_img] ==
 *                         num_downsampled_patch;
 *   cu_seqlen:            (num_img + 1) int64 u8 byte view, cu[0] == 0 and
 *                         cu[i+1] - cu[i] == w_i * h_i, cu[num_img] ==
 *                         num_patches == images_feature.shape[0];
 *   images_embeds:        (num_downsampled_patch, dim, d, d) feature dtype,
 *                         dense, required iff do_downsample == 0 and null
 *                         otherwise;
 *   images_embeds_sum:    (num_downsampled_patch, dim) feature dtype,
 *                         stride[1] == 1 and stride[0] >= dim, required iff
 *                         do_downsample == 1 and null otherwise.
 *
 * ratio (>= 1), dim (>= 1) and do_downsample (0 or 1) are factory constants
 * upstream and runtime scalars here, cross-checked against the descriptors. The
 * `dtype` factory constant is the feature dtype read from the descriptor (see
 * the header comment); a foreign dtype is D41F_ERR_UNSUPPORTED.
 *
 * CUDA takeover: batch_downsample_tl, grid num_downsampled_patch, 256 threads,
 * 256-wide k tiles; the entry keeps the prefix / id consistency pre-pass.
 * Three (ratio, dim, do_downsample) triples are exported and bound: (2,128,0),
 * (2,128,1) from the w4bcd export and (3,1024,0) from the w5v export - the latter is
 * the geometry the V4.1 tower calls (1024*3*3 = 9216, the aligner's first layer).
 * Every other triple is D41F_ERR_UNSUPPORTED.
 *
 * Returns D41F_ERR_SHAPE for an inconsistent prefix table, image id or extent,
 * D41F_ERR_UNSUPPORTED for a foreign dtype / non-dense output, D41F_ERR_INVALID
 * for a malformed scalar or the wrong pair of sinks.
 */
int32_t d41f_vision_batch_downsample(const d41f_tensor *images_feature,
                                     const d41f_tensor *images_id,
                                     const d41f_tensor *images_spatial_crop,
                                     const d41f_tensor *cu_seqlen_downsp,
                                     const d41f_tensor *cu_seqlen,
                                     d41f_tensor *images_embeds,
                                     d41f_tensor *images_embeds_sum,
                                     int32_t downsample_ratio, int32_t dim,
                                     int32_t do_downsample, void *stream);

/* Host-oracle aliases: the same contract computed on the host. Always linked,
 * so a caller (and the parity harness) can compare the CUDA entry against them.
 *
 * Dispatch rule (no runtime fallback), mirrored from d41f_abi_w4a_sched.h:
 *   - DS41F_WITH_CUDA_OPS=1: a launcher TU (csrc/cuda/w4c_vision_cuda.cu)
 *     defines d41f_vision_* strongly and launches the compiled TileLang kernel;
 *     a descriptor the bound variants cannot address returns
 *     D41F_ERR_UNSUPPORTED with a message naming the tuple. The host reference
 *     is still linked, but only as this alias - the entry never falls back to it
 *     at runtime;
 *   - DS41F_WITH_CUDA_OPS unset/0: the weak definition in w4c_vision_ops.cpp is
 *     the only one, so d41f_vision_* IS the host reference (mock build,
 *     sandbox). */
int32_t d41f_vision_replace_input_embeds_ref(d41f_tensor *input_embeds,
                                             const d41f_tensor *input_ids,
                                             const d41f_tensor *images_embeds,
                                             const d41f_tensor *image_token_offset,
                                             const d41f_tensor *image_pad_token_ids,
                                             const d41f_tensor *image_pad_embeds,
                                             int32_t image_token_id, int32_t hidden,
                                             void *stream);
int32_t d41f_vision_rgb_pad_to_patches_ref(const d41f_tensor *image_raw_concat,
                                           const d41f_tensor *cu_raw_bytes,
                                           const d41f_tensor *image_real_sizes,
                                           const d41f_tensor *images_spatial_crop,
                                           const d41f_tensor *cu_seqlens_vit, d41f_tensor *output,
                                           int32_t patch_size, float mean, float std,
                                           float pad_color, void *stream);
int32_t d41f_vision_batch_downsample_ref(const d41f_tensor *images_feature,
                                         const d41f_tensor *images_id,
                                         const d41f_tensor *images_spatial_crop,
                                         const d41f_tensor *cu_seqlen_downsp,
                                         const d41f_tensor *cu_seqlen, d41f_tensor *images_embeds,
                                         d41f_tensor *images_embeds_sum,
                                         int32_t downsample_ratio, int32_t dim,
                                         int32_t do_downsample, void *stream);

#ifdef __cplusplus
}
#endif
