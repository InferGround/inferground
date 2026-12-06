//! w4c_vision - safe Rust wrappers for the "vision" operator group.
//!
//! One file per porting task: the FFI declarations and the wrappers live here,
//! so groups never edit the same source.
//!
//! Upstream module (DeepInfer
//! `deepinfer/model_executor/layers/tilelang_ops/cuda/image_embed_ops.py`):
//!   - `replace_input_embeds_tl(hidden)` -> [`replace_input_embeds`]
//!   - `rgb_pad_to_patches_tl(patch_size)` -> [`rgb_pad_to_patches`]
//!   - `batch_downsample_tl(ratio, dim, do_downsample, dtype)`
//!     -> [`batch_downsample_bf16`] / [`batch_downsample_f32`]
//!
//! ABI contract: `csrc/d41f_abi_w4c_vision.h` (read it first). Three conventions
//! shape this module:
//!
//!   - this ABI has no int64 dtype code. `cu_raw_bytes` is int64 upstream on
//!     purpose (the RGB byte count can exceed 2 GiB), so it travels as the
//!     `dtype::U8` byte view of `8 * len` elements, and the four int64 tables of
//!     batch_downsample travel the same way (a `(rows, 2)` table becomes the
//!     `(rows, 16)` byte view). No value is narrowed;
//!   - bf16 embeddings travel as raw `u16` bit patterns, and the downsample sink
//!     dtype is the feature dtype: the f32 pool wrapper keeps f32 accumulators,
//!     the bf16 one rounds once with RNE at the store, and the concat path is a
//!     pure dtype-width copy;
//!   - every factory argument (hidden, patch_size, ratio, dim, do_downsample) is
//!     a runtime scalar validated against the buffers before the first write, so
//!     a rejected call leaves the output untouched.

#![allow(dead_code)]

#[cfg(not(ds41f_shim_stub))]
use core::ffi::c_void;

#[cfg(not(ds41f_shim_stub))]
use ds41f_sys::abi::{dtype, Tensor};

#[cfg(not(ds41f_shim_stub))]
mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        // Dispatching entries (strong CUDA definitions when DS41F_WITH_CUDA_OPS=1,
        // weak host-reference fallbacks otherwise).
        #[link_name = "d41f_vision_replace_input_embeds"]
        pub fn d41f_vision_replace_input_embeds_impl(
            input_embeds: *mut Tensor,
            input_ids: *const Tensor,
            images_embeds: *const Tensor,
            image_token_offset: *const Tensor,
            image_pad_token_ids: *const Tensor,
            image_pad_embeds: *const Tensor,
            image_token_id: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_vision_rgb_pad_to_patches"]
        pub fn d41f_vision_rgb_pad_to_patches_impl(
            image_raw_concat: *const Tensor,
            cu_raw_bytes: *const Tensor,
            image_real_sizes: *const Tensor,
            images_spatial_crop: *const Tensor,
            cu_seqlens_vit: *const Tensor,
            output: *mut Tensor,
            patch_size: i32,
            mean: f32,
            std: f32,
            pad_color: f32,
            stream: *mut c_void,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        #[link_name = "d41f_vision_batch_downsample"]
        pub fn d41f_vision_batch_downsample_impl(
            images_feature: *const Tensor,
            images_id: *const Tensor,
            images_spatial_crop: *const Tensor,
            cu_seqlen_downsp: *const Tensor,
            cu_seqlen: *const Tensor,
            images_embeds: *mut Tensor,
            images_embeds_sum: *mut Tensor,
            downsample_ratio: i32,
            dim: i32,
            do_downsample: i32,
            stream: *mut c_void,
        ) -> i32;

        // Always-compiled host oracles (see csrc/d41f_abi_w4c_vision.h). The CUDA
        // parity tests compare the dispatching entry against these.
        #[link_name = "d41f_vision_replace_input_embeds_ref"]
        pub fn d41f_vision_replace_input_embeds_ref(
            input_embeds: *mut Tensor,
            input_ids: *const Tensor,
            images_embeds: *const Tensor,
            image_token_offset: *const Tensor,
            image_pad_token_ids: *const Tensor,
            image_pad_embeds: *const Tensor,
            image_token_id: i32,
            hidden: i32,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_vision_rgb_pad_to_patches_ref"]
        pub fn d41f_vision_rgb_pad_to_patches_ref(
            image_raw_concat: *const Tensor,
            cu_raw_bytes: *const Tensor,
            image_real_sizes: *const Tensor,
            images_spatial_crop: *const Tensor,
            cu_seqlens_vit: *const Tensor,
            output: *mut Tensor,
            patch_size: i32,
            mean: f32,
            std: f32,
            pad_color: f32,
            stream: *mut c_void,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        #[link_name = "d41f_vision_batch_downsample_ref"]
        pub fn d41f_vision_batch_downsample_ref(
            images_feature: *const Tensor,
            images_id: *const Tensor,
            images_spatial_crop: *const Tensor,
            cu_seqlen_downsp: *const Tensor,
            cu_seqlen: *const Tensor,
            images_embeds: *mut Tensor,
            images_embeds_sum: *mut Tensor,
            downsample_ratio: i32,
            dim: i32,
            do_downsample: i32,
            stream: *mut c_void,
        ) -> i32;
    }

    /// What the safe wrappers call. Unit tests pin the host oracle, because the
    /// oracle tests use shapes that no exported variant covers; the dispatching
    /// entry is exercised by the (ignored) `cuda_parity` tests on a GPU host.
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_vision_replace_input_embeds_impl as d41f_vision_replace_input_embeds;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_vision_replace_input_embeds_ref as d41f_vision_replace_input_embeds;
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_vision_rgb_pad_to_patches_impl as d41f_vision_rgb_pad_to_patches;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_vision_rgb_pad_to_patches_ref as d41f_vision_rgb_pad_to_patches;
    #[cfg(all(ds41f_cuda_ops, not(test)))]
    pub use self::d41f_vision_batch_downsample_impl as d41f_vision_batch_downsample;
    #[cfg(any(not(ds41f_cuda_ops), test))]
    pub use self::d41f_vision_batch_downsample_ref as d41f_vision_batch_downsample;
}

/// In-place multimodal embedding fill (upstream `replace_input_embeds`).
///
/// `image_token_offset` is the inclusive prefix count of the image-token
/// positions (`torch.cumsum(input_ids == image_token_id)`), so the image token at
/// rank r must carry offset r + 1. A zero-based / stale / overlapping table, or a
/// final count that disagrees with `images_embeds.len() / hidden`, is rejected
/// before the first byte is written. `image_pad_token_ids` and
/// `image_pad_embeds` are a pair: pass two empty slices for "no pad branch", and
/// the ids must be pairwise distinct and differ from `image_token_id`.
#[allow(clippy::too_many_arguments)]
pub fn replace_input_embeds(
    input_embeds: &mut [u16],
    input_ids: &[i32],
    images_embeds: &[u16],
    image_token_offset: &[i32],
    image_token_id: i32,
    image_pad_token_ids: &[i32],
    image_pad_embeds: &[u16],
    hidden: usize,
) -> Result<(), String> {
    if hidden == 0 || hidden > i32::MAX as usize {
        return Err(format!(
            "replace_input_embeds: hidden {hidden} is outside 1..=i32::MAX"
        ));
    }
    if input_ids.is_empty() {
        return Err("replace_input_embeds: input_ids is empty".to_string());
    }
    let num_tokens = input_ids.len();
    let expected = num_tokens
        .checked_mul(hidden)
        .ok_or("replace_input_embeds: hidden * num_tokens overflows usize")?;
    if input_embeds.len() != expected {
        return Err(format!(
            "replace_input_embeds: input_embeds holds {} elements, expected num_tokens * hidden = {expected}",
            input_embeds.len()
        ));
    }
    if image_token_offset.len() != num_tokens {
        return Err(format!(
            "replace_input_embeds: image_token_offset holds {} elements, expected num_tokens = {num_tokens}",
            image_token_offset.len()
        ));
    }
    if images_embeds.len() % hidden != 0 {
        return Err(format!(
            "replace_input_embeds: images_embeds length {} is not a multiple of hidden {hidden}",
            images_embeds.len()
        ));
    }
    let img_rows = images_embeds.len() / hidden;
    if image_pad_token_ids.is_empty() {
        if !image_pad_embeds.is_empty() {
            return Err(
                "replace_input_embeds: image_pad_embeds is non-empty while image_pad_token_ids is empty"
                    .to_string(),
            );
        }
    } else {
        if image_pad_token_ids.len() > i32::MAX as usize {
            return Err(
                "replace_input_embeds: image_pad_token_ids does not fit in i32".to_string(),
            );
        }
        let pad_expected = image_pad_token_ids
            .len()
            .checked_mul(hidden)
            .ok_or("replace_input_embeds: pad rows * hidden overflows usize")?;
        if image_pad_embeds.len() != pad_expected {
            return Err(format!(
                "replace_input_embeds: image_pad_embeds holds {} elements, expected num_pad_tokens * hidden = {pad_expected}",
                image_pad_embeds.len()
            ));
        }
    }

    #[cfg(not(ds41f_shim_stub))]
    {
        let mut t_input = Tensor {
            data: input_embeds.as_mut_ptr() as *mut c_void,
            shape: [num_tokens as i64, hidden as i64, 0, 0],
            stride: [hidden as i64, 1, 0, 0],
            ndim: 2,
            dtype: dtype::BF16,
        };
        let t_ids = Tensor::contiguous_1d(
            input_ids.as_ptr() as *mut c_void,
            num_tokens as i64,
            dtype::I32,
        );
        let t_images = Tensor::contiguous_2d(
            images_embeds.as_ptr() as *mut c_void,
            img_rows as i64,
            hidden as i64,
            dtype::BF16,
        );
        let t_offsets = Tensor::contiguous_1d(
            image_token_offset.as_ptr() as *mut c_void,
            num_tokens as i64,
            dtype::I32,
        );
        let t_pad_ids = if image_pad_token_ids.is_empty() {
            None
        } else {
            Some(Tensor::contiguous_1d(
                image_pad_token_ids.as_ptr() as *mut c_void,
                image_pad_token_ids.len() as i64,
                dtype::I32,
            ))
        };
        let t_pad_embeds = if image_pad_token_ids.is_empty() {
            None
        } else {
            Some(Tensor::contiguous_2d(
                image_pad_embeds.as_ptr() as *mut c_void,
                image_pad_token_ids.len() as i64,
                hidden as i64,
                dtype::BF16,
            ))
        };
        let pad_ids_ptr = t_pad_ids
            .as_ref()
            .map_or(core::ptr::null(), |tensor| tensor as *const Tensor);
        let pad_embeds_ptr = t_pad_embeds
            .as_ref()
            .map_or(core::ptr::null(), |tensor| tensor as *const Tensor);
        // SAFETY: every descriptor points at a live Rust buffer for the whole
        // call; the shim reads the operands, writes only `input_embeds` rows and
        // takes no ownership.
        let code = unsafe {
            ffi::d41f_vision_replace_input_embeds(
                &mut t_input,
                &t_ids,
                &t_images,
                &t_offsets,
                pad_ids_ptr,
                pad_embeds_ptr,
                image_token_id,
                hidden as i32,
                crate::stream::entry_or_refuse("d41f_vision_replace_input_embeds"),
            )
        };
        crate::status_result(code)
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (
            input_embeds,
            images_embeds,
            image_token_id,
            image_pad_token_ids,
            image_pad_embeds,
            img_rows,
        );
        Err("shim not built".to_string())
    }
}

/// Converts the packed raw RGB pixels into normalized bf16 patches, every
/// element of `output` written.
///
/// `image_raw_concat` is the tightly packed HWC RGB bytes of all images at their
/// real resized size; `cu_raw_bytes` is `num_imgs + 1` int64 prefix entries;
/// `image_real_sizes` / `images_spatial_crop` are `[width, height]` /
/// `[n_vit_w, n_vit_h]` int32 tables; `cu_seqlens_vit` is the `num_imgs + 1`
/// patch prefix. `output` must be `cu_seqlens_vit[num_imgs] * 3 * patch_size^2`
/// elements and is filled densely (a sentinel-filled buffer detects a skipped
/// patch). The centering uses Python banker's rounding and the f32 normalization
/// sequence is evaluated without FMA, so the result is bit-comparable.
#[allow(clippy::too_many_arguments)]
pub fn rgb_pad_to_patches(
    image_raw_concat: &[u8],
    cu_raw_bytes: &[i64],
    image_real_sizes: &[[i32; 2]],
    images_spatial_crop: &[[i32; 2]],
    cu_seqlens_vit: &[i32],
    output: &mut [u16],
    patch_size: usize,
    mean: f32,
    std: f32,
    pad_color: f32,
) -> Result<(), String> {
    if patch_size == 0 || patch_size > 4096 {
        return Err(format!(
            "rgb_pad_to_patches: patch_size {patch_size} is outside 1..=4096"
        ));
    }
    if cu_raw_bytes.len() < 2 {
        return Err("rgb_pad_to_patches: cu_raw_bytes needs num_imgs + 1 >= 2 entries".to_string());
    }
    let num_imgs = cu_raw_bytes.len() - 1;
    if image_real_sizes.len() != num_imgs || images_spatial_crop.len() != num_imgs {
        return Err(format!(
            "rgb_pad_to_patches: expected {num_imgs} real-size and crop rows, got {} and {}",
            image_real_sizes.len(),
            images_spatial_crop.len()
        ));
    }
    if cu_seqlens_vit.len() != num_imgs + 1 {
        return Err(format!(
            "rgb_pad_to_patches: cu_seqlens_vit holds {} elements, expected num_imgs + 1 = {}",
            cu_seqlens_vit.len(),
            num_imgs + 1
        ));
    }
    let total_patches = *cu_seqlens_vit
        .last()
        .ok_or("rgb_pad_to_patches: cu_seqlens_vit is empty")?;
    if total_patches <= 0 {
        return Err(format!(
            "rgb_pad_to_patches: cu_seqlens_vit[num_imgs] is {total_patches}, expected a positive patch count"
        ));
    }
    let total_patches = total_patches as usize;
    let patch_elems = 3usize
        .checked_mul(patch_size)
        .and_then(|value| value.checked_mul(patch_size))
        .ok_or("rgb_pad_to_patches: 3 * patch_size^2 overflows usize")?;
    let out_len = total_patches
        .checked_mul(patch_elems)
        .ok_or("rgb_pad_to_patches: output extent overflows usize")?;
    if output.len() != out_len {
        return Err(format!(
            "rgb_pad_to_patches: output holds {} elements, expected total_patches * 3 * patch_size^2 = {out_len}",
            output.len()
        ));
    }
    let cu_bytes = cu_raw_bytes
        .len()
        .checked_mul(8)
        .ok_or("rgb_pad_to_patches: cu_raw_bytes byte extent overflows usize")?;

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_raw = Tensor::contiguous_1d(
            image_raw_concat.as_ptr() as *mut c_void,
            image_raw_concat.len() as i64,
            dtype::U8,
        );
        let t_cu_raw = Tensor::contiguous_1d(
            cu_raw_bytes.as_ptr() as *mut c_void,
            cu_bytes as i64,
            dtype::U8,
        );
        let t_real = Tensor::contiguous_2d(
            image_real_sizes.as_ptr() as *mut c_void,
            num_imgs as i64,
            2,
            dtype::I32,
        );
        let t_crop = Tensor::contiguous_2d(
            images_spatial_crop.as_ptr() as *mut c_void,
            num_imgs as i64,
            2,
            dtype::I32,
        );
        let t_vit = Tensor::contiguous_1d(
            cu_seqlens_vit.as_ptr() as *mut c_void,
            (num_imgs + 1) as i64,
            dtype::I32,
        );
        let mut t_output = Tensor::contiguous(
            output.as_mut_ptr() as *mut c_void,
            &[
                total_patches as i64,
                3,
                patch_size as i64,
                patch_size as i64,
            ],
            dtype::BF16,
        );
        // SAFETY: every descriptor points at a live Rust buffer for the whole
        // call; the shim reads the pixels and the three tables and writes exactly
        // `output`'s elements.
        let code = unsafe {
            ffi::d41f_vision_rgb_pad_to_patches(
                &t_raw,
                &t_cu_raw,
                &t_real,
                &t_crop,
                &t_vit,
                &mut t_output,
                patch_size as i32,
                mean,
                std,
                pad_color,
                crate::stream::entry_or_refuse("d41f_vision_rgb_pad_to_patches"),
            )
        };
        crate::status_result(code)
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (
            image_raw_concat,
            image_real_sizes,
            images_spatial_crop,
            cu_seqlens_vit,
            output,
            mean,
            std,
            pad_color,
            cu_bytes,
        );
        Err("shim not built".to_string())
    }
}

/// Shape-only validation shared by the two downsample dtype wrappers.
#[allow(clippy::too_many_arguments)]
fn check_downsample_shapes(
    feature_elems: usize,
    dim: usize,
    downsample_ratio: usize,
    do_downsample: bool,
    num_out: usize,
    num_img: usize,
    num_cu_downsp: usize,
    num_cu: usize,
    embeds_len: Option<usize>,
    sum_len: Option<usize>,
) -> Result<(), String> {
    if dim == 0 || dim > i32::MAX as usize {
        return Err(format!(
            "batch_downsample: dim {dim} is outside 1..=i32::MAX"
        ));
    }
    if downsample_ratio == 0 || downsample_ratio > i32::MAX as usize {
        return Err(format!(
            "batch_downsample: downsample_ratio {downsample_ratio} is outside 1..=i32::MAX"
        ));
    }
    if num_img == 0 {
        return Err("batch_downsample: num_img must be positive".to_string());
    }
    if num_cu != num_img + 1 || num_cu_downsp != num_img + 1 {
        return Err(format!(
            "batch_downsample: cu_seqlen / cu_seqlen_downsp hold ({num_cu}, {num_cu_downsp}) elements, expected num_img + 1 = {}",
            num_img + 1
        ));
    }
    if feature_elems % dim != 0 {
        return Err(format!(
            "batch_downsample: images_feature length {feature_elems} is not a multiple of dim {dim}"
        ));
    }
    if do_downsample {
        if embeds_len.is_some() {
            return Err(
                "batch_downsample: images_embeds must be absent when do_downsample is true"
                    .to_string(),
            );
        }
        let expected = num_out
            .checked_mul(dim)
            .ok_or("batch_downsample: output extent overflows usize")?;
        match sum_len {
            Some(len) if len == expected => Ok(()),
            Some(len) => Err(format!(
                "batch_downsample: images_embeds_sum holds {len} elements, expected num_downsampled_patch * dim = {expected}"
            )),
            None => Err(
                "batch_downsample: images_embeds_sum is required when do_downsample is true"
                    .to_string(),
            ),
        }
    } else {
        if sum_len.is_some() {
            return Err(
                "batch_downsample: images_embeds_sum must be absent when do_downsample is false"
                    .to_string(),
            );
        }
        let expected = num_out
            .checked_mul(dim)
            .and_then(|value| value.checked_mul(downsample_ratio))
            .and_then(|value| value.checked_mul(downsample_ratio))
            .ok_or("batch_downsample: output extent overflows usize")?;
        match embeds_len {
            Some(len) if len == expected => Ok(()),
            Some(len) => Err(format!(
                "batch_downsample: images_embeds holds {len} elements, expected num_downsampled_patch * dim * ratio^2 = {expected}"
            )),
            None => Err(
                "batch_downsample: images_embeds is required when do_downsample is false"
                    .to_string(),
            ),
        }
    }
}

#[cfg(not(ds41f_shim_stub))]
#[allow(clippy::too_many_arguments)]
fn batch_downsample_typed(
    feature: *mut c_void,
    feature_elems: usize,
    elem_dtype: i32,
    images_id: &[i64],
    images_spatial_crop: &[[i64; 2]],
    cu_seqlen_downsp: &[i64],
    cu_seqlen: &[i64],
    downsample_ratio: usize,
    dim: usize,
    do_downsample: bool,
    embeds: Option<(*mut c_void, usize)>,
    sum: Option<(*mut c_void, usize)>,
) -> Result<(), String> {
    let num_patches = feature_elems / dim;
    let num_out = images_id.len();
    let num_img = images_spatial_crop.len();
    let t_feature = Tensor::contiguous_2d(feature, num_patches as i64, dim as i64, elem_dtype);
    let t_id = Tensor::contiguous_1d(
        images_id.as_ptr() as *mut c_void,
        (images_id.len() * 8) as i64,
        dtype::U8,
    );
    let t_crop = Tensor::contiguous(
        images_spatial_crop.as_ptr() as *mut c_void,
        &[num_img as i64, 16],
        dtype::U8,
    );
    let t_downsp = Tensor::contiguous_1d(
        cu_seqlen_downsp.as_ptr() as *mut c_void,
        (cu_seqlen_downsp.len() * 8) as i64,
        dtype::U8,
    );
    let t_cu = Tensor::contiguous_1d(
        cu_seqlen.as_ptr() as *mut c_void,
        (cu_seqlen.len() * 8) as i64,
        dtype::U8,
    );
    let mut t_embeds = embeds.map(|(pointer, _)| {
        Tensor::contiguous(
            pointer,
            &[
                num_out as i64,
                dim as i64,
                downsample_ratio as i64,
                downsample_ratio as i64,
            ],
            elem_dtype,
        )
    });
    let mut t_sum = sum
        .map(|(pointer, _)| Tensor::contiguous_2d(pointer, num_out as i64, dim as i64, elem_dtype));
    let embeds_ptr = t_embeds
        .as_mut()
        .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor);
    let sum_ptr = t_sum
        .as_mut()
        .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor);
    // SAFETY: every descriptor points at a live Rust buffer for the whole call;
    // the shim reads the feature / tables and writes exactly the one sink passed.
    let code = unsafe {
        ffi::d41f_vision_batch_downsample(
            &t_feature,
            &t_id,
            &t_crop,
            &t_downsp,
            &t_cu,
            embeds_ptr,
            sum_ptr,
            downsample_ratio as i32,
            dim as i32,
            if do_downsample { 1 } else { 0 },
            crate::stream::entry_or_refuse("d41f_vision_batch_downsample"),
        )
    };
    crate::status_result(code)
}

/// Mean-pool downsample of bf16 ViT patch features (upstream
/// `batch_downsample` with a pooling mode).
///
/// `images_id[p]` selects the image of output patch `p`, the two prefix tables
/// are `num_img + 1` int64 entries, and `images_spatial_crop` is `[n_vit_w,
/// n_vit_h]` per image (zero placeholder rows are legal). With `do_downsample`
/// set, exactly `images_embeds_sum` is passed and every one of its
/// `num_downsampled_patch * dim` bf16 elements is written from an f32
/// accumulator; otherwise exactly `images_embeds` is passed and the
/// `[dim, ratio, ratio]` channel-concat is a pure copy (out-of-grid entries are
/// the +0 bf16 zero).
#[allow(clippy::too_many_arguments)]
pub fn batch_downsample_bf16(
    images_feature: &[u16],
    images_id: &[i64],
    images_spatial_crop: &[[i64; 2]],
    cu_seqlen_downsp: &[i64],
    cu_seqlen: &[i64],
    downsample_ratio: usize,
    dim: usize,
    do_downsample: bool,
    images_embeds: Option<&mut [u16]>,
    images_embeds_sum: Option<&mut [u16]>,
) -> Result<(), String> {
    check_downsample_shapes(
        images_feature.len(),
        dim,
        downsample_ratio,
        do_downsample,
        images_id.len(),
        images_spatial_crop.len(),
        cu_seqlen_downsp.len(),
        cu_seqlen.len(),
        images_embeds.as_ref().map(|buffer| buffer.len()),
        images_embeds_sum.as_ref().map(|buffer| buffer.len()),
    )?;
    #[cfg(not(ds41f_shim_stub))]
    {
        let embeds = images_embeds.map(|buffer| (buffer.as_mut_ptr() as *mut c_void, buffer.len()));
        let sum =
            images_embeds_sum.map(|buffer| (buffer.as_mut_ptr() as *mut c_void, buffer.len()));
        batch_downsample_typed(
            images_feature.as_ptr() as *mut c_void,
            images_feature.len(),
            dtype::BF16,
            images_id,
            images_spatial_crop,
            cu_seqlen_downsp,
            cu_seqlen,
            downsample_ratio,
            dim,
            do_downsample,
            embeds,
            sum,
        )
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (
            images_feature,
            images_id,
            images_spatial_crop,
            cu_seqlen_downsp,
            cu_seqlen,
            downsample_ratio,
            dim,
            do_downsample,
            images_embeds,
            images_embeds_sum,
        );
        Err("shim not built".to_string())
    }
}

/// Mean-pool downsample of f32 ViT patch features. Same contract as
/// [`batch_downsample_bf16`]; the f32 sink keeps the f32 pool result unrounded.
#[allow(clippy::too_many_arguments)]
pub fn batch_downsample_f32(
    images_feature: &[f32],
    images_id: &[i64],
    images_spatial_crop: &[[i64; 2]],
    cu_seqlen_downsp: &[i64],
    cu_seqlen: &[i64],
    downsample_ratio: usize,
    dim: usize,
    do_downsample: bool,
    images_embeds: Option<&mut [f32]>,
    images_embeds_sum: Option<&mut [f32]>,
) -> Result<(), String> {
    check_downsample_shapes(
        images_feature.len(),
        dim,
        downsample_ratio,
        do_downsample,
        images_id.len(),
        images_spatial_crop.len(),
        cu_seqlen_downsp.len(),
        cu_seqlen.len(),
        images_embeds.as_ref().map(|buffer| buffer.len()),
        images_embeds_sum.as_ref().map(|buffer| buffer.len()),
    )?;
    #[cfg(not(ds41f_shim_stub))]
    {
        let embeds = images_embeds.map(|buffer| (buffer.as_mut_ptr() as *mut c_void, buffer.len()));
        let sum =
            images_embeds_sum.map(|buffer| (buffer.as_mut_ptr() as *mut c_void, buffer.len()));
        batch_downsample_typed(
            images_feature.as_ptr() as *mut c_void,
            images_feature.len(),
            dtype::F32,
            images_id,
            images_spatial_crop,
            cu_seqlen_downsp,
            cu_seqlen,
            downsample_ratio,
            dim,
            do_downsample,
            embeds,
            sum,
        )
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (
            images_feature,
            images_id,
            images_spatial_crop,
            cu_seqlen_downsp,
            cu_seqlen,
            downsample_ratio,
            dim,
            do_downsample,
            images_embeds,
            images_embeds_sum,
        );
        Err("shim not built".to_string())
    }
}

#[cfg(all(test, not(ds41f_shim_stub)))]
mod tests {
    use super::*;

    const NAN_BF16: u16 = 0x7E00;

    /// Round-half-to-even f32 -> bf16, the same bit algorithm the shim uses.
    fn bf16(value: f32) -> u16 {
        let bits = value.to_bits();
        if (bits & 0x7F80_0000) == 0x7F80_0000 {
            return ((bits >> 16) | 0x0040) as u16;
        }
        let rounding_bias = 0x7FFF + ((bits >> 16) & 1);
        ((bits + rounding_bias) >> 16) as u16
    }

    fn bf16_from_bits(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    /// Python `round((grid - real) * 0.5)`: half to even.
    fn centered(gap: i64) -> i64 {
        let half = gap / 2;
        if gap % 2 == 1 && half % 2 == 1 {
            half + 1
        } else {
            half
        }
    }

    fn normalized(byte: u8, mean: f32, std: f32) -> u16 {
        bf16((byte as f32 / 255.0 - mean) / std)
    }

    #[test]
    fn replace_input_embeds_scatters_every_image_row_and_pad_row() {
        const HIDDEN: usize = 4;
        const IMAGE_TOKEN: i32 = 10;
        let input_ids = [5, 10, 10, 90, 7, 10, 91, 5];
        // Inclusive prefix count of the image-token positions.
        let offsets = [0, 1, 2, 2, 2, 3, 3, 3];
        let image_rows = [
            [1.0f32, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
        ];
        let pad_rows = [
            [101.0f32, 102.0, 103.0, 104.0],
            [201.0, 202.0, 203.0, 204.0],
        ];
        let images: Vec<u16> = image_rows
            .iter()
            .flatten()
            .map(|value| bf16(*value))
            .collect();
        let pads: Vec<u16> = pad_rows
            .iter()
            .flatten()
            .map(|value| bf16(*value))
            .collect();
        let pad_ids = [90, 91];
        let mut input_embeds = vec![NAN_BF16; input_ids.len() * HIDDEN];

        replace_input_embeds(
            &mut input_embeds,
            &input_ids,
            &images,
            &offsets,
            IMAGE_TOKEN,
            &pad_ids,
            &pads,
            HIDDEN,
        )
        .expect("replace input embeds");

        for (token, rank) in [(1usize, 0usize), (2, 1), (5, 2)] {
            assert_eq!(
                &input_embeds[token * HIDDEN..(token + 1) * HIDDEN],
                &images[rank * HIDDEN..(rank + 1) * HIDDEN],
                "image token {token} must take images_embeds row {rank}"
            );
        }
        assert_eq!(
            &input_embeds[3 * HIDDEN..4 * HIDDEN],
            &pads[0..HIDDEN],
            "pad token id 90 must take image_pad_embeds row 0"
        );
        assert_eq!(
            &input_embeds[6 * HIDDEN..7 * HIDDEN],
            &pads[HIDDEN..2 * HIDDEN],
            "pad token id 91 must take image_pad_embeds row 1"
        );
        for token in [0usize, 4, 7] {
            assert!(
                input_embeds[token * HIDDEN..(token + 1) * HIDDEN]
                    .iter()
                    .all(|bits| *bits == NAN_BF16),
                "row {token} holds no image or pad token and must keep its sentinel"
            );
        }
    }

    #[test]
    fn replace_input_embeds_rejects_an_off_by_one_offset_table() {
        const HIDDEN: usize = 2;
        let input_ids = [10, 10];
        let offsets = [0, 1]; // zero-based: the second token must carry 2
        let images = vec![bf16(1.0); 4];
        let mut input_embeds = vec![NAN_BF16; 4];
        let error = replace_input_embeds(
            &mut input_embeds,
            &input_ids,
            &images,
            &offsets,
            10,
            &[],
            &[],
            HIDDEN,
        )
        .expect_err("a zero-based table must be refused");
        assert!(error.contains("prefix count"), "unexpected error: {error}");
        assert!(input_embeds.iter().all(|bits| *bits == NAN_BF16));

        // Overlap: both image tokens claim rank 1.
        let overlapped = [1, 1];
        let error = replace_input_embeds(
            &mut input_embeds,
            &input_ids,
            &images,
            &overlapped,
            10,
            &[],
            &[],
            HIDDEN,
        )
        .expect_err("a repeated rank must be refused");
        assert!(error.contains("prefix count"), "unexpected error: {error}");
        assert!(input_embeds.iter().all(|bits| *bits == NAN_BF16));

        // Unused images row: one image token but two rows.
        let error = replace_input_embeds(
            &mut input_embeds,
            &[10, 7],
            &images,
            &[1, 1],
            10,
            &[],
            &[],
            HIDDEN,
        )
        .expect_err("an unused images row must be refused");
        assert!(
            error.contains("image tokens") && error.contains("rows"),
            "unexpected error: {error}"
        );
        assert!(input_embeds.iter().all(|bits| *bits == NAN_BF16));
    }

    #[test]
    fn replace_input_embeds_rejects_overlapping_pad_ids() {
        const HIDDEN: usize = 2;
        let input_ids = [10, 90];
        let offsets = [1, 1];
        let images = vec![bf16(1.0); 2];
        let pads = vec![bf16(2.0); 4];
        let mut input_embeds = vec![NAN_BF16; 4];
        for pad_ids in [[90, 90], [90, 10]] {
            let error = replace_input_embeds(
                &mut input_embeds,
                &input_ids,
                &images,
                &offsets,
                10,
                &pad_ids,
                &pads,
                HIDDEN,
            )
            .expect_err("overlapping pad ids must be refused");
            assert!(
                error.contains("overlapping writes") || error.contains("repeats image_token_id"),
                "unexpected error: {error}"
            );
            assert!(input_embeds.iter().all(|bits| *bits == NAN_BF16));
        }
    }

    #[test]
    fn replace_input_embeds_handles_a_text_only_merge() {
        const HIDDEN: usize = 2;
        let input_ids = [5, 90, 5];
        let offsets = [0, 0, 0];
        let pad_ids = [90];
        let pads = vec![bf16(7.0), bf16(8.0)];
        let mut input_embeds = vec![NAN_BF16; 6];
        replace_input_embeds(
            &mut input_embeds,
            &input_ids,
            &[],
            &offsets,
            10,
            &pad_ids,
            &pads,
            HIDDEN,
        )
        .expect("an empty images_embeds is legal when no image token occurs");
        assert_eq!(&input_embeds[2..4], &pads[..]);
        assert!(input_embeds[0..2].iter().all(|bits| *bits == NAN_BF16));
        assert!(input_embeds[4..6].iter().all(|bits| *bits == NAN_BF16));

        // The same empty table with an image token is a mismatch.
        let error = replace_input_embeds(
            &mut input_embeds,
            &[5, 10, 5],
            &[],
            &[0, 1, 1],
            10,
            &[],
            &[],
            HIDDEN,
        )
        .expect_err("an image token cannot be served from zero rows");
        assert!(error.contains("rows"), "unexpected error: {error}");
    }

    #[test]
    fn rgb_pad_to_patches_fills_every_element_of_every_patch() {
        const PS: usize = 2;
        const MEAN: f32 = 0.5;
        const STD: f32 = 0.25;
        const PAD_COLOR: f32 = 200.0;
        // Image 0: 2x1 grid, real 4x2 (full), byte values 1..24.
        let image0: Vec<u8> = (1..=24).map(|value| value as u8).collect();
        // Image 1: 3x1 grid, real 1x1, byte values 100..102, centered with
        // banker's rounding: gap_w = 6 - 1 = 5 -> left 2 (not 3),
        // gap_h = 2 - 1 = 1 -> top 0 (not 1).
        let image1 = vec![100u8, 101, 102];
        let mut raw = image0;
        raw.extend_from_slice(&image1);
        let cu_raw = [0i64, 24, 27];
        let real = [[4i32, 2], [1, 1]];
        let crops = [[2i32, 1], [3, 1]];
        let vit = [0i32, 2, 5];
        let total_patches = 5usize;
        let mut output = vec![NAN_BF16; total_patches * 3 * PS * PS];

        rgb_pad_to_patches(
            &raw,
            &cu_raw,
            &real,
            &crops,
            &vit,
            &mut output,
            PS,
            MEAN,
            STD,
            PAD_COLOR,
        )
        .expect("rgb pad to patches");

        // Reference: every patch element of both images, computed from the spec.
        let mut expected = Vec::new();
        let pad_val = bf16((PAD_COLOR / 255.0 - MEAN) / STD);
        for image in 0..2usize {
            let (n_vit_w, n_vit_h) = (crops[image][0] as usize, crops[image][1] as usize);
            let (real_w, real_h) = (real[image][0] as usize, real[image][1] as usize);
            let left = centered((n_vit_w * PS - real_w) as i64);
            let top = centered((n_vit_h * PS - real_h) as i64);
            let base = cu_raw[image] as usize;
            for local in 0..n_vit_w * n_vit_h {
                let tile_row = local / n_vit_w;
                let tile_col = local % n_vit_w;
                for c in 0..3usize {
                    for ph in 0..PS {
                        for pw in 0..PS {
                            let src_row = (tile_row * PS + ph) as i64 - top;
                            let src_col = (tile_col * PS + pw) as i64 - left;
                            let bits = if src_row >= 0
                                && src_row < real_h as i64
                                && src_col >= 0
                                && src_col < real_w as i64
                            {
                                let offset =
                                    base + (src_row as usize * real_w + src_col as usize) * 3 + c;
                                normalized(raw[offset], MEAN, STD)
                            } else {
                                pad_val
                            };
                            expected.push(bits);
                        }
                    }
                }
            }
        }
        assert_eq!(output, expected, "every element of every patch must match");
        assert!(
            !output.iter().any(|bits| *bits == NAN_BF16),
            "the sentinel must be gone everywhere"
        );

        // Spot checks that pin patch order and the RGB channel layout:
        // image 0 patch 0, channel 0, top-left pixel is byte 1.
        assert_eq!(output[0], normalized(1, MEAN, STD));
        // image 0 patch 1 (tile_col 1) top-left is pixel (0, 2) -> byte 7.
        assert_eq!(output[3 * PS * PS], normalized(7, MEAN, STD));
        // image 1 patch 0 is the left pad, its second column (pw 1) is pad too.
        assert_eq!(output[2 * 3 * PS * PS], pad_val);
        assert_eq!(output[2 * 3 * PS * PS + 1], pad_val);
        // image 1 patch 1 holds the single real pixel at (c 0, ph 0, pw 0) and
        // pad everywhere else: a transposed tile or away-from-zero left 3 /
        // top 1 would move it.
        let patch1 = (2 + 1) * 3 * PS * PS;
        assert_eq!(output[patch1], normalized(100, MEAN, STD));
        assert_eq!(output[patch1 + 1], pad_val);
        assert_eq!(output[patch1 + PS], pad_val);
        // The pixel sits at grid (0, 2): top 0, left 2.
        assert_eq!(output[patch1 + PS * PS], normalized(101, MEAN, STD));
    }

    #[test]
    fn rgb_pad_to_patches_rejects_inconsistent_geometry() {
        const PS: usize = 2;
        let image0: Vec<u8> = (1..=24).map(|value| value as u8).collect();
        let image1 = vec![100u8, 101, 102];
        let mut raw = image0;
        raw.extend_from_slice(&image1);
        let cu_raw = [0i64, 24, 27];
        let real = [[4i32, 2], [1, 1]];
        let crops = [[2i32, 1], [3, 1]];
        let vit = [0i32, 2, 5];
        let mut output = vec![NAN_BF16; 5 * 3 * PS * PS];

        // A patch prefix that disagrees with n_vit_w * n_vit_h. The output extent
        // matches the wrong prefix, so this reaches the shim's pre-pass.
        let mut short_output = vec![NAN_BF16; 4 * 3 * PS * PS];
        let error = rgb_pad_to_patches(
            &raw,
            &cu_raw,
            &real,
            &crops,
            &[0, 2, 4],
            &mut short_output,
            PS,
            0.5,
            0.25,
            200.0,
        )
        .expect_err("a short cu_seqlens_vit must be refused");
        assert!(
            error.contains("cu_seqlens_vit"),
            "unexpected error: {error}"
        );
        assert!(short_output.iter().all(|bits| *bits == NAN_BF16));

        // A real image larger than its grid.
        let error = rgb_pad_to_patches(
            &raw,
            &cu_raw,
            &[[5, 2], [1, 1]],
            &crops,
            &vit,
            &mut output,
            PS,
            0.5,
            0.25,
            200.0,
        )
        .expect_err("a real size outside the grid must be refused");
        assert!(error.contains("grid"), "unexpected error: {error}");
        assert!(output.iter().all(|bits| *bits == NAN_BF16));

        // A truncated raw buffer (byte prefix disagrees with real_w * real_h * 3).
        let error = rgb_pad_to_patches(
            &raw[..26],
            &cu_raw,
            &real,
            &crops,
            &vit,
            &mut output,
            PS,
            0.5,
            0.25,
            200.0,
        )
        .expect_err("a truncated raw buffer must be refused");
        assert!(error.contains("bytes"), "unexpected error: {error}");
        assert!(output.iter().all(|bits| *bits == NAN_BF16));

        // A zero std, an integral-required pad color and a zero patch size.
        assert!(rgb_pad_to_patches(
            &raw,
            &cu_raw,
            &real,
            &crops,
            &vit,
            &mut output,
            PS,
            0.5,
            0.0,
            200.0
        )
        .is_err());
        let error = rgb_pad_to_patches(
            &raw,
            &cu_raw,
            &real,
            &crops,
            &vit,
            &mut output,
            PS,
            0.5,
            0.25,
            17.5,
        )
        .expect_err("a non-integral pad color must be refused");
        assert!(error.contains("pad_color"), "unexpected error: {error}");
        assert!(rgb_pad_to_patches(
            &raw,
            &cu_raw,
            &real,
            &crops,
            &vit,
            &mut output,
            0,
            0.5,
            0.25,
            200.0
        )
        .is_err());
        assert!(output.iter().all(|bits| *bits == NAN_BF16));
    }

    /// The pool window of `patch`: base feature row, block coordinates and the
    /// valid count on ragged edges.
    fn pool_block(
        patch: usize,
        images_id: &[i64],
        crops: &[[i64; 2]],
        cu_downsp: &[i64],
        cu_seqlen: &[i64],
        ratio: usize,
    ) -> (usize, usize, usize, usize) {
        let image = images_id[patch] as usize;
        let width = crops[image][0] as usize;
        let height = crops[image][1] as usize;
        let downsp_w = (width + ratio - 1) / ratio;
        let downsp_id = patch - cu_downsp[image] as usize;
        let downsp_hid = downsp_id / downsp_w;
        let downsp_wid = downsp_id % downsp_w;
        let base = cu_seqlen[image] as usize;
        let valid_h = ratio.min(height - downsp_hid * ratio);
        let valid_w = ratio.min(width - downsp_wid * ratio);
        (base, downsp_hid, downsp_wid, valid_h * valid_w)
    }

    fn pool_expected_bf16(
        feature: &[u16],
        images_id: &[i64],
        crops: &[[i64; 2]],
        cu_downsp: &[i64],
        cu_seqlen: &[i64],
        ratio: usize,
        dim: usize,
    ) -> Vec<u16> {
        let mut out = Vec::new();
        for patch in 0..images_id.len() {
            let image = images_id[patch] as usize;
            let width = crops[image][0] as usize;
            let height = crops[image][1] as usize;
            let (base, downsp_hid, downsp_wid, valid) =
                pool_block(patch, images_id, crops, cu_downsp, cu_seqlen, ratio);
            let inv = 1.0f32 / valid as f32;
            for k in 0..dim {
                let mut acc = 0.0f32;
                for a in 0..ratio {
                    for b in 0..ratio {
                        let hid = downsp_hid * ratio + a;
                        let wid = downsp_wid * ratio + b;
                        if hid < height && wid < width {
                            acc += bf16_from_bits(feature[(base + hid * width + wid) * dim + k]);
                        }
                    }
                }
                out.push(bf16(acc * inv));
            }
        }
        out
    }

    fn concat_expected_bf16(
        feature: &[u16],
        images_id: &[i64],
        crops: &[[i64; 2]],
        cu_downsp: &[i64],
        cu_seqlen: &[i64],
        ratio: usize,
        dim: usize,
    ) -> Vec<u16> {
        let mut out = Vec::new();
        for patch in 0..images_id.len() {
            let image = images_id[patch] as usize;
            let width = crops[image][0] as usize;
            let height = crops[image][1] as usize;
            let (base, downsp_hid, downsp_wid, _) =
                pool_block(patch, images_id, crops, cu_downsp, cu_seqlen, ratio);
            for k in 0..dim {
                for a in 0..ratio {
                    for b in 0..ratio {
                        let hid = downsp_hid * ratio + a;
                        let wid = downsp_wid * ratio + b;
                        if hid < height && wid < width {
                            out.push(feature[(base + hid * width + wid) * dim + k]);
                        } else {
                            out.push(0);
                        }
                    }
                }
            }
        }
        out
    }

    /// Two images with a ragged edge: (3, 3) and (4, 2) at ratio 2 -> 4 + 2
    /// output patches over 17 feature rows, dim 2.
    fn downsample_case() -> (Vec<u16>, Vec<i64>, Vec<[i64; 2]>, Vec<i64>, Vec<i64>) {
        let crops = vec![[3i64, 3], [4, 2]];
        let images_id = vec![0i64, 0, 0, 0, 1, 1];
        let cu_downsp = vec![0i64, 4, 6];
        let cu_seqlen = vec![0i64, 9, 17];
        let mut feature = Vec::new();
        for patch in 0..17usize {
            for k in 0..2usize {
                feature.push(bf16((patch * 4 + k + 1) as f32));
            }
        }
        (feature, images_id, crops, cu_downsp, cu_seqlen)
    }

    #[test]
    fn batch_downsample_pools_every_output_element() {
        const DIM: usize = 2;
        const RATIO: usize = 2;
        let (feature, images_id, crops, cu_downsp, cu_seqlen) = downsample_case();
        let mut sum = vec![NAN_BF16; 6 * DIM];
        batch_downsample_bf16(
            &feature,
            &images_id,
            &crops,
            &cu_downsp,
            &cu_seqlen,
            RATIO,
            DIM,
            true,
            None,
            Some(&mut sum),
        )
        .expect("bf16 mean pool");

        let expected = pool_expected_bf16(
            &feature, &images_id, &crops, &cu_downsp, &cu_seqlen, RATIO, DIM,
        );
        assert_eq!(sum, expected, "every pooled element must match");
        assert!(!sum.iter().any(|bits| *bits == NAN_BF16));

        // The block window is not shifted: patch 0 averages rows 0, 1, 3, 4
        // (k 0: 1, 5, 13, 17 -> 9). A window that started one column later would
        // average rows 1, 2, 4, 5 (k 0: 5, 9, 17, 21 -> 13).
        assert_eq!(sum[0], bf16(9.0));
        assert_ne!(sum[0], bf16(13.0));
        // The ragged bottom-right block of image 0 has a valid count of 1:
        // patch 3 is the fourth row of the (2 x 2) window grid, feature row 8.
        assert_eq!(sum[3 * DIM], feature[8 * DIM]);
        assert_eq!(sum[3 * DIM + 1], feature[8 * DIM + 1]);
    }

    #[test]
    fn batch_downsample_concats_every_output_element() {
        const DIM: usize = 2;
        const RATIO: usize = 2;
        let (feature, images_id, crops, cu_downsp, cu_seqlen) = downsample_case();
        let mut embeds = vec![NAN_BF16; 6 * DIM * RATIO * RATIO];
        batch_downsample_bf16(
            &feature,
            &images_id,
            &crops,
            &cu_downsp,
            &cu_seqlen,
            RATIO,
            DIM,
            false,
            Some(&mut embeds),
            None,
        )
        .expect("bf16 concat");

        let expected = concat_expected_bf16(
            &feature, &images_id, &crops, &cu_downsp, &cu_seqlen, RATIO, DIM,
        );
        assert_eq!(embeds, expected, "every concatenated element must match");
        assert!(!embeds.iter().any(|bits| *bits == NAN_BF16));
        // The ragged corner of image 0 (w = h = 3) writes +0, not a sentinel:
        // patch 3, k 0, (a, b) == (1, 1) is out of grid.
        assert_eq!(embeds[(3 * DIM) * RATIO * RATIO + 3], 0);
        // Patch 0 k 0 copies feature row 0 element 0 into (0, 0).
        assert_eq!(embeds[0], feature[0]);
        // Patch 0 k 1 (a 0, b 1) copies feature row 1 element 1.
        assert_eq!(embeds[RATIO * RATIO + 1], feature[1 * DIM + 1]);
    }

    #[test]
    fn batch_downsample_sink_dtype_rounds_once() {
        const DIM: usize = 1;
        const RATIO: usize = 3;
        // One 4x4 image at ratio 3 -> 2 x 2 output patches with valid counts
        // 9, 3, 3, 1. The top-right block sums 1 + 2 + 4 = 7 over 3 valid cells.
        let crops = vec![[4i64, 4]];
        let images_id = vec![0i64, 0, 0, 0];
        let cu_downsp = vec![0i64, 4];
        let cu_seqlen = vec![0i64, 16];
        let mut feature_f32 = vec![0.0f32; 16];
        for (patch, value) in [(3usize, 1.0f32), (7, 2.0), (11, 4.0), (15, 1.0)] {
            feature_f32[patch] = value;
        }
        let feature_bf16: Vec<u16> = feature_f32.iter().map(|value| bf16(*value)).collect();

        let mut sum_f32 = vec![-1.0f32; 4];
        batch_downsample_f32(
            &feature_f32,
            &images_id,
            &crops,
            &cu_downsp,
            &cu_seqlen,
            RATIO,
            DIM,
            true,
            None,
            Some(&mut sum_f32),
        )
        .expect("f32 mean pool");

        let mut sum_bf16 = vec![NAN_BF16; 4];
        batch_downsample_bf16(
            &feature_bf16,
            &images_id,
            &crops,
            &cu_downsp,
            &cu_seqlen,
            RATIO,
            DIM,
            true,
            None,
            Some(&mut sum_bf16),
        )
        .expect("bf16 mean pool");

        let inv = 1.0f32 / 3.0f32;
        let expected = 7.0f32 * inv;
        assert_eq!(sum_f32, [0.0, expected, 0.0, 1.0]);
        assert_eq!(sum_bf16, [bf16(0.0), bf16(expected), bf16(0.0), bf16(1.0)]);
        // The bf16 sink really rounded: the widened value is not the f32 result.
        assert_ne!(bf16_from_bits(sum_bf16[1]), expected);
    }

    #[test]
    fn batch_downsample_rejects_inconsistent_tables_and_sinks() {
        const DIM: usize = 2;
        const RATIO: usize = 2;
        let (feature, images_id, crops, cu_downsp, cu_seqlen) = downsample_case();
        let mut sum = vec![NAN_BF16; 6 * DIM];

        // images_id points a patch at the wrong image.
        let mut bad_id = images_id.clone();
        bad_id[0] = 1;
        let error = batch_downsample_bf16(
            &feature,
            &bad_id,
            &crops,
            &cu_downsp,
            &cu_seqlen,
            RATIO,
            DIM,
            true,
            None,
            Some(&mut sum),
        )
        .expect_err("a mis-pointed images_id must be refused");
        assert!(error.contains("range"), "unexpected error: {error}");
        assert!(sum.iter().all(|bits| *bits == NAN_BF16));

        // A cu_seqlen that disagrees with w * h.
        let mut bad_cu = cu_seqlen.clone();
        bad_cu[1] = 10;
        let error = batch_downsample_bf16(
            &feature,
            &images_id,
            &crops,
            &cu_downsp,
            &bad_cu,
            RATIO,
            DIM,
            true,
            None,
            Some(&mut sum),
        )
        .expect_err("a stale cu_seqlen must be refused");
        assert!(error.contains("cu_seqlen["), "unexpected error: {error}");
        assert!(sum.iter().all(|bits| *bits == NAN_BF16));

        // A cu_seqlen_downsp that disagrees with ceil(w/d) * ceil(h/d).
        let mut bad_downsp = cu_downsp.clone();
        bad_downsp[1] = 5;
        let error = batch_downsample_bf16(
            &feature,
            &images_id,
            &crops,
            &bad_downsp,
            &cu_seqlen,
            RATIO,
            DIM,
            true,
            None,
            Some(&mut sum),
        )
        .expect_err("a stale cu_seqlen_downsp must be refused");
        assert!(
            error.contains("cu_seqlen_downsp["),
            "unexpected error: {error}"
        );
        assert!(sum.iter().all(|bits| *bits == NAN_BF16));

        // Sink selection: exactly one of the two, and it must match the path.
        assert!(batch_downsample_bf16(
            &feature, &images_id, &crops, &cu_downsp, &cu_seqlen, RATIO, DIM, true, None, None,
        )
        .is_err());
        let mut both = vec![NAN_BF16; 6 * DIM];
        assert!(batch_downsample_bf16(
            &feature,
            &images_id,
            &crops,
            &cu_downsp,
            &cu_seqlen,
            RATIO,
            DIM,
            true,
            Some(&mut both),
            Some(&mut sum),
        )
        .is_err());
        let mut wrong_sink = vec![NAN_BF16; 6 * DIM * RATIO * RATIO];
        assert!(batch_downsample_bf16(
            &feature,
            &images_id,
            &crops,
            &cu_downsp,
            &cu_seqlen,
            RATIO,
            DIM,
            true,
            Some(&mut wrong_sink),
            None,
        )
        .is_err());
        assert!(sum.iter().all(|bits| *bits == NAN_BF16));
        assert!(wrong_sink.iter().all(|bits| *bits == NAN_BF16));

        // Scalars / shapes.
        assert!(batch_downsample_bf16(
            &feature,
            &images_id,
            &crops,
            &cu_downsp,
            &cu_seqlen,
            0,
            DIM,
            true,
            None,
            Some(&mut sum),
        )
        .is_err());
        assert!(batch_downsample_bf16(
            &feature,
            &images_id,
            &crops,
            &cu_downsp,
            &cu_seqlen,
            RATIO,
            3,
            true,
            None,
            Some(&mut sum),
        )
        .is_err());
        assert!(batch_downsample_bf16(
            &feature,
            &images_id,
            &crops,
            &cu_downsp,
            &cu_seqlen,
            RATIO,
            0,
            true,
            None,
            Some(&mut sum),
        )
        .is_err());
        assert!(sum.iter().all(|bits| *bits == NAN_BF16));
    }

    #[test]
    fn batch_downsample_accepts_an_empty_output_set() {
        const DIM: usize = 2;
        // One cached-image placeholder row produces no output patch.
        let crops = vec![[0i64, 0]];
        let feature: Vec<u16> = Vec::new();
        let mut sum: Vec<u16> = Vec::new();
        batch_downsample_bf16(
            &feature,
            &[],
            &crops,
            &[0i64, 0],
            &[0i64, 0],
            2,
            DIM,
            true,
            None,
            Some(&mut sum),
        )
        .expect("an all-cached batch has no output patch");
        assert!(sum.is_empty());
    }
}

/// Guard for the comparison the CUDA parity tests rely on: a mutated copy is
/// never equal, so a byte-exact assertion cannot pass by accident. Runs in the
/// sandbox (no CUDA, no `#[ignore]`).
#[cfg(test)]
mod parity_guard {
    #[test]
    fn parity_helper_detects_a_mutated_buffer() {
        let oracle: Vec<u16> = (0..48).map(|i| (i * 131 + 7) as u16).collect();
        let mut cuda = oracle.clone();
        assert_eq!(oracle, cuda, "identical buffers must compare equal");
        cuda[9] ^= 0x0001;
        assert_ne!(oracle, cuda, "a mutated buffer must be detected");
    }
}

/// CUDA vs host-oracle parity for the bound variants of the vision group
/// (`replace_input_embeds_tl/h4096`, `batch_downsample_tl/r2_d128_ds0|ds1`).
///
/// Compiled only in a `DS41F_WITH_CUDA_OPS=1` test build, so the sandbox
/// reports zero of these tests even under `--ignored`. On a GPU host run:
/// `cargo test -p ds41f-shim -- --ignored cuda_parity`.
///
/// Every test asserts `d41f_cuda_ops_active() == 1` first (that value can only
/// come from an nvcc-compiled launcher), then the group's variant count, then
/// after each dispatch the variant name recorded by the launcher, so a
/// host-reference fallback cannot masquerade as a CUDA run. Inputs and outputs
/// live in `cudaMalloc` memory and the oracle side is the always-linked `_ref`
/// alias, run on host copies of the same inputs.
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::*;
    use core::ffi::c_void;
    use ds41f_sys::abi::status;

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn d41f_cuda_ops_active() -> u32;
        fn d41f_cuda_w4c_vision_variant_count() -> i32;
        fn d41f_cuda_w4c_vision_last_variant() -> *const core::ffi::c_char;
    }
    const H2D: i32 = 1;
    const D2H: i32 = 2;

    struct Dev {
        ptr: *mut c_void,
        bytes: usize,
    }

    impl Dev {
        fn new(bytes: usize) -> Dev {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let rc = unsafe { cudaMalloc(&mut ptr, bytes.max(1)) };
            assert_eq!(rc, 0, "cudaMalloc({bytes})");
            Dev { ptr, bytes }
        }

        fn put<T: Copy>(&self, values: &[T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "put size");
            let rc = unsafe { cudaMemcpy(self.ptr, values.as_ptr().cast(), self.bytes, H2D) };
            assert_eq!(rc, 0, "cudaMemcpy H2D");
        }

        fn get<T: Copy>(&self, values: &mut [T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "get size");
            let rc = unsafe { cudaMemcpy(values.as_mut_ptr().cast(), self.ptr, self.bytes, D2H) };
            assert_eq!(rc, 0, "cudaMemcpy D2H");
        }
    }

    impl Drop for Dev {
        fn drop(&mut self) {
            unsafe {
                cudaFree(self.ptr);
            }
        }
    }

    fn t1(ptr: *mut c_void, len: i64, dtype_code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [len, 0, 0, 0],
            stride: [1, 0, 0, 0],
            ndim: 1,
            dtype: dtype_code,
        }
    }

    fn t2(ptr: *mut c_void, rows: i64, cols: i64, dtype_code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [cols, 1, 0, 0],
            ndim: 2,
            dtype: dtype_code,
        }
    }

    fn t4(ptr: *mut c_void, d0: i64, d1: i64, d2: i64, d3: i64, dtype_code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [d0, d1, d2, d3],
            stride: [d1 * d2 * d3, d2 * d3, d3, 1],
            ndim: 4,
            dtype: dtype_code,
        }
    }

    fn assert_cuda_path() {
        assert_eq!(unsafe { d41f_cuda_ops_active() }, 1, "not a CUDA build");
        assert_eq!(
            unsafe { d41f_cuda_w4c_vision_variant_count() },
            6,
            "launcher variant count"
        );
    }

    fn assert_variant(expected: &str) {
        let ptr = unsafe { d41f_cuda_w4c_vision_last_variant() };
        assert!(!ptr.is_null(), "no variant recorded");
        let got = unsafe { core::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .expect("variant name is utf8");
        assert_eq!(got, expected, "dispatch selected the wrong variant");
    }

    /// Exact bf16 bit pattern of a small integer (|v| <= 256 is representable).
    fn bf16_int(value: i32) -> u16 {
        ((value as f32).to_bits() >> 16) as u16
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_replace_input_embeds() {
        // The original hidden-4096 export. Still bound for regression; the V4.1 aligner produces
        // hidden 5120 (the next test).
        replace_case(4096, "replace_input_embeds_tl/h4096");
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_replace_input_embeds_h5120() {
        // The W5V export the V4.1 vision tower actually calls.
        replace_case(5120, "replace_input_embeds_tl/h5120");
    }

    fn replace_case(hidden: i64, expected_variant: &str) {
        assert_cuda_path();
        const IMAGE_TOKEN: i32 = 10;
        let ids = [5i32, 10, 10, 90, 7, 10];
        let offsets = [0i32, 1, 2, 2, 2, 3];
        let pad_ids = [90i32];
        let num_tokens = ids.len() as i64;
        let img_rows = 3i64;
        let mut input_embeds = vec![0x7E00u16; (num_tokens * hidden) as usize];
        let images: Vec<u16> = (0..(img_rows * hidden) as usize)
            .map(|i| (i * 7 + 3) as u16)
            .collect();
        let pads: Vec<u16> = (0..hidden as usize).map(|i| (i * 13 + 1) as u16).collect();
        let mut cuda_out = input_embeds.clone();
        let mut ref_out = input_embeds.clone();

        let d_in = Dev::new(core::mem::size_of_val(&cuda_out[..]));
        d_in.put(&cuda_out);
        let d_ids = Dev::new(core::mem::size_of_val(&ids[..]));
        d_ids.put(&ids);
        let d_off = Dev::new(core::mem::size_of_val(&offsets[..]));
        d_off.put(&offsets);
        let d_img = Dev::new(core::mem::size_of_val(&images[..]));
        d_img.put(&images);
        let d_pad_ids = Dev::new(core::mem::size_of_val(&pad_ids[..]));
        d_pad_ids.put(&pad_ids);
        let d_pads = Dev::new(core::mem::size_of_val(&pads[..]));
        d_pads.put(&pads);

        let mut t_in = t2(d_in.ptr, num_tokens, hidden, dtype::BF16);
        let t_ids = t1(d_ids.ptr, num_tokens, dtype::I32);
        let t_off = t1(d_off.ptr, num_tokens, dtype::I32);
        let t_img = t2(d_img.ptr, img_rows, hidden, dtype::BF16);
        let t_pad_ids = t1(d_pad_ids.ptr, pad_ids.len() as i64, dtype::I32);
        let t_pads = t2(d_pads.ptr, 1, hidden, dtype::BF16);
        let code = unsafe {
            ffi::d41f_vision_replace_input_embeds_impl(
                &mut t_in,
                &t_ids,
                &t_img,
                &t_off,
                &t_pad_ids,
                &t_pads,
                IMAGE_TOKEN,
                hidden as i32,
                crate::stream::entry_or_refuse("d41f_vision_replace_input_embeds_impl"),
            )
        };
        assert_eq!(code, status::OK, "hidden {hidden}: {}", crate::last_error());
        assert_variant(expected_variant);
        d_in.get(&mut cuda_out);

        let mut t_in = t2(ref_out.as_mut_ptr().cast(), num_tokens, hidden, dtype::BF16);
        let t_ids = t1(ids.as_ptr() as *mut c_void, num_tokens, dtype::I32);
        let t_off = t1(offsets.as_ptr() as *mut c_void, num_tokens, dtype::I32);
        let t_img = t2(images.as_ptr() as *mut c_void, img_rows, hidden, dtype::BF16);
        let t_pad_ids = t1(pad_ids.as_ptr() as *mut c_void, 1, dtype::I32);
        let t_pads = t2(pads.as_ptr() as *mut c_void, 1, hidden, dtype::BF16);
        let code = unsafe {
            ffi::d41f_vision_replace_input_embeds_ref(
                &mut t_in,
                &t_ids,
                &t_img,
                &t_off,
                &t_pad_ids,
                &t_pads,
                IMAGE_TOKEN,
                hidden as i32,
                crate::stream::entry_or_refuse("d41f_vision_replace_input_embeds_ref"),
            )
        };
        assert_eq!(code, status::OK, "ref hidden {hidden}: {}", crate::last_error());
        assert_eq!(cuda_out, ref_out, "hidden {hidden}: byte mismatch");
        // The image and pad rows landed, and the untouched rows kept the sentinel.
        assert_eq!(
            &cuda_out[(hidden as usize)..2 * hidden as usize],
            &images[0..hidden as usize],
            "token 1 must take images row 0"
        );
        assert_eq!(
            &cuda_out[3 * hidden as usize..4 * hidden as usize],
            &pads[0..hidden as usize],
            "token 3 must take pad row 0"
        );
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_batch_downsample_r3_d1024_ds0() {
        assert_cuda_path();
        // Bound variant: batch_downsample_tl/r3_d1024_ds0_bf16, the geometry the
        // V4.1 tower calls (concat, 1024*3*3 = 9216 -> aligner Linear(9216, 5120)).
        // Same two images as the r2 test, at ratio 3:
        //   (3,3) -> ceil(3/3) * ceil(3/3) = 1 patch
        //   (4,2) -> ceil(4/3) * ceil(2/3) = 2 patches
        const DIM: i64 = 1024;
        const RATIO: i32 = 3;
        // Patch 0 is image 0 (range [0,1)), patches 1 and 2 are image 1 (range [1,3)).
        let images_id = [0i64, 1, 1];
        let crops = [3i64, 3, 4, 2];
        let cu_downsp = [0i64, 1, 3];
        let cu_seqlen = [0i64, 9, 17];
        let num_patches = 17i64;
        let num_img = 2i64;
        let num_downsp = 3i64;
        let feature: Vec<u16> = (0..(num_patches * DIM) as usize)
            .map(|i| bf16_int((i % 251) as i32 - 125))
            .collect();
        let mut cuda_out =
            vec![0x7E00u16; (num_downsp * DIM * RATIO as i64 * RATIO as i64) as usize];
        let mut ref_out = cuda_out.clone();

        let d_feature = Dev::new(core::mem::size_of_val(&feature[..]));
        d_feature.put(&feature);
        let d_id = Dev::new(core::mem::size_of_val(&images_id[..]));
        d_id.put(&images_id);
        let d_crops = Dev::new(core::mem::size_of_val(&crops[..]));
        d_crops.put(&crops);
        let d_downsp = Dev::new(core::mem::size_of_val(&cu_downsp[..]));
        d_downsp.put(&cu_downsp);
        let d_culen = Dev::new(core::mem::size_of_val(&cu_seqlen[..]));
        d_culen.put(&cu_seqlen);
        let d_out = Dev::new(core::mem::size_of_val(&cuda_out[..]));
        d_out.put(&cuda_out);

        let t_feature = t2(d_feature.ptr, num_patches, DIM, dtype::BF16);
        let t_id = t1(d_id.ptr, num_downsp * 8, dtype::U8);
        let t_crops = t2(d_crops.ptr, num_img, 16, dtype::U8);
        let t_downsp = t1(d_downsp.ptr, (num_img + 1) * 8, dtype::U8);
        let t_culen = t1(d_culen.ptr, (num_img + 1) * 8, dtype::U8);
        let mut t_out = t4(d_out.ptr, num_downsp, DIM, RATIO as i64, RATIO as i64, dtype::BF16);
        let code = unsafe {
            ffi::d41f_vision_batch_downsample_impl(
                &t_feature,
                &t_id,
                &t_crops,
                &t_downsp,
                &t_culen,
                &mut t_out,
                core::ptr::null_mut(),
                RATIO,
                DIM as i32,
                0,
                crate::stream::entry_or_refuse("d41f_vision_batch_downsample_impl"),
            )
        };
        assert_eq!(code, status::OK, "concat: {}", crate::last_error());
        assert_variant("batch_downsample_tl/r3_d1024_ds0_bf16");
        d_out.get(&mut cuda_out);

        let t_feature = t2(feature.as_ptr() as *mut c_void, num_patches, DIM, dtype::BF16);
        let t_id = t1(images_id.as_ptr() as *mut c_void, num_downsp * 8, dtype::U8);
        let t_crops = t2(crops.as_ptr() as *mut c_void, num_img, 16, dtype::U8);
        let t_downsp = t1(cu_downsp.as_ptr() as *mut c_void, (num_img + 1) * 8, dtype::U8);
        let t_culen = t1(cu_seqlen.as_ptr() as *mut c_void, (num_img + 1) * 8, dtype::U8);
        let mut t_out = t4(
            ref_out.as_mut_ptr().cast(),
            num_downsp,
            DIM,
            RATIO as i64,
            RATIO as i64,
            dtype::BF16,
        );
        let code = unsafe {
            ffi::d41f_vision_batch_downsample_ref(
                &t_feature,
                &t_id,
                &t_crops,
                &t_downsp,
                &t_culen,
                // Concat (do_downsample == 0) writes images_embeds and requires
                // images_embeds_sum to be NULL (d41f_abi_w4c_vision.h:219-224).
                &mut t_out,
                core::ptr::null_mut(),
                RATIO,
                DIM as i32,
                0,
                crate::stream::entry_or_refuse("d41f_vision_batch_downsample_ref"),
            )
        };
        assert_eq!(code, status::OK, "ref concat: {}", crate::last_error());
        assert_eq!(cuda_out, ref_out, "concat byte mismatch");
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_batch_downsample() {
        assert_cuda_path();
        // Bound variants: batch_downsample_tl/r2_d128_ds0 (concat) and ds1
        // (mean pool), ratio 2, dim 128. Two images with a ragged edge:
        // (3,3) and (4,2) -> 4 + 2 output patches over 17 feature rows.
        const DIM: i64 = 128;
        const RATIO: i32 = 2;
        let images_id = [0i64, 0, 0, 0, 1, 1];
        let crops = [3i64, 3, 4, 2];
        let cu_downsp = [0i64, 4, 6];
        let cu_seqlen = [0i64, 9, 17];
        let num_patches = 17i64;
        let num_img = 2i64;
        let num_downsp = 6i64;
        let feature: Vec<u16> = (0..(num_patches * DIM) as usize)
            .map(|i| bf16_int((i % 251) as i32 - 125))
            .collect();
        let mut concat_out = vec![0x7E00u16; (num_downsp * DIM * RATIO as i64 * RATIO as i64) as usize];
        let mut pool_out = vec![0x7E00u16; (num_downsp * DIM) as usize];
        let mut cuda_concat = concat_out.clone();
        let mut cuda_pool = pool_out.clone();

        let d_feature = Dev::new(core::mem::size_of_val(&feature[..]));
        d_feature.put(&feature);
        let d_id = Dev::new(core::mem::size_of_val(&images_id[..]));
        d_id.put(&images_id);
        let d_crops = Dev::new(core::mem::size_of_val(&crops[..]));
        d_crops.put(&crops);
        let d_downsp = Dev::new(core::mem::size_of_val(&cu_downsp[..]));
        d_downsp.put(&cu_downsp);
        let d_culen = Dev::new(core::mem::size_of_val(&cu_seqlen[..]));
        d_culen.put(&cu_seqlen);
        let d_concat = Dev::new(core::mem::size_of_val(&cuda_concat[..]));
        d_concat.put(&cuda_concat);
        let d_pool = Dev::new(core::mem::size_of_val(&cuda_pool[..]));
        d_pool.put(&cuda_pool);

        // ds0: channel concat, sink (P, dim, ratio, ratio).
        let t_feature = t2(d_feature.ptr, num_patches, DIM, dtype::BF16);
        let t_id = t1(d_id.ptr, num_downsp * 8, dtype::U8);
        let t_crops = t2(d_crops.ptr, num_img, 16, dtype::U8);
        let t_downsp = t1(d_downsp.ptr, (num_img + 1) * 8, dtype::U8);
        let t_culen = t1(d_culen.ptr, (num_img + 1) * 8, dtype::U8);
        let mut t_concat = t4(d_concat.ptr, num_downsp, DIM, RATIO as i64, RATIO as i64, dtype::BF16);
        let code = unsafe {
            ffi::d41f_vision_batch_downsample_impl(
                &t_feature,
                &t_id,
                &t_crops,
                &t_downsp,
                &t_culen,
                &mut t_concat,
                core::ptr::null_mut(),
                RATIO,
                DIM as i32,
                0,
                crate::stream::entry_or_refuse("d41f_vision_batch_downsample_impl"),
            )
        };
        assert_eq!(code, status::OK, "concat: {}", crate::last_error());
        assert_variant("batch_downsample_tl/r2_d128_ds0");
        d_concat.get(&mut cuda_concat);

        // ds1: mean pool, sink (P, dim).
        let mut t_pool = t2(d_pool.ptr, num_downsp, DIM, dtype::BF16);
        let code = unsafe {
            ffi::d41f_vision_batch_downsample_impl(
                &t_feature,
                &t_id,
                &t_crops,
                &t_downsp,
                &t_culen,
                core::ptr::null_mut(),
                &mut t_pool,
                RATIO,
                DIM as i32,
                1,
                crate::stream::entry_or_refuse("d41f_vision_batch_downsample_impl"),
            )
        };
        assert_eq!(code, status::OK, "pool: {}", crate::last_error());
        assert_variant("batch_downsample_tl/r2_d128_ds1");
        d_pool.get(&mut cuda_pool);

        let t_feature = t2(feature.as_ptr() as *mut c_void, num_patches, DIM, dtype::BF16);
        let t_id = t1(images_id.as_ptr() as *mut c_void, num_downsp * 8, dtype::U8);
        let t_crops = t2(crops.as_ptr() as *mut c_void, num_img, 16, dtype::U8);
        let t_downsp = t1(cu_downsp.as_ptr() as *mut c_void, (num_img + 1) * 8, dtype::U8);
        let t_culen = t1(cu_seqlen.as_ptr() as *mut c_void, (num_img + 1) * 8, dtype::U8);
        let mut t_concat = t4(
            concat_out.as_mut_ptr().cast(),
            num_downsp,
            DIM,
            RATIO as i64,
            RATIO as i64,
            dtype::BF16,
        );
        let code = unsafe {
            ffi::d41f_vision_batch_downsample_ref(
                &t_feature,
                &t_id,
                &t_crops,
                &t_downsp,
                &t_culen,
                &mut t_concat,
                core::ptr::null_mut(),
                RATIO,
                DIM as i32,
                0,
                crate::stream::entry_or_refuse("d41f_vision_batch_downsample_ref"),
            )
        };
        assert_eq!(code, status::OK, "ref concat: {}", crate::last_error());
        let mut t_pool = t2(pool_out.as_mut_ptr().cast(), num_downsp, DIM, dtype::BF16);
        let code = unsafe {
            ffi::d41f_vision_batch_downsample_ref(
                &t_feature,
                &t_id,
                &t_crops,
                &t_downsp,
                &t_culen,
                core::ptr::null_mut(),
                &mut t_pool,
                RATIO,
                DIM as i32,
                1,
                crate::stream::entry_or_refuse("d41f_vision_batch_downsample_ref"),
            )
        };
        assert_eq!(code, status::OK, "ref pool: {}", crate::last_error());
        assert_eq!(cuda_concat, concat_out, "concat byte mismatch");
        assert_eq!(cuda_pool, pool_out, "pool byte mismatch");

        // Keep the host buffers alive across the ref calls above.
        let _ = (&feature, &images_id, &crops, &cu_downsp, &cu_seqlen);
    }
}

/// Non-GPU gates for this group's launcher (sandbox: no CUDA, no `#[ignore]`).
///
/// `launcher_geometry_matches_the_exported_host_stack` is the requirement that a
/// silently wrong launch geometry cannot ship: the launcher's table (in
/// `csrc/cuda/w4c_vision_cuda.cu`) must match the raw launch stack of the
/// exported `host.c`, slot by slot, for all six bound variants - the four original
/// ones and the two the V4.1 tower calls. The manifest's derived
/// `dyn_smem` / `smem` / parsed `grid` fields are NOT trusted.
///
/// `dispatch_reaches_both_w5v_variants` pins the other half: the two W5V rows
/// must actually be selected by the dispatchers (a table row nobody reads is
/// just as bad as a wrong one), and the UNSUPPORTED messages must name them.
#[cfg(test)]
mod launcher_geometry {
    use std::collections::BTreeMap;
    use std::path::Path;

    const LAUNCHER: &str = include_str!("../csrc/cuda/w4c_vision_cuda.cu");

    struct Row {
        id: String,
        variant: String,
        threads: i64,
        smem: i64,
        grid: String,
        host: String,
    }

    /// The expected grid variable in host.c for a table grid rule.
    fn grid_variable(rule: &str) -> &'static str {
        match rule {
            "GRID_NUM_TOKENS" => "num_tokens",
            "GRID_TOTAL_PATCHES" => "total_patches",
            "GRID_NUM_DOWNSP" => "num_downsampled_patch",
            other => panic!("unknown grid rule {other} in the vision launch table"),
        }
    }

    /// The six `D41F_W4C_VISION_LAUNCH(...)` rows, line continuations joined.
    fn table() -> Vec<Row> {
        let joined = LAUNCHER.replace("\\\n", " ");
        let start = joined
            .find("D41F_W4C_VISION_LAUNCH_TABLE(X)")
            .expect("the launcher must define D41F_W4C_VISION_LAUNCH_TABLE(X)");
        let block = &joined[start..];
        let mut rows = Vec::new();
        let mut cursor = 0usize;
        while let Some(offset) = block[cursor..].find("X(") {
            let at = cursor + offset;
            let body_start = at + 2; // skip "X("
            let body_end = body_start + block[body_start..].find(')').expect("row close");
            let body = &block[body_start..body_end];
            let fields: Vec<&str> = body.split(',').map(str::trim).collect();
            assert_eq!(fields.len(), 7, "a launch row has {} fields, expected 7", fields.len());
            rows.push(Row {
                id: fields[0].to_string(),
                variant: fields[1].trim_matches('"').to_string(),
                threads: fields[2].parse().unwrap_or_else(|_| panic!("{}: threads", fields[0])),
                smem: fields[3].parse().unwrap_or_else(|_| panic!("{}: smem", fields[0])),
                grid: fields[4].to_string(),
                host: fields[6].trim_matches('"').to_string(),
            });
            cursor = body_end;
        }
        rows
    }

    /// One launch stack of a `host.c`: the pushed scalar slots, both as raw source
    /// text (variable pushes such as the grid) and as numeric literals.
    struct Stack {
        rhs: BTreeMap<i64, String>,
        literals: BTreeMap<i64, i64>,
    }

    fn host_stack(path: &Path, kernel: usize) -> Stack {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        // The pushes of one launch precede its `if (<symbol>_packed == NULL) {`.
        let mut segments: Vec<(&str, &str)> = Vec::new();
        let mut cursor = 0usize;
        while let Some(offset) = text[cursor..].find("_packed == NULL)") {
            let marker = cursor + offset;
            let symbol_start = text[..marker].rfind("if (").expect("if ( prefix") + 4;
            let symbol = &text[symbol_start..marker];
            if !symbol.starts_with("__tvm_set_device") {
                segments.push((symbol, &text[cursor..marker]));
            }
            cursor = marker + "_packed == NULL)".len();
        }
        assert!(
            kernel < segments.len(),
            "{}: only {} launch segments, wanted #{}",
            path.display(),
            segments.len(),
            kernel
        );
        let (_, segment) = segments[kernel];

        let mut rhs = BTreeMap::new();
        let mut literals = BTreeMap::new();
        let mut rest = segment;
        while let Some(offset) = rest.find(")[") {
            let after = &rest[offset + 2..];
            let close = after.find(']').expect("slot index");
            let index: i64 = after[..close].parse().expect("slot index digits");
            let tail = &after[close..];
            // Scalar pushes carry the geometry; pointer pushes carry the tensors.
            if let Some(value_at) = tail.find(".v_int64) = ") {
                if value_at < 40 {
                    let value = &tail[value_at + ".v_int64) = ".len()..];
                    let value = &value[..value.find(';').expect("statement end")];
                    rhs.insert(index, value.trim().to_string());
                    let digits: String = value
                        .trim_start_matches('(')
                        .trim_start_matches('(')
                        .trim_start_matches("int64_t)")
                        .chars()
                        .take_while(|c| c.is_ascii_digit() || *c == '-')
                        .collect();
                    if let Ok(number) = digits.parse::<i64>() {
                        literals.insert(index, number);
                    }
                }
            }
            rest = &after[close..];
        }
        assert!(
            !rhs.is_empty(),
            "{}: no scalar stack slots parsed",
            path.display()
        );
        Stack { rhs, literals }
    }

    /// Parameter count of the k-th kernel of a variant, from its manifest. Only
    /// the derived `dyn_smem` / `smem` / `grid` fields are untrusted, not the
    /// emitted `params_cu_order`.
    fn param_count(variant_dir: &Path, kernel: usize) -> i64 {
        let path = variant_dir.join("manifest.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let mut starts: Vec<usize> = Vec::new();
        let mut cursor = 0usize;
        while let Some(offset) = text[cursor..].find("\"params_cu_order\"") {
            starts.push(cursor + offset);
            cursor += offset + "\"params_cu_order\"".len();
        }
        assert!(
            kernel < starts.len(),
            "{}: only {} params_cu_order blocks",
            path.display(),
            starts.len()
        );
        let begin = starts[kernel];
        let end = starts.get(kernel + 1).copied().unwrap_or(text.len());
        let decls = text[begin..end].matches("\"decl\"").count() as i64;
        assert!(decls > 0, "{}: kernel #{} has no params", path.display(), kernel);
        decls
    }

    #[test]
    fn launcher_geometry_matches_the_exported_host_stack() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../vendor/TileLang/kernels");
        let rows = table();
        assert_eq!(rows.len(), 6, "the table must cover the four original and the two V4.1 tower variants");
        assert_eq!(
            rows.iter().filter(|row| row.host.starts_with("w5v/")).count(),
            2,
            "the two W5V variants the V4.1 tower calls must be in the table"
        );
        for row in &rows {
            let host_path = root.join(&row.host);
            let variant_dir = host_path.parent().expect("host.c has a parent");
            // Every bound variant is a single-kernel export.
            let n = param_count(variant_dir, 0);
            let stack = host_stack(&host_path, 0);

            // Slot layout of the export: [args (n)..., grid.x, block.x, block.y,
            // block.z, dynamic smem, (trailing zero)].
            let grid = stack
                .rhs
                .get(&n)
                .unwrap_or_else(|| panic!("{}: no grid.x slot at {n}", row.id));
            let token = grid_variable(&row.grid);
            assert!(
                grid.contains(token),
                "{}: host.c pushes the grid slot as `{grid}`, the table says {} ({token})",
                row.id,
                row.grid
            );
            assert_eq!(
                stack.literals.get(&(n + 1)).copied(),
                Some(row.threads),
                "{}: block.x differs from the host stack",
                row.id
            );
            assert_eq!(stack.literals.get(&(n + 2)).copied(), Some(1), "{}: block.y", row.id);
            assert_eq!(stack.literals.get(&(n + 3)).copied(), Some(1), "{}: block.z", row.id);
            assert_eq!(
                stack.literals.get(&(n + 4)).copied(),
                Some(row.smem),
                "{}: dynamic smem differs from the host stack",
                row.id
            );
        }
        // Every bound vision kernel runs without dynamic shared memory.
        for row in &rows {
            assert_eq!(
                row.smem, 0,
                "{} must launch with no dynamic shared memory",
                row.id
            );
        }
    }

    #[test]
    fn dispatch_reaches_both_w5v_variants() {
        // A row that no dispatcher selects is a silent gap: the V4.1 tower would
        // still get UNSUPPORTED while the geometry gate stayed green.
        for needle in [
            "kVisionLaunches[kreplace_input_embeds_h5120]",
            "kVisionLaunches[kbatch_downsample_r3_d1024_ds0]",
        ] {
            assert!(
                LAUNCHER.contains(needle),
                "the dispatcher must select {needle}"
            );
        }
        // The UNSUPPORTED messages have to name both W5V variants so a rejected
        // (hidden, ratio, dim, do_downsample) tuple says what is bound.
        assert!(
            LAUNCHER.contains("replace_input_embeds_tl/h5120: hidden=5120"),
            "the replace_input_embeds rejection must name the h5120 variant"
        );
        assert!(
            LAUNCHER.contains("batch_downsample_tl/r3_d1024_ds0_bf16: ratio=3, dim=1024"),
            "the batch_downsample rejection must name the r3_d1024 variant"
        );
        // The variant names the launcher records must match the table's names.
        for variant in [
            "replace_input_embeds_tl/h4096",
            "replace_input_embeds_tl/h5120",
            "rgb_pad_to_patches_tl/p14",
            "batch_downsample_tl/r2_d128_ds0",
            "batch_downsample_tl/r2_d128_ds1",
            "batch_downsample_tl/r3_d1024_ds0_bf16",
        ] {
            assert!(
                LAUNCHER.contains(&format!("\"{variant}\"")),
                "the launch table must record the {variant} variant name"
            );
        }
    }
}

/// Fixture validity for the CUDA parity module, checkable without a GPU.
///
/// `_ref` validates *values* the launcher cannot read (the canonical image-token
/// prefix, the pad-id table, the per-image byte counts, the downsp prefix, which
/// sink must be NULL). A parity fixture that `_ref` rejects never reaches a
/// device comparison, and on the device that failure costs a whole GPU run: the two
/// W5V tests below therefore run the exact fixtures of
/// `cuda_parity::cuda_parity_replace_input_embeds_h5120` and
/// `cuda_parity::cuda_parity_batch_downsample_r3_d1024_ds0` against the oracle in
/// the sandbox, and print the oracle's rejection verbatim when it says no.
///
/// The first device run of the r3_d1024 test failed exactly here: the fixture
/// handed a non-NULL `images_embeds_sum` to the concat path, which the ABI
/// forbids (`d41f_abi_w4c_vision.h` lines 219-224: `images_embeds` is required
/// iff `do_downsample == 0` and `images_embeds_sum` is required iff
/// `do_downsample == 1`; `csrc/w4c_vision_ops.cpp` line 742-747 rejects the
/// all-or-nothing pair). Keep these two in lockstep with `cuda_parity`.
#[cfg(test)]
mod fixture_check {
    use core::ffi::c_void;

    use ds41f_sys::abi::{dtype, status, Tensor};

    use super::ffi;

    fn t1(ptr: *mut c_void, len: i64, code: i32) -> Tensor {
        Tensor { data: ptr, shape: [len, 0, 0, 0], stride: [1, 0, 0, 0], ndim: 1, dtype: code }
    }

    fn t2(ptr: *mut c_void, rows: i64, cols: i64, code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [cols, 1, 0, 0],
            ndim: 2,
            dtype: code,
        }
    }

    fn t4(ptr: *mut c_void, d0: i64, d1: i64, d2: i64, d3: i64, code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [d0, d1, d2, d3],
            stride: [d1 * d2 * d3, d2 * d3, d3, 1],
            ndim: 4,
            dtype: code,
        }
    }

    /// Exact bf16 bit pattern of a small integer (|v| <= 256 is representable).
    fn bf16_int(value: i32) -> u16 {
        ((value as f32).to_bits() >> 16) as u16
    }

    /// The fixture of `cuda_parity::cuda_parity_replace_input_embeds_h5120`.
    #[test]
    fn replace_input_embeds_h5120_parity_fixture_is_accepted_by_the_oracle() {
        const HIDDEN: i64 = 5120;
        const IMAGE_TOKEN: i32 = 10;
        let ids = [5i32, 10, 10, 90, 7, 10];
        let offsets = [0i32, 1, 2, 2, 2, 3];
        let pad_ids = [90i32];
        let num_tokens = ids.len() as i64;
        let img_rows = 3i64;
        let mut input_embeds = vec![0x7E00u16; (num_tokens * HIDDEN) as usize];
        let images: Vec<u16> =
            (0..(img_rows * HIDDEN) as usize).map(|i| (i * 7 + 3) as u16).collect();
        let pads: Vec<u16> = (0..HIDDEN as usize).map(|i| (i * 13 + 1) as u16).collect();

        let mut t_in = t2(input_embeds.as_mut_ptr().cast(), num_tokens, HIDDEN, dtype::BF16);
        let t_ids = t1(ids.as_ptr() as *mut c_void, num_tokens, dtype::I32);
        let t_off = t1(offsets.as_ptr() as *mut c_void, num_tokens, dtype::I32);
        let t_img = t2(images.as_ptr() as *mut c_void, img_rows, HIDDEN, dtype::BF16);
        let t_pad_ids = t1(pad_ids.as_ptr() as *mut c_void, 1, dtype::I32);
        let t_pads = t2(pads.as_ptr() as *mut c_void, 1, HIDDEN, dtype::BF16);
        let code = unsafe {
            ffi::d41f_vision_replace_input_embeds_ref(
                &mut t_in,
                &t_ids,
                &t_img,
                &t_off,
                &t_pad_ids,
                &t_pads,
                IMAGE_TOKEN,
                HIDDEN as i32,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::OK, "oracle rejects the h5120 fixture: {}", crate::last_error());
        // The fixture must actually exercise the scatter, not pass vacuously.
        assert_eq!(
            &input_embeds[HIDDEN as usize..2 * HIDDEN as usize],
            &images[0..HIDDEN as usize],
            "token 1 must take images row 0"
        );
        assert_eq!(
            &input_embeds[3 * HIDDEN as usize..4 * HIDDEN as usize],
            &pads[0..HIDDEN as usize],
            "token 3 must take pad row 0"
        );
    }

    /// The fixture of `cuda_parity::cuda_parity_batch_downsample_r3_d1024_ds0`.
    #[test]
    fn batch_downsample_r3_d1024_ds0_parity_fixture_is_accepted_by_the_oracle() {
        const DIM: i64 = 1024;
        const RATIO: i32 = 3;
        // Patch 0 is image 0 (range [0,1)), patches 1 and 2 are image 1 (range [1,3)).
        let images_id = [0i64, 1, 1];
        let crops = [3i64, 3, 4, 2];
        let cu_downsp = [0i64, 1, 3];
        let cu_seqlen = [0i64, 9, 17];
        let num_patches = 17i64;
        let num_img = 2i64;
        let num_downsp = 3i64;
        let feature: Vec<u16> = (0..(num_patches * DIM) as usize)
            .map(|i| bf16_int((i % 251) as i32 - 125))
            .collect();
        let mut out = vec![0x7E00u16; (num_downsp * DIM * RATIO as i64 * RATIO as i64) as usize];

        let t_feature = t2(feature.as_ptr() as *mut c_void, num_patches, DIM, dtype::BF16);
        let t_id = t1(images_id.as_ptr() as *mut c_void, num_downsp * 8, dtype::U8);
        let t_crops = t2(crops.as_ptr() as *mut c_void, num_img, 16, dtype::U8);
        let t_downsp = t1(cu_downsp.as_ptr() as *mut c_void, (num_img + 1) * 8, dtype::U8);
        let t_culen = t1(cu_seqlen.as_ptr() as *mut c_void, (num_img + 1) * 8, dtype::U8);
        let mut t_out = t4(out.as_mut_ptr().cast(), num_downsp, DIM, RATIO as i64, RATIO as i64,
                           dtype::BF16);
        // Concat: images_embeds is the sink, images_embeds_sum MUST be NULL.
        let code = unsafe {
            ffi::d41f_vision_batch_downsample_ref(
                &t_feature,
                &t_id,
                &t_crops,
                &t_downsp,
                &t_culen,
                &mut t_out,
                core::ptr::null_mut(),
                RATIO,
                DIM as i32,
                0,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(
            code,
            status::OK,
            "oracle rejects the r3_d1024 concat fixture: {}",
            crate::last_error()
        );
        // Non-vacuous: patch 0 is fully inside image 0 (3x3 window, w = h = 3),
        // so its (k=0, a=0, b=0) element is feature row 0; patch 1 (image 1,
        // h = 2) has hid = 2 outside the grid, so that element is zero-filled.
        assert_eq!(&out[0..1], &feature[0..1], "patch 0 must copy feature[0]");
        // Element (k=0, a=2, b=0) of patch 1 is index 9216 + 0*9 + 2*3 + 0.
        assert_eq!(out[9222], 0, "patch 1 row hid=2 is outside h=2 and must be zero");
    }
}
