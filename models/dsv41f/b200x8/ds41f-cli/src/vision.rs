//! Vision tower driver over the d41f C ABI: DeepInfer's vision path step by step
//! (V0..V20 below), each step on an existing ABI entry, with 18 taps compared
//! against DeepInfer's.
//!
//! This is the device twin of the geometry planner `ds41f_model::vision_geom` plus
//! the host oracle `ds41f_model::vision_host`: same layout, same patch layout, same
//! bf16 encoding, but every arithmetic step between pixels and `input_embeds` is a
//! call into the C ABI - `d41f_vision_rgb_pad_to_patches` (V7),
//! `d41f_gemm_nt_bf16_bias` (V8/V11/V15/V19),
//! `d41f_vision_apply_rotary_2d` (V13), `d41f_vision_attn_varlen` (V14),
//! `d41f_vision_swiglu` (V16), `d41f_gelu` (V19, the aligner activation),
//! `d41f_norm` (V10/V16/V17), `d41f_vision_batch_downsample` (V18) and
//! `d41f_vision_replace_input_embeds` (V20).
//!
//! # The one rule this file exists to keep
//!
//! The driver never computes a tap on the host. A step whose entry is missing, whose
//! exported variant bakes another geometry, or whose input was not produced becomes a
//! *named refusal* on stderr and in the manifest's `unsupported` list; it never falls
//! back to a host computation and it never writes a tap it did not get from an entry.
//! Four steps are host logic by contract rather than by convenience - the geometry
//! planner (V0/V1/V2), the prefix tables (V6'), the producer's byte accounting (V5)
//! and the rope table (V9, "no rope weight: the table is computed from config") - and
//! the manifest tags their taps `host-*` so they cannot be mistaken for entry output.
//!
//! # Reachability, stated plainly
//!
//! Every arithmetic step of the tower has an entry and a call site: patch
//! embedding, the 32 blocks (norm, qkv, rope on q/k, varlen attention, output
//! projection, SwiGLU, residuals through the fused norm), the final norm, the
//! concatenating downsample, the aligner (Linear + GELU + Linear) and the merge.
//! `--plan` therefore opens all 18 tower steps; the only step it reports is V0,
//! the engine's placeholder expansion, which this tree has no entry for by design
//! (the processor's `mm_image*` ids are not in the checkpoint) and which is printed
//! as a precondition rather than counted as a tower refusal.
//!
//! Gap G-V10 (no `d41f_norm` variant for d = 1024) is closed in the linked shim:
//! the residual row resolves through `xdim = 3` and the plain row through `xdim = 2`,
//! which is why every norm call asks `d41f_norm_variant` for *its own* flags instead
//! of reusing one tuple. If a future shim loses either row, the norm steps turn
//! `variant-miss` again and the plan says so instead of promising a run.
//!
//! `--check-abi` exercises the other half without a device: it builds the whole
//! descriptor set for every entry the tower calls and runs `d41f_check_tensor` on
//! every descriptor, then re-derives the header's own value rules (prefix sums,
//! real-size versus grid, canonical merge offsets) in host code, and prints the
//! norm variant the entry would resolve. A wrong dtype, stride, byte view or
//! geometry fails here, in the sandbox, rather than on the device.

#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use serde_json::{json, Value};

use ds41f_model::vision_geom::{
    attn_pos_id, compute_image_layout, expanded_image_token_len, mm_token_type, spatial_crop,
    GeometryParams, ImageBatchGeometry, ImageLayout, TOKEN_TYPE_IMAGE, TOKEN_TYPE_IMAGE_END,
    TOKEN_TYPE_IMAGE_NEW_LINE, TOKEN_TYPE_IMAGE_START,
};
use ds41f_model::vision_host::{rope_half, rope_rows};
use ds41f_sys::abi::{dtype, status, Tensor};

use crate::layer0::{
    backend_name, device_gate, element_size, ensure_backend, last_error, Buffer, DeviceGate, Weights,
};
use crate::tapio::{bf16_as_f32_tap, f32_tap, i32_tap, i64_tap, Taps};

// ---------------------------------------------------------------------------
// The gaps this driver refuses by name
// ---------------------------------------------------------------------------

/// G-V10: `d41f_norm` has no d = 1024 variant, and the tower is 1024 wide.
const G_NORM: (&str, &str) = (
    "G-V10",
    "d41f_norm is exported for d in {4096, 5120, 1280} only (kNormVariantTable in \
     csrc/w4b_quant_ops.cpp, D41F_NORM_VARIANT_COUNT = 10), and the vision tower's RMSNorm \
     width is vision_config.hidden_size = 1024 with eps 1e-6. The device dispatcher resolves \
     the tuple through d41f_norm_variant() and returns D41F_ERR_UNSUPPORTED when it misses, \
     so the three norm steps (V10 norm1, V16 norm2, V17 fc_norm) cannot run on a device \
     until the two d=1024 rows (bf16 residual and bf16 plain) are exported",
);

/// V0: the placeholder expansion belongs to the engine, not to this tree.
const G_EXPAND: (&str, &str) = (
    "V0-id-map",
    "the placeholder expansion (MultimodalProcessor.overwrite_prompt) needs the processor's \
     mm_image / mm_image_pad token ids, which the checkpoint config does not carry; the \
     engine produces v00_expanded_ids, not this driver",
);

/// V5: for an out-of-budget image the bytes are Pillow's, not ours.
const G_PRODUCER: (&str, &str) = (
    "G-V9",
    "images_raw and image_real_sizes are producer-owned: ImageOps.contain resamples an \
     out-of-budget image, so its delivered size is Pillow's answer, which this driver does not model. The \
     driver only accepts images whose target is not smaller than the source",
);

// ---------------------------------------------------------------------------
// ABI surface
//
// Only the entries this driver calls are declared, plus d41f_check_tensor and the
// two host-side gates --check-abi runs. The vision entries' descriptors are POD and
// repr(C), so a wrong mirror shows up as a rejected descriptor, not as bad numbers.
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NormArgs {
    pub flags: u32,
    pub xdim: i32,
    pub num_per_channels: i32,
    pub shared_sf_block_m: i32,
    pub reduce_dtype: i32,
    pub eps: f32,
    pub out_scale: f32,
}

/// `D41F_NORM_HAS_RESIDUAL`: residual / residual_out are non-null.
const NORM_HAS_RESIDUAL: u32 = 1;

/// `d41f_vision_attn_varlen_args`: five pointers, seven ints, one float.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VisionAttnArgs {
    pub q: *const Tensor,
    pub k: *const Tensor,
    pub v: *const Tensor,
    pub cu_seqlens: *const Tensor,
    pub out: *mut Tensor,
    pub num_heads: i32,
    pub head_dim: i32,
    pub batch: i32,
    pub causal: i32,
    pub window_left: i32,
    pub window_right: i32,
    pub num_splits: i32,
    pub softmax_scale: f32,
}

const _: () = assert!(core::mem::size_of::<VisionAttnArgs>() == 72);
const _: () = assert!(core::mem::offset_of!(VisionAttnArgs, out) == 32);
const _: () = assert!(core::mem::offset_of!(VisionAttnArgs, num_splits) == 64);
const _: () = assert!(core::mem::offset_of!(VisionAttnArgs, softmax_scale) == 68);

const _: () = assert!(core::mem::size_of::<NormArgs>() == 28);

mod ffi {
    use super::*;

    extern "C" {
        pub fn d41f_check_tensor(tensor: *const Tensor) -> i32;
        pub fn d41f_gemm_nt_bf16(
            a: *const Tensor,
            b: *const Tensor,
            d: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_gemm_nt_bf16_bias(
            a: *const Tensor,
            b: *const Tensor,
            bias: *const Tensor,
            d: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_gelu(x: *const Tensor, y: *mut Tensor, stream: *mut c_void) -> i32;
        pub fn d41f_norm(
            x: *const Tensor,
            y: *mut Tensor,
            w: *const Tensor,
            residual: *const Tensor,
            residual_out: *mut Tensor,
            sf: *mut Tensor,
            shared_sf: *mut Tensor,
            y_origin: *mut Tensor,
            args: *const NormArgs,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_norm_variant(
            d: i32,
            flags: u32,
            xdim: i32,
            num_per_channels: i32,
            shared_sf_block_m: i32,
            eps: f32,
            out_scale: f32,
        ) -> i32;
        pub fn d41f_vision_apply_rotary_2d(
            cos_sin_cache: *const Tensor,
            x: *mut Tensor,
            seqlen_offset: i32,
            interleaved: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn d41f_vision_swiglu(x: *const Tensor, out: *mut Tensor, stream: *mut c_void) -> i32;
        pub fn d41f_vision_attn_varlen(args: *const VisionAttnArgs, stream: *mut c_void) -> i32;
        pub fn d41f_vision_attn_varlen_fa4(args: *const VisionAttnArgs, max_seqlen: i32, device: i32, stream: *mut c_void) -> i32;
        pub fn d41f_vision_attn_fa4_status(buf: *mut core::ffi::c_char, buf_len: i32) -> i32;
        pub fn d41f_vision_rgb_pad_to_patches(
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
        pub fn d41f_vision_batch_downsample(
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
        pub fn d41f_vision_replace_input_embeds(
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
    }
}

/// Message the shim left for the last failing call (shared with the text driver).
fn last_error_text() -> String {
    last_error()
}

/// Runs `d41f_check_tensor` on one descriptor. Host code, no device.
pub fn check_tensor(t: &Tensor, what: &str) -> Result<(), String> {
    // SAFETY: `t` is a live descriptor for the duration of the call.
    let code = unsafe { ffi::d41f_check_tensor(t) };
    if code == status::OK {
        Ok(())
    } else {
        Err(format!("{what}: descriptor rejected ({code}: {})", last_error_text()))
    }
}

/// The status of one entry call: the code plus the shim's full message, so the
/// first failure can be printed as `step / entry / code / message` and attributed.
#[derive(Debug, Clone)]
pub struct EntryError {
    pub code: i32,
    pub message: String,
}

impl EntryError {
    pub fn text(&self) -> String {
        format!("code {}: {}", self.code, self.message)
    }
}

fn entry_result(code: i32) -> Result<(), EntryError> {
    if code == status::OK {
        Ok(())
    } else {
        Err(EntryError { code, message: last_error_text() })
    }
}

fn tap_read(buf: &Buffer, name: &'static str, shape: &[usize]) -> Result<crate::tapio::Tap, EntryError> {
    let bytes = buf
        .read()
        .map_err(|err| EntryError { code: status::ERR_BACKEND, message: err })?;
    Ok(bf16_as_f32_tap(name, shape, &bytes))
}

// ---------------------------------------------------------------------------
// geometry
// ---------------------------------------------------------------------------

/// `NORM_EPS = 1e-6` (`vit.py:24`), the tower's RMSNorm epsilon (not 1e-20).
pub const NORM_EPS: f32 = 1e-6;

/// `depth = 32` (`vit.py:29`), the block count the step table's repeat walks.
pub const BLOCK_REPEAT: usize = 32;

/// The tower's structure, read from `vision_config` and never defaulted.
///
/// The tower's constants: `p = 14`, `E = 1024`, `Hd = 16`,
/// `Dh = 64`, `D = 32`, `M = 2816`, `r = 3`, `H = 5120`. Structural values that
/// upstream hard-codes in `vit.py:26-34` are *derived* here from the config and
/// then checked against these constants, so a mismatched checkpoint
/// fails loud instead of producing a differently shaped tower.
#[derive(Debug, Clone)]
pub struct VGeo {
    pub depth: usize,
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub patch: usize,
    pub downsample: usize,
    pub max_n_token: usize,
    pub min_pixels: usize,
    pub theta: f64,
    /// `text_config.hidden_size`: the aligner's output width.
    pub llm_hidden: usize,
    /// `aligner.cfg.depth` = 2, i.e. one GELU between two Linears (`config.py:230`).
    pub aligner_depth: usize,
}

fn number(v: &Value, key: &str, default: Option<f64>) -> Result<f64, String> {
    match v.get(key) {
        Some(x) => x.as_f64().ok_or_else(|| format!("{key} is not a number")),
        None => default.ok_or_else(|| format!("config.json has no {key}")),
    }
}

impl VGeo {
    pub fn from_json(text: &str) -> Result<Self, String> {
        let root: Value = serde_json::from_str(text).map_err(|e| format!("parse config: {e}"))?;
        let v = root.get("vision_config").ok_or("config.json has no vision_config")?;
        let text_config = root.get("text_config").ok_or("config.json has no text_config")?;
        Ok(Self {
            depth: number(v, "num_hidden_layers", None)? as usize,
            hidden: number(v, "hidden_size", None)? as usize,
            heads: number(v, "num_attention_heads", None)? as usize,
            intermediate: number(v, "intermediate_size", None)? as usize,
            patch: number(v, "patch_size", None)? as usize,
            downsample: number(v, "downsample_ratio", None)? as usize,
            max_n_token: number(v, "max_image_tokens", None)? as usize,
            min_pixels: number(v, "min_pixels", None)? as usize,
            theta: number(v, "rope_theta", Some(10_000.0))?,
            llm_hidden: number(text_config, "hidden_size", None)? as usize,
            aligner_depth: 2,
        })
    }

    /// `Dh = E / Hd` = 64.
    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }

    /// `rope_half = Dh / 4` = 16 (`vit.py:181`, `:196`).
    pub fn rope_half(&self) -> usize {
        rope_half(self.head_dim())
    }

    /// `qkv.weight` rows = 3 * E = 3072.
    pub fn qkv_width(&self) -> usize {
        3 * self.hidden
    }

    /// `linear1` rows = 2 * M = 5632 (gate and up packed, `vit.py:130`).
    pub fn mlp_gate_width(&self) -> usize {
        2 * self.intermediate
    }

    /// `Linear` input width of the aligner = E * r^2 = 9216.
    pub fn aligner_in(&self) -> usize {
        self.hidden * self.downsample * self.downsample
    }

    /// `(i + 1) % recomputing_every_layer == 0 or i == DEPTH - 1` (`vit.py:189`)
    /// with `recomputing_every_layer = 2` (`config.py:223`): every odd block and
    /// the last one materialise `y + residual` in bf16.
    ///
    /// The driver does **not** materialise: it keeps the residual next to the
    /// activation and hands the pair to the next `d41f_norm`, whose fused add is
    /// the same bf16 addition with the same operands. There is no bf16 elementwise-add
    /// entry, so fusing is the only honest route, and it is bit-identical.
    pub fn materialises_residual(&self, block: usize) -> bool {
        (block + 1) % 2 == 0 || block == self.depth - 1
    }

    /// The planner parameters, from the same `vision_config`.
    pub fn geometry_params(&self) -> GeometryParams {
        GeometryParams {
            patch_size: self.patch,
            downsample_ratio: self.downsample,
            max_n_token: self.max_n_token,
            min_pixels: self.min_pixels,
            max_wh_ratio: None,
        }
    }

    /// Cross-checks the derived structure against the tower's fixed constants. A
    /// checkpoint whose tower is not this tower must fail here, not at step 8.
    pub fn check_against_the_contract(&self) -> Result<(), String> {
        for (what, got, want) in [
            ("patch_size", self.patch, 14usize),
            ("downsample_ratio", self.downsample, 3),
            ("hidden_size", self.hidden, 1024),
            ("num_attention_heads", self.heads, 16),
            ("intermediate_size", self.intermediate, 2816),
            ("num_hidden_layers", self.depth, 32),
            ("max_image_tokens", self.max_n_token, 1024),
            ("min_pixels", self.min_pixels, 295_936),
        ] {
            if got != want {
                return Err(format!(
                    "vision_config.{what} = {got}, but the vision tower driver fixes it at {want}: \
                     this checkpoint is not the tower the driver was written for"
                ));
            }
        }
        if self.head_dim() != 64 {
            return Err(format!(
                "head_dim = {}/{} = {}, the kernel fixes 64",
                self.hidden,
                self.heads,
                self.head_dim()
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// norm variant capability (G-V10)
// ---------------------------------------------------------------------------

/// The variant id `d41f_norm_variant` returns for a tuple, or `-1` when the
/// shim's table has no row for it (`D41F_NORM_VARIANT_NONE`).
pub fn norm_variant(d: usize, flags: u32, xdim: i32, eps: f32) -> i32 {
    // SAFETY: no pointers, no aliasing; the entry reads its static table only.
    unsafe { ffi::d41f_norm_variant(d as i32, flags, xdim, 0, 0, eps, 1.0) }
}

/// The `(variant, xdim)` the tower's norm call would reach, or `None` if the
/// width is unbound. Both xdims are tried because the resid rows of the bound
/// table bake `xdim = 3` while some plain rows bake 2 - the driver adapts the
/// descriptor tuple, never the tower's shape.
pub fn norm_capability(d: usize, flags: u32) -> Option<(i32, i32)> {
    for xdim in [3, 2] {
        let variant = norm_variant(d, flags, xdim, NORM_EPS);
        if variant >= 0 {
            return Some((variant, xdim));
        }
    }
    None
}

/// One row of the entry's norm-variant probe.
///
/// A NONE on one row does not mean the tower's norm is unbound: the residual row
/// of the table bakes `xdim = 3` and the plain row bakes 2, so each width is bound
/// at exactly one of the two tuples the probe asks. `width_bound` is the property
/// the plan and the check gate care about.
pub struct NormRow {
    pub tuple: String,
    pub variant: i32,
    pub flags: u32,
    pub width_bound: bool,
}

impl NormRow {
    /// The variant number, or why it is not there.
    pub fn verdict(&self) -> String {
        if self.variant >= 0 {
            return self.variant.to_string();
        }
        if self.width_bound {
            "NONE (this xdim is not a row; the other xdim binds the width)".to_string()
        } else {
            format!("NONE ({})", G_NORM.0)
        }
    }
}

/// The tuples `--check-abi` and `--plan` report, so the gap is visible in the
/// sandbox instead of on the device.
pub fn norm_variant_rows(geo: &VGeo) -> Vec<NormRow> {
    let mut rows = Vec::new();
    for (label, flags) in [("residual", NORM_HAS_RESIDUAL), ("plain", 0u32)] {
        let bound = norm_capability(geo.hidden, flags).is_some();
        for xdim in [3, 2] {
            rows.push(NormRow {
                tuple: format!(
                    "d={} flags=0x{flags:x} xdim={xdim} eps={NORM_EPS:e} ({label})",
                    geo.hidden
                ),
                variant: norm_variant(geo.hidden, flags, xdim, NORM_EPS),
                flags,
                width_bound: bound,
            });
        }
    }
    // The text layer's width, as a control: the table is reachable.
    rows.push(NormRow {
        tuple: format!("d=5120 flags=0x1 xdim=3 eps={NORM_EPS:e} (control, text width)"),
        variant: norm_variant(5120, NORM_HAS_RESIDUAL, 3, NORM_EPS),
        flags: NORM_HAS_RESIDUAL,
        width_bound: true,
    });
    rows
}

// ---------------------------------------------------------------------------
// descriptor plans
//
// One builder per entry the tower calls. Every extent is derived from `VGeo` and
// the batch geometry, so `--check-abi` and the device path take the same path.
// ---------------------------------------------------------------------------

/// V7: pad + normalise + patch split, plus the batch tables it consumes.
pub struct PatchPlan {
    pub raw: Buffer,
    pub cu_raw_bytes: Buffer,
    pub real_sizes: Buffer,
    pub spatial_crop: Buffer,
    pub cu_seqlens: Buffer,
    pub out: Buffer,
    pub patch_size: usize,
    pub total_patches: usize,
}

impl PatchPlan {
    /// `image` is the producer's tightly packed HWC RGB bytes for every surviving
    /// image; `batch` is the prefix-table set that describes them.
    pub fn build(image: &[u8], batch: &ImageBatchGeometry, patch_size: usize) -> Self {
        let n = batch.image_raw_sizes.len();
        // The header carries the i64 prefix table as a u8 byte view: shape
        // (8 * (n + 1)) with stride[0] == 1, so no value is narrowed.
        let cu = Buffer::from_bytes(&[8 * (n + 1)], dtype::U8, bytes_of_i64(&batch.cu_raw_bytes));
        let mut real = Vec::with_capacity(n * 2);
        for [w, h] in &batch.image_raw_sizes {
            real.push(*w);
            real.push(*h);
        }
        let mut crop = Vec::with_capacity(n * 2);
        for [w, h] in &batch.valid_spatial_crop {
            crop.push(*w);
            crop.push(*h);
        }
        let total_patches = *batch.cu_seqlens_vit.last().unwrap_or(&0) as usize;
        Self {
            raw: Buffer::from_bytes(&[image.len()], dtype::U8, image.to_vec()),
            cu_raw_bytes: cu,
            real_sizes: Buffer::from_bytes(&[n, 2], dtype::I32, bytes_of_i32(&real)),
            spatial_crop: Buffer::from_bytes(&[n, 2], dtype::I32, bytes_of_i32(&crop)),
            cu_seqlens: Buffer::from_bytes(
                &[n + 1],
                dtype::I32,
                bytes_of_i32(&batch.cu_seqlens_vit),
            ),
            out: Buffer::zeros(&[total_patches, 3, patch_size, patch_size], dtype::BF16),
            patch_size,
            total_patches,
        }
    }

    pub fn validate(&self, batch: &ImageBatchGeometry) -> Result<String, String> {
        for (what, tensor) in [
            ("image_raw_concat", &self.raw.tensor),
            ("cu_raw_bytes", &self.cu_raw_bytes.tensor),
            ("image_real_sizes", &self.real_sizes.tensor),
            ("images_spatial_crop", &self.spatial_crop.tensor),
            ("cu_seqlens_vit", &self.cu_seqlens.tensor),
            ("output", &self.out.tensor),
        ] {
            check_tensor(tensor, what)?;
        }
        // The header's value rules, re-derived here so a bad table fails without
        // a device: prefix monotone, byte counts exactly w * h * 3, and every
        // real size inside its grid (a larger image is rejected, not cropped).
        let n = batch.image_raw_sizes.len();
        // A length needs no host view, and asking for one aborts a device run: the buffer layer panics
        // deliberately rather than copying silently. The tower's CPU preprocessing shares these buffers.
        if self.cu_raw_bytes.bytes_len() != 8 * (n + 1) {
            return Err("cu_raw_bytes is not 8 * (num_imgs + 1) bytes".to_string());
        }
        if batch.cu_raw_bytes.first() != Some(&0) {
            return Err("cu_raw_bytes[0] != 0".to_string());
        }
        for index in 0..n {
            let expected =
                batch.image_raw_sizes[index][0] as i64 * batch.image_raw_sizes[index][1] as i64 * 3;
            if batch.cu_raw_bytes[index + 1] - batch.cu_raw_bytes[index] != expected {
                return Err(format!("cu_raw_bytes[{index}] does not delimit w * h * 3"));
            }
            let [w, h] = batch.valid_spatial_crop[index];
            let [real_w, real_h] = batch.image_raw_sizes[index];
            if real_w as i32 > w * self.patch_size as i32
                || real_h as i32 > h * self.patch_size as i32
            {
                return Err(format!(
                    "image {index}: real size {real_w}x{real_h} exceeds its grid {}x{}",
                    w * self.patch_size as i32,
                    h * self.patch_size as i32
                ));
            }
        }
        Ok(format!("{} image(s), {} patches, patch {}", n, self.total_patches, self.patch_size))
    }
}

fn bytes_of_i32(values: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_of_i64(values: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// One bf16 GEMM of the tower. The biased form (`d41f_gemm_nt_bf16_bias`)
/// is what every projection with a bias calls; the un-biased form is
/// `d41f_gemm_nt_bf16` on the same descriptors with `bias == None`.
pub struct GemmPlan {
    pub a: Buffer,
    pub b: Buffer,
    pub bias: Option<Buffer>,
    pub d: Buffer,
}

impl GemmPlan {
    pub fn build(n: usize, k: usize, o: usize, with_bias: bool) -> Self {
        Self {
            a: Buffer::zeros(&[n, k], dtype::BF16),
            b: Buffer::zeros(&[o, k], dtype::BF16),
            bias: if with_bias { Some(Buffer::zeros(&[o], dtype::BF16)) } else { None },
            d: Buffer::zeros(&[n, o], dtype::BF16),
        }
    }

    pub fn validate(&self) -> Result<String, String> {
        for (what, tensor) in [("a", &self.a.tensor), ("b", &self.b.tensor)] {
            check_tensor(tensor, what)?;
        }
        if let Some(bias) = &self.bias {
            check_tensor(&bias.tensor, "bias (d41f_gemm_nt_bf16_bias)")?;
            if bias.tensor.dims()[0] != self.b.tensor.dims()[0] {
                return Err("bias length is not the output width".to_string());
            }
        }
        check_tensor(&self.d.tensor, "d")?;
        Ok(format!(
            "[{}, {}] x [{}, {}]{}",
            self.a.tensor.dims()[0],
            self.a.tensor.dims()[1],
            self.b.tensor.dims()[0],
            self.b.tensor.dims()[1],
            if self.bias.is_some() { " + bias" } else { "" }
        ))
    }
}

/// V10/V16/V17: the RMSNorm with the fused residual add. `--check-abi` builds one
/// per call shape; the run keeps its buffers in `Tower` and passes the tuple this
/// plan prints.
pub struct NormPlan {
    pub x: Buffer,
    pub y: Buffer,
    pub w: Buffer,
    pub residual: Buffer,
    pub residual_out: Buffer,
    pub with_residual: bool,
    pub eps: f32,
}

impl NormPlan {
    pub fn build(n: usize, hidden: usize, with_residual: bool, eps: f32) -> Self {
        Self {
            x: Buffer::zeros(&[1, n, hidden], dtype::BF16),
            y: Buffer::zeros(&[1, n, hidden], dtype::BF16),
            w: Buffer::zeros(&[hidden], dtype::BF16),
            residual: Buffer::zeros(&[1, n, hidden], dtype::BF16),
            residual_out: Buffer::zeros(&[1, n, hidden], dtype::BF16),
            with_residual,
            eps,
        }
    }

    pub fn args(&self) -> NormArgs {
        NormArgs {
            flags: if self.with_residual { NORM_HAS_RESIDUAL } else { 0 },
            xdim: 3,
            num_per_channels: 0,
            shared_sf_block_m: 0,
            reduce_dtype: 0,
            eps: self.eps,
            out_scale: 1.0,
        }
    }

    pub fn validate(&self, d: usize) -> Result<String, String> {
        for (what, tensor) in [
            ("x", &self.x.tensor),
            ("y", &self.y.tensor),
            ("w", &self.w.tensor),
            ("residual", &self.residual.tensor),
            ("residual_out", &self.residual_out.tensor),
        ] {
            check_tensor(tensor, what)?;
        }
        let args = self.args();
        if self.with_residual && args.flags & NORM_HAS_RESIDUAL == 0 {
            return Err("a residual norm must set D41F_NORM_HAS_RESIDUAL".to_string());
        }
        if args.eps != NORM_EPS {
            return Err(format!("eps {} is not the tower's 1e-6", args.eps));
        }
        let variant = norm_variant(d, args.flags, args.xdim, args.eps);
        Ok(format!(
            "[1, {}, {}] bf16, residual={}, eps {:e}, variant {}",
            self.x.tensor.dims()[1],
            self.x.tensor.dims()[2],
            self.with_residual,
            self.eps,
            if variant < 0 { format!("NONE ({})", G_NORM.0) } else { variant.to_string() }
        ))
    }
}

/// V13: the 2-D rotary. `x` is the q or k projection viewed as [rows * heads, 64]
/// (one 64-wide row per head), and the cache is V9's gathered table with
/// each patch row repeated once per head - the entry walks rows, so position is
/// the row index.
pub struct RopePlan {
    pub cache: Buffer,
    pub x: Buffer,
    pub rows: usize,
}

impl RopePlan {
    pub fn build(rows: usize, heads: usize) -> Self {
        Self {
            cache: Buffer::zeros(&[rows * heads, 64], dtype::F32),
            x: Buffer::zeros(&[rows * heads, 64], dtype::BF16),
            rows,
        }
    }

    pub fn validate(&self) -> Result<String, String> {
        check_tensor(&self.cache.tensor, "cos_sin_cache")?;
        check_tensor(&self.x.tensor, "x")?;
        Ok(format!(
            "[{}, 64] f32 cache over [{} * heads, 64] bf16, interleaved=0, offset 0",
            self.cache.tensor.dims()[0],
            self.rows
        ))
    }
}

/// V14: the varlen non-causal attention.
pub struct AttnPlan {
    pub q: Buffer,
    pub k: Buffer,
    pub v: Buffer,
    pub cu_seqlens: Buffer,
    pub out: Buffer,
}

impl AttnPlan {
    pub fn build(rows: usize, heads: usize, batch: usize) -> Self {
        Self {
            q: Buffer::zeros(&[rows, heads, 64], dtype::BF16),
            k: Buffer::zeros(&[rows, heads, 64], dtype::BF16),
            v: Buffer::zeros(&[rows, heads, 64], dtype::BF16),
            cu_seqlens: Buffer::zeros(&[batch + 1], dtype::I32),
            out: Buffer::zeros(&[rows, heads, 64], dtype::BF16),
        }
    }

    pub fn args(&self, batch: usize) -> VisionAttnArgs {
        VisionAttnArgs {
            q: self.q.ptr(),
            k: self.k.ptr(),
            v: self.v.ptr(),
            cu_seqlens: self.cu_seqlens.ptr(),
            out: self.out.out_ptr(),
            num_heads: 16,
            head_dim: 64,
            batch: batch as i32,
            causal: 0,
            window_left: -1,
            window_right: -1,
            num_splits: 1,
            softmax_scale: 0.125,
        }
    }

    pub fn validate(&self, rows: usize) -> Result<String, String> {
        for (what, tensor) in [
            ("q", &self.q.tensor),
            ("k", &self.k.tensor),
            ("v", &self.v.tensor),
            ("cu_seqlens", &self.cu_seqlens.tensor),
            ("out", &self.out.tensor),
        ] {
            check_tensor(tensor, what)?;
        }
        Ok(format!(
            "[{rows}, {}, 64] bf16, {} sequence(s), non-causal, scale 0.125, num_splits 1",
            self.q.tensor.dims()[1],
            self.cu_seqlens.tensor.dims()[0] - 1
        ))
    }
}

/// V16: the SwiGLU, whose gate is the left half of a 5632-wide input.
pub struct SwiGluPlan {
    pub x: Buffer,
    pub out: Buffer,
}

impl SwiGluPlan {
    pub fn build(n: usize, cols: usize, hidden: usize) -> Self {
        Self {
            x: Buffer::zeros(&[n, cols], dtype::BF16),
            out: Buffer::zeros(&[n, hidden], dtype::BF16),
        }
    }

    pub fn validate(&self) -> Result<String, String> {
        check_tensor(&self.x.tensor, "x")?;
        check_tensor(&self.out.tensor, "out")?;
        Ok(format!(
            "[{}, {}] -> [{}, {}], gate = the left half",
            self.x.tensor.dims()[0],
            self.x.tensor.dims()[1],
            self.out.tensor.dims()[0],
            self.out.tensor.dims()[1]
        ))
    }
}

/// V19: the aligner's GELU, out of place (the entry rejects an alias).
pub struct GeluPlan {
    pub x: Buffer,
    pub y: Buffer,
}

impl GeluPlan {
    pub fn build(n: usize, width: usize) -> Self {
        Self {
            x: Buffer::zeros(&[n, width], dtype::BF16),
            y: Buffer::zeros(&[n, width], dtype::BF16),
        }
    }

    pub fn validate(&self) -> Result<String, String> {
        check_tensor(&self.x.tensor, "x")?;
        check_tensor(&self.y.tensor, "y")?;
        Ok(format!(
            "[{}, {}] bf16, erf form (nn.GELU() approximate='none'), out of place",
            self.x.tensor.dims()[0],
            self.x.tensor.dims()[1]
        ))
    }
}

/// V18: the channel-concat downsample (`do_downsample = 0`).
pub struct DownPlan {
    /// A descriptor probe for `images_feature`; the run passes a view of the
    /// final-norm output instead of a copy (the entry reads it through the
    /// descriptor, and a copy would be a device transfer for nothing).
    pub feature: Buffer,
    pub images_id: Buffer,
    pub spatial_crop: Buffer,
    pub cu_len_downsp: Buffer,
    pub cu_len: Buffer,
    pub embeds: Buffer,
    pub embeds_sum: Buffer,
    pub ratio: usize,
    pub dim: usize,
}

impl DownPlan {
    pub fn build(geo: &VGeo, batch: &ImageBatchGeometry) -> Self {
        let ratio = geo.downsample;
        let dim = geo.hidden;
        let num_down = batch.num_downsampled_patch;
        let patches = *batch.cu_seqlens_vit.last().unwrap_or(&0) as usize;
        let n = batch.image_raw_sizes.len();
        // The four int64 tables cross as u8 byte views (header comment): an
        // (n + 1) i64 table is 8 * (n + 1) bytes, a 2-D table is (n, 16) bytes.
        let mut cu_len_downsp = Vec::with_capacity(n + 1);
        cu_len_downsp.push(0i64);
        let mut cu_len = Vec::with_capacity(n + 1);
        cu_len.push(0i64);
        let mut down_total = 0i64;
        let mut patch_total = 0i64;
        for [w, h] in batch.valid_spatial_crop.iter() {
            let (w, h) = (*w as usize, *h as usize);
            down_total += (w.div_ceil(ratio) * h.div_ceil(ratio)) as i64;
            patch_total += (w * h) as i64;
            cu_len_downsp.push(down_total);
            cu_len.push(patch_total);
        }
        let mut crop_bytes = Vec::with_capacity(n * 16);
        for [w, h] in &batch.valid_spatial_crop {
            crop_bytes.extend_from_slice(&(*w as i64).to_le_bytes());
            crop_bytes.extend_from_slice(&(*h as i64).to_le_bytes());
        }
        let mut ids = Vec::with_capacity(num_down * 8);
        for image in 0..n {
            let span = (cu_len_downsp[image + 1] - cu_len_downsp[image]) as usize;
            for _ in 0..span {
                ids.extend_from_slice(&(image as i64).to_le_bytes());
            }
        }
        Self {
            feature: Buffer::zeros(&[patches.max(1), dim], dtype::BF16),
            images_id: Buffer::from_bytes(&[ids.len()], dtype::U8, ids),
            spatial_crop: Buffer::from_bytes(&[n, 16], dtype::U8, crop_bytes),
            cu_len_downsp: Buffer::from_bytes(
                &[8 * (n + 1)],
                dtype::U8,
                bytes_of_i64(&cu_len_downsp),
            ),
            cu_len: Buffer::from_bytes(&[8 * (n + 1)], dtype::U8, bytes_of_i64(&cu_len)),
            embeds: Buffer::zeros(&[num_down, dim, ratio, ratio], dtype::BF16),
            embeds_sum: Buffer::zeros(&[num_down.max(1), dim], dtype::BF16),
            ratio,
            dim,
        }
    }

    /// The triple the entry must be bound for. The V4.1 tower needs
    /// `(ratio = 3, dim = 1024, do_downsample = 0)`; the existing `(2, 128, *)`
    /// variants cannot serve it, which is why this variant had to be exported.
    pub fn chosen_variant(&self) -> (usize, usize, usize) {
        (self.ratio, self.dim, 0)
    }

    pub fn validate(&self, batch: &ImageBatchGeometry) -> Result<String, String> {
        for (what, tensor) in [
            ("images_feature", &self.feature.tensor),
            ("images_id", &self.images_id.tensor),
            ("images_spatial_crop", &self.spatial_crop.tensor),
            ("cu_seqlen_downsp", &self.cu_len_downsp.tensor),
            ("cu_seqlen", &self.cu_len.tensor),
            ("images_embeds", &self.embeds.tensor),
            (
                "images_embeds_sum (null for the concat path: do_downsample = 0)",
                &self.embeds_sum.tensor,
            ),
        ] {
            check_tensor(tensor, what)?;
        }
        let want = [
            batch.num_downsampled_patch as i64,
            self.dim as i64,
            self.ratio as i64,
            self.ratio as i64,
        ];
        if self.embeds.tensor.dims() != &want[..] {
            return Err(format!("images_embeds is {:?}", self.embeds.tensor.dims()));
        }
        let (ratio, dim, do_downsample) = self.chosen_variant();
        if (ratio, dim, do_downsample) != (3, 1024, 0) {
            return Err(format!(
                "the tower's variant is (3, 1024, 0), not ({ratio}, {dim}, {do_downsample})"
            ));
        }
        Ok(format!(
            "{} downsampled patches, dim {} * {}^2 = {}",
            batch.num_downsampled_patch,
            self.dim,
            self.ratio,
            self.dim * self.ratio * self.ratio
        ))
    }
}

/// V20: the embedding merge.
pub struct MergePlan {
    pub input_embeds: Buffer,
    pub token_type: Buffer,
    pub images_embeds: Buffer,
    pub offset: Buffer,
    pub pad_ids: Buffer,
    pub pad_embeds: Buffer,
    pub image_token_id: i32,
    pub hidden: usize,
}

impl MergePlan {
    /// `token_type` is `mm_token_type` (the *type* array, not the ids), and
    /// `image_rows` is the number of aligner rows the images produced.
    pub fn build(token_type: &[i32], image_rows: usize, hidden: usize) -> Self {
        let tokens = token_type.len();
        // The entry re-derives this prefix and rejects a stale table, so it is
        // built from the canonical definition: an inclusive count of image
        // tokens at or before t.
        let mut offset = Vec::with_capacity(tokens);
        let mut running = 0i32;
        for kind in token_type {
            if *kind == TOKEN_TYPE_IMAGE {
                running += 1;
            }
            offset.push(running);
        }
        Self {
            input_embeds: Buffer::zeros(&[tokens, hidden], dtype::BF16),
            token_type: Buffer::from_bytes(&[tokens], dtype::I32, bytes_of_i32(token_type)),
            images_embeds: Buffer::zeros(&[image_rows, hidden], dtype::BF16),
            offset: Buffer::from_bytes(&[tokens], dtype::I32, bytes_of_i32(&offset)),
            // The pad triple is [newline, start, end] (`vl_aligner.py:39-45`).
            pad_ids: Buffer::from_bytes(
                &[3],
                dtype::I32,
                bytes_of_i32(&[
                    TOKEN_TYPE_IMAGE_NEW_LINE,
                    TOKEN_TYPE_IMAGE_START,
                    TOKEN_TYPE_IMAGE_END,
                ]),
            ),
            pad_embeds: Buffer::zeros(&[3, hidden], dtype::BF16),
            image_token_id: TOKEN_TYPE_IMAGE,
            hidden,
        }
    }

    pub fn validate(&self, image_rows: usize) -> Result<String, String> {
        for (what, tensor) in [
            ("input_embeds", &self.input_embeds.tensor),
            ("input_ids (mm_token_type)", &self.token_type.tensor),
            ("images_embeds", &self.images_embeds.tensor),
            ("image_token_offset", &self.offset.tensor),
            ("image_pad_token_ids", &self.pad_ids.tensor),
            ("image_pad_embeds", &self.pad_embeds.tensor),
        ] {
            check_tensor(tensor, what)?;
        }
        // The last offset must equal the number of aligner rows: the entry
        // rejects a table that would leave an images row unused.
        let last = self
            .offset
            .read()?
            .chunks_exact(4)
            .last()
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .unwrap_or(0);
        if last as usize != image_rows {
            return Err(format!(
                "image_token_offset ends at {last}, but there are {image_rows} aligner rows"
            ));
        }
        Ok(format!(
            "{} tokens, {} image rows, hidden {}",
            self.token_type.tensor.dims()[0],
            image_rows,
            self.hidden
        ))
    }
}

/// The row-source table of the merge (contract tap `v17_merged_rows`, A grade).
///
/// One row per token: `[kind, rank]`. `kind` is 1 for a row written from
/// `images_embeds`, 2/3/4 for the newline/start/end pad rows, 0 for a row the
/// entry leaves alone; `rank` is the images row index (or -1). It is derived from
/// `mm_token_type`, which is *data* the merge-position test pins: no
/// arithmetic, and it is what makes "one row shifted" visible.
pub const SRC_UNTOUCHED: i32 = 0;
pub const SRC_IMAGE: i32 = 1;
pub const SRC_NEWLINE: i32 = 2;
pub const SRC_START: i32 = 3;
pub const SRC_END: i32 = 4;

pub fn merge_row_sources(token_type: &[i32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(token_type.len() * 2);
    let mut rank = 0i32;
    for kind in token_type {
        let (kind_code, index) = match *kind {
            TOKEN_TYPE_IMAGE => {
                rank += 1;
                (SRC_IMAGE, rank - 1)
            }
            TOKEN_TYPE_IMAGE_NEW_LINE => (SRC_NEWLINE, -1),
            TOKEN_TYPE_IMAGE_START => (SRC_START, -1),
            TOKEN_TYPE_IMAGE_END => (SRC_END, -1),
            _ => (SRC_UNTOUCHED, -1),
        };
        out.push(kind_code);
        out.push(index);
    }
    out
}

// ---------------------------------------------------------------------------
// the step table
// ---------------------------------------------------------------------------

/// Where a step's numbers come from. Host steps are computed by host logic (the
/// layout and metadata, the prefix tables, V9's table); they are tagged so that a tap can never
/// be mistaken for an entry's output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// Geometry produced by `ds41f_model::vision_geom` (layout, metadata, prefix tables).
    HostGeometry,
    /// The harness input: the producer's bytes (the fixture's).
    HostInput,
    /// A config-derived table with no weight and no kernel (V9's rope table).
    HostTable,
    /// A descriptor view: no entry, no transfer, no arithmetic (V12's split).
    HostView,
    /// An ABI entry.
    Entry,
    /// The engine produces it; this tree has no entry for it and never will.
    EngineSide,
}

impl Source {
    pub fn label(self) -> &'static str {
        match self {
            Source::HostGeometry => "host-geometry",
            Source::HostInput => "host-input",
            Source::HostTable => "host-table",
            Source::HostView => "host-view",
            Source::Entry => "abi-entry",
            Source::EngineSide => "engine-side",
        }
    }

    /// The word `--plan` prints for the capability.
    pub fn word(self) -> &'static str {
        match self {
            Source::Entry => "device",
            Source::EngineSide => "engine-side",
            _ => "host",
        }
    }

    /// `device` means every descriptor the entry receives is device memory; `host`
    /// means the step is host code by contract; `view` is a descriptor view.
    pub fn buffer_mode(self) -> &'static str {
        match self {
            Source::Entry => "device",
            Source::HostView => "view",
            Source::EngineSide => "-",
            _ => "host",
        }
    }
}

pub struct Step {
    pub id: &'static str,
    pub entry: &'static str,
    pub source: Source,
    /// Entry calls per invocation (a step with three GEMMs says 3).
    pub calls: usize,
    /// Taps the step produces when it runs. For the block-body steps they are
    /// emitted for block 0 only: the block-body taps cover the first block.
    pub taps: &'static [&'static str],
    /// Taps (v..), internal buffers and step ids (v..) this step consumes.
    pub needs: &'static [&'static str],
    /// Invocations per run: `BLOCK_REPEAT` for the block body, 1 otherwise.
    pub repeat: usize,
}

const fn step(
    id: &'static str,
    entry: &'static str,
    source: Source,
    calls: usize,
    taps: &'static [&'static str],
    needs: &'static [&'static str],
) -> Step {
    Step { id, entry, source, calls, taps, needs, repeat: 1 }
}

const fn block_view(
    id: &'static str,
    entry: &'static str,
    taps: &'static [&'static str],
    needs: &'static [&'static str],
) -> Step {
    Step { id, entry, source: Source::HostView, calls: 0, taps, needs, repeat: BLOCK_REPEAT }
}

const fn block_step(
    id: &'static str,
    entry: &'static str,
    calls: usize,
    taps: &'static [&'static str],
    needs: &'static [&'static str],
) -> Step {
    Step { id, entry, source: Source::Entry, calls, taps, needs, repeat: BLOCK_REPEAT }
}

/// The tower in the order the source runs it (V0..V20).
///
/// Step ids carry the stage numbers (V0..V20) so a refusal names its stage.
/// `v9_rope_table` sits after the patch embedding because V9 gathers the table at
/// V2's positions; the walker runs host
/// steps in table order and both orders are equivalent (the table depends on the
/// positions only).
///
/// Tap placement in the block body is "first block only": `v10_q` / `v11_k` are the *post-rope* q and k (that is what
/// makes the rope's column order visible), `v12_v` is the raw projection the rope
/// never touches.
pub const STEPS: &[Step] = &[
    step(
        "v0_placeholder_expand",
        "(engine: MultimodalProcessor.overwrite_prompt)",
        Source::EngineSide,
        0,
        &["v00_expanded_ids"],
        &[],
    ),
    step("v1_layout", "(host geometry, G-V7)", Source::HostGeometry, 0, &["v02_layout"], &[]),
    step(
        "v2_metadata",
        "(host geometry, G-V7)",
        Source::HostGeometry,
        0,
        &["v01_mm_token_type"],
        &["v1_layout"],
    ),
    step(
        "v5_raw_pack",
        "(producer input)",
        Source::HostInput,
        0,
        &["v03_images_raw", "v04_image_real_sizes"],
        &["v2_metadata"],
    ),
    step(
        "v6_prefix",
        "(host geometry, G-V8)",
        Source::HostGeometry,
        0,
        &["v05_cu_raw_bytes"],
        &["v5_raw_pack"],
    ),
    step(
        "v7_pad_to_patches",
        "d41f_vision_rgb_pad_to_patches",
        Source::Entry,
        1,
        &["v06_images"],
        &["v6_prefix"],
    ),
    step(
        "v8_patch_embed",
        "d41f_gemm_nt_bf16_bias",
        Source::Entry,
        1,
        &["v07_patch_embed"],
        &["v7_pad_to_patches"],
    ),
    step(
        "v9_rope_table",
        "(host table, no weight)",
        Source::HostTable,
        0,
        &["v08_rope"],
        &["v2_metadata"],
    ),
    block_step("v10_norm1", "d41f_norm (has_residual on blocks 1..31)", 1, &["v09_norm1_out"], &["v8_patch_embed"]),
    block_step(
        "v11_qkv_proj",
        "d41f_gemm_nt_bf16_bias x3 (q, k, v)",
        3,
        &["v12_v"],
        &["v10_norm1"],
    ),
    block_view("v12_split", "(descriptor view, no copy)", &[], &["v11_qkv_proj"]),
    block_step(
        "v13_rope_apply",
        "d41f_vision_apply_rotary_2d x2 (q, k)",
        2,
        &["v10_q", "v11_k"],
        &["v12_split", "v9_rope_table"],
    ),
    block_step(
        "v14_attention",
        "d41f_vision_attn_varlen",
        1,
        &["v13_attn_out"],
        &["v13_rope_apply"],
    ),
    block_step(
        "v15_out_proj",
        "d41f_gemm_nt_bf16_bias",
        1,
        &[],
        &["v14_attention"],
    ),
    block_step(
        "v16_norm2_mlp",
        "d41f_norm + d41f_gemm_nt_bf16 + d41f_vision_swiglu + d41f_gemm_nt_bf16",
        4,
        &[],
        &["v15_out_proj"],
    ),
    step(
        "v17_fc_norm",
        "d41f_norm (final norm, residual fused)",
        Source::Entry,
        1,
        &["v14_vit_out"],
        &["v16_norm2_mlp"],
    ),
    step(
        "v18_downsample",
        "d41f_vision_batch_downsample",
        Source::Entry,
        1,
        &["v15_downsample_out"],
        &["v17_fc_norm"],
    ),
    step(
        "v19_aligner",
        "d41f_gemm_nt_bf16_bias + d41f_gelu + d41f_gemm_nt_bf16_bias",
        Source::Entry,
        3,
        &["v16_images_embeds"],
        &["v18_downsample"],
    ),
    step(
        "v20_merge",
        "d41f_vision_replace_input_embeds",
        Source::Entry,
        1,
        &["v17_merged_rows"],
        &["v19_aligner"],
    ),
];

/// Every required tap, in emission order.
pub const CONTRACT_TAPS: &[&str] = &[
    "v00_expanded_ids",
    "v01_mm_token_type",
    "v02_layout",
    "v03_images_raw",
    "v04_image_real_sizes",
    "v05_cu_raw_bytes",
    "v06_images",
    "v07_patch_embed",
    "v08_rope",
    "v09_norm1_out",
    "v10_q",
    "v11_k",
    "v12_v",
    "v13_attn_out",
    "v14_vit_out",
    "v15_downsample_out",
    "v16_images_embeds",
    "v17_merged_rows",
];

/// Every tap name any step claims to produce, deduplicated in table order.
pub fn declared_taps() -> Vec<&'static str> {
    let mut out = Vec::new();
    for step in STEPS {
        for name in step.taps {
            if !out.contains(name) {
                out.push(*name);
            }
        }
    }
    out
}

/// The block-body slice of `STEPS`: those steps run `depth` times, block-major.
pub fn block_body() -> &'static [Step] {
    let first = STEPS.iter().position(|s| s.repeat == BLOCK_REPEAT).unwrap_or(STEPS.len());
    let last = STEPS.iter().rposition(|s| s.repeat == BLOCK_REPEAT).map(|i| i + 1).unwrap_or(first);
    &STEPS[first..last]
}

/// Records that a step ran: its taps become available and its id joins `ran`.
///
/// Every step that ran says so, whatever its source. The host, table and view
/// steps produce taps too (V1/V2/V5/V6/V9, and V12's descriptor view); leaving
/// them out of the bookkeeping is what made `--plan` refuse eight steps whose
/// producer exists, because all of them name a step the walker had already passed.
pub fn mark_ran(step: &Step, produced: &mut Vec<&'static str>, ran: &mut Vec<&'static str>) {
    for name in step.taps {
        if !produced.contains(name) {
            produced.push(name);
        }
    }
    if !ran.contains(&step.id) {
        ran.push(step.id);
    }
}

/// The steps in the order the walker visits them, with the block index: the block
/// body is block-major, everything else runs once.
///
/// `--plan` classifies in this order and the scratch-contract test walks it, so a
/// table-order reading cannot hide a read of a buffer the walk has not written yet.
pub fn execution_order(geo: &VGeo) -> Vec<(&'static Step, usize)> {
    let body = block_body();
    let mut out = Vec::with_capacity(STEPS.len() + body.len() * geo.depth.saturating_sub(1));
    let mut index = 0usize;
    while index < STEPS.len() {
        let step = &STEPS[index];
        if step.repeat == BLOCK_REPEAT {
            for block in 0..geo.depth {
                for body_step in body {
                    out.push((body_step, block));
                }
            }
            index += body.len();
            continue;
        }
        out.push((step, 0));
        index += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// refusals
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Refusal {
    pub step: &'static str,
    pub entry: &'static str,
    pub kind: &'static str,
    pub reason: String,
    pub blocked_taps: Vec<&'static str>,
}

impl Refusal {
    /// True for the steps the harness owns. V0's placeholder expansion is the
    /// engine processor's, so it is a boundary of this driver, not a gap in its
    /// plan: it is reported and left out of the tower's counts.
    pub fn is_engine_side(&self) -> bool {
        self.kind == "engine-side"
    }

    fn stderr_line(&self) -> String {
        format!(
            "{} {} [{}]: {} ({}){}",
            if self.is_engine_side() { "engine-side" } else { "refused" },
            self.step,
            self.kind,
            self.reason,
            self.entry,
            if self.blocked_taps.is_empty() {
                String::new()
            } else {
                format!(" taps={}", self.blocked_taps.join(","))
            }
        )
    }

    pub fn json(&self) -> Value {
        json!({
            "step": self.step,
            "entry": self.entry,
            "kind": self.kind,
            "reason": self.reason,
            "taps": self.blocked_taps,
        })
    }
}

/// The norm steps, named so their capability can be asked of the entry rather
/// than asserted here.
fn is_norm_step(id: &str) -> bool {
    matches!(id, "v10_norm1" | "v16_norm2_mlp" | "v17_fc_norm")
}

fn classify(
    step: &Step,
    produced: &[&'static str],
    ran: &[&'static str],
    geo: &VGeo,
) -> Result<(), Refusal> {
    if step.source == Source::EngineSide {
        return Err(Refusal {
            step: step.id,
            entry: step.entry,
            kind: "engine-side",
            reason: format!("{}: {}", G_EXPAND.0, G_EXPAND.1),
            blocked_taps: step.taps.to_vec(),
        });
    }
    if is_norm_step(step.id) {
        let flags = if step.id == "v17_fc_norm" { 0 } else { NORM_HAS_RESIDUAL };
        if norm_capability(geo.hidden, flags).is_none() {
            return Err(Refusal {
                step: step.id,
                entry: step.entry,
                kind: "variant-miss",
                reason: format!(
                    "{} [d={} flags=0x{flags:x} xdim 3 and 2 both miss; probe says variant {}]",
                    G_NORM.1,
                    geo.hidden,
                    norm_variant(geo.hidden, flags, 3, NORM_EPS)
                ),
                blocked_taps: step.taps.to_vec(),
            });
        }
    }
    for need in step.needs {
        let met = produced.contains(need) || ran.contains(need);
        if !met {
            return Err(Refusal {
                step: step.id,
                entry: step.entry,
                kind: "upstream",
                reason: format!(
                    "input {need} was not produced by any earlier step, so the entry has nothing \
                     to consume"
                ),
                blocked_taps: step.taps.to_vec(),
            });
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// host-side taps
//
// These are the four steps computed by host logic. They are written
// as one function each so that the manifest can tag them by source; none of them
// stands in for an entry.
// ---------------------------------------------------------------------------

/// The tower's batch view: one image, its layout, and the prefix tables.
#[derive(Debug, Clone)]
pub struct VisionBatch {
    pub layout: ImageLayout,
    pub image: Vec<u8>,
    pub batch: ImageBatchGeometry,
    pub pos_id: Vec<[i32; 2]>,
    pub token_type: Vec<i32>,
}

impl VisionBatch {
    /// Builds the batch for one source image of `width x height`.
    ///
    /// Fails, and says why, when the producer would have had
    /// to resample: `ImageOps.contain` only shrinks, so an out-of-budget image's
    /// delivered bytes are Pillow's, and this driver must not guess them.
    pub fn from_source(width: usize, height: usize, geo: &VGeo, seed: u32) -> Result<Self, String> {
        let params = geo.geometry_params();
        let layout = compute_image_layout(width, height, &params);
        if !layout.contain_is_noop(width, height) {
            return Err(format!(
                "{}x{} does not fit its target {}x{}, so ImageOps.contain resamples it and the \
                 delivered bytes are the producer's ({}: {}). Pass an in-budget image, or hand \
                 over images_raw / image_real_sizes from the fixture",
                width,
                height,
                layout.best_width,
                layout.best_height,
                G_PRODUCER.0,
                G_PRODUCER.1
            ));
        }
        let image = harness_bytes(width * height * 3, seed);
        let batch = ImageBatchGeometry::new(
            &[[width, height]],
            &[[layout.n_vit_w, layout.n_vit_h]],
            geo.downsample,
        )
        .ok_or_else(|| "the layout yields no patches".to_string())?;
        Ok(Self { layout, image, batch, pos_id: attn_pos_id(&layout), token_type: mm_token_type(&layout) })
    }

    /// The batch for one image delivered by the front end: RGB `uint8` HWC
    /// already resized to its contained size (the front end applies `ImageOps.contain`), so `contain` is the
    /// identity and the pixels go in as they are. The layout is planned from the image's
    /// `source` size (DeepInfer plans from the declared `image_sizes`), and the delivered size
    /// must be what the front end makes of that source (`ImageLayout::delivered_size`).
    pub fn from_pixels(rgb: Vec<u8>, width: usize, height: usize, source: (usize, usize), geo: &VGeo)
        -> Result<Self, String>
    {
        if rgb.len() != width * height * 3 {
            return Err(format!("{width}x{height} RGB needs {} bytes, got {}", width * height * 3, rgb.len()));
        }
        let params = geo.geometry_params();
        let layout = compute_image_layout(source.0, source.1, &params);
        let delivered = layout.delivered_size(source.0, source.1, &params);
        if (width, height) != delivered {
            return Err(format!("{width}x{height} is not the front end's delivered size for a {}x{} source ({}x{})",
                               source.0, source.1, delivered.0, delivered.1));
        }
        let batch = ImageBatchGeometry::new(
            &[[width, height]],
            &[[layout.n_vit_w, layout.n_vit_h]],
            geo.downsample,
        )
        .ok_or_else(|| "the layout yields no patches".to_string())?;
        Ok(Self { layout, image: rgb, batch, pos_id: attn_pos_id(&layout), token_type: mm_token_type(&layout) })
    }

    /// The 7-tuple plus the crop, as the `v02_layout` tap defines it.
    pub fn layout_row(&self) -> [i32; 9] {
        let crop = spatial_crop(&self.layout);
        [
            self.layout.n_llm_h as i32,
            self.layout.n_llm_w as i32,
            self.layout.best_width as i32,
            self.layout.best_height as i32,
            self.layout.n_vit_w as i32,
            self.layout.n_vit_h as i32,
            self.layout.num_tokens as i32,
            crop[0] as i32,
            crop[1] as i32,
        ]
    }

    pub fn patches(&self) -> usize {
        self.layout.patches()
    }

    pub fn downsampled(&self) -> usize {
        self.batch.num_downsampled_patch
    }
}

/// The harness input: deterministic bytes at the producer's delivered size.
///
/// Tagged `host-input` in the manifest, exactly as the text driver tags its
/// `t00_residual_in`: it is the test vector, not a computation of ours.
fn harness_bytes(len: usize, seed: u32) -> Vec<u8> {
    let values = crate::tapio::fixed_input(len, 1, seed);
    values.iter().map(|v| ((v + 1.0) * 127.5) as u8).collect()
}

fn host_taps(batch: &VisionBatch, geo: &VGeo) -> Taps {
    let mut taps = Taps::new();
    taps.push(i32_tap("v01_mm_token_type", &[batch.token_type.len()], &batch.token_type));
    taps.push(i32_tap("v02_layout", &[1, 9], &batch.layout_row()));
    taps.push(crate::tapio::u8_tap("v03_images_raw", &[batch.image.len()], &batch.image));
    taps.push(i32_tap(
        "v04_image_real_sizes",
        &[1, 2],
        &batch.batch.image_raw_sizes.iter().flatten().copied().collect::<Vec<i32>>(),
    ));
    taps.push(i64_tap(
        "v05_cu_raw_bytes",
        &[batch.batch.cu_raw_bytes.len()],
        &batch.batch.cu_raw_bytes,
    ));
    // v08: the 2D rope rows. The table has no weight; V9 gathers it at pos_id.
    let rope = rope_rows(&batch.pos_id, geo.head_dim(), geo.theta);
    taps.push(f32_tap("v08_rope", &[batch.pos_id.len(), 4 * geo.rope_half()], &rope));
    taps
}

// ---------------------------------------------------------------------------
// the tower: every descriptor the device path hands to an entry
// ---------------------------------------------------------------------------

/// One block's weights. [`ResidentWeights`] holds all 32 on the device; the tower
/// borrows one block's at a time ([`BlockWeights::borrow`]).
struct BlockWeights {
    qkv_w: [Buffer; 3],
    qkv_b: [Buffer; 3],
    wo_w: Buffer,
    wo_b: Buffer,
    w1: Buffer,
    w2: Buffer,
    norm1: Buffer,
    norm2: Buffer,
}

struct AlignerWeights {
    w1: Buffer,
    b1: Buffer,
    w2: Buffer,
    b2: Buffer,
}

impl BlockWeights {
    /// Non-owning views of these weights, for the tower's block in flight.
    fn borrow(&self) -> BlockWeights {
        let b = Buffer::borrowed;
        BlockWeights {
            qkv_w: [b(&self.qkv_w[0]), b(&self.qkv_w[1]), b(&self.qkv_w[2])],
            qkv_b: [b(&self.qkv_b[0]), b(&self.qkv_b[1]), b(&self.qkv_b[2])],
            wo_w: b(&self.wo_w),
            wo_b: b(&self.wo_b),
            w1: b(&self.w1),
            w2: b(&self.w2),
            norm1: b(&self.norm1),
            norm2: b(&self.norm2),
        }
    }
}

impl AlignerWeights {
    fn borrow(&self) -> AlignerWeights {
        let b = Buffer::borrowed;
        AlignerWeights { w1: b(&self.w1), b1: b(&self.b1), w2: b(&self.w2), b2: b(&self.b2) }
    }
}

/// The vision tower's weights, read from the checkpoint and uploaded once, then kept on the
/// device for every later image (about 1 GB per rank: the patch embedding, 32 blocks, the final
/// norm, the aligner, and the merge's three special-token rows). Before, every image read them
/// from the checkpoint shards again (`Weights` has no resident store) and uploaded them from
/// pageable memory: about 978 MB of host-to-device copies per image, 0.36-0.46 s of the
/// tower's time per image on 8x B200, and the first image's 9 s with a cold page cache. The
/// buffers are allocated outside the allocation pool's position table
/// ([`crate::allocpool::outside_slots`]), as every buffer that outlives a step is: they count
/// in the pool's live bytes, not in its retained (`alloc_pool_mb`) budget.
pub(crate) struct ResidentWeights {
    patch_w: Buffer,
    patch_b: Buffer,
    fc_norm_w: Buffer,
    blocks: Vec<BlockWeights>,
    aligner: AlignerWeights,
    /// The merge's pad rows in the entry's `[newline, start, end]` order (`vl_aligner.py:34-36`).
    pad_bytes: Vec<u8>,
    /// Device bytes held (the memory account).
    bytes: usize,
}

impl ResidentWeights {
    fn load(weights: &mut Weights, geo: &VGeo) -> Result<Self, String> {
        crate::allocpool::outside_slots(|| Self::load_inner(weights, geo))
    }

    fn load_inner(weights: &mut Weights, geo: &VGeo) -> Result<Self, String> {
        let h = geo.hidden;
        let patch_side = geo.patch * geo.patch * 3;
        let patch_w = load_weight(weights, "vision.patch_embed.proj.weight", &[h, patch_side])?;
        let patch_b = load_weight(weights, "vision.patch_embed.proj.bias", &[h])?;
        let fc_norm_w = load_weight(weights, "vision.norm.weight", &[h])?;
        let mut blocks = Vec::with_capacity(geo.depth);
        for block in 0..geo.depth {
            let prefix = format!("vision.blocks.{block}");
            // The three projections are rows 0..h, h..2h, 2h..3h of the packed qkv
            // (`vit.py:95` `qkv_split = [dim] * 3`, `:101-104`): split the checkpoint's bytes on
            // the host and upload the three parts (before, the packed tensor went to the device and
            // was read back to be split: 0.2 GB of device-to-host copies per image).
            let qkv = host_weight(weights, &format!("{prefix}.attn.wqkv.weight"), &[geo.qkv_width(), h])?;
            let qkv_b = host_weight(weights, &format!("{prefix}.attn.wqkv.bias"), &[geo.qkv_width()])?;
            let (qkv_w, qkv_b) = split_packed_qkv(&qkv, &qkv_b, h)?;
            blocks.push(BlockWeights {
                qkv_w,
                qkv_b,
                wo_w: load_weight(weights, &format!("{prefix}.attn.wo.weight"), &[h, h])?,
                wo_b: load_weight(weights, &format!("{prefix}.attn.wo.bias"), &[h])?,
                w1: load_weight(weights, &format!("{prefix}.mlp.w1.weight"), &[geo.mlp_gate_width(), h])?,
                w2: load_weight(weights, &format!("{prefix}.mlp.w2.weight"), &[h, geo.intermediate])?,
                norm1: load_weight(weights, &format!("{prefix}.norm1.weight"), &[h])?,
                norm2: load_weight(weights, &format!("{prefix}.norm2.weight"), &[h])?,
            });
        }
        let in_w = geo.aligner_in();
        let llm = geo.llm_hidden;
        let aligner = AlignerWeights {
            w1: load_weight(weights, "aligner.w1.weight", &[llm, in_w])?,
            b1: load_weight(weights, "aligner.w1.bias", &[llm])?,
            w2: load_weight(weights, "aligner.w2.weight", &[llm, llm])?,
            b2: load_weight(weights, "aligner.w2.bias", &[llm])?,
        };
        let mut pad_bytes = Vec::with_capacity(3 * llm * 2);
        for name in ["image_newline", "image_start", "image_end"] {
            let tensor = weights.get(name)?;
            if tensor.bytes.len() != llm * 2 {
                return Err(format!("{name}: {} bytes, the merge needs {llm} bf16 values", tensor.bytes.len()));
            }
            pad_bytes.extend_from_slice(&tensor.bytes);
        }
        let mut bytes = patch_w.bytes_len() + patch_b.bytes_len() + fc_norm_w.bytes_len();
        for b in &blocks {
            bytes += b.qkv_w.iter().chain(b.qkv_b.iter()).map(Buffer::bytes_len).sum::<usize>()
                + [&b.wo_w, &b.wo_b, &b.w1, &b.w2, &b.norm1, &b.norm2].iter().map(|x| x.bytes_len()).sum::<usize>();
        }
        bytes += [&aligner.w1, &aligner.b1, &aligner.w2, &aligner.b2].iter().map(|x| x.bytes_len()).sum::<usize>();
        Ok(Self { patch_w, patch_b, fc_norm_w, blocks, aligner, pad_bytes, bytes })
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

/// The tower's activation buffers, kept across images and grown to the largest image seen
/// (rows: patches, and the aligner's downsampled rows). Each image takes writable leases of
/// its own size ([`Buffer::lease`]) and clears them first, on the forward's stream (the
/// asynchronous memset `Buffer::zeros` issued for each new buffer before), so every image starts
/// from the same zeros as before and nothing touches the bytes from the host. Allocated outside
/// the position table, like the weights. Upper bound: the largest single image the geometry
/// planner admits (`max_n_token`), see [`VisionScratch::bound_bytes`].
pub(crate) struct VisionScratch {
    rows: usize,
    down_rows: usize,
    hidden: Vec<Buffer>,
    gate: Option<Buffer>,
    glu: Option<Buffer>,
    al: Vec<Buffer>,
}

/// The hidden-width activation slots, in the order the tower takes them.
const SCRATCH_HIDDEN_SLOTS: usize = 12;

impl VisionScratch {
    pub(crate) fn new() -> Self {
        Self { rows: 0, down_rows: 0, hidden: Vec::new(), gate: None, glu: None, al: Vec::new() }
    }

    /// Grow (reallocate) to hold an image of `rows` patches and `down_rows` aligner rows.
    fn ensure(&mut self, geo: &VGeo, rows: usize, down_rows: usize) {
        let down_rows = down_rows.max(1);
        if rows > self.rows {
            crate::allocpool::outside_slots(|| {
                self.hidden = (0..SCRATCH_HIDDEN_SLOTS).map(|_| Buffer::zeros(&[1, rows, geo.hidden], dtype::BF16)).collect();
                self.gate = Some(Buffer::zeros(&[1, rows, geo.mlp_gate_width()], dtype::BF16));
                self.glu = Some(Buffer::zeros(&[1, rows, geo.intermediate], dtype::BF16));
            });
            self.rows = rows;
        }
        if down_rows > self.down_rows {
            crate::allocpool::outside_slots(|| {
                self.al = (0..2).map(|_| Buffer::zeros(&[down_rows, geo.llm_hidden], dtype::BF16)).collect();
            });
            self.down_rows = down_rows;
        }
    }

    /// Device bytes held now.
    pub(crate) fn bytes(&self) -> usize {
        self.hidden.iter().chain(self.gate.iter()).chain(self.glu.iter()).chain(self.al.iter()).map(Buffer::bytes_len).sum()
    }

    /// Bytes the scratch would hold for an image of `rows` patches and `down_rows` aligner rows.
    pub(crate) fn bound_bytes(geo: &VGeo, rows: usize, down_rows: usize) -> usize {
        2 * (rows * (SCRATCH_HIDDEN_SLOTS * geo.hidden + geo.mlp_gate_width() + geo.intermediate) + 2 * down_rows.max(1) * geo.llm_hidden)
    }

    /// A cleared, writable lease of `source`'s first `shape` elements.
    fn take(source: &Buffer, shape: &[usize]) -> Result<Buffer, String> {
        let mut lease = Buffer::lease(source, shape);
        lease.clear()?;
        Ok(lease)
    }
}

/// The packed qkv projection, split into its three `[h, h]` weights and its three
/// `[h]` biases.
///
/// `vit.py:95` packs the three projections as rows `0..h`, `h..2h`, `2h..3h` of a
/// `[3h, h]` tensor (`qkv_split = [dim] * 3`, `:101-104`), and the bias as three
/// `h`-wide rows of a `[3h]` tensor. The two strides therefore differ - a weight
/// slab is a whole `h * h` matrix, a bias slab one row - and they are not
/// interchangeable. Cutting the weights with the bias stride builds a `[h, h]`
/// buffer out of one row, which is the assertion the tower's first device run
/// stopped on: `buffer [1024, 1024] needs 2097152 bytes`, `left: 2048`.
fn split_packed_qkv(qkv_bytes: &[u8], bias_bytes: &[u8], h: usize) -> Result<([Buffer; 3], [Buffer; 3]), String> {
    let weight = h * h * element_size(dtype::BF16);
    let bias = h * element_size(dtype::BF16);
    if qkv_bytes.len() != 3 * weight {
        return Err(format!("packed qkv weight is {} bytes, expected 3 x {weight}", qkv_bytes.len()));
    }
    if bias_bytes.len() != 3 * bias {
        return Err(format!("packed qkv bias is {} bytes, expected 3 x {bias}", bias_bytes.len()));
    }
    let mut weights: Vec<Buffer> = Vec::with_capacity(3);
    let mut biases: Vec<Buffer> = Vec::with_capacity(3);
    for index in 0..3 {
        weights.push(Buffer::from_bytes(
            &[h, h],
            dtype::BF16,
            qkv_bytes[index * weight..(index + 1) * weight].to_vec(),
        ));
        biases.push(Buffer::from_bytes(
            &[h],
            dtype::BF16,
            bias_bytes[index * bias..(index + 1) * bias].to_vec(),
        ));
    }
    let weights: [Buffer; 3] = weights.try_into().map_err(|_| "qkv split".to_string())?;
    let biases: [Buffer; 3] = biases.try_into().map_err(|_| "qkv bias split".to_string())?;
    Ok((weights, biases))
}

/// A checkpoint tensor as a device-resident bf16 buffer.
fn load_weight(weights: &mut Weights, name: &str, shape: &[usize]) -> Result<Buffer, String> {
    let tensor = weights.get(name)?;
    let want: usize = shape.iter().product();
    let got: usize = tensor.shape.iter().product();
    if tensor.dtype != ds41f_weights::safetensors::DType::Bf16 {
        return Err(format!("{name}: dtype {:?} is not bf16", tensor.dtype));
    }
    if got != want || tensor.bytes.len() != want * 2 {
        return Err(format!(
            "{name}: checkpoint has {:?} ({} elements), the tower needs {shape:?} ({want})",
            tensor.shape, got
        ));
    }
    Ok(Buffer::from_bytes(shape, dtype::BF16, tensor.bytes))
}

/// A checkpoint tensor's bytes on the host (bf16, the expected element count).
fn host_weight(weights: &mut Weights, name: &str, shape: &[usize]) -> Result<Vec<u8>, String> {
    let tensor = weights.get(name)?;
    let want: usize = shape.iter().product();
    let got: usize = tensor.shape.iter().product();
    if tensor.dtype != ds41f_weights::safetensors::DType::Bf16 {
        return Err(format!("{name}: dtype {:?} is not bf16", tensor.dtype));
    }
    if got != want || tensor.bytes.len() != want * 2 {
        return Err(format!("{name}: checkpoint has {:?} ({} elements), the tower needs {shape:?} ({want})", tensor.shape, got));
    }
    Ok(tensor.bytes.to_vec())
}

/// The 2-D rotary's descriptor shapes: one row per position, not one per head.
///
/// `vision_ops.cpp:177-181` bakes `x` as `[rows, 1024]` (`rotary_row = 16 heads *
/// 64`) and `cos_sin_cache` as `[window, 64]`, and applies cache row
/// `seqlen_offset + r` to all 16 heads of x row `r`. Flattening the heads into
/// separate x rows is refused (`x: shape[1] is 64, expected 1024`), and repeating
/// each cache row per head is then the wrong angle for every row.
/// The longest sequence in a `cu_seqlens` table (at least 1).
fn max_seqlen_of(cu: &[i32]) -> i32 {
    cu.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(1).max(1)
}

/// Whether the vision tower's attention runs on DeepInfer's FA4 kernels (libd41f_fa4.so,
/// DS41F_FA4_LIB): `Some(path)` once the shim loaded the library, `None`
/// for the built-in entry. Decided once per process and logged once; a library that is set but
/// unusable falls back to the built-in entry with the reason in the log line.
pub(crate) fn fa4_attention() -> Option<&'static str> {
    static BACKEND: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    BACKEND
        .get_or_init(|| {
            let mut buf = vec![0u8; 512];
            // SAFETY: buf is writable for its whole length; the shim NUL-terminates.
            let status = unsafe { ffi::d41f_vision_attn_fa4_status(buf.as_mut_ptr().cast(), buf.len() as i32) };
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            let detail = String::from_utf8_lossy(&buf[..end]).into_owned();
            match status {
                1 => {
                    eprintln!("DS41F-VISION-ATTN backend=fa4 lib={detail}");
                    Some(detail)
                }
                0 => {
                    eprintln!("DS41F-VISION-ATTN backend=builtin ({detail})");
                    None
                }
                _ => {
                    eprintln!("DS41F-VISION-ATTN backend=builtin (FA4 unusable: {detail})");
                    None
                }
            }
        })
        .as_deref()
}

fn rotary_shapes(rows: usize, hidden: usize) -> ([usize; 2], [usize; 2]) {
    ([rows, hidden], [rows, 64])
}

struct Tower {
    /// Print each step's `VISION RUN begin` line: on for the text driver (`vision --run`), off on
    /// the serving path unless `DS41F_P4_VISION_TRACE=1` (about 390 lines per image otherwise).
    trace: bool,
    geo: VGeo,
    resident: std::rc::Rc<ResidentWeights>,
    rows: usize,
    heads: usize,
    hidden: usize,
    down_rows: usize,
    batch: usize,
    batch_geom: ImageBatchGeometry,
    patch: PatchPlan,
    down: DownPlan,
    merge: MergePlan,
    patch_w: Buffer,
    patch_b: Buffer,
    fc_norm_w: Buffer,
    /// V9's table, `[rows, 64]` f32: the gathered row per position,
    /// because the entry's x row is one position (all 16 heads) and its cache row
    /// is the same position's angle.
    rope_cache: Buffer,
    cu_seqlens: Buffer,
    /// The longest image's patch count (`cu_seqlens_vit`'s largest step): the FA4 call's
    /// host-side max_seqlen, which also selects its kernel variant.
    max_seqlen: i32,
    // activation slots
    x0: Buffer,
    x: Buffer,
    res0: Buffer,
    res1: Buffer,
    y1: Buffer,
    y2: Buffer,
    proj: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    gate: Buffer,
    glu: Buffer,
    vit_out: Buffer,
    /// The aligner trail: [down_rows, llm_hidden] bf16 (layers.0 out, layers.1 out).
    al0: Buffer,
    al1: Buffer,
    blk: Option<BlockWeights>,
    aligner: Option<AlignerWeights>,
}

impl Tower {
    fn new(geo: &VGeo, batch: &VisionBatch, resident: std::rc::Rc<ResidentWeights>, scratch: &mut VisionScratch) -> Result<Self, String> {
        let rows = batch.patches();
        let hidden = geo.hidden;
        if rows == 0 {
            return Err("the batch yields no patches".to_string());
        }
        let patch = PatchPlan::build(&batch.image, &batch.batch, geo.patch);
        let down = DownPlan::build(geo, &batch.batch);
        let merge = MergePlan::build(&batch.token_type, batch.downsampled(), geo.llm_hidden);
        let patch_w = Buffer::borrowed(&resident.patch_w);
        let patch_b = Buffer::borrowed(&resident.patch_b);
        let fc_norm_w = Buffer::borrowed(&resident.fc_norm_w);
        let down_rows = batch.downsampled().max(1);
        scratch.ensure(geo, rows, down_rows);
        let act = |slot: usize| VisionScratch::take(&scratch.hidden[slot], &[1, rows, hidden]);
        // V9: the gathered table, one 64-wide row per position. The entry applies
        // one cache row to all 16 heads of x, so repeating it per head here would
        // be both oversized and misaligned once x carries the full row.
        let rope = rope_rows(&batch.pos_id, geo.head_dim(), geo.theta);
        if rope.len() != rows * 64 {
            return Err(format!(
                "the rope table has {} values, expected {rows} rows of 64",
                rope.len()
            ));
        }
        let (_, cache_shape) = rotary_shapes(rows, hidden);
        let mut cache = Vec::with_capacity(rows * 64 * 4);
        for value in &rope {
            cache.extend_from_slice(&value.to_le_bytes());
        }
        let rope_cache = Buffer::from_bytes(&cache_shape, dtype::F32, cache);
        let mut cu = Vec::with_capacity((batch.batch.cu_seqlens_vit.len()).max(1));
        cu.extend_from_slice(&batch.batch.cu_seqlens_vit);
        if cu.is_empty() {
            cu.push(0);
        }
        let cu_seqlens = Buffer::from_bytes(&[cu.len()], dtype::I32, bytes_of_i32(&cu));
        let max_seqlen = max_seqlen_of(&cu);

        Ok(Self {
            trace: true,
            geo: geo.clone(),
            resident,
            rows,
            heads: geo.heads,
            hidden,
            down_rows: batch.downsampled(),
            batch: batch.batch.image_raw_sizes.len().max(1),
            batch_geom: batch.batch.clone(),
            patch,
            down,
            merge,
            patch_w,
            patch_b,
            fc_norm_w,
            rope_cache,
            cu_seqlens,
            max_seqlen,
            x0: act(0)?,
            x: act(1)?,
            res0: act(2)?,
            res1: act(3)?,
            y1: act(4)?,
            y2: act(5)?,
            proj: act(6)?,
            q: act(7)?,
            k: act(8)?,
            v: act(9)?,
            attn: act(10)?,
            gate: VisionScratch::take(scratch.gate.as_ref().expect("ensured"), &[1, rows, geo.mlp_gate_width()])?,
            glu: VisionScratch::take(scratch.glu.as_ref().expect("ensured"), &[1, rows, geo.intermediate])?,
            vit_out: act(11)?,
            al0: VisionScratch::take(&scratch.al[0], &[down_rows, geo.llm_hidden])?,
            al1: VisionScratch::take(&scratch.al[1], &[down_rows, geo.llm_hidden])?,
            blk: None,
            aligner: None,
        })
    }

    fn dims(&self) -> String {
        format!("m={} k={} n={}", self.rows, self.hidden, self.hidden)
    }

    fn begin(&self, step: &'static str, block: Option<usize>, entry: &'static str, call: &str, detail: &str) {
        if !self.trace {
            return;
        }
        match block {
            Some(block) => {
                println!("VISION RUN begin step={step} block={block} entry={entry} call={call} {detail}")
            }
            None => println!("VISION RUN begin step={step} entry={entry} call={call} {detail}"),
        }
    }

    /// The first entry of each step goes through here, so a silent death is
    /// attributable: the line is printed before the call and flushed by the
    /// terminal, never after the result is known.
    fn load_block(&mut self, block: usize) -> Result<(), String> {
        if self.blk.is_some() {
            return Ok(());
        }
        let weights = self.resident.blocks.get(block).ok_or_else(|| format!("vision block {block} is not resident"))?;
        self.blk = Some(weights.borrow());
        Ok(())
    }

    fn drop_block(&mut self) {
        self.blk = None;
    }

    fn load_aligner(&mut self) -> Result<(), String> {
        if self.aligner.is_none() {
            self.aligner = Some(self.resident.aligner.borrow());
        }
        Ok(())
    }

    // -- V7 ---------------------------------------------------------------

    fn patch_entry(&self) -> Result<Taps, EntryError> {
        self.patch.validate(&self.batch_geom).map_err(|err| EntryError { code: status::ERR_SHAPE, message: err })?;
        self.begin("v7_pad_to_patches", None, "d41f_vision_rgb_pad_to_patches", "pad+norm+patch", &format!("{} patches of {}x{}", self.rows, self.geo.patch, self.geo.patch));
        let code = unsafe {
            ffi::d41f_vision_rgb_pad_to_patches(
                self.patch.raw.ptr(),
                self.patch.cu_raw_bytes.ptr(),
                self.patch.real_sizes.ptr(),
                self.patch.spatial_crop.ptr(),
                self.patch.cu_seqlens.ptr(),
                self.patch.out.out_ptr(),
                self.patch.patch_size as i32,
                ds41f_model::vision_host::MEAN as f32,
                ds41f_model::vision_host::STD as f32,
                ds41f_model::vision_host::vision_pad_color() as f32,
                ds41f_shim::stream::entry_or_refuse("d41f_vision_rgb_pad_to_patches"),
            )
        };
        entry_result(code)?;
        let mut taps = Taps::new();
        taps.push(tap_read(
            &self.patch.out,
            "v06_images",
            &[self.patch.total_patches, 3, self.geo.patch, self.geo.patch],
        )?);
        Ok(taps)
    }

    // -- V8 ---------------------------------------------------------------

    fn patch_embed(&self) -> Result<Taps, EntryError> {
        let rows = self.rows;
        let k = self.geo.patch * self.geo.patch * 3;
        let a = self.patch.out.view(&[rows, k], &[k as i64, 1]);
        let d = self.x0.view(&[rows, self.hidden], &[self.hidden as i64, 1]);
        self.begin("v8_patch_embed", None, "d41f_gemm_nt_bf16_bias", "patch_embed", &format!("m={rows} k={k} n={}", self.hidden));
        let code = unsafe {
            ffi::d41f_gemm_nt_bf16_bias(
                &a,
                self.patch_w.ptr(),
                self.patch_b.ptr(),
                &d as *const Tensor as *mut Tensor,
                ds41f_shim::stream::entry_or_refuse("d41f_gemm_nt_bf16_bias"),
            )
        };
        entry_result(code)?;
        let mut taps = Taps::new();
        taps.push(tap_read(&self.x0, "v07_patch_embed", &[rows, self.hidden])?);
        Ok(taps)
    }

    // -- V10 --------------------------------------------------------------

    fn norm_call(
        &self,
        step: &'static str,
        block: Option<usize>,
        label: &str,
        x: &Buffer,
        w: &Buffer,
        residual: Option<&Buffer>,
        y: &Buffer,
        residual_out: Option<&Buffer>,
    ) -> Result<(), EntryError> {
        let flags = if residual.is_some() { NORM_HAS_RESIDUAL } else { 0 };
        // Ask the entry for *this* call's tuple. The residual row is bound at
        // xdim = 3 and the plain row at xdim = 2, so reusing one tuple would make
        // V17 (plain, flags = 0) miss on a device while `--plan` said it would run.
        let xdim = norm_capability(self.hidden, flags).map(|(_, xdim)| xdim).ok_or_else(|| EntryError {
            code: status::ERR_UNSUPPORTED,
            message: format!("{}: {}", G_NORM.0, G_NORM.1),
        })?;
        let args = NormArgs {
            flags,
            xdim,
            num_per_channels: 0,
            shared_sf_block_m: 0,
            reduce_dtype: 0,
            eps: NORM_EPS,
            out_scale: 1.0,
        };
        self.begin(step, block, "d41f_norm", label, &format!("[1, {}, {}] residual={} xdim={xdim} eps=1e-6", self.rows, self.hidden, residual.is_some()));
        let code = unsafe {
            ffi::d41f_norm(
                x.ptr(),
                y.out_ptr(),
                w.ptr(),
                residual.map(|r| r.ptr()).unwrap_or(std::ptr::null()),
                residual_out.map(|r| r.out_ptr()).unwrap_or(std::ptr::null_mut()),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &args,
                ds41f_shim::stream::entry_or_refuse("d41f_norm"),
            )
        };
        entry_result(code)
    }

    fn norm1(&mut self, block: usize) -> Result<Taps, EntryError> {
        let step = "v10_norm1";
        self.load_block(block).map_err(|err| EntryError { code: status::ERR_INVALID, message: err })?;
        let norm1 = self.blk.as_ref().map(|b| &b.norm1).ok_or_else(|| EntryError { code: status::ERR_INVALID, message: "block weights missing".to_string() })?;
        // Block 0's norm1 has no residual (`_norm` with residual=None pass-through,
        // vit.py:54-58) and hands x0 on as the residual instead.
        if block == 0 {
            self.norm_call(step, Some(block), "norm1", &self.x0, norm1, None, &self.y1, None)?;
        } else {
            self.norm_call(step, Some(block), "norm1", &self.x, norm1, Some(&self.res0), &self.y1, Some(&self.res1))?;
        }
        let mut taps = Taps::new();
        // Diagnostics (`DS41F_VISION_DUMP_NORM1=DIR`): every block's norm1 output, to localize a
        // difference against DeepInfer block by block.
        if let Ok(dir) = std::env::var("DS41F_VISION_DUMP_NORM1") {
            let name: &'static str = Box::leak(format!("norm1_block{block:02}").into_boxed_str());
            let tap = tap_read(&self.y1, name, &[self.rows, self.hidden])?;
            std::fs::create_dir_all(&dir).ok();
            Taps::write_one(Path::new(&dir), &tap).map_err(|err| EntryError { code: status::ERR_BACKEND, message: err })?;
        }
        if block == 0 {
            taps.push(tap_read(&self.y1, "v09_norm1_out", &[self.rows, self.hidden])?);
        }
        Ok(taps)
    }

    // -- V11 / V12 --------------------------------------------------------

    fn qkv(&self, block: usize) -> Result<Taps, EntryError> {
        let step = "v11_qkv_proj";
        let blk = self.blk.as_ref().ok_or_else(|| EntryError { code: status::ERR_INVALID, message: "block weights missing".to_string() })?;
        let a = self.y1.view(&[self.rows, self.hidden], &[self.hidden as i64, 1]);
        for (index, (label, out)) in [("q", &self.q), ("k", &self.k), ("v", &self.v)].into_iter().enumerate() {
            let d = out.view(&[self.rows, self.hidden], &[self.hidden as i64, 1]);
            self.begin(step, Some(block), "d41f_gemm_nt_bf16_bias", label, &format!("m={} k={} n={} (packed qkv rows {}..{})", self.rows, self.hidden, self.hidden, index * self.hidden, (index + 1) * self.hidden));
            let code = unsafe {
                ffi::d41f_gemm_nt_bf16_bias(
                    &a,
                    blk.qkv_w[index].ptr(),
                    blk.qkv_b[index].ptr(),
                    &d as *const Tensor as *mut Tensor,
                    ds41f_shim::stream::entry_or_refuse("d41f_gemm_nt_bf16_bias"),
                )
            };
            entry_result(code)?;
        }
        let mut taps = Taps::new();
        if block == 0 {
            taps.push(tap_read(&self.v, "v12_v", &[self.rows, self.heads, 64])?);
        }
        Ok(taps)
    }

    // -- V13 --------------------------------------------------------------

    fn rope(&self, block: usize) -> Result<Taps, EntryError> {
        let step = "v13_rope_apply";
        let (x_shape, _) = rotary_shapes(self.rows, self.hidden);
        for (label, tensor) in [("q", &self.q), ("k", &self.k)] {
            let x = tensor.view(&x_shape, &[self.hidden as i64, 1]);
            self.begin(step, Some(block), "d41f_vision_apply_rotary_2d", label, &format!("[{}, {}] bf16 in place, cache [{}, 64] f32, offset 0, interleaved=0", self.rows, self.hidden, self.rows));
            let code = unsafe {
                ffi::d41f_vision_apply_rotary_2d(
                    self.rope_cache.ptr(),
                    &x as *const Tensor as *mut Tensor,
                    0,
                    0,
                    ds41f_shim::stream::entry_or_refuse("d41f_vision_apply_rotary_2d"),
                )
            };
            entry_result(code)?;
        }
        let mut taps = Taps::new();
        if block == 0 {
            taps.push(tap_read(&self.q, "v10_q", &[self.rows, self.heads, 64])?);
            taps.push(tap_read(&self.k, "v11_k", &[self.rows, self.heads, 64])?);
        }
        Ok(taps)
    }

    // -- V14 --------------------------------------------------------------

    fn attention(&self, block: usize) -> Result<Taps, EntryError> {
        let step = "v14_attention";
        let shape = [self.rows, self.heads, 64];
        let strides = [self.hidden as i64, 64, 1];
        let q = self.q.view(&shape, &strides);
        let k = self.k.view(&shape, &strides);
        let v = self.v.view(&shape, &strides);
        let out = self.attn.view(&shape, &strides);
        let args = VisionAttnArgs {
            q: &q,
            k: &k,
            v: &v,
            cu_seqlens: self.cu_seqlens.ptr(),
            out: &out as *const Tensor as *mut Tensor,
            num_heads: self.heads as i32,
            head_dim: 64,
            batch: self.batch as i32,
            causal: 0,
            window_left: -1,
            window_right: -1,
            num_splits: 1,
            softmax_scale: 0.125,
        };
        let code = if fa4_attention().is_some() {
            self.begin(step, Some(block), "d41f_vision_attn_varlen_fa4", "attention", &format!("[{}] patches in {} sequence(s), longest {}, 16 heads x 64, non-causal, scale 0.125 (FA4)", self.rows, self.batch, self.max_seqlen));
            let device = crate::cudamem::current_device().map_err(|message| EntryError { code: status::ERR_BACKEND, message })?;
            unsafe { ffi::d41f_vision_attn_varlen_fa4(&args, self.max_seqlen, device, ds41f_shim::stream::entry_or_refuse("d41f_vision_attn_varlen_fa4")) }
        } else {
            self.begin(step, Some(block), "d41f_vision_attn_varlen", "attention", &format!("[{}] patches in {} sequence(s), 16 heads x 64, non-causal, scale 0.125", self.rows, self.batch));
            unsafe { ffi::d41f_vision_attn_varlen(&args, ds41f_shim::stream::entry_or_refuse("d41f_vision_attn_varlen")) }
        };
        entry_result(code)?;
        let mut taps = Taps::new();
        if block == 0 {
            taps.push(tap_read(&self.attn, "v13_attn_out", &[self.rows, self.heads, 64])?);
        }
        Ok(taps)
    }

    // -- V15 --------------------------------------------------------------

    fn out_proj(&self, block: usize) -> Result<Taps, EntryError> {
        let step = "v15_out_proj";
        let blk = self.blk.as_ref().ok_or_else(|| EntryError { code: status::ERR_INVALID, message: "block weights missing".to_string() })?;
        let a = self.attn.view(&[self.rows, self.hidden], &[self.hidden as i64, 1]);
        let d = self.proj.view(&[self.rows, self.hidden], &[self.hidden as i64, 1]);
        self.begin(step, Some(block), "d41f_gemm_nt_bf16_bias", "attn_proj", &self.dims());
        let code = unsafe {
            ffi::d41f_gemm_nt_bf16_bias(
                &a,
                blk.wo_w.ptr(),
                blk.wo_b.ptr(),
                &d as *const Tensor as *mut Tensor,
                ds41f_shim::stream::entry_or_refuse("d41f_gemm_nt_bf16_bias"),
            )
        };
        entry_result(code)?;
        Ok(Taps::new())
    }

    // -- V16 --------------------------------------------------------------

    fn norm2_mlp(&mut self, block: usize) -> Result<Taps, EntryError> {
        let step = "v16_norm2_mlp";
        let blk = self.blk.as_ref().ok_or_else(|| EntryError { code: status::ERR_INVALID, message: "block weights missing".to_string() })?;
        // norm2: the fused add that both feeds the mlp and carries the residual.
        // Block 0's residual is x0 (the patch embedding); blocks 1..31 take the
        // pair res0 -> res1, which is the sum the previous block would have
        // materialised (bit-identical, see `materialises_residual`).
        if block == 0 {
            self.norm_call(step, Some(block), "norm2", &self.proj, &blk.norm2, Some(&self.x0), &self.y2, Some(&self.res0))?;
        } else {
            self.norm_call(step, Some(block), "norm2", &self.proj, &blk.norm2, Some(&self.res1), &self.y2, Some(&self.res0))?;
        }
        let blk = self.blk.as_ref().ok_or_else(|| EntryError { code: status::ERR_INVALID, message: "block weights missing".to_string() })?;
        // linear1: un-biased, so the plain entry (patched row stride not needed:
        // n = 5632 is a multiple of 8).
        let a = self.y2.view(&[self.rows, self.hidden], &[self.hidden as i64, 1]);
        let g = self.gate.view(&[self.rows, self.geo.mlp_gate_width()], &[self.geo.mlp_gate_width() as i64, 1]);
        let (m, k, n) = (self.rows, self.hidden, self.geo.mlp_gate_width());
        self.begin(step, Some(block), "d41f_gemm_nt_bf16", "mlp_linear1", &format!("m={m} k={k} n={n} (no bias)"));
        let code = unsafe {
            ffi::d41f_gemm_nt_bf16(&a, blk.w1.ptr(), &g as *const Tensor as *mut Tensor, ds41f_shim::stream::entry_or_refuse("d41f_gemm_nt_bf16"))
        };
        entry_result(code)?;
        // SwiGLU: gate = the left half (`vit.py:135`).
        let gx = self.gate.view(&[self.rows, self.geo.mlp_gate_width()], &[self.geo.mlp_gate_width() as i64, 1]);
        let go = self.glu.view(&[self.rows, self.geo.intermediate], &[self.geo.intermediate as i64, 1]);
        self.begin(step, Some(block), "d41f_vision_swiglu", "swiglu", &format!("[{}, {}] -> [{}, {}]", self.rows, self.geo.mlp_gate_width(), self.rows, self.geo.intermediate));
        let code = unsafe {
            ffi::d41f_vision_swiglu(&gx, &go as *const Tensor as *mut Tensor, ds41f_shim::stream::entry_or_refuse("d41f_vision_swiglu"))
        };
        entry_result(code)?;
        // linear2: un-biased, writes the next block's activation.
        let a = self.glu.view(&[self.rows, self.geo.intermediate], &[self.geo.intermediate as i64, 1]);
        let d = self.x.view(&[self.rows, self.hidden], &[self.hidden as i64, 1]);
        let (m, k, n) = (self.rows, self.geo.intermediate, self.hidden);
        self.begin(step, Some(block), "d41f_gemm_nt_bf16", "mlp_linear2", &format!("m={m} k={k} n={n} (no bias)"));
        let code = unsafe {
            ffi::d41f_gemm_nt_bf16(&a, blk.w2.ptr(), &d as *const Tensor as *mut Tensor, ds41f_shim::stream::entry_or_refuse("d41f_gemm_nt_bf16"))
        };
        entry_result(code)?;
        self.drop_block();
        Ok(Taps::new())
    }

    // -- V17 --------------------------------------------------------------

    fn fc_norm(&self) -> Result<Taps, EntryError> {
        let step = "v17_fc_norm";
        // Upstream materialises x + residual at the last block (vit.py:189) and
        // then runs fc_norm on it; the fused add produces that same bf16 sum
        // before the statistics, so this is the same arithmetic.
        self.norm_call(step, None, "fc_norm", &self.x, &self.fc_norm_w, Some(&self.res0), &self.vit_out, Some(&self.res1))?;
        let mut taps = Taps::new();
        taps.push(tap_read(&self.vit_out, "v14_vit_out", &[self.rows, self.hidden])?);
        Ok(taps)
    }

    // -- V18 --------------------------------------------------------------

    fn downsample(&self, block: Option<usize>) -> Result<Taps, EntryError> {
        let step = "v18_downsample";
        if let Err(err) = self.down.validate(&self.batch_geom) {
            return Err(EntryError { code: status::ERR_SHAPE, message: err });
        }
        let feature = self.vit_out.view(&[self.rows, self.hidden], &[self.hidden as i64, 1]);
        self.begin(step, block, "d41f_vision_batch_downsample", "concat", &format!("ratio {} dim {} do_downsample 0 -> [{}] rows of {}", self.down.ratio, self.down.dim, self.down_rows, self.geo.aligner_in()));
        let code = unsafe {
            ffi::d41f_vision_batch_downsample(
                &feature,
                self.down.images_id.ptr(),
                self.down.spatial_crop.ptr(),
                self.down.cu_len_downsp.ptr(),
                self.down.cu_len.ptr(),
                self.down.embeds.out_ptr(),
                std::ptr::null_mut(),
                self.down.ratio as i32,
                self.down.dim as i32,
                0,
                ds41f_shim::stream::entry_or_refuse("d41f_vision_batch_downsample"),
            )
        };
        entry_result(code)?;
        let mut taps = Taps::new();
        taps.push(tap_read(
            &self.down.embeds,
            "v15_downsample_out",
            &[self.down_rows, self.hidden, self.down.ratio, self.down.ratio],
        )?);
        Ok(taps)
    }

    // -- V19 --------------------------------------------------------------

    /// The aligner: `Linear(9216 -> 5120)` + GELU + `Linear(5120 -> 5120)`, each
    /// Linear with a bias (`mlp_projector.py:17-23`, depth 2).
    fn aligner(&mut self) -> Result<Taps, EntryError> {
        let step = "v19_aligner";
        self.load_aligner().map_err(|err| EntryError { code: status::ERR_INVALID, message: err })?;
        let n = self.down_rows;
        let in_w = self.geo.aligner_in();
        let llm = self.geo.llm_hidden;
        let w = self.aligner.as_ref().ok_or_else(|| EntryError {
            code: status::ERR_INVALID,
            message: "aligner weights missing".to_string(),
        })?;
        // a = the downsample output viewed [n, 9216]: the concat layout is dense.
        let a = self.down.embeds.view(&[n, in_w], &[in_w as i64, 1]);
        let d0 = self.al0.view(&[n, llm], &[llm as i64, 1]);
        self.begin(step, None, "d41f_gemm_nt_bf16_bias", "layers.0", &format!("m={n} k={in_w} n={llm}"));
        let code = unsafe {
            ffi::d41f_gemm_nt_bf16_bias(
                &a,
                w.w1.ptr(),
                w.b1.ptr(),
                &d0 as *const Tensor as *mut Tensor,
                ds41f_shim::stream::entry_or_refuse("d41f_gemm_nt_bf16_bias"),
            )
        };
        entry_result(code)?;
        let x = self.al0.view(&[n, llm], &[llm as i64, 1]);
        let y = self.al1.view(&[n, llm], &[llm as i64, 1]);
        self.begin(step, None, "d41f_gelu", "layers.1", &format!("[{n}, {llm}] bf16, erf form, out of place"));
        let code = unsafe { ffi::d41f_gelu(&x, &y as *const Tensor as *mut Tensor, ds41f_shim::stream::entry_or_refuse("d41f_gelu")) };
        entry_result(code)?;
        let a = self.al1.view(&[n, llm], &[llm as i64, 1]);
        let d = self.al0.view(&[n, llm], &[llm as i64, 1]);
        self.begin(step, None, "d41f_gemm_nt_bf16_bias", "layers.2", &format!("m={n} k={llm} n={llm}"));
        let code = unsafe {
            ffi::d41f_gemm_nt_bf16_bias(
                &a,
                w.w2.ptr(),
                w.b2.ptr(),
                &d as *const Tensor as *mut Tensor,
                ds41f_shim::stream::entry_or_refuse("d41f_gemm_nt_bf16_bias"),
            )
        };
        entry_result(code)?;
        let mut taps = Taps::new();
        taps.push(tap_read(&self.al0, "v16_images_embeds", &[n, llm])?);
        Ok(taps)
    }

    // -- V20 --------------------------------------------------------------

    /// The merge. The three pad rows come from the checkpoint's special-token
    /// embeddings (`vl_aligner.py:34-36`) in the entry's `[newline, start, end]`
    /// order; the untouched `input_embeds` rows are the text prefix, which is the
    /// text side's (this driver has no embedding-lookup entry, so the buffer is
    /// the harness's zeros and the tap is the row-source table).
    fn merge(&mut self) -> Result<Taps, EntryError> {
        let step = "v20_merge";
        let llm = self.geo.llm_hidden;
        let tokens = self.merge.token_type.tensor.dims()[0] as usize;
        let pad_bytes = &self.resident.pad_bytes;
        if pad_bytes.len() != 3 * llm * 2 {
            return Err(EntryError { code: status::ERR_SHAPE, message: format!("the merge pad rows are {} bytes, expected 3 x {llm} bf16", pad_bytes.len()) });
        }
        self.merge.pad_embeds.upload(pad_bytes).map_err(|err| EntryError {
            code: status::ERR_BACKEND,
            message: err,
        })?;
        let input = self.merge.input_embeds.view(&[tokens, llm], &[llm as i64, 1]);
        let images = self.al0.view(&[self.down_rows, llm], &[llm as i64, 1]);
        self.begin(step, None, "d41f_vision_replace_input_embeds", "merge", &format!("{tokens} tokens, {} image rows, hidden {llm}", self.down_rows));
        let code = unsafe {
            ffi::d41f_vision_replace_input_embeds(
                &input as *const Tensor as *mut Tensor,
                self.merge.token_type.ptr(),
                &images,
                self.merge.offset.ptr(),
                self.merge.pad_ids.ptr(),
                self.merge.pad_embeds.ptr(),
                self.merge.image_token_id,
                llm as i32,
                ds41f_shim::stream::entry_or_refuse("d41f_vision_replace_input_embeds"),
            )
        };
        entry_result(code)?;
        let token_type: Vec<i32> = self
            .merge
            .token_type
            .read()
            .map_err(|err| EntryError { code: status::ERR_BACKEND, message: err })?
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut taps = Taps::new();
        taps.push(i32_tap("v17_merged_rows", &[tokens, 2], &merge_row_sources(&token_type)));
        Ok(taps)
    }
}

/// What `run_step` does for an entry step, in one place so the dispatcher and the
/// step table cannot drift. Only entry steps have an arm: the host, table and view
/// steps are the harness's, and the walker records them without calling an entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arm {
    PatchEntry,
    PatchEmbed,
    Norm1,
    Qkv,
    Rope,
    Attention,
    OutProj,
    Norm2Mlp,
    FcNorm,
    Downsample,
    Aligner,
    Merge,
}

/// The dispatcher's table. `None` is the honest answer for every step this driver
/// does not run, and the caller must have classified it as non-entry first.
pub fn arm_of(id: &str) -> Option<Arm> {
    Some(match id {
        "v7_pad_to_patches" => Arm::PatchEntry,
        "v8_patch_embed" => Arm::PatchEmbed,
        "v10_norm1" => Arm::Norm1,
        "v11_qkv_proj" => Arm::Qkv,
        "v13_rope_apply" => Arm::Rope,
        "v14_attention" => Arm::Attention,
        "v15_out_proj" => Arm::OutProj,
        "v16_norm2_mlp" => Arm::Norm2Mlp,
        "v17_fc_norm" => Arm::FcNorm,
        "v18_downsample" => Arm::Downsample,
        "v19_aligner" => Arm::Aligner,
        "v20_merge" => Arm::Merge,
        _ => return None,
    })
}

/// Runs one step of the tower. `block` is the block index for the block-body
/// steps and is ignored by the others.
fn run_step(tower: &mut Tower, step: &Step, block: usize) -> Result<Taps, EntryError> {
    let Some(arm) = arm_of(step.id) else {
        return Err(EntryError {
            code: status::ERR_UNSUPPORTED,
            message: format!("step {} has no executable arm", step.id),
        });
    };
    match arm {
        Arm::PatchEntry => tower.patch_entry(),
        Arm::PatchEmbed => tower.patch_embed(),
        Arm::Norm1 => tower.norm1(block),
        Arm::Qkv => tower.qkv(block),
        Arm::Rope => tower.rope(block),
        Arm::Attention => tower.attention(block),
        Arm::OutProj => tower.out_proj(block),
        Arm::Norm2Mlp => tower.norm2_mlp(block),
        Arm::FcNorm => tower.fc_norm(),
        Arm::Downsample => tower.downsample(None),
        Arm::Aligner => tower.aligner(),
        Arm::Merge => tower.merge(),
    }
}

// ---------------------------------------------------------------------------
// run
// ---------------------------------------------------------------------------

/// The names the host steps produce before any entry runs, so the step gate opens
/// exactly the way it does in a device run.
fn seeded() -> (Vec<&'static str>, Vec<&'static str>) {
    let produced: Vec<&'static str> = vec![
        "v01_mm_token_type",
        "v02_layout",
        "v03_images_raw",
        "v04_image_real_sizes",
        "v05_cu_raw_bytes",
        "v08_rope",
    ];
    let ran: Vec<&'static str> = vec![
        "v1_layout",
        "v2_metadata",
        "v5_raw_pack",
        "v6_prefix",
        "v9_rope_table",
    ];
    (produced, ran)
}

pub struct Report {
    pub taps: Taps,
    pub rows: Vec<Value>,
    pub refusals: Vec<Refusal>,
    pub ran: Vec<&'static str>,
    pub produced: Vec<&'static str>,
    pub first_failure: Option<Value>,
    pub total_ms: f64,
}

/// The driver's input: `--rgb FILE` (RGB uint8 HWC at the delivered `--width x --height`, as
/// the front end hands it over, of a `--source WxH` image, by default the delivered size) or
/// the seeded harness image.
fn source_batch(args: &[String], width: usize, height: usize, geo: &VGeo, seed: u32) -> Result<VisionBatch, String> {
    match flag(args, "--rgb") {
        Some(path) => {
            let rgb = std::fs::read(&path).map_err(|err| format!("read {path}: {err}"))?;
            let source = match flag(args, "--source") {
                Some(size) => size.split_once('x')
                    .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
                    .ok_or_else(|| format!("--source {size}: expected WxH"))?,
                None => (width, height),
            };
            VisionBatch::from_pixels(rgb, width, height, source, geo)
        }
        None => VisionBatch::from_source(width, height, geo, seed),
    }
}

/// The production vision tower. The device walk above (the same entries in the
/// same order) without taps or refusal bookkeeping, one image at a time, over vision weights
/// opened once: the driver's `Tower` owns them for a walk and hands them back after it.
pub(crate) struct VisionRunner {
    geo: VGeo,
    /// The checkpoint reader, until the first image has made the weights resident.
    weights: Option<Weights>,
    resident: Option<std::rc::Rc<ResidentWeights>>,
    scratch: VisionScratch,
}

impl VisionRunner {
    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|err| format!("read {}/config.json: {err}", dir.display()))?;
        let geo = VGeo::from_json(&text)?;
        geo.check_against_the_contract()?;
        let weights = Weights::open_vision(dir, geo.depth)?;
        Ok(Self { geo, weights: Some(weights), resident: None, scratch: VisionScratch::new() })
    }

    pub(crate) fn geo(&self) -> &VGeo {
        &self.geo
    }

    /// Prompt rows of one image of *source* size `width x height` (its whole span: START, the
    /// image rows with one NEWLINE per row, END), the geometry planner's `num_tokens`.
    pub(crate) fn span_rows(&self, width: usize, height: usize) -> usize {
        compute_image_layout(width, height, &self.geo.geometry_params()).num_tokens
    }

    /// The input embeddings of one image's whole span, `[span_rows, llm_hidden]` bf16 on the
    /// device: the aligner rows merged with the learned START / NEWLINE / END rows
    /// (`d41f_vision_replace_input_embeds`, DeepInfer's `vision_language_tuner`).
    pub(crate) fn encode(&mut self, rgb: Vec<u8>, width: usize, height: usize, source: (usize, usize))
        -> Result<Buffer, String>
    {
        let batch = VisionBatch::from_pixels(rgb, width, height, source, &self.geo)?;
        let resident = self.resident()?;
        let mut tower = Tower::new(&self.geo, &batch, resident, &mut self.scratch)?;
        // Serving: the step lines only under `DS41F_P4_VISION_TRACE=1` (diagnostics, default off).
        tower.trace = vision_trace();
        walk_without_taps(&mut tower, &self.geo)?;
        let Tower { merge, .. } = tower;
        Ok(merge.input_embeds)
    }

    /// The resident weights, read and uploaded by the first image (then the checkpoint reader goes).
    fn resident(&mut self) -> Result<std::rc::Rc<ResidentWeights>, String> {
        if self.resident.is_none() {
            let mut weights = self.weights.take().ok_or("The vision weights were lost by an earlier failure")?;
            let resident = ResidentWeights::load(&mut weights, &self.geo)?;
            if std::env::var("DS41F_P4_VISION_TIMING").as_deref() == Ok("1") {
                eprintln!("DS41F-P4-VISION-RESIDENT rank={} bytes={} mib={}",
                          std::env::var("DS41F_RANK").unwrap_or_default(), resident.bytes(), resident.bytes() >> 20);
            }
            self.resident = Some(std::rc::Rc::new(resident));
        }
        Ok(std::rc::Rc::clone(self.resident.as_ref().expect("just loaded")))
    }

    /// Device bytes of the resident weights and of the activation scratch (the memory account).
    pub(crate) fn device_bytes(&self) -> (usize, usize) {
        (self.resident.as_ref().map_or(0, |r| r.bytes()), self.scratch.bytes())
    }
}

/// `DS41F_P4_VISION_TRACE=1` (default off): the serving path prints the tower's per-step
/// `VISION RUN begin` lines, as the text driver always does.
fn vision_trace() -> bool {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACE.get_or_init(|| std::env::var("DS41F_P4_VISION_TRACE").as_deref() == Ok("1"))
}

/// The step table in `walk`'s order (the block body block-major), entries only.
fn walk_without_taps(tower: &mut Tower, geo: &VGeo) -> Result<(), String> {
    let body = block_body();
    let mut index = 0usize;
    while index < STEPS.len() {
        let step = &STEPS[index];
        if step.repeat == BLOCK_REPEAT {
            for block in 0..geo.depth {
                for body_step in body.iter().filter(|body_step| body_step.source == Source::Entry) {
                    run_step(tower, body_step, block)
                        .map_err(|err| format!("vision {} block {block}: {}", body_step.id, err.text()))?;
                }
            }
            index += body.len();
            continue;
        }
        if step.source == Source::Entry {
            run_step(tower, step, 0).map_err(|err| format!("vision {}: {}", step.id, err.text()))?;
        }
        index += 1;
    }
    Ok(())
}

/// The device walk: host taps first, then the step table in order, with the block
/// body run block-major.
///
/// `strict` is the text driver's `--run`: every tap is written the moment its step
/// returns, and the first failing entry aborts the walk with its step, entry, code
/// and message (a later step would only bury the first failure). In the collecting
/// mode the same walk records the refusal and lets the remaining steps say
/// `upstream`.
fn walk(dir: &Path, out: &Path, geo: &VGeo, batch: &VisionBatch, strict: bool) -> Result<Report, String> {
    let started = Instant::now();
    let mut weights = Weights::open_vision(dir, geo.depth)?;
    let resident = std::rc::Rc::new(ResidentWeights::load(&mut weights, geo)?);
    // The scratch outlives the tower that leases from it.
    let mut scratch = VisionScratch::new();
    let mut tower = Tower::new(geo, batch, resident, &mut scratch)?;
    let body = block_body();
    let (mut produced, mut ran) = seeded();
    let mut taps = host_taps(batch, geo);
    let mut rows: Vec<Value> = Vec::new();
    for tap in &taps.0 {
        rows.push(Taps::write_one(out, tap)?);
    }
    let mut refusals: Vec<Refusal> = Vec::new();
    let mut first_failure: Option<Value> = None;
    let mut index = 0usize;

    while index < STEPS.len() {
        let step = &STEPS[index];
        if step.repeat == BLOCK_REPEAT {
            'blocks: for block in 0..geo.depth {
                for body_step in body {
                    if let Err(refusal) = classify(body_step, &produced, &ran, geo) {
                        eprintln!("{}", refusal.stderr_line());
                        refusals.push(refusal);
                        break 'blocks;
                    }
                    if body_step.source != Source::Entry {
                        // V12 is a descriptor view: no entry to call, but the step
                        // did run and its consumers name it. Recording it here is
                        // what keeps `--run` and `--plan` on the same graph.
                        mark_ran(body_step, &mut produced, &mut ran);
                        continue;
                    }
                    match run_step(&mut tower, body_step, block) {
                        Ok(new_taps) => {
                            for tap in new_taps.0 {
                                rows.push(Taps::write_one(out, &tap)?);
                                taps.push(tap);
                            }
                            mark_ran(body_step, &mut produced, &mut ran);
                        }
                        Err(err) => {
                            println!(
                                "VISION RUN step={} block={block} entry={} FAILED {}",
                                body_step.id,
                                body_step.entry,
                                err.text()
                            );
                            refusals.push(Refusal {
                                step: body_step.id,
                                entry: body_step.entry,
                                kind: "entry",
                                reason: err.text(),
                                blocked_taps: body_step.taps.to_vec(),
                            });
                            first_failure = Some(json!({
                                "step": body_step.id,
                                "block": block,
                                "entry": body_step.entry,
                                "code": err.code,
                                "message": err.message,
                            }));
                            break 'blocks;
                        }
                    }
                }
            }
            // Steps of the body that never ran still get their own named refusal, so a
            // partial run says which of them the broken step took down.
            for body_step in body {
                if !ran.contains(&body_step.id) {
                    if let Err(refusal) = classify(body_step, &produced, &ran, geo) {
                        eprintln!("{}", refusal.stderr_line());
                        refusals.push(refusal);
                    }
                }
            }
            index += body.len();
            if strict && first_failure.is_some() {
                break;
            }
            continue;
        }
        match classify(step, &produced, &ran, geo) {
            Ok(()) => {
                if step.source != Source::Entry {
                    // The host steps' taps were written before the first entry call.
                    // They are recorded, never dispatched: the dispatcher has arms
                    // for entry steps only, and asking it for a host step is how
                    // `--run` used to die on v1_layout with "no executable arm".
                    mark_ran(step, &mut produced, &mut ran);
                    index += 1;
                    continue;
                }
                match run_step(&mut tower, step, 0) {
                    Ok(new_taps) => {
                        for tap in new_taps.0 {
                            rows.push(Taps::write_one(out, &tap)?);
                            taps.push(tap);
                        }
                        mark_ran(step, &mut produced, &mut ran);
                    }
                    Err(err) => {
                        println!(
                            "VISION RUN step={} entry={} FAILED {}",
                            step.id,
                            step.entry,
                            err.text()
                        );
                        refusals.push(Refusal {
                            step: step.id,
                            entry: step.entry,
                            kind: "entry",
                            reason: err.text(),
                            blocked_taps: step.taps.to_vec(),
                        });
                        first_failure = Some(json!({
                            "step": step.id,
                            "entry": step.entry,
                            "code": err.code,
                            "message": err.message,
                        }));
                        if strict {
                            break;
                        }
                    }
                }
            }
            Err(refusal) => {
                // The engine's step is not this driver's to run: it is reported in
                // both modes and blocks nothing the walk produces.
                eprintln!("{}", refusal.stderr_line());
                refusals.push(refusal);
            }
        }
        index += 1;
    }

    Ok(Report {
        taps,
        rows,
        refusals,
        ran,
        produced,
        first_failure,
        total_ms: started.elapsed().as_secs_f64() * 1e3,
    })
}

// ---------------------------------------------------------------------------
// --plan
// ---------------------------------------------------------------------------

/// Minimum bytes each step's buffers hold, so `--plan` sizes the tower without a
/// device. Weights are included where the step owns them.
pub fn step_min_bytes(
    step: &Step,
    geo: &VGeo,
    rows: usize,
    down: usize,
    tokens: usize,
) -> Vec<(&'static str, usize)> {
    let e = |shape: &[usize], dt: i32| shape.iter().product::<usize>() * element_size(dt);
    let h = geo.hidden;
    let llm = geo.llm_hidden;
    let act = e(&[1, rows, h], dtype::BF16);
    match step.id {
        "v0_placeholder_expand" => vec![("token_ids (engine)", e(&[tokens], dtype::I32))],
        "v1_layout" | "v2_metadata" => {
            vec![("layout", 9 * 4), ("mm_token_type", e(&[tokens], dtype::I32))]
        }
        "v5_raw_pack" => vec![("images_raw", 64 * 48 * 3)],
        "v6_prefix" => vec![("cu_raw_bytes", 2 * 8)],
        "v7_pad_to_patches" => vec![
            ("images", e(&[rows, 3, geo.patch, geo.patch], dtype::BF16)),
            ("prefix tables", 8 + 4 * 4 + 4 * 4 + 2 * 4),
        ],
        "v8_patch_embed" => vec![
            ("patch", e(&[rows, 3 * geo.patch * geo.patch], dtype::BF16)),
            ("proj.weight", e(&[h, 3 * geo.patch * geo.patch], dtype::BF16)),
            ("proj.bias", e(&[h], dtype::BF16)),
            ("out", act),
        ],
        "v9_rope_table" => vec![
            ("table", e(&[rows, 64], dtype::F32)),
            ("cache (x heads)", e(&[rows * geo.heads, 64], dtype::F32)),
        ],
        "v10_norm1" => vec![
            ("x", act),
            ("y", act),
            ("w", e(&[h], dtype::BF16)),
            ("residual pair", 2 * act),
        ],
        "v11_qkv_proj" => vec![
            ("qkv.weight (3 slices)", e(&[geo.qkv_width(), h], dtype::BF16)),
            ("qkv.bias", e(&[geo.qkv_width()], dtype::BF16)),
            ("q, k, v", 3 * act),
        ],
        "v12_split" => vec![("descriptors", 3 * 64)],
        "v13_rope_apply" => vec![("q, k", 2 * act), ("cache", e(&[rows * geo.heads, 64], dtype::F32))],
        "v14_attention" => vec![("q, k, v, out", 4 * act), ("cu_seqlens", 2 * 4)],
        "v15_out_proj" => vec![
            ("wo.weight", e(&[h, h], dtype::BF16)),
            ("wo.bias", e(&[h], dtype::BF16)),
            ("attn, proj", 2 * act),
        ],
        "v16_norm2_mlp" => vec![
            ("w1", e(&[geo.mlp_gate_width(), h], dtype::BF16)),
            ("w2", e(&[h, geo.intermediate], dtype::BF16)),
            ("gate", e(&[rows, geo.mlp_gate_width()], dtype::BF16)),
            ("swiglu", e(&[rows, geo.intermediate], dtype::BF16)),
            ("activations", 4 * act),
        ],
        "v17_fc_norm" => vec![("x, y", 2 * act), ("w", e(&[h], dtype::BF16))],
        "v18_downsample" => vec![
            ("images_embeds", e(&[down, h, geo.downsample, geo.downsample], dtype::BF16)),
            ("tables", down * 8 + 16 + 16 * 8),
        ],
        "v19_aligner" => vec![
            ("w1", e(&[llm, geo.aligner_in()], dtype::BF16)),
            ("w2", e(&[llm, llm], dtype::BF16)),
            ("biases", 2 * e(&[llm], dtype::BF16)),
            ("hidden pair", 2 * e(&[down, llm], dtype::BF16)),
        ],
        "v20_merge" => vec![
            ("input_embeds", e(&[tokens, llm], dtype::BF16)),
            ("images_embeds", e(&[down, llm], dtype::BF16)),
            ("pad ids / embeds", 3 * 4 + 3 * e(&[llm], dtype::BF16)),
        ],
        _ => Vec::new(),
    }
}

pub fn step_min_bytes_total(step: &Step, geo: &VGeo, rows: usize, down: usize, tokens: usize) -> usize {
    step_min_bytes(step, geo, rows, down, tokens).iter().map(|(_, bytes)| *bytes).sum()
}

/// Walks the step table without weights and without a device, in the walker's own
/// order and with the walker's own bookkeeping, so `--plan` cannot promise
/// something a run would refuse (or refuse something a run would do).
pub fn plan_steps(geo: &VGeo, _batch: &VisionBatch) -> Vec<(&'static Step, Result<(), Refusal>)> {
    let (mut produced, mut ran) = seeded();
    let mut states: std::collections::BTreeMap<&'static str, Result<(), Refusal>> = Default::default();
    for (step, _block) in execution_order(geo) {
        let state = classify(step, &produced, &ran, geo);
        if state.is_ok() {
            mark_ran(step, &mut produced, &mut ran);
        }
        // A body step is visited once per block; the first visit is the strictest
        // (the produced set only grows), so its verdict is the step's verdict.
        states.entry(step.id).or_insert(state);
    }
    STEPS
        .iter()
        .map(|step| {
            let state = states
                .remove(step.id)
                .unwrap_or_else(|| classify(step, &produced, &ran, geo));
            (step, state)
        })
        .collect()
}

pub fn print_plan(geo: &VGeo, batch: &VisionBatch) {
    let rows = batch.patches();
    let down = batch.downsampled();
    let tokens = batch.token_type.len();
    println!(
        "vision --plan: {}x{} backend={} patches={} downsampled={} tokens={}",
        batch.layout.best_width,
        batch.layout.best_height,
        backend_name(),
        rows,
        down,
        tokens
    );
    println!(
        "geometry: depth {} hidden {} heads {} head_dim {} rope_half {} inter {} patch {} \
         downsample {} aligner_in {} llm_hidden {} norm_eps {:e}",
        geo.depth,
        geo.hidden,
        geo.heads,
        geo.head_dim(),
        geo.rope_half(),
        geo.intermediate,
        geo.patch,
        geo.downsample,
        geo.aligner_in(),
        geo.llm_hidden,
        NORM_EPS
    );
    match device_gate() {
        DeviceGate::Ready => println!("device gate: READY (cuda-ops active, backend vendor)"),
        DeviceGate::Refused(why) => println!("device gate: REFUSED ({why})"),
    }
    println!(
        "buffer mode: {} (LAYER0_BUFFERS={}); backend {}",
        if crate::cudamem::device_mode() { "device" } else { "host" },
        if crate::cudamem::device_mode() { "device" } else { "host" },
        crate::cudamem::backend()
    );
    println!();
    let lines = plan_steps(geo, batch);
    let mut run = 0usize;
    let mut tower_run = 0usize;
    let mut tower_total = 0usize;
    let mut counts: std::collections::BTreeMap<&'static str, usize> = std::collections::BTreeMap::new();
    let mut engine_side: Vec<&'static str> = Vec::new();
    for (step, state) in &lines {
        if step.source != Source::EngineSide {
            tower_total += 1;
        }
        let word = match state {
            Ok(()) => {
                run += 1;
                if step.source != Source::EngineSide {
                    tower_run += 1;
                }
                "would run".to_string()
            }
            Err(refusal) if refusal.is_engine_side() => {
                engine_side.push(step.id);
                "not this driver's".to_string()
            }
            Err(refusal) => {
                *counts.entry(refusal.kind).or_insert(0) += 1;
                format!("refused [{}]", refusal.kind)
            }
        };
        let bytes = step_min_bytes_total(step, geo, rows, down, tokens);
        println!(
            "{:<22} {:<12} {:<8} {:<62} {:>10} {}",
            step.id,
            step.source.word(),
            step.source.buffer_mode(),
            step.entry,
            crate::layer0::human_bytes(bytes),
            word
        );
        if step.repeat > 1 {
            println!(
                "{:<22} {:<12} {:<8} repeats {} time(s): the block body runs block-major",
                "", "", "", step.repeat
            );
        }
        if step.calls > 1 {
            println!("{:<22} {:<12} {:<8} {} entry call(s) per invocation", "", "", "", step.calls);
        }
        let list: Vec<String> = step_min_bytes(step, geo, rows, down, tokens)
            .iter()
            .map(|(name, bytes)| format!("{name}={}", crate::layer0::human_bytes(*bytes)))
            .collect();
        if !list.is_empty() {
            println!("{:<22} {:<12} {:<8} min-bytes: {}", "", "", "", list.join(", "));
        }
        if !step.taps.is_empty() {
            println!("{:<22} {:<12} {:<8} -> tap(s) {}", "", "", "", step.taps.join(", "));
        }
        if let Err(refusal) = state {
            println!("{:<22} {:<12} {:<8} {}", "", "", "", refusal.reason);
        }
    }
    println!();
    println!("steps that would run: {run}/{}", STEPS.len());
    if !engine_side.is_empty() {
        println!(
            "  engine-side (precedes the tower, produced by the engine, not this driver): {} ({})",
            engine_side.len(),
            engine_side.join(", ")
        );
    }
    println!("  refused: {}", tower_total - tower_run);
    for (kind, count) in &counts {
        println!("  refused [{kind}]: {count}");
    }
    println!(
        "tower steps that would run: {tower_run}/{tower_total} (the engine-side V0 is not this \
         driver's; it is reported by name rather than skipped silently)"
    );
    println!("norm variants this build resolves (the entry's own table):");
    for row in norm_variant_rows(geo) {
        println!("  {} -> {}", row.tuple, row.verdict());
    }
    if tower_run == tower_total {
        println!(
            "VISION-PLAN OK ({tower_run}/{tower_total} tower steps, 0 tower refusals; V0 is the \
             engine's and is reported, not run)"
        );
    } else {
        println!(
            "VISION-PLAN GAP ({} tower step(s) refused; see the reasons above)",
            tower_total - tower_run
        );
    }
}

// ---------------------------------------------------------------------------
// --check-abi
// ---------------------------------------------------------------------------

/// Builds every descriptor set the tower hands to an entry and runs
/// `d41f_check_tensor` on each descriptor, then re-derives the header's value
/// rules on the host. No device, no weights.
pub fn check_abi(geo: &VGeo, width: usize, height: usize) -> Vec<(&'static str, Result<String, String>)> {
    let mut out = Vec::new();
    let batch = match VisionBatch::from_source(width, height, geo, 0x2545_f491) {
        Ok(batch) => batch,
        Err(err) => {
            out.push(("VisionBatch::from_source", Err(err)));
            return out;
        }
    };
    let rows = batch.patches();
    let down = batch.downsampled();
    let patch_side = geo.patch * geo.patch * 3;

    let patch = PatchPlan::build(&batch.image, &batch.batch, geo.patch);
    out.push(("d41f_vision_rgb_pad_to_patches (V7)", patch.validate(&batch.batch)));

    let embed = GemmPlan::build(rows, patch_side, geo.hidden, true);
    out.push(("d41f_gemm_nt_bf16_bias / patch_embed (V8)", embed.validate()));
    let qkv = GemmPlan::build(rows, geo.hidden, geo.hidden, true);
    out.push(("d41f_gemm_nt_bf16_bias / qkv slice (V11)", qkv.validate()));
    let proj = GemmPlan::build(rows, geo.hidden, geo.hidden, true);
    out.push(("d41f_gemm_nt_bf16_bias / attn proj (V15)", proj.validate()));
    let gate = GemmPlan::build(rows, geo.hidden, geo.mlp_gate_width(), false);
    out.push(("d41f_gemm_nt_bf16 / mlp linear1 (V16, no bias)", gate.validate()));
    let mlp2 = GemmPlan::build(rows, geo.intermediate, geo.hidden, false);
    out.push(("d41f_gemm_nt_bf16 / mlp linear2 (V16, no bias)", mlp2.validate()));

    let norm = NormPlan::build(rows, geo.hidden, true, NORM_EPS);
    out.push(("d41f_norm / block norm with residual (V10, V16)", norm.validate(geo.hidden)));
    let fc_norm = NormPlan::build(rows, geo.hidden, false, NORM_EPS);
    out.push(("d41f_norm / fc_norm (V17)", fc_norm.validate(geo.hidden)));

    let rope = RopePlan::build(rows, geo.heads);
    out.push(("d41f_vision_apply_rotary_2d (V13)", rope.validate()));
    let attn = AttnPlan::build(rows, geo.heads, batch.batch.image_raw_sizes.len());
    out.push(("d41f_vision_attn_varlen (V14)", attn.validate(rows)));
    let swiglu = SwiGluPlan::build(rows, geo.mlp_gate_width(), geo.intermediate);
    out.push(("d41f_vision_swiglu (V16)", swiglu.validate()));

    let downsample = DownPlan::build(geo, &batch.batch);
    out.push(("d41f_vision_batch_downsample (V18)", downsample.validate(&batch.batch)));

    let aligner = GemmPlan::build(down, geo.aligner_in(), geo.llm_hidden, true);
    out.push(("d41f_gemm_nt_bf16_bias / aligner layers.0 (V19)", aligner.validate()));
    let gelu = GeluPlan::build(down, geo.llm_hidden);
    out.push(("d41f_gelu / aligner layers.1 (V19)", gelu.validate()));
    let aligner2 = GemmPlan::build(down, geo.llm_hidden, geo.llm_hidden, true);
    out.push(("d41f_gemm_nt_bf16_bias / aligner layers.2 (V19)", aligner2.validate()));

    let merge = MergePlan::build(&batch.token_type, down, geo.llm_hidden);
    out.push(("d41f_vision_replace_input_embeds (V20, h5120)", merge.validate(down)));
    out
}

/// The weight names the tower needs, straight from the checkpoint plan.
///
/// The tensor *layouts* are fixed by the checkpoint's vision weights; this only proves the names
/// resolve, because a missing name would otherwise surface as a zero-filled
/// weight on the device.
pub fn vision_weight_names(dir: &Path, geo: &VGeo) -> Result<Vec<String>, String> {
    let mut spec = ds41f_weights::plan::Spec::for_layout(0, 0);
    spec.vision_blocks = geo.depth;
    let plan = ds41f_weights::plan::build_plan(dir, &spec)?;
    let mut names: Vec<String> = plan
        .items
        .iter()
        .filter(|item| item.hf_name.starts_with("vision.") || item.hf_name.starts_with("aligner."))
        .map(|item| item.hf_name.clone())
        .collect();
    names.sort();
    Ok(names)
}

// ---------------------------------------------------------------------------
// entry points
// ---------------------------------------------------------------------------

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

const USAGE: &str = "usage: ig-cli-v41f vision --dir CKPT --out DIR [--width W] [--height H] [--seed N]\n\
     \x20      ig-cli-v41f vision --dir CKPT --out DIR --run   (strict: streaming taps, first failure aborts)\n\
     \x20      ig-cli-v41f vision --dir CKPT --plan [--width W] [--height H]\n\
     \x20      ig-cli-v41f vision --dir CKPT --check-abi [--width W] [--height H]\n\
     \x20      ig-cli-v41f vision-diff --a DIR --b DIR\n\
     \n\
     vision drives the 32-block ViT tower, the downsample concat branch and the\n\
     aligner through the d41f C ABI, and writes the contract's 18 vision taps\n\
     (v00..v17). --plan prints the step table with each step's entry, buffer mode\n\
     and minimum bytes without touching a device. Without a device the run does NOT\n\
     fall back to host arithmetic: every step whose entry is missing or whose\n\
     exported variant bakes another geometry is reported on stderr and in\n\
     fingerprints.json's `unsupported` list. The engine-side V0 (placeholder\n\
     expansion) is reported separately as `engine_side`: this driver has no entry\n\
     for it and it is not counted as a tower refusal. It needs a\n\
     build with --features cuda-ops against a DS41F_WITH_CUDA_OPS=1/\n\
     DS41F_WITH_VENDOR=1 shim; d41f_cuda_ops_active() must be 1. --check-abi needs\n\
     no device: it builds the descriptor set for every entry and runs\n\
     d41f_check_tensor plus the ABI header's own value rules.";

fn write_manifest(
    out: &Path,
    report: &Report,
    geo: &VGeo,
    batch: &VisionBatch,
    width: usize,
    height: usize,
    seed: u32,
    weight_names: &[String],
    strict: bool,
) -> Result<(), String> {
    std::fs::create_dir_all(out).map_err(|e| format!("create {}: {e}", out.display()))?;
    let unsupported: Vec<Value> = report
        .refusals
        .iter()
        .filter(|refusal| !refusal.is_engine_side())
        .map(Refusal::json)
        .collect();
    let engine_side: Vec<Value> = report
        .refusals
        .iter()
        .filter(|refusal| refusal.is_engine_side())
        .map(Refusal::json)
        .collect();
    let missing: Vec<&str> = CONTRACT_TAPS
        .iter()
        .copied()
        .filter(|name| !report.produced.contains(name))
        .collect();
    let steps: Vec<Value> = STEPS
        .iter()
        .map(|step| {
            let state = if report.ran.contains(&step.id) {
                "ran"
            } else if let Some(refusal) = report.refusals.iter().find(|r| r.step == step.id) {
                refusal.kind
            } else if step.taps.iter().any(|t| report.produced.contains(t)) {
                "produced"
            } else {
                "skipped"
            };
            json!({
                "id": step.id,
                "entry": step.entry,
                "source": step.source.label(),
                "buffer_mode": step.source.buffer_mode(),
                "taps": step.taps,
                "needs": step.needs,
                "repeat": step.repeat,
                "calls": step.calls,
                "state": state,
            })
        })
        .collect();
    let manifest = json!({
        "producer": "ig-cli-v41f vision (ABI driver)",
        "mode": if strict { "--run (strict, streaming)" } else { "collecting" },
        "backend": backend_name(),
        "cuda_ops_active": crate::layer0::cuda_ops_active(),
        "buffers": {
            "mode": if crate::cudamem::device_mode() { "device" } else { "host" },
            "backend": crate::cudamem::backend(),
        },
        "input": {
            "source": [width, height],
            "lcg_seed": seed,
            "pixels": "harness bytes at the delivered size (host-input), not an entry output",
            "input_embeds": "zeros (host-input): the text prefix is the text side's",
        },
        "geometry": {
            "depth": geo.depth,
            "hidden": geo.hidden,
            "heads": geo.heads,
            "head_dim": geo.head_dim(),
            "rope_half": geo.rope_half(),
            "intermediate": geo.intermediate,
            "patch": geo.patch,
            "downsample": geo.downsample,
            "aligner_in": geo.aligner_in(),
            "llm_hidden": geo.llm_hidden,
            "norm_eps": NORM_EPS,
            "layout": {
                "n_llm_h": batch.layout.n_llm_h,
                "n_llm_w": batch.layout.n_llm_w,
                "best_height": batch.layout.best_height,
                "best_width": batch.layout.best_width,
                "n_vit_h": batch.layout.n_vit_h,
                "n_vit_w": batch.layout.n_vit_w,
                "num_tokens": batch.layout.num_tokens,
                "expanded_image_token_len": expanded_image_token_len(batch.layout.n_llm_h, batch.layout.n_llm_w),
            },
            "patches": batch.patches(),
            "num_downsampled_patch": batch.downsampled(),
        },
        "norm_variants": norm_variant_rows(geo)
            .into_iter()
            .map(|row| {
                json!({
                    "tuple": row.tuple,
                    "variant": row.variant,
                    "width_bound": row.width_bound,
                })
            })
            .collect::<Vec<_>>(),
        "weights": {
            "mapped": weight_names.len(),
            "names": weight_names,
        },
        "taps": report.rows,
        "steps": steps,
        "unsupported": unsupported,
        "engine_side": engine_side,
        "first_failure": report.first_failure,
        "taps_missing": missing,
        "taps_complete": missing.is_empty(),
        "total_ms": report.total_ms,
    });
    let text = serde_json::to_string_pretty(&manifest).map_err(|e| format!("serialise manifest: {e}"))?;
    std::fs::write(out.join("fingerprints.json"), text).map_err(|e| format!("write manifest: {e}"))?;
    Ok(())
}

pub fn run(args: &[String]) -> ExitCode {
    let Some(dir) = flag(args, "--dir") else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let dir = PathBuf::from(dir);
    // The gate's single image: one small, non-square image (64x48 by default), so
    // that the geometry stays hand-checkable.
    let width = flag(args, "--width").and_then(|v| v.parse::<usize>().ok()).unwrap_or(64);
    let height = flag(args, "--height").and_then(|v| v.parse::<usize>().ok()).unwrap_or(48);
    let seed = flag(args, "--seed").and_then(|v| v.parse::<u32>().ok()).unwrap_or(0x2545_f491);
    let check = args.iter().any(|a| a == "--check-abi");
    let plan = args.iter().any(|a| a == "--plan");
    let strict = args.iter().any(|a| a == "--run");

    let cfg_text = match std::fs::read_to_string(dir.join("config.json")) {
        Ok(text) => text,
        Err(err) => {
            eprintln!("VISION FAILED: read {}/config.json: {err}", dir.display());
            return ExitCode::FAILURE;
        }
    };
    let geo = match VGeo::from_json(&cfg_text) {
        Ok(geo) => geo,
        Err(err) => {
            eprintln!("VISION FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(err) = geo.check_against_the_contract() {
        eprintln!("VISION FAILED: {err}");
        return ExitCode::FAILURE;
    }

    if check {
        println!("vision --check-abi: {}x{} backend={}", width, height, backend_name());
        println!(
            "geometry: depth {} hidden {} heads {} head_dim {} rope_half {} inter {} patch {} \
             downsample {} aligner_in {} llm_hidden {}",
            geo.depth,
            geo.hidden,
            geo.heads,
            geo.head_dim(),
            geo.rope_half(),
            geo.intermediate,
            geo.patch,
            geo.downsample,
            geo.aligner_in(),
            geo.llm_hidden
        );
        let mut failures = 0usize;
        for (what, result) in check_abi(&geo, width, height) {
            match result {
                Ok(detail) => println!("  PASS {what:<58} {detail}"),
                Err(err) => {
                    failures += 1;
                    println!("  FAIL {what:<58} {err}");
                }
            }
        }
        // The norm variant table is a capability, not a descriptor: report what the
        // entry resolves rather than failing a descriptor gate over it. A width is
        // bound when *either* xdim row exists; a NONE on the other tuple is not a gap.
        let rows = norm_variant_rows(&geo);
        let mut unbound: Vec<u32> = Vec::new();
        for row in &rows {
            if !row.width_bound && !unbound.contains(&row.flags) {
                unbound.push(row.flags);
            }
            println!("  NORM {:<58} variant {}", row.tuple, row.verdict());
        }
        if !unbound.is_empty() {
            println!(
                "  VISION-NORM GAP: {} norm width(s) (flags {unbound:?}) have no bound variant; \
                 the norm steps that ask them are variant-miss refusals until the \
                 d={} rows are exported",
                unbound.len(),
                geo.hidden
            );
        }
        // Advisory: the descriptor half does not need the weights, and a directory
        // that carries only config.json must not turn the gate red.
        match vision_weight_names(&dir, &geo) {
            Ok(names) => println!("  PASS {:<58} {} tensor(s)", "vision weights resolve", names.len()),
            Err(err) => println!("  SKIP {:<58} {err}", "vision weights resolve"),
        }
        if failures == 0 {
            println!("VISION-ABI OK (every descriptor passes d41f_check_tensor and the header rules)");
            ExitCode::SUCCESS
        } else {
            println!("VISION-ABI FAIL ({failures} check(s) rejected)");
            ExitCode::FAILURE
        }
    } else if plan {
        let batch = match source_batch(args, width, height, &geo, seed) {
            Ok(batch) => batch,
            Err(err) => {
                eprintln!("VISION REFUSED: {err}");
                return ExitCode::FAILURE;
            }
        };
        print_plan(&geo, &batch);
        let lines = plan_steps(&geo, &batch);
        let tower_missed = lines
            .iter()
            .filter(|(step, state)| step.source != Source::EngineSide && state.is_err())
            .count();
        if tower_missed == 0 {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        }
    } else {
        match device_gate() {
            DeviceGate::Refused(reason) => {
                eprintln!("VISION REFUSED: {reason}");
                eprintln!("{USAGE}");
                ExitCode::FAILURE
            }
            DeviceGate::Ready => {
                let out = PathBuf::from(flag(args, "--out").unwrap_or_else(|| "abi-vision".to_string()));
                let batch = match source_batch(args, width, height, &geo, seed) {
                    Ok(batch) => batch,
                    Err(err) => {
                        eprintln!("VISION REFUSED: {err}");
                        return ExitCode::FAILURE;
                    }
                };
                let weight_names = match vision_weight_names(&dir, &geo) {
                    Ok(names) => names,
                    Err(err) => {
                        eprintln!("VISION FAILED: {err}");
                        return ExitCode::FAILURE;
                    }
                };
                // The tower needs the vendor entries (the plain bf16 GEMM and the
                // bias one), so the backend is brought up once, before the first
                // entry, exactly as the text driver does.
                // The backend is not the only thing a device run needs: a buffer is host memory until
                // the mode says otherwise, and this driver never said so. The tower's first device run
                // produced seven taps - the geometry, the normalisation, the patch grid - and then
                // `d41f_gemm_nt_bf16_bias` refused a host pointer, which is the same defect the whole-model
                // driver had one day earlier and in exactly the same place: before its first entry.
                crate::cudamem::set_mode(crate::cudamem::Mode::Device);
                if let Err(err) = ensure_backend() {
                    eprintln!("VISION REFUSED: backend init: {err}");
                    return ExitCode::FAILURE;
                }
                match walk(&dir, &out, &geo, &batch, strict) {
                    Ok(report) => {
                        if let Err(err) = write_manifest(
                            &out,
                            &report,
                            &geo,
                            &batch,
                            width,
                            height,
                            seed,
                            &weight_names,
                            strict,
                        ) {
                            eprintln!("VISION FAILED: {err}");
                            return ExitCode::FAILURE;
                        }
                        let refused = report.refusals.iter().filter(|r| !r.is_engine_side()).count();
                        let engine_side = report.refusals.iter().filter(|r| r.is_engine_side()).count();
                        println!(
                            "vision: backend={} mode={} taps={}/{} refused={} engine-side={} total={:.1} ms",
                            backend_name(),
                            if strict { "run" } else { "collect" },
                            report.produced.len(),
                            CONTRACT_TAPS.len(),
                            refused,
                            engine_side,
                            report.total_ms
                        );
                        for tap in &report.rows {
                            println!(
                                "  {:<20} {:>18} {} {}",
                                tap["name"].as_str().unwrap_or("?"),
                                format!("{:?}", tap["shape"]),
                                tap["dtype"].as_str().unwrap_or("?"),
                                &tap["sha256"].as_str().unwrap_or("")[..16]
                            );
                        }
                        if let Some(failure) = &report.first_failure {
                            println!("VISION FIRST FAILURE {failure}");
                        }
                        if refused == 0 {
                            ExitCode::SUCCESS
                        } else {
                            println!(
                                "VISION PARTIAL ({}/{} contract taps produced, {} refusal(s))",
                                report.produced.len(),
                                CONTRACT_TAPS.len(),
                                refused
                            );
                            ExitCode::FAILURE
                        }
                    }
                    Err(err) => {
                        eprintln!("VISION FAILED: {err}");
                        ExitCode::FAILURE
                    }
                }
            }
        }
    }
}

/// `vision-diff --a DIR --b DIR`: the text driver's comparison, unchanged.
pub fn diff(args: &[String]) -> ExitCode {
    if flag(args, "--a").is_none() || flag(args, "--b").is_none() {
        eprintln!("usage: ig-cli-v41f vision-diff --a DIR --b DIR");
        return ExitCode::from(2);
    }
    crate::ref_layer0::diff(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The FA4 call's max_seqlen is the largest step of cu_seqlens.
    #[test]
    fn max_seqlen_is_the_largest_cu_seqlens_step() {
        assert_eq!(max_seqlen_of(&[0, 16]), 16);
        assert_eq!(max_seqlen_of(&[0, 1581, 3629]), 2048);
        assert_eq!(max_seqlen_of(&[0, 8549, 8731, 9755]), 8549);
        assert_eq!(max_seqlen_of(&[0]), 1);
        assert_eq!(max_seqlen_of(&[0, 0, 5]), 5);
    }

    /// The weights are read from the checkpoint once: the tower holds no reader and borrows the
    /// resident buffers (a block, the aligner, the merge's pad rows); the runner makes them
    /// resident on its first image only; and the packed qkv is split from the checkpoint's host
    /// bytes, never read back from the device.
    #[test]
    fn vision_weights_are_read_once_and_kept_resident() {
        let source = include_str!("vision.rs");
        let body = &source[..source.find("#[cfg(test)]\nmod tests {").unwrap()];
        let tower = &body[body.find("struct Tower {").unwrap()..];
        let tower = &tower[..tower.find("\n}\n").unwrap()];
        assert!(!tower.contains("Weights,") && tower.contains("resident: std::rc::Rc<ResidentWeights>"), "{tower}");
        let imp = &body[body.find("impl Tower {").unwrap()..body.find("pub(crate) struct VisionRunner").unwrap()];
        assert!(!imp.contains("load_weight(") && !imp.contains("weights.get("), "the tower reads the checkpoint");
        let load = &body[body.find("    fn load_inner(").unwrap()..body.find("    pub(crate) fn bytes(&self) -> usize {").unwrap()];
        assert!(load.contains("host_weight(weights, &format!(\"{prefix}.attn.wqkv.weight\")"), "qkv not split from host bytes");
        assert!(!load.contains(".read()"), "a resident weight is read back from the device");
        let runner = &body[body.find("    fn resident(&mut self)").unwrap()..];
        let runner = &runner[..runner.find("\n    }\n").unwrap()];
        assert!(runner.contains("if self.resident.is_none()") && runner.contains("self.weights.take()"), "{runner}");
        let encode = &body[body.find("    pub(crate) fn encode(").unwrap()..];
        let encode = &encode[..encode.find("\n    }\n").unwrap()];
        assert!(encode.contains("self.resident()?") && !encode.contains("Weights::open"), "{encode}");
    }

    /// The activation scratch grows to the largest image and never shrinks; every lease is the
    /// image's own size and starts cleared, also after a larger image wrote the block; the bound
    /// is the bytes held.
    #[test]
    fn vision_scratch_grows_leases_and_clears() {
        let geo = pinned();
        let mut scratch = VisionScratch::new();
        scratch.ensure(&geo, 64, 8);
        let first = scratch.bytes();
        assert_eq!(first, VisionScratch::bound_bytes(&geo, 64, 8));
        let mut lease = VisionScratch::take(&scratch.hidden[0], &[1, 64, geo.hidden]).unwrap();
        assert_eq!(lease.bytes_len(), 64 * geo.hidden * 2);
        lease.upload(&vec![0x5a; 64 * geo.hidden * 2]).unwrap();
        drop(lease);
        // A smaller image leases a prefix of the same block, cleared again.
        let small = VisionScratch::take(&scratch.hidden[0], &[1, 16, geo.hidden]).unwrap();
        assert_eq!(small.bytes_len(), 16 * geo.hidden * 2);
        assert!(small.read().unwrap().iter().all(|&b| b == 0), "the lease starts from zeros");
        drop(small);
        scratch.ensure(&geo, 32, 4);
        assert_eq!(scratch.bytes(), first, "a smaller image does not reallocate");
        scratch.ensure(&geo, 128, 8);
        assert_eq!(scratch.bytes(), VisionScratch::bound_bytes(&geo, 128, 8));
        let al = VisionScratch::take(&scratch.al[1], &[8, geo.llm_hidden]).unwrap();
        assert_eq!(al.bytes_len(), 8 * geo.llm_hidden * 2);
    }

    /// The serving path is quiet by default: `encode` turns the step lines off unless
    /// `DS41F_P4_VISION_TRACE=1` (the text driver's walk keeps them).
    #[test]
    fn serving_vision_steps_are_quiet_by_default() {
        if std::env::var_os("DS41F_P4_VISION_TRACE").is_none() {
            assert!(!vision_trace());
        }
        let source = include_str!("vision.rs");
        let encode = &source[source.find("    pub(crate) fn encode(").unwrap()..];
        let encode = &encode[..encode.find("\n    }\n").unwrap()];
        assert!(encode.contains("tower.trace = vision_trace();"), "{encode}");
        let begin = &source[source.find("    fn begin(&self").unwrap()..];
        assert!(begin[..begin.find("match block").unwrap()].contains("if !self.trace"));
    }

    fn pinned() -> VGeo {
        VGeo {
            depth: 32,
            hidden: 1024,
            heads: 16,
            intermediate: 2816,
            patch: 14,
            downsample: 3,
            max_n_token: 1024,
            min_pixels: 295_936,
            theta: 10_000.0,
            llm_hidden: 5120,
            aligner_depth: 2,
        }
    }

    const W: usize = 64;
    const H: usize = 48;

    fn batch() -> VisionBatch {
        VisionBatch::from_source(W, H, &pinned(), 7).expect("in-budget image")
    }

    #[test]
    fn geo_reads_the_pinned_keys_and_matches_the_contract_constants() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../ds41f-model/tests/fixtures/config.json");
        let text = std::fs::read_to_string(path).expect("fixture config");
        let geo = VGeo::from_json(&text).expect("parse");
        geo.check_against_the_contract().expect("the fixture is the W5V tower");
        assert_eq!((geo.depth, geo.hidden, geo.heads), (32, 1024, 16));
        assert_eq!(geo.head_dim(), 64);
        assert_eq!(geo.rope_half(), 16);
        assert_eq!(geo.qkv_width(), 3072);
        assert_eq!(geo.mlp_gate_width(), 5632);
        assert_eq!(geo.aligner_in(), 9216);
        assert_eq!(geo.llm_hidden, 5120);
        // The materialisation points: every odd block and the last one.
        assert!(!geo.materialises_residual(0));
        assert!(geo.materialises_residual(1));
        assert!(geo.materialises_residual(31));
        assert_eq!((0..32).filter(|i| geo.materialises_residual(*i)).count(), 16);
    }

    #[test]
    fn a_foreign_tower_is_refused_before_any_descriptor_is_built() {
        let mut geo = pinned();
        geo.heads = 12;
        let err = geo.check_against_the_contract().expect_err("12 heads is not the V4.1 tower");
        assert!(err.contains("num_attention_heads"), "unexpected: {err}");
    }

    #[test]
    fn host_taps_are_the_contracts_batch_tables() {
        let geo = pinned();
        let batch = batch();
        assert_eq!((batch.layout.n_vit_w, batch.layout.n_vit_h), (45, 34));
        assert_eq!(batch.layout.num_tokens, 194);
        assert_eq!(batch.pos_id.len(), 45 * 34);
        assert_eq!(batch.token_type.len(), 194);
        // One IMAGE type per LLM row (n_llm_w * n_llm_h), plus the newlines.
        assert_eq!(batch.token_type.iter().filter(|t| **t == TOKEN_TYPE_IMAGE).count(), 15 * 12);
        // v02_layout: the 7-tuple plus the crop.
        assert_eq!(batch.layout_row(), [12, 15, 630, 476, 45, 34, 194, 45, 34]);

        let taps = host_taps(&batch, &geo);
        let names = taps.names();
        assert_eq!(
            names,
            vec![
                "v01_mm_token_type",
                "v02_layout",
                "v03_images_raw",
                "v04_image_real_sizes",
                "v05_cu_raw_bytes",
                "v08_rope"
            ]
        );
        let rope = taps.0.iter().find(|t| t.name == "v08_rope").expect("rope tap");
        assert_eq!(rope.shape, vec![45 * 34, 64]);
        assert_eq!(rope.bytes.len(), 45 * 34 * 64 * 4);
        // The first patch is position (0,0): cos 1 in the first 32 columns, sin 0
        // in the last 32.
        let row: Vec<f32> = rope.bytes[..64 * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert!(row[..32].iter().all(|v| *v == 1.0), "cos of position (0,0)");
        assert!(row[32..].iter().all(|v| *v == 0.0), "sin of position (0,0)");
        let raw = taps.0.iter().find(|t| t.name == "v03_images_raw").expect("raw");
        assert_eq!(raw.bytes.len(), W * H * 3);
        let cu = taps.0.iter().find(|t| t.name == "v05_cu_raw_bytes").expect("cu");
        assert_eq!(cu.dtype, "i64");
        assert_eq!(cu.bytes.len(), 16, "two i64 entries for one image");
    }

    /// The two traps, at the driver's boundary: (1) an out-of-budget
    /// image is the producer's to resample, so the driver refuses instead of
    /// inventing bytes; (2) an in-budget image is never resampled, so its canvas
    /// is mostly pad.
    #[test]
    fn the_producer_boundary_refuses_an_out_of_budget_image() {
        let geo = pinned();
        assert!(VisionBatch::from_source(100, 100, &geo, 0).is_ok());
        let err = VisionBatch::from_source(4096, 3072, &geo, 0).expect_err("out of budget");
        assert!(err.contains("ImageOps.contain"), "unexpected: {err}");
        assert!(err.contains("G-V9"), "the refusal names the gap: {err}");
    }

    #[test]
    fn descriptor_sets_pass_the_entries_checks() {
        let geo = pinned();
        let results = check_abi(&geo, W, H);
        assert_eq!(results.len(), 16, "one row per descriptor set the tower hands over");
        for (what, result) in results {
            assert!(result.is_ok(), "{what}: {}", result.unwrap_err());
        }
    }

    #[test]
    fn every_check_abi_row_holds_for_every_small_image() {
        let geo = pinned();
        for (w, h) in [(64usize, 48usize), (1, 1), (616, 532), (100, 100), (63, 47)] {
            for (what, result) in check_abi(&geo, w, h) {
                assert!(result.is_ok(), "{w}x{h}, {what}: {}", result.unwrap_err());
            }
        }
    }

    #[test]
    fn the_downsample_variant_is_the_one_the_tower_needs() {
        let geo = pinned();
        let batch = batch();
        let down = DownPlan::build(&geo, &batch.batch);
        assert_eq!(down.chosen_variant(), (3, 1024, 0), "G-V2: ratio 3, dim 1024, concat");
        // 45x34 patches at ratio 3 -> 15 x 12 = 180 downsampled rows.
        assert_eq!(batch.batch.num_downsampled_patch, 180);
        assert_eq!(down.embeds.tensor.dims(), &[180i64, 1024, 3, 3]);
        assert_eq!(down.embeds.bytes().len(), 180 * 9216 * 2);
    }

    /// The packed qkv projection is cut on projection strides, not row strides.
    ///
    /// The tower's first device run died in `Buffer::from_bytes` before its first
    /// block - `buffer [1024, 1024] needs 2097152 bytes`, `left: 2048` - because
    /// the `[h, h]` weight slabs were cut with the bias's one-row stride. Once the
    /// checkpoint bytes are in hand the construction is pure, so this performs the
    /// driver's exact call and needs no device; reinstating the row stride turns it
    /// red on the same length rule.
    #[test]
    fn the_packed_qkv_projection_splits_into_whole_matrices() {
        let geo = pinned();
        let h = geo.hidden;
        let weight_bytes = h * h * 2;
        let mut qkv = vec![0u8; 3 * weight_bytes];
        let mut bias = vec![0u8; 3 * h * 2];
        // A distinct marker at the start of each projection and each bias row, so a
        // split that slices one slab three times cannot pass on lengths alone.
        for index in 0..3 {
            qkv[index * weight_bytes] = index as u8 + 1;
            bias[index * h * 2] = index as u8 + 1;
        }
        let (weights, biases) = split_packed_qkv(&qkv, &bias, h).expect("the packed qkv splits");
        for (index, weight) in weights.iter().enumerate() {
            assert_eq!(weight.bytes_len(), weight_bytes, "weight {index} is one whole [h, h] matrix");
            assert_eq!(weight.bytes()[0], index as u8 + 1, "weight {index} starts at its own projection");
        }
        for (index, row) in biases.iter().enumerate() {
            assert_eq!(row.bytes_len(), h * 2, "bias {index} is one [h] row");
            assert_eq!(row.bytes()[0], index as u8 + 1, "bias {index} starts at its own row");
        }
        // A tensor that is not three whole projections is refused by name rather
        // than sliced into a short buffer (the assertion this test pins).
        let err = match split_packed_qkv(&qkv[..weight_bytes], &bias, h) {
            Ok(_) => panic!("one projection is short but the split accepted it"),
            Err(err) => err,
        };
        assert!(err.contains("packed qkv weight"), "unexpected: {err}");
    }

    /// The 2-D rotary takes the full hidden row of one position, and one cache
    /// row per position.
    ///
    /// The tower's first full run reached block 0's V13 and the entry refused
    /// `x: shape[1] is 64, expected 1024`: the driver had flattened the 16 heads
    /// into separate rows and repeated each cache row per head to match. This
    /// builds the driver's descriptors and hands them to the entry itself with an
    /// identity cache (cos = 1, sin = 0), so acceptance is observable in the
    /// bytes: every value must come back unchanged. Reinstating either old shape
    /// makes the entry refuse the call.
    #[test]
    fn the_rotary_entry_takes_the_full_hidden_row_and_one_cache_row_per_position() {
        let geo = pinned();
        let rows = 4usize;
        let (x_shape, cache_shape) = rotary_shapes(rows, geo.hidden);
        assert_eq!(x_shape, [rows, geo.hidden], "x is one row per position");
        assert_eq!(cache_shape, [rows, 64], "the cache is one row per position");
        let mut cache_bytes = Vec::with_capacity(rows * 64 * 4);
        for _ in 0..rows {
            for _ in 0..32 {
                cache_bytes.extend_from_slice(&1.0f32.to_le_bytes());
            }
            for _ in 0..32 {
                cache_bytes.extend_from_slice(&0.0f32.to_le_bytes());
            }
        }
        let cache = Buffer::from_bytes(&cache_shape, dtype::F32, cache_bytes);
        // 1.0 in bf16 is 0x3f80; an identity rotation must return every value.
        let mut x_bytes = Vec::with_capacity(rows * geo.hidden * 2);
        for _ in 0..rows * geo.hidden {
            x_bytes.extend_from_slice(&0x3f80u16.to_le_bytes());
        }
        let x = Buffer::from_bytes(&x_shape, dtype::BF16, x_bytes);
        let mut descriptor = x.view(&x_shape, &[geo.hidden as i64, 1]);
        let code = unsafe {
            ffi::d41f_vision_apply_rotary_2d(cache.ptr(), &mut descriptor, 0, 0, std::ptr::null_mut())
        };
        assert_eq!(
            code,
            status::OK,
            "the entry refused the driver's descriptors: {}",
            last_error_text()
        );
        let got = x.read().expect("the host buffer reads back");
        assert!(
            got.chunks_exact(2).all(|c| u16::from_le_bytes([c[0], c[1]]) == 0x3f80),
            "the identity rotation changed a value"
        );
    }

    #[test]
    fn the_merge_plan_indexes_the_types_not_the_vocabulary_ids() {
        let geo = pinned();
        let batch = batch();
        let merge = MergePlan::build(&batch.token_type, batch.batch.num_downsampled_patch, geo.llm_hidden);
        // image_token_id is TokenType.IMAGE = 2, not vocab_size + 2 = 129282.
        assert_eq!(merge.image_token_id, 2);
        assert!(merge.validate(batch.batch.num_downsampled_patch).is_ok());
        assert!(merge.validate(batch.batch.num_downsampled_patch + 1).is_err());
    }

    /// The row-source table: 180 image rows in order, then the pad rows, and the
    /// newline/start/end kinds must match the entry's `[newline, start, end]`
    /// triple. A table that shifted by one row would fail every count below.
    #[test]
    fn the_merge_row_source_table_is_the_token_type_array() {
        let batch = batch();
        let table = merge_row_sources(&batch.token_type);
        assert_eq!(table.len(), batch.token_type.len() * 2);
        let images = table.chunks_exact(2).filter(|r| r[0] == SRC_IMAGE).count();
        assert_eq!(images, 180, "one row per downsampled patch");
        let ranks: Vec<i32> = table.chunks_exact(2).filter(|r| r[0] == SRC_IMAGE).map(|r| r[1]).collect();
        assert_eq!(ranks.first(), Some(&0));
        assert_eq!(ranks.last(), Some(&179));
        assert_eq!(table.chunks_exact(2).filter(|r| r[0] == SRC_START).count(), 1);
        assert_eq!(table.chunks_exact(2).filter(|r| r[0] == SRC_END).count(), 1);
        assert_eq!(table.chunks_exact(2).filter(|r| r[0] == SRC_NEWLINE).count(), batch.layout.n_llm_h);
        assert_eq!(table.chunks_exact(2).filter(|r| r[0] == SRC_UNTOUCHED).count(), 0);
        // The pad ids the entry takes are [newline, start, end].
        let merge = MergePlan::build(&batch.token_type, 180, 5120);
        let ids: Vec<i32> = merge
            .pad_ids
            .bytes()
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(ids, vec![TOKEN_TYPE_IMAGE_NEW_LINE, TOKEN_TYPE_IMAGE_START, TOKEN_TYPE_IMAGE_END]);
    }

    // -----------------------------------------------------------------------
    // Embedding merge positions against the pinned upstream kernel
    // -----------------------------------------------------------------------
    //
    // The capture (`ds41f-model/tests/fixtures/vision-upstream-golden.json`,
    // provenance block) was produced by running upstream's own
    // `replace_input_embeds` host wrapper at `774ce244`: the `image_token_offset`
    // table is the output of the `torch.cumsum` inside that function, captured
    // at the tilelang launcher, so it is upstream's arithmetic and not a second
    // transcription. The expected row sources are the output of upstream's own
    // pure-PyTorch `replace_input_embeds_ref` (`image_embed_ops.py:100-124`),
    // executed on the same token array; the offset table is the output of the
    // `torch.cumsum` inside upstream's `replace_input_embeds`
    // (`image_embed_ops.py:31`). The port is measured against upstream's own
    // two implementations of the mapping, not against a third reading of it.

    fn golden() -> serde_json::Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../ds41f-model/tests/fixtures/vision-upstream-golden.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("{}: {err}", path.display()));
        serde_json::from_str(&text).unwrap_or_else(|err| panic!("{}: {err}", path.display()))
    }

    fn captured_i32(value: &serde_json::Value, key: &str) -> Vec<i32> {
        value[key]
            .as_array()
            .unwrap_or_else(|| panic!("{key} is not an array"))
            .iter()
            .map(|v| v.as_i64().expect("i32") as i32)
            .collect()
    }

    fn captured_types(value: &serde_json::Value) -> Vec<i32> {
        value["token_types"]
            .as_str()
            .expect("token_types")
            .bytes()
            .map(|b| {
                assert!(b.is_ascii_digit(), "not a token type digit: {b}");
                (b - b'0') as i32
            })
            .collect()
    }

    fn read_i32(buffer: &Buffer) -> Vec<i32> {
        buffer
            .read()
            .expect("the host buffer reads back")
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// The three tables the driver hands the merge entry, plus the tap table.
    fn merge_tables(types: &[i32], image_rows: usize) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
        let plan = MergePlan::build(types, image_rows, pinned().llm_hidden);
        (read_i32(&plan.offset), read_i32(&plan.pad_ids), merge_row_sources(types))
    }

    /// Upstream's reference mapping (`replace_input_embeds_ref`) as the port's
    /// two-field row-source code: `row` is an images_embeds row or -1, `pad`
    /// is a pad-embeds row or -1.
    fn upstream_sources(types: &[i32], image_row: &[i32], pad_row: &[i32]) -> Vec<i32> {
        let mut sources = Vec::with_capacity(types.len() * 2);
        for (index, kind) in types.iter().enumerate() {
            let (code, rank) = if image_row[index] >= 0 {
                (SRC_IMAGE, image_row[index])
            } else {
                match *kind {
                    TOKEN_TYPE_IMAGE_NEW_LINE => (SRC_NEWLINE, -1),
                    TOKEN_TYPE_IMAGE_START => (SRC_START, -1),
                    TOKEN_TYPE_IMAGE_END => (SRC_END, -1),
                    _ => (SRC_UNTOUCHED, -1),
                }
            };
            if pad_row[index] >= 0 {
                let expected = match pad_row[index] {
                    0 => SRC_NEWLINE,
                    1 => SRC_START,
                    2 => SRC_END,
                    other => panic!("upstream ref used pad row {other}"),
                };
                assert_eq!(code, expected, "token {index}: kind and upstream pad row disagree");
            }
            sources.push(code);
            sources.push(rank);
        }
        sources
    }

    fn compare_merge(
        name: &str,
        case: &serde_json::Value,
        offset: &[i32],
        pad_ids: &[i32],
        sources: &[i32],
    ) -> Result<(), String> {
        let parts = &case["parts"];
        let want_offset = captured_i32(parts, "offset");
        if offset.len() != want_offset.len() {
            return Err(format!(
                "{name}: {} offsets, upstream has {}",
                offset.len(),
                want_offset.len()
            ));
        }
        for (index, (got, want)) in offset.iter().zip(&want_offset).enumerate() {
            if got != want {
                return Err(format!(
                    "{name}: offset[{index}] is {got}, upstream says {want}"
                ));
            }
        }
        let want_pad = captured_i32(parts, "pad_ids");
        if pad_ids != want_pad {
            return Err(format!("{name}: pad ids {pad_ids:?} != upstream {want_pad:?}"));
        }
        let types = captured_types(parts);
        let image_row = captured_i32(parts, "image_row");
        let pad_row = captured_i32(parts, "pad_row");
        if types.len() != image_row.len() || types.len() != pad_row.len() {
            return Err(format!(
                "{name}: capture has {} types, {} image rows, {} pad rows",
                types.len(),
                image_row.len(),
                pad_row.len()
            ));
        }
        let want_sources = upstream_sources(&types, &image_row, &pad_row);
        if sources.len() != want_sources.len() {
            return Err(format!(
                "{name}: {} row sources, upstream has {}",
                sources.len(),
                want_sources.len()
            ));
        }
        for (index, (got, want)) in sources.iter().zip(&want_sources).enumerate() {
            if got != want {
                return Err(format!(
                    "{name}: row source[{index}] (token {}) is {got}, upstream says {want}",
                    index / 2
                ));
            }
        }
        Ok(())
    }

    /// Merge positions, positive direction: the offset table, the pad triple and the
    /// row-source map must equal upstream's on a single image inside text, two
    /// images with text between them (offsets continue across images), and an
    /// image at the start of the sequence.
    #[test]
    fn w5v2_merge_positions_match_the_pinned_upstream_kernel_input() {
        let golden = golden();
        assert_eq!(
            golden["provenance"]["commit"].as_str(),
            Some("774ce244b87cc0eb8d4b94ab9f5de2ab22049f01"),
            "the capture is not the PIN's DeepInfer commit"
        );
        let cases = golden["merge"].as_array().expect("merge cases");
        assert_eq!(cases.len(), 3, "the capture lost its merge sequences");
        let mut two_images = 0usize;
        for case in cases {
            let name = case["name"].as_str().expect("name");
            let parts = &case["parts"];
            let types = captured_types(parts);
            let want_offset = captured_i32(parts, "offset");
            let image_rows = parts["image_rows"].as_u64().expect("image_rows") as usize;
            // The capture's own invariant: upstream's table is the inclusive
            // count of IMAGE types. This keeps the fixture honest.
            let mut running = 0i32;
            for (index, kind) in types.iter().enumerate() {
                if *kind == TOKEN_TYPE_IMAGE {
                    running += 1;
                }
                assert_eq!(
                    want_offset[index], running,
                    "{name}: capture offset {index} is not the inclusive IMAGE count"
                );
            }
            assert_eq!(want_offset.last().copied().unwrap_or(0) as usize, image_rows);
            // Upstream's ref mapping and its offset table must agree: an
            // image token's images_embeds row is `offset - 1`.
            let image_row = captured_i32(parts, "image_row");
            for (index, kind) in types.iter().enumerate() {
                if *kind == TOKEN_TYPE_IMAGE {
                    assert_eq!(
                        image_row[index],
                        want_offset[index] - 1,
                        "{name}: upstream ref and offset disagree at token {index}"
                    );
                }
            }
            if types.iter().filter(|k| **k == TOKEN_TYPE_IMAGE).count() > 200 {
                two_images += 1;
            }
            let (offset, pad_ids, sources) = merge_tables(&types, image_rows);
            compare_merge(name, case, &offset, &pad_ids, &sources)
                .unwrap_or_else(|err| panic!("image token merge: {err}"));
        }
        assert!(two_images >= 1, "the capture has no multi-image sequence");
    }

    /// Merge positions, negative direction: "shift an offset" must fail.
    ///
    /// Taking the table the driver would really hand the entry and moving one
    /// image token's rank by one must fail, and name that index. Both tables
    /// are exercised: the offset table the entry indexes with, and the
    /// row-source map the tap reports.
    #[test]
    fn w5v2_a_shifted_offset_is_red() {
        let golden = golden();
        let case = golden["merge"]
            .as_array()
            .expect("merge")
            .iter()
            .find(|case| case["name"].as_str() == Some("single-image"))
            .expect("the single-image capture");
        let parts = &case["parts"];
        let types = captured_types(parts);
        let image_rows = parts["image_rows"].as_u64().expect("image_rows") as usize;
        let (offset, pad_ids, sources) = merge_tables(&types, image_rows);
        compare_merge("single-image", case, &offset, &pad_ids, &sources)
            .expect("the unmodified tables must pass before the mutation is judged");

        let image_index = types
            .iter()
            .position(|kind| *kind == TOKEN_TYPE_IMAGE)
            .expect("an IMAGE token")
            + 3;
        let mut shifted = offset.clone();
        shifted[image_index] += 1;
        let err = compare_merge("single-image", case, &shifted, &pad_ids, &sources)
            .expect_err("one shifted offset must fail the gate");
        assert!(
            err.contains(&format!("offset[{image_index}]")),
            "the failure must name the shifted row: {err}"
        );

        let mut shifted_sources = sources;
        shifted_sources[image_index * 2 + 1] += 1;
        let err = compare_merge("single-image", case, &offset, &pad_ids, &shifted_sources)
            .expect_err("one shifted image rank must fail the gate");
        assert!(err.contains("row source"), "unexpected: {err}");
    }

    #[test]
    fn every_contract_tap_has_exactly_one_producing_step() {
        let declared = declared_taps();
        for name in CONTRACT_TAPS {
            let count = STEPS.iter().filter(|s| s.taps.contains(name)).count();
            assert_eq!(count, 1, "{name} is claimed by {count} steps");
            assert!(declared.contains(name), "{name} is not reachable from the step table");
        }
        assert_eq!(declared.len(), CONTRACT_TAPS.len(), "the table declares a tap the contract does not");
        assert_eq!(CONTRACT_TAPS.len(), 18, "the tower has 18 taps");
    }

    /// The block body must be one contiguous run of `repeat == BLOCK_REPEAT` steps,
    /// otherwise the walker would run a step 32 times after its consumers.
    #[test]
    fn the_block_body_is_one_contiguous_run() {
        let body = block_body();
        assert_eq!(body.len(), 7, "norm1, qkv, split, rope, attn, proj, norm2+mlp");
        assert_eq!(body[0].id, "v10_norm1");
        assert_eq!(body[6].id, "v16_norm2_mlp");
        for step in body {
            assert_eq!(step.repeat, BLOCK_REPEAT);
        }
        let first = STEPS.iter().position(|s| s.id == "v10_norm1").expect("body start");
        for (offset, step) in body.iter().enumerate() {
            assert_eq!(STEPS[first + offset].id, step.id);
        }
        for step in &STEPS[first + body.len()..] {
            assert_eq!(step.repeat, 1, "{}", step.id);
        }
    }

    /// The plan must open every tower step, and the only step it reports is the
    /// engine's. This is the gate on the eight-step defect: V13..V20 all name
    /// `v12_split`, a descriptor-view step the plan used to forget it had run.
    #[test]
    fn the_plan_opens_every_tower_step_and_names_the_engine_step() {
        let geo = pinned();
        let batch = batch();
        let lines = plan_steps(&geo, &batch);
        let refused: Vec<(&str, &str)> = lines
            .iter()
            .filter_map(|(step, state)| state.as_ref().err().map(|r| (step.id, r.kind)))
            .collect();
        assert_eq!(
            refused,
            vec![("v0_placeholder_expand", "engine-side")],
            "every step but the engine's must be open: d=1024 is bound (see the norm test)"
        );
        let tower_open = lines
            .iter()
            .filter(|(step, state)| step.source != Source::EngineSide && state.is_ok())
            .count();
        assert_eq!(tower_open, 18, "18 of the table's 19 steps are this driver's");
        // The engine-side step is a boundary, not a gap: it must not be counted.
        assert!(lines
            .iter()
            .filter_map(|(_, state)| state.as_ref().err())
            .all(Refusal::is_engine_side));
    }

    /// The text driver's arm test, adapted to a driver whose dispatcher needs a
    /// `Tower`: the arm table itself is pure, so it can be asked without weights.
    ///
    /// Two-sided on purpose. A planned entry step with no arm is the text driver's
    /// "plan says it runs, run says no execute arm" defect; a *host* step with an
    /// arm is this driver's version of it - the walker used to dispatch V1..V6 and
    /// V9 to `run_step`, which had no arms for them, so `--run` died on v1_layout
    /// before the first entry call.
    #[test]
    fn every_planned_entry_step_has_an_execute_arm() {
        let lines = plan_steps(&pinned(), &batch());
        let mut missing: Vec<&str> = Vec::new();
        let mut stray: Vec<&str> = Vec::new();
        let mut planned = 0usize;
        for (step, state) in &lines {
            match (step.source, state.is_ok(), arm_of(step.id).is_some()) {
                (Source::Entry, true, false) => missing.push(step.id),
                (Source::Entry, true, true) => planned += 1,
                (Source::Entry, false, _) => {}
                (_, _, true) => stray.push(step.id),
                (_, _, false) => {}
            }
        }
        assert!(missing.is_empty(), "planned entry steps with no arm: {missing:?}");
        assert!(stray.is_empty(), "steps the walker never dispatches have arms: {stray:?}");
        assert_eq!(planned, 12, "twelve of the tower's steps call an entry");
        for step in STEPS {
            assert_eq!(
                arm_of(step.id).is_some(),
                step.source == Source::Entry,
                "{}: arm and source disagree",
                step.id
            );
        }
    }

    /// The activation slots each step reads and writes, for the scratch test below.
    ///
    /// This is the driver's internal data flow, stated where a reader can compare it
    /// to `Tower`'s methods: a step that reads a slot must find it written by an
    /// earlier step (or initialized by the harness). The block body is
    /// block-conditional - V10's first block reads the patch embedding's `x0` while
    /// later blocks read the previous block's `x`/`res0` - so the block index is an
    /// input here, not an afterthought.
    fn scratch_use(step: &str, block: usize) -> Option<(&'static [&'static str], &'static [&'static str])> {
        Some(match step {
            "v7_pad_to_patches" => (&[], &["patch.out"]),
            "v8_patch_embed" => (&["patch.out"], &["x0"]),
            "v10_norm1" if block == 0 => (&["x0"], &["y1"]),
            "v10_norm1" => (&["x", "res0"], &["y1", "res1"]),
            "v11_qkv_proj" => (&["y1"], &["q", "k", "v"]),
            "v12_split" => (&["q", "k", "v"], &[]),
            "v13_rope_apply" => (&["q", "k", "rope_cache"], &["q", "k"]),
            "v14_attention" => (&["q", "k", "v", "cu_seqlens"], &["attn"]),
            "v15_out_proj" => (&["attn"], &["proj"]),
            "v16_norm2_mlp" if block == 0 => (
                &["proj", "x0", "y2", "gate", "glu"],
                &["y2", "res0", "gate", "glu", "x"],
            ),
            "v16_norm2_mlp" => (
                &["proj", "res1", "y2", "gate", "glu"],
                &["y2", "res0", "gate", "glu", "x"],
            ),
            "v17_fc_norm" => (&["x", "res0"], &["vit_out", "res1"]),
            "v18_downsample" => (&["vit_out"], &["down.embeds"]),
            "v19_aligner" => (&["down.embeds"], &["al0", "al1"]),
            "v20_merge" => (&["merge.input_embeds"], &["merge.input_embeds"]),
            _ => return None,
        })
    }

    /// The `Buffer` fields of `struct Tower`, read from the source so a renamed
    /// field makes the scratch table below fail instead of silently drifting.
    fn tower_buffer_fields() -> Vec<&'static str> {
        let source = include_str!("vision.rs");
        let start = source.find("struct Tower {").expect("the Tower struct");
        let end = source[start..].find("\n}\n").map(|at| start + at).unwrap_or(source.len());
        source[start..end]
            .lines()
            .filter_map(|line| {
                let line = line.trim();
                if line.starts_with("//") {
                    return None;
                }
                let (name, rest) = line.split_once(':')?;
                if rest.trim_start().starts_with("Buffer") {
                    Some(name.trim())
                } else {
                    None
                }
            })
            .collect()
    }

    /// The text driver's scratch test: s8 read `q_a` while s6 had only written a
    /// tap, `--plan` said the step runs and the run said "missing intermediate".
    ///
    /// Here the scratch is the activation slots rather than a string-keyed map, and
    /// the walk is block-major, so this checks the real execution order. A read is
    /// satisfied by a slot written earlier, by a slot the same step writes first
    /// (V16 re-reads `y2`/`gate`/`glu` within its four calls), or by one of the
    /// harness-initialized slots listed in `seeded_scratch`.
    #[test]
    fn every_scratch_read_has_an_earlier_writer() {
        let geo = pinned();
        let fields = tower_buffer_fields();
        let external = ["patch.out", "down.embeds", "merge.input_embeds"];
        let seeded_scratch = ["cu_seqlens", "merge.input_embeds", "rope_cache"];
        let mut available: Vec<&str> = seeded_scratch.to_vec();
        let mut problems: Vec<String> = Vec::new();
        let mut names: Vec<&str> = Vec::new();
        for (step, block) in execution_order(&geo) {
            let Some((reads, writes)) = scratch_use(step.id, block) else { continue };
            for name in reads {
                names.push(name);
                if !available.contains(name) && !writes.contains(name) {
                    problems.push(format!(
                        "{} block {block} reads {name:?} but no earlier step writes it",
                        step.id
                    ));
                }
            }
            for name in writes {
                names.push(name);
                if !available.contains(name) {
                    available.push(name);
                }
            }
        }
        // Coverage: every entry step is in the table, and every name it uses is a
        // Tower buffer or one of the plan-owned slots.
        for step in STEPS.iter().filter(|s| s.source == Source::Entry) {
            assert!(scratch_use(step.id, 0).is_some(), "{} has no scratch row", step.id);
        }
        assert!(scratch_use("v12_split", 0).is_some(), "the view step is in the graph too");
        names.sort_unstable();
        names.dedup();
        for name in &names {
            assert!(
                fields.contains(name) || external.contains(name),
                "{name:?} is neither a Tower buffer field nor a plan-owned slot"
            );
        }
        for name in seeded_scratch {
            assert!(
                fields.contains(&name) || external.contains(&name),
                "{name:?} is not a buffer at all"
            );
        }
        assert!(problems.is_empty(), "scratch contract violations:\n  {}", problems.join("\n  "));
    }

    /// The tower's norm width used to have no exported variant, which is what stopped
    /// the tower. It is bound now, so this pins the two rows it resolves to - and keeps
    /// the text width as a control so a table that loses both cannot pass.
    #[test]
    fn the_towers_norm_width_is_bound() {
        let geo = pinned();
        assert!(
            norm_capability(geo.hidden, NORM_HAS_RESIDUAL).is_some(),
            "d=1024 residual must resolve to the 1024 residual row"
        );
        assert!(norm_capability(geo.hidden, 0).is_some(), "d=1024 plain must resolve");
        assert_eq!(norm_variant(geo.hidden, 0, 2, NORM_EPS), 11, "plain is the xdim-2 row");
        // The two rows are bound at different xdims, which is why `norm_call` asks
        // for its own flags' tuple: reusing the residual tuple for V17 (plain) is a
        // device-only miss that the plan would have promised as a run.
        assert_eq!(norm_capability(geo.hidden, NORM_HAS_RESIDUAL).map(|(_, x)| x), Some(3));
        assert_eq!(norm_capability(geo.hidden, 0).map(|(_, x)| x), Some(2));
        assert!(norm_variant(geo.hidden, 0, 3, NORM_EPS) < 0, "xdim 3 is not the plain row");
        assert!(norm_capability(5120, NORM_HAS_RESIDUAL).is_some(), "d=5120 residual");
    }

    #[test]
    fn the_plan_sizes_every_step_without_a_device() {
        let geo = pinned();
        let batch = batch();
        let rows = batch.patches();
        let down = batch.downsampled();
        let tokens = batch.token_type.len();
        for step in STEPS {
            let bytes = step_min_bytes_total(step, &geo, rows, down, tokens);
            assert!(bytes > 0, "{} has no min-bytes row", step.id);
        }
        // The aligner's first weight is the largest single buffer of the tower.
        let aligner = STEPS.iter().find(|s| s.id == "v19_aligner").expect("aligner step");
        let bytes = step_min_bytes_total(aligner, &geo, rows, down, tokens);
        assert!(bytes > 100 << 20, "aligner {bytes} bytes");
    }

    #[test]
    fn device_gate_refuses_without_the_cuda_ops_feature() {
        #[cfg(not(feature = "cuda-ops"))]
        {
            assert_eq!(crate::layer0::cuda_ops_active(), None);
            match device_gate() {
                DeviceGate::Refused(reason) => assert!(reason.contains("cuda-ops"), "unexpected: {reason}"),
                DeviceGate::Ready => panic!("this build has no device path"),
            }
        }
    }

    /// The tap encoder and the model crate's bf16 rounding must stay the same
    /// function, or every `v06_images` byte moves.
    #[test]
    fn the_two_bf16_encoders_agree() {
        for value in [0.0f32, 1.0, -1.0, 0.1, -0.003_921_568, 1e-30, 65_504.0] {
            assert_eq!(
                crate::tapio::f32_to_bf16(value),
                ds41f_model::vision_host::bf16_bits(value),
                "value {value}"
            );
        }
    }

    /// The purity gate, mirroring the text driver's: the `_ref` symbols are full
    /// host implementations of the very kernels the gate is meant to test.
    #[test]
    fn the_driver_never_links_a_host_oracle_entry() {
        let source = include_str!("vision.rs");
        let suffix = concat!("_", "ref");
        let call = concat!("_", "ref(");
        for entry in [
            "d41f_vision_rgb_pad_to_patches",
            "d41f_vision_batch_downsample",
            "d41f_vision_replace_input_embeds",
            "d41f_vision_apply_rotary_2d",
            "d41f_vision_swiglu",
            "d41f_vision_attn_varlen",
            "d41f_gemm_nt_bf16_bias",
            "d41f_gelu",
            "d41f_norm",
            "d41f_gemm_nt_bf16",
        ] {
            let oracle = format!("{entry}{suffix}");
            assert!(!source.contains(&oracle), "vision.rs must not reference the host oracle {oracle}");
        }
        for (index, line) in source.lines().enumerate() {
            assert!(
                !(line.contains("d41f_") && line.contains(call)),
                "vision.rs line {} calls an ABI host oracle",
                index + 1
            );
        }
        // The host-side pieces live in ds41f-model and are compared against, never
        // called: a per-pixel loop here would be the fallback the rule forbids.
        let pad = concat!("pad", "_canvas(");
        let normalise = concat!("normalized", "_bf16(");
        assert!(!source.contains(pad), "the driver must not pad on the host");
        assert!(!source.contains(normalise), "the driver must not normalise on the host");
    }
}
