//! P6.2 step 3a sub-step 3a-ii -- the ViT3D decoder's DEVICE ASSEMBLY.
//!
//! # What this is
//!
//! [`DeviceDecoder`] is the device twin of [`crate::vae::vit3d::video_vae_decode`]: the same
//! `[C, T, H, W]` latent in, the same `(frames, DecodedFrames)` out, assembled out of the
//! frozen device ops in the order the step 3a assembly contract gives. It builds on the 3a-i load-time tables
//! ([`crate::vae::weights_device::DeviceWeights`]): the folded weights are NOT re-derived
//! here, and neither are the F1/F2 folds.
//!
//! # The host / device boundary
//!
//! Everything indexed by a token ROW runs on the device. The things that are a TABLE or a
//! LAYOUT move run on the host and are uploaded once:
//!
//! * the entry transpose `[C,T,H,W] -> [T*H*W, C]` (host, then one upload of the f32 tokens
//!   followed by the device `cast_f32_bf16` boundary cast, mirroring the download's
//!   `cast_bf16_f32`);
//! * the `register_tokens` rows plus the explicit ZERO cls row
//!   ([`crate::vae::vit3d::video_vae_decode`]'s "explicit ZERO row", written into the tail of
//!   the device `hidden` buffer);
//! * the 3D RoPE `cos`/`sin` tables from [`crate::vae::vit3d::video_vae_rope`] (uploaded once,
//!   f32 cache as the device RoPE entry expects);
//! * the all-ones buffer that stands in for the affine-free qk norm
//!   ([`crate::vae::vit3d::QkNormAffine::None`]: `value*inv*1.0f32 == value*inv` bit for bit);
//! * the FMHA `cu_seqlens` / per-document length int32 tables for the single dense sequence;
//! * the export pixel-shuffle unpack, after the download
//!   ([`crate::vae::vit3d::unpack_video_patches_3d`]).
//!
//! # The per-block sequence, stage for stage against the host
//!
//! | host `video_vae_block` | device call |
//! | -- | -- |
//! | `rms_norm_last_dim(h, norm1, eps, AfterMean)` | `rms_norm_bf16(normed, hidden, norm1, seq, dim, eps, fp64_accum=true)` |
//! | `linear_rows(normed, W_qkv, b_qkv, 3*inner)` | `gemm_bf16` + `add_row_broadcast_bf16` on the F1-folded qkv |
//! | per-head `rms_norm_last_dim(q/k, None, eps)` | `per_head_norm_strided_bf16` on the q and k SECTIONS, weight = all-ones |
//! | `apply_video_vae_rope(q/k)` | `rope_strided_bf16` on the same two sections, one shared table |
//! | `video_vae_attention(q,k,v, scale=1/sqrt(dim_head))` | `attention_packed_bf16(mask=Dense, head_dim=dim_head, scale_q=1.0)` |
//! | `linear_rows(attn, W_to_out, b_to_out, dim)` then `h += projected*scale1[d]` | `gemm_bf16` + `add_row_broadcast_bf16` on the F2-folded `to_out` (weight rows AND bias), then plain `add_bf16(h, h, projected)` |
//! | `rms_norm_last_dim(h, norm2, ...)` | `rms_norm_bf16(norm2)` |
//! | `linear_rows(normed, W_w1, b_w1, 2*ff_inner)` | `gemm_bf16` + `add_row_broadcast_bf16` |
//! | `silu_f(gate) * up`, gate = FIRST half | `silu_and_mul_bf16` |
//! | `linear_rows(act, W_w2, b_w2, dim)` then `h += projected*scale2[d]` | `gemm_bf16` + `add_row_broadcast_bf16` on the F2-folded `ff.w2`, then plain `add_bf16` |
//!
//! Then `layer_norm_bf16` (the T1 op; `norm_out` carries weight AND bias) -> `gemm_bf16` +
//! `add_row_broadcast_bf16` on `proj_out` over the patch rows only -> `cast_bf16_f32`
//! download -> the host unpack.
//!
//! # The two contract corrections this file records
//!
//! 1. **The qk-norm and RoPE on the q/k sections cannot use the contiguous ops.** The fused
//!    qkv buffer is `[seq, 3*inner]` row-major, so the q section is at base 0 and the k
//!    section at base `inner`, both with `head_stride = dim_head` and
//!    `row_stride = 3*inner`; that is a STRIDED range, not a contiguous one
//!    ([`crate::dit::device_tables::packed_qkv_view`] pins it, and the DiT device forward hit
//!    exactly this as step 6j). The contract names `rms_norm_bf16` and `rope_bf16`;
//!    the operators that address these views are `per_head_norm_strided_bf16` and
//!    `rope_strided_bf16`. Using the contiguous names would silently normalize and rotate only
//!    the first `seq/3` packed rows.
//! 2. **`scale_q = 1.0` is load-bearing.** The closure's `scale_q` is a DIVISOR multiplier
//!    and plain attention is `1.0`; the closure divides by `sqrt(head_dim)` itself, which is
//!    exactly what the host applies inside `video_vae_attention`. Passing the softmax scale
//!    would scale twice. [`DEVICE_ATTENTION_SCALE_Q`] names the constant so the seam is
//!    visible at the call site.
//!
//! # Refusal, never truncation
//!
//! [`DecoderGeometry::new`] validates the whole geometry -- including the FMHA closure's
//! head-dimension coverage -- BEFORE any device touch, exactly as
//! `dit::forward_device::DeviceSession::open` does, so a geometry the closure cannot serve is
//! refused on a host with no GPU. With no CUDA backend at all, `Ops::open(0)` refuses by name
//! (the same `no CUDA backend` reason 3a-i's table reports), so the assembly is CALLABLE and
//! REFUSING on a CPU host rather than absent.

use std::collections::BTreeMap;

use mxh3_kernels::fmha::FmhaMask;
use mxh3_kernels::ops::{DeviceBuf, DeviceSlice, Ops};

use crate::dit::device_tables::{
    bytes_to_f32, closure_supports_head_dim, host_bf16_bytes, host_f32_bytes, host_i32_bytes,
    packed_qkv_view, PackedQkvSection,
};
// The physical-card ordinal carrier G1 introduced for the DiT session. The VAE session reuses
// it rather than defining a second one: "the card this decoder is on" must mean exactly one
// thing across the device path (P6.2 step 8 contract D-A).
use crate::dit::forward_device::DeviceOrdinal;
use crate::vae::item_plan::{self, ItemGrid};
use crate::vae::tensors::TensorBag;
use crate::vae::tiling::TilePlan;
use crate::vae::vit3d::{
    assemble_spatial_tiles, compose_temporal_chunks, transpose_latent_to_tokens,
    unpack_video_patches_3d, video_vae_rope, DecodedFrames, RopeOptions, TemporalChunkCfg,
    TemporalChunkPlan, TileDecodeOptions, ROPE_N_DIM,
};
use crate::vae::weights::VideoVaeDecoderCfg;
use crate::vae::weights_device::{DeviceBackend, DeviceBlockWeights, DeviceWeights};

/// The prefix every refusal from this module carries.
const REFUSAL_PREFIX: &str = "vit3d device decoder";

/// The FMHA closure's `scale_q` at the assembly site.
///
/// `scale_q` is the closure's DIVISOR multiplier, and plain (non-softmax-scaled) attention is
/// `1.0`: the closure applies `1/sqrt(head_dim)` itself, which is exactly what the host
/// `video_vae_attention` does. Passing the softmax scale would scale twice. See the module
/// doc and the assembly contract's seam S5.
pub const DEVICE_ATTENTION_SCALE_Q: f32 = 1.0;

/// Whether a planned buffer is a resident table or a per-call activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferClass {
    /// Built from the geometry, uploaded once at open.
    Table,
    /// Allocated for one `decode` call.
    Activation,
}

/// One planned device buffer: its key, its element count and its byte count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedBuffer {
    /// The buffer's name (also the key the assembly looks it up by).
    pub name: &'static str,
    /// Which accounting class it belongs to.
    pub class: BufferClass,
    /// Elements.
    pub elements: usize,
    /// Bytes.
    pub bytes: usize,
}

/// The pure, host-side buffer plan of the device decoder.
///
/// It mirrors [`crate::vae::weights_device::DecoderWeightPlan`]: the size arithmetic is
/// CPU-testable (no device needed), and the assembly allocates exactly these entries, so a
/// plan/assembly drift is a named refusal at allocation time rather than a silent
/// under-allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecoderBufferPlan {
    entries: Vec<PlannedBuffer>,
}

/// The validated decoder geometry: every derived size the assembly needs.
///
/// Built by [`DecoderGeometry::new`], which is pure and carries every named geometry refusal,
/// including the FMHA closure's head-dimension coverage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderGeometry {
    /// Latent temporal extent.
    pub latent_t: usize,
    /// Latent height.
    pub latent_h: usize,
    /// Latent width.
    pub latent_w: usize,
    /// `latent_t * latent_h * latent_w`.
    pub patches: usize,
    /// `patches + 1 + num_register_tokens` (the register tokens plus the cls row).
    pub seq: usize,
    /// Model width.
    pub dim: usize,
    /// Attention heads.
    pub heads: usize,
    /// Per-head dimension.
    pub dim_head: usize,
    /// `heads * dim_head`.
    pub inner: usize,
    /// Feed-forward inner width.
    pub ff_inner: usize,
    /// `out_channels * patch_t * patch * patch`.
    pub patch_dim: usize,
    /// Rotated head dimensions (`== rope_apply_dim`).
    pub rot_dim: usize,
    /// `1 + num_register_tokens`.
    pub num_suffix: usize,
    /// Latent channels.
    pub in_channels: usize,
}

impl DecoderGeometry {
    /// Validate `cfg` at a latent geometry and derive every size the assembly uses.
    ///
    /// Every refusal is named. The closure head-dimension check is FIRST-class here for the
    /// same reason `DeviceSession::open` has it: discovering an unsupported configuration
    /// from inside the first attention call would mean uploading the whole weight table
    /// first.
    pub fn new(
        cfg: &VideoVaeDecoderCfg,
        latent_t: usize,
        latent_h: usize,
        latent_w: usize,
    ) -> Result<DecoderGeometry, String> {
        let dim = cfg.block.dim;
        let heads = cfg.block.heads;
        let dim_head = cfg.block.dim_head;
        let ff_inner = cfg.block.ff_inner;
        if latent_t == 0 || latent_h == 0 || latent_w == 0 {
            return Err(format!(
                "{REFUSAL_PREFIX}: the latent geometry {latent_t}x{latent_h}x{latent_w} must be \
                 positive on every axis"
            ));
        }
        if cfg.in_channels == 0 || dim == 0 || heads == 0 || dim_head == 0 || ff_inner == 0 {
            return Err(format!(
                "{REFUSAL_PREFIX}: the decoder geometry is degenerate (in_channels {}, dim \
                 {dim}, heads {heads}, dim_head {dim_head}, ff_inner {ff_inner})",
                cfg.in_channels
            ));
        }
        if cfg.out_channels == 0 || cfg.patch == 0 || cfg.patch_t == 0 {
            return Err(format!(
                "{REFUSAL_PREFIX}: the export geometry is degenerate (out_channels {}, patch \
                 {}, patch_t {})",
                cfg.out_channels, cfg.patch, cfg.patch_t
            ));
        }
        if !closure_supports_head_dim(dim_head as i64) {
            return Err(format!(
                "{REFUSAL_PREFIX}: the device attention path is the vendored FMHA closure, whose \
                 kSM_100 cubin table covers head_dim {:?}; this decoder's block has dim_head={} \
                 (the reduced gate fixture's 8 cannot run it at all). Refused before the weight \
                 upload rather than from inside the first attention call.",
                crate::dit::device_tables::CLOSURE_HEAD_DIMS,
                dim_head
            ));
        }
        let rot_dim = cfg.rope_apply_dim;
        if rot_dim == 0 || !rot_dim.is_multiple_of(2 * ROPE_N_DIM) || rot_dim > dim_head {
            return Err(format!(
                "{REFUSAL_PREFIX}: rope_apply_dim {rot_dim} must be a positive multiple of {} \
                 and <= dim_head {dim_head} (the host apply_video_vae_rope and the device \
                 rope_strided_bf16 both require an even rotation width that fits the head)",
                2 * ROPE_N_DIM
            ));
        }
        let patches = latent_t * latent_h * latent_w;
        let num_suffix = 1 + cfg.num_register_tokens;
        let seq = patches + num_suffix;
        for (what, value) in [
            ("seq", seq),
            ("heads", heads),
            ("dim_head", dim_head),
            ("dim", dim),
        ] {
            if value > i32::MAX as usize {
                return Err(format!(
                    "{REFUSAL_PREFIX}: {what} {value} does not fit the FMHA/ops int32 shape \
                     arguments"
                ));
            }
        }
        Ok(DecoderGeometry {
            latent_t,
            latent_h,
            latent_w,
            patches,
            seq,
            dim,
            heads,
            dim_head,
            inner: heads * dim_head,
            ff_inner,
            patch_dim: cfg.out_channels * cfg.patch_t * cfg.patch * cfg.patch,
            rot_dim,
            num_suffix,
            in_channels: cfg.in_channels,
        })
    }

    /// The number of suffix rows the host writes into the tail of `hidden` (registers + cls).
    pub fn suffix_elements(&self) -> usize {
        self.num_suffix * self.dim
    }
}

impl DecoderBufferPlan {
    /// The exact buffer set for `geom`, in allocation order.
    pub fn for_geometry(geom: &DecoderGeometry) -> Result<DecoderBufferPlan, String> {
        let mut entries: Vec<PlannedBuffer> = Vec::with_capacity(16);
        let mut push = |name: &'static str, class: BufferClass, elements: usize, bytes: usize| {
            entries.push(PlannedBuffer {
                name,
                class,
                elements,
                bytes,
            });
        };
        let geom_err =
            || format!("{REFUSAL_PREFIX}: the buffer plan needs a non-degenerate geometry");
        let patches = geom.patches;
        let seq = geom.seq;
        let dim = geom.dim;
        let inner = geom.inner;
        let ff_inner = geom.ff_inner;
        let patch_dim = geom.patch_dim;
        let rot_dim = geom.rot_dim;
        let in_channels = geom.in_channels;
        if patches == 0 || seq == 0 || dim == 0 || inner == 0 || ff_inner == 0 || patch_dim == 0 {
            return Err(geom_err());
        }
        // Activations, per decode call.
        push(
            "latent_f32",
            BufferClass::Activation,
            patches * in_channels,
            patches * in_channels * 4,
        );
        push(
            "latent_bf16",
            BufferClass::Activation,
            patches * in_channels,
            patches * in_channels * 2,
        );
        push("hidden", BufferClass::Activation, seq * dim, seq * dim * 2);
        push("normed", BufferClass::Activation, seq * dim, seq * dim * 2);
        push(
            "qkv",
            BufferClass::Activation,
            seq * 3 * inner,
            seq * 3 * inner * 2,
        );
        push(
            "attn_o",
            BufferClass::Activation,
            seq * inner,
            seq * inner * 2,
        );
        push(
            "sublayer",
            BufferClass::Activation,
            seq * dim,
            seq * dim * 2,
        );
        push(
            "ff_fused",
            BufferClass::Activation,
            seq * 2 * ff_inner,
            seq * 2 * ff_inner * 2,
        );
        push(
            "ff_act",
            BufferClass::Activation,
            seq * ff_inner,
            seq * ff_inner * 2,
        );
        push(
            "proj_bf16",
            BufferClass::Activation,
            patches * patch_dim,
            patches * patch_dim * 2,
        );
        push(
            "proj_f32",
            BufferClass::Activation,
            patches * patch_dim,
            patches * patch_dim * 4,
        );
        // Resident tables, uploaded once at open.
        let rope = seq * rot_dim;
        push("rope_cos", BufferClass::Table, rope, rope * 4);
        push("rope_sin", BufferClass::Table, rope, rope * 4);
        push(
            "qk_norm_ones",
            BufferClass::Table,
            geom.dim_head,
            geom.dim_head * 2,
        );
        push("fmha_cum", BufferClass::Table, 2, 2 * 4);
        push("fmha_lens", BufferClass::Table, 1, 4);
        Ok(DecoderBufferPlan { entries })
    }

    /// The planned buffers, in allocation order.
    pub fn entries(&self) -> &[PlannedBuffer] {
        &self.entries
    }

    /// One planned buffer by name.
    pub fn get(&self, name: &str) -> Option<&PlannedBuffer> {
        self.entries.iter().find(|entry| entry.name == name)
    }

    /// Sum of every planned buffer's bytes.
    pub fn total_bytes(&self) -> usize {
        self.entries.iter().map(|entry| entry.bytes).sum()
    }

    /// Sum of the activation buffers' bytes.
    pub fn activation_bytes(&self) -> usize {
        self.entries
            .iter()
            .filter(|entry| entry.class == BufferClass::Activation)
            .map(|entry| entry.bytes)
            .sum()
    }

    /// Sum of the resident tables' bytes.
    pub fn table_bytes(&self) -> usize {
        self.entries
            .iter()
            .filter(|entry| entry.class == BufferClass::Table)
            .map(|entry| entry.bytes)
            .sum()
    }

    /// `name class elements bytes` per buffer, for a lease's reconciliation print.
    pub fn describe(&self) -> String {
        let mut out = format!(
            "Vit3dDeviceDecoderBuffers entries={} activation_bytes={} table_bytes={} \
             total_bytes={}\n",
            self.entries.len(),
            self.activation_bytes(),
            self.table_bytes(),
            self.total_bytes()
        );
        for entry in &self.entries {
            out.push_str(&format!(
                "  {} {:?} elements={} bytes={}\n",
                entry.name, entry.class, entry.elements, entry.bytes
            ));
        }
        out
    }
}

/// The resident device tables: the RoPE cache, the all-ones qk-norm weight and the FMHA
/// int32 length tables.
pub struct DecoderDeviceTables {
    /// RoPE cosine cache, `[seq, rot_dim]` f32 (the device RoPE entry takes an f32 cache).
    pub cos_f32: DeviceBuf,
    /// RoPE sine cache, `[seq, rot_dim]` f32.
    pub sin_f32: DeviceBuf,
    /// The affine-free qk norm's all-ones weight, `[dim_head]` bf16.
    pub qk_norm_ones_bf16: DeviceBuf,
    /// `cu_seqlens` for the single dense sequence, `[0, seq]` i32.
    pub fmha_cum_i32: DeviceBuf,
    /// Per-document length `[seq]` i32.
    pub fmha_lens_i32: DeviceBuf,
    /// Batch (one packed sequence).
    pub batch: i32,
    /// Longest document (`seq`).
    pub max_seq: i32,
    /// Rows (`seq`).
    pub sum_seq: i32,
}

impl DecoderDeviceTables {
    /// Build and upload the tables against any [`DeviceBackend`].
    ///
    /// The RoPE tables come from the EXISTING host [`video_vae_rope`], so the device and the
    /// host path cannot hold two different position tables. The all-ones qk-norm weight is
    /// the affine-free case ([`crate::vae::vit3d::QkNormAffine::None`]): `value * inv * 1.0`
    /// is `value * inv` bit for bit.
    pub fn build_with<B: DeviceBackend>(
        backend: &B,
        geom: &DecoderGeometry,
        cfg: &VideoVaeDecoderCfg,
    ) -> Result<DecoderDeviceTables, String> {
        let tables = video_vae_rope(
            geom.latent_t,
            geom.latent_h,
            geom.latent_w,
            geom.num_suffix,
            cfg.rope_apply_dim,
            cfg.rope_theta,
            RopeOptions::default(),
        )
        .map_err(|reason| format!("{REFUSAL_PREFIX}: video_vae_rope: {reason}"))?;
        if tables.seq != geom.seq || tables.rot_dim != geom.rot_dim {
            return Err(format!(
                "{REFUSAL_PREFIX}: the host RoPE tables are [{} rows, {}] but the geometry needs \
                 [{}, {}]",
                tables.seq, tables.rot_dim, geom.seq, geom.rot_dim
            ));
        }
        let cos_f32 = upload_f32(backend, &tables.cos, "rope_cos")?;
        let sin_f32 = upload_f32(backend, &tables.sin, "rope_sin")?;
        let qk_norm_ones_bf16 = upload_bf16(backend, &vec![1.0f32; geom.dim_head], "qk_norm_ones")?;
        let fmha_cum_i32 = upload_i32(backend, &[0, geom.seq as i32], "fmha_cum")?;
        let fmha_lens_i32 = upload_i32(backend, &[geom.seq as i32], "fmha_lens")?;
        Ok(DecoderDeviceTables {
            cos_f32,
            sin_f32,
            qk_norm_ones_bf16,
            fmha_cum_i32,
            fmha_lens_i32,
            batch: 1,
            max_seq: geom.seq as i32,
            sum_seq: geom.seq as i32,
        })
    }
}

/// One bf16 upload against any backend, naming the failing call and the tensor.
fn upload_bf16<B: DeviceBackend>(
    backend: &B,
    values: &[f32],
    name: &str,
) -> Result<DeviceBuf, String> {
    let bytes = host_bf16_bytes(values);
    let buffer = backend
        .alloc(bytes.len())
        .map_err(|reason| format!("{REFUSAL_PREFIX}: {name}: mxh3_ops_alloc: {reason}"))?;
    backend
        .upload(&buffer, &bytes)
        .map_err(|reason| format!("{REFUSAL_PREFIX}: {name}: mxh3_ops_upload: {reason}"))?;
    Ok(buffer)
}

/// One f32 upload against any backend.
fn upload_f32<B: DeviceBackend>(
    backend: &B,
    values: &[f32],
    name: &str,
) -> Result<DeviceBuf, String> {
    let bytes = host_f32_bytes(values);
    let buffer = backend
        .alloc(bytes.len())
        .map_err(|reason| format!("{REFUSAL_PREFIX}: {name}: mxh3_ops_alloc: {reason}"))?;
    backend
        .upload(&buffer, &bytes)
        .map_err(|reason| format!("{REFUSAL_PREFIX}: {name}: mxh3_ops_upload: {reason}"))?;
    Ok(buffer)
}

/// One i32 upload against any backend.
fn upload_i32<B: DeviceBackend>(
    backend: &B,
    values: &[i32],
    name: &str,
) -> Result<DeviceBuf, String> {
    let bytes = host_i32_bytes(values);
    let buffer = backend
        .alloc(bytes.len())
        .map_err(|reason| format!("{REFUSAL_PREFIX}: {name}: mxh3_ops_alloc: {reason}"))?;
    backend
        .upload(&buffer, &bytes)
        .map_err(|reason| format!("{REFUSAL_PREFIX}: {name}: mxh3_ops_upload: {reason}"))?;
    Ok(buffer)
}

/// The per-call activation buffers, allocated from a [`DecoderBufferPlan`].
///
/// Every field is `take`n out of the plan by name, so a plan that does not describe exactly
/// this buffer set is a named refusal rather than a half-allocated scratch.
struct DecoderScratch {
    latent_f32: DeviceBuf,
    latent_bf16: DeviceBuf,
    hidden: DeviceBuf,
    normed: DeviceBuf,
    qkv: DeviceBuf,
    attn_o: DeviceBuf,
    sublayer: DeviceBuf,
    ff_fused: DeviceBuf,
    ff_act: DeviceBuf,
    proj_bf16: DeviceBuf,
    proj_f32: DeviceBuf,
}

impl DecoderScratch {
    fn allocate(ops: &Ops, plan: &DecoderBufferPlan) -> Result<DecoderScratch, String> {
        let mut buffers: BTreeMap<&'static str, DeviceBuf> = BTreeMap::new();
        for entry in plan.entries() {
            if entry.class != BufferClass::Activation {
                continue;
            }
            let buffer = ops.alloc(entry.bytes).map_err(|reason| {
                format!(
                    "{REFUSAL_PREFIX}: {}: mxh3_ops_alloc({}): {reason}",
                    entry.name, entry.bytes
                )
            })?;
            buffers.insert(entry.name, buffer);
        }
        let mut take = |name: &'static str| -> Result<DeviceBuf, String> {
            buffers.remove(name).ok_or_else(|| {
                format!(
                    "{REFUSAL_PREFIX}: internal: the buffer plan has no activation named {name}"
                )
            })
        };
        let scratch = DecoderScratch {
            latent_f32: take("latent_f32")?,
            latent_bf16: take("latent_bf16")?,
            hidden: take("hidden")?,
            normed: take("normed")?,
            qkv: take("qkv")?,
            attn_o: take("attn_o")?,
            sublayer: take("sublayer")?,
            ff_fused: take("ff_fused")?,
            ff_act: take("ff_act")?,
            proj_bf16: take("proj_bf16")?,
            proj_f32: take("proj_f32")?,
        };
        if !buffers.is_empty() {
            return Err(format!(
                "{REFUSAL_PREFIX}: internal: {} planned activation(s) were not consumed: {:?}",
                buffers.len(),
                buffers.keys().collect::<Vec<_>>()
            ));
        }
        Ok(scratch)
    }
}

/// The register + explicit-ZERO-cls suffix rows, `[num_suffix, dim]`, as bf16 bytes.
///
/// This is the device counterpart of `video_vae_decode`'s
/// `hidden[patches*dim..(patches+num_register_tokens)*dim]` write plus the untouched zero cls
/// row: the registers are copied verbatim and the cls row is the explicit zero the host's
/// initialiser already produced.
fn suffix_rows_bf16(
    cfg: &VideoVaeDecoderCfg,
    geom: &DecoderGeometry,
    bag: &TensorBag,
) -> Result<Vec<u8>, String> {
    let registers = bag
        .get("register_tokens")
        .map_err(|reason| format!("{REFUSAL_PREFIX}: register_tokens: {reason}"))?;
    let want = cfg.num_register_tokens * geom.dim;
    if registers.data().len() != want {
        return Err(format!(
            "{REFUSAL_PREFIX}: register_tokens holds {} value(s), expected {want} \
             (num_register_tokens {} x dim {})",
            registers.data().len(),
            cfg.num_register_tokens,
            geom.dim
        ));
    }
    let mut rows = vec![0.0f32; geom.suffix_elements()];
    rows[..want].copy_from_slice(registers.data());
    Ok(host_bf16_bytes(&rows))
}

/// The device-resident ViT3D decoder session.
pub struct DeviceDecoder {
    ops: Ops,
    weights: DeviceWeights,
    tables: DecoderDeviceTables,
    cfg: VideoVaeDecoderCfg,
    geometry: DecoderGeometry,
    plan: DecoderBufferPlan,
    suffix_bf16: Vec<u8>,
    /// The physical-card ordinal this session is actually open on (P6.2 step 8 contract D-A).
    ordinal: DeviceOrdinal,
}

impl DeviceDecoder {
    /// Open the device on ordinal 0, upload the folded weight table and the host tables once.
    ///
    /// This IS [`DeviceDecoder::open_on`]`(0, ...)`: ordinal 0 is the historical default and
    /// every caller before P6.2 step 8 keeps it unchanged.
    pub fn open(
        cfg: &VideoVaeDecoderCfg,
        bag: &TensorBag,
        latent_t: usize,
        latent_h: usize,
        latent_w: usize,
    ) -> Result<DeviceDecoder, String> {
        DeviceDecoder::open_on(0, cfg, bag, latent_t, latent_h, latent_w)
    }

    /// Open the device on `device` (P6.2 step 8, the VAE half of contract G1).
    ///
    /// The DiT side got the same treatment in `dit::forward_device::DeviceSession::open_on`:
    /// [`DeviceDecoder::open`] is `open_on(0, ...)`, an unreachable ordinal is refused BY NAME
    /// (never silently replaced by 0), and the ordinal the session opened on is readable with
    /// [`DeviceDecoder::ordinal`] so the launcher's D-A print can report the real card.
    pub fn open_on(
        device: u32,
        cfg: &VideoVaeDecoderCfg,
        bag: &TensorBag,
        latent_t: usize,
        latent_h: usize,
        latent_w: usize,
    ) -> Result<DeviceDecoder, String> {
        DeviceDecoder::open_reported(
            device,
            Ops::device_count().ok(),
            cfg,
            bag,
            latent_t,
            latent_h,
            latent_w,
        )
    }

    /// `open_on` with the driver's device count supplied explicitly.
    ///
    /// `None` is the declarations-only backend, which cannot enumerate devices at all
    /// ([`Ops::device_count`] refuses by name there). The count is a parameter rather than a
    /// call inside the guard so the ordinal guard is reachable without a device: the sandbox
    /// host can then prove the refusal and the pass-through before any lease is spent.
    #[allow(clippy::too_many_arguments)]
    fn open_reported(
        device: u32,
        count: Option<i32>,
        cfg: &VideoVaeDecoderCfg,
        bag: &TensorBag,
        latent_t: usize,
        latent_h: usize,
        latent_w: usize,
    ) -> Result<DeviceDecoder, String> {
        // The GEOMETRY gate stays FIRST, exactly as it was: a head dimension the FMHA closure
        // cannot serve is refused before any device touch, and that ordering is pinned by
        // `geometry_refuses_a_head_dim_the_closure_cannot_serve_before_any_device_touch`.
        let geometry = DecoderGeometry::new(cfg, latent_t, latent_h, latent_w)?;
        // The ordinal is then checked against the driver's count and carried, never defaulted:
        // a decoder labelled "card 3" that is really on card 0 is the exact falsehood D-A
        // exists to prevent.
        let ordinal = DeviceOrdinal::resolve(device, count)
            .map_err(|reason| format!("{REFUSAL_PREFIX}: {reason}"))?;
        let ops = Ops::open(ordinal.get() as i32).map_err(|reason| {
            format!(
                "{REFUSAL_PREFIX}: mxh3_ops_open({}): {reason}",
                ordinal.get()
            )
        })?;
        let weights = DeviceWeights::upload(&ops, cfg, bag)?;
        let tables = DecoderDeviceTables::build_with(&ops, &geometry, cfg)?;
        let suffix_bf16 = suffix_rows_bf16(cfg, &geometry, bag)?;
        let plan = DecoderBufferPlan::for_geometry(&geometry)?;
        println!("DEVICE ordinal={}", ordinal.get());
        Ok(DeviceDecoder {
            ops,
            weights,
            tables,
            cfg: *cfg,
            geometry,
            plan,
            suffix_bf16,
            ordinal,
        })
    }

    /// The ordinal this decoder actually opened, for the launcher's per-rank D-A print.
    ///
    /// The value is the resolved ordinal the session opened with, never an inference from the
    /// call site: a rank can print this and the run can assert the set is distinct.
    pub fn ordinal(&self) -> u32 {
        self.ordinal.get()
    }

    /// The pre-device half of [`DeviceDecoder::open`], against any [`DeviceBackend`].
    ///
    /// It validates the geometry, uploads the folded weight table and the host tables, and
    /// drops them. On the NO-CUDA path it is how the assembly's named refusal is exercised
    /// without a device: `RefusalBackend` refuses at the FIRST allocation, naming the tensor
    /// and the failing call. It returns `Ok(())` only when every upload succeeded, so it is
    /// also the "does this bag/geometry upload at all" probe.
    pub fn preflight_with_backend<B: DeviceBackend>(
        backend: &B,
        cfg: &VideoVaeDecoderCfg,
        bag: &TensorBag,
        latent_t: usize,
        latent_h: usize,
        latent_w: usize,
    ) -> Result<(), String> {
        let geometry = DecoderGeometry::new(cfg, latent_t, latent_h, latent_w)?;
        let _weights = DeviceWeights::upload_with(backend, cfg, bag)?;
        let _tables = DecoderDeviceTables::build_with(backend, &geometry, cfg)?;
        let _suffix = suffix_rows_bf16(cfg, &geometry, bag)?;
        Ok(())
    }

    /// The validated geometry this session was opened at.
    pub fn geometry(&self) -> &DecoderGeometry {
        &self.geometry
    }

    /// The buffer plan this session will allocate per call.
    pub fn plan(&self) -> &DecoderBufferPlan {
        &self.plan
    }

    /// `geometry`, the weight table and the buffer plan, for a lease's reconciliation print.
    pub fn describe(&self) -> String {
        let geom = &self.geometry;
        let mut out = format!(
            "Vit3dDeviceDecoder latent={}x{}x{} patches={} seq={} dim={} heads={} dim_head={} \
             inner={} ff_inner={} patch_dim={} rot_dim={} num_suffix={}\n",
            geom.latent_t,
            geom.latent_h,
            geom.latent_w,
            geom.patches,
            geom.seq,
            geom.dim,
            geom.heads,
            geom.dim_head,
            geom.inner,
            geom.ff_inner,
            geom.patch_dim,
            geom.rot_dim,
            geom.num_suffix
        );
        out.push_str(&self.weights.describe());
        out.push_str(&self.plan.describe());
        out
    }

    /// Run the whole device decode. Same inputs and outputs as
    /// [`crate::vae::vit3d::video_vae_decode`].
    pub fn decode(&self, latent: &[f32]) -> Result<(Vec<f32>, DecodedFrames), String> {
        let geom = &self.geometry;
        let cfg = &self.cfg;
        if latent.len() != cfg.in_channels * geom.patches {
            return Err(format!(
                "{REFUSAL_PREFIX}: latent holds {} element(s), expected {} \
                 (in_channels {} x patches {})",
                latent.len(),
                cfg.in_channels * geom.patches,
                cfg.in_channels,
                geom.patches
            ));
        }
        let ops = &self.ops;
        let weights = &self.weights;
        let scratch = DecoderScratch::allocate(ops, &self.plan)?;
        let seq_i = geom.seq as i64;
        let dim_i = geom.dim as i64;
        let inner_i = geom.inner as i64;
        let dim_head_i = geom.dim_head as i64;
        let heads_i = geom.heads as i64;
        let ff_inner_i = geom.ff_inner as i64;
        let rot_dim_i = geom.rot_dim as i64;
        let patch_i = geom.patches as i64;
        let patch_dim_i = geom.patch_dim as i64;
        let in_channels_i = cfg.in_channels as i64;

        // Entry: the host transpose `[C,T,H,W] -> [T*H*W, C]`, uploaded as f32 and narrowed by
        // the device boundary cast (the mirror of the export's `cast_bf16_f32`).
        let tokens = transpose_latent_to_tokens(latent, cfg.in_channels, geom.patches);
        ops.upload(&scratch.latent_f32, &host_f32_bytes(&tokens))
            .map_err(|reason| format!("{REFUSAL_PREFIX}: latent upload: {reason}"))?;
        ops.cast_f32_bf16(
            &scratch.latent_bf16,
            &scratch.latent_f32,
            patch_i * in_channels_i,
        )
        .map_err(|reason| format!("{REFUSAL_PREFIX}: entry cast_f32_bf16: {reason}"))?;

        // `x_embedder` runs on the PATCH rows only; its output is the head of `hidden`.
        let patch_bytes = geom.patches * geom.dim * 2;
        let patch_rows = scratch
            .hidden
            .view(0, patch_bytes)
            .map_err(|reason| format!("{REFUSAL_PREFIX}: hidden patch view: {reason}"))?;
        ops.gemm_bf16(
            &scratch.latent_bf16,
            &weights.x_embedder_weight_bf16,
            &patch_rows,
            patch_i,
            in_channels_i,
            dim_i,
        )
        .map_err(|reason| format!("{REFUSAL_PREFIX}: x_embedder gemm_bf16: {reason}"))?;
        ops.add_row_broadcast_bf16(
            &patch_rows,
            &patch_rows,
            &weights.x_embedder_bias_bf16,
            patch_i,
            dim_i,
        )
        .map_err(|reason| {
            format!("{REFUSAL_PREFIX}: x_embedder add_row_broadcast_bf16: {reason}")
        })?;

        // `:297-311`: the register rows and the explicit ZERO cls row, written into the tail.
        let suffix_view = scratch
            .hidden
            .view(patch_bytes, scratch.hidden.bytes() - patch_bytes)
            .map_err(|reason| format!("{REFUSAL_PREFIX}: hidden suffix view: {reason}"))?;
        ops.upload(&suffix_view, &self.suffix_bf16)
            .map_err(|reason| format!("{REFUSAL_PREFIX}: suffix upload: {reason}"))?;

        // `:315-319`: the block stack. Each block is the whole host `video_vae_block`.
        for (index, block) in weights.blocks.iter().enumerate() {
            self.block(
                block, &scratch, index, seq_i, dim_i, inner_i, dim_head_i, heads_i, ff_inner_i,
                rot_dim_i,
            )?;
        }

        // `:321-338`: `norm_out` is a LAYER norm with weight AND bias; in place on `hidden`.
        ops.layer_norm_bf16(
            &scratch.hidden,
            &scratch.hidden,
            &weights.norm_out_weight_bf16,
            &weights.norm_out_bias_bf16,
            seq_i,
            dim_i,
            cfg.eps,
            true,
        )
        .map_err(|reason| format!("{REFUSAL_PREFIX}: norm_out layer_norm_bf16: {reason}"))?;

        // `:340-345`: `proj_out` on the patch rows only (the suffix rows are dropped).
        let patch_rows = scratch
            .hidden
            .view(0, patch_bytes)
            .map_err(|reason| format!("{REFUSAL_PREFIX}: normed patch view: {reason}"))?;
        ops.gemm_bf16(
            &patch_rows,
            &weights.proj_out_weight_bf16,
            &scratch.proj_bf16,
            patch_i,
            dim_i,
            patch_dim_i,
        )
        .map_err(|reason| format!("{REFUSAL_PREFIX}: proj_out gemm_bf16: {reason}"))?;
        ops.add_row_broadcast_bf16(
            &scratch.proj_bf16,
            &scratch.proj_bf16,
            &weights.proj_out_bias_bf16,
            patch_i,
            patch_dim_i,
        )
        .map_err(|reason| format!("{REFUSAL_PREFIX}: proj_out add_row_broadcast_bf16: {reason}"))?;

        // `:347-372`: widen and download, then the host pixel-shuffle unpack.
        let out_elems = geom.patches * geom.patch_dim;
        ops.cast_bf16_f32(&scratch.proj_f32, &scratch.proj_bf16, out_elems as i64)
            .map_err(|reason| format!("{REFUSAL_PREFIX}: export cast_bf16_f32: {reason}"))?;
        ops.sync()
            .map_err(|reason| format!("{REFUSAL_PREFIX}: sync before download: {reason}"))?;
        let mut bytes = vec![0u8; out_elems * 4];
        ops.download(&mut bytes, &scratch.proj_f32)
            .map_err(|reason| format!("{REFUSAL_PREFIX}: export download: {reason}"))?;
        let projected = bytes_to_f32(&bytes);
        unpack_video_patches_3d(&projected, cfg, geom.latent_t, geom.latent_h, geom.latent_w)
    }

    /// One `video_vae_block`, device-side. `seq_i`/`dim_i`/... are the geometry pre-widened to
    /// the int64 the ops take, so the call sites stay readable.
    #[allow(clippy::too_many_arguments)]
    fn block(
        &self,
        w: &DeviceBlockWeights,
        s: &DecoderScratch,
        index: usize,
        seq_i: i64,
        dim_i: i64,
        inner_i: i64,
        dim_head_i: i64,
        heads_i: i64,
        ff_inner_i: i64,
        rot_dim_i: i64,
    ) -> Result<(), String> {
        let ops = &self.ops;
        let what = format!("{REFUSAL_PREFIX}: block {index}");
        let eps = self.cfg.block.eps;
        // --- attention branch ---
        ops.rms_norm_bf16(
            &s.normed,
            &s.hidden,
            &w.norm1_weight_bf16,
            seq_i,
            dim_i,
            eps,
            true,
        )
        .map_err(|reason| format!("{what}: norm1 rms_norm_bf16: {reason}"))?;
        ops.gemm_bf16(
            &s.normed,
            &w.to_qkv_weight_bf16,
            &s.qkv,
            seq_i,
            dim_i,
            3 * inner_i,
        )
        .map_err(|reason| format!("{what}: to_qkv gemm_bf16: {reason}"))?;
        ops.add_row_broadcast_bf16(&s.qkv, &s.qkv, &w.to_qkv_bias_bf16, seq_i, 3 * inner_i)
            .map_err(|reason| format!("{what}: to_qkv add_row_broadcast_bf16: {reason}"))?;

        // The packed qkv row is `[q | k | v]` with `head_stride = dim_head` and
        // `row_stride = 3*inner`, so the two sections are STRIDED views: the addressing comes
        // from the one place that pins it (`packed_qkv_view`), never from a hand-computed
        // offset. The contract names the contiguous ops here; see the module doc.
        let q = packed_qkv_view(heads_i, dim_head_i, PackedQkvSection::Q)
            .map_err(|reason| format!("{what}: q packed_qkv_view: {reason}"))?;
        let k = packed_qkv_view(heads_i, dim_head_i, PackedQkvSection::K)
            .map_err(|reason| format!("{what}: k packed_qkv_view: {reason}"))?;
        let q_view: &dyn DeviceSlice = &s.qkv;
        let k_offset = k.base as usize * 2;
        let k_view = s
            .qkv
            .view(k_offset, s.qkv.bytes() - k_offset)
            .map_err(|reason| format!("{what}: k view: {reason}"))?;
        let k_view: &dyn DeviceSlice = &k_view;

        // qk-norm with the all-ones weight (`QkNormAffine::None`), in place on each section.
        ops.per_head_norm_strided_bf16(
            q_view,
            q_view,
            &self.tables.qk_norm_ones_bf16,
            seq_i,
            heads_i,
            dim_head_i,
            q.head_stride,
            q.row_stride,
            eps,
            true,
        )
        .map_err(|reason| format!("{what}: q per_head_norm_strided_bf16: {reason}"))?;
        ops.per_head_norm_strided_bf16(
            k_view,
            k_view,
            &self.tables.qk_norm_ones_bf16,
            seq_i,
            heads_i,
            dim_head_i,
            k.head_stride,
            k.row_stride,
            eps,
            true,
        )
        .map_err(|reason| format!("{what}: k per_head_norm_strided_bf16: {reason}"))?;

        // 3D RoPE on q and k only, one shared per-token table, in place.
        ops.rope_strided_bf16(
            q_view,
            q_view,
            &self.tables.cos_f32,
            &self.tables.sin_f32,
            seq_i,
            heads_i,
            dim_head_i,
            rot_dim_i,
            q.head_stride,
            q.row_stride,
        )
        .map_err(|reason| format!("{what}: q rope_strided_bf16: {reason}"))?;
        ops.rope_strided_bf16(
            k_view,
            k_view,
            &self.tables.cos_f32,
            &self.tables.sin_f32,
            seq_i,
            heads_i,
            dim_head_i,
            rot_dim_i,
            k.head_stride,
            k.row_stride,
        )
        .map_err(|reason| format!("{what}: k rope_strided_bf16: {reason}"))?;

        // Full, non-causal, single-sequence attention. `scale_q = 1.0` (see the constant).
        ops.attention_packed_bf16(
            &s.qkv,
            &s.attn_o,
            &self.tables.fmha_cum_i32,
            &self.tables.fmha_cum_i32,
            &self.tables.fmha_lens_i32,
            self.tables.batch,
            heads_i as i32,
            heads_i as i32,
            dim_head_i as i32,
            dim_head_i as i32,
            self.tables.max_seq,
            self.tables.max_seq,
            self.tables.sum_seq,
            self.tables.sum_seq,
            DEVICE_ATTENTION_SCALE_Q,
            FmhaMask::Dense,
        )
        .map_err(|reason| format!("{what}: attention_packed_bf16: {reason}"))?;

        // `to_out` on the F2-folded weight rows AND bias, then a plain residual add (the
        // scale is already in the weights -- there is no scale buffer to upload).
        ops.gemm_bf16(
            &s.attn_o,
            &w.to_out_weight_bf16,
            &s.sublayer,
            seq_i,
            inner_i,
            dim_i,
        )
        .map_err(|reason| format!("{what}: to_out gemm_bf16: {reason}"))?;
        ops.add_row_broadcast_bf16(&s.sublayer, &s.sublayer, &w.to_out_bias_bf16, seq_i, dim_i)
            .map_err(|reason| format!("{what}: to_out add_row_broadcast_bf16: {reason}"))?;
        ops.add_bf16(&s.hidden, &s.hidden, &s.sublayer, seq_i * dim_i)
            .map_err(|reason| format!("{what}: attention residual add_bf16: {reason}"))?;

        // --- feed-forward branch, gated SiLU with the gate FIRST ---
        ops.rms_norm_bf16(
            &s.normed,
            &s.hidden,
            &w.norm2_weight_bf16,
            seq_i,
            dim_i,
            eps,
            true,
        )
        .map_err(|reason| format!("{what}: norm2 rms_norm_bf16: {reason}"))?;
        ops.gemm_bf16(
            &s.normed,
            &w.ff_w1_weight_bf16,
            &s.ff_fused,
            seq_i,
            dim_i,
            2 * ff_inner_i,
        )
        .map_err(|reason| format!("{what}: ff.w1 gemm_bf16: {reason}"))?;
        ops.add_row_broadcast_bf16(
            &s.ff_fused,
            &s.ff_fused,
            &w.ff_w1_bias_bf16,
            seq_i,
            2 * ff_inner_i,
        )
        .map_err(|reason| format!("{what}: ff.w1 add_row_broadcast_bf16: {reason}"))?;
        ops.silu_and_mul_bf16(&s.ff_act, &s.ff_fused, seq_i, ff_inner_i)
            .map_err(|reason| format!("{what}: silu_and_mul_bf16: {reason}"))?;
        ops.gemm_bf16(
            &s.ff_act,
            &w.ff_w2_weight_bf16,
            &s.sublayer,
            seq_i,
            ff_inner_i,
            dim_i,
        )
        .map_err(|reason| format!("{what}: ff.w2 gemm_bf16: {reason}"))?;
        ops.add_row_broadcast_bf16(&s.sublayer, &s.sublayer, &w.ff_w2_bias_bf16, seq_i, dim_i)
            .map_err(|reason| format!("{what}: ff.w2 add_row_broadcast_bf16: {reason}"))?;
        ops.add_bf16(&s.hidden, &s.hidden, &s.sublayer, seq_i * dim_i)
            .map_err(|reason| format!("{what}: mlp residual add_bf16: {reason}"))?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// P6.2 step 4a sub-step 4a-ii-a: the single-rank DEVICE TILED driver.
//
// The step 4a tile-parallel contract makes this the no-transport half: enumerate the
// `(temporal chunk x spatial tile)` items, decode each with a device session, and
// assemble through the HOST's own shared helpers. The rank split (4a-ii-b) is a
// later sub-step and is deliberately absent here.
//
// The structural point is that NOTHING about the geometry or the blend is written
// twice: `item_plan` enumerates the grid, `compose_temporal_chunks` owns the
// temporal composition and `assemble_spatial_tiles` owns the window extraction and
// the seam blends. Only the decode seam is bound to the device.
// ---------------------------------------------------------------------------

/// The prefix every refusal from the single-rank tiled driver carries.
const TILED_REFUSAL_PREFIX: &str = "vit3d device tiled decode";

/// The distinct item latent geometries a grid asks the device for, in canonical
/// first-seen order.
///
/// A [`DeviceDecoder`] session is geometry-specific -- its RoPE tables, suffix rows
/// and activation plan are sized by `seq` -- so an item of a different latent shape
/// needs its own session. The shapes are read from the SAME `item_plan` windows the
/// shared assembly helper will use, so the sessions the driver opens are exactly
/// the shapes it is later asked to decode; a mismatch is a named error rather than
/// a silently wrong decode.
pub fn item_geometries(grid: &ItemGrid) -> Vec<(usize, usize, usize)> {
    let mut out: Vec<(usize, usize, usize)> = Vec::new();
    for item in &grid.items {
        let key = (item.t.len, item.h.len, item.w.len);
        if !out.contains(&key) {
            out.push(key);
        }
    }
    out
}

/// The single-rank DEVICE tiled decode: the device twin of
/// [`crate::vae::vit3d::video_vae_decode_tiled`].
///
/// The composition is the host's, stage for stage:
///
/// 1. [`item_plan::plan_items_with`] enumerates the `(chunk, tile)` grid under the
///    SHIPPED temporal configuration (the one the host uses);
/// 2. one [`DeviceDecoder`] is opened per distinct item geometry, AFTER
///    [`DecoderGeometry::new`] has validated it (so a head dimension the FMHA
///    closure cannot serve is refused before any weight upload);
/// 3. [`crate::vae::vit3d::compose_temporal_chunks`] owns the repeat-pad, the chunk
///    slicing, the `frame_pre_padding` walk and the cross-fade carry;
/// 4. [`crate::vae::vit3d::assemble_spatial_tiles`] owns the tile window
///    extraction and the `blend_along_w` / `blend_along_h` assembly, with the
///    decode seam bound to [`DeviceDecoder::decode`].
///
/// Refusal, never truncation: with no CUDA backend the first
/// [`DeviceDecoder::open`] refuses by name (the same `no CUDA backend` reason
/// 3a-ii reports), so on a CPU host this entry point is CALLABLE and REFUSING
/// rather than absent.
#[derive(Debug)]
pub struct DeviceTiledDecode {
    /// `[out_channels, total_frames, h, w]`, contiguous.
    pub frames: Vec<f32>,
    /// The assembled canvas shape.
    pub shape: DecodedFrames,
    /// The temporal chunk plan the composition ran under.
    pub temporal: TemporalChunkPlan,
    /// The H tile plan (same for every temporal chunk).
    pub plan_h: TilePlan,
    /// The W tile plan.
    pub plan_w: TilePlan,
    /// The grid's item count ([`item_plan::plan_items_with`]).
    pub items: usize,
    /// How many item decodes this run actually issued. It must equal `items`; the
    /// driver keeps the two separate so a dropped or doubled item is visible.
    pub decodes: usize,
    /// The distinct item latent geometries, in canonical first-seen order (one
    /// device session each).
    pub item_geometries: Vec<(usize, usize, usize)>,
}

/// One temporal chunk's spatial decode, through the device sessions.
#[allow(clippy::too_many_arguments)]
fn decode_chunk_via_device(
    sub: &[f32],
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
    cfg: &VideoVaeDecoderCfg,
    options: TileDecodeOptions,
    decoders: &BTreeMap<(usize, usize, usize), DeviceDecoder>,
    decodes: &mut usize,
) -> Result<crate::vae::vit3d::SpatialTileDecode, String> {
    assemble_spatial_tiles(
        sub,
        latent_t,
        latent_h,
        latent_w,
        cfg,
        options,
        |item, it, ih, iw| {
            let key = (it, ih, iw);
            let decoder = decoders.get(&key).ok_or_else(|| {
                format!(
                    "{TILED_REFUSAL_PREFIX}: no device session was opened for the item geometry \
                     {it}x{ih}x{iw}"
                )
            })?;
            *decodes += 1;
            decoder.decode(item)
        },
    )
}

/// Run the whole single-rank device tiled decode.
///
/// `bag` is the UNFOLDED weight bag, exactly as [`DeviceDecoder::open`] takes it:
/// the load-time folds are applied inside the device weight upload and are NOT
/// re-derived here. `options` carries the tile geometry and the host's documented
/// departures; they are passed straight to the shared helpers, so a mutated
/// departure behaves on the device exactly as it does on the host.
#[allow(clippy::too_many_arguments)]
pub fn device_vae_decode_tiled(
    cfg: &VideoVaeDecoderCfg,
    bag: &TensorBag,
    latent: &[f32],
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
    options: TileDecodeOptions,
) -> Result<DeviceTiledDecode, String> {
    let grid = item_plan::plan_items_with(
        latent_t,
        latent_h,
        latent_w,
        &TemporalChunkCfg::default(),
        options.geometry,
    )?;
    let geometries = item_geometries(&grid);

    // Validate and open one session per distinct item geometry, before any decode.
    let mut decoders: BTreeMap<(usize, usize, usize), DeviceDecoder> = BTreeMap::new();
    for key in &geometries {
        let decoder = DeviceDecoder::open(cfg, bag, key.0, key.1, key.2).map_err(|reason| {
            format!(
                "{TILED_REFUSAL_PREFIX}: item geometry {}x{}x{}: {reason}",
                key.0, key.1, key.2
            )
        })?;
        decoders.insert(*key, decoder);
    }

    let mut decodes = 0usize;
    let composed = compose_temporal_chunks(
        latent,
        latent_t,
        latent_h,
        latent_w,
        cfg,
        |sub, nt, h, w| {
            decode_chunk_via_device(sub, nt, h, w, cfg, options, &decoders, &mut decodes)
        },
    )?;

    Ok(DeviceTiledDecode {
        frames: composed.frames,
        shape: composed.shape,
        temporal: composed.temporal,
        plan_h: composed.plan_h,
        plan_w: composed.plan_w,
        items: grid.item_count(),
        decodes,
        item_geometries: geometries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vae::vit3d::{
        fold_channel_scale_into_rows, video_vae_decode, video_vae_decode_tiled,
        video_vae_decode_tiled_spatial, DecodeOptions, SpatialTileDecode, TileGeometry,
        TEMPORAL_VAE_RATIO_T,
    };
    use crate::vae::weights::{
        video_vae_decoder_bag_for, VideoVaeBlockCfg, VideoVaeDecoderCfg, VIDEO_VAE_DECODER,
    };
    use crate::vae::weights_device::{DecoderWeightPlan, RefusalBackend};

    /// The device fixture: the FMHA closure needs `head_dim = 64`, so the reduced gate fixture
    /// (`dim_head = 8`) cannot drive the device attention at all. This keeps the block small
    /// enough for a sandbox host reference while exercising the shipped `dim_head`/RoPE pair
    /// (`rope_apply_dim = 48 <= 64`).
    fn device_fixture(num_layers: usize) -> VideoVaeDecoderCfg {
        VideoVaeDecoderCfg {
            num_layers,
            in_channels: 4,
            out_channels: 3,
            patch: 2,
            patch_t: 1,
            num_register_tokens: 4,
            rope_apply_dim: 48,
            rope_theta: 100.0,
            eps: 1e-5,
            block: VideoVaeBlockCfg {
                dim: 128,
                heads: 2,
                dim_head: 64,
                ff_inner: 128,
                eps: 1e-5,
            },
        }
    }

    /// Arm C's single-tile geometry.
    const ARM_C_LATENT: (usize, usize, usize) = (4, 4, 4);
    /// Arm D's single-shipped-tile geometry (`2 x 2 x 3` latent = `32 x 48` px < 256, and
    /// `latent_t = 2` gives `num_chunks = 0`).
    const ARM_D_LATENT: (usize, usize, usize) = (2, 2, 3);

    /// `max_abs` and `max_abs / max|want|`, NaN reported as an infinite gap.
    fn gap(got: &[f32], want: &[f32]) -> (f64, f64) {
        assert_eq!(
            got.len(),
            want.len(),
            "the comparator needs equal lengths (device {} vs host {})",
            got.len(),
            want.len()
        );
        let denom = want.iter().fold(0.0f64, |m, v| m.max(v.abs() as f64));
        let mut max_abs = 0.0f64;
        for (g, w) in got.iter().zip(want.iter()) {
            let d = (*g as f64 - *w as f64).abs();
            max_abs = if d.is_nan() {
                f64::INFINITY
            } else {
                max_abs.max(d)
            };
        }
        (max_abs, max_abs / denom.max(f64::MIN_POSITIVE))
    }

    /// The host bag whose arithmetic is the device's FOLDED path, built with F2 ONLY.
    ///
    /// F1 must NOT be applied here: the host reads `attn.to_qkv.weight` through
    /// [`crate::vae::vit3d::split_qkv`]'s INTERLEAVED branch and has no switch to undo a
    /// section-order permutation, so feeding it the device plan's F1-folded qkv would scramble
    /// the attention and open a FIRST-ORDER gap (measured: `rel = 1.089`). F1 is bit-exact and
    /// contributes exactly zero to the band, so the arm A construction folds F2 only: the
    /// `to_out` / `ff.w2` weight rows AND biases through the EXISTING
    /// [`fold_channel_scale_into_rows`], and the two scale vectors forced to all-ones so the
    /// host's UNCONDITIONAL `h += projected * scale[d]` is a bit-exact no-op.
    fn folded_host_bag(bag: &TensorBag) -> TensorBag {
        let mut out = TensorBag::new();
        for name in bag.keys() {
            let tensor = bag.get(name).expect("bag key");
            let mut data = tensor.data().to_vec();
            let shape = tensor.shape().to_vec();
            if name.ends_with(".scale1") || name.ends_with(".scale2") {
                data.iter_mut().for_each(|value| *value = 1.0);
            } else if let Some((stem, scale_suffix)) = f2_target(name) {
                let block = name.trim_end_matches(stem);
                let scale = bag
                    .get(&format!("{block}{scale_suffix}"))
                    .expect("the block's scale vector")
                    .data()
                    .to_vec();
                let out_features = scale.len();
                let in_features = data.len() / out_features;
                data = fold_channel_scale_into_rows(&data, &scale, out_features, in_features)
                    .expect("the F2 fold takes the block's own shapes");
            }
            out.insert(name, &shape, data)
                .expect("the surgery only moves values");
        }
        out
    }

    /// The F2 fold's four target names: `(stem, scale suffix)`.
    fn f2_target(name: &str) -> Option<(&'static str, &'static str)> {
        [
            (".attn.to_out.weight", ".scale1"),
            (".attn.to_out.bias", ".scale1"),
            (".ff.w2.weight", ".scale2"),
            (".ff.w2.bias", ".scale2"),
        ]
        .into_iter()
        .find(|(stem, _)| name.ends_with(stem))
    }

    fn fixture_latent(
        cfg: &VideoVaeDecoderCfg,
        geom: (usize, usize, usize),
        stream: &str,
    ) -> Vec<f32> {
        crate::h3rand::h3_rand_f32(stream, cfg.in_channels * geom.0 * geom.1 * geom.2)
    }

    /// The closure coverage check is FIRST, before any device touch: the reduced gate fixture
    /// (`dim_head = 8`) must be refused on a host with no GPU, and the device fixture's 64
    /// must pass.
    #[test]
    fn geometry_refuses_a_head_dim_the_closure_cannot_serve_before_any_device_touch() {
        let reduced = VIDEO_VAE_DECODER;
        let err = DecoderGeometry::new(&reduced, 2, 2, 3).unwrap_err();
        println!("GEOMETRY REFUSAL (reduced dim_head 8): {err}");
        assert!(
            err.contains("vit3d device decoder") && err.contains("dim_head=8"),
            "the refusal must name the decoder and the offending head dimension, got: {err}"
        );
        let ok = DecoderGeometry::new(&device_fixture(2), 4, 4, 4).expect("head_dim 64 is covered");
        assert_eq!(ok.dim_head, 64);
        assert_eq!(ok.inner, 128);
        assert_eq!(ok.patches, 64);
        assert_eq!(ok.seq, 64 + 1 + 4);
        assert_eq!(ok.rot_dim, 48);
        println!(
            "GEOMETRY OK: dim_head={} seq={} rot_dim={} patch_dim={}",
            ok.dim_head, ok.seq, ok.rot_dim, ok.patch_dim
        );
    }

    /// Degenerate and RoPE-mismatched geometry is refused by name, never index-panicked.
    #[test]
    fn geometry_refuses_degenerate_and_rope_mismatched_geometry() {
        let cfg = device_fixture(2);
        for (t, h, w) in [(0usize, 2, 2), (2, 0, 2), (2, 2, 0)] {
            let err = DecoderGeometry::new(&cfg, t, h, w).unwrap_err();
            println!("GEOMETRY REFUSAL (latent {t}x{h}x{w}): {err}");
            assert!(err.contains("must be positive on every axis"), "{err}");
        }
        let mut bad_rope = cfg;
        bad_rope.rope_apply_dim = 6; // a multiple of 2*n_dim, but let us also test a bad one
        assert!(DecoderGeometry::new(&bad_rope, 2, 2, 3).is_ok());
        bad_rope.rope_apply_dim = 6 + 1;
        let err = DecoderGeometry::new(&bad_rope, 2, 2, 3).unwrap_err();
        println!("GEOMETRY REFUSAL (rope 7): {err}");
        assert!(err.contains("rope_apply_dim 7"), "{err}");
        let mut long_rope = cfg;
        long_rope.rope_apply_dim = 66;
        let err = DecoderGeometry::new(&long_rope, 2, 2, 3).unwrap_err();
        println!("GEOMETRY REFUSAL (rope 66 > dim_head): {err}");
        assert!(err.contains("rope_apply_dim 66"), "{err}");
        let mut zero_dim = cfg;
        zero_dim.block.dim = 0;
        assert!(DecoderGeometry::new(&zero_dim, 2, 2, 3).is_err());
    }

    /// The buffer plan is exact arithmetic, and the assembly allocates exactly it. Printing
    /// the plan is the "buffer plan you actually allocated" evidence for a lease log.
    #[test]
    fn buffer_plan_sizes_are_exact_for_the_device_fixture() {
        let cfg = device_fixture(2);
        let geom = DecoderGeometry::new(&cfg, ARM_C_LATENT.0, ARM_C_LATENT.1, ARM_C_LATENT.2)
            .expect("geometry");
        let plan = DecoderBufferPlan::for_geometry(&geom).expect("plan");
        println!("{}", plan.describe());
        let weight_bag = video_vae_decoder_bag_for(&cfg).expect("bag");
        let weight_plan = DecoderWeightPlan::build(&cfg, &weight_bag).expect("weight plan");
        println!(
            "PLAN weights: tensors={} resident_bytes={}",
            weight_plan.tensor_count(),
            weight_plan.resident_bytes()
        );
        let seq = geom.seq;
        let dim = geom.dim;
        let inner = geom.inner;
        let ff = geom.ff_inner;
        let patches = geom.patches;
        let patch_dim = geom.patch_dim;
        let in_channels = cfg.in_channels;
        assert_eq!(
            plan.get("latent_f32").unwrap().bytes,
            patches * in_channels * 4
        );
        assert_eq!(
            plan.get("latent_bf16").unwrap().bytes,
            patches * in_channels * 2
        );
        assert_eq!(plan.get("hidden").unwrap().bytes, seq * dim * 2);
        assert_eq!(plan.get("qkv").unwrap().bytes, seq * 3 * inner * 2);
        assert_eq!(plan.get("attn_o").unwrap().bytes, seq * inner * 2);
        assert_eq!(plan.get("ff_fused").unwrap().bytes, seq * 2 * ff * 2);
        assert_eq!(plan.get("ff_act").unwrap().bytes, seq * ff * 2);
        assert_eq!(
            plan.get("proj_bf16").unwrap().bytes,
            patches * patch_dim * 2
        );
        assert_eq!(plan.get("proj_f32").unwrap().bytes, patches * patch_dim * 4);
        assert_eq!(plan.get("rope_cos").unwrap().bytes, seq * geom.rot_dim * 4);
        assert_eq!(plan.get("qk_norm_ones").unwrap().bytes, geom.dim_head * 2);
        assert_eq!(
            plan.total_bytes(),
            plan.activation_bytes() + plan.table_bytes(),
            "the two accounting classes must partition the plan"
        );
        assert_eq!(
            plan.entries()
                .iter()
                .filter(|entry| entry.class == BufferClass::Activation)
                .count(),
            11,
            "eleven activation buffers, one per stage output"
        );
    }

    /// The suffix rows are the learned registers followed by the explicit ZERO cls row --
    /// exactly the host's `hidden` tail. The cls row must be zero, not a learned vector.
    #[test]
    fn suffix_rows_are_the_registers_then_an_explicit_zero_cls_row() {
        let cfg = device_fixture(2);
        let bag = video_vae_decoder_bag_for(&cfg).expect("bag");
        let geom = DecoderGeometry::new(&cfg, 2, 2, 3).expect("geometry");
        let bytes = suffix_rows_bf16(&cfg, &geom, &bag).expect("suffix");
        assert_eq!(bytes.len(), geom.suffix_elements() * 2);
        let registers = bag.get("register_tokens").unwrap().data();
        let expect_regs = host_bf16_bytes(registers);
        assert_eq!(
            &bytes[..expect_regs.len()],
            expect_regs.as_slice(),
            "the register rows must be the bag's own register_tokens, bit for bit"
        );
        assert!(
            bytes[expect_regs.len()..].iter().all(|byte| *byte == 0),
            "the cls row must be the explicit ZERO row"
        );
        println!(
            "SUFFIX OK: rows={} dim={} bytes={} registers_bytes={} cls_bytes={}",
            geom.num_suffix,
            geom.dim,
            bytes.len(),
            expect_regs.len(),
            bytes.len() - expect_regs.len()
        );
    }

    /// The no-CUDA refusal path: the assembly's preflight (weights + tables) must fail at the
    /// FIRST allocation, by name, without half-building. `RefusalBackend` is the 3a-i
    /// stand-in for the declarations-only `Ops`.
    #[test]
    fn refusal_backend_fails_the_device_decoder_preflight_at_the_first_alloc() {
        let cfg = device_fixture(2);
        let bag = video_vae_decoder_bag_for(&cfg).expect("bag");
        let backend = RefusalBackend::new(mxh3_kernels::ops::NO_BACKEND_REASON);
        let err = DeviceDecoder::preflight_with_backend(&backend, &cfg, &bag, 4, 4, 4).unwrap_err();
        println!("PREFLIGHT REFUSAL: {err}");
        assert!(
            err.contains(mxh3_kernels::ops::NO_BACKEND_REASON),
            "the refusal must carry the backend's named reason, got: {err}"
        );
        assert!(
            err.contains("x_embedder.weight") && err.contains("mxh3_ops_alloc"),
            "the first refusal must name the tensor and the failing call, got: {err}"
        );
        assert_eq!(
            backend.alloc_attempts(),
            1,
            "the preflight must give up at the FIRST allocation rather than half-build"
        );
        assert_eq!(backend.upload_attempts(), 0);
    }

    /// The environment's own no-CUDA path, reported rather than asserted: on a
    /// declarations-only build `Ops::open(0)` refuses by name, which is why the assembly is
    /// callable-but-refusing on a host with no device. On a GPU host the open succeeds and
    /// this arm only prints.
    #[test]
    fn the_assembly_reports_a_named_reason_when_there_is_no_cuda() {
        let cfg = device_fixture(2);
        let bag = video_vae_decoder_bag_for(&cfg).expect("bag");
        match DeviceDecoder::open(&cfg, &bag, 4, 4, 4) {
            Ok(decoder) => println!(
                "VIT3D DECODER BACKEND: cuda (open succeeded, so the no-CUDA arm does not apply \
                 on this host); plan={} weights={}",
                decoder.plan().total_bytes(),
                decoder.weights.resident_bytes()
            ),
            Err(reason) => {
                println!("VIT3D DECODER BACKEND: {reason}");
                assert!(
                    reason.contains("no CUDA backend"),
                    "the no-CUDA refusal must be named, got: {reason}"
                );
            }
        }
    }

    /// The existing entry point and the new one agree: `open` IS `open_on(0)`. The reduced gate
    /// fixture (`dim_head = 8`) is refused by the GEOMETRY gate before any device, so both calls
    /// reach the same refusal on every host, including one with real cards.
    #[test]
    fn decoder_open_agrees_with_open_on_zero() {
        let cfg = VIDEO_VAE_DECODER;
        let bag = video_vae_decoder_bag_for(&cfg).expect("bag");
        let via_open = DeviceDecoder::open(&cfg, &bag, 2, 2, 3)
            .err()
            .expect("the reduced geometry's dim_head 8 is refused");
        let via_open_on = DeviceDecoder::open_on(0, &cfg, &bag, 2, 2, 3)
            .err()
            .expect("the reduced geometry's dim_head 8 is refused");
        assert_eq!(via_open, via_open_on, "open must be open_on(0) exactly");
        assert!(
            via_open.contains("dim_head=8"),
            "the shared refusal is the geometry gate: {via_open}"
        );
    }

    /// The pass-through proof on a CUDA-free host: the ordinal the caller asked for reaches
    /// `Ops::open` BY NAME, so a request for card 3 can never be served silently by card 0. On a
    /// device host the same call opens the decoder and the ordinal is read back from it.
    #[test]
    fn decoder_open_on_passes_its_ordinal_to_the_device_open_and_never_zeroes_it() {
        let cfg = device_fixture(2);
        let bag = video_vae_decoder_bag_for(&cfg).expect("bag");
        match DeviceDecoder::open_reported(3, Some(8), &cfg, &bag, 4, 4, 4) {
            Ok(decoder) => {
                assert_eq!(decoder.ordinal(), 3, "live session read-back");
                println!(
                    "VIT3D DECODER ORDINAL: live session opened on ordinal {}",
                    decoder.ordinal()
                );
            }
            Err(reason) => {
                println!("VIT3D DECODER ORDINAL REFUSAL: {reason}");
                assert!(
                    reason.contains("mxh3_ops_open(3)"),
                    "the device open must name the requested ordinal 3: {reason}"
                );
                assert!(
                    !reason.contains("mxh3_ops_open(0)"),
                    "ordinal 3 must never be replaced by ordinal 0: {reason}"
                );
            }
        }
    }

    /// An unreachable ordinal is refused before the device is opened at all (the geometry gate
    /// passes, then the range guard fires), so the refusal carries no `mxh3_ops_open` message and
    /// the weight table is never touched.
    #[test]
    fn decoder_open_on_refuses_an_unreachable_ordinal_before_the_device_open() {
        let cfg = device_fixture(2);
        let bag = video_vae_decoder_bag_for(&cfg).expect("bag");
        let reason = DeviceDecoder::open_reported(8, Some(8), &cfg, &bag, 4, 4, 4)
            .err()
            .expect("ordinal 8 of 8 must be refused");
        println!("VIT3D DECODER ORDINAL RANGE REFUSAL: {reason}");
        assert!(
            reason.contains("ordinal 8"),
            "names the requested ordinal: {reason}"
        );
        assert!(
            reason.contains("0..8"),
            "names the reachable range: {reason}"
        );
        assert!(
            !reason.contains("mxh3_ops_open"),
            "the range guard must fire before Ops::open: {reason}"
        );
    }

    /// The packed-qkv addressing the qk-norm/RoPE views use must be the closure's own layout:
    /// q at base 0, k at base `inner`, `head_stride = dim_head`, `row_stride = 3*inner`, and
    /// the last addressed element must lie inside the section's view. This is the step-6j
    /// defect's shape, pinned as a pure assertion.
    #[test]
    fn packed_qkv_section_views_address_the_closure_layout() {
        let cfg = device_fixture(2);
        let geom = DecoderGeometry::new(&cfg, 4, 4, 4).expect("geometry");
        let heads = geom.heads as i64;
        let dim_head = geom.dim_head as i64;
        let inner = geom.inner as i64;
        let seq = geom.seq as i64;
        let q = packed_qkv_view(heads, dim_head, PackedQkvSection::Q).unwrap();
        let k = packed_qkv_view(heads, dim_head, PackedQkvSection::K).unwrap();
        assert_eq!((q.base, k.base), (0, inner));
        assert_eq!((q.head_stride, q.row_stride), (dim_head, 3 * inner));
        assert_eq!((k.head_stride, k.row_stride), (dim_head, 3 * inner));
        // The k view is the qkv buffer minus the first `inner` elements, so the LAST element
        // k addresses must be inside it -- the bound the strided kernel checks.
        let k_elements = seq * 3 * inner - inner;
        let last = k.base + (seq - 1) * k.row_stride + (heads - 1) * k.head_stride + dim_head - 1;
        println!(
            "QKV VIEWS: q_base={} k_base={} head_stride={} row_stride={} k_last_index={} \
             k_view_elements={}",
            q.base, k.base, q.head_stride, q.row_stride, last, k_elements
        );
        assert!(
            last < k_elements,
            "the k section's last addressed element ({last}) must lie inside its {k_elements}-element view"
        );
        assert!(
            q.base + (seq - 1) * q.row_stride + (heads - 1) * q.head_stride + dim_head - 1
                < seq * 3 * inner,
            "the q section must stay inside the whole packed buffer"
        );
    }

    /// Arm A's band on the DEVICE fixture, with the finding that makes arm C's assertion
    /// config-relative: the F2 fold's rounding band is ULP-SATURATED at about one f32 epsilon
    /// and does NOT grow with depth (the step 3a-i device-weights run measured
    /// 7.086e-8 / 1.073e-7 / 7.717e-8 / 1.347e-7 at 2/4/8/16 layers on the reduced fixture).
    /// The band is reported at 2 and 4 layers and the assertion encodes only "ulp scale, not a
    /// per-layer accumulation"; the growth law itself stays a printed measurement.
    #[test]
    fn arm_a_band_on_the_device_fixture_is_ulp_scale_and_does_not_grow_with_depth() {
        let geom = ARM_C_LATENT;
        let mut band_rel = Vec::new();
        for layers in [2usize, 4] {
            let cfg = device_fixture(layers);
            let bag = video_vae_decoder_bag_for(&cfg).expect("bag");
            let latent = fixture_latent(&cfg, geom, "videovae.dec.input");
            let (unfolded, _) = video_vae_decode(
                &latent,
                geom.0,
                geom.1,
                geom.2,
                &cfg,
                &bag,
                DecodeOptions::default(),
            )
            .expect("host unfolded decode");
            let folded = folded_host_bag(&bag);
            let (folded_frames, _) = video_vae_decode(
                &latent,
                geom.0,
                geom.1,
                geom.2,
                &cfg,
                &folded,
                DecodeOptions::default(),
            )
            .expect("host folded decode");
            let (max_abs, rel) = gap(&folded_frames, &unfolded);
            assert!(
                max_abs.is_finite() && rel.is_finite(),
                "layers={layers}: the F2 band must be finite"
            );
            assert!(
                max_abs > 0.0,
                "layers={layers}: F2 folds the weights, so the band cannot be exactly zero -- a \
                 zero means the fold never reached the weights and the measurement is vacuous"
            );
            assert!(
                rel < 1e-5,
                "layers={layers}: the F2 band rel={rel:e} is at the ulp scale (~1 f32 epsilon), \
                 far below a first-order fold error (~1); a value here means the bias or the \
                 scale was dropped"
            );
            println!(
                "ARM A on the device fixture: layers={layers} latent={}x{}x{} \
                 baseline_max_abs={:.6e} band_max_abs={max_abs:.6e} band_rel={rel:.6e}",
                geom.0,
                geom.1,
                geom.2,
                unfolded.iter().fold(0.0f32, |m, v| m.max(v.abs())),
            );
            band_rel.push((layers, rel));
        }
        let (two, four) = (band_rel[0].1, band_rel[1].1);
        println!(
            "ARM A device-fixture growth: 2->4 layers band_rel {two:.6e} -> {four:.6e} \
             ratio={:.4} layers_ratio=2.0000",
            four / two
        );
        assert!(
            four < two * 4.0,
            "the band must not grow like a per-layer accumulation: 2->4 layers gave a {:.3}x \
             ratio for a 2x layer count, which contradicts the ulp-saturation finding",
            four / two
        );
    }

    /// The fixture must be one the device path can actually serve, or every machine arm below
    /// would be refused before it ran.
    #[test]
    fn device_fixture_is_a_geometry_the_device_attention_can_serve() {
        let cfg = device_fixture(2);
        assert!(
            closure_supports_head_dim(cfg.block.dim_head as i64),
            "the fixture's dim_head must be in the closure's cubin table"
        );
        let geom = DecoderGeometry::new(&cfg, ARM_C_LATENT.0, ARM_C_LATENT.1, ARM_C_LATENT.2)
            .expect("geometry");
        assert_eq!(geom.dim_head, 64);
        assert!(geom.rot_dim <= geom.dim_head);
        assert_eq!(geom.num_suffix, 1 + cfg.num_register_tokens);
        println!(
            "FIXTURE OK: heads={} dim_head={} rot_dim={} seq={}",
            geom.heads, geom.dim_head, geom.rot_dim, geom.seq
        );
    }

    /// The provisional relative bound for the whole-assembly device arms. It is NOT a decided
    /// bound: it exists only to catch a GROSS error (a skipped stage, a wrong view, a second
    /// scale) while the assembly is brought up, exactly as `dit/device_ops_gate.rs`'s
    /// `PROVISIONAL_REL_BOUND` does. The real bound must be set from the numbers the machine
    /// arms print on the first lease and recorded in the assembly contract, and this constant
    /// must then be replaced -- never quietly widened.
    const PROVISIONAL_DEVICE_REL_BOUND: f64 = 1e-2;

    /// ARM C (machine, single tile): the device decoder against the host `video_vae_decode` on
    /// the SAME weights and the SAME input, with the host reference built by the arm A
    /// construction -- F2 folded into `to_out`/`ff.w2` weight rows AND biases through the
    /// existing fold, and all-ones scales so the host's unconditional `h += projected *
    /// scale[d]` is a bit-exact no-op. F1 is deliberately NOT applied to the host bag: the
    /// host reads the interleaved qkv layout and cannot undo the section permutation (doing it
    /// anyway measured `rel = 1.089`). The F2 band is measured on this same fixture in the same
    /// run (`arm_a_band_...`), so `rel` is judged against a same-fixture denominator rather
    /// than an absolute constant.
    ///
    /// CODE ONLY: no device number exists on the authoring host (no GPU). Invocation:
    /// `IG_NO_CUDA=1 cargo test -p mxh3-engine --lib --features cuda-exec -- --ignored \
    ///  arm_c_device_decode_matches_the_host_folded_reference --nocapture` (with `IG_NO_CUDA`
    /// unset on the machine, and a lease).
    #[test]
    #[ignore = "machine arm: needs the B200 lease and the linked CUDA build"]
    fn arm_c_device_decode_matches_the_host_folded_reference_on_one_tile() {
        let layers = 2usize;
        let cfg = device_fixture(layers);
        let geom = ARM_C_LATENT;
        let bag = video_vae_decoder_bag_for(&cfg).expect("bag");
        let latent = fixture_latent(&cfg, geom, "videovae.dec.input");

        let (host_unfolded, _) = video_vae_decode(
            &latent,
            geom.0,
            geom.1,
            geom.2,
            &cfg,
            &bag,
            DecodeOptions::default(),
        )
        .expect("host unfolded decode");
        let folded = folded_host_bag(&bag);
        let (host_folded, host_shape) = video_vae_decode(
            &latent,
            geom.0,
            geom.1,
            geom.2,
            &cfg,
            &folded,
            DecodeOptions::default(),
        )
        .expect("host folded decode");
        // Arm A's same-fixture denominator: the F2 fold's own rounding band.
        let (band_abs, band_rel) = gap(&host_folded, &host_unfolded);

        let decoder = DeviceDecoder::open(&cfg, &bag, geom.0, geom.1, geom.2)
            .expect("device decoder open (needs a GPU)");
        println!("{}", decoder.describe());
        let (device, device_shape) = decoder.decode(&latent).expect("device decode");
        assert_eq!(device_shape, host_shape, "the frame shape must agree");
        let (max_abs, rel) = gap(&device, &host_folded);
        let ratio_to_band = rel / band_rel.max(f64::MIN_POSITIVE);
        println!(
            "ARM C vit3d_device_vs_host_folded: shape={}x{}x{}x{} seq={} layers={layers} \
             host_max_abs={:.6e} band_max_abs={band_abs:.6e} band_rel={band_rel:.6e} \
             device_max_abs={max_abs:.6e} device_rel={rel:.6e} rel_over_band={ratio_to_band:.4} \
             bound={PROVISIONAL_DEVICE_REL_BOUND:.0e} {}",
            host_shape.channels,
            host_shape.t,
            host_shape.h,
            host_shape.w,
            decoder.geometry().seq,
            host_folded.iter().fold(0.0f32, |m, v| m.max(v.abs())),
            if rel <= PROVISIONAL_DEVICE_REL_BOUND {
                "pass"
            } else {
                "FAIL"
            }
        );
        // The finding this assertion is built on: the F2 band is ulp-saturated (~1 f32
        // epsilon) and does NOT scale with depth, so the device-vs-folded gap is judged
        // against a fixed ulp-scale reference, never against `layers * band`.
        assert!(
            band_rel > 0.0 && band_rel < 1e-5,
            "arm A's same-fixture F2 band rel={band_rel:e} is not at the ulp scale; the \
             denominator this arm divides by is not the one the finding measured"
        );
        assert!(
            rel <= PROVISIONAL_DEVICE_REL_BOUND,
            "the device assembly diverged from the host folded reference: max_abs={max_abs:e} \
             rel={rel:e} (band_rel={band_rel:e}, ratio_to_band={ratio_to_band:.4}). PROVISIONAL \
             bound {PROVISIONAL_DEVICE_REL_BOUND:e} catches a gross error only; record the real \
             bound from this run before tightening."
        );
    }

    /// ARM D (machine): the SHIPPED single-tile invariant, on the device's arithmetic
    /// reference. The host already pins `video_vae_decode_tiled` (SHIPPED geometry, one tile)
    /// == `video_vae_decode` BIT FOR BIT (`vit3d_tiled_vs_untiled`'s host arm). This arm
    /// carries that invariant onto the folded bag the device uses and then requires the device
    /// untiled decode to agree with the host's TILED single-tile decode within arm C's
    /// provisional bound. REPORTED HONESTLY: the strict form "device tiled == device untiled"
    /// needs step 4a's device tiled driver, which does not exist yet; building a one-tile
    /// driver now would make the assertion a tautology (the one-tile window IS the whole
    /// latent), and this lane does not ship vacuous gates.
    ///
    /// CODE ONLY: no device number exists on the authoring host. Invocation:
    /// `IG_NO_CUDA=1 cargo test -p mxh3-engine --lib --features cuda-exec -- --ignored \
    ///  arm_d_shipped_single_tile_invariant --nocapture` (with `IG_NO_CUDA` unset on the
    /// machine, and a lease).
    #[test]
    #[ignore = "machine arm: needs the B200 lease and the linked CUDA build"]
    fn arm_d_shipped_single_tile_invariant_on_the_device_arithmetic_reference() {
        let layers = 2usize;
        let cfg = device_fixture(layers);
        let geom = ARM_D_LATENT;
        let bag = video_vae_decoder_bag_for(&cfg).expect("bag");
        let latent = fixture_latent(&cfg, geom, "videovae.tile.small");
        let folded = folded_host_bag(&bag);

        // The host invariant, on the folded bag: one SHIPPED tile must be bit-exact.
        let (host_untiled, untiled_shape) = video_vae_decode(
            &latent,
            geom.0,
            geom.1,
            geom.2,
            &cfg,
            &folded,
            DecodeOptions::default(),
        )
        .expect("host untiled folded decode");
        let tiled = crate::vae::vit3d::video_vae_decode_tiled(
            &latent,
            geom.0,
            geom.1,
            geom.2,
            &cfg,
            &folded,
            crate::vae::vit3d::TileDecodeOptions {
                geometry: crate::vae::vit3d::TileGeometry::SHIPPED,
                ..Default::default()
            },
        )
        .expect("host tiled folded decode");
        assert_eq!(tiled.shape, untiled_shape, "shape must agree");
        assert_eq!(
            tiled.frames, host_untiled,
            "the host single-tile invariant must hold on the FOLDED bag too (one SHIPPED tile \
             is the untiled decode, bit for bit)"
        );

        let decoder = DeviceDecoder::open(&cfg, &bag, geom.0, geom.1, geom.2)
            .expect("device decoder open (needs a GPU)");
        let (device, device_shape) = decoder.decode(&latent).expect("device decode");
        assert_eq!(device_shape, untiled_shape);
        let (max_abs, rel) = gap(&device, &tiled.frames);
        println!(
            "ARM D vit3d_single_tile_invariant: latent={}x{}x{} seq={} single_tile={} \
             device_max_abs={max_abs:.6e} device_rel={rel:.6e} bound={:.0e} {}",
            geom.0,
            geom.1,
            geom.2,
            decoder.geometry().seq,
            tiled.plan_h.tile_count() == 1 && tiled.plan_w.tile_count() == 1,
            PROVISIONAL_DEVICE_REL_BOUND,
            if rel <= PROVISIONAL_DEVICE_REL_BOUND {
                "pass"
            } else {
                "FAIL"
            }
        );
        assert!(
            tiled.plan_h.tile_count() == 1 && tiled.plan_w.tile_count() == 1,
            "the geometry must be a single SHIPPED tile, or this arm is not the single-tile \
             invariant at all"
        );
        assert!(
            rel <= PROVISIONAL_DEVICE_REL_BOUND,
            "the device single-tile decode diverged from the host single-tile tiled decode: \
             max_abs={max_abs:e} rel={rel:e} (PROVISIONAL bound {PROVISIONAL_DEVICE_REL_BOUND:e})"
        );
    }

    // -----------------------------------------------------------------------
    // P6.2 step 4a sub-step 4a-ii-a: the single-rank DEVICE TILED driver.
    // -----------------------------------------------------------------------

    /// D2's latent geometry: the contract's own GATE tile-e2e canvas (the same
    /// `TILE_E2E_GEOM` the host tiled goldens use, `vae/vit3d.rs`), which under
    /// `TileGeometry::GATE` is 2 temporal chunks x 2 x 2 spatial tiles = 8 items.
    const ARM_D2_LATENT: (usize, usize, usize) = (12, 6, 7);

    /// The device's own arithmetic band measured on the R1 machine run (job
    /// `20260927-213605-2996`): `band_tiled + band_untiled` in absolute frame units, on
    /// the PREVIOUS (uniform-random) D2 latent. This is a recorded OBSERVATION, not a
    /// bound, and it is the reference the strengthened fixture must dominate.
    const D2_R1_MACHINE_BAND_MAX_ABS: f64 = 4.3052732944488525e-2;

    /// The same R1 run's `max |host_untiled|` on the previous fixture. The host is
    /// deterministic, so this is reproducible in the sandbox and lets the recorded
    /// absolute band be turned into the relative band the device arithmetic actually has.
    const D2_R1_FIXTURE_MAX_UNTILED: f64 = 2.3387930393218994e0;

    /// D2's decoder fixture: [`device_fixture`] with the SHIPPED temporal patch
    /// (`patch_t = 4`).
    ///
    /// The device fixture's own `patch_t = 1` makes the temporal composition's
    /// `j == 1` carry piece UNREACHABLE: `chunk_dec = tokens_chunk_size *
    /// TEMPORAL_VAE_RATIO_T = 20` against `dec_frames = nt * patch_t = 7`, so the
    /// `f0 >= dec_frames` break fires before the carry is ever built and the
    /// cross-fade never runs. With `patch_t = 4` the same 12-frame latent produces
    /// the contract's 39-frame canvas and both `j` branches run, so D2's reference
    /// spans the temporal dimension it is supposed to span.
    fn d2_device_fixture(num_layers: usize) -> VideoVaeDecoderCfg {
        VideoVaeDecoderCfg {
            patch_t: 4,
            ..device_fixture(num_layers)
        }
    }

    /// D2's tile-contrast latent: a full-amplitude spatial STEP placed exactly on the GATE
    /// grid's first W seam.
    ///
    /// The previous uniform-random latent gave a tiling effect of only
    /// `4.2539916187524796e-1` absolute while the device's own arithmetic band was
    /// `4.3052732944488525e-2` (R1 job `20260927-213605-2996`) -- a ratio of 9.9, below this
    /// arm's 16x domination guard, so the arm correctly REFUSED rather than passing
    /// vacuously. The random field's maximum canvas magnitude (2.339) also inflates the
    /// band. A step on the seam is the strongest tile contrast the GATE grid admits: the
    /// tiled composition's overlap blend straddles an order-one discontinuity that the
    /// untiled decode does not, so the host reference rises to `1.7882419228553772e0` while
    /// the canvas maximum FALLS to 1.461, and the band can only shrink with it.
    ///
    /// The seam is derived from the geometry, not hard-coded: `(tile_size -
    /// tile_overlap_min) / vae_ratio` is the latent stride at which the second W tile starts.
    fn d2_tile_contrast_latent(cfg: &VideoVaeDecoderCfg, geom: (usize, usize, usize)) -> Vec<f32> {
        let (lt, lh, lw) = geom;
        let plane = lh * lw;
        let stride = ((TileGeometry::GATE.tile_size - TileGeometry::GATE.tile_overlap_min)
            / TileGeometry::GATE.vae_ratio)
            .max(1) as usize;
        let seam = stride.min(lw.saturating_sub(1));
        let mut latent = vec![0.0f32; cfg.in_channels * lt * lh * lw];
        for c in 0..cfg.in_channels {
            for t in 0..lt {
                for h in 0..lh {
                    for w in 0..lw {
                        let index = (c * lt + t) * plane + h * lw + w;
                        latent[index] = if w < seam { 1.0 } else { -1.0 };
                    }
                }
            }
        }
        latent
    }

    /// The frame alignment between `video_vae_decode_tiled`'s canvas and the untiled
    /// `video_vae_decode`.
    ///
    /// This mirrors `compose_temporal_chunks`'s `pieces` walk: each chunk's `j == 0`
    /// piece is pushed in chunk order, an intermediate `j == 1` piece becomes the
    /// carry that the NEXT chunk's `j == 0` piece cross-fades against (so it
    /// contributes no canvas frames of its own, only a weighted average at the same
    /// positions), and the FINAL `j == 1` piece is pushed when the loop ends. Chunk
    /// decode frame `k` is untiled frame `starts[i] * patch_t + k`, which is exact
    /// only because the plane is not padded -- the helper refuses a padded plan
    /// rather than silently clamping.
    fn tiled_frame_alignment(
        cfg: &VideoVaeDecoderCfg,
        plan: &TemporalChunkPlan,
        latent_t: usize,
    ) -> Result<Vec<usize>, String> {
        if plan.pad_tokens != 0 {
            return Err(format!(
                "alignment helper needs a pad-free plan, got pad_tokens={}",
                plan.pad_tokens
            ));
        }
        if plan.latent_t != latent_t as i64 {
            return Err(format!(
                "alignment helper got latent_t={latent_t} but the plan was built at {}",
                plan.latent_t
            ));
        }
        let chunk_dec = plan.tokens_chunk_size * TEMPORAL_VAE_RATIO_T;
        let pre_pad = plan.frame_pre_padding;
        let mut out = Vec::new();
        let mut carry: Option<Vec<usize>> = None;
        for i in 0..plan.num_chunks.max(0) as usize {
            let dec_frames = plan.lengths[i] * cfg.patch_t as i64;
            for j in 0..(if plan.token_drop > 0 { 2 } else { 1 }) {
                let f0 = j * chunk_dec;
                if f0 >= dec_frames {
                    break;
                }
                let f1 = (f0 + chunk_dec).min(dec_frames);
                let keep0 = f0 + pre_pad;
                if keep0 >= f1 {
                    continue;
                }
                let frames: Vec<usize> = (keep0..f1)
                    .map(|e| plan.starts[i] as usize * cfg.patch_t + e as usize)
                    .collect();
                if j == 0 {
                    // The carry is consumed by this piece's cross-fade; the blend
                    // happens at the SAME canvas positions, so it adds no frames.
                    let _ = carry.take();
                    out.extend(frames);
                } else {
                    carry = Some(frames);
                }
            }
        }
        if let Some(last) = carry {
            out.extend(last);
        }
        Ok(out)
    }

    /// The max-abs difference between a tiled canvas and an untiled one over the
    /// tiled canvas' own frame list, aligned by `mapping`; the second value is the
    /// same relative form [`gap`] reports, with the untiled canvas' max magnitude as
    /// the denominator.
    #[allow(clippy::too_many_arguments)]
    fn aligned_gap(
        tiled: &[f32],
        untiled: &[f32],
        mapping: &[usize],
        channels: usize,
        tiled_frames: usize,
        untiled_frames: usize,
        plane: usize,
    ) -> (f64, f64) {
        let mut max_abs = 0.0f64;
        for c in 0..channels {
            for (f, &m) in mapping.iter().enumerate() {
                let a_base = (c * tiled_frames + f) * plane;
                let b_base = (c * untiled_frames + m) * plane;
                for e in 0..plane {
                    let d = (tiled[a_base + e] as f64 - untiled[b_base + e] as f64).abs();
                    max_abs = if d.is_nan() {
                        f64::INFINITY
                    } else {
                        max_abs.max(d)
                    };
                }
            }
        }
        let denom = untiled.iter().fold(0.0f64, |m, v| m.max(v.abs() as f64));
        (max_abs, max_abs / denom.max(f64::MIN_POSITIVE))
    }

    /// 4a-ii-a, pure host: the shared assembly routes EVERY tile through the decode
    /// seam, and a perturbed seam moves the canvas. This is the seam's own
    /// load-bearing evidence, separate from the whole-canvas fingerprints (which pin
    /// the host's bytes across the extraction).
    #[test]
    fn assemble_spatial_tiles_routes_every_tile_through_the_decode_seam() {
        let cfg = VIDEO_VAE_DECODER;
        let bag = video_vae_decoder_bag_for(&cfg).expect("bag");
        let (lt, lh, lw) = (12usize, 6usize, 7usize);
        let latent =
            crate::h3rand::h3_rand_f32("videovae.tile.input", cfg.in_channels * lt * lh * lw);
        let options = TileDecodeOptions {
            geometry: TileGeometry::GATE,
            ..Default::default()
        };

        let mut calls = 0usize;
        let mut shapes: Vec<(usize, usize, usize)> = Vec::new();
        let via_seam =
            assemble_spatial_tiles(&latent, lt, lh, lw, &cfg, options, |sub, nt, h, w| {
                calls += 1;
                shapes.push((nt, h, w));
                video_vae_decode(sub, nt, h, w, &cfg, &bag, DecodeOptions::default())
            })
            .expect("seam assembly");
        let wrapper = video_vae_decode_tiled_spatial(&latent, lt, lh, lw, &cfg, &bag, options)
            .expect("host wrapper");
        assert_eq!(calls, 4, "the GATE grid is 2 x 2 spatial tiles");
        assert_eq!(shapes, vec![(12, 4, 4); 4]);
        assert_eq!(via_seam.shape, wrapper.shape);
        assert_eq!(
            via_seam
                .frames
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            wrapper
                .frames
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "the shared helper with the host closure must equal the host wrapper bit for bit"
        );

        // The RED counterpart of the seam's sensitivity: perturbing the decode must
        // move the assembled canvas.
        let perturbed =
            assemble_spatial_tiles(&latent, lt, lh, lw, &cfg, options, |sub, nt, h, w| {
                let (mut frames, shape) =
                    video_vae_decode(sub, nt, h, w, &cfg, &bag, DecodeOptions::default())?;
                frames.iter_mut().for_each(|value| *value += 1.0e-3);
                Ok((frames, shape))
            })
            .expect("perturbed assembly");
        assert_eq!(perturbed.frames.len(), via_seam.frames.len());
        let worst = via_seam
            .frames
            .iter()
            .zip(perturbed.frames.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "ASSEMBLE SEAM: calls={calls} shapes={:?} canvas={}x{}x{} perturbed_worst={worst:e}",
            shapes, via_seam.shape.channels, via_seam.shape.t, via_seam.shape.h
        );
        assert!(
            worst > 0.0,
            "a perturbed decode closure must move the assembled canvas, else the seam is decorative"
        );
    }

    /// The temporal composition's carry CROSS-FADE, on the sandbox, in the shipped
    /// configuration. A synthetic spatial seam encodes each chunk's padded start into
    /// every frame of its canvas (`latent[c,t,h,w] = t`), so the `j == 1` carry and
    /// the `wb = f / ext` blend become VISIBLE values: without the carry blend every
    /// output frame is exactly a chunk constant (0 or 5), with it the blended prefix
    /// is strictly in between.
    ///
    /// This exists because the shipped cross-fade is otherwise unreachable in the
    /// sandbox: `chunk_dec = 20` frames against `dec_frames = nt * patch_t`, so the
    /// `j == 1` branch only runs at `patch_t = 4` (the SHIPPED temporal patch). At
    /// the reduced fixtures' `patch_t = 1` the branch is dead and a mutation that
    /// skips the cross-fade is a silent no-op -- exactly the vacuous gate this lane
    /// does not ship.
    #[test]
    fn compose_temporal_chunks_cross_fades_the_carry_in_the_shipped_configuration() {
        let cfg = d2_device_fixture(2);
        let geom = ARM_D2_LATENT;
        let chan = cfg.in_channels;
        let plane_lat = geom.1 * geom.2;
        let mut latent = vec![0.0f32; chan * geom.0 * plane_lat];
        for c in 0..chan {
            for t in 0..geom.0 {
                for e in 0..plane_lat {
                    latent[(c * geom.0 + t) * plane_lat + e] = t as f32;
                }
            }
        }
        let composed =
            compose_temporal_chunks(&latent, geom.0, geom.1, geom.2, &cfg, |sub, nt, _h, _w| {
                let start = sub[0];
                let dec_frames = nt * cfg.patch_t;
                let plane = (geom.1 * cfg.patch) * (geom.2 * cfg.patch);
                let plan = TilePlan {
                    starts: Vec::new(),
                    lengths: Vec::new(),
                    overlaps: Vec::new(),
                };
                Ok(SpatialTileDecode {
                    frames: vec![start; cfg.out_channels * dec_frames * plane],
                    shape: DecodedFrames {
                        channels: cfg.out_channels,
                        t: dec_frames,
                        h: geom.1 * cfg.patch,
                        w: geom.2 * cfg.patch,
                    },
                    plan_h: plan.clone(),
                    plan_w: plan,
                })
            })
            .expect("synthetic composition");
        let mut distinct = composed.frames.clone();
        distinct.sort_by(f32::total_cmp);
        distinct.dedup();
        let blended = composed
            .frames
            .iter()
            .filter(|value| **value != 0.0 && **value != 5.0)
            .count();
        println!(
            "TEMPORAL CARRY: chunks={} frame_overlap={} frames={} distinct_values={} \
             blended_frames={} sample={:?}",
            composed.temporal.num_chunks,
            composed.temporal.frame_overlap,
            composed.frames.len(),
            distinct.len(),
            blended,
            &composed.frames[..composed.frames.len().min(23)]
        );
        assert!(composed.temporal.num_chunks >= 2, "the fixture must chunk");
        assert!(
            composed.temporal.frame_overlap > 0,
            "the fixture must have a positive frame overlap"
        );
        assert!(
            blended > 0,
            "the carry cross-fade must produce values strictly between the chunk constants; none \
             found, so the j == 1 carry never ran (this is the reduced patch_t = 1 case)"
        );
    }

    /// 4a-ii-a, pure host: the item geometries the driver opens device sessions for
    /// are exactly the distinct `item_plan` windows, at both contract
    /// configurations. No device is touched, so this is a sandbox gate.
    #[test]
    fn device_tiled_item_geometries_are_the_item_plan_windows() {
        let gate =
            item_plan::plan_items_with(12, 6, 7, &TemporalChunkCfg::default(), TileGeometry::GATE)
                .expect("gate grid");
        assert_eq!(
            gate.item_count(),
            8,
            "2 chunks x 2 x 2 tiles at the GATE grid"
        );
        assert_eq!(item_geometries(&gate), vec![(7, 4, 4)]);
        let rung = item_plan::plan_items_with(
            2,
            2,
            3,
            &TemporalChunkCfg::default(),
            TileGeometry::SHIPPED,
        )
        .expect("rung grid");
        assert_eq!(
            rung.item_count(),
            1,
            "one SHIPPED tile and no temporal chunk"
        );
        assert_eq!(item_geometries(&rung), vec![(2, 2, 3)]);
        println!(
            "ITEM GEOMETRIES: gate={:?} ({} items) rung={:?} ({} items)",
            item_geometries(&gate),
            gate.item_count(),
            item_geometries(&rung),
            rung.item_count()
        );
    }

    /// The driver's no-CUDA path, reported rather than asserted on a GPU host: on a
    /// declarations-only build `Ops::open(0)` refuses by name, so the driver is
    /// callable-but-refusing on a host with no device. On a GPU host this arm only
    /// prints the item accounting.
    #[test]
    fn device_tiled_driver_reports_a_named_reason_when_there_is_no_cuda() {
        let cfg = d2_device_fixture(2);
        let bag = video_vae_decoder_bag_for(&cfg).expect("bag");
        let latent = fixture_latent(&cfg, ARM_D2_LATENT, "videovae.tile.input");
        let options = TileDecodeOptions {
            geometry: TileGeometry::GATE,
            ..Default::default()
        };
        match device_vae_decode_tiled(
            &cfg,
            &bag,
            &latent,
            ARM_D2_LATENT.0,
            ARM_D2_LATENT.1,
            ARM_D2_LATENT.2,
            options,
        ) {
            Ok(result) => println!(
                "DEVICE TILED BACKEND: cuda (items={} decodes={} geometries={:?})",
                result.items, result.decodes, result.item_geometries
            ),
            Err(reason) => {
                println!("DEVICE TILED REFUSAL: {reason}");
                assert!(
                    reason.contains(TILED_REFUSAL_PREFIX),
                    "the refusal must carry the driver's own prefix, got: {reason}"
                );
                assert!(
                    reason.contains("no CUDA backend"),
                    "the no-CUDA refusal must be named, got: {reason}"
                );
                assert!(
                    reason.contains("7x4x4"),
                    "the refusal must name the item geometry it tried to open, got: {reason}"
                );
            }
        }
    }

    /// The sensitivity pair for the refusal path: a geometry the FMHA closure cannot
    /// serve is refused by the GEOMETRY gate, with a DIFFERENT named reason, before
    /// any device touch. Without this, "no CUDA backend" could be the only thing the
    /// driver ever says and the refusal would not be discriminating.
    #[test]
    fn device_tiled_driver_refuses_a_head_dim_the_closure_cannot_serve_first() {
        let cfg = VIDEO_VAE_DECODER; // the reduced gate fixture: dim_head = 8
        let bag = video_vae_decoder_bag_for(&cfg).expect("bag");
        let latent = fixture_latent(&cfg, ARM_D2_LATENT, "videovae.tile.input");
        let err = device_vae_decode_tiled(
            &cfg,
            &bag,
            &latent,
            ARM_D2_LATENT.0,
            ARM_D2_LATENT.1,
            ARM_D2_LATENT.2,
            TileDecodeOptions {
                geometry: TileGeometry::GATE,
                ..Default::default()
            },
        )
        .unwrap_err();
        println!("DEVICE TILED GEOMETRY REFUSAL: {err}");
        assert!(err.contains(TILED_REFUSAL_PREFIX), "{err}");
        assert!(
            err.contains("dim_head=8"),
            "the geometry gate must name the offending head dimension, got: {err}"
        );
        assert!(
            !err.contains("no CUDA backend"),
            "the geometry gate must fire BEFORE any device touch, got: {err}"
        );
    }

    /// D2's REFERENCE, on the sandbox: the host's own tiled <-> untiled difference on
    /// the D2 fixture. It is computed here so the machine arm needs no external
    /// constant, and this test pins its two properties: non-vacuity (finite and
    /// positive) and alignment sensitivity (shifting the frame correspondence moves
    /// it).
    #[test]
    fn d2_host_reference_is_non_vacuous_and_alignment_sensitive() {
        let cfg = d2_device_fixture(2);
        let geom = ARM_D2_LATENT;
        let bag = video_vae_decoder_bag_for(&cfg).expect("bag");
        let folded = folded_host_bag(&bag);
        // The SAME strengthened fixture the machine arm now uses, so this sandbox reference
        // and the arm's host reference are the same number.
        let latent = d2_tile_contrast_latent(&cfg, geom);

        let (host_untiled, untiled_shape) = video_vae_decode(
            &latent,
            geom.0,
            geom.1,
            geom.2,
            &cfg,
            &folded,
            DecodeOptions::default(),
        )
        .expect("host untiled folded decode");
        let host_tiled = video_vae_decode_tiled(
            &latent,
            geom.0,
            geom.1,
            geom.2,
            &cfg,
            &folded,
            TileDecodeOptions {
                geometry: TileGeometry::GATE,
                ..Default::default()
            },
        )
        .expect("host tiled folded decode");

        assert!(
            host_tiled.temporal.num_chunks >= 2,
            "the D2 fixture must run at least two temporal chunks, got {}",
            host_tiled.temporal.num_chunks
        );
        assert!(
            host_tiled.plan_h.tile_count() * host_tiled.plan_w.tile_count() >= 4,
            "the D2 fixture must run at least four spatial tiles, got {}x{}",
            host_tiled.plan_h.tile_count(),
            host_tiled.plan_w.tile_count()
        );
        assert_eq!(host_tiled.shape.h, untiled_shape.h);
        assert_eq!(host_tiled.shape.w, untiled_shape.w);
        assert_ne!(
            host_tiled.shape.t, untiled_shape.t,
            "the temporal composition changes the frame count; that is why the reference \
             needs the alignment"
        );

        let mapping = tiled_frame_alignment(&cfg, &host_tiled.temporal, geom.0).expect("alignment");
        assert_eq!(
            mapping.len(),
            host_tiled.shape.t,
            "the alignment must cover every tiled frame"
        );
        assert!(
            mapping.windows(2).all(|pair| pair[0] < pair[1]),
            "the alignment must be strictly increasing: {mapping:?}"
        );
        let untiled_frames = untiled_shape.t;
        assert!(
            mapping.iter().all(|m| *m < untiled_frames),
            "every aligned frame must exist in the untiled canvas: {mapping:?}"
        );

        let plane = host_tiled.shape.h * host_tiled.shape.w;
        let (host_ref, host_ref_rel) = aligned_gap(
            &host_tiled.frames,
            &host_untiled,
            &mapping,
            cfg.out_channels,
            host_tiled.shape.t,
            untiled_frames,
            plane,
        );
        println!(
            "D2 HOST REFERENCE: latent={}x{}x{} chunks={} tiles={}x{} items={} tiled_frames={} \
             untiled_frames={} alignment={:?} host_ref_max_abs={host_ref:.6e} \
             host_ref_rel={host_ref_rel:.6e}",
            geom.0,
            geom.1,
            geom.2,
            host_tiled.temporal.num_chunks,
            host_tiled.plan_h.tile_count(),
            host_tiled.plan_w.tile_count(),
            host_tiled.temporal.num_chunks
                * host_tiled.plan_h.tile_count() as i64
                * host_tiled.plan_w.tile_count() as i64,
            host_tiled.shape.t,
            untiled_frames,
            mapping
        );
        assert!(
            host_ref.is_finite() && host_ref > 0.0,
            "the host's own tiled<->untiled difference must be finite and non-zero, else D2's \
             reference is vacuous: {host_ref:e}"
        );

        // Sensitivity: an off-by-one alignment must move the reference. It compares
        // CORRESPONDING pixels, so a wrong correspondence cannot leave it unchanged.
        let shifted: Vec<usize> = mapping
            .iter()
            .map(|m| (*m + 1).min(untiled_frames - 1))
            .collect();
        assert_ne!(shifted, mapping, "the shift must change the alignment");
        let (shifted_ref, _) = aligned_gap(
            &host_tiled.frames,
            &host_untiled,
            &shifted,
            cfg.out_channels,
            host_tiled.shape.t,
            untiled_frames,
            plane,
        );
        println!(
            "D2 ALIGNMENT SENSITIVITY: shifted_ref_max_abs={shifted_ref:.6e} \
             ratio_to_reference={:.4}",
            shifted_ref / host_ref.max(f64::MIN_POSITIVE)
        );
        assert!(
            shifted_ref > 0.0 && shifted_ref != host_ref,
            "the D2 reference must be sensitive to the alignment, else it cannot tell a tiling \
             defect from a frame shift"
        );
    }

    /// The machine-band guard for D2's fixture, ON THE SANDBOX.
    ///
    /// The arm's own guard (`host_ref > 16 * (band_tiled + band_untiled)`) can only be
    /// evaluated on a device, because the band is the device-vs-host arithmetic gap. R1
    /// showed the `PROVISIONAL_DEVICE_REL_BOUND` proxy (`1e-2`) was more than 4x too small,
    /// so the fixture looked strong on the authoring host and was too weak on the card. This
    /// test replaces the proxy with the MEASURED R1 band and requires the strengthened
    /// fixture's host reference to dominate it by the same 16x the machine arm requires --
    /// with no GPU.
    ///
    /// It checks both absolute and relative forms:
    ///
    /// * absolute `host_ref > 16 * D2_R1_MACHINE_BAND_MAX_ABS` (the new fixture's canvas
    ///   maximum is lower than the old one's, so the device band can only shrink with it);
    /// * relative `host_ref_rel > 16 * D2_R1_MACHINE_BAND_MAX_ABS / D2_R1_FIXTURE_MAX_UNTILED`
    ///   (scale-free, so it survives a fixture whose magnitudes drift).
    ///
    /// HONEST BOUNDARY: the recorded band is an observation on the OLD latent. The new
    /// latent's band is unmeasured until the next machine run, so this gate can only show
    /// that the fixture clears 16x the KNOWN band by a wide margin, plus that its canvas
    /// maximum (the band's scale driver) did not grow. It does not measure the new band.
    #[test]
    fn d2_tile_contrast_fixture_dominates_the_recorded_machine_band() {
        let cfg = d2_device_fixture(2);
        let geom = ARM_D2_LATENT;
        let bag = video_vae_decoder_bag_for(&cfg).expect("bag");
        let folded = folded_host_bag(&bag);
        let latent = d2_tile_contrast_latent(&cfg, geom);

        let (untiled, untiled_shape) = video_vae_decode(
            &latent,
            geom.0,
            geom.1,
            geom.2,
            &cfg,
            &folded,
            DecodeOptions::default(),
        )
        .expect("host untiled folded decode");
        let tiled = video_vae_decode_tiled(
            &latent,
            geom.0,
            geom.1,
            geom.2,
            &cfg,
            &folded,
            TileDecodeOptions {
                geometry: TileGeometry::GATE,
                ..Default::default()
            },
        )
        .expect("host tiled folded decode");
        let mapping = tiled_frame_alignment(&cfg, &tiled.temporal, geom.0).expect("alignment");
        let plane = tiled.shape.h * tiled.shape.w;
        let (host_ref, host_ref_rel) = aligned_gap(
            &tiled.frames,
            &untiled,
            &mapping,
            cfg.out_channels,
            tiled.shape.t,
            untiled_shape.t,
            plane,
        );
        let max_untiled = untiled
            .iter()
            .fold(0.0f64, |acc, value| acc.max(value.abs() as f64));
        let band_rel = D2_R1_MACHINE_BAND_MAX_ABS / D2_R1_FIXTURE_MAX_UNTILED;
        let ratio_abs = host_ref / D2_R1_MACHINE_BAND_MAX_ABS;
        let ratio_rel = host_ref_rel / band_rel;
        println!(
            "D2 FIXTURE vs R1 BAND: latent={}x{}x{} items={} host_ref={host_ref:e} \
             host_ref_rel={host_ref_rel:e} max_untiled={max_untiled:e} \
             r1_band_max_abs={D2_R1_MACHINE_BAND_MAX_ABS:e} r1_band_rel={band_rel:e} \
             ratio_abs={ratio_abs:.3} ratio_rel={ratio_rel:.3}",
            geom.0,
            geom.1,
            geom.2,
            tiled.temporal.num_chunks
                * tiled.plan_h.tile_count() as i64
                * tiled.plan_w.tile_count() as i64,
        );
        assert!(
            host_ref.is_finite() && host_ref > 0.0,
            "the strengthened reference must be finite and non-zero: {host_ref:e}"
        );
        assert!(
            host_ref > D2_R1_MACHINE_BAND_MAX_ABS * 16.0,
            "the D2 fixture's tiling effect (host_ref={host_ref:e}) must dominate the RECORDED \
             R1 machine band (band_tiled + band_untiled = {D2_R1_MACHINE_BAND_MAX_ABS:e}) by the \
             same 16x the machine arm requires; ratio_abs={ratio_abs:.3}"
        );
        assert!(
            host_ref_rel > band_rel * 16.0,
            "the D2 fixture's RELATIVE tiling effect (host_ref_rel={host_ref_rel:e}) must \
             dominate the RECORDED R1 relative band ({band_rel:e}) by 16x; \
             ratio_rel={ratio_rel:.3}"
        );
        assert!(
            max_untiled <= D2_R1_FIXTURE_MAX_UNTILED,
            "the strengthened fixture's canvas maximum ({max_untiled:e}) must not exceed the R1 \
             fixture's ({D2_R1_FIXTURE_MAX_UNTILED:e}), or the device band's scale driver grew \
             and the absolute comparison above is not conservative"
        );

        // The RED counterpart: the OLD uniform-random latent the R1 run used must FAIL the same
        // 16x guard, or this test is not the thing that would have caught the weak fixture.
        let old_latent = fixture_latent(&cfg, geom, "videovae.tile.input");
        let (old_untiled, old_shape) = video_vae_decode(
            &old_latent,
            geom.0,
            geom.1,
            geom.2,
            &cfg,
            &folded,
            DecodeOptions::default(),
        )
        .expect("old host untiled folded decode");
        let old_tiled = video_vae_decode_tiled(
            &old_latent,
            geom.0,
            geom.1,
            geom.2,
            &cfg,
            &folded,
            TileDecodeOptions {
                geometry: TileGeometry::GATE,
                ..Default::default()
            },
        )
        .expect("old host tiled folded decode");
        let old_mapping =
            tiled_frame_alignment(&cfg, &old_tiled.temporal, geom.0).expect("old alignment");
        let (old_ref, old_ref_rel) = aligned_gap(
            &old_tiled.frames,
            &old_untiled,
            &old_mapping,
            cfg.out_channels,
            old_tiled.shape.t,
            old_shape.t,
            old_tiled.shape.h * old_tiled.shape.w,
        );
        println!(
            "D2 FIXTURE RED: old_random_host_ref={old_ref:e} old_host_ref_rel={old_ref_rel:e} \
             old_ratio_abs={:.3}",
            old_ref / D2_R1_MACHINE_BAND_MAX_ABS
        );
        assert!(
            old_ref <= D2_R1_MACHINE_BAND_MAX_ABS * 16.0,
            "the OLD random latent must fail the 16x guard (it did on R1), else this guard is not \
             what would have caught the weak fixture: old_ref={old_ref:e}"
        );
    }

    /// ARM D2 (machine, P6.2 4a-ii-a): the device's single-rank TILED decode judged
    /// against the HOST's own tiled <-> untiled difference on the same fixture.
    ///
    /// The reference is computed IN THIS TEST, on the host, on the same fixture and
    /// the same folded bag the device's arithmetic corresponds to, over the
    /// composition's own frame alignment (`tiled_frame_alignment`). No external
    /// constant is involved. The judgement uses a band derived from the SAME run's
    /// measurements rather than an absolute tolerance:
    ///
    /// * `band_tiled = max |device_tiled - host_tiled|`,
    /// * `band_untiled = max |device_untiled - host_untiled|`,
    /// * the triangle inequality gives `|dev_ref - host_ref| <= band_tiled +
    ///   band_untiled`, because `dev_ref - host_ref` is exactly the difference of
    ///   those two device-vs-host gaps at the aligned positions.
    ///
    /// The domination guard `host_ref > 16 * (band_tiled + band_untiled)` is what
    /// keeps the judgement from being vacuous -- the fixture's tiling effect must
    /// dominate the device's own rounding band, or D2 cannot resolve a tiling defect.
    /// (16x is the same sensitivity idiom arm A uses between the F2 band and its
    /// mutation.)
    ///
    /// R1 (`20260927-213605-2996`) measured the band at `4.3052732944488525e-2` against a
    /// random-field reference of `4.2539916187524796e-1` -- a ratio of 9.9, so the arm
    /// correctly REFUSED. The guard is NOT relaxed: the fixture was strengthened instead,
    /// by moving to [`d2_tile_contrast_latent`], whose step on the W seam raises the
    /// reference to `1.7882419228553772e0` while lowering the canvas maximum. The sandbox
    /// gate `d2_tile_contrast_fixture_dominates_the_recorded_machine_band` holds the
    /// strengthened fixture to 16x the RECORDED machine band, so a future weakening of the
    /// fixture fails on the authoring host rather than on the card.
    ///
    /// The same arm carries the SHIPPED single-tile invariant onto the driver: with
    /// one SHIPPED tile the device tiled canvas must equal the device untiled decode
    /// BIT FOR BIT. The host pins the host-side form of that invariant
    /// (`vit3d`'s `tiled_decode_single_tile_is_the_untiled_decode_bit_for_bit`) and
    /// 3a-ii's arm D carried it onto the device arithmetic; here it is the driver's.
    ///
    /// CODE ONLY: no device number exists on the authoring host. Invocation:
    /// `IG_NO_CUDA=1 cargo test -p mxh3-engine --lib --features cuda-exec -- --ignored \
    ///  arm_d2_device_tiled_matches_the_host_tiled_untiled_difference --nocapture`
    /// (with `IG_NO_CUDA` unset on the machine, and a lease).
    #[test]
    #[ignore = "machine arm: needs the B200 lease and the linked CUDA build"]
    fn arm_d2_device_tiled_matches_the_host_tiled_untiled_difference() {
        let layers = 2usize;
        let cfg = d2_device_fixture(layers);
        let geom = ARM_D2_LATENT;
        let bag = video_vae_decoder_bag_for(&cfg).expect("bag");
        let folded = folded_host_bag(&bag);
        // The tile-contrast latent (strengthened after R1: see `d2_tile_contrast_latent`),
        // NOT `fixture_latent`'s random field, whose tiling effect sat below this arm's 16x
        // domination guard against the measured machine band.
        let latent = d2_tile_contrast_latent(&cfg, geom);

        // --- the host reference, same fixture, computed here ---
        let (host_untiled, untiled_shape) = video_vae_decode(
            &latent,
            geom.0,
            geom.1,
            geom.2,
            &cfg,
            &folded,
            DecodeOptions::default(),
        )
        .expect("host untiled folded decode");
        let host_tiled = video_vae_decode_tiled(
            &latent,
            geom.0,
            geom.1,
            geom.2,
            &cfg,
            &folded,
            TileDecodeOptions {
                geometry: TileGeometry::GATE,
                ..Default::default()
            },
        )
        .expect("host tiled folded decode");
        assert!(
            host_tiled.temporal.num_chunks >= 2,
            "the D2 fixture must run at least two temporal chunks"
        );
        assert_eq!(host_tiled.plan_h.tile_count(), 2);
        assert_eq!(host_tiled.plan_w.tile_count(), 2);
        assert_eq!(host_tiled.shape.h, untiled_shape.h);
        assert_eq!(host_tiled.shape.w, untiled_shape.w);
        let mapping = tiled_frame_alignment(&cfg, &host_tiled.temporal, geom.0).expect("alignment");
        assert_eq!(mapping.len(), host_tiled.shape.t);
        let untiled_frames = untiled_shape.t;
        let plane = host_tiled.shape.h * host_tiled.shape.w;
        assert!(
            mapping.iter().all(|m| *m < untiled_frames),
            "every aligned frame must exist in the untiled canvas"
        );
        let (host_ref, host_ref_rel) = aligned_gap(
            &host_tiled.frames,
            &host_untiled,
            &mapping,
            cfg.out_channels,
            host_tiled.shape.t,
            untiled_frames,
            plane,
        );

        // --- the device, same fixture ---
        let decoder_untiled = DeviceDecoder::open(&cfg, &bag, geom.0, geom.1, geom.2)
            .expect("device decoder open (needs a GPU)");
        let (device_untiled, device_untiled_shape) = decoder_untiled
            .decode(&latent)
            .expect("device untiled decode");
        let device_tiled = device_vae_decode_tiled(
            &cfg,
            &bag,
            &latent,
            geom.0,
            geom.1,
            geom.2,
            TileDecodeOptions {
                geometry: TileGeometry::GATE,
                ..Default::default()
            },
        )
        .expect("device tiled decode");
        assert_eq!(
            device_untiled_shape, untiled_shape,
            "the frame shape must agree"
        );
        assert_eq!(
            device_tiled.shape, host_tiled.shape,
            "the frame shape must agree"
        );
        assert_eq!(device_tiled.items, 8, "2 chunks x 2 x 2 tiles");
        assert_eq!(
            device_tiled.decodes, device_tiled.items,
            "every item must be decoded exactly once"
        );
        assert_eq!(device_tiled.item_geometries, vec![(7, 4, 4)]);

        let (band_tiled, band_tiled_rel) = gap(&device_tiled.frames, &host_tiled.frames);
        let (band_untiled, band_untiled_rel) = gap(&device_untiled, &host_untiled);
        let (dev_ref, dev_ref_rel) = aligned_gap(
            &device_tiled.frames,
            &device_untiled,
            &mapping,
            cfg.out_channels,
            device_tiled.shape.t,
            untiled_frames,
            plane,
        );
        let budget = band_tiled + band_untiled;
        let excess = (dev_ref - host_ref).abs();
        println!(
            "ARM D2 vit3d_device_tiled_vs_untiled: latent={}x{}x{} layers={layers} chunks={} \
             tiles={}x{} items={} decodes={} host_ref_max_abs={host_ref:.6e} \
             host_ref_rel={host_ref_rel:.6e} dev_ref_max_abs={dev_ref:.6e} \
             dev_ref_rel={dev_ref_rel:.6e} ref_ratio={:.4} band_tiled_max_abs={band_tiled:.6e} \
             band_tiled_rel={band_tiled_rel:.6e} band_untiled_max_abs={band_untiled:.6e} \
             band_untiled_rel={band_untiled_rel:.6e} derived_budget={budget:.6e} \
             excess_over_budget={:.4} domination_ratio={:.4}",
            geom.0,
            geom.1,
            geom.2,
            host_tiled.temporal.num_chunks,
            host_tiled.plan_h.tile_count(),
            host_tiled.plan_w.tile_count(),
            device_tiled.items,
            device_tiled.decodes,
            dev_ref / host_ref.max(f64::MIN_POSITIVE),
            excess / budget.max(f64::MIN_POSITIVE),
            host_ref / budget.max(f64::MIN_POSITIVE),
        );

        assert!(
            host_ref.is_finite() && host_ref > 0.0,
            "the host reference must be finite and non-zero"
        );
        assert!(budget.is_finite(), "the derived budget must be finite");
        assert!(
            host_ref > budget * 16.0,
            "the D2 fixture's tiling effect (host_ref={host_ref:e}) must dominate the device's \
             own arithmetic band (band_tiled + band_untiled = {budget:e}); this arm cannot \
             resolve a tiling defect otherwise"
        );
        assert!(
            excess <= budget,
            "the device's tiled<->untiled difference diverged from the host's: dev_ref={dev_ref:e} \
             host_ref={host_ref:e} excess={excess:e} > derived budget \
             band_tiled+band_untiled={budget:e}"
        );

        // --- the SHIPPED single-tile invariant, on the driver ---
        let single_geom = ARM_D_LATENT;
        let single_latent = fixture_latent(&cfg, single_geom, "videovae.tile.small");
        let single_decoder =
            DeviceDecoder::open(&cfg, &bag, single_geom.0, single_geom.1, single_geom.2)
                .expect("single-tile device decoder open (needs a GPU)");
        let (single_untiled, single_shape) = single_decoder
            .decode(&single_latent)
            .expect("single-tile device untiled decode");
        let single_tiled = device_vae_decode_tiled(
            &cfg,
            &bag,
            &single_latent,
            single_geom.0,
            single_geom.1,
            single_geom.2,
            TileDecodeOptions {
                geometry: TileGeometry::SHIPPED,
                ..Default::default()
            },
        )
        .expect("single-tile device tiled decode");
        assert_eq!(single_tiled.shape, single_shape);
        assert_eq!(single_tiled.plan_h.tile_count(), 1);
        assert_eq!(single_tiled.plan_w.tile_count(), 1);
        assert_eq!(single_tiled.items, 1);
        assert_eq!(single_tiled.decodes, 1);
        let tiled_bits: Vec<u32> = single_tiled.frames.iter().map(|v| v.to_bits()).collect();
        let untiled_bits: Vec<u32> = single_untiled.iter().map(|v| v.to_bits()).collect();
        println!(
            "ARM D2 SHIPPED single tile: latent={}x{}x{} values={} bit_equal={}",
            single_geom.0,
            single_geom.1,
            single_geom.2,
            single_tiled.frames.len(),
            tiled_bits == untiled_bits
        );
        assert_eq!(
            tiled_bits, untiled_bits,
            "the shipped single-tile invariant must hold BIT FOR BIT on the device driver (one \
             SHIPPED tile is the untiled decode)"
        );
    }
}
