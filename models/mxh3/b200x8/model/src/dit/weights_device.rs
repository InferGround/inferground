//! Step 4b -- the device-resident DiT weight table.
//!
//! # What this is
//!
//! One `DeviceBuf` per host tensor used by the device forward. The table is uploaded ONCE,
//! when a [`DeviceSession`](crate::dit::forward_device::DeviceSession) opens, and lives as
//! long as the session; nothing here downloads.
//!
//! # The dtype partition (the C4 boundary)
//!
//! The partition is EXACTLY [`DitWeights::round_stored_bf16`]'s:
//!
//! * a bf16-STORED tensor is rounded HOST-SIDE with [`crate::dit::dtype::round_bf16`] and
//!   then narrowed to bf16, so the device sees the same values the host path uses;
//! * the four fp32 islands -- `video_patch_proj`, `audio_patch_proj`, `video_out`,
//!   `audio_out` -- go up as f32 and are NEVER rounded. Rounding an island would be a
//!   silent precision loss, which is forbidden.
//!
//! The field names carry the dtype (`*_bf16` / `*_f32`) on purpose: the last cheap defence
//! against feeding an island to `gemm_bf16`.
//!
//! The time embedder's two projections and `rope.inv_freq` are fp32 islands of the host
//! table, but they are NOT uploaded: the timestep and position tables are built on the host
//! and uploaded as tables, so the device never needs those weights.
//!
//! # What this deliberately does NOT do
//!
//! It does NOT read a checkpoint file and it does NOT assert "manifest variant == file
//! variant". It uploads the in-memory [`DitWeights`] it is given (reduced or real
//! geometry); the load-time decoding belongs to the checkpoint loader and is NOT claimed
//! here.
//!
//! # Reconciliation
//!
//! [`DeviceWeights::resident_bytes`] is the number the step-6 gate reconciles against the
//! design's ~66.2 GB, and [`DeviceWeights::describe`] prints every tensor's name, dtype,
//! `rows x cols` and bytes so a difference can be named.

use mxh3_kernels::ops::{DeviceBuf, Ops};

use crate::dit::device_tables::host_bf16_bytes;
use crate::dit::forward::{DitAttention, DitBlock, DitMlp, DitRefinerBlock, DitWeights};
use crate::dit::DitArch;

/// One uploaded tensor's metadata, for [`DeviceWeights::describe`].
pub struct WeightEntry {
    /// The host tensor name.
    pub name: String,
    /// `"bf16"` or `"f32"`.
    pub dtype: &'static str,
    /// Logical row count (1 for a vector).
    pub rows: usize,
    /// Logical column count.
    pub cols: usize,
    /// Resident bytes.
    pub bytes: usize,
}

/// One attention block's device weights.
pub struct DeviceAttention {
    /// `attn.qkv_proj.weight`, `[3*inner, hidden]`, bf16.
    pub qkv_weight_bf16: DeviceBuf,
    /// `attn.q_norm.weight`, `[head_dim]`, bf16.
    pub q_norm_bf16: DeviceBuf,
    /// `attn.k_norm.weight`, `[head_dim]`, bf16.
    pub k_norm_bf16: DeviceBuf,
    /// `attn.out_proj.weight`, `[hidden, inner]`, bf16.
    pub out_proj_weight_bf16: DeviceBuf,
}

/// One MLP's device weights.
pub struct DeviceMlp {
    /// `mlp.fc1.weight`, `[2*ffn, hidden]`, bf16.
    pub fc1_weight_bf16: DeviceBuf,
    /// `mlp.fc2.weight`, `[hidden, ffn]`, bf16.
    pub fc2_weight_bf16: DeviceBuf,
}

/// One token-refiner block's device weights (no AdaLN).
pub struct DeviceRefinerBlock {
    /// `norm1.weight`, `[hidden]`, bf16.
    pub norm1_bf16: DeviceBuf,
    /// `norm2.weight`, `[hidden]`, bf16.
    pub norm2_bf16: DeviceBuf,
    /// `attn.*`.
    pub attn: DeviceAttention,
    /// `mlp.*`.
    pub mlp: DeviceMlp,
}

/// One DiT block's device weights (the refiner body plus AdaLN).
pub struct DeviceBlock {
    /// `norm1.weight`, `[hidden]`, bf16.
    pub norm1_bf16: DeviceBuf,
    /// `norm2.weight`, `[hidden]`, bf16.
    pub norm2_bf16: DeviceBuf,
    /// `attn.*`.
    pub attn: DeviceAttention,
    /// `mlp.*`.
    pub mlp: DeviceMlp,
    /// `adaln_proj.linear.weight`, `[adaln_out_features, time_embed_dim]`, bf16.
    pub adaln_weight_bf16: DeviceBuf,
    /// `adaln_proj.linear.bias`, `[adaln_out_features]`, bf16.
    pub adaln_bias_bf16: DeviceBuf,
}

/// The device-resident copy of the DiT weight table.
pub struct DeviceWeights {
    /// `video_patch_proj.weight`, `[hidden, video_row_width]`, fp32 ISLAND.
    pub video_patch_proj_weight_f32: DeviceBuf,
    /// `video_patch_proj.bias`, `[hidden]`, fp32 ISLAND.
    pub video_patch_proj_bias_f32: DeviceBuf,
    /// `audio_patch_proj.weight`, `[hidden, audio_latents_dim]`, fp32 ISLAND.
    pub audio_patch_proj_weight_f32: DeviceBuf,
    /// `audio_patch_proj.bias`, `[hidden]`, fp32 ISLAND.
    pub audio_patch_proj_bias_f32: DeviceBuf,
    /// `condition_proj.weight`, `[hidden, text_dim]`, bf16.
    pub condition_proj_weight_bf16: DeviceBuf,
    /// `condition_proj.bias`, `[hidden]`, bf16.
    pub condition_proj_bias_bf16: DeviceBuf,
    /// `token_refiner.final_norm.weight`, `[hidden]`, bf16.
    pub refiner_final_norm_bf16: DeviceBuf,
    /// `token_refiner.blocks.<i>`.
    pub refiner: Vec<DeviceRefinerBlock>,
    /// `final_layer.norm.weight`, `[hidden]`, bf16.
    pub final_norm_bf16: DeviceBuf,
    /// `final_layer.adaln_proj.linear.weight`, `[2*hidden, time_embed_dim]`, bf16.
    pub final_adaln_weight_bf16: DeviceBuf,
    /// `final_layer.adaln_proj.linear.bias`, `[2*hidden]`, bf16.
    pub final_adaln_bias_bf16: DeviceBuf,
    /// `final_layer.video_out.weight`, `[video_row_width, hidden]`, fp32 ISLAND.
    pub video_out_weight_f32: DeviceBuf,
    /// `final_layer.video_out.bias`, `[video_row_width]`, fp32 ISLAND.
    pub video_out_bias_f32: DeviceBuf,
    /// `final_layer.audio_out.weight`, `[audio_latents_dim, hidden]`, fp32 ISLAND.
    pub audio_out_weight_f32: DeviceBuf,
    /// `final_layer.audio_out.bias`, `[audio_latents_dim]`, fp32 ISLAND.
    pub audio_out_bias_f32: DeviceBuf,
    /// `blocks.<i>`.
    pub blocks: Vec<DeviceBlock>,
    /// One entry per uploaded buffer, for the reconciliation print.
    entries: Vec<WeightEntry>,
}

/// Round a host vector to bf16 (host-side) and upload the narrowed bytes.
fn upload_bf16(
    ops: &Ops,
    name: &str,
    rows: usize,
    cols: usize,
    values: &[f32],
    entries: &mut Vec<WeightEntry>,
) -> Result<DeviceBuf, String> {
    if rows.checked_mul(cols) != Some(values.len()) {
        return Err(format!(
            "DeviceWeights::upload: {name}: declared {rows}x{cols} does not match the host \
             tensor's {} values",
            values.len()
        ));
    }
    let bytes = host_bf16_bytes(values);
    let buffer = ops
        .alloc(bytes.len())
        .map_err(|reason| format!("DeviceWeights::upload: {name}: mxh3_ops_alloc: {reason}"))?;
    ops.upload(&buffer, &bytes)
        .map_err(|reason| format!("DeviceWeights::upload: {name}: mxh3_ops_upload: {reason}"))?;
    entries.push(WeightEntry {
        name: name.to_string(),
        dtype: "bf16",
        rows,
        cols,
        bytes: bytes.len(),
    });
    Ok(buffer)
}

/// Upload a host fp32 island AS f32, unrounded (contract C4).
fn upload_f32_island(
    ops: &Ops,
    name: &str,
    rows: usize,
    cols: usize,
    values: &[f32],
    entries: &mut Vec<WeightEntry>,
) -> Result<DeviceBuf, String> {
    if rows.checked_mul(cols) != Some(values.len()) {
        return Err(format!(
            "DeviceWeights::upload: {name}: declared {rows}x{cols} does not match the host \
             tensor's {} values",
            values.len()
        ));
    }
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        // Deliberately NOT `round_bf16`: this is one of the four fp32 islands.
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let buffer = ops
        .alloc(bytes.len())
        .map_err(|reason| format!("DeviceWeights::upload: {name}: mxh3_ops_alloc: {reason}"))?;
    ops.upload(&buffer, &bytes)
        .map_err(|reason| format!("DeviceWeights::upload: {name}: mxh3_ops_upload: {reason}"))?;
    entries.push(WeightEntry {
        name: name.to_string(),
        dtype: "f32",
        rows,
        cols,
        bytes: bytes.len(),
    });
    Ok(buffer)
}

/// The bias of a host linear, named when it is absent (the builder always creates it).
fn bias_of<'a>(
    linear: &'a crate::dit::forward::DitLinear,
    name: &str,
) -> Result<&'a [f32], String> {
    linear
        .bias
        .as_deref()
        .ok_or_else(|| format!("DeviceWeights::upload: {name}: the host tensor has no bias"))
}

/// Upload one attention block.
fn upload_attention(
    ops: &Ops,
    arch: &DitArch,
    name: &str,
    attn: &DitAttention,
    entries: &mut Vec<WeightEntry>,
) -> Result<DeviceAttention, String> {
    let hidden = arch.hidden_size as usize;
    let inner = arch.inner() as usize;
    let head_dim = arch.attention_head_dim as usize;
    let qkv_rows = 3 * inner;
    Ok(DeviceAttention {
        qkv_weight_bf16: upload_bf16(
            ops,
            &format!("{name}.qkv_proj.weight"),
            qkv_rows,
            hidden,
            &attn.qkv_proj.weight,
            entries,
        )?,
        q_norm_bf16: upload_bf16(
            ops,
            &format!("{name}.q_norm.weight"),
            1,
            head_dim,
            &attn.q_norm,
            entries,
        )?,
        k_norm_bf16: upload_bf16(
            ops,
            &format!("{name}.k_norm.weight"),
            1,
            head_dim,
            &attn.k_norm,
            entries,
        )?,
        out_proj_weight_bf16: upload_bf16(
            ops,
            &format!("{name}.out_proj.weight"),
            hidden,
            inner,
            &attn.out_proj.weight,
            entries,
        )?,
    })
}

/// Upload one MLP.
fn upload_mlp(
    ops: &Ops,
    arch: &DitArch,
    name: &str,
    mlp: &DitMlp,
    entries: &mut Vec<WeightEntry>,
) -> Result<DeviceMlp, String> {
    let hidden = arch.hidden_size as usize;
    let ffn = arch.ffn_hidden_size as usize;
    Ok(DeviceMlp {
        fc1_weight_bf16: upload_bf16(
            ops,
            &format!("{name}.fc1.weight"),
            2 * ffn,
            hidden,
            &mlp.fc1.weight,
            entries,
        )?,
        fc2_weight_bf16: upload_bf16(
            ops,
            &format!("{name}.fc2.weight"),
            hidden,
            ffn,
            &mlp.fc2.weight,
            entries,
        )?,
    })
}

impl DeviceWeights {
    /// Upload every device-used tensor of `weights` once.
    pub fn upload(
        ops: &Ops,
        arch: &DitArch,
        weights: &DitWeights,
    ) -> Result<DeviceWeights, String> {
        if arch.hidden_size <= 0
            || arch.video_row_width() <= 0
            || arch.audio_latents_dim <= 0
            || arch.inner() <= 0
        {
            return Err(format!(
                "DeviceWeights::upload: the arch geometry is degenerate (hidden {}, video_row_width \
                 {}, audio_latents_dim {}, inner {})",
                arch.hidden_size,
                arch.video_row_width(),
                arch.audio_latents_dim,
                arch.inner()
            ));
        }
        let hidden = arch.hidden_size as usize;
        let video_width = arch.video_row_width() as usize;
        let audio_width = arch.audio_latents_dim as usize;
        let text_dim = arch.text_dim as usize;
        let time_embed_dim = arch.time_embed_dim as usize;
        let final_adaln_out = arch.final_adaln_out_features() as usize;
        let mut entries: Vec<WeightEntry> = Vec::new();

        // The four fp32 islands first, so the dtype partition is visible at a glance.
        let video_patch_proj_weight_f32 = upload_f32_island(
            ops,
            "video_patch_proj.weight",
            hidden,
            video_width,
            &weights.video_patch_proj.weight,
            &mut entries,
        )?;
        let video_patch_proj_bias_f32 = upload_f32_island(
            ops,
            "video_patch_proj.bias",
            1,
            hidden,
            bias_of(&weights.video_patch_proj, "video_patch_proj.bias")?,
            &mut entries,
        )?;
        let audio_patch_proj_weight_f32 = upload_f32_island(
            ops,
            "audio_patch_proj.weight",
            hidden,
            audio_width,
            &weights.audio_patch_proj.weight,
            &mut entries,
        )?;
        let audio_patch_proj_bias_f32 = upload_f32_island(
            ops,
            "audio_patch_proj.bias",
            1,
            hidden,
            bias_of(&weights.audio_patch_proj, "audio_patch_proj.bias")?,
            &mut entries,
        )?;
        let video_out_weight_f32 = upload_f32_island(
            ops,
            "final_layer.video_out.weight",
            video_width,
            hidden,
            &weights.video_out.weight,
            &mut entries,
        )?;
        let video_out_bias_f32 = upload_f32_island(
            ops,
            "final_layer.video_out.bias",
            1,
            video_width,
            bias_of(&weights.video_out, "final_layer.video_out.bias")?,
            &mut entries,
        )?;
        let audio_out_weight_f32 = upload_f32_island(
            ops,
            "final_layer.audio_out.weight",
            audio_width,
            hidden,
            &weights.audio_out.weight,
            &mut entries,
        )?;
        let audio_out_bias_f32 = upload_f32_island(
            ops,
            "final_layer.audio_out.bias",
            1,
            audio_width,
            bias_of(&weights.audio_out, "final_layer.audio_out.bias")?,
            &mut entries,
        )?;

        // Everything else is the bf16 stream.
        let condition_proj_weight_bf16 = upload_bf16(
            ops,
            "condition_proj.weight",
            hidden,
            text_dim,
            &weights.condition_proj.weight,
            &mut entries,
        )?;
        let condition_proj_bias_bf16 = upload_bf16(
            ops,
            "condition_proj.bias",
            1,
            hidden,
            bias_of(&weights.condition_proj, "condition_proj.bias")?,
            &mut entries,
        )?;
        let refiner_final_norm_bf16 = upload_bf16(
            ops,
            "token_refiner.final_norm.weight",
            1,
            hidden,
            &weights.refiner_final_norm,
            &mut entries,
        )?;

        let mut refiner = Vec::with_capacity(weights.refiner.len());
        for (index, layer) in weights.refiner.iter().enumerate() {
            let prefix = format!("token_refiner.blocks.{index}");
            refiner.push(upload_refiner_block(
                ops,
                arch,
                &prefix,
                layer,
                &mut entries,
            )?);
        }

        let final_norm_bf16 = upload_bf16(
            ops,
            "final_layer.norm.weight",
            1,
            hidden,
            &weights.final_norm,
            &mut entries,
        )?;
        let final_adaln_weight_bf16 = upload_bf16(
            ops,
            "final_layer.adaln_proj.linear.weight",
            final_adaln_out,
            time_embed_dim,
            &weights.final_adaln.linear.weight,
            &mut entries,
        )?;
        let final_adaln_bias_bf16 = upload_bf16(
            ops,
            "final_layer.adaln_proj.linear.bias",
            1,
            final_adaln_out,
            bias_of(
                &weights.final_adaln.linear,
                "final_layer.adaln_proj.linear.bias",
            )?,
            &mut entries,
        )?;

        let mut blocks = Vec::with_capacity(weights.blocks.len());
        for (index, layer) in weights.blocks.iter().enumerate() {
            let prefix = format!("blocks.{index}");
            blocks.push(upload_block(ops, arch, &prefix, layer, &mut entries)?);
        }

        Ok(DeviceWeights {
            video_patch_proj_weight_f32,
            video_patch_proj_bias_f32,
            audio_patch_proj_weight_f32,
            audio_patch_proj_bias_f32,
            condition_proj_weight_bf16,
            condition_proj_bias_bf16,
            refiner_final_norm_bf16,
            refiner,
            final_norm_bf16,
            final_adaln_weight_bf16,
            final_adaln_bias_bf16,
            video_out_weight_f32,
            video_out_bias_f32,
            audio_out_weight_f32,
            audio_out_bias_f32,
            blocks,
            entries,
        })
    }

    /// Sum of every resident buffer's bytes (the step-6 gate's reconciliation number).
    pub fn resident_bytes(&self) -> usize {
        self.entries.iter().map(|entry| entry.bytes).sum()
    }

    /// How many device buffers this table holds.
    pub fn tensor_count(&self) -> usize {
        self.entries.len()
    }

    /// `name dtype rows x cols bytes` per uploaded tensor, for the reconciliation print.
    pub fn describe(&self) -> String {
        let mut out = format!(
            "DeviceWeights tensors={} resident_bytes={}\n",
            self.tensor_count(),
            self.resident_bytes()
        );
        for entry in &self.entries {
            out.push_str(&format!(
                "  {} {} {}x{} {} bytes\n",
                entry.name, entry.dtype, entry.rows, entry.cols, entry.bytes
            ));
        }
        out
    }
}

fn upload_refiner_block(
    ops: &Ops,
    arch: &DitArch,
    prefix: &str,
    layer: &DitRefinerBlock,
    entries: &mut Vec<WeightEntry>,
) -> Result<DeviceRefinerBlock, String> {
    let hidden = arch.hidden_size as usize;
    Ok(DeviceRefinerBlock {
        norm1_bf16: upload_bf16(
            ops,
            &format!("{prefix}.norm1.weight"),
            1,
            hidden,
            &layer.norm1,
            entries,
        )?,
        norm2_bf16: upload_bf16(
            ops,
            &format!("{prefix}.norm2.weight"),
            1,
            hidden,
            &layer.norm2,
            entries,
        )?,
        attn: upload_attention(ops, arch, &format!("{prefix}.attn"), &layer.attn, entries)?,
        mlp: upload_mlp(ops, arch, &format!("{prefix}.mlp"), &layer.mlp, entries)?,
    })
}

fn upload_block(
    ops: &Ops,
    arch: &DitArch,
    prefix: &str,
    layer: &DitBlock,
    entries: &mut Vec<WeightEntry>,
) -> Result<DeviceBlock, String> {
    let hidden = arch.hidden_size as usize;
    let time_embed_dim = arch.time_embed_dim as usize;
    let adaln_out = arch.adaln_out_features() as usize;
    Ok(DeviceBlock {
        norm1_bf16: upload_bf16(
            ops,
            &format!("{prefix}.norm1.weight"),
            1,
            hidden,
            &layer.norm1,
            entries,
        )?,
        norm2_bf16: upload_bf16(
            ops,
            &format!("{prefix}.norm2.weight"),
            1,
            hidden,
            &layer.norm2,
            entries,
        )?,
        attn: upload_attention(ops, arch, &format!("{prefix}.attn"), &layer.attn, entries)?,
        mlp: upload_mlp(ops, arch, &format!("{prefix}.mlp"), &layer.mlp, entries)?,
        adaln_weight_bf16: upload_bf16(
            ops,
            &format!("{prefix}.adaln_proj.linear.weight"),
            adaln_out,
            time_embed_dim,
            &layer.adaln.linear.weight,
            entries,
        )?,
        adaln_bias_bf16: upload_bf16(
            ops,
            &format!("{prefix}.adaln_proj.linear.bias"),
            1,
            adaln_out,
            bias_of(
                &layer.adaln.linear,
                &format!("{prefix}.adaln_proj.linear.bias"),
            )?,
            entries,
        )?,
    })
}
