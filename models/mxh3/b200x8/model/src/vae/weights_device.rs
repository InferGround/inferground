//! P6.2 step 3a sub-step 3a-i -- the ViT3D decoder's load-time folded DEVICE weight
//! tables.
//!
//! # What this is
//!
//! The host-side counterpart of the device decoder's weights. It mirrors
//! [`crate::dit::weights_device::DeviceWeights`] one-for-one: one `DeviceBuf` per host
//! tensor the assembly will read, uploaded ONCE at session open and resident for the
//! session's lifetime. Nothing here downloads and nothing here runs a device op beyond
//! `alloc` + `upload`.
//!
//! # The two load-time folds
//!
//! The upstream device path's own note for this decoder is "NO NEW KERNELS", and the
//! price of that reuse is exactly two folds applied HERE, before the bytes move:
//!
//! * **F1**: [`crate::vae::vit3d::fold_qkv_rows_interleaved_to_sections`] permutes the
//!   OUTPUT ROWS of `attn.to_qkv.weight` and `attn.to_qkv.bias` from the checkpoint's
//!   per-head interleaved `[head][q|k|v]` order ([`crate::vae::vit3d::QkvLayout::Interleaved`])
//!   into the FMHA closure's section order `[q_all | k_all | v_all]`. Whole rows move,
//!   so it is bit-exact.
//! * **F2**: [`crate::vae::vit3d::fold_channel_scale_into_rows`] folds the learned
//!   per-channel residual `scale1` (`attn.to_out`) / `scale2` (`ff.w2`) into that
//!   projection's WEIGHT ROWS **and its BIAS**. The bias is mandatory: the host computes
//!   `(x . W^T + b) * s`, so folding the weight rows alone leaves the bias unscaled and
//!   the error is FIRST-ORDER, not rounding. A bias is an `[out_features, 1]` weight, so
//!   the SAME fold handles it with `in_features = 1`. `scale1`/`scale2` are deliberately
//!   NOT uploaded: they are baked into the weights, and keeping them would invite
//!   applying the scale a second time.
//!
//! Both folds are the EXISTING pure functions in [`crate::vae::vit3d`]; this module does
//! not reimplement them and does not change the host path, which keeps its unfolded L2
//! semantics (its golden pins that).
//!
//! # bf16 is the stream
//!
//! The decoder is a bf16 stream, so every tensor here is uploaded as bf16 with the SAME
//! host-side policy the DiT device weights use: `round_bf16` first, then narrow to the
//! bf16 pattern ([`crate::dit::device_tables::host_bf16_bytes`], which encodes exactly
//! `DitWeights::round_stored_bf16`). Reusing that encoder is deliberate: a second
//! rounding implementation would be a second policy.
//!
//! # Refusal, never truncation
//!
//! Every tensor is looked up by name and checked against the shape the config says it
//! must have, plus its payload length. A missing tensor, an axis disagreement or a short
//! payload is a NAMED error (`vit3d device weights: <name>: ...`), never a silent
//! truncation. The upload adds one more named refusal: with no CUDA backend the tables
//! must fail at the FIRST allocation rather than half-building, which
//! [`DeviceBackend`] / [`RefusalBackend`] make testable on a host with no device (the
//! same shape as `mxh3_kernels::ops`'s no-CUDA `Ops`).

use std::cell::Cell;
use std::collections::BTreeMap;

use mxh3_kernels::ops::{DeviceBuf, Ops};

use crate::dit::device_tables::host_bf16_bytes;
use crate::vae::tensors::{numel, Tensor, TensorBag};
use crate::vae::vit3d::{fold_channel_scale_into_rows, fold_qkv_rows_interleaved_to_sections};
use crate::vae::weights::VideoVaeDecoderCfg;

/// The dtype every tensor in this table is stored as.
///
/// The decoder is a bf16 stream end to end, so unlike the DiT table there are no fp32
/// islands here; the constant names the policy so `describe` cannot drift from it.
pub const VIT3D_DEVICE_WEIGHT_DTYPE: &str = "bf16";

/// The prefix every refusal from this module carries.
const REFUSAL_PREFIX: &str = "vit3d device weights";

/// One planned device tensor: its key, the logical `rows x cols` the assembly views it
/// as, and the FOLDED f32 payload the upload will narrow to bf16.
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedWeight {
    /// The bag key (also the device tensor's name).
    pub name: String,
    /// Logical row count (1 for a vector, matching the DiT table's convention).
    pub rows: usize,
    /// Logical column count.
    pub cols: usize,
    /// The folded payload, still f32: bf16 rounding happens in the upload.
    pub values: Vec<f32>,
}

/// The pure, host-side plan for the decoder's device weight table.
///
/// This is the half of the table that needs no device: it validates every host tensor,
/// applies F1/F2 and produces the exact f32 payload the upload will narrow. Keeping it
/// separate is what makes the folds testable on a host with no GPU, and it is what the
/// upload consumes.
#[derive(Clone, Debug, PartialEq)]
pub struct DecoderWeightPlan {
    entries: Vec<PlannedWeight>,
}

/// Validate one host tensor against the shape the config requires and its payload
/// length, returning its logical `(rows, cols)`.
///
/// The refusals are named and pure, in the house style of the device surface's
/// `checked_*` validators:
///
/// * `declared != expected` -- the bag's declared shape disagrees with the host tensor
///   the graph will read (a same-`numel` reshape is caught here);
/// * `values_len != numel(expected)` -- a payload one element short or long is refused
///   rather than silently truncated or padded;
/// * a rank above 2 -- every tensor this table uploads is a matrix or a vector.
pub fn checked_tensor_shape(
    name: &str,
    declared: &[usize],
    values_len: usize,
    expected: &[usize],
) -> Result<(usize, usize), String> {
    if expected.len() > 2 {
        return Err(format!(
            "{REFUSAL_PREFIX}: {name}: the expected shape {expected:?} has rank {} but this \
             table uploads matrices and vectors only",
            expected.len()
        ));
    }
    if declared != expected {
        return Err(format!(
            "{REFUSAL_PREFIX}: {name}: the bag declares shape {declared:?}, expected {expected:?}"
        ));
    }
    let need = numel(expected)?;
    if values_len != need {
        return Err(format!(
            "{REFUSAL_PREFIX}: {name}: the tensor holds {values_len} value(s), expected {need} \
             for the declared shape {expected:?}"
        ));
    }
    Ok(match expected {
        [] => (1, 1),
        [n] => (1, *n),
        [r, c] => (*r, *c),
        _ => unreachable!("the rank check above refused every shape above 2"),
    })
}

/// Look one tensor up in `bag`, validate it against `expected` and return it with its
/// logical `(rows, cols)`, naming `bag`'s key in every refusal. This is the ONE place the
/// table reads a host tensor, so no entry can bypass the shape/length check.
fn checked_get<'a>(
    bag: &'a TensorBag,
    name: &str,
    expected: &[usize],
) -> Result<(&'a Tensor, usize, usize), String> {
    let tensor = bag
        .get(name)
        .map_err(|reason| format!("{REFUSAL_PREFIX}: {name}: {reason}"))?;
    let (rows, cols) = checked_tensor_shape(name, tensor.shape(), tensor.data().len(), expected)?;
    Ok((tensor, rows, cols))
}

/// One planned tensor whose payload is already final (no fold applies to it).
fn planned_verbatim(
    bag: &TensorBag,
    name: &str,
    expected: &[usize],
) -> Result<PlannedWeight, String> {
    let (tensor, rows, cols) = checked_get(bag, name, expected)?;
    Ok(PlannedWeight {
        name: name.to_string(),
        rows,
        cols,
        values: tensor.data().to_vec(),
    })
}

/// One planned tensor whose payload is the F1-folded `to_qkv` weight or bias.
fn planned_qkv(
    bag: &TensorBag,
    weight_name: &str,
    bias_name: &str,
    heads: usize,
    dim_head: usize,
    in_features: usize,
) -> Result<[PlannedWeight; 2], String> {
    let out_features = 3 * heads * dim_head;
    let (weight, _, _) = checked_get(bag, weight_name, &[out_features, in_features])?;
    let (bias, _, _) = checked_get(bag, bias_name, &[out_features])?;
    let (folded_w, folded_b) =
        fold_qkv_rows_interleaved_to_sections(weight.data(), bias.data(), heads, dim_head)
            .map_err(|reason| format!("{REFUSAL_PREFIX}: {weight_name}: {reason}"))?;
    Ok([
        PlannedWeight {
            name: weight_name.to_string(),
            rows: out_features,
            cols: in_features,
            values: folded_w,
        },
        PlannedWeight {
            name: bias_name.to_string(),
            rows: 1,
            cols: out_features,
            values: folded_b,
        },
    ])
}

/// One planned tensor whose payload is the F2-folded weight rows or bias of `to_out` /
/// `ff.w2`.
///
/// `scale` is the block's own `scale1` (for `attn.to_out`) or `scale2` (for `ff.w2`),
/// read from the same bag the weight comes from. The bias arrives with
/// `in_features = 1` and that is what makes the fold cover `b * s` as well as
/// `w * s`.
fn planned_scaled(
    bag: &TensorBag,
    name: &str,
    expected: &[usize],
    scale_name: &str,
    out_features: usize,
    in_features: usize,
) -> Result<PlannedWeight, String> {
    let (tensor, rows, cols) = checked_get(bag, name, expected)?;
    let (scale, _, _) = checked_get(bag, scale_name, &[out_features])?;
    let folded =
        fold_channel_scale_into_rows(tensor.data(), scale.data(), out_features, in_features)
            .map_err(|reason| format!("{REFUSAL_PREFIX}: {name}: {reason}"))?;
    Ok(PlannedWeight {
        name: name.to_string(),
        rows,
        cols,
        values: folded,
    })
}

impl DecoderWeightPlan {
    /// Validate the whole host bag, apply F1/F2 and return the exact payloads the
    /// device table will hold.
    ///
    /// Entry order is the bag's own order: the seven globals, then each block's ten
    /// tensors in `[norm1, norm2, to_qkv.weight, to_qkv.bias, to_out.weight,
    /// to_out.bias, ff.w1.weight, ff.w1.bias, ff.w2.weight, ff.w2.bias]` order. The bag's
    /// two scale vectors per block are consumed by the F2 fold and NOT planned.
    pub fn build(cfg: &VideoVaeDecoderCfg, bag: &TensorBag) -> Result<DecoderWeightPlan, String> {
        let dim = cfg.block.dim;
        let inner = cfg.block.heads * cfg.block.dim_head;
        let ff_inner = cfg.block.ff_inner;
        let patch_dim = cfg.out_channels * cfg.patch_t * cfg.patch * cfg.patch;
        if dim == 0
            || inner == 0
            || ff_inner == 0
            || cfg.in_channels == 0
            || patch_dim == 0
            || cfg.num_register_tokens == 0
        {
            return Err(format!(
                "{REFUSAL_PREFIX}: the decoder geometry is degenerate (dim {dim}, inner {inner}, \
                 ff_inner {ff_inner}, in_channels {}, patch_dim {patch_dim}, \
                 num_register_tokens {})",
                cfg.in_channels, cfg.num_register_tokens
            ));
        }

        let mut entries: Vec<PlannedWeight> = Vec::with_capacity(7 + cfg.num_layers * 10);
        entries.push(planned_verbatim(
            bag,
            "x_embedder.weight",
            &[dim, cfg.in_channels],
        )?);
        entries.push(planned_verbatim(bag, "x_embedder.bias", &[dim])?);
        entries.push(planned_verbatim(
            bag,
            "register_tokens",
            &[cfg.num_register_tokens, dim],
        )?);
        entries.push(planned_verbatim(bag, "norm_out.weight", &[dim])?);
        entries.push(planned_verbatim(bag, "norm_out.bias", &[dim])?);
        entries.push(planned_verbatim(bag, "proj_out.weight", &[patch_dim, dim])?);
        entries.push(planned_verbatim(bag, "proj_out.bias", &[patch_dim])?);

        for layer in 0..cfg.num_layers {
            let prefix = format!("transformer_blocks.{layer}");
            let key = |suffix: &str| format!("{prefix}.{suffix}");
            let [qkv_weight, qkv_bias] = planned_qkv(
                bag,
                &key("attn.to_qkv.weight"),
                &key("attn.to_qkv.bias"),
                cfg.block.heads,
                cfg.block.dim_head,
                dim,
            )?;
            entries.push(planned_verbatim(bag, &key("norm1.weight"), &[dim])?);
            entries.push(planned_verbatim(bag, &key("norm2.weight"), &[dim])?);
            entries.push(qkv_weight);
            entries.push(qkv_bias);
            entries.push(planned_scaled(
                bag,
                &key("attn.to_out.weight"),
                &[dim, inner],
                &key("scale1"),
                dim,
                inner,
            )?);
            entries.push(planned_scaled(
                bag,
                &key("attn.to_out.bias"),
                &[dim],
                &key("scale1"),
                dim,
                1,
            )?);
            entries.push(planned_verbatim(
                bag,
                &key("ff.w1.weight"),
                &[2 * ff_inner, dim],
            )?);
            entries.push(planned_verbatim(bag, &key("ff.w1.bias"), &[2 * ff_inner])?);
            entries.push(planned_scaled(
                bag,
                &key("ff.w2.weight"),
                &[dim, ff_inner],
                &key("scale2"),
                dim,
                ff_inner,
            )?);
            entries.push(planned_scaled(
                bag,
                &key("ff.w2.bias"),
                &[dim],
                &key("scale2"),
                dim,
                1,
            )?);
        }

        Ok(DecoderWeightPlan { entries })
    }

    /// The planned tensors, in build order.
    pub fn entries(&self) -> &[PlannedWeight] {
        &self.entries
    }

    /// One planned tensor by key.
    pub fn get(&self, name: &str) -> Option<&PlannedWeight> {
        self.entries.iter().find(|entry| entry.name == name)
    }

    /// How many device buffers the table will hold.
    pub fn tensor_count(&self) -> usize {
        self.entries.len()
    }

    /// The resident byte count at bf16 (two bytes per planned value).
    pub fn resident_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|entry| entry.values.len() * 2)
            .sum::<usize>()
    }

    /// `name bf16 rows x cols bytes` per planned tensor, for a lease's reconciliation
    /// print.
    pub fn describe(&self) -> String {
        let mut out = format!(
            "Vit3dDecoderDeviceWeights tensors={} resident_bytes={}\n",
            self.tensor_count(),
            self.resident_bytes()
        );
        for entry in &self.entries {
            out.push_str(&format!(
                "  {} {} {}x{} {} bytes\n",
                entry.name,
                VIT3D_DEVICE_WEIGHT_DTYPE,
                entry.rows,
                entry.cols,
                entry.values.len() * 2
            ));
        }
        out
    }
}

/// One uploaded tensor's metadata, for [`DeviceWeights::describe`].
pub struct WeightEntry {
    /// The host tensor name.
    pub name: String,
    /// `"bf16"` (the decoder has no other stream dtype).
    pub dtype: &'static str,
    /// Logical row count (1 for a vector).
    pub rows: usize,
    /// Logical column count.
    pub cols: usize,
    /// Resident bytes.
    pub bytes: usize,
}

/// One decoder block's device weights.
pub struct DeviceBlockWeights {
    /// `transformer_blocks.<i>.norm1.weight`, `[dim]`, bf16.
    pub norm1_weight_bf16: DeviceBuf,
    /// `transformer_blocks.<i>.norm2.weight`, `[dim]`, bf16.
    pub norm2_weight_bf16: DeviceBuf,
    /// `transformer_blocks.<i>.attn.to_qkv.weight`, `[3*inner, dim]`, bf16, F1-folded.
    pub to_qkv_weight_bf16: DeviceBuf,
    /// `transformer_blocks.<i>.attn.to_qkv.bias`, `[3*inner]`, bf16, F1-folded.
    pub to_qkv_bias_bf16: DeviceBuf,
    /// `transformer_blocks.<i>.attn.to_out.weight`, `[dim, inner]`, bf16, F2-folded.
    pub to_out_weight_bf16: DeviceBuf,
    /// `transformer_blocks.<i>.attn.to_out.bias`, `[dim]`, bf16, F2-folded.
    pub to_out_bias_bf16: DeviceBuf,
    /// `transformer_blocks.<i>.ff.w1.weight`, `[2*ff_inner, dim]`, bf16.
    pub ff_w1_weight_bf16: DeviceBuf,
    /// `transformer_blocks.<i>.ff.w1.bias`, `[2*ff_inner]`, bf16.
    pub ff_w1_bias_bf16: DeviceBuf,
    /// `transformer_blocks.<i>.ff.w2.weight`, `[dim, ff_inner]`, bf16, F2-folded.
    pub ff_w2_weight_bf16: DeviceBuf,
    /// `transformer_blocks.<i>.ff.w2.bias`, `[dim]`, bf16, F2-folded.
    pub ff_w2_bias_bf16: DeviceBuf,
}

/// The device-resident copy of the ViT3D decoder's weight table.
pub struct DeviceWeights {
    /// `x_embedder.weight`, `[dim, in_channels]`, bf16.
    pub x_embedder_weight_bf16: DeviceBuf,
    /// `x_embedder.bias`, `[dim]`, bf16.
    pub x_embedder_bias_bf16: DeviceBuf,
    /// `register_tokens`, `[num_register_tokens, dim]`, bf16.
    pub register_tokens_bf16: DeviceBuf,
    /// `norm_out.weight`, `[dim]`, bf16.
    pub norm_out_weight_bf16: DeviceBuf,
    /// `norm_out.bias`, `[dim]`, bf16.
    pub norm_out_bias_bf16: DeviceBuf,
    /// `proj_out.weight`, `[patch_dim, dim]`, bf16.
    pub proj_out_weight_bf16: DeviceBuf,
    /// `proj_out.bias`, `[patch_dim]`, bf16.
    pub proj_out_bias_bf16: DeviceBuf,
    /// `transformer_blocks.<i>`.
    pub blocks: Vec<DeviceBlockWeights>,
    /// One entry per uploaded buffer, for the reconciliation print.
    entries: Vec<WeightEntry>,
}

/// The minimal device surface the upload needs: allocate a buffer and copy bytes into
/// it.
///
/// [`Ops`] is the only production implementation. The trait exists so the NO-CUDA path
/// can be exercised on a host with no device at all ([`RefusalBackend`]), the same shape
/// `mxh3_kernels::ops` uses for its two `Ops` cfg branches.
pub trait DeviceBackend {
    /// Allocate `bytes` of device memory. The no-CUDA backend refuses HERE, by name.
    fn alloc(&self, bytes: usize) -> Result<DeviceBuf, String>;
    /// Copy `src` into `dst`.
    fn upload(&self, dst: &DeviceBuf, src: &[u8]) -> Result<(), String>;
}

impl DeviceBackend for Ops {
    fn alloc(&self, bytes: usize) -> Result<DeviceBuf, String> {
        Ops::alloc(self, bytes)
    }

    fn upload(&self, dst: &DeviceBuf, src: &[u8]) -> Result<(), String> {
        Ops::upload(self, dst, src)
    }
}

/// A backend that refuses every operation with ONE named reason.
///
/// This is the stand-in for the declarations-only `Ops`: it lets the "no CUDA backend"
/// refusal be tested, and its counters prove the table fails at the FIRST allocation
/// rather than half-building. It never hands out a buffer, so it never needs a device.
pub struct RefusalBackend {
    reason: String,
    alloc_attempts: Cell<usize>,
    upload_attempts: Cell<usize>,
}

impl RefusalBackend {
    /// A backend refusing with `reason` (use
    /// `mxh3_kernels::ops::NO_BACKEND_REASON` for the real no-CUDA message).
    pub fn new(reason: impl Into<String>) -> RefusalBackend {
        RefusalBackend {
            reason: reason.into(),
            alloc_attempts: Cell::new(0),
            upload_attempts: Cell::new(0),
        }
    }

    /// How many allocations were attempted before the table gave up.
    pub fn alloc_attempts(&self) -> usize {
        self.alloc_attempts.get()
    }

    /// How many uploads were attempted before the table gave up.
    pub fn upload_attempts(&self) -> usize {
        self.upload_attempts.get()
    }
}

impl DeviceBackend for RefusalBackend {
    fn alloc(&self, _bytes: usize) -> Result<DeviceBuf, String> {
        self.alloc_attempts.set(self.alloc_attempts.get() + 1);
        Err(self.reason.clone())
    }

    fn upload(&self, _dst: &DeviceBuf, _src: &[u8]) -> Result<(), String> {
        self.upload_attempts.set(self.upload_attempts.get() + 1);
        Err(self.reason.clone())
    }
}

impl DeviceWeights {
    /// Upload every device-used tensor of the decoder's host bag once.
    pub fn upload(
        ops: &Ops,
        cfg: &VideoVaeDecoderCfg,
        bag: &TensorBag,
    ) -> Result<DeviceWeights, String> {
        DeviceWeights::upload_with(ops, cfg, bag)
    }

    /// The upload against any [`DeviceBackend`].
    ///
    /// The plan is built (and every host-side refusal raised) BEFORE the first
    /// allocation, so a bad bag costs no device memory. If an allocation or upload
    /// fails, the function returns `Err` and the buffers already created are dropped
    /// with it -- a failed table is never handed back half-built.
    pub fn upload_with<B: DeviceBackend>(
        backend: &B,
        cfg: &VideoVaeDecoderCfg,
        bag: &TensorBag,
    ) -> Result<DeviceWeights, String> {
        let plan = DecoderWeightPlan::build(cfg, bag)?;
        let mut buffers: BTreeMap<String, DeviceBuf> = BTreeMap::new();
        let mut entries: Vec<WeightEntry> = Vec::with_capacity(plan.tensor_count());
        for planned in plan.entries() {
            let bytes = host_bf16_bytes(&planned.values);
            let buffer = backend.alloc(bytes.len()).map_err(|reason| {
                format!(
                    "{REFUSAL_PREFIX}: {}: mxh3_ops_alloc: {reason}",
                    planned.name
                )
            })?;
            backend.upload(&buffer, &bytes).map_err(|reason| {
                format!(
                    "{REFUSAL_PREFIX}: {}: mxh3_ops_upload: {reason}",
                    planned.name
                )
            })?;
            entries.push(WeightEntry {
                name: planned.name.clone(),
                dtype: VIT3D_DEVICE_WEIGHT_DTYPE,
                rows: planned.rows,
                cols: planned.cols,
                bytes: bytes.len(),
            });
            buffers.insert(planned.name.clone(), buffer);
        }

        let mut take = |name: &str| -> Result<DeviceBuf, String> {
            buffers.remove(name).ok_or_else(|| {
                format!("{REFUSAL_PREFIX}: internal: no planned buffer named {name}")
            })
        };
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for layer in 0..cfg.num_layers {
            let prefix = format!("transformer_blocks.{layer}");
            let key = |suffix: &str| format!("{prefix}.{suffix}");
            blocks.push(DeviceBlockWeights {
                norm1_weight_bf16: take(&key("norm1.weight"))?,
                norm2_weight_bf16: take(&key("norm2.weight"))?,
                to_qkv_weight_bf16: take(&key("attn.to_qkv.weight"))?,
                to_qkv_bias_bf16: take(&key("attn.to_qkv.bias"))?,
                to_out_weight_bf16: take(&key("attn.to_out.weight"))?,
                to_out_bias_bf16: take(&key("attn.to_out.bias"))?,
                ff_w1_weight_bf16: take(&key("ff.w1.weight"))?,
                ff_w1_bias_bf16: take(&key("ff.w1.bias"))?,
                ff_w2_weight_bf16: take(&key("ff.w2.weight"))?,
                ff_w2_bias_bf16: take(&key("ff.w2.bias"))?,
            });
        }
        let weights = DeviceWeights {
            x_embedder_weight_bf16: take("x_embedder.weight")?,
            x_embedder_bias_bf16: take("x_embedder.bias")?,
            register_tokens_bf16: take("register_tokens")?,
            norm_out_weight_bf16: take("norm_out.weight")?,
            norm_out_bias_bf16: take("norm_out.bias")?,
            proj_out_weight_bf16: take("proj_out.weight")?,
            proj_out_bias_bf16: take("proj_out.bias")?,
            blocks,
            entries,
        };
        if !buffers.is_empty() {
            return Err(format!(
                "{REFUSAL_PREFIX}: internal: {} planned buffer(s) were not consumed by the \
                 table: {:?}",
                buffers.len(),
                buffers.keys().collect::<Vec<_>>()
            ));
        }
        Ok(weights)
    }

    /// Sum of every resident buffer's bytes.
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
            "Vit3dDecoderDeviceWeights tensors={} resident_bytes={}\n",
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vae::weights::{video_vae_decoder_bag_for, VIDEO_VAE_DECODER};

    /// The bit-level comparison this lane's gate discipline requires: a mismatch count
    /// plus the first mismatching index and the two `to_bits` values there. `to_bits` is
    /// the comparison the contract pins, so +/-0.0 and distinct NaN payloads are
    /// distinguished rather than compared by `==`.
    fn bit_diff(got: &[f32], want: &[f32]) -> (usize, Option<(usize, u32, u32)>) {
        assert_eq!(got.len(), want.len(), "bit comparison needs equal lengths");
        let mut mismatches = 0usize;
        let mut first = None;
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            if a.to_bits() != b.to_bits() {
                mismatches += 1;
                if first.is_none() {
                    first = Some((i, a.to_bits(), b.to_bits()));
                }
            }
        }
        (mismatches, first)
    }

    /// A cheap whole-buffer fingerprint (FNV-1a 64 over the little-endian f32 bits), so a
    /// log line shows that the BYTES moved rather than only that a boolean went false.
    fn fnv1a64(values: &[f32]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for value in values {
            for byte in value.to_bits().to_le_bytes() {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        hash
    }

    fn reduced_bag() -> TensorBag {
        video_vae_decoder_bag_for(&VIDEO_VAE_DECODER).expect("decoder bag")
    }

    /// The fold functions applied DIRECTLY to the host tensors are the reference; the
    /// plan must equal them bit for bit, and the tensors no fold touches must pass
    /// through unchanged.
    #[test]
    fn plan_folds_the_decoder_tables_bit_for_bit_against_the_fold_functions() {
        let cfg = VIDEO_VAE_DECODER;
        let bag = reduced_bag();
        let plan = DecoderWeightPlan::build(&cfg, &bag).expect("plan");
        assert_eq!(
            plan.tensor_count(),
            7 + cfg.num_layers * 10,
            "seven globals plus ten tensors per block (the two scale vectors are baked in)"
        );
        assert_eq!(
            plan.tensor_count(),
            bag.len() - cfg.num_layers * 2,
            "the only tensors dropped from the bag are the two scale vectors per block"
        );
        for layer in 0..cfg.num_layers {
            assert!(
                plan.get(&format!("transformer_blocks.{layer}.scale1"))
                    .is_none(),
                "scale1 must be baked into the weights, never uploaded"
            );
            assert!(
                plan.get(&format!("transformer_blocks.{layer}.scale2"))
                    .is_none(),
                "scale2 must be baked into the weights, never uploaded"
            );
        }

        let dim = cfg.block.dim;
        let inner = cfg.block.heads * cfg.block.dim_head;
        let ff_inner = cfg.block.ff_inner;
        let mut mismatches = 0usize;
        let mut first: Option<(String, usize, u32, u32)> = None;
        let mut compare = |name: &str, got: &[f32], want: &[f32]| {
            let (count, first_diff) = bit_diff(got, want);
            mismatches += count;
            if let Some((index, got_bits, want_bits)) = first_diff {
                if first.is_none() {
                    first = Some((name.to_string(), index, got_bits, want_bits));
                }
            }
        };

        // The seven globals and the per-block norms / ff.w1 carry no fold.
        for name in [
            "x_embedder.weight",
            "x_embedder.bias",
            "register_tokens",
            "norm_out.weight",
            "norm_out.bias",
            "proj_out.weight",
            "proj_out.bias",
        ] {
            let host = bag.get(name).expect("global").data();
            let planned = &plan.get(name).expect("planned global").values;
            compare(name, planned, host);
        }

        for layer in 0..cfg.num_layers {
            let prefix = format!("transformer_blocks.{layer}");
            let key = |suffix: &str| format!("{prefix}.{suffix}");

            // F1: the section-order row permutation.
            let (qkv_w, qkv_b) = fold_qkv_rows_interleaved_to_sections(
                bag.get(&key("attn.to_qkv.weight")).unwrap().data(),
                bag.get(&key("attn.to_qkv.bias")).unwrap().data(),
                cfg.block.heads,
                cfg.block.dim_head,
            )
            .expect("F1 reference");
            compare(
                &key("attn.to_qkv.weight"),
                &plan.get(&key("attn.to_qkv.weight")).unwrap().values,
                &qkv_w,
            );
            compare(
                &key("attn.to_qkv.bias"),
                &plan.get(&key("attn.to_qkv.bias")).unwrap().values,
                &qkv_b,
            );

            // F2: weight rows AND the bias, each with the block's own scale.
            let scale1 = bag.get(&key("scale1")).unwrap().data();
            let scale2 = bag.get(&key("scale2")).unwrap().data();
            let to_out_w = fold_channel_scale_into_rows(
                bag.get(&key("attn.to_out.weight")).unwrap().data(),
                scale1,
                dim,
                inner,
            )
            .expect("F2 to_out weight reference");
            let to_out_b = fold_channel_scale_into_rows(
                bag.get(&key("attn.to_out.bias")).unwrap().data(),
                scale1,
                dim,
                1,
            )
            .expect("F2 to_out bias reference");
            let w2_w = fold_channel_scale_into_rows(
                bag.get(&key("ff.w2.weight")).unwrap().data(),
                scale2,
                dim,
                ff_inner,
            )
            .expect("F2 ff.w2 weight reference");
            let w2_b = fold_channel_scale_into_rows(
                bag.get(&key("ff.w2.bias")).unwrap().data(),
                scale2,
                dim,
                1,
            )
            .expect("F2 ff.w2 bias reference");
            compare(
                &key("attn.to_out.weight"),
                &plan.get(&key("attn.to_out.weight")).unwrap().values,
                &to_out_w,
            );
            compare(
                &key("attn.to_out.bias"),
                &plan.get(&key("attn.to_out.bias")).unwrap().values,
                &to_out_b,
            );
            compare(
                &key("ff.w2.weight"),
                &plan.get(&key("ff.w2.weight")).unwrap().values,
                &w2_w,
            );
            compare(
                &key("ff.w2.bias"),
                &plan.get(&key("ff.w2.bias")).unwrap().values,
                &w2_b,
            );

            // Untouched tensors pass through byte for byte.
            compare(
                &key("norm1.weight"),
                &plan.get(&key("norm1.weight")).unwrap().values,
                bag.get(&key("norm1.weight")).unwrap().data(),
            );
            compare(
                &key("norm2.weight"),
                &plan.get(&key("norm2.weight")).unwrap().values,
                bag.get(&key("norm2.weight")).unwrap().data(),
            );
            compare(
                &key("ff.w1.weight"),
                &plan.get(&key("ff.w1.weight")).unwrap().values,
                bag.get(&key("ff.w1.weight")).unwrap().data(),
            );
            compare(
                &key("ff.w1.bias"),
                &plan.get(&key("ff.w1.bias")).unwrap().values,
                bag.get(&key("ff.w1.bias")).unwrap().data(),
            );
        }

        println!(
            "PLAN folds: tensors={} bit_mismatches={} first={:?}",
            plan.tensor_count(),
            mismatches,
            first
        );
        assert_eq!(
            mismatches, 0,
            "the plan must equal the fold functions applied directly to the host tensors, \
             bit for bit (first mismatch {first:?})"
        );
    }

    /// PINS THE BIAS FOLD.
    ///
    /// The host computes `(x . W^T + b) * s`; the device path needs `(x . (W*s)^T + b*s)`.
    /// Uploading the bias UNSCALED is the exact regression the P6.2 step 3a arm A caught
    /// (a relative gap of 1.14, a first-order error). This test is written so that
    /// regression makes it FAIL: it asserts both that the planned bias is `b[o]*s[o]` and
    /// that it DIFFERS from the unfolded `b`.
    #[test]
    fn folded_to_out_and_ff_w2_biases_are_scaled_and_differ_from_the_unfolded_bias() {
        let cfg = VIDEO_VAE_DECODER;
        let bag = reduced_bag();
        let plan = DecoderWeightPlan::build(&cfg, &bag).expect("plan");
        let mut product_mismatches = 0usize;
        let mut unchanged = 0usize;
        for layer in 0..cfg.num_layers {
            let prefix = format!("transformer_blocks.{layer}");
            for (bias_suffix, scale_suffix) in
                [(".attn.to_out.bias", ".scale1"), (".ff.w2.bias", ".scale2")]
            {
                let name = format!("{prefix}{bias_suffix}");
                let scale_name = format!("{prefix}{scale_suffix}");
                let bias = bag.get(&name).unwrap().data();
                let scale = bag.get(&scale_name).unwrap().data();
                let folded = &plan.get(&name).unwrap().values;
                assert_eq!(folded.len(), bias.len(), "{name}: the bias width must hold");
                for o in 0..bias.len() {
                    if folded[o].to_bits() != (bias[o] * scale[o]).to_bits() {
                        product_mismatches += 1;
                    }
                }
                let (diff, _) = bit_diff(folded, bias);
                if diff == 0 {
                    unchanged += 1;
                }
                println!(
                    "BIAS FOLD {name}: out_features={} scale={scale_name} \
                     product_mismatches={} folded_vs_unfolded_bit_diff={diff} \
                     folded_fnv={:016x} unfolded_fnv={:016x}",
                    bias.len(),
                    product_mismatches,
                    fnv1a64(folded),
                    fnv1a64(bias)
                );
            }
        }
        assert_eq!(
            product_mismatches, 0,
            "the planned bias must be exactly b[o]*s[o]; an unfolded bias (the regression) \
             shows up here"
        );
        assert_eq!(
            unchanged, 0,
            "the planned bias must DIFFER from the unfolded bias -- if it does not, the \
             bias was uploaded unscaled (the arm A regression)"
        );
    }

    /// F1's effect is present: the folded qkv rows are a PERMUTATION of the host rows
    /// (every folded row is bit-identical to some host row), not a scaled or otherwise
    /// arithmetic copy, and the permutation is not the identity.
    #[test]
    fn folded_qkv_rows_are_a_permutation_of_the_host_rows_not_a_scaled_copy() {
        let cfg = VIDEO_VAE_DECODER;
        let bag = reduced_bag();
        let plan = DecoderWeightPlan::build(&cfg, &bag).expect("plan");
        let inner = cfg.block.heads * cfg.block.dim_head;
        let dim = cfg.block.dim;
        for layer in 0..cfg.num_layers {
            let name = format!("transformer_blocks.{layer}.attn.to_qkv.weight");
            let host = bag.get(&name).unwrap().data();
            let folded = &plan.get(&name).unwrap().values;
            let out_features = 3 * inner;
            assert_eq!(folded.len(), out_features * dim);

            let rows = |values: &[f32]| -> Vec<Vec<u32>> {
                values
                    .chunks_exact(dim)
                    .map(|row| row.iter().map(|value| value.to_bits()).collect())
                    .collect()
            };
            let mut host_rows = rows(host);
            let mut folded_rows = rows(folded);
            host_rows.sort();
            folded_rows.sort();
            assert_eq!(
                host_rows, folded_rows,
                "{name}: the folded rows must be a permutation of the host rows, not a \
                 scaled or otherwise arithmetic copy"
            );
            let moved = (0..out_features)
                .filter(|&row| {
                    folded[row * dim..(row + 1) * dim] != host[row * dim..(row + 1) * dim]
                })
                .count();
            println!(
                "F1 PERMUTATION {name}: out_features={out_features} rows_moved={moved} \
                 folded_rows_multiset=host_rows_multiset=true"
            );
            assert!(
                moved > 0,
                "{name}: the section fold must move rows; an identity permutation here would \
                 make the structural assertion vacuous"
            );
        }
    }

    /// With no CUDA backend the table must fail by name at the FIRST allocation, not
    /// half-build. `RefusalBackend` stands in for the declarations-only `Ops`; the real
    /// env's own refusal is printed by the sibling test below.
    #[test]
    fn refusal_backend_fails_the_table_by_name_before_any_half_built_upload() {
        let cfg = VIDEO_VAE_DECODER;
        let bag = reduced_bag();
        let backend = RefusalBackend::new(mxh3_kernels::ops::NO_BACKEND_REASON);
        let err = match DeviceWeights::upload_with(&backend, &cfg, &bag) {
            Ok(_) => panic!("the refusal backend must never produce a table"),
            Err(reason) => reason,
        };
        println!("REFUSAL backend error: {err}");
        assert!(
            err.contains(mxh3_kernels::ops::NO_BACKEND_REASON),
            "the no-CUDA refusal must carry the backend's named reason, got: {err}"
        );
        assert!(
            err.contains("x_embedder.weight") && err.contains("mxh3_ops_alloc"),
            "the first refusal must name the tensor and the failing call, got: {err}"
        );
        assert_eq!(
            backend.alloc_attempts(),
            1,
            "the table must give up at the FIRST allocation rather than half-build"
        );
        assert_eq!(
            backend.upload_attempts(),
            0,
            "no bytes may move once allocation has failed"
        );
    }

    /// The environment's own no-CUDA path, reported rather than asserted: on a
    /// declarations-only build (IG_NO_CUDA / no nvcc) `Ops::open` refuses by name, which
    /// is the reason `DeviceWeights::upload` can never see a backend in that build.
    #[test]
    fn the_real_ops_backend_reports_a_named_reason_when_there_is_no_cuda() {
        match Ops::open(0) {
            Ok(_) => println!(
                "MXH3 BACKEND: cuda (Ops::open(0) succeeded, so the no-CUDA arm does not apply \
                 on this host)"
            ),
            Err(reason) => {
                println!("MXH3 BACKEND: {reason}");
                assert!(
                    reason.contains("no CUDA backend"),
                    "the no-CUDA refusal must be named, got: {reason}"
                );
            }
        }
    }

    /// Shape and length disagreements are named refusals, never a truncation or an
    /// index panic.
    #[test]
    fn shape_and_length_disagreements_are_named_refusals() {
        let cfg = VIDEO_VAE_DECODER;

        // (a) A payload one element short, fed to the validator directly.
        let err = checked_tensor_shape("probe", &[2, 3], 5, &[2, 3]).unwrap_err();
        println!("REFUSAL short payload: {err}");
        assert!(err.contains("probe") && err.contains('5') && err.contains('6'));

        // (b) A same-numel reshape: the axes disagree with the graph's expectation.
        let mut bag = reduced_bag();
        bag.reshape("x_embedder.weight", &[cfg.block.dim * cfg.in_channels])
            .expect("the reshape only moves axes");
        let err = DecoderWeightPlan::build(&cfg, &bag).unwrap_err();
        println!("REFUSAL reshaped axes: {err}");
        assert!(err.contains("x_embedder.weight") && err.contains("declares shape"));

        // (c) A bag drawn at a different block geometry.
        let mut other = VIDEO_VAE_DECODER;
        other.block.dim = 32;
        let other_bag = video_vae_decoder_bag_for(&other).expect("other bag");
        let err = DecoderWeightPlan::build(&cfg, &other_bag).unwrap_err();
        println!("REFUSAL cross-geometry bag: {err}");
        assert!(err.contains("x_embedder.weight") && err.contains("declares shape"));

        // (d) A missing tensor is named too.
        let mut missing = TensorBag::new();
        missing
            .insert(
                "x_embedder.bias",
                &[cfg.block.dim],
                vec![0.0; cfg.block.dim],
            )
            .unwrap();
        let err = DecoderWeightPlan::build(&cfg, &missing).unwrap_err();
        println!("REFUSAL missing tensor: {err}");
        assert!(err.contains("x_embedder.weight") && err.contains("not found"));
    }

    /// The plan's resident byte count is the bf16 size of every planned value, and it
    /// agrees with what the upload reports for the same bag.
    #[test]
    fn resident_bytes_is_the_bf16_size_of_the_plan() {
        let cfg = VIDEO_VAE_DECODER;
        let bag = reduced_bag();
        let plan = DecoderWeightPlan::build(&cfg, &bag).expect("plan");
        let expected: usize = plan
            .entries()
            .iter()
            .map(|entry| entry.values.len() * 2)
            .sum();
        assert_eq!(plan.resident_bytes(), expected);
        let described = plan.describe();
        println!("{described}");
        assert!(described.contains("Vit3dDecoderDeviceWeights tensors="));
        assert!(described.contains("x_embedder.weight bf16"));
    }
}
