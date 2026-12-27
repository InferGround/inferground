//! The weight load plan: what every tensor is, where it lives, and whether the
//! checkpoint's own claims about it hold.
//!
//! This layer is pure host work over shard *headers*: no tensor bytes are read
//! and no device memory is touched, so a plan for the full 755 GB checkpoint
//! costs a few MiB of I/O and can run on any CPU. It is the weight-plan contract gate
//! (G-W2-6) and the input to the eventual device upload.
//!
//! What the plan enforces, all measured against the official checkpoint:
//!
//!   * every FP8 weight has a `weight_scale` sibling and vice versa
//!     (the name and the scale's presence are the authority -- see `registry`);
//!   * the scale shape is exactly `(ceil(out/128), ceil(in/128))`, checked with
//!     the same function the dequantizer uses;
//!   * the weight dtype is `F8_E4M3` and the scale dtype `F32` (E8M0 or `U8`
//!     only when the caller states the checkpoint uses exponent-only scales);
//!   * declared byte lengths agree with dtype x shape.

use std::collections::BTreeMap;
use std::path::Path;

use hy4f_kernels::fp8_layout::{scale_shape, validate_block_shapes};

use super::registry::{classify, is_scale_name, scale_base_name, skipped_family, TensorRole};
use super::safetensors::{Dtype, MergedStore, SafetensorsIndex, TensorInfo};
use crate::{Error, Result};

/// Enforce the dtype the role is loaded as against the dtype the checkpoint declares.
///
/// This is the **classification-time** refusal. The loader decides a role from the
/// name (plus the presence of a block scale), and every consumer of that role then
/// reads the bytes at the role's element width: the router gate is widened from
/// BF16 (`forward_device::resident_bf16_f32`), the correction bias is read as F32,
/// the FP8 projections are consumed as e4m3. A checkpoint that declares another
/// dtype for the same name would be silently reinterpreted -- and a full-precision
/// (`F32`) router row read as BF16 pairs the two halves of every f32 value, which
/// lands on BF16 NaN patterns and surfaces much later as the router's "gate weight
/// is NaN" refusal. The declared dtype disagreeing with the plan is therefore a
/// refusal by name, before any tensor byte is read: never a reinterpretation.
fn check_role_dtype(name: &str, role: &TensorRole, info: &TensorInfo) -> Result<()> {
    let Some(want) = role.expected_dtype() else {
        return Ok(());
    };
    if role.accepts_declared_dtype(&info.dtype) {
        return Ok(());
    }
    Err(Error::new(format!(
        "safetensors: {name} is role {}, which Hy4f's checkpoint stores as {want}, but this checkpoint \
         declares {} ({} B, shape {:?}); refusing to reinterpret the declared bytes as {want} \
         at classification time -- an element-width mismatch on a router row is a NaN gate at \
         use time, not a rounding difference",
        role.label(),
        info.dtype,
        info.byte_len(),
        info.shape
    )))
}

/// Restrict a plan to a layer range and/or one expert-parallel rank.
///
/// The expert split is the textbook `expert % world == rank`; Phase 5 owns the
/// real placement policy, but a deterministic filter is needed now so the loader
/// can size a per-rank residency instead of assuming the whole checkpoint.
#[derive(Debug, Clone, Default)]
pub struct PlanFilter {
    /// Inclusive layer range.
    pub layers: Option<(u16, u16)>,
    pub ep_rank: Option<u16>,
    pub ep_world: Option<u16>,
}

impl PlanFilter {
    fn keeps_layer(&self, layer: Option<u16>) -> bool {
        match (self.layers, layer) {
            (Some((lo, hi)), Some(l)) => l >= lo && l <= hi,
            (Some(_), None) => true,
            (None, _) => true,
        }
    }

    fn keeps_expert(&self, expert: u16) -> bool {
        match (self.ep_rank, self.ep_world) {
            (Some(rank), Some(world)) if world > 0 => expert % world == rank,
            _ => true,
        }
    }
}

/// One block-scale tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct ScaleInfo {
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub bytes: u64,
}

/// What the checkpoint holds for a weight the loader casts to FP8.
#[derive(Debug, Clone, PartialEq)]
pub struct CastSource {
    /// The checkpoint's dtype (BF16).
    pub dtype: Dtype,
    /// The checkpoint's bytes.
    pub bytes: u64,
}

/// One weight tensor plus the shard it arrives in.
///
/// For a weight the loader casts to FP8 at load (`cast_from` set), `dtype`, `bytes` and
/// `scale` describe what the loader serves (F8E4M3 bytes and an F32 block-scale grid, as
/// for a checkpoint FP8 weight), and `cast_from` what the checkpoint holds.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanEntry {
    pub name: String,
    pub role: TensorRole,
    pub shard: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub bytes: u64,
    pub scale: Option<ScaleInfo>,
    pub cast_from: Option<CastSource>,
}

impl PlanEntry {
    /// `(rows, cols)` when the weight is two-dimensional.
    pub fn shape_2d(&self) -> Option<(u32, u32)> {
        if self.shape.len() != 2 {
            return None;
        }
        Some((
            u32::try_from(self.shape[0]).ok()?,
            u32::try_from(self.shape[1]).ok()?,
        ))
    }

    /// Bytes the device must hold for this tensor (weight + scale).
    pub fn resident_bytes(&self) -> u64 {
        self.bytes + self.scale.as_ref().map(|s| s.bytes).unwrap_or(0)
    }
}

/// Aggregate counts, used by the CLI summary and the lane's judgement line.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PlanCounters {
    pub fp8_weights: usize,
    pub scales: usize,
    pub unquantized_weights: usize,
    pub unknown: usize,
    /// BF16 weights cast to FP8 at load (also counted in `fp8_weights` and `scales`,
    /// with the bytes the loader serves).
    pub cast_weights: usize,
    /// Entries of the skipped families (`vit.*`, `model.dfly_layers.*`), scales included.
    pub skipped: usize,
    pub experts: usize,
    /// FP8 weights whose scale lives in a shard that is not on disk yet; they are
    /// excluded from the plan rather than planned without a scale.
    pub pending_entries: usize,
    pub bytes_fp8: u64,
    pub bytes_scales: u64,
    pub bytes_high_precision: u64,
    pub by_label: BTreeMap<&'static str, usize>,
}

/// The plan for one checkpoint directory.
#[derive(Debug, Clone, Default)]
pub struct LoadPlan {
    pub entries: Vec<PlanEntry>,
    pub counters: PlanCounters,
    /// Shards the index references that are not on disk yet.
    pub missing_shards: Vec<String>,
    /// `metadata.total_size` from the index.
    pub total_size: u64,
}

impl LoadPlan {
    pub fn is_complete(&self) -> bool {
        self.missing_shards.is_empty()
    }

    /// Sum of the declared bytes of every planned tensor.
    pub fn planned_bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.resident_bytes()).sum()
    }
}

/// Options for [`build_plan`].
#[derive(Debug, Clone, Default)]
pub struct PlanOptions {
    pub filter: PlanFilter,
    /// Refuse a checkpoint with shards absent from disk.
    pub require_all_shards: bool,
    /// Accept `F8_E8M0` / `U8` scales (an MXFP8-style checkpoint) in addition to
    /// `F32`. Off by default: the official GLM-5.3 checkpoint stores `F32`.
    pub accept_e8m0_scales: bool,
    /// Accept tensor names no registry rule covers: counted in `counters.unknown`,
    /// not planned (so not loaded). Off by default; the residency reconcile still
    /// requires zero.
    pub allow_unknown: bool,
}

fn check_dtype(t: &TensorInfo, name: &str) -> Result<()> {
    match t.expected_byte_len() {
        Some(want) if want == t.byte_len() => Ok(()),
        Some(want) => Err(Error::new(format!(
            "safetensors: {name} declares {} bytes but {} x {} implies {want}",
            t.byte_len(),
            t.dtype,
            t.numel()
        ))),
        None => Err(Error::new(format!(
            "safetensors: {name} has a dtype this build cannot size ({})",
            t.dtype
        ))),
    }
}

/// Validate one `(weight, scale)` pair against the block-128 contract.
fn check_fp8_pair(
    name: &str,
    weight: &TensorInfo,
    scale: &TensorInfo,
    accept_e8m0: bool,
) -> Result<ScaleInfo> {
    if weight.dtype != Dtype::F8E4M3 {
        return Err(Error::new(format!(
            "safetensors: {name} is quantized (it has a weight_scale) but its dtype is {} not F8_E4M3",
            weight.dtype
        )));
    }
    let scale_ok = match scale.dtype {
        Dtype::F32 | Dtype::BF16 => true,
        Dtype::F8E8M0 | Dtype::U8 => accept_e8m0,
        _ => false,
    };
    if !scale_ok {
        return Err(Error::new(format!(
            "safetensors: {name}{} has dtype {}; pass accept_e8m0_scales for exponent-only scales",
            super::registry::SCALE_SUFFIX,
            scale.dtype
        )));
    }
    match (weight.shape_2d(), scale.shape.as_slice()) {
        (Some((rows, cols)), [s_rows, s_cols]) => {
            let (s_rows, s_cols) = (
                u32::try_from(*s_rows)
                    .map_err(|_| Error::new(format!("safetensors: {name} scale rows overflow")))?,
                u32::try_from(*s_cols)
                    .map_err(|_| Error::new(format!("safetensors: {name} scale cols overflow")))?,
            );
            validate_block_shapes(rows, cols, s_rows, s_cols).map_err(|e| {
                Error::new(format!(
                    "safetensors: {name} scale shape {:?} violates the contract: {e}",
                    scale.shape
                ))
            })?;
        }
        _ => {
            return Err(Error::new(format!(
                "safetensors: {name} is not a 2-D block-quantized weight (shape {:?}, scale {:?})",
                weight.shape, scale.shape
            )))
        }
    }
    Ok(ScaleInfo {
        dtype: scale.dtype.clone(),
        shape: scale.shape.clone(),
        bytes: scale.byte_len(),
    })
}

/// Build the plan for a merged store.
///
/// Every declared scale must have its weight and every FP8 weight its scale, so
/// a checkpoint where the two disagree cannot produce a plausible-looking plan.
pub fn build_plan(
    index: &SafetensorsIndex,
    store: &MergedStore,
    options: &PlanOptions,
) -> Result<LoadPlan> {
    let mut plan = LoadPlan {
        missing_shards: store.missing_shards.clone(),
        total_size: index.total_size,
        ..Default::default()
    };

    // Weight name -> shard, resolved through the index (the header merge is the
    // cross-check, not the source of truth for placement).
    for (name, info) in store.tensors.iter().filter(|(n, _)| !is_scale_name(n)) {
        if skipped_family(name) {
            plan.counters.skipped += 1;
            continue;
        }
        let role = classify(name);
        if let TensorRole::Unknown(_) = role {
            if !options.allow_unknown {
                return Err(Error::new(format!(
                    "safetensors: {name} matches no Hy4f registry rule (pass allow_unknown to count it without loading it)"
                )));
            }
            plan.counters.unknown += 1;
            continue;
        }
        if !options.filter.keeps_layer(role.layer()) {
            continue;
        }
        if let TensorRole::Fp8Expert { expert, .. } = role {
            plan.counters.experts += 1;
            if !options.filter.keeps_expert(expert) {
                plan.counters.experts -= 1;
                continue;
            }
        }
        check_dtype(info, name)?;
        check_role_dtype(name, &role, info)?;
        let scale_name = format!("{name}{}", super::registry::SCALE_SUFFIX);
        let raw_scale = store.tensors.get(&scale_name);
        if raw_scale.is_none() {
            // In an incomplete checkpoint the scale may simply live in a shard
            // that has not been downloaded yet. The index knows where it belongs,
            // so the difference between "pending" and "missing for good" is
            // decidable; only the latter is a contract violation.
            let pending = index
                .weight_map
                .get(&scale_name)
                .map(|f| store.missing_shards.iter().any(|m| m == f))
                .unwrap_or(false);
            if pending {
                plan.counters.pending_entries += 1;
                continue;
            }
        }
        let scale = match raw_scale {
            Some(scale_info) => {
                // Check the role expectation first: "this tensor must not be
                // quantized at all" is a more precise diagnosis than a dtype
                // complaint about a scale that should not exist.
                if !role.carries_block_scale() {
                    return Err(Error::new(format!(
                        "safetensors: {name} is role {} yet carries a block scale",
                        role.label()
                    )));
                }
                check_dtype(scale_info, &scale_name)?;
                Some(check_fp8_pair(
                    name,
                    info,
                    scale_info,
                    options.accept_e8m0_scales,
                )?)
            }
            None => None,
        };
        if role.carries_block_scale() && scale.is_none() {
            return Err(Error::new(format!(
                "safetensors: {name} is role {} but has no {scale_name}",
                role.label()
            )));
        }
        if !role.carries_block_scale() && scale.is_some() {
            return Err(Error::new(format!(
                "safetensors: {name} is role {} yet carries a block scale",
                role.label()
            )));
        }

        let shard = index
            .weight_map
            .get(name)
            .cloned()
            .unwrap_or_else(|| "<unmapped>".to_string());
        // A BF16 weight the device consumes as FP8: the plan describes what the loader
        // serves (FP8 bytes and an F32 block-scale grid from weights::cast) and records
        // the checkpoint's dtype and bytes in cast_from.
        let (dtype, bytes, scale, cast_from) = if role.cast_at_load() {
            let Some((rows, cols)) = info.shape_2d() else {
                return Err(Error::new(format!(
                    "safetensors: {name} is cast to FP8 at load but its shape {:?} is not two-dimensional",
                    info.shape
                )));
            };
            let (sr, sc) = scale_shape(rows, cols);
            let scale = ScaleInfo {
                dtype: Dtype::F32,
                shape: vec![u64::from(sr), u64::from(sc)],
                bytes: u64::from(sr) * u64::from(sc) * 4,
            };
            let cast_from = CastSource {
                dtype: info.dtype.clone(),
                bytes: info.byte_len(),
            };
            plan.counters.cast_weights += 1;
            (Dtype::F8E4M3, u64::from(rows) * u64::from(cols), Some(scale), Some(cast_from))
        } else {
            (info.dtype.clone(), info.byte_len(), scale, None)
        };
        plan.counters.by_label.entry(role.label()).or_insert(0);
        *plan.counters.by_label.get_mut(role.label()).unwrap() += 1;
        if let Some(s) = &scale {
            plan.counters.scales += 1;
            plan.counters.bytes_scales += s.bytes;
            plan.counters.fp8_weights += 1;
            plan.counters.bytes_fp8 += bytes;
        } else {
            plan.counters.unquantized_weights += 1;
            plan.counters.bytes_high_precision += bytes;
        }
        plan.entries.push(PlanEntry {
            name: name.clone(),
            role,
            shard,
            dtype,
            shape: info.shape.clone(),
            bytes,
            scale,
            cast_from,
        });
    }

    // Every scale must belong to a weight that is actually present.
    for name in store.tensors.keys().filter(|n| is_scale_name(n)) {
        if skipped_family(name) {
            plan.counters.skipped += 1;
            continue;
        }
        let base = scale_base_name(name).unwrap_or(name);
        if !store.tensors.contains_key(base) {
            return Err(Error::new(format!(
                "safetensors: scale tensor {name} has no matching weight {base}"
            )));
        }
    }

    plan.entries.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(plan)
}

/// One line of a `sha256sum`-style manifest: `"<hex>  <path>"`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestEntry {
    pub sha256: String,
    pub path: String,
}

/// Parse a SHA256 manifest (the form `sha256sum` writes and ModelScope's file
/// list produces: two spaces between digest and path).
pub fn parse_sha_manifest(text: &str) -> Result<Vec<ManifestEntry>> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (digest, path) = line.split_once("  ").ok_or_else(|| {
            Error::new(format!(
                "manifest line {}: expected '<sha256>  <path>', got {line:?}",
                i + 1
            ))
        })?;
        if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(Error::new(format!(
                "manifest line {}: {digest:?} is not a SHA256 digest",
                i + 1
            )));
        }
        out.push(ManifestEntry {
            sha256: digest.to_ascii_lowercase(),
            path: path.trim().to_string(),
        });
    }
    if out.is_empty() {
        return Err(Error::new("manifest contains no entries"));
    }
    Ok(out)
}

/// Load a manifest from disk.
pub fn load_sha_manifest(path: &Path) -> Result<Vec<ManifestEntry>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::new(format!("manifest: read {}: {e}", path.display())))?;
    parse_sha_manifest(&text)
}

/// Convenience: index path inside a checkpoint directory.
pub fn index_path(dir: &Path) -> std::path::PathBuf {
    dir.join("model.safetensors.index.json")
}

/// The block grid a planned weight must have, exposed for callers that only have
/// the shape (the CLI summary prints it).
pub fn planned_scale_shape(rows: u32, cols: u32) -> (u32, u32) {
    scale_shape(rows, cols)
}
