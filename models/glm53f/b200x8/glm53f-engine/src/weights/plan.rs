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
//!   * every FP8 weight has a `weight_scale_inv` sibling and vice versa
//!     (`modules_to_not_convert` is **not** the authority -- see `registry`);
//!   * the scale shape is exactly `(ceil(out/128), ceil(in/128))`, checked with
//!     the same function the dequantizer uses;
//!   * the weight dtype is `F8_E4M3` and the scale dtype `F32` (E8M0 or `U8`
//!     only when the caller states the checkpoint uses exponent-only scales);
//!   * declared byte lengths agree with dtype x shape.

use std::collections::BTreeMap;
use std::path::Path;

use glm53f_kernels::fp8_layout::{scale_shape, validate_block_shapes};

use super::registry::{
    classify, is_scale_name, scale_base_name, TensorRole, EXPECTED_NOT_CONVERT_GAP,
};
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
        "safetensors: {name} is role {} and the plan loads it as {want}, but the checkpoint \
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

/// One weight tensor plus the shard it arrives in.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanEntry {
    pub name: String,
    pub role: TensorRole,
    pub shard: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub bytes: u64,
    pub scale: Option<ScaleInfo>,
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
    /// Accept tensor names no registry rule covers (recorded, not loaded).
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
            "safetensors: {name} is quantized (it has a weight_scale_inv) but its dtype is {} not F8_E4M3",
            weight.dtype
        )));
    }
    let scale_ok = match scale.dtype {
        Dtype::F32 => true,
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
        let role = classify(name);
        if matches!(role, TensorRole::Vision) {
            // Vision weights are owned by glm53f-vit, not the text-trunk weight arena.
            continue;
        }
        if let TensorRole::Unknown(_) = role {
            if !options.allow_unknown {
                return Err(Error::new(format!(
                    "safetensors: {name} matches no GLM-5.3 registry rule (pass allow_unknown to record it)"
                )));
            }
            plan.counters.unknown += 1;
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
                if !role.is_fp8() {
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
        if role.is_fp8() && scale.is_none() {
            return Err(Error::new(format!(
                "safetensors: {name} is role {} but has no {scale_name}",
                role.label()
            )));
        }
        if !role.is_fp8() && scale.is_some() {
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
        plan.counters.by_label.entry(role.label()).or_insert(0);
        *plan.counters.by_label.get_mut(role.label()).unwrap() += 1;
        if let Some(s) = &scale {
            plan.counters.scales += 1;
            plan.counters.bytes_scales += s.bytes;
            plan.counters.fp8_weights += 1;
            plan.counters.bytes_fp8 += info.byte_len();
        } else {
            plan.counters.unquantized_weights += 1;
            plan.counters.bytes_high_precision += info.byte_len();
        }
        plan.entries.push(PlanEntry {
            name: name.clone(),
            role,
            shard,
            dtype: info.dtype.clone(),
            shape: info.shape.clone(),
            bytes: info.byte_len(),
            scale,
        });
    }

    // Every scale must belong to a weight that is actually present.
    for name in store.tensors.keys().filter(|n| is_scale_name(n)) {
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

/// Does one `modules_to_not_convert` entry cover this tensor name?
///
/// Either the entry is the full tensor name, or it is a module path prefix and
/// the name continues on a dot boundary.
pub fn matches_not_convert_entry(name: &str, entry: &str) -> bool {
    name == entry
        || (name.starts_with(entry) && name.as_bytes().get(entry.len()) == Some(&b'.'))
}

/// Result of the `modules_to_not_convert` cross-check.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NotConvertReport {
    /// High-precision tensors the table fails to cover.
    pub uncovered: Vec<String>,
    /// Table entries that match no tensor at all (dead entries).
    pub dead_prefixes: Vec<String>,
    /// Tensors the table does cover.
    pub covered: usize,
    /// Total high-precision tensors in the store.
    pub total_unquantized: usize,
}

impl NotConvertReport {
    /// True when the two failure modes have exactly the measured shape: every
    /// uncovered tensor is an `indexer.weights_proj` and every dead prefix is an
    /// `indexers_proj` entry.
    pub fn matches_measured_gap(&self) -> bool {
        self.uncovered.len() == EXPECTED_NOT_CONVERT_GAP
            && self
                .uncovered
                .iter()
                .all(|n| n.ends_with("self_attn.indexer.weights_proj.weight"))
            && self
                .dead_prefixes
                .iter()
                .all(|p| p.ends_with("self_attn.indexers_proj"))
    }
}

/// Cross-check `quantization_config.modules_to_not_convert` against the tensors
/// that really carry no `weight_scale_inv`.
///
/// The table mixes two entry shapes, and both must be honoured or the measured
/// gap cannot be reproduced (measured on the official config: matching only the
/// prefix form reports 120 dead entries instead of 22):
///
///   * **module path prefixes** -- `model.layers.0.mlp.gate` covers
///     `mlp.gate.weight` *and* `mlp.gate.e_score_correction_bias`, so a prefix
///     matches when the name starts with `prefix + "."`;
///   * **full tensor names** -- `model.layers.0.mlp.gate.e_score_correction_bias`
///     and `...indexer.k_norm.bias` are written out in full and match their
///     tensor exactly.
///
/// Matching on the dot boundary is what keeps `mlp.gate` from also covering
/// `mlp.gate_proj.weight` (a genuinely quantized dense-MLP projection).
pub fn cross_check_not_convert(config_json: &[u8], store: &MergedStore) -> Result<NotConvertReport> {
    let names: std::collections::BTreeSet<String> = store.tensors.keys().cloned().collect();
    cross_check_not_convert_names(&names, config_json)
}

/// Same cross-check over a bare name set.
///
/// `index.json` alone carries both halves of the evidence (every tensor name and
/// whether a `weight_scale_inv` sibling exists), so the 22/22 gap can be verified
/// before a single weight byte is on disk. That matters: the check is about the
/// *config's* relationship to the checkpoint, not about tensor data.
pub fn cross_check_not_convert_names(
    names: &std::collections::BTreeSet<String>,
    config_json: &[u8],
) -> Result<NotConvertReport> {
    let value: serde_json::Value = serde_json::from_slice(config_json)
        .map_err(|e| Error::new(format!("config: JSON is invalid: {e}")))?;
    let prefixes: Vec<String> = value
        .get("quantization_config")
        .and_then(|q| q.get("modules_to_not_convert"))
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .ok_or_else(|| {
            Error::new("config: quantization_config.modules_to_not_convert is missing or not an array")
        })?;

    let unquantized: Vec<&String> = names
        .iter()
        .filter(|n| !is_scale_name(n))
        .filter(|n| !names.contains(format!("{n}{}", super::registry::SCALE_SUFFIX).as_str()))
        .collect();

    let mut report = NotConvertReport {
        total_unquantized: unquantized.len(),
        ..Default::default()
    };
    for name in &unquantized {
        let matched = prefixes
            .iter()
            .any(|prefix| matches_not_convert_entry(name, prefix));
        if matched {
            report.covered += 1;
        } else {
            report.uncovered.push((*name).clone());
        }
    }
    for prefix in &prefixes {
        let hits = names
            .iter()
            .filter(|n| matches_not_convert_entry(n, prefix))
            .count();
        if hits == 0 {
            report.dead_prefixes.push(prefix.clone());
        }
    }
    report.uncovered.sort();
    report.dead_prefixes.sort();
    Ok(report)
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
