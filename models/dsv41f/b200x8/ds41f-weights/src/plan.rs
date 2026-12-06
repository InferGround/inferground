//! Checkpoint load plan: every HF tensor resolved to an internal name.
//!
//! The plan is the object the loader executes against. It is built before any bytes are
//! read, so a missing or unknown tensor fails at plan time, not mid-load.
//!
//! [`Spec`] is the config-derived shape of the checkpoint: backbone depth, MTP
//! depth and the conditional layer lists. The expected name set and the expert
//! aggregation rules both come from it, so a config change cannot silently
//! drift away from a hard-coded table.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::names::{self, Layout};
use crate::safetensors::{self, DType, Shard};

/// HF suffixes every text backbone layer and every MTP block carries.
pub const CORE_SUFFIXES: &[&str] = &[
    "hc_attn_base",
    "hc_attn_fn",
    "hc_attn_scale",
    "hc_ffn_base",
    "hc_ffn_fn",
    "hc_ffn_scale",
    "attn.attn_sink",
    "attn.kv_norm.weight",
    "attn.q_norm.weight",
    "attn_norm.weight",
    "ffn_norm.weight",
    "ffn.gate.weight",
    "ffn.gate.bias",
    "ffn.gate.bias_vl",
    "attn.wkv.weight",
    "attn.wkv.scale",
    "attn.wq_a.weight",
    "attn.wq_a.scale",
    "attn.wq_b.weight",
    "attn.wq_b.scale",
    "attn.wo_a.weight",
    "attn.wo_a.scale",
    "attn.wo_b.weight",
    "attn.wo_b.scale",
    "ffn.shared_experts.w1.weight",
    "ffn.shared_experts.w1.scale",
    "ffn.shared_experts.w2.weight",
    "ffn.shared_experts.w2.scale",
    "ffn.shared_experts.w3.weight",
    "ffn.shared_experts.w3.scale",
];

/// Global tensors: embedding segment plus the main head.
pub const GLOBAL_NAMES: &[&str] =
    &["embed.weight", "image_start", "image_end", "image_newline", "head.weight", "norm.weight"];

/// Compressor tensors on a `kv_source_layer_ids` layer.
pub const COMPRESSOR_SUFFIXES: &[&str] =
    &["attn.compressor.norm.weight", "attn.compressor.wkv.weight"];

/// The compressor gate exists only when `compress_ratios[layer] >= 2`; layer 20
/// has ratio 1 and no gate.
pub const COMPRESSOR_GATE_SUFFIX: &str = "attn.compressor.wgate.weight";

/// Indexer tensors on a `kv_source_layer_ids` layer (it owns the projected wk).
pub const INDEXER_OWNER_SUFFIXES: &[&str] = &[
    "attn.indexer.wq_b.weight",
    "attn.indexer.wq_b.scale",
    "attn.indexer.wk.weight",
    "attn.indexer.k_norm.weight",
    "attn.indexer.weights_proj.weight",
];

/// Indexer tensors on an `index_source_layer_ids` layer that is not a KV source:
/// it reuses the source layer's wk / k_norm.
pub const INDEXER_SHARED_SUFFIXES: &[&str] = &[
    "attn.indexer.wq_b.weight",
    "attn.indexer.wq_b.scale",
    "attn.indexer.weights_proj.weight",
];

/// Engram tensors on an `engram_layer_ids` layer.
pub const ENGRAM_SUFFIXES: &[&str] = &[
    "engram.q_weight",
    "engram.k_weight",
    "engram.embed.weight",
    "engram.embed.scale",
    "engram.wkv.weight",
    "engram.wkv.scale",
];

/// Extras of the first MTP block (`projection` / `project_norm`).
pub const MTP_FIRST_EXTRAS: &[&str] = &["main_proj.weight", "main_proj.scale", "main_norm.weight"];

/// Extras of the last MTP block (`shared_head` / markov / confidence head).
pub const MTP_LAST_EXTRAS: &[&str] = &[
    "norm.weight",
    "markov_head.embed.weight",
    "markov_head.head.weight",
    "confidence_head.proj.weight",
];

/// Tensors of one vision block.
pub const VISION_BLOCK_SUFFIXES: &[&str] = &[
    "attn.wqkv.weight",
    "attn.wqkv.bias",
    "attn.wo.weight",
    "attn.wo.bias",
    "mlp.w1.weight",
    "mlp.w2.weight",
    "norm1.weight",
    "norm2.weight",
];

/// Vision tensors outside the blocks.
pub const VISION_EXTRA_NAMES: &[&str] = &[
    "vision.patch_embed.proj.weight",
    "vision.patch_embed.proj.bias",
    "vision.norm.weight",
    "aligner.w1.weight",
    "aligner.w1.bias",
    "aligner.w2.weight",
    "aligner.w2.bias",
];

/// Which part of the checkpoint an expected name belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Scope {
    Global,
    Text(usize),
    Mtp(usize),
    Vision,
}

impl Scope {
    pub fn label(self) -> &'static str {
        match self {
            Scope::Global => "global",
            Scope::Text(_) => "text",
            Scope::Mtp(_) => "mtp",
            Scope::Vision => "vision",
        }
    }
}

/// One HF tensor the checkpoint must carry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedName {
    pub name: String,
    pub scope: Scope,
}

/// Config-derived shape of a checkpoint.
#[derive(Debug, Clone, Default)]
pub struct Spec {
    pub n_layer: usize,
    pub n_mtp: usize,
    pub vision_blocks: usize,
    /// One entry per text layer; `>= 2` means the compressor keeps a gate.
    pub compress_ratios: Vec<usize>,
    pub kv_source_layers: Vec<usize>,
    pub index_source_layers: Vec<usize>,
    pub engram_layers: Vec<usize>,
}

impl Spec {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_layer: usize,
        n_mtp: usize,
        vision_blocks: usize,
        compress_ratios: Vec<usize>,
        kv_source_layers: Vec<usize>,
        index_source_layers: Vec<usize>,
        engram_layers: Vec<usize>,
    ) -> Self {
        Self {
            n_layer,
            n_mtp,
            vision_blocks,
            compress_ratios,
            kv_source_layers,
            index_source_layers,
            engram_layers,
        }
    }

    /// A spec with depth only: no conditional families, no MTP extras.
    pub fn for_layout(n_layer: usize, n_mtp: usize) -> Self {
        Self { n_layer, n_mtp, ..Self::default() }
    }

    pub fn layout(&self) -> Layout {
        Layout::new(self.n_layer, self.n_mtp)
    }

    /// Conditional suffixes of one text layer, in config order.
    pub fn text_conditional_suffixes(&self, layer: usize) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.kv_source_layers.contains(&layer) {
            out.extend(COMPRESSOR_SUFFIXES);
            let ratio = self.compress_ratios.get(layer).copied().unwrap_or(0);
            if ratio >= 2 {
                out.push(COMPRESSOR_GATE_SUFFIX);
            }
            out.extend(INDEXER_OWNER_SUFFIXES);
        } else if self.index_source_layers.contains(&layer) {
            out.extend(INDEXER_SHARED_SUFFIXES);
        }
        if self.engram_layers.contains(&layer) {
            out.extend(ENGRAM_SUFFIXES);
        }
        out
    }

    /// Extras of one MTP block: first block owns the input projection, last
    /// block owns the output head. A single-block model owns both.
    pub fn mtp_extra_suffixes(&self, mtp: usize) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.n_mtp == 0 {
            return out;
        }
        if mtp == 0 {
            out.extend(MTP_FIRST_EXTRAS);
        }
        if mtp + 1 == self.n_mtp {
            out.extend(MTP_LAST_EXTRAS);
        }
        out
    }

    /// Every HF tensor the config implies, except routed experts.
    ///
    /// Routed experts are one family of `n_routed_experts * 6` tensors per
    /// layer; they are validated by count in [`Spec::validate`] callers rather
    /// than enumerated here.
    pub fn expected_names(&self) -> Vec<ExpectedName> {
        let mut out = Vec::new();
        let mut push = |name: String, scope: Scope| out.push(ExpectedName { name, scope });

        for name in GLOBAL_NAMES {
            push((*name).to_string(), Scope::Global);
        }
        for layer in 0..self.n_layer {
            for suffix in CORE_SUFFIXES {
                push(format!("layers.{layer}.{suffix}"), Scope::Text(layer));
            }
            for suffix in self.text_conditional_suffixes(layer) {
                push(format!("layers.{layer}.{suffix}"), Scope::Text(layer));
            }
        }
        for mtp in 0..self.n_mtp {
            for suffix in CORE_SUFFIXES {
                push(format!("mtp.{mtp}.{suffix}"), Scope::Mtp(mtp));
            }
            for suffix in self.mtp_extra_suffixes(mtp) {
                push(format!("mtp.{mtp}.{suffix}"), Scope::Mtp(mtp));
            }
        }
        for block in 0..self.vision_blocks {
            for suffix in VISION_BLOCK_SUFFIXES {
                push(format!("vision.blocks.{block}.{suffix}"), Scope::Vision);
            }
        }
        for name in VISION_EXTRA_NAMES {
            push((*name).to_string(), Scope::Vision);
        }
        out
    }

    /// Checks the config lists describe a coherent checkpoint.
    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut issues = Vec::new();
        // The checkpoint covers backbone plus MTP blocks (43 entries for 40+3);
        // only the text prefix is consulted because MTP has no compressor.
        let expected = self.n_layer + self.n_mtp;
        if !self.compress_ratios.is_empty() && self.compress_ratios.len() != expected {
            issues.push(format!(
                "compress_ratios has {} entries but the model has {} text + {} MTP blocks",
                self.compress_ratios.len(),
                self.n_layer,
                self.n_mtp
            ));
        }
        let in_range = |label: &str, list: &[usize]| {
            let bad: Vec<usize> = list.iter().copied().filter(|layer| *layer >= self.n_layer).collect();
            if !bad.is_empty() {
                return Some(format!("{label} layers out of range 0..{}: {bad:?}", self.n_layer));
            }
            None
        };
        for (label, list) in [
            ("kv_source_layer_ids", &self.kv_source_layers),
            ("index_source_layer_ids", &self.index_source_layers),
            ("engram_layer_ids", &self.engram_layers),
        ] {
            if let Some(issue) = in_range(label, list) {
                issues.push(issue);
            }
        }
        let orphan: Vec<usize> = self
            .kv_source_layers
            .iter()
            .copied()
            .filter(|layer| !self.index_source_layers.contains(layer))
            .collect();
        if !orphan.is_empty() {
            issues.push(format!(
                "kv_source_layer_ids must be a subset of index_source_layer_ids; missing {orphan:?}"
            ));
        }
        if issues.is_empty() {
            Ok(())
        } else {
            Err(issues)
        }
    }
}

/// One tensor to load.
#[derive(Debug, Clone)]
pub struct Item {
    pub hf_name: String,
    pub internal: String,
    pub shard: PathBuf,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub begin: usize,
    pub end: usize,
    /// Absolute offset of this shard's payload inside the file.
    pub data_start: u64,
}

impl Item {
    /// Absolute byte range of this tensor's payload inside its shard file.
    ///
    /// `begin`/`end` are payload-relative; every consumer that seeks has to add
    /// `data_start` exactly once, so it is done here rather than at each seek.
    pub fn absolute_range(&self) -> (u64, u64) {
        (self.data_start + self.begin as u64, self.data_start + self.end as u64)
    }
}

/// Result of planning a checkpoint directory.
#[derive(Debug, Default)]
pub struct Plan {
    pub items: Vec<Item>,
    /// Present in HF but stored once (MTP tied embeddings).
    pub tied: Vec<String>,
    /// Unknown to the mapping; the caller decides whether that is fatal.
    pub unmapped: Vec<String>,
}

impl Plan {
    /// Byte width implied by each item's dtype and shape.
    pub fn total_bytes(&self) -> Result<usize, String> {
        let mut total = 0usize;
        for item in &self.items {
            let width = item
                .dtype
                .size()
                .ok_or_else(|| format!("unknown dtype for {}", item.hf_name))?;
            total += item.shape.iter().product::<usize>() * width;
        }
        Ok(total)
    }
}

fn collect_shards(dir: &Path) -> Result<Vec<Shard>, String> {
    let index = dir.join("model.safetensors.index.json");
    let mut paths: Vec<PathBuf> = Vec::new();

    if index.exists() {
        let text = std::fs::read_to_string(&index)
            .map_err(|e| format!("read {}: {e}", index.display()))?;
        let json: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| format!("parse {}: {e}", index.display()))?;
        let weight_map = json
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| format!("{} has no weight_map", index.display()))?;
        let mut unique = BTreeMap::new();
        for value in weight_map.values() {
            let shard = value
                .as_str()
                .ok_or_else(|| "weight_map values must be strings".to_string())?;
            unique.insert(shard.to_string(), ());
        }
        for shard in unique.keys() {
            paths.push(dir.join(shard));
        }
    } else {
        let entries = std::fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))?;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().map(|e| e == "safetensors").unwrap_or(false) {
                paths.push(path);
            }
        }
        paths.sort();
    }

    if paths.is_empty() {
        return Err(format!("no safetensors shards under {}", dir.display()));
    }

    let mut shards = Vec::new();
    for path in paths {
        shards.push(safetensors::read_shard(&path)?);
    }
    Ok(shards)
}

/// Builds the load plan for a checkpoint directory.
pub fn build_plan(dir: &Path, spec: &Spec) -> Result<Plan, String> {
    let shards = collect_shards(dir)?;
    let layout = spec.layout();
    let mut plan = Plan::default();

    for shard in &shards {
        for (hf_name, entry) in &shard.tensors {
            match names::hf_to_model(hf_name, layout) {
                Some(internal) => plan.items.push(Item {
                    hf_name: hf_name.clone(),
                    internal,
                    shard: shard.path.clone(),
                    dtype: entry.dtype,
                    shape: entry.shape.clone(),
                    begin: entry.begin,
                    end: entry.end,
                    data_start: shard.data_start,
                }),
                None if names::is_tied_mtp(hf_name) => plan.tied.push(hf_name.clone()),
                None => plan.unmapped.push(hf_name.clone()),
            }
        }
    }

    plan.items.sort_by(|a, b| a.internal.cmp(&b.internal));
    plan.tied.sort();
    plan.unmapped.sort();
    Ok(plan)
}

/// The three projections of one routed expert, as the HF name spells them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExpertWhich {
    /// `w1`: the gate half of `linear1`.
    W1,
    /// `w3`: the up half of `linear1` (`[w1 || w3]` on dim 0).
    W3,
    /// `w2`: `linear2`.
    W2,
}

impl ExpertWhich {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::W1 => "w1",
            Self::W2 => "w2",
            Self::W3 => "w3",
        }
    }
}

/// One routed-expert tensor: `{block}.ffn.experts.{e}.w{1,2,3}.{weight,scale}`.
///
/// This is the structured form of [`expert_parts`]'s routed branch, which is
/// where `names::routed_expert` also reads it from, so an HF name is parsed by
/// one function in this crate rather than two.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutedExpert {
    /// The owning block: `layers.{n}` or `mtp.{m}`.
    pub block: String,
    /// The global expert index inside that block.
    pub expert: usize,
    pub which: ExpertWhich,
    /// `true` for the `.scale` companion of `which`.
    pub scale: bool,
}

/// Parses a routed-expert HF name; `None` for every other tensor.
///
/// The shared experts return `None`: they are replicated on every rank rather
/// than sharded, which is a property of ownership and must not be inferred from
/// the fact that their names contain `experts`.
pub fn routed_expert(hf_name: &str) -> Option<RoutedExpert> {
    let name = hf_name.strip_prefix("model.").unwrap_or(hf_name);
    let (block, which, extension, expert) = expert_parts(name)?;
    let expert = expert?;
    let which = match which {
        "w1" => ExpertWhich::W1,
        "w2" => ExpertWhich::W2,
        "w3" => ExpertWhich::W3,
        _ => return None,
    };
    Some(RoutedExpert { block: block.to_string(), expert, which, scale: extension == "scale" })
}

/// `ffn.experts.{e}.w{1,2,3}.{weight,scale}` or
/// `ffn.shared_experts.w{1,2,3}.{weight,scale}` decomposed into
/// (block prefix, which, extension, `Some(expert)` when routed).
///
/// `None` in the last slot means a shared expert; the expert index is returned
/// so that ownership code never has to re-split the name to recover it.
fn expert_parts(name: &str) -> Option<(&str, &str, &str, Option<usize>)> {
    fn parse(rest: &str) -> Option<(&str, &str)> {
        let (which, extension) = rest.split_once('.')?;
        if !matches!(extension, "weight" | "scale") || !matches!(which, "w1" | "w2" | "w3") {
            return None;
        }
        Some((which, extension))
    }
    if let Some((prefix, rest)) = name.split_once(".ffn.experts.") {
        if let Some((expert, tail)) = rest.split_once('.') {
            if let Ok(expert) = expert.parse::<usize>() {
                if let Some((which, extension)) = parse(tail) {
                    return Some((prefix, which, extension, Some(expert)));
                }
            }
        }
    }
    let (prefix, rest) = name.split_once(".ffn.shared_experts.")?;
    let (which, extension) = parse(rest)?;
    Some((prefix, which, extension, None))
}

/// True only for the documented aggregations:
///
/// * `w1` + `w3` into `linear1` (per expert, and across experts of a layer);
/// * `w2` into `linear2` (across experts of a layer);
/// * shared experts keep the strict 1:2 `w1`/`w3` pair only.
fn duplicate_allowed(internal: &str, left: &str, right: &str) -> bool {
    let extension = if internal.ends_with(".weight") {
        "weight"
    } else if internal.ends_with(".scale") {
        "scale"
    } else {
        return false;
    };
    let is_linear1 = internal.ends_with(&format!(".linear1.{extension}"));
    let is_linear2 = internal.ends_with(&format!(".linear2.{extension}"));
    if !is_linear1 && !is_linear2 {
        return false;
    }
    let Some((left_prefix, left_which, left_ext, left_expert)) = expert_parts(left) else {
        return false;
    };
    let Some((right_prefix, right_which, right_ext, right_expert)) = expert_parts(right) else {
        return false;
    };
    if left_prefix != right_prefix
        || left_ext != extension
        || right_ext != extension
        || left_expert.is_some() != right_expert.is_some()
    {
        return false;
    }
    if left_expert.is_some() {
        // Every expert contributes its own row block, so same-which duplicates
        // across experts are legitimate; the target family must still match.
        match (is_linear1, left_which, right_which) {
            (true, "w1" | "w3", "w1" | "w3") => true,
            (false, "w2", "w2") => true,
            _ => false,
        }
    } else {
        matches!((left_which, right_which), ("w1", "w3") | ("w3", "w1"))
    }
}

impl Plan {
    /// Checks the plan can be executed: offsets fit their files and no two
    /// tensors claim the same internal slot unless the slot is a documented
    /// expert aggregation.
    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut issues = Vec::new();

        for item in &self.items {
            match std::fs::metadata(&item.shard) {
                Ok(meta) => {
                    let need = item.data_start + item.end as u64;
                    if need > meta.len() {
                        issues.push(format!(
                            "{} needs bytes up to {} but {} has {}",
                            item.hf_name,
                            need,
                            item.shard.display(),
                            meta.len()
                        ));
                    }
                }
                Err(err) => issues.push(format!("{}: {}", item.shard.display(), err)),
            }
        }

        let mut seen: BTreeMap<&str, &Item> = BTreeMap::new();
        for item in &self.items {
            if let Some(previous) = seen.get(item.internal.as_str()) {
                if !duplicate_allowed(&item.internal, &previous.hf_name, &item.hf_name) {
                    issues.push(format!(
                        "duplicate internal slot {} from {} and {}",
                        item.internal, previous.hf_name, item.hf_name
                    ));
                }
            } else {
                seen.insert(item.internal.as_str(), item);
            }
        }

        if issues.is_empty() {
            Ok(())
        } else {
            Err(issues)
        }
    }

    /// Every HF name the config implies, checked against the tensors actually
    /// present. Routed experts are covered by the caller's expert count.
    pub fn check_expected(&self, spec: &Spec) -> Result<(), Vec<String>> {
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for item in &self.items {
            seen.insert(item.hf_name.as_str());
        }
        for name in &self.tied {
            seen.insert(name.as_str());
        }
        for name in &self.unmapped {
            seen.insert(name.as_str());
        }
        let mut issues = Vec::new();
        for expected in spec.expected_names() {
            if !seen.contains(expected.name.as_str()) {
                issues.push(format!("missing {} ({})", expected.name, expected.scope.label()));
            }
        }
        if issues.is_empty() {
            Ok(())
        } else {
            Err(issues)
        }
    }

    /// Checks that every backbone layer 0..n_layer-1 is represented.
    ///
    /// A truncated or mis-indexed shard set shows up here long before any
    /// numeric work starts.
    pub fn check_layer_coverage(&self, n_layer: usize) -> Result<(), Vec<String>> {
        let mut seen = vec![false; n_layer];
        let mut issues = Vec::new();

        for item in &self.items {
            let Some(rest) = item.internal.strip_prefix("module.module.") else {
                continue;
            };
            let Some((index, _)) = rest.split_once('.') else {
                continue;
            };
            let Ok(slot) = index.parse::<usize>() else {
                continue;
            };
            // Slot 0 is the embedding segment, n_layer+1 the head and
            // n_layer+2.. the MTP layers. Only the backbone range is required.
            if (1..=n_layer).contains(&slot) {
                seen[slot - 1] = true;
            }
        }

        for (layer, present) in seen.iter().enumerate() {
            if !present {
                issues.push(format!("layer {layer} has no tensors"));
            }
        }

        if issues.is_empty() {
            Ok(())
        } else {
            Err(issues)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn spec(n_layer: usize, n_mtp: usize) -> Spec {
        Spec::for_layout(n_layer, n_mtp)
    }

    fn write_file(dir: &Path, name: &str, header: &str, payload_len: usize) -> PathBuf {
        let path = dir.join(name);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend(std::iter::repeat(0u8).take(payload_len));
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&bytes).unwrap();
        path
    }

    #[test]
    fn plan_classifies_mapped_tied_and_unknown() {
        let dir = std::env::temp_dir().join(format!("dsv41f-plan-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let header = r#"{
            "embed.weight":{"dtype":"BF16","shape":[4,2],"data_offsets":[0,16]},
            "layers.0.attn.wq_a.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[16,24]},
            "head.weight":{"dtype":"BF16","shape":[4,2],"data_offsets":[24,40]},
            "mtp.0.main_proj.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[40,48]},
            "mtp.0.embed.weight":{"dtype":"BF16","shape":[4,2],"data_offsets":[48,64]},
            "mystery.weight":{"dtype":"F32","shape":[1],"data_offsets":[64,68]}
        }"#;
        write_file(&dir, "model.safetensors", header, 68);
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"embed.weight":"model.safetensors"}}"#,
        )
        .unwrap();

        let plan = build_plan(&dir, &spec(40, 3)).unwrap();
        assert_eq!(plan.items.len(), 4, "items: {:?}", plan.items);
        assert_eq!(plan.tied, vec!["mtp.0.embed.weight"]);
        assert_eq!(plan.unmapped, vec!["mystery.weight"]);
        let layer = plan
            .items
            .iter()
            .find(|i| i.hf_name == "layers.0.attn.wq_a.weight")
            .unwrap();
        assert_eq!(layer.internal, "module.module.1.self_attn.Wq.A.weight");
        // embed 16 + layer 8 + head 16 + mtp projection 8
        assert_eq!(plan.total_bytes().unwrap(), 48);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Writes a shard; `payload_len` may be smaller than the declared size.
    fn write_synth(
        dir: &Path,
        file: &str,
        tensors: &[(&str, &str, &[usize])],
        payload_len: usize,
    ) -> PathBuf {
        let mut header = String::from("{");
        let mut offset = 0usize;
        for (i, (name, dtype, shape)) in tensors.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            let shape_text = shape
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let bytes = shape.iter().product::<usize>() * 2; // test tensors are 2-byte dtypes
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_text}],\"data_offsets\":[{offset},{}]}}",
                offset + bytes
            ));
            offset += bytes;
        }
        header.push('}');
        write_file(dir, file, &header, payload_len)
    }

    fn synth_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dsv41f-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn validate_accepts_the_shared_expert_merge() {
        let dir = synth_dir("merge");
        write_synth(
            &dir,
            "model.safetensors",
            &[
                ("layers.0.ffn.shared_experts.w1.weight", "BF16", &[2, 2]),
                ("layers.0.ffn.shared_experts.w3.weight", "BF16", &[2, 2]),
                ("layers.0.ffn.shared_experts.w1.scale", "BF16", &[2, 2]),
                ("layers.0.ffn.shared_experts.w3.scale", "BF16", &[2, 2]),
            ],
            32,
        );
        let plan = build_plan(&dir, &spec(40, 3)).unwrap();
        assert_eq!(plan.items.len(), 4);
        assert_eq!(plan.items[0].internal, plan.items[1].internal);
        assert_eq!(plan.items[2].internal, plan.items[3].internal);
        plan.validate().expect("w1/w3 merge must be allowed for value and scale");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Two experts of one layer share `linear1` / `linear2` by design; the plan
    /// must accept that without accepting an arbitrary duplicate slot.
    #[test]
    fn validate_accepts_routed_expert_aggregation() {
        let dir = synth_dir("expert-agg");
        write_synth(
            &dir,
            "model.safetensors",
            &[
                ("layers.0.ffn.experts.0.w1.weight", "BF16", &[2, 2]),
                ("layers.0.ffn.experts.0.w3.weight", "BF16", &[2, 2]),
                ("layers.0.ffn.experts.0.w2.weight", "BF16", &[2, 2]),
                ("layers.0.ffn.experts.1.w1.weight", "BF16", &[2, 2]),
                ("layers.0.ffn.experts.1.w2.weight", "BF16", &[2, 2]),
                ("layers.0.ffn.experts.0.w1.scale", "BF16", &[2, 2]),
                ("layers.0.ffn.experts.1.w1.scale", "BF16", &[2, 2]),
                ("layers.0.ffn.experts.1.w2.scale", "BF16", &[2, 2]),
            ],
            64,
        );
        let plan = build_plan(&dir, &spec(40, 3)).unwrap();
        let names: BTreeSet<&str> = plan.items.iter().map(|i| i.internal.as_str()).collect();
        assert_eq!(
            names,
            BTreeSet::from([
                "module.module.1.experts.linear1.scale",
                "module.module.1.experts.linear1.weight",
                "module.module.1.experts.linear2.scale",
                "module.module.1.experts.linear2.weight",
            ])
        );
        plan.validate().expect("expert aggregation must be allowed");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn validate_rejects_an_unjustified_duplicate_slot() {
        let dir = synth_dir("dup");
        write_synth(
            &dir,
            "model.safetensors",
            &[
                ("layers.0.attn.wq_a.weight", "BF16", &[2, 2]),
                ("model.layers.0.attn.wq_a.weight", "BF16", &[2, 2]),
            ],
            16,
        );
        let plan = build_plan(&dir, &spec(40, 3)).unwrap();
        let issues = plan.validate().expect_err("duplicate slot must be rejected");
        assert!(issues.iter().any(|i| i.contains("duplicate internal slot")), "{issues:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn validate_rejects_offsets_beyond_the_file() {
        let dir = synth_dir("oob");
        write_synth(
            &dir,
            "model.safetensors",
            &[("embed.weight", "BF16", &[2, 2])],
            4, // claims 8 bytes, file carries 4
        );
        let plan = build_plan(&dir, &spec(40, 3)).unwrap();
        let issues = plan.validate().expect_err("truncated payload must be rejected");
        assert!(issues.iter().any(|i| i.contains("needs bytes up to")), "{issues:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn coverage_requires_every_layer() {
        let dir = synth_dir("coverage");
        // Two tensors on layer 0, none on layer 1: n_layer=2 must fail.
        write_synth(
            &dir,
            "model.safetensors",
            &[
                ("layers.0.attn.wq_a.weight", "BF16", &[2, 2]),
                ("layers.0.attn.q_norm.weight", "BF16", &[2, 2]),
            ],
            16,
        );
        let plan = build_plan(&dir, &spec(2, 0)).unwrap();
        let issues = plan.check_layer_coverage(2).expect_err("layer 1 missing");
        assert!(issues.iter().any(|i| i.contains("layer 1")), "{issues:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn coverage_accepts_a_complete_backbone() {
        let dir = synth_dir("coverage-ok");
        write_synth(
            &dir,
            "model.safetensors",
            &[
                ("layers.0.attn.wq_a.weight", "BF16", &[2, 2]),
                ("layers.1.attn.wq_a.weight", "BF16", &[2, 2]),
            ],
            16,
        );
        let plan = build_plan(&dir, &spec(2, 0)).unwrap();
        plan.check_layer_coverage(2).expect("both layers present");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn coverage_accepts_head_and_mtp_slots() {
        let dir = synth_dir("coverage-head-mtp");
        write_synth(
            &dir,
            "model.safetensors",
            &[
                ("layers.0.attn.wq_a.weight", "BF16", &[2, 2]),
                ("head.weight", "BF16", &[2, 2]),
                ("mtp.0.main_proj.weight", "BF16", &[2, 2]),
            ],
            24,
        );
        let plan = build_plan(&dir, &spec(1, 1)).unwrap();
        plan.check_layer_coverage(1)
            .expect("head and MTP slots are outside the backbone range by design");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn empty_directory_is_an_error() {
        let dir = std::env::temp_dir().join(format!("dsv41f-empty-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(build_plan(&dir, &spec(40, 3)).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The conditional families are config-driven: the same layer index is
    /// required or ignored purely according to the lists.
    #[test]
    fn conditional_expectations_follow_the_config_lists() {
        let mut cfg = Spec::for_layout(2, 0);
        cfg.compress_ratios = vec![2, 1];
        cfg.kv_source_layers = vec![0];
        cfg.index_source_layers = vec![0];
        cfg.engram_layers = vec![1];
        let names: Vec<String> = cfg.expected_names().into_iter().map(|e| e.name).collect();
        assert!(names.contains(&"layers.0.attn.compressor.wgate.weight".to_string()));
        assert!(!names.contains(&"layers.1.attn.compressor.wkv.weight".to_string()));
        assert!(!names.contains(&"layers.0.engram.embed.weight".to_string()));
        assert!(names.contains(&"layers.1.engram.embed.weight".to_string()));
        // ratio 1 has no gate even when it is a KV source
        cfg.compress_ratios = vec![1, 1];
        let names: Vec<String> = cfg.expected_names().into_iter().map(|e| e.name).collect();
        assert!(!names.contains(&"layers.0.attn.compressor.wgate.weight".to_string()));
        cfg.validate().expect("lists are coherent");
    }

    /// MTP extras are first/last only; a middle block expects none of them.
    #[test]
    fn mtp_expectations_are_first_and_last_only() {
        let cfg = Spec::for_layout(0, 3);
        assert_eq!(cfg.mtp_extra_suffixes(0), MTP_FIRST_EXTRAS);
        assert!(cfg.mtp_extra_suffixes(1).is_empty());
        assert_eq!(cfg.mtp_extra_suffixes(2), MTP_LAST_EXTRAS);
        let single = Spec::for_layout(0, 1);
        let both: Vec<&str> = single
            .mtp_extra_suffixes(0)
            .into_iter()
            .chain(MTP_LAST_EXTRAS.iter().copied())
            .collect();
        for suffix in both {
            assert!(single.mtp_extra_suffixes(0).contains(&suffix), "{suffix}");
        }
    }

    #[test]
    fn spec_validation_rejects_incoherent_lists() {
        let mut cfg = Spec::for_layout(2, 0);
        cfg.compress_ratios = vec![2];
        assert!(cfg.validate().is_err());
        cfg.compress_ratios = vec![2, 2];
        cfg.kv_source_layers = vec![5];
        cfg.index_source_layers = vec![5];
        assert!(cfg.validate().is_err());
        let mut cfg = Spec::for_layout(2, 0);
        cfg.kv_source_layers = vec![0];
        cfg.index_source_layers = vec![];
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn check_expected_reports_missing_names() {
        let dir = synth_dir("expected");
        write_synth(
            &dir,
            "model.safetensors",
            &[("embed.weight", "BF16", &[2, 2]), ("head.weight", "BF16", &[2, 2])],
            16,
        );
        let mut cfg = Spec::for_layout(1, 0);
        cfg.vision_blocks = 0;
        let plan = build_plan(&dir, &cfg).unwrap();
        let issues = plan.check_expected(&cfg).expect_err("core names are missing");
        assert!(issues.iter().any(|i| i.contains("layers.0.attn.wq_a.weight")), "{issues:?}");
        assert!(!issues.iter().any(|i| i.contains("embed.weight")), "{issues:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The plan must see the real checkpoint names for what they are: a scale
    /// and an expert tensor are not pass-through tourists.
    #[test]
    fn real_names_map_to_real_slots() {
        let dir = synth_dir("real-names");
        write_synth(
            &dir,
            "model.safetensors",
            &[
                ("layers.0.attn.wkv.scale", "F8_E8M0", &[16, 160]),
                ("layers.0.ffn.experts.3.w1.weight", "I8", &[2304, 2560]),
                ("layers.0.ffn.experts.3.w3.weight", "I8", &[2304, 2560]),
                ("layers.0.ffn.experts.3.w2.weight", "I8", &[5120, 1152]),
            ],
            0,
        );
        let plan = build_plan(&dir, &spec(40, 3)).unwrap();
        assert!(plan.unmapped.is_empty(), "{:?}", plan.unmapped);
        let scale = plan.items.iter().find(|i| i.hf_name.ends_with("wkv.scale")).unwrap();
        assert_eq!(scale.internal, "module.module.1.self_attn.Wkv.A.scale");
        let w1 = plan.items.iter().find(|i| i.hf_name.ends_with("w1.weight")).unwrap();
        assert_eq!(w1.internal, "module.module.1.experts.linear1.weight");
        assert_ne!(w1.internal, "module.module.1.ffn.experts.3.w1.weight");
        std::fs::remove_dir_all(&dir).ok();
    }
}
