//! Header-only audit of a checkpoint against the HF name map and load plan.
//!
//! G-W5-2 requires a field table with zero gaps. This module reads
//! `config.json`, `model.safetensors.index.json` and the safetensors headers of
//! every shard (never tensor payloads), then reports:
//!
//! * tensors that no map rule names (unmapped), and tensors that only survive
//!   the pass-through fallback;
//! * map rules that no tensor exercises, and expected names that are absent;
//! * shape/dtype disagreement against config-derived expectations;
//! * per-layer, per-expert and vision coverage;
//! * bytes per category and materialised device memory for bf16 / fp8-fp4.
//!
//! The CLI wraps this in `weight-audit` and exits non-zero when the gate
//! categories are not empty.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde_json::{json, Value};

use ds41f_model::config::{ModelConfig, VisionConfig};
use ds41f_weights::names::{self, MatchKind, Mapping};
use ds41f_weights::plan::{self, Spec};
use ds41f_weights::safetensors::{self, DType};
use ds41f_weights::tables;

const WEIGHT_BLOCK: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cat {
    Global,
    Head,
    Text(usize),
    Mtp(usize),
    Vision,
}

impl Cat {
    fn label(self) -> &'static str {
        match self {
            Cat::Global => "global",
            Cat::Head => "head",
            Cat::Text(_) => "text",
            Cat::Mtp(_) => "mtp",
            Cat::Vision => "vision",
        }
    }
}

fn category(name: &str) -> Cat {
    if let Some(rest) = name.strip_prefix("layers.") {
        if let Some((index, _)) = rest.split_once('.') {
            if let Ok(layer) = index.parse::<usize>() {
                return Cat::Text(layer);
            }
        }
    }
    if let Some(rest) = name.strip_prefix("mtp.") {
        if let Some((index, _)) = rest.split_once('.') {
            if let Ok(mtp) = index.parse::<usize>() {
                return Cat::Mtp(mtp);
            }
        }
    }
    if name.starts_with("vision.") || name.starts_with("aligner.") {
        return Cat::Vision;
    }
    if name.starts_with("embed.") || name.starts_with("image_") {
        return Cat::Global;
    }
    Cat::Head
}

/// The HF suffix relative to `layers.N.` / `mtp.N.`.
fn suffix_of(name: &str) -> Option<&str> {
    name.splitn(3, '.').nth(2)
}

fn expert_index(name: &str) -> Option<usize> {
    let parts: Vec<&str> = name.split('.').collect();
    parts
        .iter()
        .position(|part| *part == "experts")
        .and_then(|index| parts.get(index + 1))
        .and_then(|text| text.parse().ok())
}

/// Collapses indices so gaps can be reported as one actionable pattern.
fn pattern(name: &str) -> String {
    let parts: Vec<&str> = name.split('.').collect();
    let mut out: Vec<String> = Vec::with_capacity(parts.len());
    for (index, part) in parts.iter().enumerate() {
        let numeric = part.parse::<usize>().is_ok();
        let replace = match (index, parts.first()) {
            (1, Some(&"layers")) | (1, Some(&"mtp")) => numeric,
            (2, Some(&"vision")) if parts.get(1) == Some(&"blocks") => numeric,
            _ => {
                index > 0
                    && numeric
                    && parts.get(index - 1).map(|value| *value == "experts").unwrap_or(false)
            }
        };
        if replace {
            out.push(if parts.get(index - 1) == Some(&"experts") {
                "E".to_string()
            } else {
                "N".to_string()
            });
        } else {
            out.push((*part).to_string());
        }
    }
    out.join(".")
}

fn scale2(rows: usize, cols: usize) -> Vec<usize> {
    vec![rows.div_ceil(WEIGHT_BLOCK), cols.div_ceil(WEIGHT_BLOCK)]
}

fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "F32",
        DType::F16 => "F16",
        DType::Bf16 => "BF16",
        DType::F8E4M3 => "F8_E4M3",
        DType::F8E5M2 => "F8_E5M2",
        DType::F8E8M0 => "F8_E8M0",
        DType::I8 => "I8",
        DType::I32 => "I32",
        DType::I64 => "I64",
        DType::U8 => "U8",
        DType::Other => "OTHER",
    }
}

/// One tensor as declared by a shard header.
struct Tensor {
    name: String,
    shard: String,
    dtype: DType,
    shape: Vec<usize>,
    bytes: u64,
    logical_elements: u64,
    cat: Cat,
    mapping: Mapping,
}

impl Tensor {
    fn shape_text(&self) -> String {
        self.shape
            .iter()
            .map(|dim| dim.to_string())
            .collect::<Vec<_>>()
            .join("x")
    }

    /// True for a routed expert weight stored as packed FP4 bytes.
    fn is_packed_fp4(&self) -> bool {
        self.dtype == DType::I8 && self.cat != Cat::Vision && self.name.contains(".experts.")
    }
}

struct Index {
    names: BTreeMap<String, String>,
    shards: Vec<String>,
    total_size: u64,
}

fn read_index(dir: &Path) -> Result<Index, String> {
    let path = dir.join("model.safetensors.index.json");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let root: Value =
        serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
    let map = root
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{} has no weight_map", path.display()))?;
    let mut names = BTreeMap::new();
    let mut shards = BTreeSet::new();
    for (name, shard) in map {
        let shard = shard
            .as_str()
            .ok_or_else(|| format!("weight_map[{name}] is not a string"))?;
        names.insert(name.clone(), shard.to_string());
        shards.insert(shard.to_string());
    }
    let total_size = root
        .get("metadata")
        .and_then(|meta| meta.get("total_size"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    Ok(Index { names, shards: shards.into_iter().collect(), total_size })
}

fn read_actual(
    dir: &Path,
    index: &Index,
    layout: names::Layout,
) -> Result<(Vec<Tensor>, Vec<String>, u64, u64), String> {
    let mut tensors: Vec<Tensor> = Vec::new();
    let mut issues: Vec<String> = Vec::new();
    let mut header_names: BTreeSet<String> = BTreeSet::new();
    let mut header_bytes = 0u64;

    for shard_name in &index.shards {
        let path = dir.join(shard_name);
        let shard = safetensors::read_shard(&path)?;
        let file_len = std::fs::metadata(&path)
            .map_err(|e| format!("metadata {}: {e}", path.display()))?
            .len();
        header_bytes += shard.data_start.saturating_sub(8);
        for (name, entry) in &shard.tensors {
            if !header_names.insert(name.clone()) {
                issues.push(format!("duplicate tensor {name} across shards"));
                continue;
            }
            let declared = entry.end.saturating_sub(entry.begin);
            let elements = entry.elements();
            let width = entry.dtype.size();
            if let Some(width) = width {
                if elements.saturating_mul(width) != declared {
                    issues.push(format!(
                        "{name}: header declares {declared} bytes, shape/dtype imply {}",
                        elements.saturating_mul(width)
                    ));
                }
            } else {
                issues.push(format!("{name}: unknown dtype in header"));
            }
            let end = shard.data_start.saturating_add(entry.end as u64);
            if end > file_len {
                issues.push(format!(
                    "{name}: data ends at {end} but {} has {file_len} bytes",
                    path.display()
                ));
            }
            tensors.push(Tensor {
                name: name.clone(),
                shard: shard_name.clone(),
                dtype: entry.dtype,
                shape: entry.shape.clone(),
                bytes: declared as u64,
                logical_elements: elements as u64,
                cat: Cat::Head, // replaced by finish_classification
                mapping: names::classify(name, layout),
            });
        }
    }

    // Index/header cross-check.
    let mut index_only = 0usize;
    for (name, shard) in &index.names {
        if !header_names.contains(name) {
            index_only += 1;
            if index_only <= 20 {
                issues.push(format!("index lists {name} in {shard} but no header carries it"));
            }
        }
    }
    if index_only > 20 {
        issues.push(format!("... {index_only} index entries absent from headers"));
    }
    let mut header_only = 0usize;
    for name in &header_names {
        if !index.names.contains_key(name) {
            header_only += 1;
            if header_only <= 20 {
                issues.push(format!("header carries {name} but the index does not"));
            }
        }
    }
    if header_only > 20 {
        issues.push(format!("... {header_only} header tensors absent from the index"));
    }
    let mut wrong_shard = 0usize;
    for tensor in &tensors {
        if let Some(expected) = index.names.get(&tensor.name) {
            if expected != &tensor.shard {
                wrong_shard += 1;
                if wrong_shard <= 20 {
                    issues.push(format!(
                        "{}: index says {expected}, header found in {}",
                        tensor.name, tensor.shard
                    ));
                }
            }
        }
    }
    if wrong_shard > 20 {
        issues.push(format!("... {wrong_shard} shard-assignment mismatches"));
    }

    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    Ok((tensors, issues, header_bytes, index_only as u64 + header_only as u64 + wrong_shard as u64))
}

fn finish_classification(tensors: &mut [Tensor], layout: names::Layout) {
    for tensor in tensors.iter_mut() {
        tensor.cat = category(&tensor.name);
        tensor.mapping = names::classify(&tensor.name, layout);
        tensor.logical_elements = if tensor.is_packed_fp4() && tensor.shape.len() == 2 {
            // Packed FP4 stores two values per byte, so the header's last
            // dimension is half of the logical one.
            (tensor.shape[0] as u64)
                .saturating_mul(tensor.shape[1] as u64)
                .saturating_mul(2)
        } else {
            tensor.shape.iter().map(|dim| *dim as u64).product()
        };
    }
}

struct Expected {
    names: BTreeMap<String, &'static str>,
}

/// The config-derived expectation table: every name the checkpoint must carry,
/// with its scope label. Routed experts are not enumerated here; they are
/// checked per layer against `n_routed_experts`.
fn build_expected(spec: &Spec) -> Expected {
    let mut names: BTreeMap<String, &'static str> = BTreeMap::new();
    for expected in spec.expected_names() {
        names.insert(expected.name, expected.scope.label());
    }
    Expected { names }
}

/// Config-derived dtype/shape for one tensor, when the formula is unambiguous.
fn expected_spec(
    tensor: &Tensor,
    config: &ModelConfig,
    vision: &VisionConfig,
) -> Option<(DType, Option<Vec<usize>>)> {
    let hidden = config.hidden_size;
    let heads = config.num_attention_heads;
    let head_dim = config.head_dim;
    let q_lora = config.q_lora_rank;
    let o_lora = config.o_lora_rank;
    let o_groups = config.o_groups;
    let inter = config.moe_intermediate_size;
    let vocab = config.vocab_size;
    let vi = vision.intermediate_size;
    let vh = vision.hidden_size;

    match tensor.cat {
        Cat::Text(_) | Cat::Mtp(_) => {
            let suffix = suffix_of(&tensor.name)?;
            let is_mtp = matches!(tensor.cat, Cat::Mtp(_));
            let n_experts = if is_mtp {
                config.dspark_n_routed_experts
            } else {
                config.n_routed_experts
            };
            let normalized = normalize_suffix(suffix);
            let spec = match normalized.as_str() {
                "attn.attn_sink" => (DType::F32, Some(vec![heads])),
                "attn.q_norm.weight" => (DType::Bf16, Some(vec![q_lora])),
                "attn.kv_norm.weight" => (DType::Bf16, Some(vec![head_dim])),
                "attn_norm.weight" | "ffn_norm.weight" => (DType::Bf16, Some(vec![hidden])),
                "ffn.gate.weight" => (DType::Bf16, Some(vec![n_experts, hidden])),
                "ffn.gate.bias" | "ffn.gate.bias_vl" => (DType::F32, Some(vec![n_experts])),
                "attn.wkv.weight" => (DType::F8E4M3, Some(vec![head_dim, hidden])),
                "attn.wkv.scale" => (DType::F8E8M0, Some(scale2(head_dim, hidden))),
                "attn.wq_a.weight" => (DType::F8E4M3, Some(vec![q_lora, hidden])),
                "attn.wq_a.scale" => (DType::F8E8M0, Some(scale2(q_lora, hidden))),
                "attn.wq_b.weight" => (DType::F8E4M3, Some(vec![heads * head_dim, q_lora])),
                "attn.wq_b.scale" => (DType::F8E8M0, Some(scale2(heads * head_dim, q_lora))),
                "attn.wo_a.weight" => {
                    (DType::F8E4M3, Some(vec![o_groups * o_lora, heads * head_dim / o_groups]))
                }
                "attn.wo_a.scale" => {
                    (DType::F8E8M0, Some(scale2(o_groups * o_lora, heads * head_dim / o_groups)))
                }
                "attn.wo_b.weight" => (DType::F8E4M3, Some(vec![hidden, o_groups * o_lora])),
                "attn.wo_b.scale" => (DType::F8E8M0, Some(scale2(hidden, o_groups * o_lora))),
                "ffn.shared_experts.w1.weight" | "ffn.shared_experts.w3.weight" => {
                    (DType::F8E4M3, Some(vec![inter, hidden]))
                }
                "ffn.shared_experts.w1.scale" | "ffn.shared_experts.w3.scale" => {
                    (DType::F8E8M0, Some(scale2(inter, hidden)))
                }
                "ffn.shared_experts.w2.weight" => (DType::F8E4M3, Some(vec![hidden, inter])),
                "ffn.shared_experts.w2.scale" => (DType::F8E8M0, Some(scale2(hidden, inter))),
                "ffn.experts.E.w1.weight" | "ffn.experts.E.w3.weight" => {
                    (DType::I8, Some(vec![inter, hidden / 2]))
                }
                "ffn.experts.E.w2.weight" => (DType::I8, Some(vec![hidden, inter / 2])),
                "ffn.experts.E.w1.scale" | "ffn.experts.E.w3.scale" => {
                    (DType::F8E8M0, Some(vec![inter, hidden.div_ceil(WEIGHT_BLOCK)]))
                }
                "ffn.experts.E.w2.scale" => {
                    (DType::F8E8M0, Some(vec![hidden, inter.div_ceil(WEIGHT_BLOCK)]))
                }
                "attn.compressor.norm.weight" => (DType::Bf16, Some(vec![head_dim])),
                "attn.compressor.wkv.weight" | "attn.compressor.wgate.weight" => {
                    (DType::Bf16, Some(vec![head_dim, hidden]))
                }
                "attn.indexer.wq_b.weight" => (
                    DType::F8E4M3,
                    Some(vec![
                        config.index_n_heads * config.index_head_dim,
                        q_lora,
                    ]),
                ),
                "attn.indexer.wq_b.scale" => (
                    DType::F8E8M0,
                    Some(scale2(config.index_n_heads * config.index_head_dim, q_lora)),
                ),
                "attn.indexer.wk.weight" => {
                    (DType::Bf16, Some(vec![config.index_head_dim, head_dim]))
                }
                "attn.indexer.k_norm.weight" => {
                    (DType::Bf16, Some(vec![config.index_head_dim]))
                }
                "attn.indexer.weights_proj.weight" => {
                    (DType::Bf16, Some(vec![config.index_n_heads, hidden]))
                }
                // The reference shapes these as [hc_mult, hidden] (the per-dim
                // RMSNorm gates of engram_parameters.py:72-73), not as [ngram,
                // hidden]. Both are 4 in this config, so the value below is
                // right but its provenance is not; the shim geometry gate
                // (ds41f-shim/src/w6_engram.rs) pins hc_mult with a
                // counterexample.
                "engram.q_weight" | "engram.k_weight" => {
                    (DType::Bf16, Some(vec![config.engram_max_ngram_size, hidden]))
                }
                "engram.embed.weight" => {
                    let index = config
                        .engram_layer_ids
                        .iter()
                        .position(|layer| *layer == layer_of(tensor))
                        .unwrap_or(0);
                    let rows = config.engram_num_embeddings.get(index).copied().unwrap_or(0);
                    (DType::F8E4M3, Some(vec![rows, config.engram_head_dim]))
                }
                "engram.embed.scale" => {
                    let index = config
                        .engram_layer_ids
                        .iter()
                        .position(|layer| *layer == layer_of(tensor))
                        .unwrap_or(0);
                    let rows = config.engram_num_embeddings.get(index).copied().unwrap_or(0);
                    (
                        DType::F8E8M0,
                        Some(vec![rows, config.engram_head_dim.div_ceil(WEIGHT_BLOCK)]),
                    )
                }
                "engram.wkv.weight" => (DType::F8E4M3, None),
                "engram.wkv.scale" => (DType::F8E8M0, None),
                "main_proj.weight" => (DType::F8E4M3, None),
                "main_proj.scale" => (DType::F8E8M0, None),
                "main_norm.weight" | "norm.weight" => (DType::Bf16, Some(vec![hidden])),
                "hc_attn_base" | "hc_attn_fn" | "hc_attn_scale" | "hc_ffn_base" | "hc_ffn_fn"
                | "hc_ffn_scale" => (DType::F32, None),
                // Head-only tensors in this checkpoint are not shaped by the
                // text config, so they are reported without a shape claim.
                "markov_head.embed.weight"
                | "markov_head.head.weight"
                | "confidence_head.proj.weight" => return None,
                _ => return None,
            };
            Some(spec)
        }
        Cat::Vision => {
            let spec = if let Some(rest) = tensor.name.strip_prefix("vision.blocks.") {
                let (_block, suffix) = rest.split_once('.')?;
                match suffix {
                    "attn.wqkv.weight" => (DType::Bf16, Some(vec![3 * vh, vh])),
                    "attn.wqkv.bias" => (DType::Bf16, Some(vec![3 * vh])),
                    "attn.wo.weight" => (DType::Bf16, Some(vec![vh, vh])),
                    "attn.wo.bias" => (DType::Bf16, Some(vec![vh])),
                    "mlp.w1.weight" => (DType::Bf16, Some(vec![2 * vi, vh])),
                    "mlp.w2.weight" => (DType::Bf16, Some(vec![vh, vi])),
                    "norm1.weight" | "norm2.weight" => (DType::Bf16, Some(vec![vh])),
                    _ => return None,
                }
            } else if let Some(rest) = tensor.name.strip_prefix("vision.") {
                match rest {
                    "patch_embed.proj.weight" => {
                        let patch = vision.patch_size * vision.patch_size * 3;
                        (DType::Bf16, Some(vec![vh, patch]))
                    }
                    "patch_embed.proj.bias" | "norm.weight" => (DType::Bf16, Some(vec![vh])),
                    _ => return None,
                }
            } else if let Some(rest) = tensor.name.strip_prefix("aligner.") {
                let down = vision.downsample_ratio * vision.downsample_ratio;
                match rest {
                    "w1.weight" => (DType::Bf16, Some(vec![hidden, vh * down])),
                    "w2.weight" => (DType::Bf16, Some(vec![hidden, hidden])),
                    "w1.bias" | "w2.bias" => (DType::Bf16, Some(vec![hidden])),
                    _ => return None,
                }
            } else {
                return None;
            };
            Some(spec)
        }
        Cat::Global => match tensor.name.as_str() {
            "embed.weight" | "head.weight" => {
                Some((DType::Bf16, Some(vec![vocab, hidden])))
            }
            "image_start" | "image_end" | "image_newline" | "norm.weight" => {
                Some((DType::Bf16, Some(vec![hidden])))
            }
            _ => None,
        },
        Cat::Head => match tensor.name.as_str() {
            "head.weight" => Some((DType::Bf16, Some(vec![vocab, hidden]))),
            "norm.weight" => Some((DType::Bf16, Some(vec![hidden]))),
            _ => None,
        },
    }
}

fn layer_of(tensor: &Tensor) -> usize {
    match tensor.cat {
        Cat::Text(layer) | Cat::Mtp(layer) => layer,
        _ => 0,
    }
}

fn normalize_suffix(suffix: &str) -> String {
    let parts: Vec<&str> = suffix.split('.').collect();
    if parts.len() > 2 && parts[0] == "ffn" && parts[1] == "experts" {
        let mut out = vec!["ffn", "experts", "E"];
        out.extend_from_slice(&parts[3..]);
        return out.join(".");
    }
    suffix.to_string()
}

fn materialized_bytes(tensor: &Tensor, bf16_weights: bool) -> u64 {
    match tensor.dtype {
        DType::F8E4M3 | DType::F8E5M2 => {
            if bf16_weights {
                tensor.logical_elements.saturating_mul(2)
            } else {
                tensor.bytes
            }
        }
        DType::I8 if tensor.is_packed_fp4() => {
            if bf16_weights {
                tensor.logical_elements.saturating_mul(2)
            } else {
                tensor.bytes
            }
        }
        _ => tensor.bytes,
    }
}

fn bytes_by_category(tensors: &[Tensor]) -> BTreeMap<&'static str, u64> {
    let mut out: BTreeMap<&'static str, u64> = BTreeMap::new();
    for tensor in tensors {
        let key = match tensor.cat {
            Cat::Global => "global",
            Cat::Head => "head",
            Cat::Text(_) if tensor.name.contains(".experts.") => "text_experts",
            Cat::Text(_) => "text_dense",
            Cat::Mtp(_) if tensor.name.contains(".experts.") => "mtp_experts",
            Cat::Mtp(_) => "mtp_dense",
            Cat::Vision => "vision",
        };
        *out.entry(key).or_default() += tensor.bytes;
    }
    out
}

fn count_by_dtype(tensors: &[Tensor]) -> BTreeMap<&'static str, (u64, u64)> {
    let mut out: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
    for tensor in tensors {
        let entry = out.entry(dtype_name(tensor.dtype)).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += tensor.bytes;
    }
    out
}

fn rule_usage(tensors: &[Tensor]) -> Value {
    let mut hits: BTreeMap<(&'static str, String), u64> = BTreeMap::new();
    for (key, _) in tables::HF_TO_MODEL_SUFFIX {
        hits.insert(("layer_suffix", (*key).to_string()), 0);
    }
    for (key, _) in tables::HF_TO_EMBED_SUFFIX {
        hits.insert(("embed_suffix", (*key).to_string()), 0);
    }
    for (key, _) in tables::HF_TO_HEAD_SUFFIX {
        hits.insert(("head_suffix", (*key).to_string()), 0);
    }
    for (key, _) in tables::HF_TO_MTP_FIRST {
        hits.insert(("mtp_first", (*key).to_string()), 0);
    }
    for (key, _) in tables::HF_TO_MTP_LAST {
        hits.insert(("mtp_last", (*key).to_string()), 0);
    }
    for (key, _) in tables::ROUTED_EXPERT_SUFFIX {
        hits.insert(("expert_rule", (*key).to_string()), 0);
    }
    // The scale companion rule is keyed by the base weight suffix; collapse it
    // into one row whose dead-rule signal is "no scale tensor at all".
    hits.insert(("scale_companion", "*".to_string()), 0);
    for (_, prefix) in tables::VISION_PREFIX {
        hits.insert(("vision_prefix", (*prefix).to_string()), 0);
    }
    for tensor in tensors {
        if let (Some(table), Some(key)) = (tensor.mapping.table, tensor.mapping.key.as_ref()) {
            let key = if table == "scale_companion" { "*".to_string() } else { key.clone() };
            *hits.entry((table, key)).or_default() += 1;
        }
    }

    let mut rename_hits: BTreeMap<&'static str, u64> = BTreeMap::new();
    for (_, hf_form) in tables::VISION_RENAME {
        rename_hits.insert(hf_form, 0);
    }
    for tensor in tensors {
        if tensor.cat != Cat::Vision {
            continue;
        }
        for (_, hf_form) in tables::VISION_RENAME {
            if tensor.name.contains(hf_form) {
                *rename_hits.entry(hf_form).or_default() += 1;
                break;
            }
        }
    }

    let mut unused: Vec<String> = Vec::new();
    let mut table_json = serde_json::Map::new();
    for table in [
        "layer_suffix",
        "embed_suffix",
        "head_suffix",
        "mtp_first",
        "mtp_last",
        "expert_rule",
        "scale_companion",
        "vision_prefix",
    ] {
        let entries: Vec<Value> = hits
            .iter()
            .filter(|((name, _), _)| *name == table)
            .map(|((_, key), count)| {
                if *count == 0 {
                    unused.push(format!("{table}:{key}"));
                }
                let internal = match table {
                    "layer_suffix" => lookup(tables::HF_TO_MODEL_SUFFIX, key),
                    "embed_suffix" => lookup(tables::HF_TO_EMBED_SUFFIX, key),
                    "head_suffix" => lookup(tables::HF_TO_HEAD_SUFFIX, key),
                    "mtp_first" => lookup(tables::HF_TO_MTP_FIRST, key),
                    "mtp_last" => lookup(tables::HF_TO_MTP_LAST, key),
                    "expert_rule" => lookup(tables::ROUTED_EXPERT_SUFFIX, key),
                    "scale_companion" => Some("<value tensor prefix>.scale"),
                    "vision_prefix" => {
                        tables::VISION_PREFIX
                            .iter()
                            .find(|(_, hf)| *hf == key.as_str())
                            .map(|(model, _)| *model)
                    }
                    _ => None,
                };
                json!({"key": key, "internal": internal, "hits": count})
            })
            .collect();
        table_json.insert(table.to_string(), Value::Array(entries));
    }
    let rename: Vec<Value> = rename_hits
        .iter()
        .map(|(hf, count)| {
            if *count == 0 {
                unused.push(format!("vision_rename:{hf}"));
            }
            json!({"hf_fragment": hf, "hits": count})
        })
        .collect();
    table_json.insert("vision_rename".to_string(), Value::Array(rename));

    // Real checkpoint names per rule: the positive oracle a future map edit has
    // to keep reproducing (see ds41f-cli/tests/audit_mapping.rs).
    let mut samples: BTreeMap<(&'static str, String), Vec<(String, String)>> = BTreeMap::new();
    for tensor in tensors {
        if let (Some(table), Some(key), Some(internal)) = (
            tensor.mapping.table,
            tensor.mapping.key.as_ref(),
            tensor.mapping.internal.as_ref(),
        ) {
            let entry = samples.entry((table, key.clone())).or_default();
            if entry.len() < 2 {
                entry.push((tensor.name.clone(), internal.clone()));
            }
        }
    }
    let sample_rows: Vec<Value> = samples
        .into_iter()
        .flat_map(|((table, key), items)| {
            items.into_iter().map(move |(hf_name, internal)| {
                json!({"table": table, "key": key, "hf_name": hf_name, "internal": internal})
            })
        })
        .collect();
    json!({
        "tables": table_json,
        "unused": unused,
        "unused_count": unused.len(),
        "mapping_samples": sample_rows,
    })
}

fn lookup(table: &'static [(&'static str, &'static str)], key: &str) -> Option<&'static str> {
    table.iter().find(|(name, _)| *name == key).map(|(_, value)| *value)
}

fn group_list<'a>(items: impl Iterator<Item = &'a Tensor>, limit: usize) -> Vec<Value> {
    let mut groups: BTreeMap<String, Vec<&Tensor>> = BTreeMap::new();
    for tensor in items {
        groups.entry(pattern(&tensor.name)).or_default().push(tensor);
    }
    groups
        .into_iter()
        .map(|(pattern, entries)| {
            let first = entries[0];
            let mut dtypes: BTreeSet<&'static str> = BTreeSet::new();
            let mut shapes: BTreeSet<String> = BTreeSet::new();
            let mut bytes = 0u64;
            let mut layers: BTreeSet<usize> = BTreeSet::new();
            for tensor in &entries {
                dtypes.insert(dtype_name(tensor.dtype));
                shapes.insert(tensor.shape_text());
                bytes += tensor.bytes;
                if let Cat::Text(layer) | Cat::Mtp(layer) = tensor.cat {
                    layers.insert(layer);
                }
            }
            let samples: Vec<String> = entries
                .iter()
                .take(limit)
                .map(|tensor| tensor.name.clone())
                .collect();
            json!({
                "pattern": pattern,
                "count": entries.len(),
                "bytes": bytes,
                "dtypes": dtypes,
                "shapes": shapes,
                "layers": layers,
                "samples": samples,
                "category": first.cat.label(),
                "first_shard": first.shard,
            })
        })
        .collect()
}

fn missing_entries(
    expected: &Expected,
    present: &BTreeSet<String>,
) -> BTreeMap<&'static str, Vec<Value>> {
    let mut groups: BTreeMap<(&'static str, String), (Vec<usize>, Vec<usize>)> = BTreeMap::new();
    for (name, scope) in &expected.names {
        if present.contains(name) {
            continue;
        }
        let suffix = name.splitn(3, '.').nth(2).unwrap_or(name.as_str());
        let entry = groups
            .entry((*scope, pattern(name)))
            .or_insert_with(|| (Vec::new(), Vec::new()));
        if let Some(rest) = name.strip_prefix("layers.") {
            if let Some((index, _)) = rest.split_once('.') {
                if let Ok(layer) = index.parse::<usize>() {
                    entry.0.push(layer);
                }
            }
        } else if let Some(rest) = name.strip_prefix("mtp.") {
            if let Some((index, _)) = rest.split_once('.') {
                if let Ok(mtp) = index.parse::<usize>() {
                    entry.0.push(mtp);
                }
            }
        } else if let Some(rest) = name.strip_prefix("vision.blocks.") {
            if let Some((index, _)) = rest.split_once('.') {
                if let Ok(block) = index.parse::<usize>() {
                    entry.0.push(block);
                }
            }
        }
        let _ = suffix;
    }
    let mut out: BTreeMap<&'static str, Vec<Value>> = BTreeMap::new();
    for ((scope, pattern), (indices, _)) in groups {
        out.entry(scope).or_default().push(json!({
            "pattern": pattern,
            "count": indices.len().max(1),
            "layers": indices,
        }));
    }
    out
}

fn core_present(tensors: &[&Tensor]) -> BTreeSet<String> {
    tensors
        .iter()
        .filter_map(|tensor| suffix_of(&tensor.name).map(|suffix| normalize_suffix(suffix)))
        .collect()
}

fn coverage(tensors: &[Tensor], config: &ModelConfig, vision: &VisionConfig, spec: &Spec) -> Value {
    let mut text_layers = Vec::new();
    let mut text_expert_counts = Vec::new();
    for layer in 0..config.num_hidden_layers {
        let layer_tensors: Vec<&Tensor> = tensors
            .iter()
            .filter(|tensor| tensor.cat == Cat::Text(layer))
            .collect();
        let present = core_present(&layer_tensors);
        let core_missing: Vec<&str> = plan::CORE_SUFFIXES
            .iter()
            .copied()
            .filter(|suffix| !present.contains(*suffix))
            .collect();
        let mut experts: BTreeSet<usize> = BTreeSet::new();
        let mut families: BTreeMap<usize, usize> = BTreeMap::new();
        for tensor in &layer_tensors {
            if let Some(expert) = expert_index(&tensor.name) {
                experts.insert(expert);
                *families.entry(expert).or_default() += 1;
            }
        }
        text_expert_counts.push(experts.len());
        let optional = spec.text_conditional_suffixes(layer);
        let optional_present = optional
            .iter()
            .filter(|suffix| present.contains(**suffix))
            .count();
        text_layers.push(json!({
            "layer": layer,
            "tensors": layer_tensors.len(),
            "core_missing": core_missing,
            "optional_expected": optional.len(),
            "optional_present": optional_present,
            "experts": experts.len(),
            "expert_families_bad": families.values().filter(|count| **count != 6).count(),
        }));
    }

    let mut mtp_layers = Vec::new();
    for mtp in 0..config.num_nextn_predict_layers {
        let layer_tensors: Vec<&Tensor> = tensors
            .iter()
            .filter(|tensor| tensor.cat == Cat::Mtp(mtp))
            .collect();
        let present = core_present(&layer_tensors);
        let core_missing: Vec<&str> = plan::CORE_SUFFIXES
            .iter()
            .copied()
            .filter(|suffix| !present.contains(*suffix))
            .collect();
        let mut experts: BTreeSet<usize> = BTreeSet::new();
        let mut families: BTreeMap<usize, usize> = BTreeMap::new();
        for tensor in &layer_tensors {
            if let Some(expert) = expert_index(&tensor.name) {
                experts.insert(expert);
                *families.entry(expert).or_default() += 1;
            }
        }
        let extras_expected = spec.mtp_extra_suffixes(mtp);
        let extras_present: Vec<&str> = extras_expected
            .iter()
            .copied()
            .filter(|suffix| present.contains(*suffix))
            .collect();
        mtp_layers.push(json!({
            "mtp": mtp,
            "tensors": layer_tensors.len(),
            "core_missing": core_missing,
            "extras_expected": extras_expected.len(),
            "extras_present": extras_present,
            "experts": experts.len(),
            "expert_families_bad": families.values().filter(|count| **count != 6).count(),
        }));
    }

    let mut block_counts: BTreeMap<usize, usize> = BTreeMap::new();
    for tensor in tensors.iter().filter(|tensor| tensor.cat == Cat::Vision) {
        if let Some(rest) = tensor.name.strip_prefix("vision.blocks.") {
            if let Some((index, _)) = rest.split_once('.') {
                if let Ok(block) = index.parse::<usize>() {
                    *block_counts.entry(block).or_default() += 1;
                }
            }
        }
    }
    let blocks_present = block_counts.len();
    let blocks_missing: Vec<usize> = (0..vision.num_hidden_layers)
        .filter(|block| !block_counts.contains_key(block))
        .collect();
    let block_bad: Vec<usize> = block_counts
        .iter()
        .filter(|(_, count)| **count != 8)
        .map(|(block, _)| *block)
        .collect();
    let vision_tensor_count = tensors.iter().filter(|tensor| tensor.cat == Cat::Vision).count();
    let has_patch = tensors
        .iter()
        .any(|tensor| tensor.name == "vision.patch_embed.proj.weight");
    let has_norm = tensors.iter().any(|tensor| tensor.name == "vision.norm.weight");
    let aligner = tensors
        .iter()
        .filter(|tensor| tensor.name.starts_with("aligner."))
        .count();

    let text_min = text_expert_counts.iter().copied().min().unwrap_or(0);
    let text_max = text_expert_counts.iter().copied().max().unwrap_or(0);
    let text_wrong: Vec<usize> = text_expert_counts
        .iter()
        .enumerate()
        .filter(|(_, count)| **count != config.n_routed_experts)
        .map(|(layer, _)| layer)
        .collect();

    json!({
        "text_layers": text_layers,
        "mtp_layers": mtp_layers,
        "experts": {
            "text_expected": config.n_routed_experts,
            "text_min": text_min,
            "text_max": text_max,
            "text_layers_wrong": text_wrong,
            "mtp_expected": config.dspark_n_routed_experts,
        },
        "vision": {
            "expected_blocks": vision.num_hidden_layers,
            "blocks_present": blocks_present,
            "blocks_missing": blocks_missing,
            "blocks_with_wrong_tensor_count": block_bad,
            "tensors": vision_tensor_count,
            "patch_embed_weight": has_patch,
            "final_norm": has_norm,
            "aligner_tensors": aligner,
        },
        "dspark_target_layers": config.dspark_target_layer_ids,
    })
}

/// Runs the audit and returns a JSON report plus the number of gate gaps.
pub fn run(dir: &Path) -> Result<(Value, usize), String> {
    let config_path = dir.join("config.json");
    let config_text = std::fs::read_to_string(&config_path)
        .map_err(|e| format!("read {}: {e}", config_path.display()))?;
    let config = ModelConfig::from_json(&config_text)
        .map_err(|e| format!("{}: {e}", config_path.display()))?;
    let vision = VisionConfig::from_json(&config_text)
        .map_err(|e| format!("{}: {e}", config_path.display()))?;
    let root: Value = serde_json::from_str(&config_text)
        .map_err(|e| format!("parse {}: {e}", config_path.display()))?;
    if root.get("model_type").and_then(Value::as_str) != Some("deepseek_v41") {
        return Err(format!(
            "checkpoint model_type is {:?}, expected deepseek_v41: refusing to adapt the map",
            root.get("model_type")
        ));
    }

    let spec = config.plan_spec(vision.num_hidden_layers);
    spec.validate()
        .map_err(|issues| format!("config-derived plan spec is incoherent: {issues:?}"))?;
    let index = read_index(dir)?;
    let (mut tensors, mut issues, header_bytes, index_mismatch) =
        read_actual(dir, &index, spec.layout())?;
    finish_classification(&mut tensors, spec.layout());

    let plan = plan::build_plan(dir, &spec)?;
    let plan_issues = plan.validate().err().unwrap_or_default();
    let plan_layer_issues =
        plan.check_layer_coverage(spec.n_layer).err().unwrap_or_default();
    let plan_expected_issues = plan.check_expected(&spec).err().unwrap_or_default();
    let plan_bytes = plan.total_bytes().ok();

    let present: BTreeSet<String> = tensors.iter().map(|tensor| tensor.name.clone()).collect();
    let expected = build_expected(&spec);
    let missing = missing_entries(&expected, &present);

    let mut shape_mismatches: Vec<Value> = Vec::new();
    let mut dtype_mismatches: Vec<Value> = Vec::new();
    for tensor in &tensors {
        if let Some((want_dtype, want_shape)) = expected_spec(tensor, &config, &vision) {
            if tensor.dtype != want_dtype {
                dtype_mismatches.push(json!({
                    "name": tensor.name,
                    "actual": dtype_name(tensor.dtype),
                    "expected": dtype_name(want_dtype),
                    "shard": tensor.shard,
                }));
            }
            if let Some(want) = want_shape {
                if tensor.shape != want {
                    shape_mismatches.push(json!({
                        "name": tensor.name,
                        "actual": tensor.shape_text(),
                        "expected": want.iter().map(|dim| dim.to_string()).collect::<Vec<_>>().join("x"),
                        "shard": tensor.shard,
                    }));
                }
            }
        }
    }

    let usage = rule_usage(&tensors);
    let unmapped: Vec<&Tensor> = tensors
        .iter()
        .filter(|tensor| tensor.mapping.kind == MatchKind::Unmapped)
        .collect();
    let passthrough: Vec<&Tensor> = tensors
        .iter()
        .filter(|tensor| tensor.mapping.kind == MatchKind::Passthrough)
        .collect();
    let tied_present: Vec<&Tensor> = tensors
        .iter()
        .filter(|tensor| names::is_tied_mtp(&tensor.name))
        .collect();

    let text_bytes: u64 = tensors
        .iter()
        .filter(|tensor| matches!(tensor.cat, Cat::Text(_)))
        .map(|tensor| tensor.bytes)
        .sum();
    let mtp_bytes: u64 = tensors
        .iter()
        .filter(|tensor| matches!(tensor.cat, Cat::Mtp(_)))
        .map(|tensor| tensor.bytes)
        .sum();
    let vision_bytes: u64 = tensors
        .iter()
        .filter(|tensor| tensor.cat == Cat::Vision)
        .map(|tensor| tensor.bytes)
        .sum();
    let global_bytes: u64 = tensors
        .iter()
        .filter(|tensor| matches!(tensor.cat, Cat::Global | Cat::Head))
        .map(|tensor| tensor.bytes)
        .sum();
    let total_bytes: u64 = tensors.iter().map(|tensor| tensor.bytes).sum();
    let bf16_bytes: u64 = tensors
        .iter()
        .map(|tensor| materialized_bytes(tensor, true))
        .sum();
    let native_bytes: u64 = tensors
        .iter()
        .map(|tensor| materialized_bytes(tensor, false))
        .sum();
    let scale_bytes: u64 = tensors
        .iter()
        .filter(|tensor| tensor.dtype == DType::F8E8M0)
        .map(|tensor| tensor.bytes)
        .sum();
    let scale_count = tensors
        .iter()
        .filter(|tensor| tensor.dtype == DType::F8E8M0)
        .count();
    let fp4_count = tensors.iter().filter(|tensor| tensor.is_packed_fp4()).count();
    let fp4_bytes: u64 = tensors
        .iter()
        .filter(|tensor| tensor.is_packed_fp4())
        .map(|tensor| tensor.bytes)
        .sum();
    let fp4_logical: u64 = tensors
        .iter()
        .filter(|tensor| tensor.is_packed_fp4())
        .map(|tensor| tensor.logical_elements)
        .sum();

    let mut by_category: serde_json::Map<String, Value> = serde_json::Map::new();
    for (key, value) in bytes_by_category(&tensors) {
        by_category.insert(key.to_string(), json!(value));
    }
    let mut by_dtype: serde_json::Map<String, Value> = serde_json::Map::new();
    for (key, (count, bytes)) in count_by_dtype(&tensors) {
        by_dtype.insert(key.to_string(), json!({"count": count, "bytes": bytes}));
    }
    let mut counts: serde_json::Map<String, Value> = serde_json::Map::new();
    counts.insert("tensors".to_string(), json!(tensors.len()));
    counts.insert("shards".to_string(), json!(index.shards.len()));
    counts.insert("index_entries".to_string(), json!(index.names.len()));
    counts.insert("text".to_string(), json!(tensors.iter().filter(|t| matches!(t.cat, Cat::Text(_))).count()));
    counts.insert("mtp".to_string(), json!(tensors.iter().filter(|t| matches!(t.cat, Cat::Mtp(_))).count()));
    counts.insert("vision".to_string(), json!(tensors.iter().filter(|t| t.cat == Cat::Vision).count()));
    counts.insert("global_head".to_string(), json!(tensors.iter().filter(|t| matches!(t.cat, Cat::Global | Cat::Head)).count()));
    counts.insert("exact".to_string(), json!(tensors.iter().filter(|t| t.mapping.kind == MatchKind::Exact).count()));
    counts.insert("vision_mapped".to_string(), json!(tensors.iter().filter(|t| t.mapping.kind == MatchKind::Vision).count()));
    counts.insert("passthrough".to_string(), json!(passthrough.len()));
    counts.insert("unmapped".to_string(), json!(unmapped.len()));
    counts.insert("tied_present".to_string(), json!(tied_present.len()));
    counts.insert("scales".to_string(), json!(scale_count));
    counts.insert("fp4_experts".to_string(), json!(fp4_count));

    let coverage_json = coverage(&tensors, &config, &vision, &spec);

    let mut config_json = serde_json::Map::new();
    config_json.insert("model_type".to_string(), json!("deepseek_v41"));
    config_json.insert("num_hidden_layers".to_string(), json!(config.num_hidden_layers));
    config_json.insert("n_routed_experts".to_string(), json!(config.n_routed_experts));
    config_json.insert("num_nextn_predict_layers".to_string(), json!(config.num_nextn_predict_layers));
    config_json.insert("hidden_size".to_string(), json!(config.hidden_size));
    config_json.insert("num_attention_heads".to_string(), json!(config.num_attention_heads));
    config_json.insert("head_dim".to_string(), json!(config.head_dim));
    config_json.insert("vocab_size".to_string(), json!(config.vocab_size));
    config_json.insert("tie_word_embeddings".to_string(), json!(config.tie_word_embeddings));
    config_json.insert("vision_layers".to_string(), json!(vision.num_hidden_layers));
    config_json.insert("vision_hidden".to_string(), json!(vision.hidden_size));
    config_json.insert("compress_ratios".to_string(), json!(config.compress_ratios));
    config_json.insert("kv_source_layers".to_string(), json!(config.kv_source_layer_ids));
    config_json.insert("index_source_layers".to_string(), json!(config.index_source_layer_ids));
    config_json.insert("engram_layers".to_string(), json!(config.engram_layer_ids));
    config_json.insert("engram_num_embeddings".to_string(), json!(config.engram_num_embeddings));
    config_json.insert("engram_head_dim".to_string(), json!(config.engram_head_dim));
    config_json.insert("dspark_n_routed".to_string(), json!(config.dspark_n_routed_experts));
    config_json.insert("dspark_target_layers".to_string(), json!(config.dspark_target_layer_ids));
    config_json.insert("quant".to_string(), json!({
        "quant_method": config.quant.quant_method,
        "activation_scheme": config.quant.activation_scheme,
        "weight_block_size": config.quant.weight_block_size,
        "scale_fmt": config.quant.scale_fmt,
        "expert_dtype": config.quant.expert_dtype,
    }));
    config_json.insert("plan_expected_names".to_string(), json!(spec.expected_names().len()));

    let mut gaps: Vec<Value> = Vec::new();
    let mut add_gap = |code: &str, count: usize, detail: String, samples: Vec<String>| {
        gaps.push(json!({
            "code": code,
            "count": count,
            "detail": detail,
            "samples": samples,
        }));
    };
    let pinned = [
        ("num_hidden_layers", config.num_hidden_layers, 40usize),
        ("n_routed_experts", config.n_routed_experts, 384),
        ("num_nextn_predict_layers", config.num_nextn_predict_layers, 3),
        ("hidden_size", config.hidden_size, 5120),
        ("num_attention_heads", config.num_attention_heads, 64),
        ("head_dim", config.head_dim, 512),
        ("vocab_size", config.vocab_size, 129280),
    ];
    let config_bad: Vec<String> = pinned
        .iter()
        .filter(|(_, actual, want)| actual != want)
        .map(|(name, actual, want)| format!("{name}={actual}, pinned {want}"))
        .collect();
    if !config_bad.is_empty() {
        add_gap(
            "config_vs_pinned",
            config_bad.len(),
            "checkpoint config does not match the pinned model".to_string(),
            config_bad,
        );
    }
    if !unmapped.is_empty() {
        add_gap(
            "unmapped_tensors",
            unmapped.len(),
            "tensors no map rule names, not even the pass-through fallback".to_string(),
            unmapped.iter().take(10).map(|tensor| tensor.name.clone()).collect(),
        );
    }
    if !passthrough.is_empty() {
        let expert_weights = passthrough
            .iter()
            .filter(|tensor| tensor.name.contains(".experts.") && !tensor.name.ends_with(".scale"))
            .count();
        let expert_scales = passthrough
            .iter()
            .filter(|tensor| tensor.name.contains(".experts.") && tensor.name.ends_with(".scale"))
            .count();
        let dense_scales = passthrough
            .iter()
            .filter(|tensor| !tensor.name.contains(".experts.") && tensor.name.ends_with(".scale"))
            .count();
        add_gap(
            "passthrough_mapping",
            passthrough.len(),
            format!(
                "{expert_weights} routed-expert weights, {expert_scales} expert scales and {dense_scales} dense scale companions only survive the pass-through fallback; the map has no explicit rule for them"
            ),
            passthrough.iter().take(10).map(|tensor| tensor.name.clone()).collect(),
        );
    }
    let unused_rules = usage
        .get("unused_count")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    if unused_rules > 0 {
        let samples = usage
            .get("unused")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .take(20)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        add_gap(
            "unused_map_rules",
            unused_rules,
            "map rules that no tensor exercises: the table names a tensor this checkpoint does not carry".to_string(),
            samples,
        );
    }
    for (scope, entries) in &missing {
        if entries.is_empty() {
            continue;
        }
        let count: usize = entries
            .iter()
            .map(|entry| entry.get("count").and_then(Value::as_u64).unwrap_or(0) as usize)
            .sum();
        let samples: Vec<String> = entries
            .iter()
            .filter_map(|entry| entry.get("pattern").and_then(Value::as_str))
            .take(20)
            .map(str::to_string)
            .collect();
        add_gap(
            &format!("missing_{scope}"),
            count,
            format!("names the map expects in the {scope} category are absent from the checkpoint"),
            samples,
        );
    }
    if !shape_mismatches.is_empty() {
        add_gap(
            "shape_mismatch",
            shape_mismatches.len(),
            "tensors whose header shape disagrees with the config-derived shape".to_string(),
            shape_mismatches
                .iter()
                .filter_map(|entry| entry.get("name").and_then(Value::as_str))
                .take(20)
                .map(str::to_string)
                .collect(),
        );
    }
    if !dtype_mismatches.is_empty() {
        add_gap(
            "dtype_mismatch",
            dtype_mismatches.len(),
            "tensors whose header dtype disagrees with the config-derived dtype".to_string(),
            dtype_mismatches
                .iter()
                .filter_map(|entry| entry.get("name").and_then(Value::as_str))
                .take(20)
                .map(str::to_string)
                .collect(),
        );
    }
    let expert_wrong = coverage_json
        .get("experts")
        .and_then(|experts| experts.get("text_layers_wrong"))
        .and_then(Value::as_array)
        .map(|layers| layers.len())
        .unwrap_or(0);
    if expert_wrong > 0 {
        add_gap(
            "expert_coverage",
            expert_wrong,
            format!("text layers without exactly {} routed experts", config.n_routed_experts),
            Vec::new(),
        );
    }
    let vision_missing_blocks = coverage_json
        .get("vision")
        .and_then(|vision| vision.get("blocks_missing"))
        .and_then(Value::as_array)
        .map(|blocks| blocks.len())
        .unwrap_or(0);
    if vision_missing_blocks > 0 {
        add_gap(
            "vision_coverage",
            vision_missing_blocks,
            "vision blocks absent from the checkpoint".to_string(),
            Vec::new(),
        );
    }
    if index_mismatch > 0 {
        add_gap(
            "index_header_mismatch",
            index_mismatch as usize,
            "index.json and shard headers disagree".to_string(),
            issues.iter().take(10).cloned().collect(),
        );
    }
    if !plan_issues.is_empty() || !plan_layer_issues.is_empty() {
        let count = plan_issues.len() + plan_layer_issues.len();
        let mut samples = plan_issues.clone();
        samples.extend(plan_layer_issues.iter().cloned());
        add_gap(
            "plan_issues",
            count,
            "load plan validation or layer coverage failed".to_string(),
            samples.into_iter().take(10).collect(),
        );
    }
    let plan_expected_issues_count = plan_expected_issues.len();
    if !plan_expected_issues.is_empty() {
        add_gap(
            "plan_expected",
            plan_expected_issues.len(),
            "the config-derived plan expectation names tensors the plan did not see".to_string(),
            plan_expected_issues.into_iter().take(10).collect(),
        );
    }
    if plan_bytes.is_none() {
        add_gap(
            "plan_total_bytes",
            1,
            "load plan could not compute total bytes".to_string(),
            Vec::new(),
        );
    }
    issues.retain(|issue| !issue.contains("index lists") && !issue.contains("header carries"));
    let gate_gaps = gaps.len();

    let mut report = serde_json::Map::new();
    report.insert("schema".to_string(), json!("dsv41f-weight-audit-v1"));
    report.insert(
        "checkpoint".to_string(),
        json!({
            "dir": dir.display().to_string(),
            "shards": index.shards.len(),
            "index_entries": index.names.len(),
            "header_tensors": tensors.len(),
            "index_total_size": index.total_size,
            "header_bytes": header_bytes,
            "payload_bytes": total_bytes,
            "payload_delta_vs_index_total": total_bytes as i128 - index.total_size as i128,
            "header_only_or_index_only": index_mismatch,
            "issues": issues,
        }),
    );
    report.insert("config".to_string(), Value::Object(config_json));
    report.insert("counts".to_string(), Value::Object(counts));
    report.insert(
        "bytes".to_string(),
        json!({
            "total": total_bytes,
            "scale_bytes": scale_bytes,
            "fp4_expert_bytes": fp4_bytes,
            "fp4_expert_logical_elements": fp4_logical,
            "text": text_bytes,
            "mtp": mtp_bytes,
            "vision": vision_bytes,
            "global_head": global_bytes,
            "by_category": Value::Object(by_category),
        }),
    );
    report.insert("by_dtype".to_string(), Value::Object(by_dtype));
    report.insert("rule_usage".to_string(), usage);
    report.insert(
        "unmapped".to_string(),
        json!({"count": unmapped.len(), "groups": group_list(unmapped.iter().copied(), 5)}),
    );
    report.insert(
        "passthrough".to_string(),
        json!({
            "count": passthrough.len(),
            "bytes": passthrough.iter().map(|tensor| tensor.bytes).sum::<u64>(),
            "groups": group_list(passthrough.iter().copied(), 3),
        }),
    );
    report.insert(
        "missing".to_string(),
        json!({
            "text": missing.get("text").cloned().unwrap_or_default(),
            "mtp": missing.get("mtp").cloned().unwrap_or_default(),
            "vision": missing.get("vision").cloned().unwrap_or_default(),
            "global": missing.get("global").cloned().unwrap_or_default(),
        }),
    );
    report.insert(
        "mismatches".to_string(),
        json!({"shape": shape_mismatches, "dtype": dtype_mismatches}),
    );
    report.insert("coverage".to_string(), coverage_json);
    report.insert(
        "plan".to_string(),
        json!({
            "items": plan.items.len(),
            "tied": plan.tied.len(),
            "unmapped": plan.unmapped.len(),
            "total_bytes": plan_bytes,
            "expected_names": spec.expected_names().len(),
            "missing_expected": plan_expected_issues_count,
            "validate_issues": plan_issues,
            "layer_coverage_issues": plan_layer_issues,
        }),
    );
    report.insert(
        "memory".to_string(),
        json!({
            "on_disk_bytes": total_bytes,
            "native_fp8_fp4_bytes": native_bytes,
            "materialized_bf16_bytes": bf16_bytes,
            "note": "materialized_bf16 converts FP8/FP4 weights to 2 bytes per logical element and keeps F32 auxiliaries/scales at their stored width; native keeps quantized bytes",
            "b200_8x_hbm_bytes": 8u64 * 192u64 * 1024 * 1024 * 1024,
        }),
    );
    report.insert(
        "format_notes".to_string(),
        json!([
            {
                "kind": "fp4_experts",
                "count": fp4_count,
                "bytes": fp4_bytes,
                "detail": "routed experts are I8 packed FP4: header shape last dim is half the logical dim; the loader must unpack, not dequantize as int8",
                "blocking_for_w5": true
            },
            {
                "kind": "ue8m0_scales",
                "count": scale_count,
                "bytes": scale_bytes,
                "detail": "all FP8/FP4 weight scales are F8_E8M0 (1 byte); dense weights use 32x32 blocks, experts and engram embedding use 1x32 rows",
                "blocking_for_w5": true
            },
            {
                "kind": "conditional_layers",
                "detail": "compressor/indexer/engram exist only on kv_source_layer_ids / index_source_layer_ids / engram_layer_ids; the expectation table and the plan spec are derived from those lists (layer 20 has ratio 1 and no compressor gate)",
                "blocking_for_w5": false
            },
            {
                "kind": "mtp_shared_head",
                "detail": "main_proj/main_norm exist only on mtp.0 and norm/markov/confidence only on the last block; the plan spec expects first/last extras per config",
                "blocking_for_w5": false
            },
            {
                "kind": "shifted_hc_head",
                "detail": "the checkpoint is a shifted HC model: hc_head_base/fn/scale do not exist (hc.py HCHead: the shifted ckpt has no head parameters), so the map has no rule for them",
                "blocking_for_w5": false
            }
        ]),
    );
    report.insert(
        "gaps".to_string(),
        json!({"count": gate_gaps, "items": gaps}),
    );
    report.insert(
        "verdict".to_string(),
        json!({
            "pass": gate_gaps == 0,
            "gate": "G-W5-2 weight field table zero gaps",
            "gate_gaps": gate_gaps,
        }),
    );
    Ok((Value::Object(report), gate_gaps))
}
