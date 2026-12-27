//! Weight registry, shard planner, and EP8 sharding contract for GLM-5.3-Flash (`glm53f`).
//!
//! Parses `model.safetensors.index.json` and shard headers across all 62 shards (76,108 tensors,
//! 305.778 GiB), classifies every tensor under `model.language_model.*`, `model.visual.*`, and
//! `lm_head.weight`, and validates the exact EP8 split (`288 / 8 = 36` routed experts per rank).

use std::collections::BTreeMap;
use std::path::Path;

use crate::flash_config::Glm53fFlashConfig;
use crate::weights::safetensors::{load_index, merge_shards, Dtype, MergedStore, TensorInfo};
use crate::{Error, Result};

/// Semantic role of one tensor in a GLM-5.3-Flash checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FlashTensorRole {
    EmbedTokens,
    FinalNorm,
    LmHead,
    LayerNorm { layer: u32, kind: String },
    Mhc { layer: u32, block: String, field: String },
    KdaAttn { layer: u32, field: String },
    DsaMla { layer: u32, field: String, is_scale: bool },
    KpoolIndexer { layer: u32, field: String },
    DenseMlp { layer: u32, proj: String, is_scale: bool },
    MoeGate { layer: u32, field: String },
    SharedExpert { layer: u32, proj: String, is_scale: bool },
    RoutedExpert { layer: u32, expert: u32, proj: String, is_scale: bool },
    MtpHead { layer: u32, field: String },
    Vision { subpath: String },
}

/// Summary statistics of a classified GLM-5.3-Flash checkpoint.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FlashWeightSummary {
    pub total_tensors: usize,
    pub total_bytes: u64,
    pub routed_expert_tensors: usize,
    pub routed_expert_bytes: u64,
    pub mtp_tensors: usize,
    pub mtp_bytes: u64,
    pub vision_tensors: usize,
    pub vision_bytes: u64,
    pub replicated_trunk_bytes: u64,
}

impl FlashWeightSummary {
    /// Per-GPU weight bytes under DP8 Attention + EP8 MoE (main + MTP + ViT).
    pub fn per_gpu_bytes_dp8_ep8(&self, mtp_routed_bytes: u64) -> u64 {
        let main_routed_per_gpu = self.routed_expert_bytes / 8;
        let mtp_routed_per_gpu = mtp_routed_bytes / 8;
        let mtp_replicated = self.mtp_bytes.saturating_sub(mtp_routed_bytes);
        self.replicated_trunk_bytes
            + main_routed_per_gpu
            + mtp_replicated
            + mtp_routed_per_gpu
            + self.vision_bytes
    }
}

/// Classify a single GLM-5.3-Flash safetensors key.
pub fn classify_flash_key(name: &str) -> Result<FlashTensorRole> {
    if name == "model.language_model.embed_tokens.weight" {
        return Ok(FlashTensorRole::EmbedTokens);
    }
    if name == "model.language_model.norm.weight" {
        return Ok(FlashTensorRole::FinalNorm);
    }
    if name == "lm_head.weight" {
        return Ok(FlashTensorRole::LmHead);
    }
    if let Some(sub) = name.strip_prefix("model.visual.") {
        return Ok(FlashTensorRole::Vision {
            subpath: sub.to_string(),
        });
    }
    let rest = name
        .strip_prefix("model.language_model.layers.")
        .ok_or_else(|| Error::new(format!("glm53f-weights: unrecognized key '{name}'")))?;
    let (layer_str, tail) = rest
        .split_once('.')
        .ok_or_else(|| Error::new(format!("glm53f-weights: malformed layer key '{name}'")))?;
    let layer: u32 = layer_str
        .parse()
        .map_err(|_| Error::new(format!("glm53f-weights: invalid layer id in '{name}'")))?;

    if tail == "input_layernorm.weight" || tail == "post_attention_layernorm.weight" {
        return Ok(FlashTensorRole::LayerNorm {
            layer,
            kind: tail.to_string(),
        });
    }
    if let Some(f) = tail.strip_prefix("hc_attn_") {
        return Ok(FlashTensorRole::Mhc {
            layer,
            block: "attn".to_string(),
            field: f.to_string(),
        });
    }
    if let Some(f) = tail.strip_prefix("hc_ffn_") {
        return Ok(FlashTensorRole::Mhc {
            layer,
            block: "ffn".to_string(),
            field: f.to_string(),
        });
    }
    if tail == "eh_proj.weight"
        || tail == "enorm.weight"
        || tail == "hnorm.weight"
        || tail == "shared_head.norm.weight"
    {
        return Ok(FlashTensorRole::MtpHead {
            layer,
            field: tail.to_string(),
        });
    }
    if let Some(idx_sub) = tail.strip_prefix("self_attn.indexer.") {
        return Ok(FlashTensorRole::KpoolIndexer {
            layer,
            field: idx_sub.to_string(),
        });
    }
    if let Some(attn_sub) = tail.strip_prefix("self_attn.") {
        if attn_sub.starts_with("q_a_")
            || attn_sub.starts_with("q_b_")
            || attn_sub.starts_with("kv_a_")
            || attn_sub.starts_with("kv_b_")
        {
            let is_scale = attn_sub.ends_with(".weight_scale_inv");
            return Ok(FlashTensorRole::DsaMla {
                layer,
                field: attn_sub.to_string(),
                is_scale,
            });
        }
        if attn_sub == "o_proj.weight" || attn_sub == "o_proj.weight_scale_inv" {
            // `o_proj` exists on both KDA (BF16, no scale) and DSA (FP8 + scale).
            let is_scale = attn_sub.ends_with(".weight_scale_inv");
            return Ok(FlashTensorRole::DsaMla {
                layer,
                field: attn_sub.to_string(),
                is_scale,
            });
        }
        return Ok(FlashTensorRole::KdaAttn {
            layer,
            field: attn_sub.to_string(),
        });
    }
    if let Some(exp_rest) = tail.strip_prefix("mlp.experts.") {
        let (eid_str, proj_tail) = exp_rest
            .split_once('.')
            .ok_or_else(|| Error::new(format!("glm53f-weights: malformed expert key '{name}'")))?;
        let expert: u32 = eid_str
            .parse()
            .map_err(|_| Error::new(format!("glm53f-weights: invalid expert id in '{name}'")))?;
        let is_scale = proj_tail.ends_with(".weight_scale_inv");
        let proj = proj_tail
            .trim_end_matches(".weight_scale_inv")
            .trim_end_matches(".weight")
            .to_string();
        return Ok(FlashTensorRole::RoutedExpert {
            layer,
            expert,
            proj,
            is_scale,
        });
    }
    if let Some(se_tail) = tail.strip_prefix("mlp.shared_experts.") {
        let is_scale = se_tail.ends_with(".weight_scale_inv");
        let proj = se_tail
            .trim_end_matches(".weight_scale_inv")
            .trim_end_matches(".weight")
            .to_string();
        return Ok(FlashTensorRole::SharedExpert {
            layer,
            proj,
            is_scale,
        });
    }
    if let Some(gate_tail) = tail.strip_prefix("mlp.gate.") {
        return Ok(FlashTensorRole::MoeGate {
            layer,
            field: gate_tail.to_string(),
        });
    }
    if let Some(mlp_tail) = tail.strip_prefix("mlp.") {
        let is_scale = mlp_tail.ends_with(".weight_scale_inv");
        let proj = mlp_tail
            .trim_end_matches(".weight_scale_inv")
            .trim_end_matches(".weight")
            .to_string();
        return Ok(FlashTensorRole::DenseMlp {
            layer,
            proj,
            is_scale,
        });
    }

    Err(Error::new(format!(
        "glm53f-weights: unclassified key '{name}'"
    )))
}

/// EP8 expert ownership: rank `r in 0..8` owns `[r*36 .. (r+1)*36)`.
pub const fn ep8_expert_owner(expert_id: u32, local_experts: u32) -> u32 {
    expert_id / local_experts
}

/// Inspect all shard headers in `checkpoint_dir` without reading tensor payloads, validate against
/// `Glm53fFlashConfig`, and return the classified summary.
pub fn inspect_checkpoint(
    checkpoint_dir: &Path,
    cfg: &Glm53fFlashConfig,
) -> Result<(MergedStore, FlashWeightSummary, u64)> {
    let index_path = checkpoint_dir.join("model.safetensors.index.json");
    let index = load_index(&index_path)?;
    let store = merge_shards(checkpoint_dir, &index, true)?;

    let mut summary = FlashWeightSummary::default();
    let mut mtp_routed_bytes = 0u64;
    let mut layer_expert_counts: BTreeMap<u32, usize> = BTreeMap::new();

    for (name, info) in &store.tensors {
        let role = classify_flash_key(name)?;
        let nbytes = info.data_offsets.1.saturating_sub(info.data_offsets.0);
        summary.total_tensors += 1;
        summary.total_bytes += nbytes;

        match &role {
            FlashTensorRole::Vision { .. } => {
                summary.vision_tensors += 1;
                summary.vision_bytes += nbytes;
            }
            FlashTensorRole::RoutedExpert {
                layer,
                expert,
                proj,
                is_scale,
            } => {
                if *expert >= cfg.n_routed_experts {
                    return Err(Error::new(format!(
                        "glm53f-weights: expert id {expert} >= {} in '{name}'",
                        cfg.n_routed_experts
                    )));
                }
                if !*is_scale && proj == "gate_proj" {
                    *layer_expert_counts.entry(*layer).or_default() += 1;
                }
                if *layer >= cfg.num_hidden_layers {
                    summary.mtp_tensors += 1;
                    summary.mtp_bytes += nbytes;
                    mtp_routed_bytes += nbytes;
                } else {
                    summary.routed_expert_tensors += 1;
                    summary.routed_expert_bytes += nbytes;
                }
                validate_fp8_or_scale(name, info, *is_scale)?;
            }
            _ => {
                let is_mtp = matches!(
                    role,
                    FlashTensorRole::MtpHead { layer, .. }
                        | FlashTensorRole::LayerNorm { layer, .. }
                        | FlashTensorRole::DsaMla { layer, .. }
                        | FlashTensorRole::KpoolIndexer { layer, .. }
                        | FlashTensorRole::MoeGate { layer, .. }
                        | FlashTensorRole::SharedExpert { layer, .. }
                        if layer >= cfg.num_hidden_layers
                );
                if is_mtp {
                    summary.mtp_tensors += 1;
                    summary.mtp_bytes += nbytes;
                } else {
                    summary.replicated_trunk_bytes += nbytes;
                }
            }
        }
    }

    // Every MoE layer (3..45) and MTP layer (45) must have all 288 experts.
    for layer in cfg.first_k_dense_replace..(cfg.num_hidden_layers + cfg.num_nextn_predict_layers) {
        let count = layer_expert_counts.get(&layer).copied().unwrap_or(0);
        if count != cfg.n_routed_experts as usize {
            return Err(Error::new(format!(
                "glm53f-weights: layer {layer} has {count} routed experts, expected {}",
                cfg.n_routed_experts
            )));
        }
    }

    Ok((store, summary, mtp_routed_bytes))
}

fn validate_fp8_or_scale(name: &str, info: &TensorInfo, is_scale: bool) -> Result<()> {
    if is_scale {
        if info.dtype != Dtype::F32 {
            return Err(Error::new(format!(
                "glm53f-weights: scale '{name}' expected F32, got {}",
                info.dtype
            )));
        }
    } else if info.dtype != Dtype::F8E4M3 {
        return Err(Error::new(format!(
            "glm53f-weights: weight '{name}' expected F8_E4M3, got {}",
            info.dtype
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_all_key_families() {
        assert_eq!(
            classify_flash_key("model.language_model.embed_tokens.weight").unwrap(),
            FlashTensorRole::EmbedTokens
        );
        assert_eq!(
            classify_flash_key("lm_head.weight").unwrap(),
            FlashTensorRole::LmHead
        );
        assert!(matches!(
            classify_flash_key("model.language_model.layers.0.hc_attn_fn").unwrap(),
            FlashTensorRole::Mhc { layer: 0, .. }
        ));
        assert!(matches!(
            classify_flash_key("model.language_model.layers.0.self_attn.dt_bias").unwrap(),
            FlashTensorRole::KdaAttn { layer: 0, .. }
        ));
        assert!(matches!(
            classify_flash_key("model.language_model.layers.3.self_attn.indexer.index_kpool_compress_gate").unwrap(),
            FlashTensorRole::KpoolIndexer { layer: 3, .. }
        ));
        assert!(matches!(
            classify_flash_key("model.language_model.layers.3.mlp.experts.287.down_proj.weight_scale_inv").unwrap(),
            FlashTensorRole::RoutedExpert { layer: 3, expert: 287, is_scale: true, .. }
        ));
        assert!(matches!(
            classify_flash_key("model.language_model.layers.45.eh_proj.weight").unwrap(),
            FlashTensorRole::MtpHead { layer: 45, .. }
        ));
        assert!(matches!(
            classify_flash_key("model.visual.blocks.0.attn.q_norm.weight").unwrap(),
            FlashTensorRole::Vision { .. }
        ));
    }

    #[test]
    fn ep8_owner_splits_288_evenly() {
        assert_eq!(ep8_expert_owner(0, 36), 0);
        assert_eq!(ep8_expert_owner(35, 36), 0);
        assert_eq!(ep8_expert_owner(36, 36), 1);
        assert_eq!(ep8_expert_owner(287, 36), 7);
    }
}
