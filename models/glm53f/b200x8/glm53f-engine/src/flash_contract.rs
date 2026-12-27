//! Single source of truth for GLM-5.3-Flash (`glm5_next`) checkpoint geometry on 8xB200.
//!
//! Verified directly against the official `GLM-5.3-Flash` `config.json`
//! (SHA-256 `bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f`) and
//! `model.safetensors.index.json` (62 shards, 76,108 tensors):
//! - 45 trunk layers = 34 KDA linear-attention + 11 NoPE DSA MLA (`[3,7,11,15,19,23,27,31,35,39,43]`)
//! - 1 MTP layer (Layer 45): NoPE DSA MLA + `kpool=4` Compressed Indexer + 288E MoE, NO mHC
//! - Hidden 4096, 4-stream mHC-4096 (`HC_DIM = 16384`, `hc_eps = 1e-6`, `sinkhorn_iters = 20`)
//! - Layers 0..2 Dense FP8 MLP (`intermediate = 12288`, clamped SwiGLU `limit = 10.0`)
//! - Layers 3..44 (+ Layer 45 MTP) MoE (`288` routed experts = `36` local/GPU, `top-8`, `n_group=1`,
//!   `routed_scaling = 2.5`, `moe_intermediate = 2048`, 1 shared expert `2048`, clamped SwiGLU `10.0`)
//! - Zero RoPE in the entire text model (`qk_rope_head_dim = 0`, `qk_nope_head_dim = 256`,
//!   `v_head_dim = 256`, `kv_lora_rank = 512`, `q_lora_rank = 1536`, `scaling = 256^-0.5 = 0.0625`).

use crate::flash_config::Glm53fFlashConfig;
use crate::{Error, Result};

pub const CONFIG_SHA: &str = "bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f";
pub const LAYERS: u32 = 45;
pub const NEXTN_LAYERS: u32 = 1;
pub const MTP_LAYER: usize = 45;
pub const HIDDEN: usize = 4096;
pub const VOCAB: usize = 154_880;
pub const MAX_POSITIONS: u32 = 1_048_576;

// Attention / MLA (NoPE) geometry.
pub const ATTENTION_HEADS: usize = 64;
pub const QK_NOPE_DIM: usize = 256;
pub const QK_ROPE_DIM: usize = 0;
pub const V_HEAD_DIM: usize = 256;
pub const KV_LORA_RANK: usize = 512;
pub const Q_LORA_RANK: usize = 1536;
/// Raw576 padded MLA KV width (512 FP8 latent + 64 trailing zero bytes) for SM100 trtllm-gen MLA.
pub const MLA_PADDED_WIDTH: usize = 576;
/// Attention softmax scale: `1 / sqrt(qk_nope_head_dim) = 1 / sqrt(256) = 0.0625`.
pub const NOPE_MLA_SCALE: f32 = 0.0625;

// Compressed Indexer (kpool=4) geometry.
pub const INDEX_HEADS: usize = 32;
pub const INDEX_HEAD_DIM: usize = 128;
pub const INDEX_COMPRESS_RATIO: usize = 4;
pub const INDEX_GROUP_TOPK: usize = 512;
pub const INDEX_TOPK: usize = 2048;
/// 128-aligned top-k index buffer width accommodating 512*4=2048 + up to 3 incomplete-tail tokens.
pub const INDEX_TOPK_BUF: usize = 2176;

/// The 11 trunk NoPE DSA layers (every 4th layer starting at 3).
pub const FULL_LAYERS: [u16; 11] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43];
/// Total DSA layers owning KV + IndexPool caches (11 trunk + 1 MTP Layer 45).
pub const TOTAL_DSA_LAYERS: usize = 12;
/// Total KDA linear-attention layers in trunk (45 - 11 = 34).
pub const KDA_LAYERS: usize = 34;

// KDA linear-attention geometry.
pub const KDA_HEADS: usize = 64;
pub const KDA_HEAD_DIM: usize = 128;
pub const KDA_PROJ_DIM: usize = KDA_HEADS * KDA_HEAD_DIM; // 8192
pub const KDA_LOW_RANK_DIM: usize = 128;
pub const KDA_CONV_KERNEL: usize = 4;
pub const KDA_CONV_STATE_LEN: usize = KDA_CONV_KERNEL - 1; // 3
/// Fused KDA input projection rows: q(8192) + k(8192) + v(8192) + b(64) + f_a(128) + g_a(128).
pub const KDA_FUSED_IN_PROJ_ROWS: usize = 3 * KDA_PROJ_DIM + KDA_HEADS + 2 * KDA_LOW_RANK_DIM; // 24896
pub const KDA_GATE_LOWER_BOUND: f32 = -5.0;
pub const KDA_O_NORM_EPS: f32 = 1e-5;

// mHC-4096 4-stream residual manifold geometry.
pub const HC_MULT: usize = 4;
pub const HC_DIM: usize = HC_MULT * HIDDEN; // 16384
pub const HC_MIX_DIM: usize = HC_MULT * (2 + HC_MULT); // 24
pub const HC_EPS: f32 = 1e-6;
pub const HC_SINKHORN_ITERS: i32 = 20;

// MLP & MoE geometry.
pub const FIRST_DENSE: u16 = 3;
pub const DENSE_INTERMEDIATE: usize = 12_288;
pub const MOE_INTERMEDIATE: usize = 2048;
pub const ROUTED_EXPERTS: usize = 288;
pub const LOCAL_EXPERTS: usize = ROUTED_EXPERTS / 8; // 36
pub const TOP_K: usize = 8;
pub const NORM_TOPK_PROB: bool = true;
pub const ROUTED_SCALING: f32 = 2.5;
pub const SWIGLU_LIMIT: f32 = 10.0;
pub const RMS_NORM_EPS: f32 = 1e-5;
pub const INDEX_K_NORM_EPS: f32 = 1e-6;

/// True if layer `layer` (0..45 trunk or 45 MTP) is a NoPE DSA MLA layer.
#[inline]
pub const fn is_dsa_layer(layer: usize) -> bool {
    if layer == MTP_LAYER {
        return true;
    }
    let mut i = 0;
    while i < FULL_LAYERS.len() {
        if FULL_LAYERS[i] as usize == layer {
            return true;
        }
        i += 1;
    }
    false
}

/// True if trunk layer `layer` (0..45) is a KDA linear-attention layer.
#[inline]
pub const fn is_kda_layer(layer: usize) -> bool {
    layer < LAYERS as usize && !is_dsa_layer(layer)
}

/// True if layer `layer` uses a Dense MLP (layers 0, 1, 2).
#[inline]
pub const fn is_dense_mlp_layer(layer: usize) -> bool {
    layer < FIRST_DENSE as usize
}

/// Compact 0..12 slot index among DSA layers (`0..11` trunk, `11` for MTP Layer 45).
#[inline]
pub const fn dsa_layer_slot(layer: usize) -> Option<usize> {
    if layer == MTP_LAYER {
        return Some(FULL_LAYERS.len());
    }
    let mut i = 0;
    while i < FULL_LAYERS.len() {
        if FULL_LAYERS[i] as usize == layer {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Compact 0..34 slot index among KDA layers, or `None` for DSA/MTP layers.
#[inline]
pub const fn kda_layer_slot(layer: usize) -> Option<usize> {
    if !is_kda_layer(layer) {
        return None;
    }
    let mut dsa_before = 0usize;
    let mut i = 0;
    while i < FULL_LAYERS.len() {
        if (FULL_LAYERS[i] as usize) < layer {
            dsa_before += 1;
        }
        i += 1;
    }
    Some(layer - dsa_before)
}

/// Validate a parsed `Glm53fFlashConfig` against this compiled serving contract.
pub fn check(cfg: &Glm53fFlashConfig) -> Result<()> {
    if cfg.num_hidden_layers != LAYERS {
        return Err(Error::new(format!(
            "flash_contract: expected num_hidden_layers={LAYERS}, got {}",
            cfg.num_hidden_layers
        )));
    }
    if cfg.hidden_size != HIDDEN as u32 {
        return Err(Error::new(format!(
            "flash_contract: expected hidden_size={HIDDEN}, got {}",
            cfg.hidden_size
        )));
    }
    if cfg.n_routed_experts != ROUTED_EXPERTS as u32 || cfg.num_experts_per_tok != TOP_K as u32 {
        return Err(Error::new(format!(
            "flash_contract: expected MoE {ROUTED_EXPERTS}E/top-{TOP_K}, got {}E/top-{}",
            cfg.n_routed_experts, cfg.num_experts_per_tok
        )));
    }
    if cfg.qk_rope_head_dim != 0 || cfg.qk_nope_head_dim != QK_NOPE_DIM as u32 {
        return Err(Error::new(format!(
            "flash_contract: expected NoPE MLA (rope=0, nope={QK_NOPE_DIM}), got rope={}, nope={}",
            cfg.qk_rope_head_dim, cfg.qk_nope_head_dim
        )));
    }
    if cfg.intermediate_size != DENSE_INTERMEDIATE as u32 {
        return Err(Error::new(format!(
            "flash_contract: expected dense intermediate={DENSE_INTERMEDIATE}, got {}",
            cfg.intermediate_size
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_partition_is_exact() {
        let mut kda = 0usize;
        let mut dsa = 0usize;
        for l in 0..LAYERS as usize {
            assert_ne!(is_kda_layer(l), is_dsa_layer(l));
            if is_kda_layer(l) {
                assert_eq!(kda_layer_slot(l), Some(kda));
                assert_eq!(dsa_layer_slot(l), None);
                kda += 1;
            } else {
                assert_eq!(dsa_layer_slot(l), Some(dsa));
                assert_eq!(kda_layer_slot(l), None);
                dsa += 1;
            }
        }
        assert_eq!(kda, KDA_LAYERS);
        assert_eq!(dsa, FULL_LAYERS.len());
        assert!(is_dsa_layer(MTP_LAYER));
        assert!(!is_kda_layer(MTP_LAYER));
        assert_eq!(dsa_layer_slot(MTP_LAYER), Some(11));
        assert_eq!(TOTAL_DSA_LAYERS, 12);
    }

    #[test]
    fn real_checkpoint_cold_plan_audit() {
        let Ok(dir) = std::env::var("GLM53F_WEIGHTS_DIR") else {
            return;
        };
        let cfg_bytes = std::fs::read(std::path::Path::new(&dir).join("config.json")).unwrap();
        assert_eq!(crate::mtp_head::sha256_hex(&cfg_bytes), CONFIG_SHA);
        let cfg = crate::config::Glm53fConfig::from_json(&cfg_bytes).unwrap();
        cfg.check_w3_contract().unwrap();
        assert_eq!(cfg.full_layers().as_slice(), FULL_LAYERS);
        let model = crate::Model::try_load(&dir).unwrap();
        assert!(model.plan().missing_shards.is_empty());
        let plan = crate::resident::ResidencyPlan::build(model.plan()).unwrap();
        let shapes = crate::forward_device::ShapeIndex::from_load_plan(model.plan()).unwrap();
        let dims = crate::forward_device::TrunkDims::resolve(&shapes).unwrap();
        assert_eq!(dims.hidden, HIDDEN as u32);
        assert_eq!(dims.q_lora, Q_LORA_RANK as u32);
        assert_eq!(dims.kv_lora, KV_LORA_RANK as u32);
        assert_eq!(dims.qk_rope, 0);
        assert_eq!(dims.qk_nope, 256);
        assert_eq!(dims.v_head, 256);
        assert_eq!(dims.num_heads, 64);
        assert!(plan.resident_bytes > 0);
        eprintln!(
            "CPU_AUDIT_OK resident_mib={:.1} layers={}",
            plan.resident_bytes as f64 / (1024.0 * 1024.0),
            plan.layers.len()
        );
    }
}
