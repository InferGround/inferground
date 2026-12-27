//! The Hy4f (`hy_v4_flash`) model contract: exact checkpoint geometry for 8xB200 serving.
//!
//! Verified against the official `Hy4-flash-FP8` `config.json` and shard headers:
//! - 42 layers = 12 DSA (32H, theta=1e7, Compressed Indexer 16H*128, 4x gated pooling)
//!               + 30 SWA (64H, theta=1e4, sliding_window=512, 576-slot ring buffer)
//! - Hidden 3072, iHC mult=4 (HC_DIM=12288, hc_eps=1e-6, hc_magnitude=2.0)
//! - Layer 0 Dense BF16 MLP (intermediate=13824 + post_fc2_norm)
//! - Layers 1..41 LatentMoE (E=512, top-16, routed_expert_hidden=1536, moe_intermediate=1536,
//!   routed_scaling=3.998, shared_experts=1536, combine_output_norm)
//! - Engram on 0-based layers [1, 11, 21, 31] (1-based config [2, 12, 22, 32], NO short_conv)
//! - DFly2 5 dense layers (MLP=9216, 32H, block_size=6, post_proj_norm, targets [25,29,33,37,41])

use crate::config::Hy4fConfig;
use crate::{Error, Result};

/// sha256 of the official Hy4-flash FP8 `config.json`.
pub const CONFIG_SHA: &str = "900be55e0e07f4dd9e10a656c8ce15f65a8f329cb34df82b50957647cddb9506";
/// Main (trunk) layers.
pub const LAYERS: u32 = 42;
/// Hy4f uses DFly2 (not MTP nextn layers).
pub const NEXTN_LAYERS: u32 = 0;
pub const HIDDEN: usize = 3072;
/// Vocabulary rows of the embedding and the FP32 LM head.
pub const VOCAB: usize = 120_832;
/// RoPE theta for the 12 DSA layers (and DFly2 draft layers).
pub const ROPE_THETA: f64 = 1.0e7;
/// RoPE theta for the 30 SWA layers.
pub const SWA_ROPE_THETA: f64 = 1.0e4;
/// Sliding window width (inclusive causal tokens `[max(0, pos - 511), pos]`).
pub const SLIDING_WINDOW: u32 = 512;
/// Fixed per-request SWA circular ring buffer slots (`512 + 64` rollback safety margin).
pub const SWA_RING_SLOTS: usize = 576;
/// Rotary dims of the main attention and the compressed indexer (trailing 64).
pub const ROPE_DIM: u32 = 64;
/// Interleaved mRoPE sections (frequency pairs per axis).
pub const MROPE_SECTION: [u32; 3] = [12, 10, 10];
pub const QK_NOPE_DIM: u32 = 192;
pub const V_HEAD_DIM: u32 = 256;
pub const KV_LORA_RANK: u32 = 512;
pub const Q_LORA_RANK: u32 = 1024;
pub const INDEX_HEAD_DIM: u32 = 128;
pub const INDEX_HEADS: u32 = 16;
pub const INDEX_TOPK: u32 = 2048;
pub const INDEX_COMPRESS_RATIO: u32 = 4;
pub const INDEX_GROUP_TOPK: u32 = 512;
/// The 12 DSA layers that own a Compressed Indexer and full 1M paged KV.
pub const FULL_LAYERS: [u16; 12] = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];
/// The 4 layers (0-based) that carry an Engram N-gram memory module.
pub const ENGRAM_LAYERS_0BASED: [u16; 4] = [1, 11, 21, 31];
/// The 4 layers (1-based, as written in `config.json` `engram_layer_ids`).
pub const ENGRAM_LAYERS_1BASED: [u16; 4] = [2, 12, 22, 32];
pub const ENGRAM_HEADS: usize = 16;
pub const ENGRAM_HEAD_DIM: usize = 96;
pub const ENGRAM_EMBED_DIM: usize = ENGRAM_HEADS * ENGRAM_HEAD_DIM;
/// Layers below this use the dense MLP; from this layer on, LatentMoE.
pub const FIRST_DENSE: u16 = 1;
/// Layer 0 keeps self_attn and dense MLP unquantized BF16.
pub const UNQUANTIZED_ATTENTION_LAYER: u16 = 0;
pub const DENSE_INTERMEDIATE: u32 = 13_824;
pub const MOE_INTERMEDIATE: u32 = 1536;
pub const ROUTED_EXPERT_HIDDEN: u32 = 1536;
pub const ROUTED_EXPERTS: u32 = 512;
pub const TOP_K: u32 = 16;
pub const NORM_TOPK_PROB: bool = true;
/// `routed_scaling_factor` applied inside `topk_weights` before EP combine.
pub const ROUTED_SCALING: f32 = 3.998;
/// Trunk RMSNorm epsilon (`1e-5`).
pub const RMS_NORM_EPS: f64 = 1e-5;
pub const MAX_POSITIONS: u32 = 1_048_576;
/// Query heads for DSA layers (and DFly2).
pub const DSA_HEADS: u32 = 32;
/// Query heads for SWA layers.
pub const SWA_HEADS: u32 = 64;
/// Maximum attention heads across all layers (used for scratch sizing and sink stride).
pub const ATTENTION_HEADS: u32 = 64;
pub const GATED_MLA: bool = true;
pub const GATING_TYPE: &str = "elementwise";
pub const SANDWICH_NORM: bool = true;
/// Maximum output gate width (`SWA_HEADS * V_HEAD_DIM = 16384`).
pub const OUTPUT_GATE_WIDTH: usize = ATTENTION_HEADS as usize * V_HEAD_DIM as usize;
pub const ENABLE_IHC: bool = true;
pub const HC_MULT: u32 = 4;
pub const HC_EPS: f64 = 1e-6;
pub const HC_MAGNITUDE: f64 = 2.0;
pub const HC_DIM: usize = HC_MULT as usize * HIDDEN;
/// DFly2 speculative decoding geometry.
pub const DFLY_LAYERS: usize = 5;
pub const DFLY_BLOCK_SIZE: usize = 6;
pub const DFLY_INTERMEDIATE: u32 = 9216;
pub const DFLY_TARGET_LAYERS: [u16; 5] = [25, 29, 33, 37, 41];
pub const LOCAL_EXPERTS: usize = (ROUTED_EXPERTS / 8) as usize;

/// True if trunk layer `layer` (0..42) is a DSA layer (32H, theta=1e7, Compressed Indexer).
#[inline]
pub const fn is_dsa_layer(layer: usize) -> bool {
    let mut i = 0;
    while i < FULL_LAYERS.len() {
        if FULL_LAYERS[i] as usize == layer {
            return true;
        }
        i += 1;
    }
    false
}

/// True if trunk layer `layer` (0..42) is a SWA layer (64H, theta=1e4, window=512).
#[inline]
pub const fn is_swa_layer(layer: usize) -> bool {
    layer < LAYERS as usize && !is_dsa_layer(layer)
}

/// True if trunk layer `layer` (0..42) carries an Engram module at layer entry.
#[inline]
pub const fn is_engram_layer(layer: usize) -> bool {
    let mut i = 0;
    while i < ENGRAM_LAYERS_0BASED.len() {
        if ENGRAM_LAYERS_0BASED[i] as usize == layer {
            return true;
        }
        i += 1;
    }
    false
}

/// Number of attention query heads for trunk layer `layer`: 32 (DSA) or 64 (SWA).
#[inline]
pub const fn layer_heads(layer: usize) -> usize {
    if is_dsa_layer(layer) {
        DSA_HEADS as usize
    } else {
        SWA_HEADS as usize
    }
}

/// RoPE base theta for trunk layer `layer`: `1e7` (DSA) or `1e4` (SWA).
#[inline]
pub fn layer_rope_theta(layer: usize) -> f64 {
    if is_dsa_layer(layer) {
        ROPE_THETA
    } else {
        SWA_ROPE_THETA
    }
}

/// Compact 0..12 index among DSA layers, or `None` for SWA layers.
#[inline]
pub fn dsa_layer_slot(layer: usize) -> Option<usize> {
    FULL_LAYERS.iter().position(|&l| usize::from(l) == layer)
}

/// Compact 0..30 index among SWA layers, or `None` for DSA layers.
#[inline]
pub fn swa_layer_slot(layer: usize) -> Option<usize> {
    if !is_swa_layer(layer) {
        return None;
    }
    let dsa_before = FULL_LAYERS.iter().filter(|&&l| usize::from(l) < layer).count();
    Some(layer - dsa_before)
}

/// Compact 0..4 index among Engram layers, or `None`.
#[inline]
pub fn engram_layer_slot(layer: usize) -> Option<usize> {
    ENGRAM_LAYERS_0BASED.iter().position(|&l| usize::from(l) == layer)
}

fn sha256_hex(bytes: &[u8]) -> String {
    crate::mtp_head::sha256_hex(bytes)
}

/// Every item of the contract that `config` does not meet, as `"item expected X, got Y"`.
pub fn mismatches(config: &Hy4fConfig) -> Vec<String> {
    let mut out = Vec::new();
    let mut item = |name: &str, want: String, got: String| {
        if want != got {
            out.push(format!("{name} expected {want}, got {got}"));
        }
    };
    let opt = |v: Option<String>| v.unwrap_or_else(|| "absent".into());
    item("num_hidden_layers", LAYERS.to_string(), config.num_hidden_layers.to_string());
    item("num_nextn_predict_layers", NEXTN_LAYERS.to_string(), config.num_nextn_predict_layers.to_string());
    item("hidden_size", HIDDEN.to_string(), opt(config.hidden_size.map(|v| v.to_string())));
    item("vocab_size", VOCAB.to_string(), opt(config.vocab_size.map(|v| v.to_string())));
    item("rope_parameters.rope_theta", format!("{ROPE_THETA}"), format!("{}", config.rope_theta));
    item("rope_parameters.rope_type", "default".into(), config.rope_type.clone());
    item(
        "rope_parameters.mrope_section",
        format!("{MROPE_SECTION:?}"),
        opt(config.mrope_section.as_ref().map(|v| format!("{v:?}"))),
    );
    item(
        "rope_parameters.mrope_interleaved",
        "true".into(),
        opt(config.mrope_interleaved.map(|v| v.to_string())),
    );
    item("rope_interleave", "true".into(), config.rope_interleave.to_string());
    item("indexer_rope_interleave", "true".into(), config.indexer_rope_interleave.to_string());
    item("qk_rope_head_dim", ROPE_DIM.to_string(), config.qk_rope_head_dim.to_string());
    item("qk_nope_head_dim", QK_NOPE_DIM.to_string(), config.qk_nope_head_dim.to_string());
    item("v_head_dim", V_HEAD_DIM.to_string(), config.v_head_dim.to_string());
    item("kv_lora_rank", KV_LORA_RANK.to_string(), config.kv_lora_rank.to_string());
    item("q_lora_rank", Q_LORA_RANK.to_string(), config.q_lora_rank.to_string());
    item("index_head_dim", INDEX_HEAD_DIM.to_string(), config.index_head_dim.to_string());
    item("index_n_heads", INDEX_HEADS.to_string(), config.index_n_heads.to_string());
    item("index_topk", INDEX_TOPK.to_string(), config.index_topk.to_string());
    item("layer_types (DSA full layers)", format!("{:?}", FULL_LAYERS.to_vec()), format!("{:?}", config.full_layers()));
    item("first_k_dense_replace", FIRST_DENSE.to_string(), opt(config.first_k_dense_replace.map(|v| v.to_string())));
    let dense = config
        .dense_layers()
        .map(|d| format!("{:?}", d.iter().enumerate().filter(|(_, &x)| x).map(|(i, _)| i).collect::<Vec<_>>()))
        .unwrap_or_else(|e| format!("unreadable ({e})"));
    item("dense layers (mlp_layer_types)", format!("{:?}", (0..usize::from(FIRST_DENSE)).collect::<Vec<_>>()), dense);
    item("intermediate_size", DENSE_INTERMEDIATE.to_string(), opt(config.intermediate_size.map(|v| v.to_string())));
    item("moe_intermediate_size", MOE_INTERMEDIATE.to_string(), opt(config.moe_intermediate_size.map(|v| v.to_string())));
    item("n_routed_experts", ROUTED_EXPERTS.to_string(), opt(config.n_routed_experts.map(|v| v.to_string())));
    item("num_experts_per_tok", TOP_K.to_string(), opt(config.num_experts_per_tok.map(|v| v.to_string())));
    item("norm_topk_prob", NORM_TOPK_PROB.to_string(), opt(config.norm_topk_prob.map(|v| v.to_string())));
    item(
        "routed_scaling_factor (as the router's f32)",
        format!("{ROUTED_SCALING}"),
        opt(config.routed_scaling_factor.map(|v| format!("{}", v as f32))),
    );
    item("rms_norm_eps", format!("{RMS_NORM_EPS:e}"), opt(config.rms_norm_eps.map(|v| format!("{v:e}"))));
    item("max_position_embeddings", MAX_POSITIONS.to_string(), opt(config.max_position_embeddings.map(|v| v.to_string())));
    item("num_attention_heads (DSA)", DSA_HEADS.to_string(), opt(config.num_attention_heads.map(|v| v.to_string())));
    item("swa_num_attention_heads", SWA_HEADS.to_string(), opt(config.swa_num_attention_heads.map(|v| v.to_string())));
    item("sliding_window", SLIDING_WINDOW.to_string(), opt(config.sliding_window.map(|v| v.to_string())));
    item("routed_expert_hidden_size", ROUTED_EXPERT_HIDDEN.to_string(), opt(config.routed_expert_hidden_size.map(|v| v.to_string())));
    item("gated_mla", GATED_MLA.to_string(), opt(config.gated_mla.map(|v| v.to_string())));
    item("gating_type", format!("{GATING_TYPE:?}"), opt(config.gating_type.as_ref().map(|v| format!("{v:?}"))));
    item("sandwich_norm", SANDWICH_NORM.to_string(), opt(config.sandwich_norm.map(|v| v.to_string())));
    item("enable_ihc", ENABLE_IHC.to_string(), opt(config.enable_ihc.map(|v| v.to_string())));
    item("hc_mult", HC_MULT.to_string(), opt(config.hc_mult.map(|v| v.to_string())));
    item("hc_eps", format!("{HC_EPS:e}"), opt(config.hc_eps.map(|v| format!("{v:e}"))));
    item("hc_magnitude", format!("{HC_MAGNITUDE:?}"), opt(config.hc_magnitude.map(|v| format!("{v:?}"))));
    out
}

/// Refuse a checkpoint that differs from the Hy4f model contract.
pub fn check(config: &Hy4fConfig) -> Result<()> {
    let bad = mismatches(config);
    if bad.is_empty() {
        return Ok(());
    }
    Err(Error::new(format!(
        "config: the checkpoint does not match the Hy4f model contract ({} item(s)): {}",
        bad.len(),
        bad.join("; ")
    )))
}

/// Start-up check of the checkpoint's `config.json` bytes: parse, validate contract, verify sha256.
pub fn check_config_bytes(raw: &[u8]) -> Result<Hy4fConfig> {
    let config = Hy4fConfig::from_json(raw)?;
    config.check_w3_contract()?;
    let sha = sha256_hex(raw);
    if sha != CONFIG_SHA {
        return Err(Error::new(format!(
            "config: config.json sha256 expected {CONFIG_SHA} (official Hy4f FP8 checkpoint), \
             got {sha}: the listed items match, so a field outside them differs"
        )));
    }
    Ok(config)
}
