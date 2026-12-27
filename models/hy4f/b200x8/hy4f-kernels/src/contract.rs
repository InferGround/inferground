//! Hy4-Flash-FP8 model contract and strict `config.json` validation.
//!
//! Every architectural constant the kernels, KV pools, Engram hasher, and DFly2 drafter
//! rely on is declared here and checked against the checkpoint's `config.json` before
//! startup. Missing or mismatched keys are refused by name (never silently defaulted).

use serde_json::Value;

use crate::engram_hash::{ENGRAM_CONFIG_LAYER_IDS, ENGRAM_HEADS_PER_NGRAM, ENGRAM_MAX_NGRAM, ENGRAM_NUM_LAYERS};
use crate::fp8::FP8_BLOCK;

/// Official `config.json` `architectures[0]` for Hy4-Flash multimodal checkpoints.
pub const ARCHITECTURE: &str = "HYV4FlashForConditionalGeneration";

/// Official `text_config.architectures[0]`.
pub const TEXT_ARCHITECTURE: &str = "HYV4FlashForCausalLM";

/// Tool-call and reasoning parser family of the official recipes (`hy_v4`).
pub const PARSER_FAMILY: &str = "hy_v4";

/// Shared frontend detector name (crates/ carry no model names).
pub const FRONTEND_PARSER: &str = "hunyuan";

/// Total decoder layers in the language backbone.
pub const LAYERS: usize = 42;
/// Hidden dimension of the language backbone.
pub const HIDDEN: usize = 3072;
/// Vocabulary size (`embed_tokens` and `lm_head`).
pub const VOCAB: usize = 120_832;
/// Maximum context length (`max_position_embeddings`).
pub const MAX_POSITIONS: u32 = 1_048_576;

/// DSA (indexed sparse attention) 0-based layer indices (12 layers).
pub const DSA_LAYERS: [usize; 12] = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41];
/// Number of SWA (sliding window attention) layers (30 layers).
pub const SWA_LAYER_COUNT: usize = 30;
/// Query heads on DSA layers.
pub const DSA_HEADS: u32 = 32;
/// Query heads on SWA layers.
pub const SWA_HEADS: u32 = 64;
/// Sliding window size on SWA layers (`window_size = [511, 0]`).
pub const SWA_WINDOW: u32 = 512;
/// SWA ring buffer slots per request (512 window + 64 margin for DFly K=5 rollback & alignment).
pub const SWA_RING_SLOTS: u32 = 576;

/// MLA query LoRA rank.
pub const Q_LORA_RANK: u32 = 1024;
/// MLA KV latent rank (512 of raw576).
pub const KV_LORA_RANK: u32 = 512;
/// MLA non-rotary QK head dim.
pub const QK_NOPE_DIM: u32 = 192;
/// MLA rotary QK head dim (64 of raw576).
pub const QK_ROPE_DIM: u32 = 64;
/// MLA value head dim.
pub const V_HEAD_DIM: u32 = 256;
/// DSA RoPE base frequency.
pub const DSA_ROPE_THETA: f64 = 1.0e7;
/// SWA RoPE base frequency.
pub const SWA_ROPE_THETA: f64 = 1.0e4;
/// Interleaved 3D mRoPE section `[T, H, W]`.
pub const MROPE_SECTION: [u32; 3] = [12, 10, 10];

/// Compressed Indexer (IndexPool) compression ratio (tokens per group).
pub const INDEX_COMPRESS_RATIO: u32 = 4;
/// Compressed Indexer number of query heads.
pub const INDEX_HEADS: u32 = 16;
/// Compressed Indexer head dimension.
pub const INDEX_HEAD_DIM: u32 = 128;
/// Compressed Indexer group top-k (`group_budget = 511` + unconditional own-group tail).
pub const INDEX_GROUP_TOPK: u32 = 512;
/// Compressed Indexer candidate token top-k (`index_topk = 2048`).
pub const INDEX_TOPK: u32 = 2048;

/// First-k dense layers (layer 0 only).
pub const FIRST_DENSE: u32 = 1;
/// Dense FFN intermediate width on layer 0.
pub const DENSE_INTERMEDIATE: u32 = 13_824;
/// Number of routed experts per MoE layer.
pub const ROUTED_EXPERTS: u32 = 512;
/// Active routed experts per token.
pub const TOP_K: u32 = 16;
/// Shared experts per MoE layer.
pub const SHARED_EXPERTS: u32 = 1;
/// LatentMoE bottleneck dimension (`routed_expert_hidden_size`).
pub const ROUTED_EXPERT_HIDDEN: u32 = 1536;
/// Routed and shared expert intermediate width (`moe_intermediate_size`).
pub const MOE_INTERMEDIATE: u32 = 1536;
/// Router scaling factor (`routed_scaling_factor`).
pub const ROUTED_SCALING: f32 = 3.998;
/// Asymmetric routed SwiGLU clamp limit (`gate <= 10`, `up in [-10, 10]`).
pub const SWIGLU_LIMIT: f32 = 10.0;

/// iHC residual stream multiplicity.
pub const HC_MULT: u32 = 4;
/// Flattened iHC residual width (`4 * 3072 = 12288`).
pub const HC_DIM: usize = HC_MULT as usize * HIDDEN;
/// iHC gate epsilon.
pub const HC_EPS: f64 = 1e-6;
/// iHC post-gate magnitude.
pub const HC_MAGNITUDE: f64 = 2.0;
/// Trunk RMSNorm epsilon.
pub const RMS_NORM_EPS: f64 = 1e-5;

/// DFly2 speculative drafter layer count.
pub const DFLY_LAYERS: u32 = 5;
/// DFly2 block size (`1 bonus + 5 mask tokens`).
pub const DFLY_BLOCK_SIZE: u32 = 6;
/// DFly2 mask token ID.
pub const DFLY_MASK_TOKEN_ID: u32 = 120_009;
/// DFly2 dense MLP width (differs from trunk layer 0's 13824).
pub const DFLY_MLP_INTERMEDIATE: u32 = 9216;
/// Target DSA layers shared by DFly2 KV and Compressed Indexer top-k.
pub const DFLY_TARGET_LAYERS: [usize; 5] = [25, 29, 33, 37, 41];

/// Vision encoder (SigLIP2-So400m) layer count.
pub const VIT_LAYERS: u32 = 27;
/// Vision encoder hidden width.
pub const VIT_HIDDEN: u32 = 1152;
/// Vision encoder block MLP intermediate width (distinct from `VIT_MERGER_HIDDEN = 4608`).
pub const VIT_INTERMEDIATE: u32 = 4304;
/// Vision encoder attention heads (`head_dim = 72`).
pub const VIT_HEADS: u32 = 16;
/// Vision encoder spatial merger hidden width (`1152 * 4 = 4608`).
pub const VIT_MERGER_HIDDEN: u32 = 4608;

/// Attention type of one backbone decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerAttnKind {
    /// DeepSeek sparse MLA with Compressed Indexer (32 heads, theta 1e7).
    Dsa,
    /// Sliding-window MLA (64 heads, window 512, theta 1e4).
    Swa,
}

/// Return the attention kind of 0-based decoder layer `layer_idx`.
pub fn layer_attn_kind(layer_idx: usize) -> LayerAttnKind {
    if DSA_LAYERS.contains(&layer_idx) {
        LayerAttnKind::Dsa
    } else {
        LayerAttnKind::Swa
    }
}

/// Parsed Hy4-Flash checkpoint geometry checked against the contract.
#[derive(Debug, Clone, PartialEq)]
pub struct Hy4fGeometry {
    /// Top-level `architectures[0]`.
    pub architecture: String,
    /// `text_config.hidden_size`.
    pub hidden_size: u64,
    /// `text_config.num_hidden_layers`.
    pub num_layers: u64,
    /// `text_config.num_attention_heads` (DSA heads).
    pub dsa_heads: u64,
    /// `text_config.swa_num_attention_heads` (SWA heads).
    pub swa_heads: u64,
    /// `text_config.sliding_window`.
    pub sliding_window: u64,
    /// `text_config.q_lora_rank`.
    pub q_lora_rank: u64,
    /// `text_config.kv_lora_rank`.
    pub kv_lora_rank: u64,
    /// `text_config.qk_nope_head_dim`.
    pub qk_nope_head_dim: u64,
    /// `text_config.qk_rope_head_dim`.
    pub qk_rope_head_dim: u64,
    /// `text_config.v_head_dim`.
    pub v_head_dim: u64,
    /// `text_config.rope_parameters.deepseek_sparse_attention.rope_theta`.
    pub dsa_rope_theta: f64,
    /// `text_config.rope_parameters.sliding_attention.rope_theta`.
    pub swa_rope_theta: f64,
    /// `text_config.use_compressed_indexer`.
    pub use_compressed_indexer: bool,
    /// `text_config.compressed_indexer_compress_ratio`.
    pub compressed_indexer_ratio: u64,
    /// `text_config.compressed_indexer_group_topk`.
    pub compressed_indexer_group_topk: u64,
    /// `text_config.compressed_indexer_candidate_topk`.
    pub index_topk: u64,
    /// `text_config.compressed_indexer_num_attention_heads`.
    pub index_n_heads: u64,
    /// `text_config.compressed_indexer_head_dim`.
    pub index_head_dim: u64,
    /// `text_config.vocab_size`.
    pub vocab_size: u64,
    /// `text_config.first_k_dense_replace`.
    pub dense_layers: u64,
    /// `text_config.intermediate_size`.
    pub intermediate_size: u64,
    /// `text_config.n_routed_experts`.
    pub routed_experts: u64,
    /// `text_config.num_experts_per_tok`.
    pub experts_per_token: u64,
    /// `text_config.n_shared_experts`.
    pub shared_experts: u64,
    /// `text_config.routed_expert_hidden_size`.
    pub routed_expert_hidden_size: u64,
    /// `text_config.moe_intermediate_size`.
    pub moe_intermediate_size: u64,
    /// `text_config.routed_scaling_factor` (as f32).
    pub routed_scaling: f32,
    /// `text_config.swiglu_limit` (as f32).
    pub swiglu_limit: f32,
    /// `text_config.sandwich_norm`.
    pub sandwich_norm: bool,
    /// `text_config.enable_ihc`.
    pub enable_ihc: bool,
    /// `text_config.hc_mult`.
    pub hc_mult: u64,
    /// `text_config.learnable_sink`.
    pub learnable_sink: bool,
    /// `text_config.gated_mla`.
    pub gated_mla: bool,
    /// `text_config.max_position_embeddings`.
    pub max_position_embeddings: u64,
    /// `text_config.engram_layer_ids` (1-based).
    pub engram_layer_ids: Vec<u32>,
    /// `text_config.engram_max_ngram_size`.
    pub engram_max_ngram_size: u64,
    /// `text_config.engram_n_head_per_ngram`.
    pub engram_n_head_per_ngram: u64,
    /// 0-based DSA layer indices derived from `text_config.layer_types`.
    pub dsa_layers: Vec<usize>,
    /// `text_config.quantization_config.weight_block_size`.
    pub weight_block: [u64; 2],
    /// Top-level `dfly_num_hidden_layers`.
    pub dfly_num_layers: u64,
    /// Top-level `dfly_block_size`.
    pub dfly_block_size: u64,
    /// Top-level `dfly_mask_token_id`.
    pub dfly_mask_token_id: u64,
    /// Top-level `dfly_attn_causal` (defaults to `true` when omitted).
    pub dfly_attn_causal: bool,
    /// Top-level `dfly_target_kv_layers`.
    pub dfly_target_kv_layers: Vec<usize>,
    /// Top-level `dfly_target_index_layer`.
    pub dfly_target_index_layers: Vec<usize>,
    /// `vision_config.num_hidden_layers`.
    pub vit_layers: u64,
    /// `vision_config.hidden_size`.
    pub vit_hidden: u64,
    /// `vision_config.intermediate_size`.
    pub vit_intermediate: u64,
    /// `vision_config.num_attention_heads`.
    pub vit_heads: u64,
}

fn text_cfg(root: &Value) -> &Value {
    root.get("text_config").filter(|v| v.is_object()).unwrap_or(root)
}

fn req_u64(obj: &Value, key: &str) -> Result<u64, String> {
    obj.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("config.json: {key} missing or not an unsigned integer"))
}

fn req_f64(obj: &Value, key: &str) -> Result<f64, String> {
    obj.get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("config.json: {key} missing or not a number"))
}

fn req_bool(obj: &Value, key: &str) -> Result<bool, String> {
    obj.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| format!("config.json: {key} missing or not a boolean"))
}

fn req_usize_vec(obj: &Value, key: &str) -> Result<Vec<usize>, String> {
    let arr = obj
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("config.json: {key} missing or not an array"))?;
    arr.iter()
        .map(|v| v.as_u64().map(|n| n as usize).ok_or_else(|| format!("config.json: {key} contains non-uint")))
        .collect()
}

fn read_weight_block(root: &Value, tc: &Value) -> Result<[u64; 2], String> {
    let qc = tc
        .get("quantization_config")
        .or_else(|| root.get("quantization_config"))
        .and_then(Value::as_object)
        .ok_or_else(|| "config.json: quantization_config missing".to_string())?;
    let arr = qc
        .get("weight_block_size")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 2)
        .ok_or_else(|| "config.json: quantization_config.weight_block_size missing or not [rows, cols]".to_string())?;
    let r = arr[0]
        .as_u64()
        .ok_or_else(|| "config.json: weight_block_size[0] is not a uint".to_string())?;
    let c = arr[1]
        .as_u64()
        .ok_or_else(|| "config.json: weight_block_size[1] is not a uint".to_string())?;
    Ok([r, c])
}

/// Parse all contracted fields from a checkpoint `config.json`.
pub fn parse_geometry(root: &Value) -> Result<Hy4fGeometry, String> {
    let architecture = root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .ok_or_else(|| "config.json: architectures[0] missing".to_string())?
        .to_string();

    let tc = text_cfg(root);
    let vc = root
        .get("vision_config")
        .and_then(Value::as_object)
        .map(|_| &root["vision_config"])
        .ok_or_else(|| "config.json: vision_config missing".to_string())?;

    let dsa_rope_theta = tc
        .pointer("/rope_parameters/deepseek_sparse_attention/rope_theta")
        .and_then(Value::as_f64)
        .ok_or_else(|| "config.json: text_config.rope_parameters.deepseek_sparse_attention.rope_theta missing".to_string())?;
    let swa_rope_theta = tc
        .pointer("/rope_parameters/sliding_attention/rope_theta")
        .and_then(Value::as_f64)
        .ok_or_else(|| "config.json: text_config.rope_parameters.sliding_attention.rope_theta missing".to_string())?;

    let layer_types = tc
        .get("layer_types")
        .and_then(Value::as_array)
        .ok_or_else(|| "config.json: text_config.layer_types missing".to_string())?;
    let mut dsa_layers = Vec::new();
    for (idx, v) in layer_types.iter().enumerate() {
        match v.as_str() {
            Some("deepseek_sparse_attention") => dsa_layers.push(idx),
            Some("sliding_attention") => {}
            other => return Err(format!("config.json: layer_types[{idx}] unexpected value {other:?}")),
        }
    }

    let engram_layer_ids: Vec<u32> = req_usize_vec(tc, "engram_layer_ids")?
        .into_iter()
        .map(|x| x as u32)
        .collect();

    // `dfly_attn_causal` is omitted in Hy4-Flash config.json and defaults to `true`.
    let dfly_attn_causal = match root.get("dfly_attn_causal") {
        None => true,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| "config.json: dfly_attn_causal is not a boolean".to_string())?,
    };

    Ok(Hy4fGeometry {
        architecture,
        hidden_size: req_u64(tc, "hidden_size")?,
        num_layers: req_u64(tc, "num_hidden_layers")?,
        dsa_heads: req_u64(tc, "num_attention_heads")?,
        swa_heads: req_u64(tc, "swa_num_attention_heads")?,
        sliding_window: req_u64(tc, "sliding_window")?,
        q_lora_rank: req_u64(tc, "q_lora_rank")?,
        kv_lora_rank: req_u64(tc, "kv_lora_rank")?,
        qk_nope_head_dim: req_u64(tc, "qk_nope_head_dim")?,
        qk_rope_head_dim: req_u64(tc, "qk_rope_head_dim")?,
        v_head_dim: req_u64(tc, "v_head_dim")?,
        dsa_rope_theta,
        swa_rope_theta,
        use_compressed_indexer: req_bool(tc, "use_compressed_indexer")?,
        compressed_indexer_ratio: req_u64(tc, "compressed_indexer_compress_ratio")?,
        compressed_indexer_group_topk: req_u64(tc, "compressed_indexer_group_topk")?,
        index_topk: req_u64(tc, "compressed_indexer_candidate_topk")?,
        index_n_heads: req_u64(tc, "compressed_indexer_num_attention_heads")?,
        index_head_dim: req_u64(tc, "compressed_indexer_head_dim")?,
        vocab_size: req_u64(tc, "vocab_size")?,
        dense_layers: req_u64(tc, "first_k_dense_replace")?,
        intermediate_size: req_u64(tc, "intermediate_size")?,
        routed_experts: req_u64(tc, "n_routed_experts")?,
        experts_per_token: req_u64(tc, "num_experts_per_tok")?,
        shared_experts: req_u64(tc, "n_shared_experts")?,
        routed_expert_hidden_size: req_u64(tc, "routed_expert_hidden_size")?,
        moe_intermediate_size: req_u64(tc, "moe_intermediate_size")?,
        routed_scaling: req_f64(tc, "routed_scaling_factor")? as f32,
        swiglu_limit: req_f64(tc, "swiglu_limit")? as f32,
        sandwich_norm: req_bool(tc, "sandwich_norm")?,
        enable_ihc: req_bool(tc, "enable_ihc")?,
        hc_mult: req_u64(tc, "hc_mult")?,
        learnable_sink: req_bool(tc, "learnable_sink")?,
        gated_mla: req_bool(tc, "gated_mla")?,
        max_position_embeddings: req_u64(tc, "max_position_embeddings")?,
        engram_layer_ids,
        engram_max_ngram_size: req_u64(tc, "engram_max_ngram_size")?,
        engram_n_head_per_ngram: req_u64(tc, "engram_n_head_per_ngram")?,
        dsa_layers,
        weight_block: read_weight_block(root, tc)?,
        dfly_num_layers: req_u64(root, "dfly_num_hidden_layers")?,
        dfly_block_size: req_u64(root, "dfly_block_size")?,
        dfly_mask_token_id: req_u64(root, "dfly_mask_token_id")?,
        dfly_attn_causal,
        dfly_target_kv_layers: req_usize_vec(root, "dfly_target_kv_layers")?,
        dfly_target_index_layers: req_usize_vec(root, "dfly_target_index_layer")?,
        vit_layers: req_u64(vc, "num_hidden_layers")?,
        vit_hidden: req_u64(vc, "hidden_size")?,
        vit_intermediate: req_u64(vc, "intermediate_size")?,
        vit_heads: req_u64(vc, "num_attention_heads")?,
    })
}

/// Return a list of `"field = got (this build: want)"` mismatches; empty means exact match.
pub fn mismatches(g: &Hy4fGeometry) -> Vec<String> {
    let mut diffs = Vec::new();
    let mut check = |name: &str, got: String, want: String| {
        if got != want {
            diffs.push(format!("{name} = {got} (this build: {want})"));
        }
    };
    check("architectures[0]", g.architecture.clone(), ARCHITECTURE.into());
    check("hidden_size", g.hidden_size.to_string(), HIDDEN.to_string());
    check("num_hidden_layers", g.num_layers.to_string(), LAYERS.to_string());
    check("num_attention_heads", g.dsa_heads.to_string(), DSA_HEADS.to_string());
    check("swa_num_attention_heads", g.swa_heads.to_string(), SWA_HEADS.to_string());
    check("sliding_window", g.sliding_window.to_string(), SWA_WINDOW.to_string());
    check("q_lora_rank", g.q_lora_rank.to_string(), Q_LORA_RANK.to_string());
    check("kv_lora_rank", g.kv_lora_rank.to_string(), KV_LORA_RANK.to_string());
    check("qk_nope_head_dim", g.qk_nope_head_dim.to_string(), QK_NOPE_DIM.to_string());
    check("qk_rope_head_dim", g.qk_rope_head_dim.to_string(), QK_ROPE_DIM.to_string());
    check("v_head_dim", g.v_head_dim.to_string(), V_HEAD_DIM.to_string());
    check("dsa_rope_theta", format!("{}", g.dsa_rope_theta), format!("{DSA_ROPE_THETA}"));
    check("swa_rope_theta", format!("{}", g.swa_rope_theta), format!("{SWA_ROPE_THETA}"));
    check("use_compressed_indexer", g.use_compressed_indexer.to_string(), "true".into());
    check("compressed_indexer_compress_ratio", g.compressed_indexer_ratio.to_string(), INDEX_COMPRESS_RATIO.to_string());
    check("compressed_indexer_group_topk", g.compressed_indexer_group_topk.to_string(), INDEX_GROUP_TOPK.to_string());
    check("compressed_indexer_candidate_topk", g.index_topk.to_string(), INDEX_TOPK.to_string());
    check("compressed_indexer_num_attention_heads", g.index_n_heads.to_string(), INDEX_HEADS.to_string());
    check("compressed_indexer_head_dim", g.index_head_dim.to_string(), INDEX_HEAD_DIM.to_string());
    check("vocab_size", g.vocab_size.to_string(), VOCAB.to_string());
    check("first_k_dense_replace", g.dense_layers.to_string(), FIRST_DENSE.to_string());
    check("intermediate_size", g.intermediate_size.to_string(), DENSE_INTERMEDIATE.to_string());
    check("n_routed_experts", g.routed_experts.to_string(), ROUTED_EXPERTS.to_string());
    check("num_experts_per_tok", g.experts_per_token.to_string(), TOP_K.to_string());
    check("n_shared_experts", g.shared_experts.to_string(), SHARED_EXPERTS.to_string());
    check("routed_expert_hidden_size", g.routed_expert_hidden_size.to_string(), ROUTED_EXPERT_HIDDEN.to_string());
    check("moe_intermediate_size", g.moe_intermediate_size.to_string(), MOE_INTERMEDIATE.to_string());
    check("routed_scaling_factor", format!("{}", g.routed_scaling), format!("{ROUTED_SCALING}"));
    check("swiglu_limit", format!("{}", g.swiglu_limit), format!("{SWIGLU_LIMIT}"));
    check("sandwich_norm", g.sandwich_norm.to_string(), "true".into());
    check("enable_ihc", g.enable_ihc.to_string(), "true".into());
    check("hc_mult", g.hc_mult.to_string(), HC_MULT.to_string());
    check("learnable_sink", g.learnable_sink.to_string(), "true".into());
    check("gated_mla", g.gated_mla.to_string(), "true".into());
    check("max_position_embeddings", g.max_position_embeddings.to_string(), MAX_POSITIONS.to_string());
    check("engram_layer_ids", format!("{:?}", g.engram_layer_ids), format!("{:?}", ENGRAM_CONFIG_LAYER_IDS.to_vec()));
    check("engram_max_ngram_size", g.engram_max_ngram_size.to_string(), ENGRAM_MAX_NGRAM.to_string());
    check("engram_n_head_per_ngram", g.engram_n_head_per_ngram.to_string(), ENGRAM_HEADS_PER_NGRAM.to_string());
    check("dsa_layers", format!("{:?}", g.dsa_layers), format!("{:?}", DSA_LAYERS.to_vec()));
    check("weight_block_size", format!("{:?}", g.weight_block), format!("{:?}", [FP8_BLOCK as u64, FP8_BLOCK as u64]));
    check("dfly_num_hidden_layers", g.dfly_num_layers.to_string(), DFLY_LAYERS.to_string());
    check("dfly_block_size", g.dfly_block_size.to_string(), DFLY_BLOCK_SIZE.to_string());
    check("dfly_mask_token_id", g.dfly_mask_token_id.to_string(), DFLY_MASK_TOKEN_ID.to_string());
    check("dfly_attn_causal", g.dfly_attn_causal.to_string(), "true".into());
    check("dfly_target_kv_layers", format!("{:?}", g.dfly_target_kv_layers), format!("{:?}", DFLY_TARGET_LAYERS.to_vec()));
    check("dfly_target_index_layer", format!("{:?}", g.dfly_target_index_layers), format!("{:?}", DFLY_TARGET_LAYERS.to_vec()));
    check("vision_config.num_hidden_layers", g.vit_layers.to_string(), VIT_LAYERS.to_string());
    check("vision_config.hidden_size", g.vit_hidden.to_string(), VIT_HIDDEN.to_string());
    check("vision_config.intermediate_size", g.vit_intermediate.to_string(), VIT_INTERMEDIATE.to_string());
    check("vision_config.num_attention_heads", g.vit_heads.to_string(), VIT_HEADS.to_string());
    // Sanity invariant: every Engram 1-based layer ID maps to a valid 0-based layer.
    assert_eq!(ENGRAM_NUM_LAYERS, ENGRAM_CONFIG_LAYER_IDS.len());
    diffs
}

/// Validate a parsed `Hy4fGeometry` against the build contract.
pub fn check_geometry(g: &Hy4fGeometry) -> Result<(), String> {
    let diffs = mismatches(g);
    if diffs.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "config.json does not describe the checkpoint this hy4f build serves: {}",
            diffs.join(", ")
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_attention_schedule_has_12_dsa_and_30_swa() {
        let dsa = (0..LAYERS).filter(|&i| layer_attn_kind(i) == LayerAttnKind::Dsa).count();
        let swa = (0..LAYERS).filter(|&i| layer_attn_kind(i) == LayerAttnKind::Swa).count();
        assert_eq!(dsa, 12);
        assert_eq!(swa, SWA_LAYER_COUNT);
        for &l in &DFLY_TARGET_LAYERS {
            assert_eq!(layer_attn_kind(l), LayerAttnKind::Dsa);
        }
    }
}
