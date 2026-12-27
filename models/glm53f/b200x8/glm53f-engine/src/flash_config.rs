//! Official `config.json` contract for GLM-5.3-Flash (`Glm5NextForConditionalGeneration`).
//!
//! Every architectural invariant of the 45-layer hybrid KDA + NoPE DSA MLA + Compressed Indexer
//! (`kpool=4`) + 4-stream mHC + 288-expert MoE (`swiglu_limit=10.0`) + 1-layer MTP + 24-layer ViT
//! checkpoint is read and asserted explicitly rather than silently defaulted.
//!
//! One trained-value override is enforced explicitly per upstream vLLM/Transformers verification:
//! the vision tower was trained with `rms_norm_eps = 1e-6`, even though the checkpoint JSON ships
//! `vision_config.rms_norm_eps = 1e-5`. [`Glm53fVisionConfig::effective_rms_norm_eps`] always
//! returns `1e-6`.

use std::path::Path;

use serde_json::Value;

use crate::{Error, Result};

/// Trained vision RMSNorm epsilon (overrides the `1e-5` value shipped in `config.json`).
pub const EFFECTIVE_VISION_RMS_NORM_EPS: f64 = 1e-6;

/// Trained mHC post-multiplier (`post = 2.0 * sigmoid(...)`).
pub const MHC_POST_MULT: f32 = 2.0;

/// Expected top-level Hugging Face architecture name.
pub const ARCHITECTURE: &str = "Glm5NextForConditionalGeneration";

/// Expected top-level `model_type`.
pub const MODEL_TYPE: &str = "glm5_next";

/// Expected text sub-config `model_type`.
pub const TEXT_MODEL_TYPE: &str = "glm5_next_text";

/// Expected vision sub-config `model_type`.
pub const VISION_MODEL_TYPE: &str = "glm5_next_vision";

/// Per-layer attention schedule entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerAttnKind {
    /// Kimi Delta Attention (KDA) linear attention (34 layers).
    LinearKda,
    /// NoPE DeepSeek Sparse Attention (MLA + kpool=4 Compressed Indexer, 11 layers).
    DeepseekSparseMla,
}

/// Per-layer MLP schedule entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerMlpKind {
    Dense,
    SparseMoe,
}

/// Validated KDA linear attention configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearAttnConfig {
    pub num_heads: u32,
    pub head_dim: u32,
    pub short_conv_kernel_size: u32,
    pub gate_lower_bound: f64,
    pub kda_layers: Vec<u32>,
    pub full_attn_layers: Vec<u32>,
}

/// Validated vision encoder configuration (`Glm5NextVision`).
#[derive(Debug, Clone, PartialEq)]
pub struct Glm53fVisionConfig {
    pub depth: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_heads: u32,
    pub out_hidden_size: u32,
    pub patch_size: u32,
    pub spatial_merge_size: u32,
    pub temporal_patch_size: u32,
    pub projection_intermediate_size: u32,
    pub swiglu_limit: f64,
    pub checkpoint_rms_norm_eps: f64,
}

impl Glm53fVisionConfig {
    /// Trained RMSNorm epsilon for the 24-layer vision tower (`1e-6`).
    pub const fn effective_rms_norm_eps(&self) -> f64 {
        EFFECTIVE_VISION_RMS_NORM_EPS
    }

    pub const fn head_dim(&self) -> u32 {
        self.hidden_size / self.num_heads
    }
}

/// Validated FP8 block quantization configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantConfig {
    pub quant_method: String,
    pub fmt: String,
    pub activation_scheme: String,
    pub weight_block_size: [u32; 2],
}

/// Full validated configuration for GLM-5.3-Flash (`glm53f`).
#[derive(Debug, Clone, PartialEq)]
pub struct Glm53fFlashConfig {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub num_hidden_layers: u32,
    pub num_nextn_predict_layers: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub intermediate_size: u32,
    pub moe_intermediate_size: u32,
    pub first_k_dense_replace: u32,
    pub max_position_embeddings: u32,
    pub rms_norm_eps: f64,
    // Hybrid attention schedule
    pub layer_types: Vec<LayerAttnKind>,
    pub mlp_layer_types: Vec<LayerMlpKind>,
    pub linear_attn: LinearAttnConfig,
    // NoPE MLA parameters
    pub mla_use_nope: bool,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub q_lora_rank: u32,
    pub kv_lora_rank: u32,
    pub qk_nope_head_dim: u32,
    pub qk_rope_head_dim: u32,
    pub v_head_dim: u32,
    // Compressed indexer (kpool=4) parameters
    pub index_n_heads: u32,
    pub index_head_dim: u32,
    pub index_topk: u32,
    pub index_kpool: u32,
    pub index_kpool_compress: bool,
    pub index_kpool_always_select_tail: bool,
    pub index_share_for_mtp_iteration: bool,
    pub indexer_types: Vec<String>,
    // mHC parameters
    pub mhc: bool,
    pub hc_mult: u32,
    pub hc_sinkhorn_iters: u32,
    pub hc_eps: f64,
    // MoE parameters
    pub n_routed_experts: u32,
    pub n_shared_experts: u32,
    pub num_experts_per_tok: u32,
    pub n_group: u32,
    pub topk_group: u32,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f64,
    pub scoring_func: String,
    pub swiglu_limit: f64,
    // Special tokens
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: u32,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub image_start_token_id: u32,
    pub image_end_token_id: u32,
    pub video_start_token_id: u32,
    pub video_end_token_id: u32,
    // Vision & quantization
    pub vision: Glm53fVisionConfig,
    pub quant: Option<QuantConfig>,
}

fn err(msg: impl Into<String>) -> Error {
    Error::new(format!("glm53f-config: {}", msg.into()))
}

fn req<'a>(obj: &'a Value, key: &str) -> Result<&'a Value> {
    obj.get(key)
        .ok_or_else(|| err(format!("missing required key '{key}'")))
}

fn req_u32(obj: &Value, key: &str) -> Result<u32> {
    req(obj, key)?
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| err(format!("'{key}' must be a non-negative integer")))
}

fn req_f64(obj: &Value, key: &str) -> Result<f64> {
    req(obj, key)?
        .as_f64()
        .ok_or_else(|| err(format!("'{key}' must be a number")))
}

fn req_bool(obj: &Value, key: &str) -> Result<bool> {
    req(obj, key)?
        .as_bool()
        .ok_or_else(|| err(format!("'{key}' must be a boolean")))
}

fn req_str(obj: &Value, key: &str) -> Result<String> {
    req(obj, key)?
        .as_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| err(format!("'{key}' must be a string")))
}

fn req_u32_vec(obj: &Value, key: &str) -> Result<Vec<u32>> {
    let arr = req(obj, key)?
        .as_array()
        .ok_or_else(|| err(format!("'{key}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        out.push(
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| err(format!("'{key}' contains non-u32 entry")))?,
        );
    }
    Ok(out)
}

fn req_str_vec(obj: &Value, key: &str) -> Result<Vec<String>> {
    let arr = req(obj, key)?
        .as_array()
        .ok_or_else(|| err(format!("'{key}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        out.push(
            v.as_str()
                .map(ToOwned::to_owned)
                .ok_or_else(|| err(format!("'{key}' contains non-string entry")))?,
        );
    }
    Ok(out)
}

impl Glm53fFlashConfig {
    /// Load and strictly validate `<dir>/config.json`.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        Self::from_file(&dir.join("config.json"))
    }

    /// Load and strictly validate a `config.json` path.
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| err(format!("read '{}': {e}", path.display())))?;
        Self::from_json_str(&raw)
    }

    /// Parse and strictly validate a `config.json` string.
    pub fn from_json_str(raw: &str) -> Result<Self> {
        let root: Value =
            serde_json::from_str(raw).map_err(|e| err(format!("invalid JSON: {e}")))?;
        Self::from_value(&root)
    }

    /// Parse and strictly validate a parsed JSON value.
    pub fn from_value(root: &Value) -> Result<Self> {
        let architectures = req_str_vec(root, "architectures")?;
        if !architectures.iter().any(|a| a == ARCHITECTURE) {
            return Err(err(format!(
                "expected architecture '{ARCHITECTURE}', got {architectures:?}"
            )));
        }
        let model_type = req_str(root, "model_type")?;
        if model_type != MODEL_TYPE {
            return Err(err(format!(
                "expected model_type '{MODEL_TYPE}', got '{model_type}'"
            )));
        }

        let tc = req(root, "text_config")?;
        let text_model_type = req_str(tc, "model_type")?;
        if text_model_type != TEXT_MODEL_TYPE {
            return Err(err(format!(
                "expected text_config.model_type '{TEXT_MODEL_TYPE}', got '{text_model_type}'"
            )));
        }

        let num_hidden_layers = req_u32(tc, "num_hidden_layers")?;
        let num_nextn_predict_layers = req_u32(tc, "num_nextn_predict_layers")?;
        let hidden_size = req_u32(tc, "hidden_size")?;
        let vocab_size = req_u32(tc, "vocab_size")?;
        let intermediate_size = req_u32(tc, "intermediate_size")?;
        let moe_intermediate_size = req_u32(tc, "moe_intermediate_size")?;
        let first_k_dense_replace = req_u32(tc, "first_k_dense_replace")?;
        let max_position_embeddings = req_u32(tc, "max_position_embeddings")?;
        let rms_norm_eps = req_f64(tc, "rms_norm_eps")?;

        let raw_layer_types = req_str_vec(tc, "layer_types")?;
        if raw_layer_types.len() != num_hidden_layers as usize {
            return Err(err(format!(
                "layer_types len {} != num_hidden_layers {}",
                raw_layer_types.len(),
                num_hidden_layers
            )));
        }
        let mut layer_types = Vec::with_capacity(raw_layer_types.len());
        for (idx, s) in raw_layer_types.iter().enumerate() {
            match s.as_str() {
                "linear_attention" => layer_types.push(LayerAttnKind::LinearKda),
                "deepseek_sparse_attention" => layer_types.push(LayerAttnKind::DeepseekSparseMla),
                other => {
                    return Err(err(format!(
                        "unsupported layer_types[{idx}] = '{other}'"
                    )));
                }
            }
        }

        let raw_mlp_types = req_str_vec(tc, "mlp_layer_types")?;
        if raw_mlp_types.len() != num_hidden_layers as usize {
            return Err(err(format!(
                "mlp_layer_types len {} != num_hidden_layers {}",
                raw_mlp_types.len(),
                num_hidden_layers
            )));
        }
        let mut mlp_layer_types = Vec::with_capacity(raw_mlp_types.len());
        for (idx, s) in raw_mlp_types.iter().enumerate() {
            match s.as_str() {
                "dense" => mlp_layer_types.push(LayerMlpKind::Dense),
                "sparse" => mlp_layer_types.push(LayerMlpKind::SparseMoe),
                other => {
                    return Err(err(format!(
                        "unsupported mlp_layer_types[{idx}] = '{other}'"
                    )));
                }
            }
        }
        // Cross-check first_k_dense_replace against mlp_layer_types.
        for (idx, kind) in mlp_layer_types.iter().enumerate() {
            let expected = if (idx as u32) < first_k_dense_replace {
                LayerMlpKind::Dense
            } else {
                LayerMlpKind::SparseMoe
            };
            if *kind != expected {
                return Err(err(format!(
                    "mlp_layer_types[{idx}] disagrees with first_k_dense_replace={first_k_dense_replace}"
                )));
            }
        }

        let lac = req(tc, "linear_attn_config")?;
        let linear_attn = LinearAttnConfig {
            num_heads: req_u32(lac, "num_heads")?,
            head_dim: req_u32(lac, "head_dim")?,
            short_conv_kernel_size: req_u32(lac, "short_conv_kernel_size")?,
            gate_lower_bound: req_f64(lac, "gate_lower_bound")?,
            kda_layers: req_u32_vec(lac, "kda_layers")?,
            full_attn_layers: req_u32_vec(lac, "full_attn_layers")?,
        };
        if linear_attn.kda_layers.len() + linear_attn.full_attn_layers.len()
            != num_hidden_layers as usize
        {
            return Err(err(
                "linear_attn_config kda_layers + full_attn_layers must partition num_hidden_layers",
            ));
        }
        for &l in &linear_attn.kda_layers {
            if layer_types.get(l as usize) != Some(&LayerAttnKind::LinearKda) {
                return Err(err(format!(
                    "kda_layers entry {l} is not linear_attention in layer_types"
                )));
            }
        }
        for &l in &linear_attn.full_attn_layers {
            if layer_types.get(l as usize) != Some(&LayerAttnKind::DeepseekSparseMla) {
                return Err(err(format!(
                    "full_attn_layers entry {l} is not deepseek_sparse_attention in layer_types"
                )));
            }
        }

        let mla_use_nope = req_bool(tc, "mla_use_nope")?;
        let num_attention_heads = req_u32(tc, "num_attention_heads")?;
        let num_key_value_heads = req_u32(tc, "num_key_value_heads")?;
        let q_lora_rank = req_u32(tc, "q_lora_rank")?;
        let kv_lora_rank = req_u32(tc, "kv_lora_rank")?;
        let qk_nope_head_dim = req_u32(tc, "qk_nope_head_dim")?;
        let qk_rope_head_dim = req_u32(tc, "qk_rope_head_dim")?;
        let v_head_dim = req_u32(tc, "v_head_dim")?;
        if !mla_use_nope || qk_rope_head_dim != 0 {
            return Err(err(format!(
                "GLM-5.3-Flash requires pure NoPE MLA (mla_use_nope=true, qk_rope_head_dim=0), got ({mla_use_nope}, {qk_rope_head_dim})"
            )));
        }

        let index_n_heads = req_u32(tc, "index_n_heads")?;
        let index_head_dim = req_u32(tc, "index_head_dim")?;
        let index_topk = req_u32(tc, "index_topk")?;
        let index_kpool = req_u32(tc, "index_kpool")?;
        let index_kpool_compress = req_bool(tc, "index_kpool_compress")?;
        let index_kpool_always_select_tail = req_bool(tc, "index_kpool_always_select_tail")?;
        let index_share_for_mtp_iteration = req_bool(tc, "index_share_for_mtp_iteration")?;
        let indexer_types = req_str_vec(tc, "indexer_types")?;
        if index_kpool == 0 || !index_topk.is_multiple_of(index_kpool) {
            return Err(err(format!(
                "index_topk ({index_topk}) must be divisible by index_kpool ({index_kpool})"
            )));
        }
        if !index_kpool_compress || !index_kpool_always_select_tail {
            return Err(err(
                "GLM-5.3-Flash requires index_kpool_compress=true and index_kpool_always_select_tail=true",
            ));
        }

        let mhc = req_bool(tc, "mhc")?;
        let hc_mult = req_u32(tc, "hc_mult")?;
        let hc_sinkhorn_iters = req_u32(tc, "hc_sinkhorn_iters")?;
        let hc_eps = req_f64(tc, "hc_eps")?;
        if !mhc || hc_mult != 4 {
            return Err(err(format!(
                "GLM-5.3-Flash requires mhc=true and hc_mult=4, got ({mhc}, {hc_mult})"
            )));
        }

        let n_routed_experts = req_u32(tc, "n_routed_experts")?;
        let n_shared_experts = req_u32(tc, "n_shared_experts")?;
        let num_experts_per_tok = req_u32(tc, "num_experts_per_tok")?;
        let n_group = req_u32(tc, "n_group")?;
        let topk_group = req_u32(tc, "topk_group")?;
        let norm_topk_prob = req_bool(tc, "norm_topk_prob")?;
        let routed_scaling_factor = req_f64(tc, "routed_scaling_factor")?;
        let scoring_func = req_str(tc, "scoring_func")?;
        let swiglu_limit = req_f64(tc, "swiglu_limit")?;
        if !n_routed_experts.is_multiple_of(8) {
            return Err(err(format!(
                "n_routed_experts ({n_routed_experts}) must be divisible by EP8"
            )));
        }
        if swiglu_limit <= 0.0 || !swiglu_limit.is_finite() {
            return Err(err(format!("invalid swiglu_limit: {swiglu_limit}")));
        }

        let eos_token_ids = match req(tc, "eos_token_id")? {
            Value::Array(arr) => arr
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|n| u32::try_from(n).ok())
                        .ok_or_else(|| err("eos_token_id array entry must be u32"))
                })
                .collect::<Result<Vec<_>>>()?,
            Value::Number(n) => vec![n
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| err("eos_token_id must be u32"))?],
            _ => return Err(err("eos_token_id must be integer or array")),
        };
        let pad_token_id = req_u32(tc, "pad_token_id")?;

        let vc = req(root, "vision_config")?;
        let vision_model_type = req_str(vc, "model_type")?;
        if vision_model_type != VISION_MODEL_TYPE {
            return Err(err(format!(
                "expected vision_config.model_type '{VISION_MODEL_TYPE}', got '{vision_model_type}'"
            )));
        }
        let vision = Glm53fVisionConfig {
            depth: req_u32(vc, "depth")?,
            hidden_size: req_u32(vc, "hidden_size")?,
            intermediate_size: req_u32(vc, "intermediate_size")?,
            num_heads: req_u32(vc, "num_heads")?,
            out_hidden_size: req_u32(vc, "out_hidden_size")?,
            patch_size: req_u32(vc, "patch_size")?,
            spatial_merge_size: req_u32(vc, "spatial_merge_size")?,
            temporal_patch_size: req_u32(vc, "temporal_patch_size")?,
            projection_intermediate_size: req_u32(vc, "projection_intermediate_size")?,
            swiglu_limit: req_f64(vc, "swiglu_limit")?,
            checkpoint_rms_norm_eps: req_f64(vc, "rms_norm_eps")?,
        };
        if vision.out_hidden_size != hidden_size {
            return Err(err(format!(
                "vision out_hidden_size {} != text hidden_size {}",
                vision.out_hidden_size, hidden_size
            )));
        }

        let quant = if let Some(qc) = root.get("quantization_config") {
            let bs = req_u32_vec(qc, "weight_block_size")?;
            if bs.len() != 2 {
                return Err(err("quantization_config.weight_block_size must have 2 elements"));
            }
            Some(QuantConfig {
                quant_method: req_str(qc, "quant_method")?,
                fmt: req_str(qc, "fmt")?,
                activation_scheme: req_str(qc, "activation_scheme")?,
                weight_block_size: [bs[0], bs[1]],
            })
        } else {
            None
        };

        Ok(Self {
            architectures,
            model_type,
            num_hidden_layers,
            num_nextn_predict_layers,
            hidden_size,
            vocab_size,
            intermediate_size,
            moe_intermediate_size,
            first_k_dense_replace,
            max_position_embeddings,
            rms_norm_eps,
            layer_types,
            mlp_layer_types,
            linear_attn,
            mla_use_nope,
            num_attention_heads,
            num_key_value_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            index_n_heads,
            index_head_dim,
            index_topk,
            index_kpool,
            index_kpool_compress,
            index_kpool_always_select_tail,
            index_share_for_mtp_iteration,
            indexer_types,
            mhc,
            hc_mult,
            hc_sinkhorn_iters,
            hc_eps,
            n_routed_experts,
            n_shared_experts,
            num_experts_per_tok,
            n_group,
            topk_group,
            norm_topk_prob,
            routed_scaling_factor,
            scoring_func,
            swiglu_limit,
            eos_token_ids,
            pad_token_id,
            image_token_id: req_u32(root, "image_token_id")?,
            video_token_id: req_u32(root, "video_token_id")?,
            image_start_token_id: req_u32(root, "image_start_token_id")?,
            image_end_token_id: req_u32(root, "image_end_token_id")?,
            video_start_token_id: req_u32(root, "video_start_token_id")?,
            video_end_token_id: req_u32(root, "video_end_token_id")?,
            vision,
            quant,
        })
    }

    /// Assert the exact B200x8 GLM-5.3-Flash checkpoint geometry.
    pub fn validate_official_b200x8(&self) -> Result<()> {
        if self.num_hidden_layers != 45
            || self.hidden_size != 4096
            || self.vocab_size != 154_880
            || self.intermediate_size != 12_288
            || self.moe_intermediate_size != 2048
            || self.first_k_dense_replace != 3
            || self.num_nextn_predict_layers != 1
        {
            return Err(err("unexpected GLM-5.3-Flash trunk dimensions"));
        }
        if self.linear_attn.kda_layers.len() != 34
            || self.linear_attn.full_attn_layers.len() != 11
            || self.linear_attn.num_heads != 64
            || self.linear_attn.head_dim != 128
            || self.linear_attn.short_conv_kernel_size != 4
            || (self.linear_attn.gate_lower_bound - (-5.0)).abs() > 1e-6
        {
            return Err(err("unexpected GLM-5.3-Flash KDA linear attention geometry"));
        }
        if self.num_attention_heads != 64
            || self.q_lora_rank != 1536
            || self.kv_lora_rank != 512
            || self.qk_nope_head_dim != 256
            || self.qk_rope_head_dim != 0
            || self.v_head_dim != 256
        {
            return Err(err("unexpected GLM-5.3-Flash NoPE MLA geometry"));
        }
        if self.index_n_heads != 32
            || self.index_head_dim != 128
            || self.index_topk != 2048
            || self.index_kpool != 4
        {
            return Err(err("unexpected GLM-5.3-Flash compressed indexer geometry"));
        }
        if self.n_routed_experts != 288
            || self.n_shared_experts != 1
            || self.num_experts_per_tok != 8
            || self.n_group != 1
            || self.topk_group != 1
            || (self.swiglu_limit - 10.0).abs() > 1e-6
        {
            return Err(err("unexpected GLM-5.3-Flash MoE geometry"));
        }
        if self.hc_mult != 4 || self.hc_sinkhorn_iters != 20 {
            return Err(err("unexpected GLM-5.3-Flash mHC geometry"));
        }
        if self.vision.depth != 24
            || self.vision.hidden_size != 1024
            || self.vision.num_heads != 16
            || self.vision.patch_size != 14
            || self.vision.spatial_merge_size != 2
            || self.vision.temporal_patch_size != 2
            || self.vision.projection_intermediate_size != 10_240
        {
            return Err(err("unexpected GLM-5.3-Flash vision encoder geometry"));
        }
        if let Some(q) = &self.quant {
            if q.quant_method != "fp8" || q.fmt != "e4m3" || q.weight_block_size != [128, 128] {
                return Err(err(format!("unexpected quantization_config: {q:?}")));
            }
        }
        Ok(())
    }

    /// 128-aligned top-k index buffer width: `round_up(index_topk + index_kpool - 1, 128) = 2176`.
    pub const fn sparse_topk_buffer_width(&self) -> u32 {
        let raw = self.index_topk + self.index_kpool - 1;
        raw.div_ceil(128) * 128
    }

    /// Number of routed experts per EP8 rank (`288 / 8 = 36`).
    pub const fn local_experts_ep8(&self) -> u32 {
        self.n_routed_experts / 8
    }

    /// Number of DSA full-attention layers in the main trunk (`11`).
    pub fn num_dsa_layers(&self) -> usize {
        self.linear_attn.full_attn_layers.len()
    }

    /// Number of KDA linear-attention layers in the main trunk (`34`).
    pub fn num_kda_layers(&self) -> usize {
        self.linear_attn.kda_layers.len()
    }

    /// Dense index `[0..11)` of a DSA layer, or `None` for a KDA layer.
    pub fn dsa_slot(&self, layer_idx: u32) -> Option<usize> {
        self.linear_attn
            .full_attn_layers
            .iter()
            .position(|&l| l == layer_idx)
    }

    /// Dense index `[0..34)` of a KDA layer, or `None` for a DSA layer.
    pub fn kda_slot(&self, layer_idx: u32) -> Option<usize> {
        self.linear_attn
            .kda_layers
            .iter()
            .position(|&l| l == layer_idx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_official_json() -> Value {
        serde_json::from_str(include_str!(
            "../../glm53f-serve/tests/fixtures/profile-min/config.json"
        ))
        .expect("valid profile-min fixture")
    }

    #[test]
    fn parses_official_geometry_and_overrides_vision_eps() {
        let cfg = Glm53fFlashConfig::from_value(&sample_official_json()).expect("valid config");
        cfg.validate_official_b200x8().expect("official b200x8");
        assert_eq!(cfg.num_kda_layers(), 34);
        assert_eq!(cfg.num_dsa_layers(), 11);
        assert_eq!(cfg.local_experts_ep8(), 36);
        assert_eq!(cfg.sparse_topk_buffer_width(), 2176);
        assert_eq!(cfg.dsa_slot(3), Some(0));
        assert_eq!(cfg.dsa_slot(43), Some(10));
        assert_eq!(cfg.dsa_slot(0), None);
        assert_eq!(cfg.kda_slot(0), Some(0));
        assert_eq!(cfg.kda_slot(44), Some(33));
        assert_eq!(cfg.vision.checkpoint_rms_norm_eps, 1e-5);
        assert_eq!(cfg.vision.effective_rms_norm_eps(), 1e-6);
    }

    #[test]
    fn rejects_nonzero_rope_head_dim() {
        let mut v = sample_official_json();
        v["text_config"]["qk_rope_head_dim"] = json!(64);
        let err = Glm53fFlashConfig::from_value(&v).unwrap_err();
        assert!(err.to_string().contains("NoPE"), "{err}");
    }

    #[test]
    fn rejects_disabled_tail_selection() {
        let mut v = sample_official_json();
        v["text_config"]["index_kpool_always_select_tail"] = json!(false);
        let err = Glm53fFlashConfig::from_value(&v).unwrap_err();
        assert!(
            err.to_string().contains("index_kpool_always_select_tail"),
            "{err}"
        );
    }

    #[test]
    fn rejects_wrong_architecture() {
        let mut v = sample_official_json();
        v["architectures"] = json!(["GlmMoeDsaForCausalLM"]);
        let err = Glm53fFlashConfig::from_value(&v).unwrap_err();
        assert!(
            err.to_string().contains("Glm5NextForConditionalGeneration"),
            "{err}"
        );
    }

    #[test]
    fn rejects_mismatched_kda_partition() {
        let mut v = sample_official_json();
        v["text_config"]["layer_types"][3] = json!("linear_attention");
        let err = Glm53fFlashConfig::from_value(&v).unwrap_err();
        assert!(err.to_string().contains("full_attn_layers"), "{err}");
    }
}
