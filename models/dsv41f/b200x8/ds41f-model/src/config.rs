//! Text-side model configuration.
//!
//! Parsed from the checkpoint's `config.json` (`text_config`). Values below are
//! the ones the runtime needs; anything absent in the file is an error rather
//! than a silent default.

use std::path::Path;

use ds41f_weights::plan::Spec;

/// Text backbone configuration.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub moe_intermediate_size: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub num_nextn_predict_layers: usize,
    pub sliding_window: usize,
    pub index_topk: usize,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub engram_max_ngram_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub routed_scaling_factor: f64,
    pub tie_word_embeddings: bool,
    /// Per-layer KV compressor ratio; `>= 2` keeps the compressor gate.
    pub compress_ratios: Vec<usize>,
    /// Layers that own a KV compressor and an indexer.
    pub kv_source_layer_ids: Vec<usize>,
    /// Layers that own an indexer (KV sources plus reusers).
    pub index_source_layer_ids: Vec<usize>,
    /// Layers with an Engram embedding table.
    pub engram_layer_ids: Vec<usize>,
    /// Rows of each Engram table, parallel to `engram_layer_ids`.
    pub engram_num_embeddings: Vec<usize>,
    pub engram_head_dim: usize,
    /// Routed experts per MTP draft block (the backbone uses `n_routed_experts`).
    pub dspark_n_routed_experts: usize,
    /// Backbone layers the MTP draft blocks predict.
    pub dspark_target_layer_ids: Vec<usize>,
    /// Root-level `quantization_config`.
    pub quant: QuantConfig,
}

/// Quantisation layout declared at the root of `config.json`.
#[derive(Debug, Clone)]
pub struct QuantConfig {
    pub quant_method: String,
    pub activation_scheme: String,
    /// Dense FP8 block, typically `[32, 32]`; experts/engram use `1x32` rows.
    pub weight_block_size: [usize; 2],
    pub scale_fmt: String,
    /// `fp4` means the routed experts are packed FP4 bytes, not int8 data.
    pub expert_dtype: String,
}

impl QuantConfig {
    pub fn from_json(text: &str) -> Result<Self, String> {
        let root: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("parse config: {e}"))?;
        let q = root
            .get("quantization_config")
            .ok_or_else(|| "config has no quantization_config".to_string())?;
        let block = q
            .get("weight_block_size")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| "quantization_config.weight_block_size is missing".to_string())?;
        if block.len() != 2 {
            return Err("quantization_config.weight_block_size must have two entries".to_string());
        }
        let mut size = [0usize; 2];
        for (slot, value) in size.iter_mut().zip(block) {
            *slot = value
                .as_u64()
                .ok_or_else(|| "weight_block_size entries must be unsigned integers".to_string())?
                as usize;
        }
        let text_field = |name: &str| -> Result<String, String> {
            q.get(name)
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("quantization_config.{name} must be a string"))
        };
        Ok(Self {
            quant_method: text_field("quant_method")?,
            activation_scheme: text_field("activation_scheme")?,
            weight_block_size: size,
            scale_fmt: text_field("scale_fmt")?,
            expert_dtype: text_field("expert_dtype")?,
        })
    }
}

/// Vision tower configuration (`vision_config` in the checkpoint config).
#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    pub downsample_ratio: usize,
    pub max_image_tokens: usize,
    pub min_pixels: usize,
    pub rope_theta: f64,
}

impl VisionConfig {
    /// Parses the `vision_config` section of a checkpoint config.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let root: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("parse config: {e}"))?;
        let v = root
            .get("vision_config")
            .ok_or_else(|| "config has no vision_config".to_string())?;
        Ok(Self {
            num_hidden_layers: as_usize(v, "num_hidden_layers")?,
            hidden_size: as_usize(v, "hidden_size")?,
            num_attention_heads: as_usize(v, "num_attention_heads")?,
            intermediate_size: as_usize(v, "intermediate_size")?,
            patch_size: as_usize(v, "patch_size")?,
            downsample_ratio: as_usize(v, "downsample_ratio")?,
            max_image_tokens: as_usize(v, "max_image_tokens")?,
            min_pixels: as_usize(v, "min_pixels")?,
            rope_theta: as_f64(v, "rope_theta")?,
        })
    }
}

fn field<'a>(object: &'a serde_json::Value, name: &str) -> Result<&'a serde_json::Value, String> {
    object.get(name).ok_or_else(|| format!("config field {name} is missing"))
}

fn as_usize(object: &serde_json::Value, name: &str) -> Result<usize, String> {
    field(object, name)?
        .as_u64()
        .map(|v| v as usize)
        .ok_or_else(|| format!("config field {name} must be an unsigned integer"))
}

fn as_f64(object: &serde_json::Value, name: &str) -> Result<f64, String> {
    field(object, name)?
        .as_f64()
        .ok_or_else(|| format!("config field {name} must be a number"))
}

fn as_bool(object: &serde_json::Value, name: &str) -> Result<bool, String> {
    field(object, name)?
        .as_bool()
        .ok_or_else(|| format!("config field {name} must be a boolean"))
}

fn as_usize_list(object: &serde_json::Value, name: &str) -> Result<Vec<usize>, String> {
    let items = field(object, name)?
        .as_array()
        .ok_or_else(|| format!("config field {name} must be an array"))?;
    items
        .iter()
        .map(|item| {
            item.as_u64()
                .map(|value| value as usize)
                .ok_or_else(|| format!("config field {name} must contain unsigned integers"))
        })
        .collect()
}

impl ModelConfig {
    /// Parses the `text_config` section of a checkpoint config.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let root: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("parse config: {e}"))?;
        let text_config = root
            .get("text_config")
            .ok_or_else(|| "config has no text_config".to_string())?;
        let c = text_config;
        Ok(Self {
            vocab_size: as_usize(c, "vocab_size")?,
            hidden_size: as_usize(c, "hidden_size")?,
            num_hidden_layers: as_usize(c, "num_hidden_layers")?,
            num_attention_heads: as_usize(c, "num_attention_heads")?,
            num_key_value_heads: as_usize(c, "num_key_value_heads")?,
            head_dim: as_usize(c, "head_dim")?,
            qk_rope_head_dim: as_usize(c, "qk_rope_head_dim")?,
            q_lora_rank: as_usize(c, "q_lora_rank")?,
            o_lora_rank: as_usize(c, "o_lora_rank")?,
            o_groups: as_usize(c, "o_groups")?,
            moe_intermediate_size: as_usize(c, "moe_intermediate_size")?,
            n_routed_experts: as_usize(c, "n_routed_experts")?,
            num_experts_per_tok: as_usize(c, "num_experts_per_tok")?,
            n_shared_experts: as_usize(c, "n_shared_experts")?,
            num_nextn_predict_layers: as_usize(c, "num_nextn_predict_layers")?,
            sliding_window: as_usize(c, "sliding_window")?,
            index_topk: as_usize(c, "index_topk")?,
            index_n_heads: as_usize(c, "index_n_heads")?,
            index_head_dim: as_usize(c, "index_head_dim")?,
            engram_max_ngram_size: as_usize(c, "engram_max_ngram_size")?,
            rms_norm_eps: as_f64(c, "rms_norm_eps")?,
            rope_theta: as_f64(c, "rope_theta")?,
            routed_scaling_factor: as_f64(c, "routed_scaling_factor")?,
            tie_word_embeddings: as_bool(c, "tie_word_embeddings")?,
            compress_ratios: as_usize_list(c, "compress_ratios")?,
            kv_source_layer_ids: as_usize_list(c, "kv_source_layer_ids")?,
            index_source_layer_ids: as_usize_list(c, "index_source_layer_ids")?,
            engram_layer_ids: as_usize_list(c, "engram_layer_ids")?,
            engram_num_embeddings: as_usize_list(c, "engram_num_embeddings")?,
            engram_head_dim: as_usize(c, "engram_head_dim")?,
            dspark_n_routed_experts: as_usize(c, "dspark_n_routed_experts")?,
            dspark_target_layer_ids: as_usize_list(c, "dspark_target_layer_ids")?,
            quant: QuantConfig::from_json(&text)?,
        })
    }

    /// Reads and parses a checkpoint `config.json`.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_json(&text)
    }

    /// The config-derived layout the load plan and the KPI audit validate
    /// against. Conditional layers, MTP depth and vision depth all come from
    /// this file, never from a hard-coded list.
    pub fn plan_spec(&self, vision_blocks: usize) -> Spec {
        Spec::new(
            self.num_hidden_layers,
            self.num_nextn_predict_layers,
            vision_blocks,
            self.compress_ratios.clone(),
            self.kv_source_layer_ids.clone(),
            self.index_source_layer_ids.clone(),
            self.engram_layer_ids.clone(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> ModelConfig {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/config.json");
        ModelConfig::from_file(&path).expect("fixture config")
    }

    #[test]
    fn reads_the_shipped_checkpoint_config() {
        let c = fixture();
        assert_eq!(c.num_hidden_layers, 40);
        assert_eq!(c.hidden_size, 5120);
        assert_eq!(c.vocab_size, 129280);
        assert_eq!(c.num_attention_heads, 64);
        assert_eq!(c.num_key_value_heads, 1);
        assert_eq!(c.head_dim, 512);
        assert_eq!(c.q_lora_rank, 1280);
        assert_eq!(c.o_lora_rank, 1024);
        assert_eq!(c.o_groups, 8);
    }

    #[test]
    fn reads_the_moe_and_mtp_shape() {
        let c = fixture();
        assert_eq!(c.n_routed_experts, 384);
        assert_eq!(c.num_experts_per_tok, 6);
        assert_eq!(c.n_shared_experts, 1);
        assert_eq!(c.moe_intermediate_size, 2304);
        assert_eq!(c.num_nextn_predict_layers, 3);
        assert_eq!(c.sliding_window, 128);
        assert_eq!(c.routed_scaling_factor, 1.5);
    }

    #[test]
    fn reads_the_indexer_and_engram_shape() {
        let c = fixture();
        assert_eq!(c.index_n_heads, 32);
        assert_eq!(c.index_head_dim, 128);
        assert_eq!(c.index_topk, 512);
        assert_eq!(c.engram_max_ngram_size, 4);
        assert_eq!(c.qk_rope_head_dim, 64);
    }

    #[test]
    fn reads_the_vision_tower_shape() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/config.json");
        let text = std::fs::read_to_string(path).unwrap();
        let v = VisionConfig::from_json(&text).unwrap();
        assert_eq!(v.num_hidden_layers, 32);
        assert_eq!(v.hidden_size, 1024);
        assert_eq!(v.num_attention_heads, 16);
        assert_eq!(v.intermediate_size, 2816);
        assert_eq!(v.patch_size, 14);
        assert_eq!(v.downsample_ratio, 3);
        assert_eq!(v.max_image_tokens, 1024);
        assert_eq!(v.min_pixels, 295936);
    }

    #[test]
    fn vision_requires_its_section() {
        let err = VisionConfig::from_json(r#"{"text_config":{}}"#).unwrap_err();
        assert!(err.contains("vision_config"), "unexpected error: {err}");
    }

    #[test]
    fn missing_field_is_an_error() {
        let err = ModelConfig::from_json(r#"{"text_config":{"vocab_size":1}}"#).unwrap_err();
        assert!(err.contains("hidden_size"), "unexpected error: {err}");
    }

    #[test]
    fn reads_the_conditional_and_mtp_lists() {
        let c = fixture();
        assert_eq!(c.compress_ratios.len(), 43);
        assert_eq!(c.compress_ratios[2], 2);
        assert_eq!(c.compress_ratios[20], 1);
        assert_eq!(c.compress_ratios[39], 1);
        assert_eq!(c.compress_ratios[42], 0);
        assert_eq!(c.kv_source_layer_ids, vec![2, 8, 14, 20]);
        assert_eq!(c.index_source_layer_ids, vec![2, 8, 14, 20, 24, 28, 32, 36]);
        assert_eq!(c.engram_layer_ids, vec![1, 14]);
        assert_eq!(c.engram_num_embeddings, vec![384006168, 384016682]);
        assert_eq!(c.engram_head_dim, 256);
        assert_eq!(c.dspark_n_routed_experts, 128);
        assert_eq!(c.dspark_target_layer_ids, vec![37, 38, 39]);
    }

    #[test]
    fn reads_the_quantisation_config() {
        let c = fixture();
        assert_eq!(c.quant.quant_method, "fp8");
        assert_eq!(c.quant.activation_scheme, "dynamic");
        assert_eq!(c.quant.weight_block_size, [32, 32]);
        assert_eq!(c.quant.scale_fmt, "ue8m0");
        assert_eq!(c.quant.expert_dtype, "fp4");
    }

    /// The config alone fixes the expected field table: 1,621 non-expert names
    /// plus 40*384*6 text and 3*128*6 MTP expert tensors = 96,085.
    #[test]
    fn plan_spec_reproduces_the_pinned_field_table() {
        let c = fixture();
        let spec = c.plan_spec(32);
        spec.validate().expect("pinned config lists are coherent");
        assert_eq!(spec.n_layer, 40);
        assert_eq!(spec.n_mtp, 3);
        assert_eq!(spec.expected_names().len(), 1_621);
        let experts = c.num_hidden_layers * c.n_routed_experts * 6
            + c.num_nextn_predict_layers * c.dspark_n_routed_experts * 6;
        assert_eq!(experts, 94_464);
        assert_eq!(spec.expected_names().len() + experts, 96_085);
        // The conditional families are exactly the config layers.
        let names = spec.expected_names();
        let text: Vec<&str> = names
            .iter()
            .filter(|e| e.name.starts_with("layers.2."))
            .map(|e| e.name.as_str())
            .collect();
        assert!(text.iter().any(|n| n.ends_with("attn.compressor.wgate.weight")));
        assert!(text.iter().any(|n| n.ends_with("attn.indexer.wk.weight")));
        let layer20: Vec<&str> = names
            .iter()
            .filter(|e| e.name.starts_with("layers.20."))
            .map(|e| e.name.as_str())
            .collect();
        assert!(!layer20.iter().any(|n| n.ends_with("attn.compressor.wgate.weight")));
        let layer24: Vec<&str> = names
            .iter()
            .filter(|e| e.name.starts_with("layers.24."))
            .map(|e| e.name.as_str())
            .collect();
        assert!(!layer24.iter().any(|n| n.ends_with("attn.indexer.wk.weight")));
        assert!(layer24.iter().any(|n| n.ends_with("attn.indexer.wq_b.weight")));
    }
}
