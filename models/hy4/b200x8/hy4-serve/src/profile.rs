//! The Hy4 checkpoint this build serves: the geometry read from `config.json` and checked
//! against the constants the forward path is built for.
//!
//! Only metadata is read (no tensor file). The language model's fields live under
//! `text_config` in the multimodal config (`HYV4VLForConditionalGeneration`); the
//! quantization block size is top level.

use anyhow::{bail, Context, Result};
use serde_json::Value;

/// `config.json` `architectures[0]` of the official checkpoint.
pub const ARCHITECTURE: &str = "HYV4VLForConditionalGeneration";

/// Tool-call and reasoning parser family of the official recipes (`hy_v4` for both).
pub const PARSER_FAMILY: &str = "hy_v4";

/// The shared frontend's name for that family's tool-call and reasoning detectors (one name
/// for both; crates/ carry no model names). The profile reports it for both parsers.
pub const FRONTEND_PARSER: &str = "hunyuan";

/// Geometry of the checkpoint, as far as this line's kernels and memory plan depend on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Geometry {
    /// `hidden_size`.
    pub hidden_size: u64,
    /// `num_hidden_layers`.
    pub num_layers: u64,
    /// `num_attention_heads`.
    pub num_heads: u64,
    /// `q_lora_rank`.
    pub q_lora_rank: u64,
    /// `kv_lora_rank` (the 512-wide latent of the raw576 KV row).
    pub kv_lora_rank: u64,
    /// `qk_rope_head_dim` (the 64-wide rope part of the raw576 KV row).
    pub qk_rope_head_dim: u64,
    /// `qk_nope_head_dim`.
    pub qk_nope_head_dim: u64,
    /// `v_head_dim`.
    pub v_head_dim: u64,
    /// `index_topk` (sparse attention keys per query).
    pub index_topk: u64,
    /// `index_n_heads`.
    pub index_n_heads: u64,
    /// `index_head_dim`.
    pub index_head_dim: u64,
    /// `vocab_size`.
    pub vocab_size: u64,
    /// `n_routed_experts`.
    pub routed_experts: u64,
    /// `num_experts_per_tok`.
    pub experts_per_token: u64,
    /// `moe_intermediate_size`.
    pub moe_intermediate_size: u64,
    /// `intermediate_size` (the dense FFN of the first layers).
    pub intermediate_size: u64,
    /// `first_k_dense_replace`.
    pub dense_layers: u64,
    /// `hc_mult` (iHC streams).
    pub hc_mult: u64,
    /// `learnable_sink` (one attention sink per head).
    pub learnable_sink: bool,
    /// `gated_mla` (sigmoid output gate).
    pub gated_mla: bool,
    /// `max_position_embeddings`.
    pub max_position_embeddings: u64,
    /// `quantization_config ... weights.block_structure`.
    pub weight_block: [u64; 2],
}

/// The geometry of Hy4-FP8 (revision d063b585), which this build is written for.
pub const EXPECTED: Geometry = Geometry {
    hidden_size: 6144,
    num_layers: 78,
    num_heads: 64,
    q_lora_rank: 2048,
    kv_lora_rank: 512,
    qk_rope_head_dim: 64,
    qk_nope_head_dim: 192,
    v_head_dim: 256,
    index_topk: 2048,
    index_n_heads: 32,
    index_head_dim: 128,
    vocab_size: 120_832,
    routed_experts: 256,
    experts_per_token: 8,
    moe_intermediate_size: 2048,
    intermediate_size: 18_432,
    dense_layers: 1,
    hc_mult: 4,
    learnable_sink: true,
    gated_mla: true,
    max_position_embeddings: 1 << 20,
    weight_block: [hy4_kernels::fp8::FP8_BLOCK as u64, hy4_kernels::fp8::FP8_BLOCK as u64],
};

impl Geometry {
    /// `(name, value)` of every field, for a readable mismatch report.
    fn fields(&self) -> Vec<(&'static str, String)> {
        vec![
            ("hidden_size", self.hidden_size.to_string()),
            ("num_hidden_layers", self.num_layers.to_string()),
            ("num_attention_heads", self.num_heads.to_string()),
            ("q_lora_rank", self.q_lora_rank.to_string()),
            ("kv_lora_rank", self.kv_lora_rank.to_string()),
            ("qk_rope_head_dim", self.qk_rope_head_dim.to_string()),
            ("qk_nope_head_dim", self.qk_nope_head_dim.to_string()),
            ("v_head_dim", self.v_head_dim.to_string()),
            ("index_topk", self.index_topk.to_string()),
            ("index_n_heads", self.index_n_heads.to_string()),
            ("index_head_dim", self.index_head_dim.to_string()),
            ("vocab_size", self.vocab_size.to_string()),
            ("n_routed_experts", self.routed_experts.to_string()),
            ("num_experts_per_tok", self.experts_per_token.to_string()),
            ("moe_intermediate_size", self.moe_intermediate_size.to_string()),
            ("intermediate_size", self.intermediate_size.to_string()),
            ("first_k_dense_replace", self.dense_layers.to_string()),
            ("hc_mult", self.hc_mult.to_string()),
            ("learnable_sink", self.learnable_sink.to_string()),
            ("gated_mla", self.gated_mla.to_string()),
            ("max_position_embeddings", self.max_position_embeddings.to_string()),
            ("weight_block_size", format!("{:?}", self.weight_block)),
        ]
    }
}

fn text_config(config: &Value) -> &Value {
    config.get("text_config").filter(|v| v.is_object()).unwrap_or(config)
}

fn uint(cfg: &Value, key: &str) -> Result<u64> {
    cfg.get(key).and_then(Value::as_u64).with_context(|| format!("config.json: {key} missing or not an unsigned integer"))
}

fn flag(cfg: &Value, key: &str) -> Result<bool> {
    cfg.get(key).and_then(Value::as_bool).with_context(|| format!("config.json: {key} missing or not a boolean"))
}

/// The weight block size of the checkpoint's block-FP8 config group.
fn weight_block(config: &Value) -> Result<[u64; 2]> {
    let groups = config
        .pointer("/quantization_config/config_groups")
        .and_then(Value::as_object)
        .context("config.json: quantization_config.config_groups missing")?;
    let mut blocks = groups.values().filter_map(|g| g.pointer("/weights/block_structure")).map(|b| {
        b.as_array()
            .filter(|a| a.len() == 2)
            .and_then(|a| Some([a[0].as_u64()?, a[1].as_u64()?]))
            .context("config.json: weights.block_structure is not [rows, cols]")
    });
    let first = blocks.next().context("config.json: no config group has weights.block_structure")??;
    for other in blocks {
        if other? != first {
            bail!("config.json: config groups disagree on weights.block_structure");
        }
    }
    Ok(first)
}

/// Read the geometry from a parsed `config.json`.
pub fn read_geometry(config: &Value) -> Result<Geometry> {
    let t = text_config(config);
    Ok(Geometry {
        hidden_size: uint(t, "hidden_size")?,
        num_layers: uint(t, "num_hidden_layers")?,
        num_heads: uint(t, "num_attention_heads")?,
        q_lora_rank: uint(t, "q_lora_rank")?,
        kv_lora_rank: uint(t, "kv_lora_rank")?,
        qk_rope_head_dim: uint(t, "qk_rope_head_dim")?,
        qk_nope_head_dim: uint(t, "qk_nope_head_dim")?,
        v_head_dim: uint(t, "v_head_dim")?,
        index_topk: uint(t, "index_topk")?,
        index_n_heads: uint(t, "index_n_heads")?,
        index_head_dim: uint(t, "index_head_dim")?,
        vocab_size: uint(t, "vocab_size")?,
        routed_experts: uint(t, "n_routed_experts")?,
        experts_per_token: uint(t, "num_experts_per_tok")?,
        moe_intermediate_size: uint(t, "moe_intermediate_size")?,
        intermediate_size: uint(t, "intermediate_size")?,
        dense_layers: uint(t, "first_k_dense_replace")?,
        hc_mult: uint(t, "hc_mult")?,
        learnable_sink: flag(t, "learnable_sink")?,
        gated_mla: flag(t, "gated_mla")?,
        max_position_embeddings: uint(t, "max_position_embeddings")?,
        weight_block: weight_block(config)?,
    })
}

/// Refuse a checkpoint whose geometry differs from [`EXPECTED`], naming every differing
/// field.
pub fn check_geometry(found: &Geometry) -> Result<()> {
    if *found == EXPECTED {
        return Ok(());
    }
    let diffs: Vec<String> = found
        .fields()
        .into_iter()
        .zip(EXPECTED.fields())
        .filter(|(f, e)| f.1 != e.1)
        .map(|(f, e)| format!("{} = {} (this build: {})", f.0, f.1, e.1))
        .collect();
    bail!("config.json does not describe the checkpoint this hy4 build serves: {}", diffs.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    fn fixture_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/profile-min")
    }

    fn read(dir: &Path) -> Value {
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap()
    }

    #[test]
    fn the_fixture_has_the_expected_geometry() {
        let config = read(&fixture_dir());
        let g = read_geometry(&config).unwrap();
        assert_eq!(g, EXPECTED);
        check_geometry(&g).unwrap();
        assert_eq!(config["architectures"][0], ARCHITECTURE);
    }

    #[test]
    fn a_different_geometry_names_each_field() {
        let mut config = read(&fixture_dir());
        config["text_config"]["num_attention_heads"] = 128.into();
        config["text_config"]["learnable_sink"] = false.into();
        let err = check_geometry(&read_geometry(&config).unwrap()).unwrap_err().to_string();
        assert!(err.contains("num_attention_heads = 128 (this build: 64)"), "{err}");
        assert!(err.contains("learnable_sink = false (this build: true)"), "{err}");
        assert!(!err.contains("kv_lora_rank"), "{err}");
    }

    #[test]
    fn missing_fields_and_odd_block_sizes_are_refused() {
        let mut config = read(&fixture_dir());
        config["text_config"].as_object_mut().unwrap().remove("index_topk");
        assert!(read_geometry(&config).unwrap_err().to_string().contains("index_topk"));
        let mut config = read(&fixture_dir());
        config["quantization_config"]["config_groups"]["block_fp8_w8a8"]["weights"]["block_structure"] =
            serde_json::json!([128, 64]);
        let g = read_geometry(&config).unwrap();
        assert!(check_geometry(&g).unwrap_err().to_string().contains("weight_block_size = [128, 64]"));
    }

    /// The official checkpoint itself (P1-4), when `HY4_WEIGHTS_DIR` names it; only
    /// config.json is read.
    #[test]
    fn the_official_checkpoint_matches_when_present() {
        let Some(dir) = std::env::var_os("HY4_WEIGHTS_DIR") else {
            eprintln!("HY4_WEIGHTS_DIR unset: official checkpoint check skipped");
            return;
        };
        let config = read(Path::new(&dir));
        assert_eq!(config["architectures"][0], ARCHITECTURE);
        check_geometry(&read_geometry(&config).unwrap()).unwrap();
    }
}
