//! The MiMo-V2.6-Flash checkpoint this build serves: the geometry read from `config.json`
//! and checked against the constants the forward path is built for.
//!
//! Only metadata is read (no tensor file). The language model's fields are top level; the
//! multimodal sub-configs (`vision_config`, `audio_config`) are not read here.

use anyhow::{bail, Context, Result};
use serde_json::Value;

/// `config.json` `architectures[0]` of the official checkpoint.
pub const ARCHITECTURE: &str = "MiMoV2ForCausalLM";

/// Geometry of the checkpoint, as far as this line's kernels, weight loader and memory plan
/// depend on it. Floating-point fields are kept as the decimal text of `config.json` so a
/// mismatch report shows them as written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Geometry {
    /// `hidden_size`.
    pub hidden_size: u64,
    /// `num_hidden_layers`.
    pub num_layers: u64,
    /// `hybrid_layer_pattern` as a bit set: bit `i` set when layer `i` is sliding-window.
    pub swa_layers: u64,
    /// `moe_layer_freq` as a bit set: bit `i` set when layer `i` is a routed-expert layer.
    pub moe_layers: u64,
    /// `num_attention_heads` / `num_key_value_heads` (global-attention layers).
    pub ga_heads: [u64; 2],
    /// `swa_num_attention_heads` / `swa_num_key_value_heads`.
    pub swa_heads: [u64; 2],
    /// `head_dim` / `v_head_dim` (global-attention layers).
    pub ga_head_dims: [u64; 2],
    /// `swa_head_dim` / `swa_v_head_dim`.
    pub swa_head_dims: [u64; 2],
    /// `partial_rotary_factor`.
    pub partial_rotary_factor: String,
    /// `rope_theta` (global-attention layers).
    pub rope_theta: String,
    /// `swa_rope_theta` (sliding-window and MTP layers).
    pub swa_rope_theta: String,
    /// `sliding_window`.
    pub sliding_window: u64,
    /// `attention_value_scale` (V is scaled by it before the KV write).
    pub attention_value_scale: String,
    /// `add_swa_attention_sink_bias` / `add_full_attention_sink_bias`.
    pub sink_bias: [bool; 2],
    /// `attention_projection_layout`.
    pub projection_layout: String,
    /// `vocab_size`.
    pub vocab_size: u64,
    /// `tie_word_embeddings`.
    pub tied_embeddings: bool,
    /// `n_routed_experts`.
    pub routed_experts: u64,
    /// `num_experts_per_tok`.
    pub experts_per_token: u64,
    /// `moe_intermediate_size`.
    pub moe_intermediate_size: u64,
    /// `intermediate_size` (the dense FFN of the non-MoE layers).
    pub intermediate_size: u64,
    /// `scoring_func`.
    pub scoring_func: String,
    /// `n_group` / `topk_group`.
    pub groups: [u64; 2],
    /// `norm_topk_prob`.
    pub norm_topk_prob: bool,
    /// `routed_scaling_factor` (`null` reads as `1.0`, the routing scale it stands for).
    pub routed_scaling_factor: String,
    /// `num_nextn_predict_layers` (MTP layers).
    pub mtp_layers: u64,
    /// `layernorm_epsilon`.
    pub layernorm_epsilon: String,
    /// `max_position_embeddings`.
    pub max_position_embeddings: u64,
    /// `quantization_config.weight_block_size` (block FP8 of the dense projections).
    pub weight_block: [u64; 2],
    /// `quantization_config.store_dtype` (the routed experts' storage).
    pub expert_store: String,
    /// `quantization_config.mxfp4_block_size`.
    pub mxfp4_block: u64,
}

/// Layers 0, 5, 11, 17, 23, 29, 35, 41 and 47 use global attention; the other 39 of the 48
/// use the sliding window.
const GA_LAYERS: [u32; 9] = [0, 5, 11, 17, 23, 29, 35, 41, 47];

const fn layer_bits(n: u32) -> u64 {
    if n >= 64 {
        u64::MAX
    } else {
        (1u64 << n) - 1
    }
}

const fn swa_bits() -> u64 {
    let mut bits = layer_bits(48);
    let mut i = 0;
    while i < GA_LAYERS.len() {
        bits &= !(1u64 << GA_LAYERS[i]);
        i += 1;
    }
    bits
}

/// The geometry of MiMo-V2.6-Flash, which this build is written for.
pub fn expected() -> Geometry {
    Geometry {
        hidden_size: 4096,
        num_layers: 48,
        swa_layers: swa_bits(),
        moe_layers: layer_bits(48) & !1,
        ga_heads: [64, 4],
        swa_heads: [64, 8],
        ga_head_dims: [192, 128],
        swa_head_dims: [192, 128],
        partial_rotary_factor: "0.334".into(),
        rope_theta: "10000000".into(),
        swa_rope_theta: "10000".into(),
        sliding_window: 128,
        attention_value_scale: "0.707".into(),
        sink_bias: [true, false],
        projection_layout: "fused_qkv".into(),
        vocab_size: 152_576,
        tied_embeddings: false,
        routed_experts: 256,
        experts_per_token: 8,
        moe_intermediate_size: 2048,
        intermediate_size: 16_384,
        scoring_func: "sigmoid".into(),
        groups: [1, 1],
        norm_topk_prob: true,
        routed_scaling_factor: "1".into(),
        mtp_layers: 3,
        layernorm_epsilon: "0.000001".into(),
        max_position_embeddings: 1 << 20,
        weight_block: [128, 128],
        expert_store: "mxfp4".into(),
        mxfp4_block: 32,
    }
}

impl Geometry {
    /// Rotary dimensions per head: the leading `int(head_dim * partial_rotary_factor)`
    /// dimensions of the query/key head (64 of 192).
    pub fn rotary_dim(&self) -> Option<u64> {
        let f: f64 = self.partial_rotary_factor.parse().ok()?;
        Some((self.ga_head_dims[0] as f64 * f) as u64)
    }

    /// `(name, value)` of every field, for a readable mismatch report.
    fn fields(&self) -> Vec<(&'static str, String)> {
        vec![
            ("hidden_size", self.hidden_size.to_string()),
            ("num_hidden_layers", self.num_layers.to_string()),
            ("hybrid_layer_pattern", format!("{:#014x}", self.swa_layers)),
            ("moe_layer_freq", format!("{:#014x}", self.moe_layers)),
            ("num_attention_heads/num_key_value_heads", format!("{:?}", self.ga_heads)),
            ("swa_num_attention_heads/swa_num_key_value_heads", format!("{:?}", self.swa_heads)),
            ("head_dim/v_head_dim", format!("{:?}", self.ga_head_dims)),
            ("swa_head_dim/swa_v_head_dim", format!("{:?}", self.swa_head_dims)),
            ("partial_rotary_factor", self.partial_rotary_factor.clone()),
            ("rope_theta", self.rope_theta.clone()),
            ("swa_rope_theta", self.swa_rope_theta.clone()),
            ("sliding_window", self.sliding_window.to_string()),
            ("attention_value_scale", self.attention_value_scale.clone()),
            ("add_swa_attention_sink_bias/add_full_attention_sink_bias", format!("{:?}", self.sink_bias)),
            ("attention_projection_layout", self.projection_layout.clone()),
            ("vocab_size", self.vocab_size.to_string()),
            ("tie_word_embeddings", self.tied_embeddings.to_string()),
            ("n_routed_experts", self.routed_experts.to_string()),
            ("num_experts_per_tok", self.experts_per_token.to_string()),
            ("moe_intermediate_size", self.moe_intermediate_size.to_string()),
            ("intermediate_size", self.intermediate_size.to_string()),
            ("scoring_func", self.scoring_func.clone()),
            ("n_group/topk_group", format!("{:?}", self.groups)),
            ("norm_topk_prob", self.norm_topk_prob.to_string()),
            ("routed_scaling_factor", self.routed_scaling_factor.clone()),
            ("num_nextn_predict_layers", self.mtp_layers.to_string()),
            ("layernorm_epsilon", self.layernorm_epsilon.clone()),
            ("max_position_embeddings", self.max_position_embeddings.to_string()),
            ("weight_block_size", format!("{:?}", self.weight_block)),
            ("store_dtype", self.expert_store.clone()),
            ("mxfp4_block_size", self.mxfp4_block.to_string()),
        ]
    }
}

fn uint(cfg: &Value, key: &str) -> Result<u64> {
    cfg.get(key).and_then(Value::as_u64).with_context(|| format!("config.json: {key} missing or not an unsigned integer"))
}

fn flag(cfg: &Value, key: &str) -> Result<bool> {
    cfg.get(key).and_then(Value::as_bool).with_context(|| format!("config.json: {key} missing or not a boolean"))
}

fn text(cfg: &Value, key: &str) -> Result<String> {
    cfg.get(key).and_then(Value::as_str).map(str::to_string).with_context(|| format!("config.json: {key} missing or not a string"))
}

/// A number as decimal text: integral values without a fraction (`1e7` reads `10000000`),
/// others in Rust's shortest round-trip form, which never uses an exponent (`0.707`,
/// `1e-6` as `0.000001`).
fn number(cfg: &Value, key: &str) -> Result<String> {
    let v = cfg.get(key).and_then(Value::as_f64).with_context(|| format!("config.json: {key} missing or not a number"))?;
    Ok(decimal(v))
}

fn decimal(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

fn pair(cfg: &Value, a: &str, b: &str) -> Result<[u64; 2]> {
    Ok([uint(cfg, a)?, uint(cfg, b)?])
}

/// A per-layer 0/1 list as a bit set (bit `i` = entry `i` is 1); `layers` entries exactly.
fn layer_set(cfg: &Value, key: &str, layers: u64) -> Result<u64> {
    let list = cfg.get(key).and_then(Value::as_array).with_context(|| format!("config.json: {key} missing or not a list"))?;
    if list.len() as u64 != layers || layers > 64 {
        bail!("config.json: {key} has {} entries for {layers} layers", list.len());
    }
    let mut bits = 0u64;
    for (i, v) in list.iter().enumerate() {
        match v.as_u64() {
            Some(0) => {}
            Some(1) => bits |= 1 << i,
            _ => bail!("config.json: {key}[{i}] is {v}, not 0 or 1"),
        }
    }
    Ok(bits)
}

/// Read the geometry from a parsed `config.json`.
pub fn read_geometry(config: &Value) -> Result<Geometry> {
    let t = config;
    let num_layers = uint(t, "num_hidden_layers")?;
    let q = t.get("quantization_config").context("config.json: quantization_config missing")?;
    let block = q
        .get("weight_block_size")
        .and_then(Value::as_array)
        .filter(|a| a.len() == 2)
        .and_then(|a| Some([a[0].as_u64()?, a[1].as_u64()?]))
        .context("config.json: quantization_config.weight_block_size is not [rows, cols]")?;
    let routed_scaling_factor = match t.get("routed_scaling_factor") {
        None | Some(Value::Null) => "1".to_string(),
        Some(_) => number(t, "routed_scaling_factor")?,
    };
    Ok(Geometry {
        hidden_size: uint(t, "hidden_size")?,
        num_layers,
        swa_layers: layer_set(t, "hybrid_layer_pattern", num_layers)?,
        moe_layers: layer_set(t, "moe_layer_freq", num_layers)?,
        ga_heads: pair(t, "num_attention_heads", "num_key_value_heads")?,
        swa_heads: pair(t, "swa_num_attention_heads", "swa_num_key_value_heads")?,
        ga_head_dims: pair(t, "head_dim", "v_head_dim")?,
        swa_head_dims: pair(t, "swa_head_dim", "swa_v_head_dim")?,
        partial_rotary_factor: number(t, "partial_rotary_factor")?,
        rope_theta: number(t, "rope_theta")?,
        swa_rope_theta: number(t, "swa_rope_theta")?,
        sliding_window: uint(t, "sliding_window")?,
        attention_value_scale: number(t, "attention_value_scale")?,
        sink_bias: [flag(t, "add_swa_attention_sink_bias")?, flag(t, "add_full_attention_sink_bias")?],
        projection_layout: text(t, "attention_projection_layout")?,
        vocab_size: uint(t, "vocab_size")?,
        tied_embeddings: flag(t, "tie_word_embeddings")?,
        routed_experts: uint(t, "n_routed_experts")?,
        experts_per_token: uint(t, "num_experts_per_tok")?,
        moe_intermediate_size: uint(t, "moe_intermediate_size")?,
        intermediate_size: uint(t, "intermediate_size")?,
        scoring_func: text(t, "scoring_func")?,
        groups: pair(t, "n_group", "topk_group")?,
        norm_topk_prob: flag(t, "norm_topk_prob")?,
        routed_scaling_factor,
        mtp_layers: uint(t, "num_nextn_predict_layers")?,
        layernorm_epsilon: number(t, "layernorm_epsilon")?,
        max_position_embeddings: uint(t, "max_position_embeddings")?,
        weight_block: block,
        expert_store: text(q, "store_dtype")?,
        mxfp4_block: uint(q, "mxfp4_block_size")?,
    })
}

/// Refuse a checkpoint whose geometry differs from [`expected`], naming every differing
/// field.
pub fn check_geometry(found: &Geometry) -> Result<()> {
    let want = expected();
    if *found == want {
        return Ok(());
    }
    let diffs: Vec<String> = found
        .fields()
        .into_iter()
        .zip(want.fields())
        .filter(|(f, e)| f.1 != e.1)
        .map(|(f, e)| format!("{} = {} (this build: {})", f.0, f.1, e.1))
        .collect();
    bail!("config.json does not describe the checkpoint this mimo26f build serves: {}", diffs.join(", "))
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
        assert_eq!(g, expected());
        check_geometry(&g).unwrap();
        assert_eq!(config["architectures"][0], ARCHITECTURE);
        assert_eq!(g.rotary_dim(), Some(64));
        assert_eq!(g.swa_layers.count_ones(), 39);
        assert_eq!(g.moe_layers.count_ones(), 47);
    }

    #[test]
    fn a_different_geometry_names_each_field() {
        let mut config = read(&fixture_dir());
        config["swa_num_key_value_heads"] = 4.into();
        config["add_swa_attention_sink_bias"] = false.into();
        config["attention_value_scale"] = 0.5.into();
        let err = check_geometry(&read_geometry(&config).unwrap()).unwrap_err().to_string();
        assert!(err.contains("swa_num_attention_heads/swa_num_key_value_heads = [64, 4] (this build: [64, 8])"), "{err}");
        assert!(err.contains("add_swa_attention_sink_bias/add_full_attention_sink_bias = [false, false]"), "{err}");
        assert!(err.contains("attention_value_scale = 0.5 (this build: 0.707)"), "{err}");
        assert!(!err.contains("vocab_size"), "{err}");
    }

    #[test]
    fn a_moved_global_layer_is_refused() {
        let mut config = read(&fixture_dir());
        config["hybrid_layer_pattern"][5] = 1.into();
        config["hybrid_layer_pattern"][6] = 0.into();
        let err = check_geometry(&read_geometry(&config).unwrap()).unwrap_err().to_string();
        assert!(err.starts_with("config.json does not describe") && err.contains("hybrid_layer_pattern"), "{err}");
    }

    #[test]
    fn missing_fields_odd_patterns_and_block_sizes_are_refused() {
        let mut config = read(&fixture_dir());
        config.as_object_mut().unwrap().remove("swa_rope_theta");
        assert!(read_geometry(&config).unwrap_err().to_string().contains("swa_rope_theta"));
        let mut config = read(&fixture_dir());
        config["moe_layer_freq"] = serde_json::json!([0, 1, 1]);
        assert!(read_geometry(&config).unwrap_err().to_string().contains("moe_layer_freq has 3 entries for 48 layers"));
        let mut config = read(&fixture_dir());
        config["hybrid_layer_pattern"][3] = 2.into();
        assert!(read_geometry(&config).unwrap_err().to_string().contains("hybrid_layer_pattern[3] is 2"));
        let mut config = read(&fixture_dir());
        config["quantization_config"]["weight_block_size"] = serde_json::json!([128, 64]);
        let g = read_geometry(&config).unwrap();
        assert!(check_geometry(&g).unwrap_err().to_string().contains("weight_block_size = [128, 64]"));
    }

    #[test]
    fn numbers_read_as_written() {
        assert_eq!(decimal(10_000_000.0), "10000000");
        assert_eq!(decimal(0.707), "0.707");
        assert_eq!(decimal(0.334), "0.334");
        assert_eq!(decimal(1e-6), "0.000001");
        let mut config = read(&fixture_dir());
        config["routed_scaling_factor"] = 2.5.into();
        assert_eq!(read_geometry(&config).unwrap().routed_scaling_factor, "2.5");
    }

    /// The official checkpoint itself, when `IG_MIMO26F_WEIGHTS_DIR` names it; only
    /// config.json is read.
    #[test]
    fn the_official_checkpoint_matches_when_present() {
        let Some(dir) = std::env::var_os("IG_MIMO26F_WEIGHTS_DIR") else {
            eprintln!("IG_MIMO26F_WEIGHTS_DIR unset: official checkpoint check skipped");
            return;
        };
        let config = read(Path::new(&dir));
        assert_eq!(config["architectures"][0], ARCHITECTURE);
        check_geometry(&read_geometry(&config).unwrap()).unwrap();
    }
}
