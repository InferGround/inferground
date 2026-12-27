//! Official `config.json` reading (the Hy4f text model's `text_config`) for the model contract
//! (`crate::hy4f_contract`).
//!
//! Two things in here are load-bearing for later waves:
//!
//!  * the rope/indexer parameters are **read and asserted**, never defaulted. A
//!    silent `rope_theta` or `qk_rope_head_dim` mismatch shifts every frequency and
//!    surfaces only as a quality loss;
//!  * `full_layers()` returns the layers whose `indexer_types[i] == "full"`, read
//!    straight from the config. It is deliberately *not* derived from
//!    `index_topk_freq` / `index_topk_pattern`: the Phase 1 analysis showed the
//!    default schedule degenerates to "all 78 layers are full", which would size the
//!    indexer K cache wrongly and change which layers share top-k. The test
//!    `full_layers_ignores_the_topk_schedule` builds a config where the schedule and
//!    the table disagree and asserts the table wins.

use std::path::Path;

use serde_json::Value;

use crate::{Error, Result};

/// The config numbers the host decode forward cannot invent: the hidden width, the vocabulary,
/// the dense-layer count, the router's top-k / normalisation / scaling, and the trunk
/// RMSNorm eps. [`Hy4fConfig::forward_config`] refuses an absent one by name.
#[derive(Debug, Clone, PartialEq)]
pub struct ForwardConfig {
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub first_dense: u32,
    pub top_k: u32,
    pub norm_topk_prob: bool,
    pub routed_scaling: f32,
    pub rms_norm_eps: f32,
    /// `max_position_embeddings`, when the config carries it; used only as an upper bound
    /// for the KV arena the caller asks for.
    pub max_position_embeddings: Option<u32>,
}

/// The subset of the checkpoint config that the RoPE/indexer contract depends on.
#[derive(Debug, Clone, PartialEq)]
pub struct Hy4fConfig {
    pub num_hidden_layers: u32,
    pub num_nextn_predict_layers: u32,
    pub rope_theta: f64,
    /// `rope_parameters.rope_type`; only "default" is the checkpoint's schedule.
    pub rope_type: String,
    /// Top-level `rope_interleave` (the trunk's rope is interleaved too).
    pub rope_interleave: bool,
    pub qk_rope_head_dim: u32,
    pub qk_nope_head_dim: u32,
    pub v_head_dim: u32,
    pub kv_lora_rank: u32,
    pub q_lora_rank: u32,
    pub indexer_rope_interleave: bool,
    pub index_head_dim: u32,
    pub index_n_heads: u32,
    pub index_topk: u32,
    /// One entry per main layer: `"full"` or `"shared"`.
    pub indexer_types: Vec<String>,
    /// `rope_parameters.mrope_section` (frequency pairs per position axis), when present.
    pub mrope_section: Option<Vec<u32>>,
    /// `rope_parameters.mrope_interleaved`, when present.
    pub mrope_interleaved: Option<bool>,
    /// `intermediate_size`: the dense MLP width.
    pub intermediate_size: Option<u32>,
    /// `moe_intermediate_size`: one routed (and the shared) expert's width.
    pub moe_intermediate_size: Option<u32>,
    pub n_routed_experts: Option<u32>,
    // ----------------------------------------------------------------------
    // Fields the host decode forward needs. They are reads of the official config
    // (`hidden_size`, `vocab_size`, `rms_norm_eps`, `first_k_dense_replace`,
    // `num_experts_per_tok`, `norm_topk_prob`, `routed_scaling_factor`,
    // `max_position_embeddings`, `mlp_layer_types`) but they are kept optional
    // here so the shrunk config/loader fixtures keep parsing. The forward refuses an
    // absent one **by name** (`forward_config`) instead of defaulting a number
    // that silently changes the model: a default hidden width or eps is exactly
    // the class of bug the RoPE/indexer contract forbids.
    // ----------------------------------------------------------------------
    pub hidden_size: Option<u32>,
    pub vocab_size: Option<u32>,
    pub rms_norm_eps: Option<f64>,
    /// `first_k_dense_replace`: the first N layers use the dense MLP.
    pub first_k_dense_replace: Option<u32>,
    pub num_experts_per_tok: Option<u32>,
    pub norm_topk_prob: Option<bool>,
    pub routed_scaling_factor: Option<f64>,
    pub max_position_embeddings: Option<u32>,
    /// Per-layer `"dense"` / `"sparse"` list. The official config carries it and the
    /// forward-graph inventory records it as authoritative over `first_k_dense_replace`;
    /// the two are cross-checked when both are present.
    pub mlp_layer_types: Option<Vec<String>>,
    // ----------------------------------------------------------------------
    // Hy4f's iHC (the multi-stream residual) and the attention output gate
    // items. Optional for the same reason as the block above;
    // the model contract (`crate::hy4f_contract`) refuses an absent one by name.
    // ----------------------------------------------------------------------
    /// `num_attention_heads`: query heads of the main attention.
    pub num_attention_heads: Option<u32>,
    /// `gated_mla`: the attention output passes the output gate before `o_proj`.
    pub gated_mla: Option<bool>,
    /// `gating_type`: how the output gate applies (`"elementwise"`: one value per column).
    pub gating_type: Option<String>,
    /// `enable_ihc`: the residual is `hc_mult` streams wide.
    pub enable_ihc: Option<bool>,
    /// `hc_mult`: residual streams of the iHC.
    pub hc_mult: Option<u32>,
    /// `hc_eps`: added to every iHC gate after its sigmoid.
    pub hc_eps: Option<f64>,
    /// `hc_magnitude`: the scale of the iHC post gates' sigmoid.
    pub hc_magnitude: Option<f64>,
    // ----------------------------------------------------------------------
    // Hy4f hybrid DSA/SWA, LatentMoE, Sandwich Norm, and Engram fields.
    // ----------------------------------------------------------------------
    /// Per-layer `"deepseek_sparse_attention"` / `"sliding_attention"` schedule.
    pub layer_types: Option<Vec<String>>,
    /// SWA RoPE base theta (`rope_parameters.sliding_attention.rope_theta`, 1e4).
    pub swa_rope_theta: Option<f64>,
    /// Sliding window width (512).
    pub sliding_window: Option<u32>,
    /// Query heads for SWA layers (64).
    pub swa_num_attention_heads: Option<u32>,
    /// LatentMoE routed-expert latent dimension (1536).
    pub routed_expert_hidden_size: Option<u32>,
    /// Sandwich norm flag (`post_proj_norm`, `combine_output_norm`, `post_fc2_norm`).
    pub sandwich_norm: Option<bool>,
    /// Compressed indexer flag (`use_compressed_indexer`).
    pub use_compressed_indexer: Option<bool>,
}

fn require<'a>(root: &'a Value, key: &str) -> Result<&'a Value> {
    root.get(key)
        .ok_or_else(|| Error::new(format!("config: required key '{key}' is missing")))
}

fn as_u32(root: &Value, key: &str) -> Result<u32> {
    require(root, key)?
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| Error::new(format!("config: '{key}' is not a non-negative integer")))
}

/// An optional key of a given JSON type. An absent key is `None`; a *present* key of the
/// wrong type is an error, so a typo cannot masquerade as "the config did not carry it".
fn opt_u32(root: &Value, key: &str) -> Result<Option<u32>> {
    match root.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| Error::new(format!("config: '{key}' is not a non-negative integer"))),
    }
}

fn opt_f64(root: &Value, key: &str) -> Result<Option<f64>> {
    match root.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| Error::new(format!("config: '{key}' is not a number"))),
    }
}

fn opt_bool(root: &Value, key: &str) -> Result<Option<bool>> {
    match root.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| Error::new(format!("config: '{key}' is not a boolean"))),
    }
}

fn opt_str(root: &Value, key: &str) -> Result<Option<String>> {
    match root.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_str()
            .map(|s| Some(s.to_string()))
            .ok_or_else(|| Error::new(format!("config: '{key}' is not a string"))),
    }
}

fn opt_str_list(root: &Value, key: &str) -> Result<Option<Vec<String>>> {
    match root.get(key) {
        None => Ok(None),
        Some(v) => {
            let items = v
                .as_array()
                .ok_or_else(|| Error::new(format!("config: '{key}' is not an array")))?;
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(
                    item.as_str()
                        .ok_or_else(|| Error::new(format!("config: '{key}' has a non-string entry")))?
                        .to_string(),
                );
            }
            Ok(Some(out))
        }
    }
}

/// `rope_theta` lives under `rope_parameters.deepseek_sparse_attention.rope_theta` (Hy4f)
/// or `rope_parameters.rope_theta` (flat fallback).
fn rope_theta(root: &Value) -> Result<f64> {
    if let Some(v) = root
        .get("rope_parameters")
        .and_then(|r| r.get("deepseek_sparse_attention"))
        .and_then(|r| r.get("rope_theta"))
        .and_then(Value::as_f64)
    {
        return Ok(v);
    }
    if let Some(v) = root
        .get("rope_parameters")
        .and_then(|r| r.get("rope_theta"))
        .and_then(Value::as_f64)
    {
        return Ok(v);
    }
    root.get("rope_theta")
        .and_then(Value::as_f64)
        .ok_or_else(|| {
            Error::new("config: rope_theta not found (expected under 'rope_parameters')")
        })
}

fn swa_rope_theta(root: &Value) -> Option<f64> {
    root.get("rope_parameters")
        .and_then(|r| r.get("sliding_attention"))
        .and_then(|r| r.get("rope_theta"))
        .and_then(Value::as_f64)
}

/// `rope_type` decides how positions map to angles; anything but "default" would
/// change every frequency, so it is surfaced rather than ignored.
fn rope_type(root: &Value) -> String {
    if let Some(s) = root
        .get("rope_parameters")
        .and_then(|r| r.get("deepseek_sparse_attention"))
        .and_then(|r| r.get("rope_type"))
        .and_then(Value::as_str)
    {
        return s.to_string();
    }
    root.get("rope_parameters")
        .and_then(|r| r.get("rope_type"))
        .and_then(Value::as_str)
        .unwrap_or("default")
        .to_string()
}

fn rope_param<'a>(root: &'a Value, key: &str) -> Option<&'a Value> {
    root.get("rope_parameters")
        .and_then(|r| r.get("deepseek_sparse_attention"))
        .and_then(|r| r.get(key))
        .or_else(|| root.get("rope_parameters").and_then(|r| r.get(key)))
}

impl Hy4fConfig {
    /// Parse `config.json` bytes.
    ///
    /// Hy4f's checkpoint is a vision-language model: the text model's config is its
    /// `text_config` object, read when present (else the top level, as in the fixtures).
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let top: Value = serde_json::from_slice(bytes)
            .map_err(|e| Error::new(format!("config: JSON is invalid: {e}")))?;
        if !top.is_object() {
            return Err(Error::new("config: top level is not an object"));
        }
        let root = match top.get("text_config") {
            Some(text) if text.is_object() => text.clone(),
            Some(_) => return Err(Error::new("config: 'text_config' is not an object")),
            None => top,
        };
        let indexer_types = require(&root, "indexer_types")?
            .as_array()
            .ok_or_else(|| Error::new("config: 'indexer_types' is not an array"))?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| Error::new("config: 'indexer_types' has a non-string entry"))
            })
            .collect::<Result<Vec<String>>>()?;
        if indexer_types.is_empty() {
            return Err(Error::new("config: 'indexer_types' is empty"));
        }
        Ok(Hy4fConfig {
            num_hidden_layers: as_u32(&root, "num_hidden_layers")?,
            num_nextn_predict_layers: as_u32(&root, "num_nextn_predict_layers")?,
            rope_theta: rope_theta(&root)?,
            rope_type: rope_type(&root),
            rope_interleave: root
                .get("rope_interleave")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            qk_rope_head_dim: as_u32(&root, "qk_rope_head_dim")?,
            qk_nope_head_dim: as_u32(&root, "qk_nope_head_dim")?,
            v_head_dim: as_u32(&root, "v_head_dim")?,
            kv_lora_rank: as_u32(&root, "kv_lora_rank")?,
            q_lora_rank: as_u32(&root, "q_lora_rank")?,
            // Absent from Hy4f's config.json: SGLang's Hy4f config class sets both interleave
            // flags to true and vLLM builds both rotaries with is_neox_style=False.
            // An explicit false is read and refused by the contract.
            indexer_rope_interleave: opt_bool(&root, "indexer_rope_interleave")?.unwrap_or(true),
            index_head_dim: as_u32(&root, "index_head_dim")?,
            index_n_heads: as_u32(&root, "index_n_heads")?,
            index_topk: as_u32(&root, "index_topk")?,
            indexer_types,
            mrope_section: match rope_param(&root, "mrope_section") {
                None => None,
                Some(v) => Some(
                    v.as_array()
                        .ok_or_else(|| Error::new("config: 'rope_parameters.mrope_section' is not an array"))?
                        .iter()
                        .map(|x| {
                            x.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| {
                                Error::new("config: 'rope_parameters.mrope_section' has a non-integer entry")
                            })
                        })
                        .collect::<Result<Vec<u32>>>()?,
                ),
            },
            mrope_interleaved: match rope_param(&root, "mrope_interleaved") {
                None => None,
                Some(v) => Some(v.as_bool().ok_or_else(|| {
                    Error::new("config: 'rope_parameters.mrope_interleaved' is not a bool")
                })?),
            },
            intermediate_size: opt_u32(&root, "intermediate_size")?,
            moe_intermediate_size: opt_u32(&root, "moe_intermediate_size")?,
            n_routed_experts: opt_u32(&root, "n_routed_experts")?,
            hidden_size: opt_u32(&root, "hidden_size")?,
            vocab_size: opt_u32(&root, "vocab_size")?,
            rms_norm_eps: opt_f64(&root, "rms_norm_eps")?,
            first_k_dense_replace: opt_u32(&root, "first_k_dense_replace")?,
            num_experts_per_tok: opt_u32(&root, "num_experts_per_tok")?,
            norm_topk_prob: opt_bool(&root, "norm_topk_prob")?,
            routed_scaling_factor: opt_f64(&root, "routed_scaling_factor")?,
            max_position_embeddings: opt_u32(&root, "max_position_embeddings")?,
            mlp_layer_types: opt_str_list(&root, "mlp_layer_types")?,
            num_attention_heads: opt_u32(&root, "num_attention_heads")?,
            gated_mla: opt_bool(&root, "gated_mla")?,
            gating_type: opt_str(&root, "gating_type")?,
            enable_ihc: opt_bool(&root, "enable_ihc")?,
            hc_mult: opt_u32(&root, "hc_mult")?,
            hc_eps: opt_f64(&root, "hc_eps")?,
            hc_magnitude: opt_f64(&root, "hc_magnitude")?,
            layer_types: opt_str_list(&root, "layer_types")?,
            swa_rope_theta: swa_rope_theta(&root),
            sliding_window: opt_u32(&root, "sliding_window")?,
            swa_num_attention_heads: opt_u32(&root, "swa_num_attention_heads")?,
            routed_expert_hidden_size: opt_u32(&root, "routed_expert_hidden_size")?,
            sandwich_norm: opt_bool(&root, "sandwich_norm")?,
            use_compressed_indexer: opt_bool(&root, "use_compressed_indexer")?,
        })
    }

    /// Whether this is Hy4f's configuration: its first routed layer is 1
    /// (`hy4f_contract::FIRST_DENSE`) or its routed scaling is Hy4f's 2.827.
    pub fn is_hy4(&self) -> bool {
        self.first_k_dense_replace == Some(u32::from(crate::hy4f_contract::FIRST_DENSE))
            || self.routed_scaling_factor.is_some_and(|s| {
                (s as f32).to_bits() == crate::hy4f_contract::ROUTED_SCALING.to_bits()
            })
    }

    /// Refuse a research path shaped after the source line (dense layers 0..3, routed layers
    /// 3..78, dense width 12288, scaling 2.5, positions <= 128, the MTP layer 78) for a Hy4f
    /// configuration, by name at its entry (such a
    /// path must be unreachable or refused, never just unused).
    pub fn refuse_source_shaped(&self, path: &str) -> Result<()> {
        if self.is_hy4() {
            return Err(Error::new(format!(
                "{path} is shaped after the source line (first routed layer 3); a Hy4f configuration never runs it"
            )));
        }
        Ok(())
    }

    /// Load `config.json` from disk.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .map_err(|e| Error::new(format!("config: read {}: {e}", path.display())))?;
        Self::from_json(&bytes)
    }

    /// Layers that own a Compressed Indexer (and therefore an IndexPool cache).
    ///
    /// In Hy4f, `layer_types` marks the 12 DSA layers (`"deepseek_sparse_attention"`);
    /// the remaining 30 `"sliding_attention"` layers have no indexer even though `indexer_types`
    /// holds `"full"` for every layer.
    pub fn full_layers(&self) -> Vec<u16> {
        if let Some(lt) = &self.layer_types {
            return lt
                .iter()
                .enumerate()
                .filter(|(_, kind)| kind.as_str() == "deepseek_sparse_attention")
                .filter_map(|(i, _)| u16::try_from(i).ok())
                .collect();
        }
        self.indexer_types
            .iter()
            .enumerate()
            .filter(|(_, kind)| kind.as_str() == "full")
            .filter_map(|(i, _)| u16::try_from(i).ok())
            .collect()
    }

    /// `indexer_types` length must match the main-layer count.
    pub fn check_shape(&self) -> Result<()> {
        if self.indexer_types.len() != self.num_hidden_layers as usize {
            return Err(Error::new(format!(
                "config: indexer_types has {} entries but num_hidden_layers is {}",
                self.indexer_types.len(),
                self.num_hidden_layers
            )));
        }
        Ok(())
    }

    /// The per-layer MLP branch, as `true` for the dense MLP.
    ///
    /// `mlp_layer_types` wins when the config carries it (the forward-graph inventory
    /// records it as authoritative), and `first_k_dense_replace` supplies the fallback.
    /// When both are present they must agree; a disagreement is an error naming the layer,
    /// because "which branch this layer runs" decides which weight names exist.
    pub fn dense_layers(&self) -> Result<Vec<bool>> {
        let layers = self.num_hidden_layers as usize;
        let from_count = match self.first_k_dense_replace {
            Some(n) => {
                if n as usize > layers {
                    return Err(Error::new(format!(
                        "config: first_k_dense_replace is {n} but there are only {layers} layers"
                    )));
                }
                Some((0..layers).map(|l| (l as u32) < n).collect::<Vec<bool>>())
            }
            None => None,
        };
        let from_table = match &self.mlp_layer_types {
            Some(types) => {
                if types.len() != layers {
                    return Err(Error::new(format!(
                        "config: mlp_layer_types has {} entries but num_hidden_layers is {layers}",
                        types.len()
                    )));
                }
                let mut v = Vec::with_capacity(layers);
                for (l, t) in types.iter().enumerate() {
                    match t.as_str() {
                        "dense" => v.push(true),
                        "sparse" => v.push(false),
                        other => {
                            return Err(Error::new(format!(
                                "config: mlp_layer_types[{l}] is {other:?}, expected \"dense\" or \"sparse\""
                            )))
                        }
                    }
                }
                Some(v)
            }
            None => None,
        };
        match (from_count, from_table) {
            (Some(a), Some(b)) => {
                if a != b {
                    let first = a.iter().zip(&b).position(|(x, y)| x != y).unwrap_or(0);
                    return Err(Error::new(format!(
                        "config: layer {first} is dense per first_k_dense_replace but sparse per mlp_layer_types"
                    )));
                }
                Ok(a)
            }
            (Some(v), None) | (None, Some(v)) => Ok(v),
            (None, None) => Err(Error::new(
                "config: neither first_k_dense_replace nor mlp_layer_types is present, so the \
                 dense/sparse layer schedule cannot be derived",
            )),
        }
    }

    /// The `rms_norm_eps` the layer-78 MTP norms must use, refused by name when the key
    /// is absent.
    ///
    /// The MTP head's three norms (`hnorm`, `enorm`, `shared_head.norm`) all read the
    /// official `1e-5`, and a config that omits the key must not be silently defaulted:
    /// the refusal names the key and the requirement, so a drifted config cannot change
    /// the draft math without saying so.
    pub fn rms_norm_eps_required(&self) -> Result<f32> {
        self.rms_norm_eps.map(|v| v as f32).ok_or_else(|| {
            Error::new(
                "config: rms_norm_eps is absent; the MTP norms must not default \
                 (layer 78 requires 1e-5)",
            )
        })
    }

    /// The config values the host decode forward needs, each refused by name when absent.
    pub fn forward_config(&self) -> Result<ForwardConfig> {
        fn need<T>(v: Option<T>, key: &str) -> Result<T> {
            v.ok_or_else(|| {
                Error::new(format!(
                    "config: '{key}' is required by the host decode forward (the official config \
                     carries it; a synthetic fixture must set it rather than rely on a default)"
                ))
            })
        }
        Ok(ForwardConfig {
            hidden_size: need(self.hidden_size, "hidden_size")?,
            vocab_size: need(self.vocab_size, "vocab_size")?,
            first_dense: need(self.first_k_dense_replace, "first_k_dense_replace")?,
            top_k: need(self.num_experts_per_tok, "num_experts_per_tok")?,
            norm_topk_prob: need(self.norm_topk_prob, "norm_topk_prob")?,
            routed_scaling: need(self.routed_scaling_factor, "routed_scaling_factor")? as f32,
            rms_norm_eps: need(self.rms_norm_eps, "rms_norm_eps")? as f32,
            max_position_embeddings: self.max_position_embeddings,
        })
    }

    /// The model contract (`crate::hy4f_contract`): every number of the official Hy4f config
    /// this engine is built on, each mismatch named with its expected and its actual value.
    /// (The name is the source line's: its W3 wave introduced this check.)
    ///
    /// A mismatch is an error rather than a warning: these numbers are baked into buffer
    /// sizes, slicing offsets and layer tables.
    pub fn check_w3_contract(&self) -> Result<()> {
        self.check_shape()?;
        crate::hy4f_contract::check(self)
    }
}
