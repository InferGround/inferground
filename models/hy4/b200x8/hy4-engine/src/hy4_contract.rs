//! The Hy4 model contract: the numbers of the official checkpoint (Hy4-FP8, `config.json` of
//! revision d063b585, its `text_config`) that buffers, layer tables and admission checks of this
//! engine are built on.
//!
//! P3 step 1 copied the engine from the sparse-MLA line together with that line's numbers. They
//! are replaced by the constants below, in one place, and the checkpoint's config is checked
//! against every one of them before anything else starts ([`check_config_bytes`]): a mismatch
//! refuses the start and names each differing item with its expected and its actual value. The
//! config file's sha256 is checked after the items, so a difference this contract does not list
//! still refuses, and a listed one is reported by name first.
//!
//! The iHC and output-gate items (`enable_ihc`, `hc_mult`, `hc_eps`, `hc_magnitude`, `gated_mla`,
//! `gating_type`, `num_attention_heads`) are checked here before the forward reads them (iHC
//! stage A); the iHC weights are read by `crate::ihc_weights`.
//!
//! Not yet adapted, on purpose: the dense MLP width (the dense path still has the source line's
//! shapes and refuses Hy4's 18432-wide dense layer by name until the gate/up split lands) and the
//! router launcher's own scale check (with the P2 router group, rebuilt and qualified together).

use crate::config::Hy4Config;
use crate::{Error, Result};

/// sha256 of the official `config.json` (revision d063b585); the same pin as
/// the RoPE cache's materialization uses.
pub const CONFIG_SHA: &str = "2ae591dd0bc9a9a053d4655743ff8f587e5fa7c5af53f6b93df1661ae0c8d423";
/// Main (trunk) layers.
pub const LAYERS: u32 = 78;
/// Hy4 has no next-token-prediction layer (its speculation is a separate draft model).
pub const NEXTN_LAYERS: u32 = 0;
pub const HIDDEN: usize = 6144;
/// Vocabulary rows of the embedding and the LM head.
pub const VOCAB: usize = 120_832;
pub const ROPE_THETA: f64 = 1.0e7;
/// Rotary dims of the main attention and the indexer.
pub const ROPE_DIM: u32 = 64;
/// The interleaved mRoPE sections (frequency pairs per axis). A text prompt has the same
/// position on all three axes, so the rotation equals the 1-D one over `ROPE_DIM / 2` pairs.
pub const MROPE_SECTION: [u32; 3] = [12, 10, 10];
pub const QK_NOPE_DIM: u32 = 192;
pub const V_HEAD_DIM: u32 = 256;
pub const KV_LORA_RANK: u32 = 512;
pub const Q_LORA_RANK: u32 = 2048;
pub const INDEX_HEAD_DIM: u32 = 128;
pub const INDEX_HEADS: u32 = 32;
pub const INDEX_TOPK: u32 = 2048;
/// The layers whose indexer is `"full"` (they own an indexer K cache); the others reuse the
/// top-k of the previous full layer.
pub const FULL_LAYERS: [u16; 21] = [
    0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 73, 77,
];
/// Layers below this use the dense MLP; from this layer on, the MoE.
pub const FIRST_DENSE: u16 = 1;
/// The one layer whose `self_attn.*` the checkpoint keeps unquantized (the config's
/// quantization ignore list, pinned with the config's sha256): its `o_proj` and
/// `linear_gate` are BF16 and cast to FP8 at load; on every other layer they are FP8.
pub const UNQUANTIZED_ATTENTION_LAYER: u16 = 0;
pub const DENSE_INTERMEDIATE: u32 = 18432;
pub const MOE_INTERMEDIATE: u32 = 2048;
pub const ROUTED_EXPERTS: u32 = 256;
pub const TOP_K: u32 = 8;
pub const NORM_TOPK_PROB: bool = true;
/// `routed_scaling_factor`; the f32 the router applies (the config's 2.827 rounds to it).
pub const ROUTED_SCALING: f32 = 2.827;
/// The trunk RMSNorm eps; the iHC pre and head use it too (`rsqrt(mean(x^2) + eps)` over the
/// flattened `HC_DIM`-wide residual).
pub const RMS_NORM_EPS: f64 = 1e-5;
pub const MAX_POSITIONS: u32 = 1_048_576;
/// Query heads of the main attention (`num_attention_heads`; the packed decoder's 64).
pub const ATTENTION_HEADS: u32 = 64;
/// `gated_mla`: every attention layer's output passes the output gate before `o_proj`:
/// `gate = self_attn.linear_gate(h)` (h is the `input_layernorm` output, the input of q_a), then
/// `BF16(attn * sigmoid(gate))`.
pub const GATED_MLA: bool = true;
/// `gating_type`: one gate value per attention output column; column j gates column j of the
/// head-major attention output (head `j / V_HEAD_DIM`).
pub const GATING_TYPE: &str = "elementwise";
/// The output gate's width (`linear_gate` rows): one value per attention output column.
pub const OUTPUT_GATE_WIDTH: usize = ATTENTION_HEADS as usize * V_HEAD_DIM as usize;
/// `enable_ihc`: the residual is `HC_MULT` streams wide (iHC), with a pre before and a post after
/// each sublayer and the hc_head before the final norm.
pub const ENABLE_IHC: bool = true;
/// `hc_mult`: residual streams of the iHC.
pub const HC_MULT: u32 = 4;
/// `hc_eps`: added to every iHC gate (pre, post, head) after its sigmoid.
pub const HC_EPS: f64 = 1e-6;
/// `hc_magnitude`: the post gates' scale, `post = HC_MAGNITUDE * sigmoid(..) + HC_EPS`.
pub const HC_MAGNITUDE: f64 = 2.0;
/// The flattened iHC residual (`HC_MULT` streams of `HIDDEN`): the row length of every hc_fn.
pub const HC_DIM: usize = HC_MULT as usize * HIDDEN;

fn sha256_hex(bytes: &[u8]) -> String {
    crate::mtp_head::sha256_hex(bytes)
}

/// Every item of the contract that `config` does not meet, as `"item expected X, got Y"`.
pub fn mismatches(config: &Hy4Config) -> Vec<String> {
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
    item("rope_parameters.mrope_section", format!("{MROPE_SECTION:?}"), opt(config.mrope_section.as_ref().map(|v| format!("{v:?}"))));
    item("rope_parameters.mrope_interleaved", "true".into(), opt(config.mrope_interleaved.map(|v| v.to_string())));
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
    item("indexer_types (full layers)", format!("{:?}", FULL_LAYERS.to_vec()), format!("{:?}", config.full_layers()));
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
    item("num_attention_heads", ATTENTION_HEADS.to_string(), opt(config.num_attention_heads.map(|v| v.to_string())));
    item("gated_mla", GATED_MLA.to_string(), opt(config.gated_mla.map(|v| v.to_string())));
    item("gating_type", format!("{GATING_TYPE:?}"), opt(config.gating_type.as_ref().map(|v| format!("{v:?}"))));
    item("enable_ihc", ENABLE_IHC.to_string(), opt(config.enable_ihc.map(|v| v.to_string())));
    item("hc_mult", HC_MULT.to_string(), opt(config.hc_mult.map(|v| v.to_string())));
    item("hc_eps", format!("{HC_EPS:e}"), opt(config.hc_eps.map(|v| format!("{v:e}"))));
    item("hc_magnitude", format!("{HC_MAGNITUDE:?}"), opt(config.hc_magnitude.map(|v| format!("{v:?}"))));
    out
}

/// The config refused by name when it differs from the contract (every differing item, with
/// its expected and its actual value).
pub fn check(config: &Hy4Config) -> Result<()> {
    let bad = mismatches(config);
    if bad.is_empty() {
        return Ok(());
    }
    Err(Error::new(format!(
        "config: the checkpoint does not match the Hy4 model contract ({} item(s)): {}",
        bad.len(),
        bad.join("; ")
    )))
}

/// The start-up check of the checkpoint's `config.json` bytes: parse, the table shapes and the
/// contract items, then the file's sha256 (a difference outside the listed items).
pub fn check_config_bytes(raw: &[u8]) -> Result<Hy4Config> {
    let config = Hy4Config::from_json(raw)?;
    config.check_w3_contract()?;
    let sha = sha256_hex(raw);
    if sha != CONFIG_SHA {
        return Err(Error::new(format!(
            "config: config.json sha256 expected {CONFIG_SHA} (official Hy4-FP8, revision d063b585), \
             got {sha}: the listed items match, so a field outside them differs"
        )));
    }
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The text-model fields of the official config (revision d063b585) this contract reads;
    /// a subset, so its bytes do not carry the official sha256.
    const FIXTURE: &str = include_str!("../tests/fixtures/hy4_text_config.json");

    fn fixture() -> serde_json::Value {
        serde_json::from_str(FIXTURE).unwrap()
    }

    fn parse(v: &serde_json::Value) -> Hy4Config {
        Hy4Config::from_json(&serde_json::to_vec(v).unwrap()).unwrap()
    }

    #[test]
    fn the_official_fields_meet_the_contract() {
        let config = parse(&fixture());
        assert_eq!(mismatches(&config), Vec::<String>::new());
        assert_eq!(config.full_layers(), FULL_LAYERS.to_vec());
        assert_eq!(MROPE_SECTION.iter().sum::<u32>() * 2, ROPE_DIM);
    }

    #[test]
    fn the_config_is_read_from_text_config_when_it_is_nested() {
        let nested = serde_json::json!({"architectures": ["HYV4VLForConditionalGeneration"], "text_config": fixture()});
        assert_eq!(mismatches(&parse(&nested)), Vec::<String>::new());
    }

    #[test]
    fn each_mismatch_names_the_item_the_expected_and_the_actual_value() {
        let mut v = fixture();
        v["rope_parameters"]["rope_theta"] = serde_json::json!(8000000);
        v["vocab_size"] = serde_json::json!(154880);
        v["routed_scaling_factor"] = serde_json::json!(2.5);
        v["first_k_dense_replace"] = serde_json::json!(3);
        let mut types = v["mlp_layer_types"].as_array().unwrap().clone();
        types[1] = "dense".into();
        types[2] = "dense".into();
        v["mlp_layer_types"] = serde_json::Value::Array(types);
        let mut idx = v["indexer_types"].as_array().unwrap().clone();
        idx[2] = "full".into();
        idx[5] = "shared".into();
        v["indexer_types"] = serde_json::Value::Array(idx);
        let err = check(&parse(&v)).unwrap_err().to_string();
        for want in [
            "rope_parameters.rope_theta expected 10000000, got 8000000",
            "vocab_size expected 120832, got 154880",
            "routed_scaling_factor (as the router's f32) expected 2.827, got 2.5",
            "first_k_dense_replace expected 1, got 3",
            "dense layers (mlp_layer_types) expected [0], got [0, 1, 2]",
            "indexer_types (full layers) expected [0, 1, 5,",
            "got [0, 1, 2, 9,",
        ] {
            assert!(err.contains(want), "{want:?} not in {err}");
        }
    }

    #[test]
    fn absent_items_are_reported_as_absent() {
        let mut v = fixture();
        v.as_object_mut().unwrap().remove("vocab_size");
        v["rope_parameters"].as_object_mut().unwrap().remove("mrope_section");
        let err = check(&parse(&v)).unwrap_err().to_string();
        assert!(err.contains("vocab_size expected 120832, got absent"), "{err}");
        assert!(err.contains("rope_parameters.mrope_section expected [12, 10, 10], got absent"), "{err}");
    }

    /// The items the iHC and the output gate rely on, with the official config's values.
    fn ihc_and_gate_items() -> [(&'static str, serde_json::Value); 9] {
        use serde_json::json;
        [
            ("enable_ihc", json!(true)),
            ("hc_mult", json!(4)),
            ("hc_eps", json!(1e-6)),
            ("hc_magnitude", json!(2.0)),
            ("rms_norm_eps", json!(1e-5)),
            ("gated_mla", json!(true)),
            ("gating_type", json!("elementwise")),
            ("num_attention_heads", json!(64)),
            ("v_head_dim", json!(256)),
        ]
    }

    #[test]
    fn the_ihc_and_output_gate_items_hold_the_official_values() {
        let v = fixture();
        for (key, want) in ihc_and_gate_items() {
            assert_eq!(v[key], want, "{key}");
        }
        let config = parse(&v);
        assert_eq!(config.enable_ihc, Some(ENABLE_IHC));
        assert_eq!(config.hc_mult, Some(HC_MULT));
        assert_eq!(config.hc_eps.map(f64::to_bits), Some(HC_EPS.to_bits()));
        assert_eq!(config.hc_magnitude.map(f64::to_bits), Some(HC_MAGNITUDE.to_bits()));
        assert_eq!(config.gated_mla, Some(GATED_MLA));
        assert_eq!(config.gating_type.as_deref(), Some(GATING_TYPE));
        assert_eq!(config.num_attention_heads, Some(ATTENTION_HEADS));
        assert_eq!(OUTPUT_GATE_WIDTH, 16384, "linear_gate maps 6144 to 64 heads x 256");
        assert_eq!(HC_DIM, 24576, "4 streams of 6144");
        assert_eq!(crate::r5_native_mla::HEADS, ATTENTION_HEADS as usize, "the packed decoder's heads");
    }

    #[test]
    fn a_missing_ihc_or_output_gate_item_is_refused_by_name() {
        for (key, want) in ihc_and_gate_items() {
            let mut v = fixture();
            v.as_object_mut().unwrap().remove(key);
            let message = match Hy4Config::from_json(&serde_json::to_vec(&v).unwrap()) {
                Ok(config) => check(&config).unwrap_err().to_string(),
                Err(e) => e.to_string(),
            };
            let shown = match key {
                // The parser itself requires v_head_dim.
                "v_head_dim" => "required key 'v_head_dim' is missing".to_string(),
                "hc_eps" | "rms_norm_eps" => format!("{key} expected {:e}, got absent", want.as_f64().unwrap()),
                "hc_magnitude" => format!("{key} expected {:?}, got absent", want.as_f64().unwrap()),
                _ => format!("{key} expected {want}, got absent"),
            };
            assert!(message.contains(&shown), "{key}: {shown:?} not in {message}");
        }
    }

    #[test]
    fn a_different_ihc_or_output_gate_value_is_refused_by_name() {
        use serde_json::json;
        for (key, other, shown) in [
            ("enable_ihc", json!(false), "enable_ihc expected true, got false"),
            ("hc_mult", json!(2), "hc_mult expected 4, got 2"),
            ("hc_eps", json!(1e-5), "hc_eps expected 1e-6, got 1e-5"),
            ("hc_magnitude", json!(1.0), "hc_magnitude expected 2.0, got 1.0"),
            ("rms_norm_eps", json!(1e-6), "rms_norm_eps expected 1e-5, got 1e-6"),
            ("gated_mla", json!(false), "gated_mla expected true, got false"),
            ("gating_type", json!("headwise"), "gating_type expected \"elementwise\", got \"headwise\""),
            ("num_attention_heads", json!(128), "num_attention_heads expected 64, got 128"),
            ("v_head_dim", json!(128), "v_head_dim expected 256, got 128"),
        ] {
            let mut v = fixture();
            v[key] = other;
            // Exactly the changed item, by name, with both values.
            assert_eq!(mismatches(&parse(&v)), vec![shown.to_string()], "{key}");
            let message = check(&parse(&v)).unwrap_err().to_string();
            assert!(message.contains("does not match the Hy4 model contract (1 item(s))"), "{message}");
        }
        // An integral magnitude is the same number.
        let mut v = fixture();
        v["hc_magnitude"] = json!(2);
        assert_eq!(mismatches(&parse(&v)), Vec::<String>::new());
        // A present key of another JSON type is refused by the parser, by name.
        for (key, bad) in [
            ("enable_ihc", json!("true")),
            ("gated_mla", json!(1)),
            ("gating_type", json!(1)),
            ("hc_mult", json!(4.5)),
            ("hc_eps", json!("1e-6")),
            ("hc_magnitude", json!(null)),
            ("num_attention_heads", json!(-64)),
        ] {
            let mut v = fixture();
            v[key] = bad;
            let message = Hy4Config::from_json(&serde_json::to_vec(&v).unwrap()).unwrap_err().to_string();
            assert!(message.contains(&format!("'{key}' is not")), "{key}: {message}");
        }
    }

    #[test]
    fn interleave_flags_default_to_true_and_an_explicit_false_is_refused() {
        let mut v = fixture();
        assert!(v.get("indexer_rope_interleave").is_none() && v.get("rope_interleave").is_none());
        v["indexer_rope_interleave"] = serde_json::json!(false);
        let err = check(&parse(&v)).unwrap_err().to_string();
        assert!(err.contains("indexer_rope_interleave expected true, got false"), "{err}");
    }

    #[test]
    fn the_sha_is_checked_after_the_items() {
        // The fixture meets every item but is not the official file.
        let err = check_config_bytes(FIXTURE.as_bytes()).unwrap_err().to_string();
        assert!(err.contains(&format!("sha256 expected {CONFIG_SHA}")), "{err}");
        // A listed mismatch is reported by name before the sha.
        let mut v = fixture();
        v["vocab_size"] = serde_json::json!(154880);
        let err = check_config_bytes(&serde_json::to_vec(&v).unwrap()).unwrap_err().to_string();
        assert!(err.contains("vocab_size expected 120832, got 154880") && !err.contains("sha256"), "{err}");
    }

    #[test]
    fn the_kernels_crates_copies_agree_with_the_contract() {
        // The kernels crate is a leaf (no dependency on this crate), so it keeps its own copies.
        assert_eq!(hy4_kernels::ROPE_THETA, ROPE_THETA);
        assert_eq!(hy4_kernels::ROPE_DIM, ROPE_DIM);
        assert_eq!(hy4_kernels::moe::ROUTED_SCALING.to_bits(), ROUTED_SCALING.to_bits());
        assert_eq!(hy4_kernels::moe::FIRST_DENSE_REPLACE, u32::from(FIRST_DENSE));
        assert_eq!(hy4_kernels::moe::NUM_EXPERTS, ROUTED_EXPERTS);
        assert_eq!(hy4_kernels::moe::TOP_K, TOP_K);
        assert_eq!(hy4_kernels::moe::MOE_INTERMEDIATE, MOE_INTERMEDIATE);
    }

    #[test]
    fn the_scaling_constant_is_the_configs_value_rounded_to_f32() {
        assert_eq!((2.827f64 as f32).to_bits(), ROUTED_SCALING.to_bits());
    }

    #[test]
    fn the_official_config_meets_the_contract_and_its_sha_when_available() {
        let Some(dir) = std::env::var_os("HY4_WEIGHTS_DIR") else {
            eprintln!("HY4_WEIGHTS_DIR unset: the official config check is skipped");
            return;
        };
        let raw = std::fs::read(std::path::Path::new(&dir).join("config.json")).unwrap();
        check_config_bytes(&raw).unwrap();
    }
}
