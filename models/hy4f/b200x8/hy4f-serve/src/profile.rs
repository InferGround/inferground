//! Checkpoint metadata check for `hy4f-serve`: delegates to `hy4f_kernels::contract`.
//!
//! Only small metadata files (`config.json`, `generation_config.json`, `tokenizer.json`) are
//! read; no safetensors shard is opened here.

use anyhow::{bail, Result};
pub use hy4f_kernels::contract::{
    Hy4fGeometry, ARCHITECTURE, FRONTEND_PARSER, MAX_POSITIONS, PARSER_FAMILY,
};
use hy4f_kernels::contract::{check_geometry as check_geometry_raw, parse_geometry};
use serde_json::Value;

/// Re-export key profile identifiers for `lib.rs`.
pub const EXPECTED_ARCH: &str = ARCHITECTURE;
/// Shared frontend parser name (`"hunyuan"`).
pub const TOOL_AND_REASONING_PARSER: &str = FRONTEND_PARSER;
/// Official recipe parser family (`"hy_v4"`).
pub const OFFICIAL_PARSER_FAMILY: &str = PARSER_FAMILY;
/// Native maximum context length (1M tokens).
pub const NATIVE_MAX_MODEL_LEN: u32 = MAX_POSITIONS;

/// Read `Hy4fGeometry` from `config.json`.
pub fn read_geometry(config: &Value) -> Result<Hy4fGeometry> {
    parse_geometry(config).map_err(|msg| anyhow::anyhow!("{msg}"))
}

/// Check `Hy4fGeometry` against the Hy4f build contract.
pub fn check_geometry(geom: &Hy4fGeometry) -> Result<()> {
    check_geometry_raw(geom).map_err(|msg| anyhow::anyhow!("{msg}"))
}

/// Parse and verify `config.json` against the Hy4f build contract.
pub fn validate_checkpoint_config(config: &Value) -> Result<Hy4fGeometry> {
    let geom = read_geometry(config)?;
    if let Err(msg) = check_geometry_raw(&geom) {
        bail!("{msg}");
    }
    Ok(geom)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    fn fixture_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/profile-min")
    }

    fn read_config(dir: &Path) -> Value {
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap()
    }

    #[test]
    fn fixture_matches_hy4f_contract() {
        let cfg = read_config(&fixture_dir());
        let g = validate_checkpoint_config(&cfg).unwrap();
        assert_eq!(g.hidden_size, 3072);
        assert_eq!(g.num_layers, 42);
        assert_eq!(g.dsa_layers.len(), 12);
        assert_eq!(g.routed_experts, 512);
        assert_eq!(g.experts_per_token, 16);
        assert_eq!(g.routed_expert_hidden_size, 1536);
        assert_eq!(g.engram_layer_ids, vec![2, 12, 22, 32]);
        assert!(g.dfly_attn_causal);
    }

    #[test]
    fn mismatched_fields_are_named_individually() {
        let mut cfg = read_config(&fixture_dir());
        cfg["text_config"]["num_attention_heads"] = 64.into();
        cfg["text_config"]["sandwich_norm"] = false.into();
        cfg["dfly_attn_causal"] = false.into();
        let err = validate_checkpoint_config(&cfg).unwrap_err().to_string();
        assert!(err.contains("num_attention_heads = 64 (this build: 32)"), "{err}");
        assert!(err.contains("sandwich_norm = false (this build: true)"), "{err}");
        assert!(err.contains("dfly_attn_causal = false (this build: true)"), "{err}");
        assert!(!err.contains("kv_lora_rank"), "{err}");
    }

    #[test]
    fn missing_fields_and_bad_block_size_are_refused() {
        let mut cfg = read_config(&fixture_dir());
        cfg["text_config"].as_object_mut().unwrap().remove("routed_expert_hidden_size");
        assert!(validate_checkpoint_config(&cfg).unwrap_err().to_string().contains("routed_expert_hidden_size"));

        let mut cfg = read_config(&fixture_dir());
        cfg["text_config"]["quantization_config"]["weight_block_size"] = serde_json::json!([128, 64]);
        let err = validate_checkpoint_config(&cfg).unwrap_err().to_string();
        assert!(err.contains("weight_block_size = [128, 64]"), "{err}");
    }

    #[test]
    fn official_checkpoint_matches_when_present() {
        let Some(dir) = std::env::var_os("HY4F_WEIGHTS_DIR") else {
            eprintln!("HY4F_WEIGHTS_DIR unset: official checkpoint check skipped");
            return;
        };
        let cfg = read_config(Path::new(&dir));
        validate_checkpoint_config(&cfg).unwrap();
    }
}
