//! Helpers that read the HF standard files of a weights directory into a
//! [`ModelProfile`]. Backends call [`hf_profile`] from their `profile()` and
//! fill in the compile-time parts.

use std::path::Path;

use anyhow::{bail, Result};

use crate::prepare::WeightsInfo;
use crate::types::{ConfigTable, ModelProfile, SamplingDefaults, TokenizerFiles};

/// Compile-time part of a profile, supplied by the backend.
#[derive(Debug, Clone)]
pub struct StaticProfile {
    /// Default served model name.
    pub served_name: &'static str,
    /// Accepted `config.json` `architectures[0]` values.
    pub architectures: &'static [&'static str],
    /// Tool-call parser family.
    pub tool_parser: Option<&'static str>,
    /// Reasoning parser family.
    pub reasoning_parser: Option<&'static str>,
    /// Upper bound of the context length supported by this build; the
    /// effective value is the minimum with `max_position_embeddings`.
    pub max_model_len: u32,
    /// Model x hardware default scheduler configuration.
    pub sched_defaults: ConfigTable,
    /// Default `--max-queued-requests`.
    pub default_max_queued_requests: u32,
    /// Non-zero when the model has a host-memory KV tier; the size is not
    /// taken from here (the tier is off unless `--kv-host-cache-size` or the
    /// model's built-in default config asks for a size or `auto`).
    pub default_kv_host_cache_bytes: u64,
}

/// Build a profile from the weights directory plus the static part.
///
/// * tokenizer files: `tokenizer.json` (required), `tokenizer_config.json`,
///   `chat_template.jinja`;
/// * EOS set: union of `eos_token_id` in `generation_config.json` and
///   `config.json` (scalar or list);
/// * sampling defaults: `generation_config.json`;
/// * context: `min(static max_model_len, max_position_embeddings)`.
pub fn hf_profile(weights: &WeightsInfo, st: &StaticProfile) -> Result<ModelProfile> {
    let arch = weights.architecture().unwrap_or("<none>");
    if !st.architectures.is_empty() && !st.architectures.contains(&arch) {
        bail!(
            "{}: config.json architecture is {arch}, this binary was built for {}",
            weights.path.display(),
            st.architectures.join(" or ")
        );
    }
    let dir = weights.path.as_path();
    let tokenizer = tokenizer_files(dir)?;

    let mut eos = Vec::new();
    collect_ids(weights.config.get("eos_token_id"), &mut eos);
    if let Some(g) = &weights.generation_config {
        collect_ids(g.get("eos_token_id"), &mut eos);
    }
    eos.sort_unstable();
    eos.dedup();

    let g = weights.generation_config.as_ref();
    let f = |k: &str| g.and_then(|g| g.get(k)).and_then(|v| v.as_f64()).map(|v| v as f32);
    let default_sampling = SamplingDefaults {
        temperature: f("temperature"),
        top_p: f("top_p"),
        top_k: g.and_then(|g| g.get("top_k")).and_then(|v| v.as_i64()).map(|v| v as i32),
        min_p: f("min_p"),
        repetition_penalty: f("repetition_penalty"),
    };

    let max_pos = weights
        .config
        .get("max_position_embeddings")
        .and_then(|v| v.as_u64())
        .map(|v| v.min(u32::MAX as u64) as u32)
        .unwrap_or(st.max_model_len);

    Ok(ModelProfile {
        served_name: st.served_name.to_string(),
        tokenizer,
        eos_token_ids: eos,
        default_sampling,
        tool_parser: st.tool_parser.map(str::to_string),
        reasoning_parser: st.reasoning_parser.map(str::to_string),
        vision: None,
        max_model_len: st.max_model_len.min(max_pos),
        sched_defaults: st.sched_defaults.clone(),
        default_max_queued_requests: st.default_max_queued_requests,
        default_kv_host_cache_bytes: st.default_kv_host_cache_bytes,
    })
}

/// Locate the tokenizer files of an HF directory.
pub fn tokenizer_files(dir: &Path) -> Result<TokenizerFiles> {
    let tj = dir.join("tokenizer.json");
    if !tj.exists() {
        bail!("{}: tokenizer.json not found", dir.display());
    }
    let tc = dir.join("tokenizer_config.json");
    let ct = dir.join("chat_template.jinja");
    Ok(TokenizerFiles {
        tokenizer_json: tj,
        tokenizer_config: tc.exists().then_some(tc),
        chat_template: ct.exists().then_some(ct),
    })
}

fn collect_ids(v: Option<&serde_json::Value>, out: &mut Vec<u32>) {
    match v {
        Some(serde_json::Value::Number(n)) => {
            if let Some(x) = n.as_u64() {
                out.push(x as u32);
            }
        }
        Some(serde_json::Value::Array(a)) => {
            for x in a {
                collect_ids(Some(x), out);
            }
        }
        _ => {}
    }
}
