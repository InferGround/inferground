//! What the GLM-5.3-Flash image path reads from the weights directory at construction,
//! and the checks that refuse a checkpoint this build does not serve.
//!
//! Only small metadata files are read: `config.json`, `processor_config.json`,
//! `model.safetensors.index.json`, and the JSON headers of the shards that hold
//! `model.visual.*` tensors.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

use crate::{
    IMAGE_END_TOKEN_ID, IMAGE_START_TOKEN_ID, IMAGE_TOKEN_ID, MAX_IMAGE_TOKENS, MERGE_SIZE,
    MIN_IMAGE_TOKENS, OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, PATCH_SIZE, PROCESSOR,
    TEMPORAL_PATCH_SIZE,
};

/// The preprocessor config file of the checkpoint.
pub const PROCESSOR_CONFIG: &str = "processor_config.json";
/// The tensor index of the checkpoint.
pub const INDEX: &str = "model.safetensors.index.json";

/// Checked GLM-5.3-Flash image preprocessing parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct Glm53fVisionParams {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub min_image_tokens: usize,
    pub max_image_tokens: usize,
    pub image_mean: [f64; 3],
    pub image_std: [f64; 3],
    pub rescale_factor: f64,
}

impl Default for Glm53fVisionParams {
    fn default() -> Self {
        Self {
            patch_size: PATCH_SIZE,
            temporal_patch_size: TEMPORAL_PATCH_SIZE,
            merge_size: MERGE_SIZE,
            min_image_tokens: MIN_IMAGE_TOKENS,
            max_image_tokens: MAX_IMAGE_TOKENS,
            image_mean: OPENAI_CLIP_MEAN,
            image_std: OPENAI_CLIP_STD,
            rescale_factor: 1.0 / 255.0,
        }
    }
}

/// Every tensor of the GLM-5.3-Flash 24-layer `Glm5NextVisionModel` tower:
/// 347 BF16 tensors (`model.visual.*`).
pub fn vit_tensors() -> Vec<(String, Vec<u64>)> {
    const H: u64 = 1024;
    const HEAD_DIM: u64 = 64;
    const INTER: u64 = 4096;
    const OUT_H: u64 = 4096;
    const PROJ_INTER: u64 = 10240;
    let mut t: Vec<(String, Vec<u64>)> = vec![
        (
            "model.visual.patch_embed.proj.weight".into(),
            vec![H, 3, TEMPORAL_PATCH_SIZE as u64, PATCH_SIZE as u64, PATCH_SIZE as u64],
        ),
        ("model.visual.patch_embed.proj.bias".into(), vec![H]),
    ];
    for n in 0..24 {
        let p = format!("model.visual.blocks.{n}");
        t.push((format!("{p}.norm1.weight"), vec![H]));
        t.push((format!("{p}.norm2.weight"), vec![H]));
        t.push((format!("{p}.attn.qkv.weight"), vec![3 * H, H]));
        t.push((format!("{p}.attn.qkv.bias"), vec![3 * H]));
        t.push((format!("{p}.attn.q_norm.weight"), vec![HEAD_DIM]));
        t.push((format!("{p}.attn.k_norm.weight"), vec![HEAD_DIM]));
        t.push((format!("{p}.attn.proj.weight"), vec![H, H]));
        t.push((format!("{p}.attn.proj.bias"), vec![H]));
        t.push((format!("{p}.mlp.gate_proj.weight"), vec![INTER, H]));
        t.push((format!("{p}.mlp.gate_proj.bias"), vec![INTER]));
        t.push((format!("{p}.mlp.up_proj.weight"), vec![INTER, H]));
        t.push((format!("{p}.mlp.up_proj.bias"), vec![INTER]));
        t.push((format!("{p}.mlp.down_proj.weight"), vec![H, INTER]));
        t.push((format!("{p}.mlp.down_proj.bias"), vec![H]));
    }
    t.push(("model.visual.post_layernorm.weight".into(), vec![H]));
    t.push((
        "model.visual.downsample.weight".into(),
        vec![OUT_H, H, MERGE_SIZE as u64, MERGE_SIZE as u64],
    ));
    t.push(("model.visual.downsample.bias".into(), vec![OUT_H]));
    t.push(("model.visual.merger.proj.weight".into(), vec![OUT_H, OUT_H]));
    t.push(("model.visual.merger.post_projection_norm.weight".into(), vec![OUT_H]));
    t.push(("model.visual.merger.post_projection_norm.bias".into(), vec![OUT_H]));
    t.push(("model.visual.merger.gate_proj.weight".into(), vec![PROJ_INTER, OUT_H]));
    t.push(("model.visual.merger.up_proj.weight".into(), vec![PROJ_INTER, OUT_H]));
    t.push(("model.visual.merger.down_proj.weight".into(), vec![OUT_H, PROJ_INTER]));
    t
}

fn read_json(dir: &Path, name: &str) -> Result<Value> {
    let path = dir.join(name);
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("the weights directory has no readable {name}"))?;
    serde_json::from_str(&text).with_context(|| format!("{name} is not valid JSON"))
}

fn uint(v: Option<&Value>, what: &str) -> Result<Option<usize>> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(x) => x
            .as_u64()
            .map(|x| Some(x as usize))
            .with_context(|| format!("{what} is not an unsigned integer")),
    }
}

fn triple(v: Option<&Value>, what: &str) -> Result<Option<[f64; 3]>> {
    let Some(v) = v.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let a = v
        .as_array()
        .filter(|a| a.len() == 3)
        .with_context(|| format!("{what} is not a list of 3 numbers"))?;
    let mut out = [0.0; 3];
    for (o, x) in out.iter_mut().zip(a) {
        *o = x
            .as_f64()
            .with_context(|| format!("{what} is not a list of 3 numbers"))?;
    }
    Ok(Some(out))
}

/// Read and validate `processor_config.json` and `config.json` `vision_config`
/// against the compiled GLM-5.3-Flash vision contract.
pub fn vision_params(dir: &Path, config: &Value) -> Result<Glm53fVisionParams> {
    let doc = read_json(dir, PROCESSOR_CONFIG)?;
    let ip = doc
        .get("image_processor")
        .filter(|v| v.is_object())
        .with_context(|| format!("{PROCESSOR_CONFIG}: image_processor missing"))?;
    let key = |k: &str| format!("{PROCESSOR_CONFIG}: image_processor.{k}");
    if let Some(t) = ip.get("image_processor_type").and_then(Value::as_str) {
        ensure!(
            t == PROCESSOR,
            "{} is {t}, this build implements {PROCESSOR}",
            key("image_processor_type")
        );
    }
    for flag in ["do_resize", "do_rescale", "do_normalize", "do_convert_rgb"] {
        match ip.get(flag) {
            None | Some(Value::Bool(true)) => {}
            Some(v) => bail!("{} is {v}; this build always does that step", key(flag)),
        }
    }
    let mut params = Glm53fVisionParams::default();
    if let Some(v) = uint(ip.get("patch_size"), &key("patch_size"))? {
        params.patch_size = v;
    }
    if let Some(v) = uint(ip.get("temporal_patch_size"), &key("temporal_patch_size"))? {
        params.temporal_patch_size = v;
    }
    if let Some(v) = uint(ip.get("merge_size"), &key("merge_size"))? {
        params.merge_size = v;
    }
    if let Some(v) = uint(ip.get("min_image_tokens"), &key("min_image_tokens"))? {
        params.min_image_tokens = v;
    }
    if let Some(v) = uint(ip.get("max_image_tokens"), &key("max_image_tokens"))? {
        params.max_image_tokens = v;
    }
    if let Some(v) = uint(ip.get("patch_expand_factor"), &key("patch_expand_factor"))? {
        ensure!(v == 1, "{} is {v}, expected 1", key("patch_expand_factor"));
    }
    if let Some(m) = triple(ip.get("image_mean"), &key("image_mean"))? {
        params.image_mean = m;
    }
    if let Some(s) = triple(ip.get("image_std"), &key("image_std"))? {
        params.image_std = s;
    }
    if let Some(v) = ip.get("rescale_factor").filter(|v| !v.is_null()) {
        params.rescale_factor = v
            .as_f64()
            .with_context(|| format!("{} is not a number", key("rescale_factor")))?;
    }

    let vision = config
        .get("vision_config")
        .filter(|v| v.is_object())
        .context("config.json: vision_config missing")?;

    // Check structural token IDs at root config (fall back to compiled defaults if absent).
    for (k, want) in [
        ("image_start_token_id", IMAGE_START_TOKEN_ID),
        ("image_end_token_id", IMAGE_END_TOKEN_ID),
        ("image_token_id", IMAGE_TOKEN_ID),
    ] {
        if let Some(got) = config.get(k) {
            ensure!(
                got.as_u64() == Some(u64::from(want)),
                "config.json: {k} is {got}, this build uses {want}"
            );
        }
    }

    for (field, actual, built) in [
        ("patch_size", params.patch_size, PATCH_SIZE),
        ("spatial_merge_size", params.merge_size, MERGE_SIZE),
        ("temporal_patch_size", params.temporal_patch_size, TEMPORAL_PATCH_SIZE),
    ] {
        let expected = vision
            .get(field)
            .with_context(|| format!("config.json: vision_config.{field} missing"))?
            .as_u64()
            .with_context(|| format!("config.json: vision_config.{field} is not an unsigned integer"))?;
        ensure!(
            expected as usize == actual,
            "{PROCESSOR_CONFIG}: image_processor {field} {actual} disagrees with config.json vision_config.{field} {expected}"
        );
        ensure!(
            actual == built,
            "config.json: vision_config.{field} is {actual}, this build is written for {built}"
        );
    }

    for (field, want) in [
        ("depth", 24u64),
        ("hidden_size", 1024),
        ("num_heads", 16),
        ("intermediate_size", 4096),
        ("out_hidden_size", 4096),
        ("projection_intermediate_size", 10240),
    ] {
        let got = vision
            .get(field)
            .and_then(Value::as_u64)
            .with_context(|| format!("config.json: vision_config.{field} missing"))?;
        ensure!(got == want, "config.json: vision_config.{field} is {got}, expected {want}");
    }

    ensure!(
        params.min_image_tokens > 0 && params.max_image_tokens >= params.min_image_tokens,
        "{} {} and {} {} must be positive and ordered",
        key("min_image_tokens"),
        params.min_image_tokens,
        key("max_image_tokens"),
        params.max_image_tokens
    );
    ensure!(
        params.image_std.iter().all(|&s| s > 0.0 && s.is_finite()),
        "{} {:?} must be positive",
        key("image_std"),
        params.image_std
    );
    ensure!(
        params.image_mean.iter().all(|m| m.is_finite()),
        "{} {:?} must be finite",
        key("image_mean"),
        params.image_mean
    );
    ensure!(
        params.rescale_factor > 0.0 && params.rescale_factor.is_finite(),
        "{} {} must be positive",
        key("rescale_factor"),
        params.rescale_factor
    );
    Ok(params)
}

fn safetensors_header(dir: &Path, shard: &str) -> Result<Value> {
    let mut f = std::fs::File::open(dir.join(shard))
        .with_context(|| format!("the weights directory has no readable {shard}"))?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)
        .with_context(|| format!("{shard}: no safetensors header"))?;
    let len = u64::from_le_bytes(len);
    ensure!(len <= 100 << 20, "{shard}: safetensors header of {len} bytes");
    let mut header = vec![0u8; len as usize];
    f.read_exact(&mut header)
        .with_context(|| format!("{shard}: safetensors header shorter than its length"))?;
    serde_json::from_slice(&header).with_context(|| format!("{shard}: safetensors header is not valid JSON"))
}

/// Verify every `model.visual.*` tensor exists in the index with BF16 dtype and expected shape.
pub fn check_vit_tensors(dir: &Path) -> Result<()> {
    let index = read_json(dir, INDEX)?;
    let map = index
        .get("weight_map")
        .and_then(Value::as_object)
        .with_context(|| format!("{INDEX}: weight_map missing"))?;
    let want = vit_tensors();
    let names: std::collections::BTreeSet<&str> = want.iter().map(|(n, _)| n.as_str()).collect();
    let mut by_shard: BTreeMap<&str, Vec<&(String, Vec<u64>)>> = BTreeMap::new();
    for t in &want {
        let shard = map
            .get(&t.0)
            .and_then(Value::as_str)
            .with_context(|| format!("{INDEX}: vision tower tensor {} missing", t.0))?;
        by_shard.entry(shard).or_default().push(t);
    }
    if let Some(extra) = map
        .keys()
        .find(|k| k.starts_with("model.visual.") && !names.contains(k.as_str()))
    {
        bail!("{INDEX}: vision tower tensor {extra} is not one this build loads");
    }
    for (shard, tensors) in by_shard {
        let header = safetensors_header(dir, shard)?;
        for (name, shape) in tensors {
            let entry = header
                .get(name)
                .with_context(|| format!("{shard}: header has no {name} (the index names this shard)"))?;
            let dtype = entry.get("dtype").and_then(Value::as_str).unwrap_or("?");
            ensure!(dtype == "BF16", "{shard}: {name} is {dtype}, expected BF16");
            let got: Option<Vec<u64>> = entry
                .get("shape")
                .and_then(Value::as_array)
                .and_then(|a| a.iter().map(Value::as_u64).collect());
            ensure!(
                got.as_ref() == Some(shape),
                "{shard}: {name} has shape {:?}, expected {shape:?}",
                got.unwrap_or_default()
            );
        }
    }
    Ok(())
}
