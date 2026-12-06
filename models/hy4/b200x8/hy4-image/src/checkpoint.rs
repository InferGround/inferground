//! What the image path reads from the weights directory at construction, and the checks
//! that refuse a checkpoint this build does not serve.
//!
//! Only small files are read: `config.json` (already parsed by the caller),
//! `processor_config.json`, `model.safetensors.index.json` and the JSON headers of the
//! shards that hold the vision tower (never tensor data). Every refusal names the file and
//! the value: the service does not start on a refusal (`Some(Err(..))`, never `None`).

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

use crate::vllm_processor::{HyV4VisionParams, ImageProcessorConfig};
use crate::{IMAGE_END_TOKEN_ID, IMAGE_NEWLINE_TOKEN_ID, IMAGE_START_TOKEN_ID, IMAGE_TOKEN_ID, MERGE_SIZE, PATCH_SIZE};

/// The preprocessor config file of the checkpoint.
pub const PROCESSOR_CONFIG: &str = "processor_config.json";
/// The tensor index of the checkpoint.
pub const INDEX: &str = "model.safetensors.index.json";
/// The one `vision_config.projector_type` this build implements.
pub const PROJECTOR_TYPE: &str = "rmsnorm_mlp_adapter";

/// Every tensor of the vision tower: name, dtype and shape (Hy4-FP8, revision d063b585:
/// 649 BF16 tensors).
pub fn vit_tensors() -> Vec<(String, Vec<u64>)> {
    const W: u64 = 1536;
    const MLP: u64 = 6144;
    const OUT: u64 = 6144;
    let mut t: Vec<(String, Vec<u64>)> = vec![
        ("vit.embeddings.patch_embedding.weight".into(), vec![W, 3, PATCH_SIZE as u64, PATCH_SIZE as u64]),
        ("vit.embeddings.patch_embedding.bias".into(), vec![W]),
        ("vit.embeddings.position_embedding.weight".into(), vec![128 * 128 + 1, W]),
    ];
    for n in 0..40 {
        let p = format!("vit.layers.{n}");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            t.push((format!("{p}.{norm}.weight"), vec![W]));
            t.push((format!("{p}.{norm}.bias"), vec![W]));
        }
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            t.push((format!("{p}.self_attn.{proj}.weight"), vec![W, W]));
            t.push((format!("{p}.self_attn.{proj}.bias"), vec![W]));
        }
        t.push((format!("{p}.mlp.dense_h_to_4h.weight"), vec![MLP, W]));
        t.push((format!("{p}.mlp.dense_h_to_4h.bias"), vec![MLP]));
        t.push((format!("{p}.mlp.dense_4h_to_h.weight"), vec![W, MLP]));
        t.push((format!("{p}.mlp.dense_4h_to_h.bias"), vec![W]));
    }
    let merged = W * (MERGE_SIZE * MERGE_SIZE) as u64;
    t.push(("vit.perceive.norm.weight".into(), vec![W]));
    t.push(("vit.perceive.proj.0.weight".into(), vec![merged, W, MERGE_SIZE as u64, MERGE_SIZE as u64]));
    t.push(("vit.perceive.proj.0.bias".into(), vec![merged]));
    t.push(("vit.perceive.proj.2.weight".into(), vec![OUT, merged, 1, 1]));
    t.push(("vit.perceive.proj.2.bias".into(), vec![OUT]));
    t.push(("vit.perceive.image_newline".into(), vec![OUT]));
    t
}

fn read_json(dir: &Path, name: &str) -> Result<Value> {
    let path = dir.join(name);
    let text = std::fs::read_to_string(&path).with_context(|| format!("the weights directory has no readable {name}"))?;
    serde_json::from_str(&text).with_context(|| format!("{name} is not valid JSON"))
}

fn uint(v: Option<&Value>, what: &str) -> Result<Option<usize>> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(x) => x.as_u64().map(|x| Some(x as usize)).with_context(|| format!("{what} is not an unsigned integer")),
    }
}

fn triple(v: Option<&Value>, what: &str) -> Result<Option<[f64; 3]>> {
    let Some(v) = v.filter(|v| !v.is_null()) else { return Ok(None) };
    let a = v.as_array().filter(|a| a.len() == 3).with_context(|| format!("{what} is not a list of 3 numbers"))?;
    let mut out = [0.0; 3];
    for (o, x) in out.iter_mut().zip(a) {
        *o = x.as_f64().with_context(|| format!("{what} is not a list of 3 numbers"))?;
    }
    Ok(Some(out))
}

/// `processor_config.json` `image_processor`, read as the reference reads it, with the
/// checks of the image hook's rules.
pub fn image_processor_config(dir: &Path) -> Result<ImageProcessorConfig> {
    let doc = read_json(dir, PROCESSOR_CONFIG)?;
    let ip = doc
        .get("image_processor")
        .filter(|v| v.is_object())
        .with_context(|| format!("{PROCESSOR_CONFIG}: image_processor missing"))?;
    let key = |k: &str| format!("{PROCESSOR_CONFIG}: image_processor.{k}");
    if let Some(t) = ip.get("image_processor_type").and_then(Value::as_str) {
        ensure!(t == crate::PROCESSOR, "{} is {t}, this build implements {}", key("image_processor_type"), crate::PROCESSOR);
    }
    for flag in ["do_resize", "do_rescale", "do_normalize", "do_convert_rgb"] {
        match ip.get(flag) {
            None | Some(Value::Bool(true)) => {}
            Some(v) => bail!("{} is {v}; this build always does that step", key(flag)),
        }
    }
    // The reference turns LANCZOS (1) into BICUBIC (3) and resizes with bicubic.
    match uint(ip.get("resample"), &key("resample"))? {
        None | Some(1) | Some(3) => {}
        Some(v) => bail!("{} is {v}; this build resizes with BICUBIC only (1 or 3)", key("resample")),
    }
    let size = ip.get("size");
    let config = ImageProcessorConfig {
        patch_size: uint(ip.get("patch_size"), &key("patch_size"))?,
        merge_size: uint(ip.get("merge_size"), &key("merge_size"))?,
        temporal_patch_size: uint(ip.get("temporal_patch_size"), &key("temporal_patch_size"))?,
        spatial_patch_size: uint(ip.get("spatial_patch_size"), &key("spatial_patch_size"))?,
        min_pixels: uint(ip.get("min_pixels"), &key("min_pixels"))?,
        max_pixels: uint(ip.get("max_pixels"), &key("max_pixels"))?,
        size_shortest_edge: uint(size.and_then(|s| s.get("shortest_edge")), &key("size.shortest_edge"))?,
        size_longest_edge: uint(size.and_then(|s| s.get("longest_edge")), &key("size.longest_edge"))?,
        image_mean: triple(ip.get("image_mean"), &key("image_mean"))?,
        image_std: triple(ip.get("image_std"), &key("image_std"))?,
        rescale_factor: match ip.get("rescale_factor").filter(|v| !v.is_null()) {
            None => None,
            Some(v) => Some(v.as_f64().with_context(|| format!("{} is not a number", key("rescale_factor")))?),
        },
    };
    Ok(config)
}

/// The vision parameters of the checkpoint: the reference defaults, then
/// `processor_config.json`, then the token knobs of `config.json` `vision_config`, each
/// checked against what this build implements.
pub fn vision_params(dir: &Path, config: &Value) -> Result<HyV4VisionParams> {
    let ip = image_processor_config(dir)?;
    let params = HyV4VisionParams::image().apply_preprocessor_config(&ip);
    let vision = config
        .get("vision_config")
        .filter(|v| v.is_object())
        .context("config.json: vision_config missing")?;
    // The structural token ids the prompt and the hook use.
    for (k, want) in [
        ("image_start_token_id", IMAGE_START_TOKEN_ID),
        ("image_end_token_id", IMAGE_END_TOKEN_ID),
        ("image_token_id", IMAGE_TOKEN_ID),
        ("image_newline_token_id", IMAGE_NEWLINE_TOKEN_ID),
    ] {
        let got = config.get(k).with_context(|| format!("config.json: {k} missing"))?;
        ensure!(got.as_u64() == Some(u64::from(want)), "config.json: {k} is {got}, this build uses {want}");
    }
    // Vision config `HYV4VLProcessor.__init__` and the reference's Rust frontend check the
    // preprocessor against, and this build's constants.
    for (field, actual, built) in [
        ("patch_size", params.patch_size, PATCH_SIZE),
        ("spatial_merge_size", params.merge_size, MERGE_SIZE),
        ("spatial_patch_size", params.spatial_patch_size, 1),
        ("temporal_patch_size", params.temporal_patch_size, 1),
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
        ensure!(actual == built, "config.json: vision_config.{field} is {actual}, this build is written for {built}");
    }
    match vision.get("use_image_newline_token") {
        // `HYV4VLVisionConfig` default: true.
        None | Some(Value::Bool(true)) => {}
        Some(v) => bail!("config.json: vision_config.use_image_newline_token is {v}; this build needs true"),
    }
    match vision.get("cat_extra_token") {
        None => {}
        Some(v) if v.as_u64() == Some(0) => {}
        Some(v) => bail!("config.json: vision_config.cat_extra_token is {v}; this build needs 0"),
    }
    match vision.get("projector_type").and_then(Value::as_str) {
        Some(PROJECTOR_TYPE) => {}
        other => bail!("config.json: vision_config.projector_type is {other:?}; this build implements {PROJECTOR_TYPE}"),
    }
    match vision.get("use_2d_rope") {
        None | Some(Value::Bool(false)) => {}
        Some(v) => bail!("config.json: vision_config.use_2d_rope is {v}; this build has no 2D rope"),
    }
    // The budgets and the normalization the resize and the worker use.
    let key = |k: &str| format!("{PROCESSOR_CONFIG}: image_processor.{k}");
    ensure!(
        params.min_pixels > 0 && params.max_pixels >= params.min_pixels,
        "{} {} and {} {} must be positive and ordered",
        key("min_pixels"),
        params.min_pixels,
        key("max_pixels"),
        params.max_pixels
    );
    ensure!(params.image_std.iter().all(|&s| s > 0.0 && s.is_finite()), "{} {:?} must be positive", key("image_std"), params.image_std);
    ensure!(params.image_mean.iter().all(|m| m.is_finite()), "{} {:?} must be finite", key("image_mean"), params.image_mean);
    ensure!(
        params.rescale_factor > 0.0 && params.rescale_factor.is_finite(),
        "{} {} must be positive",
        key("rescale_factor"),
        params.rescale_factor
    );
    Ok(HyV4VisionParams { use_image_newline_token: true, cat_extra_token: 0, ..params })
}

/// The JSON header of one safetensors file (its first 8 bytes give the length).
fn safetensors_header(dir: &Path, shard: &str) -> Result<Value> {
    let mut f = std::fs::File::open(dir.join(shard)).with_context(|| format!("the weights directory has no readable {shard}"))?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len).with_context(|| format!("{shard}: no safetensors header"))?;
    let len = u64::from_le_bytes(len);
    ensure!(len <= 100 << 20, "{shard}: safetensors header of {len} bytes");
    let mut header = vec![0u8; len as usize];
    f.read_exact(&mut header).with_context(|| format!("{shard}: safetensors header shorter than its length"))?;
    serde_json::from_slice(&header).with_context(|| format!("{shard}: safetensors header is not valid JSON"))
}

/// Every vision tower tensor is in the index, with its dtype (BF16) and shape in its
/// shard's header; no other `vit.*` tensor is there. Reads the index and the headers only.
pub fn check_vit_tensors(dir: &Path) -> Result<()> {
    let index = read_json(dir, INDEX)?;
    let map = index.get("weight_map").and_then(Value::as_object).with_context(|| format!("{INDEX}: weight_map missing"))?;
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
    if let Some(extra) = map.keys().find(|k| k.starts_with("vit.") && !names.contains(k.as_str())) {
        bail!("{INDEX}: vision tower tensor {extra} is not one this build loads");
    }
    for (shard, tensors) in by_shard {
        let header = safetensors_header(dir, shard)?;
        for (name, shape) in tensors {
            let entry = header.get(name).with_context(|| format!("{shard}: header has no {name} (the index names this shard)"))?;
            let dtype = entry.get("dtype").and_then(Value::as_str).unwrap_or("?");
            ensure!(dtype == "BF16", "{shard}: {name} is {dtype}, expected BF16");
            let got: Option<Vec<u64>> = entry.get("shape").and_then(Value::as_array).and_then(|a| a.iter().map(Value::as_u64).collect());
            ensure!(got.as_ref() == Some(shape), "{shard}: {name} has shape {:?}, expected {shape:?}", got.unwrap_or_default());
        }
    }
    Ok(())
}
