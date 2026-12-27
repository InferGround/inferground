//! Helpers shared by the integration tests.

#![allow(dead_code)]

pub mod synth;

use std::path::{Path, PathBuf};

use hy4f_image::HyV4VisionParams;
use serde_json::Value;

/// The crate directory.
pub fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The minimal checkpoint view: the image-path fields of the Hy4f-FP8 `config.json`
/// (revision d063b585) and its `processor_config.json` as released.
pub fn checkpoint_min() -> PathBuf {
    crate_dir().join("tests/fixtures/checkpoint-min")
}

pub fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The checked vision parameters of the checkpoint view.
pub fn params() -> HyV4VisionParams {
    let dir = checkpoint_min();
    hy4f_image::checkpoint::vision_params(&dir, &read_json(&dir.join("config.json"))).unwrap()
}

/// tests/data/goldens.json.
pub fn goldens() -> Value {
    read_json(&crate_dir().join("tests/data/goldens.json"))
}

/// The ids as little-endian u32 bytes, the form the goldens hash.
pub fn ids_bytes(ids: &[u32]) -> Vec<u8> {
    ids.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A directory for one test under cargo's per-target temporary directory. Tests write
/// fixed file names there (overwritten on the next run) and never remove anything.
pub fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("hy4f-image").join(name);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Differences of two byte arrays of the same length: (elements that differ, largest
/// difference).
pub fn diff(a: &[u8], b: &[u8]) -> (usize, u8) {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold((0, 0), |(n, m), (&x, &y)| {
        let d = x.abs_diff(y);
        (n + usize::from(d != 0), m.max(d))
    })
}

/// A weights directory for construction tests: the checkpoint view's `config.json` and
/// `processor_config.json`, and a tensor index with header-only shards (no tensor data)
/// that hold the vision tower's tensors as the checkpoint has them, split over two shards.
pub struct Weights {
    pub config: Value,
    pub processor: Value,
    pub index: Value,
    pub headers: std::collections::BTreeMap<String, Value>,
    /// Files not written (to test their absence).
    pub omit: Vec<&'static str>,
}

impl Weights {
    pub fn new() -> Self {
        let dir = checkpoint_min();
        let tensors = hy4f_image::checkpoint::vit_tensors();
        let mut headers = std::collections::BTreeMap::new();
        let mut map = serde_json::Map::new();
        let half = tensors.len() / 2;
        for (i, (name, shape)) in tensors.iter().enumerate() {
            let shard = if i < half { "model-00001-of-00002.safetensors" } else { "model-00002-of-00002.safetensors" };
            map.insert(name.clone(), shard.into());
            let header = headers.entry(shard.to_owned()).or_insert_with(|| serde_json::json!({"__metadata__": {"format": "pt"}}));
            header[name] = serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]});
        }
        // A language-model tensor next to them, as in the checkpoint.
        map.insert("model.embed_tokens.weight".into(), "model-00001-of-00002.safetensors".into());
        Self {
            config: read_json(&dir.join("config.json")),
            processor: read_json(&dir.join("processor_config.json")),
            index: serde_json::json!({"metadata": {}, "weight_map": map}),
            headers,
            omit: Vec::new(),
        }
    }

    /// Write the directory `name` (fixed file names, overwritten on each run).
    pub fn write(&self, name: &str) -> PathBuf {
        let dir = scratch(name);
        let put = |file: &str, bytes: Vec<u8>| {
            if !self.omit.contains(&file) {
                std::fs::write(dir.join(file), bytes).unwrap();
            }
        };
        put("config.json", serde_json::to_vec_pretty(&self.config).unwrap());
        put("processor_config.json", serde_json::to_vec_pretty(&self.processor).unwrap());
        put("model.safetensors.index.json", serde_json::to_vec(&self.index).unwrap());
        for (shard, header) in &self.headers {
            let json = serde_json::to_vec(header).unwrap();
            let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(&json);
            put(shard, bytes);
        }
        dir
    }

    /// The hook over this directory (written as `name`), with hy4f's profile vision.
    pub fn build(&self, name: &str) -> anyhow::Result<hy4f_image::Hy4fImagePreprocessor> {
        let dir = self.write(name);
        hy4f_image::Hy4fImagePreprocessor::from_dir(Some(&hy4f_image::vision_spec()), &dir, &self.config)
    }
}

impl Default for Weights {
    fn default() -> Self {
        Self::new()
    }
}

/// A PNG of `width` x `height` RGB from the synthetic pattern.
pub fn png_rgb(width: u32, height: u32) -> Vec<u8> {
    synth::encode(&synth::Case { name: "t", width, height, format: synth::Format::Png, seed: 9 })
}

/// The prompt "a <start><pad><end> b" as ids (the template's rendering of one image).
pub fn one_image_prompt() -> Vec<u32> {
    vec![11, hy4f_image::IMAGE_START_TOKEN_ID, hy4f_image::IMAGE_TOKEN_ID, hy4f_image::IMAGE_END_TOKEN_ID, 12]
}
