//! The `vit.*` tensors of the checkpoint, read by name: the index names the shard, the shard's
//! JSON header gives dtype, shape and byte range, and only those bytes are read. Nothing else
//! of the checkpoint (the 733 GB language model) is touched.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

/// Where one tensor lives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorEntry {
    pub shard: PathBuf,
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Absolute byte offset in the shard file.
    pub offset: u64,
    pub bytes: u64,
}

/// The 649 `vit.*` tensors of a checkpoint directory.
#[derive(Debug, Clone)]
pub struct VitIndex {
    pub entries: BTreeMap<String, TensorEntry>,
}

fn header(path: &Path) -> Result<(u64, Value)> {
    let mut f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len).with_context(|| format!("{}: no safetensors header", path.display()))?;
    let n = u64::from_le_bytes(len);
    ensure!(n > 0 && n < (64 << 20), "{}: header length {n} out of range", path.display());
    let mut buf = vec![0u8; n as usize];
    f.read_exact(&mut buf).with_context(|| format!("{}: short header", path.display()))?;
    let v = serde_json::from_slice(&buf).with_context(|| format!("{}: header is not JSON", path.display()))?;
    Ok((8 + n, v))
}

impl VitIndex {
    /// Reads `model.safetensors.index.json` and the headers of the shards that hold `vit.*`
    /// tensors, and checks names, dtypes and shapes against the expected set
    /// (`hy4f_image::checkpoint::vit_tensors`).
    pub fn open(dir: &Path) -> Result<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        let text =
            std::fs::read_to_string(&index_path).with_context(|| format!("cannot read {}", index_path.display()))?;
        let index: Value = serde_json::from_str(&text).context("model.safetensors.index.json is not valid JSON")?;
        let map = index.get("weight_map").and_then(Value::as_object).context("index has no weight_map")?;
        let mut by_shard: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (name, shard) in map {
            if name.starts_with("vit.") {
                let shard = shard.as_str().with_context(|| format!("index: {name} has no shard name"))?;
                ensure!(
                    !shard.contains('/') && !shard.starts_with('.'),
                    "index: shard name {shard:?} of {name} is not a plain file name"
                );
                by_shard.entry(shard.to_owned()).or_default().push(name.clone());
            }
        }
        let mut entries = BTreeMap::new();
        for (shard, names) in by_shard {
            let path = dir.join(&shard);
            let (data_start, hdr) = header(&path)?;
            let file_len = std::fs::metadata(&path)?.len();
            for name in names {
                let e = hdr.get(&name).with_context(|| format!("{shard}: header has no {name}"))?;
                let dtype = e.get("dtype").and_then(Value::as_str).unwrap_or("").to_owned();
                let shape: Vec<u64> = e
                    .get("shape")
                    .and_then(Value::as_array)
                    .with_context(|| format!("{name}: no shape"))?
                    .iter()
                    .map(|d| d.as_u64().with_context(|| format!("{name}: bad shape")))
                    .collect::<Result<_>>()?;
                let off = e.get("data_offsets").and_then(Value::as_array).with_context(|| format!("{name}: no offsets"))?;
                ensure!(off.len() == 2, "{name}: data_offsets must hold two numbers");
                let (s, t) = (
                    off[0].as_u64().with_context(|| format!("{name}: bad offset"))?,
                    off[1].as_u64().with_context(|| format!("{name}: bad offset"))?,
                );
                ensure!(t >= s && data_start + t <= file_len, "{name}: byte range outside {shard}");
                entries.insert(
                    name,
                    TensorEntry { shard: path.clone(), dtype, shape, offset: data_start + s, bytes: t - s },
                );
            }
        }
        let want = hy4f_image::checkpoint::vit_tensors();
        ensure!(entries.len() == want.len(), "index has {} vit.* tensors, expected {}", entries.len(), want.len());
        for (name, shape) in &want {
            let e = entries.get(name).with_context(|| format!("index has no {name}"))?;
            ensure!(e.dtype == "BF16", "{name}: dtype {} (expected BF16)", e.dtype);
            ensure!(&e.shape == shape, "{name}: shape {:?} (expected {shape:?})", e.shape);
            let elems: u64 = shape.iter().product();
            ensure!(e.bytes == 2 * elems, "{name}: {} bytes for {elems} BF16 values", e.bytes);
        }
        Ok(Self { entries })
    }

    /// The BF16 bits of one tensor, row-major as stored.
    pub fn read_bf16(&self, name: &str) -> Result<Vec<u16>> {
        let e = self.entries.get(name).with_context(|| format!("no tensor {name}"))?;
        if e.dtype != "BF16" {
            bail!("{name}: dtype {} is not BF16", e.dtype);
        }
        let mut raw = vec![0u8; e.bytes as usize];
        let f = File::open(&e.shard).with_context(|| format!("cannot open {}", e.shard.display()))?;
        f.read_exact_at(&mut raw, e.offset).with_context(|| format!("{name}: short read"))?;
        Ok(raw.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect())
    }

    /// Total bytes of the `vit.*` tensors.
    pub fn total_bytes(&self) -> u64 {
        self.entries.values().map(|e| e.bytes).sum()
    }
}
