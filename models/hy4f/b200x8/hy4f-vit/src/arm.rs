//! File formats of the L1 arm D program (src/bin/hy4f_vit_arm.rs), host only: the inputs S6's
//! harness writes and the stage dumps it reads.
//!
//! - input per image: `<inputs>/<image>/pixel_values_bf16.bin`, raw little-endian BF16
//!   [P, 768], and `<inputs>/<image>/meta.json` with `h_patches`, `w_patches`, `P`, `rows`,
//!   `cols` and `sha256` (of the .bin), checked against each other;
//! - a dump: `<dir>/<stage>.bf16`, raw little-endian BF16, row-major, and `<dir>/manifest.json`
//!   `{stage: {"shape": [rows, cols], "sha256": hex of the file}}`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

use crate::config::{self, PATCH_ELEMS};
use crate::engine::{sha256_hex, Grid, StageSink};

/// One input image: its patches and grid, checked against its meta.json.
#[derive(Debug)]
pub struct Input {
    pub name: String,
    pub grid: Grid,
    pub patches: Vec<u16>,
    pub sha256: String,
}

pub fn read_bf16(path: &Path, elems: usize) -> Result<Vec<u16>> {
    let raw = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    ensure!(raw.len() == 2 * elems, "{} has {} bytes, expected {} ({elems} BF16 values)", path.display(), raw.len(), 2 * elems);
    Ok(raw.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect())
}

/// The input file of an image.
pub const PIXELS: &str = "pixel_values_bf16.bin";

/// A BF16 file whose sha256 a JSON record names (`{"file": ..., "sha256": ...}`, the file in
/// `dir`), read as `elems` values (or any whole number of `row` values when `elems` is 0).
pub fn read_recorded(dir: &Path, record: &Value, elems: usize, row: usize) -> Result<Vec<u16>> {
    let file = record["file"].as_str().context("record without a file name")?;
    ensure!(!file.is_empty() && !file.contains('/') && !file.starts_with('.'), "file name {file:?} is not plain");
    let path = dir.join(file);
    let raw = std::fs::read(&path).with_context(|| format!("cannot read {}", path.display()))?;
    let want = record["sha256"].as_str().with_context(|| format!("{file}: record without sha256"))?;
    let sha = sha256_hex(&raw);
    ensure!(sha == want, "{}: sha256 {sha}, the record says {want}", path.display());
    if elems > 0 {
        ensure!(raw.len() == 2 * elems, "{} has {} bytes, expected {}", path.display(), raw.len(), 2 * elems);
    } else {
        ensure!(!raw.is_empty() && raw.len().is_multiple_of(2 * row), "{} is not rows of {row} BF16 values", path.display());
    }
    Ok(raw.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect())
}

pub fn read_input(dir: &Path, name: &str) -> Result<Input> {
    let base = dir.join(name);
    let meta: Value = serde_json::from_slice(&std::fs::read(base.join("meta.json")).with_context(|| format!("{name}: no meta.json"))?)
        .with_context(|| format!("{name}: meta.json is not valid JSON"))?;
    let field = |k: &str| meta[k].as_u64().map(|v| v as usize).with_context(|| format!("{name}: meta.json has no integer {k}"));
    let (gh, gw, p, rows, cols) = (field("h_patches")?, field("w_patches")?, field("P")?, field("rows")?, field("cols")?);
    ensure!(gh * gw == p, "{name}: h_patches x w_patches = {} is not P = {p}", gh * gw);
    ensure!(gh.is_multiple_of(2) && gw.is_multiple_of(2) && gh >= 2 && gw >= 2, "{name}: grid {gh}x{gw} is not even");
    ensure!((rows, cols) == config::token_grid(gh, gw), "{name}: rows x cols {rows}x{cols} disagree with the grid {gh}x{gw}");
    ensure!(p <= config::MAX_PATCHES, "{name}: {p} patches exceed {}", config::MAX_PATCHES);
    let file = meta["file"].as_str().unwrap_or(PIXELS);
    ensure!(file == PIXELS, "{name}: meta.json names {file:?}, the contract's input is {PIXELS}");
    let path = base.join(PIXELS);
    let raw = std::fs::read(&path).with_context(|| format!("cannot read {}", path.display()))?;
    ensure!(raw.len() == 2 * p * PATCH_ELEMS, "{name}: {PIXELS} has {} bytes, expected {}", raw.len(), 2 * p * PATCH_ELEMS);
    let sha = sha256_hex(&raw);
    let want = meta["sha256"].as_str().with_context(|| format!("{name}: meta.json has no sha256"))?;
    ensure!(want == sha, "{name}: {PIXELS} has sha256 {sha}, meta.json says {want}");
    let patches = raw.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect();
    Ok(Input { name: name.to_owned(), grid: Grid { gh, gw }, patches, sha256: sha })
}

/// Writes every stage it is given to `<dir>/<stage>.bf16` and keeps the manifest.
pub struct FileSink {
    dir: PathBuf,
    only: Option<Vec<String>>,
    pub manifest: BTreeMap<String, Value>,
}

impl FileSink {
    pub fn new(dir: PathBuf, only: Option<Vec<String>>) -> Result<Self> {
        std::fs::create_dir_all(&dir).with_context(|| format!("cannot create {}", dir.display()))?;
        Ok(Self { dir, only, manifest: BTreeMap::new() })
    }

    pub fn finish(self) -> Result<()> {
        write_json(&self.dir.join("manifest.json"), &json!(self.manifest))
    }
}

impl StageSink for FileSink {
    fn wants(&self, stage: &str) -> bool {
        self.only.as_ref().is_none_or(|o| o.iter().any(|s| s == stage))
    }

    fn put(&mut self, stage: &str, rows: usize, cols: usize, data: Vec<u16>) -> Result<()> {
        ensure!(data.len() == rows * cols, "{stage}: {} values for {rows}x{cols}", data.len());
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let path = self.dir.join(format!("{stage}.bf16"));
        std::fs::write(&path, &bytes).with_context(|| format!("cannot write {}", path.display()))?;
        self.manifest.insert(stage.to_owned(), json!({"shape": [rows, cols], "sha256": sha256_hex(&bytes)}));
        Ok(())
    }
}

pub fn write_json(path: &Path, v: &Value) -> Result<()> {
    let text = serde_json::to_string_pretty(v)? + "\n";
    std::fs::write(path, text).with_context(|| format!("cannot write {}", path.display()))
}


pub fn median(v: &[f32]) -> f64 {
    let mut s: Vec<f32> = v.to_vec();
    s.sort_by(f32::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2] as f64
    } else {
        (s[n / 2 - 1] as f64 + s[n / 2] as f64) / 2.0
    }
}
