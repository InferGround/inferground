//! Safetensors header/index parsing (pure host, no tensor bytes).
//!
//! Ported from the in-repo V4-Flash-line baseline (a sibling model line's engine
//! crate, MIT, written and already tested for exactly this shape of work; the
//! literal provenance path is deliberately absent here because a per-model crate must not
//! name another model's tree). The mechanism is kept identical: read the 8-byte
//! little-endian header length plus the JSON tensor table of every shard, parse
//! `model.safetensors.index.json`, and merge the two. Only what GLM-5.3 needs
//! changes:
//!
//!   * the dtype set is narrower and explicit -- the GLM-5.3 checkpoint stores
//!     `F8_E4M3` weights, `F32` scales, `BF16` norms/embeddings/MTP artifacts and
//!     one `F32` router bias. An unknown token is preserved verbatim so a probe
//!     can print an honest histogram instead of failing;
//!   * the merge reports which shards are absent instead of refusing outright, so
//!     a partially downloaded checkpoint can still be inspected (the caller
//!     decides whether completeness is required).
//!
//! The port is read-only: this crate neither links nor imports anything from the
//! sibling model tree it was ported from (the per-model isolation rule).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

use crate::{Error, Result};

/// Reject header lengths above this before allocating. A real GLM-5.3 shard
/// carries ~900 tensors, so its header is a few hundred KiB; a length near
/// `u64::MAX` is corruption, not a checkpoint.
const MAX_HEADER_LEN: u64 = 256 * 1024 * 1024;

/// A safetensors dtype token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    F8E4M3,
    F8E8M0,
    I8,
    I32,
    I64,
    U8,
    U32,
    Bool,
    /// Any token this build does not know, kept verbatim.
    Other(String),
}

impl Dtype {
    fn from_token(token: &str) -> Dtype {
        match token {
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            "F8_E4M3" => Dtype::F8E4M3,
            "F8_E8M0" => Dtype::F8E8M0,
            "I8" => Dtype::I8,
            "I32" => Dtype::I32,
            "I64" => Dtype::I64,
            "U8" => Dtype::U8,
            "U32" => Dtype::U32,
            "BOOL" | "Bool" => Dtype::Bool,
            other => Dtype::Other(other.to_string()),
        }
    }

    /// The token as it appears in the header (round-trips `Other`).
    pub fn name(&self) -> &str {
        match self {
            Dtype::F32 => "F32",
            Dtype::F16 => "F16",
            Dtype::BF16 => "BF16",
            Dtype::F8E4M3 => "F8_E4M3",
            Dtype::F8E8M0 => "F8_E8M0",
            Dtype::I8 => "I8",
            Dtype::I32 => "I32",
            Dtype::I64 => "I64",
            Dtype::U8 => "U8",
            Dtype::U32 => "U32",
            Dtype::Bool => "BOOL",
            Dtype::Other(s) => s.as_str(),
        }
    }

    /// Bytes per element, or `None` for a token this build cannot size.
    pub fn element_size(&self) -> Option<u64> {
        match self {
            Dtype::F32 | Dtype::I32 | Dtype::U32 => Some(4),
            Dtype::F16 | Dtype::BF16 => Some(2),
            Dtype::F8E4M3 | Dtype::F8E8M0 | Dtype::I8 | Dtype::U8 | Dtype::Bool => Some(1),
            Dtype::I64 => Some(8),
            Dtype::Other(_) => None,
        }
    }
}

impl fmt::Display for Dtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One tensor header entry. Offsets are relative to the start of the data region
/// (immediately after the JSON header), as safetensors defines.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub data_offsets: (u64, u64),
}

impl TensorInfo {
    /// Parse one `{dtype, shape, data_offsets}` header entry.
    ///
    /// Hand-written rather than derived: see the note in `Cargo.toml`. The three
    /// fields are mandatory and are refused individually, so a malformed entry
    /// names the offending tensor instead of failing the whole header.
    fn from_value(name: &str, raw: &serde_json::Value) -> Result<TensorInfo> {
        let object = raw
            .as_object()
            .ok_or_else(|| Error::new(format!("safetensors: tensor {name} header is not an object")))?;
        let dtype = object
            .get("dtype")
            .and_then(|v| v.as_str())
            .map(Dtype::from_token)
            .ok_or_else(|| Error::new(format!("safetensors: tensor {name} has no dtype string")))?;
        let shape = object
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::new(format!("safetensors: tensor {name} has no shape array")))?
            .iter()
            .map(|v| {
                v.as_u64().ok_or_else(|| {
                    Error::new(format!("safetensors: tensor {name} has a non-integer shape entry"))
                })
            })
            .collect::<Result<Vec<u64>>>()?;
        let offsets = object
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::new(format!("safetensors: tensor {name} has no data_offsets")))?;
        if offsets.len() != 2 {
            return Err(Error::new(format!(
                "safetensors: tensor {name} data_offsets has {} entries, want 2",
                offsets.len()
            )));
        }
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| Error::new(format!("safetensors: tensor {name} data_offsets[0] is not an integer")))?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| Error::new(format!("safetensors: tensor {name} data_offsets[1] is not an integer")))?;
        if end < start {
            return Err(Error::new(format!(
                "safetensors: tensor {name} data_offsets [{start}, {end}] is inverted"
            )));
        }
        Ok(TensorInfo {
            dtype,
            shape,
            data_offsets: (start, end),
        })
    }

    /// Number of logical elements; an empty shape is a scalar.
    pub fn numel(&self) -> u64 {
        self.shape.iter().copied().product()
    }

    /// Stored byte length as declared by the offsets.
    pub fn byte_len(&self) -> u64 {
        self.data_offsets.1.saturating_sub(self.data_offsets.0)
    }

    /// Byte length implied by dtype and shape, when both are known.
    pub fn expected_byte_len(&self) -> Option<u64> {
        self.dtype.element_size().map(|s| s * self.numel())
    }

    /// Two-dimensional `(rows, cols)` view, or `None` if the rank is not 2.
    pub fn shape_2d(&self) -> Option<(u32, u32)> {
        if self.shape.len() != 2 {
            return None;
        }
        let rows = u32::try_from(self.shape[0]).ok()?;
        let cols = u32::try_from(self.shape[1]).ok()?;
        Some((rows, cols))
    }
}

/// A parsed shard header plus the absolute offset where data begins.
#[derive(Debug, Clone, PartialEq)]
pub struct Shard {
    pub tensors: BTreeMap<String, TensorInfo>,
    /// `8 + header_len`.
    pub data_start: u64,
}

fn check_header_len(header_len: u64, available: u64) -> Result<u64> {
    if header_len > MAX_HEADER_LEN {
        return Err(Error::new(format!(
            "safetensors: header length {header_len} exceeds the {MAX_HEADER_LEN}-byte cap"
        )));
    }
    if header_len > available {
        return Err(Error::new(format!(
            "safetensors: header length {header_len} runs past the {available} available bytes"
        )));
    }
    Ok(header_len)
}

/// Parse a header buffer: `u64` LE header length, then that many bytes of UTF-8
/// JSON mapping tensor name to `{dtype, shape, data_offsets}`. The optional
/// `__metadata__` entry is skipped.
pub fn parse_shard_header(bytes: &[u8]) -> Result<Shard> {
    if bytes.len() < 8 {
        return Err(Error::new(format!(
            "safetensors: {} bytes is shorter than the 8-byte header length field",
            bytes.len()
        )));
    }
    let mut len_field = [0u8; 8];
    len_field.copy_from_slice(&bytes[..8]);
    let header_len = u64::from_le_bytes(len_field);
    if header_len == 0 {
        return Err(Error::new("safetensors: header length is zero"));
    }
    let header_len = check_header_len(header_len, (bytes.len() - 8) as u64)?;
    let data_start = 8 + header_len;
    let value: serde_json::Value = serde_json::from_slice(&bytes[8..data_start as usize])
        .map_err(|e| Error::new(format!("safetensors: header JSON is invalid: {e}")))?;
    let object = value
        .as_object()
        .ok_or_else(|| Error::new("safetensors: header JSON is not an object"))?;
    let mut tensors = BTreeMap::new();
    for (name, raw) in object {
        if name == "__metadata__" {
            continue;
        }
        let info = TensorInfo::from_value(name, raw)?;
        tensors.insert(name.clone(), info);
    }
    Ok(Shard {
        tensors,
        data_start,
    })
}

// ---------------------------------------------------------------------------
// The parsed-header cache (the host-stall fix)
// ---------------------------------------------------------------------------
//
// A decode pass reads one tensor per streamed slot and calls `read_shard_header`
// from inside `read_tensor_range` for every one of them. Parsing the header means
// reading its whole JSON table and running `serde_json` over it, so the
// uncached cost is `tensors_per_layer * header_json_bytes` of single-core JSON
// work per layer -- the host pegs one core while the device waits for the next
// H2D. The header of a shard cannot change while the process runs unless the file
// changes, so the parse is cached once per shard and invalidated on a
// `(len, mtime)` change of the file. This is a pure host cache: no tensor byte
// is cached, only the parsed table, and the data read below is unchanged.

/// The file identity a cached header was parsed from. A change in either field
/// invalidates the entry, so a rewritten / truncated / re-downloaded shard is
/// re-parsed instead of being served a stale table.
#[derive(Debug, Clone, PartialEq, Eq)]
struct HeaderStamp {
    len: u64,
    mtime: Option<SystemTime>,
}

/// One cached shard header plus its own counters, so a test can pin the property
/// for its own shard without being confused by a parallel test's shard.
#[derive(Debug, Clone)]
struct HeaderEntry {
    stamp: HeaderStamp,
    /// Shared, so a hit costs a reference count instead of a copy of the table.
    shard: Arc<Shard>,
    /// Cache hits served for this path.
    hits: u64,
    /// Times this path was actually parsed and stored.
    parses: u64,
}

/// Process-wide parsed-header cache plus its global hit/miss counters. The
/// counters are observation only, so a test can pin "the header is parsed once
/// per shard" as a property.
#[derive(Default)]
struct HeaderCache {
    entries: BTreeMap<PathBuf, HeaderEntry>,
    hits: u64,
    misses: u64,
}

fn header_cache() -> &'static Mutex<HeaderCache> {
    static CACHE: OnceLock<Mutex<HeaderCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HeaderCache::default()))
}

/// The `(len, mtime)` stamp of one path: `None` means the metadata call failed,
/// in which case the entry is never served from cache (a re-parse is always safe,
/// a stale table is not).
fn header_stamp(path: &Path) -> Option<HeaderStamp> {
    let meta = std::fs::metadata(path).ok()?;
    Some(HeaderStamp {
        len: meta.len(),
        mtime: meta.modified().ok(),
    })
}

/// Parse one shard header through the process-wide cache.
///
/// [`read_shard_header_uncached`] is the raw parse; this wrapper is what every
/// caller should use. A cache miss parses and stores; a hit with an unchanged
/// `(len, mtime)` stamp returns the stored table.
fn read_shard_header_cached(path: &Path) -> Result<Shard> {
    let shared: Arc<Shard> = read_shard_header_shared(path)?;
    Ok(Shard::clone(&shared))
}

/// As [`read_shard_header_cached`], returning the cached table itself (no copy).
fn read_shard_header_shared(path: &Path) -> Result<Arc<Shard>> {
    let stamp = header_stamp(path);
    if let Some(stamp) = &stamp {
        if let Ok(mut cache) = header_cache().lock() {
            let hit = match cache.entries.get_mut(path) {
                Some(entry) if entry.stamp == *stamp => {
                    entry.hits += 1;
                    Some(Arc::clone(&entry.shard))
                }
                _ => None,
            };
            if let Some(shard) = hit {
                cache.hits += 1;
                return Ok(shard);
            }
        }
    }
    let shard = Arc::new(read_shard_header_uncached(path)?);
    if let Some(stamp) = stamp {
        if let Ok(mut cache) = header_cache().lock() {
            cache.misses += 1;
            let entry = cache.entries.entry(path.to_path_buf()).or_insert_with(|| HeaderEntry {
                stamp: stamp.clone(),
                shard: Arc::clone(&shard),
                hits: 0,
                parses: 0,
            });
            entry.stamp = stamp;
            entry.shard = Arc::clone(&shard);
            entry.parses += 1;
        }
    }
    Ok(shard)
}

/// The global `(hits, misses)` of the parsed-header cache since process start.
/// A cache that parses every read has `hits == 0`.
pub fn header_cache_stats() -> (u64, u64) {
    match header_cache().lock() {
        Ok(cache) => (cache.hits, cache.misses),
        Err(_) => (0, 0),
    }
}

/// The `(hits, parses)` of **one path**, or `None` when it was never cached.
/// This is the per-shard observation a test pins: `parses == 1` means the shard
/// header was parsed once no matter how many tensors were read from it.
pub fn header_cache_stats_of(path: &Path) -> Option<(u64, u64)> {
    let cache = header_cache().lock().ok()?;
    cache.entries.get(path).map(|e| (e.hits, e.parses))
}

/// Drop every cached header (and keep the global counters). The invalidation a
/// test uses to prove it is the cache, not something else, that makes the second
/// read cheap.
pub fn header_cache_clear() {
    if let Ok(mut cache) = header_cache().lock() {
        cache.entries.clear();
    }
}

/// Read only the header of one shard (`8 + header_len` bytes), through the
/// process-wide parsed-header cache.
///
/// The data region is deliberately never touched: a plan over a 755 GB
/// checkpoint must cost a few MiB of I/O, not a few TiB.
pub fn read_shard_header(path: &Path) -> Result<Shard> {
    read_shard_header_cached(path)
}

/// The raw, uncached header parse: one open, one header read, one JSON parse.
pub fn read_shard_header_uncached(path: &Path) -> Result<Shard> {
    let mut file =
        File::open(path).map_err(|e| Error::new(format!("safetensors: open {}: {e}", path.display())))?;
    let file_len = file.metadata().map(|m| m.len()).unwrap_or(u64::MAX);
    let mut len_field = [0u8; 8];
    file.read_exact(&mut len_field).map_err(|e| {
        Error::new(format!(
            "safetensors: read header length from {}: {e}",
            path.display()
        ))
    })?;
    let header_len = u64::from_le_bytes(len_field);
    if header_len == 0 {
        return Err(Error::new(format!(
            "safetensors: {} has a zero-length header",
            path.display()
        )));
    }
    let header_len = check_header_len(header_len, file_len.saturating_sub(8))?;
    let mut buf = vec![0u8; 8 + header_len as usize];
    buf[..8].copy_from_slice(&len_field);
    file.read_exact(&mut buf[8..]).map_err(|e| {
        Error::new(format!("safetensors: read header from {}: {e}", path.display()))
    })?;
    parse_shard_header(&buf)
}

/// Read `len` bytes of one tensor's data region starting at `start`, clamped to that
/// tensor. `len == u64::MAX` means "to the end of this tensor".
///
/// The header is parsed first, so a name the shard does not declare is an error rather
/// than a silent empty read, and the declared extent is checked against the file length -
/// which is what makes a truncated shard fail here instead of yielding a short buffer.
pub fn read_tensor_range(path: &Path, name: &str, start: u64, len: u64) -> Result<Vec<u8>> {
    let file_len = std::fs::metadata(path)
        .map_err(|e| Error::new(format!("safetensors: stat {}: {e}", path.display())))?
        .len();
    let shard = read_shard_header_shared(path)?;
    let info = shard.tensors.get(name).ok_or_else(|| {
        Error::new(format!(
            "safetensors: {} does not declare {name}",
            path.display()
        ))
    })?;
    let tensor_len = info.byte_len();
    let end_in_file = shard.data_start + info.data_offsets.1;
    if end_in_file > file_len {
        return Err(Error::new(format!(
            "safetensors: {} is truncated: {name} ends at byte {end_in_file} but the file is {file_len} bytes",
            path.display()
        )));
    }
    let start = start.min(tensor_len);
    let want = if len == u64::MAX {
        tensor_len - start
    } else {
        len.min(tensor_len - start)
    };
    // Read straight into fresh capacity: no zero fill of a buffer the read overwrites.
    let mut buf = Vec::with_capacity(want as usize);
    let mut file = File::open(path)
        .map_err(|e| Error::new(format!("safetensors: open {}: {e}", path.display())))?;
    file.seek(SeekFrom::Start(
        shard.data_start + info.data_offsets.0 + start,
    ))
    .map_err(|e| Error::new(format!("safetensors: seek {}: {e}", path.display())))?;
    (&mut file)
        .take(want)
        .read_to_end(&mut buf)
        .map_err(|e| Error::new(format!("safetensors: read {name} from {}: {e}", path.display())))?;
    if buf.len() as u64 != want {
        return Err(Error::new(format!(
            "safetensors: short read of {name} from {}: {} of {want} bytes",
            path.display(),
            buf.len()
        )));
    }
    Ok(buf)
}

/// Read the whole data region of one tensor.
pub fn read_tensor_bytes(path: &Path, name: &str) -> Result<Vec<u8>> {
    read_tensor_range(path, name, 0, u64::MAX)
}

/// `model.safetensors.index.json`. `total_size` lives under `metadata` in the
/// canonical writer but is also accepted at the top level.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SafetensorsIndex {
    pub weight_map: BTreeMap<String, String>,
    pub total_size: u64,
}

impl SafetensorsIndex {
    /// Distinct shard file names referenced by the weight map, sorted.
    pub fn shard_files(&self) -> Vec<&str> {
        self.weight_map
            .values()
            .map(String::as_str)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }
}

/// Load and parse an `index.json` from disk.
pub fn load_index(path: &Path) -> Result<SafetensorsIndex> {
    let bytes = std::fs::read(path)
        .map_err(|e| Error::new(format!("safetensors: read index {}: {e}", path.display())))?;
    parse_index(&bytes)
}

/// Parse `index.json` bytes.
pub fn parse_index(bytes: &[u8]) -> Result<SafetensorsIndex> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|e| Error::new(format!("safetensors: index JSON is invalid: {e}")))?;
    let object = value
        .as_object()
        .ok_or_else(|| Error::new("safetensors: index JSON is not an object"))?;
    let raw_map = object
        .get("weight_map")
        .ok_or_else(|| Error::new("safetensors: index has no weight_map"))?;
    let mut weight_map = BTreeMap::new();
    for (name, file) in raw_map
        .as_object()
        .ok_or_else(|| Error::new("safetensors: index weight_map is not an object"))?
    {
        let file = file.as_str().ok_or_else(|| {
            Error::new(format!("safetensors: index weight_map[{name}] is not a shard file name"))
        })?;
        weight_map.insert(name.clone(), file.to_string());
    }
    let total_size = object
        .get("total_size")
        .and_then(|v| v.as_u64())
        .or_else(|| {
            object
                .get("metadata")
                .and_then(|m| m.get("total_size"))
                .and_then(|v| v.as_u64())
        })
        .unwrap_or(0);
    Ok(SafetensorsIndex {
        weight_map,
        total_size,
    })
}

/// The merged header view of a checkpoint directory.
#[derive(Debug, Clone, Default)]
pub struct MergedStore {
    pub tensors: BTreeMap<String, TensorInfo>,
    /// Shard file name -> tensor names it declares.
    pub per_shard: BTreeMap<String, Vec<String>>,
    /// Shards referenced by the index but absent from disk (empty when the
    /// checkpoint is complete).
    pub missing_shards: Vec<String>,
    /// Shards whose header was read, in file order.
    pub read_shards: Vec<String>,
}

impl MergedStore {
    pub fn is_complete(&self) -> bool {
        self.missing_shards.is_empty()
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Total declared bytes of every tensor whose dtype this build can size.
    pub fn declared_bytes(&self) -> u64 {
        self.tensors.values().filter_map(|t| t.expected_byte_len()).sum()
    }
}

/// Merge the headers of every shard referenced by `index` into one map.
///
/// A tensor defined by two shards is always a hard error. A shard that is not on
/// disk yet is recorded in [`MergedStore::missing_shards`] (the caller decides
/// whether a partial checkpoint is acceptable); when `require_all` is set it is
/// an error instead.
pub fn merge_shards(
    base_dir: &Path,
    index: &SafetensorsIndex,
    require_all: bool,
) -> Result<MergedStore> {
    let files = index.shard_files();
    let mut store = MergedStore::default();
    for file in files {
        let path = base_dir.join(file);
        if !path.is_file() {
            if require_all {
                return Err(Error::new(format!(
                    "safetensors: shard {file} is referenced by the index but absent from {}",
                    base_dir.display()
                )));
            }
            store.missing_shards.push(file.to_string());
            continue;
        }
        let shard = read_shard_header(&path)?;
        let mut names = Vec::with_capacity(shard.tensors.len());
        for (name, info) in shard.tensors {
            if store.tensors.insert(name.clone(), info).is_some() {
                return Err(Error::new(format!(
                    "safetensors: tensor {name} is defined by more than one shard ({file})"
                )));
            }
            names.push(name);
        }
        store.per_shard.insert(file.to_string(), names);
        store.read_shards.push(file.to_string());
    }
    Ok(store)
}

/// Check that the merged shard headers and the index weight_map describe the
/// same key set in both directions, returning the covered count.
///
/// Only meaningful for a complete store: a partial store is checked against the
/// subset of the index that its shards claim.
pub fn verify_index_count(index: &SafetensorsIndex, store: &MergedStore) -> Result<usize> {
    let mut expected = 0usize;
    let mut missing: Vec<&str> = Vec::new();
    for (name, file) in &index.weight_map {
        if store.missing_shards.iter().any(|m| m == file) {
            continue;
        }
        expected += 1;
        if !store.tensors.contains_key(name.as_str()) {
            missing.push(name.as_str());
        }
    }
    let mut extra: Vec<&str> = store
        .tensors
        .keys()
        .filter(|name| !index.weight_map.contains_key(name.as_str()))
        .map(String::as_str)
        .collect();
    if !missing.is_empty() || !extra.is_empty() {
        missing.sort_unstable();
        extra.sort_unstable();
        return Err(Error::new(format!(
            "safetensors: index/shard mismatch: {} weight_map keys missing from shards (first: {:?}); {} shard tensors absent from weight_map (first: {:?})",
            missing.len(),
            missing.iter().take(5).collect::<Vec<_>>(),
            extra.len(),
            extra.iter().take(5).collect::<Vec<_>>(),
        )));
    }
    Ok(expected)
}
