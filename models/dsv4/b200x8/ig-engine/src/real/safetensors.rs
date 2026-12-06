//! F4.1 -- official safetensors parsing plus name/layout classification.
//!
//! Pure host: no CUDA, no unsafe, no tensor-byte work. This is the W0 layer
//! of the official-weights path:
//! read the 8-byte little-endian header length and the JSON tensor table of
//! every shard, parse model.safetensors.index.json, and classify the
//! official 0731 tensor names. Dequant, requant and expert repack land in
//! F4.2-F4.4 and are deliberately absent here.
#![allow(dead_code)] // staged: the F4.2 loader is the first non-test consumer.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use super::Result;

/// Reject header lengths above this before allocating. Real official 0731
/// shards carry roughly 1500 tensors, so their headers are a few hundred
/// KiB; a length near u64 max is corruption, not a checkpoint.
const MAX_HEADER_LEN: u64 = 256 * 1024 * 1024;

/// Frozen official-0731 census, taken from a Python probe of the 48 shard
/// headers. Any drift here means the checkpoint changed, so the
/// `official_0731_metadata_constants` test fails loudly (when it is given the
/// weights) instead of silently loading a different model.
pub const OFFICIAL_0731_SHARDS: usize = 48;
/// Index weight_map entries == merged header tensors (the W0 72317 gate).
pub const OFFICIAL_0731_TENSORS: usize = 72_317;
/// index.json metadata.total_size in bytes.
pub const OFFICIAL_0731_TOTAL_SIZE: u64 = 166_878_536_440;
/// Dense FP8 weights that carry a 128x128 E8M0 scale, as the Python probe
/// counts them: the `mtp.*` dense scales included.
pub const OFFICIAL_0731_DENSE_SCALE: usize = 390;
/// The `mtp.*` dense FP8 weights among them; the Rust census classifies every
/// `mtp.*` tensor as MTP, so its dense-scale count is 390 - 25 = 365.
pub const OFFICIAL_0731_MTP_DENSE_SCALE: usize = 25;
/// Routed experts that carry a per-32 E8M0 scale, as the Python probe counts
/// them: the `mtp.*` experts included.
pub const OFFICIAL_0731_EXPERT_SCALE: usize = 35_328;
/// The `mtp.*` routed-expert scales among them (`mtp.N.ffn.experts.N.wN.scale`
/// in the index); the Rust census counts 35_328 - 2_304 = 33_024.
pub const OFFICIAL_0731_MTP_EXPERT_SCALE: usize = 2_304;
/// Tensors whose name starts with `mtp.` (skipped by the main loader).
pub const OFFICIAL_0731_MTP_KEYS: usize = 4_705;
/// dtype histogram, ordered as the Python probe prints it.
pub const OFFICIAL_0731_DTYPE_HISTOGRAM: &[(&str, usize)] = &[
    ("BF16", 445),
    ("F32", 433),
    ("F8_E4M3", 390),
    ("F8_E8M0", 35_718),
    ("I64", 3),
    ("I8", 35_328),
];

/// A safetensors dtype token. Unknown tokens are preserved verbatim in
/// Other so a probe can print an honest histogram instead of failing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    F8E4M3,
    F8E8M0,
    I8,
    I64,
    U8,
    U32,
    Bool,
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
            "I64" => Dtype::I64,
            "U8" => Dtype::U8,
            "U32" => Dtype::U32,
            "BOOL" | "Bool" => Dtype::Bool,
            other => Dtype::Other(other.to_string()),
        }
    }

    /// The token as it appears in the header (round-trips Other).
    pub fn name(&self) -> &str {
        match self {
            Dtype::F32 => "F32",
            Dtype::F16 => "F16",
            Dtype::BF16 => "BF16",
            Dtype::F8E4M3 => "F8_E4M3",
            Dtype::F8E8M0 => "F8_E8M0",
            Dtype::I8 => "I8",
            Dtype::I64 => "I64",
            Dtype::U8 => "U8",
            Dtype::U32 => "U32",
            Dtype::Bool => "BOOL",
            Dtype::Other(s) => s.as_str(),
        }
    }
}

impl fmt::Display for Dtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl<'de> serde::Deserialize<'de> for Dtype {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct DtypeVisitor;
        impl<'de> serde::de::Visitor<'de> for DtypeVisitor {
            type Value = Dtype;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a safetensors dtype string")
            }

            fn visit_str<E>(self, token: &str) -> std::result::Result<Dtype, E>
            where
                E: serde::de::Error,
            {
                Ok(Dtype::from_token(token))
            }

            fn visit_string<E>(self, token: String) -> std::result::Result<Dtype, E>
            where
                E: serde::de::Error,
            {
                Ok(Dtype::from_token(&token))
            }
        }
        deserializer.deserialize_str(DtypeVisitor)
    }
}

/// One tensor header entry. Offsets are relative to the start of the data
/// region (immediately after the JSON header), as safetensors defines.
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
pub struct TensorInfo {
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub data_offsets: (u64, u64),
}

impl TensorInfo {
    /// Number of logical elements; an empty shape is a scalar (numel 1).
    pub fn numel(&self) -> u64 {
        self.shape.iter().copied().product()
    }
}

/// A parsed shard header plus the absolute offset where data begins.
#[derive(Debug, Clone, PartialEq)]
pub struct Shard {
    pub tensors: HashMap<String, TensorInfo>,
    /// 8 + header_len.
    pub data_start: u64,
}

fn check_header_len(header_len: u64, available: u64) -> Result<u64> {
    if header_len > MAX_HEADER_LEN {
        return Err(format!(
            "safetensors: header length {header_len} exceeds the {MAX_HEADER_LEN}-byte cap"
        )
        .into());
    }
    if header_len > available {
        return Err(format!(
            "safetensors: header length {header_len} runs past the {available} available bytes"
        )
        .into());
    }
    Ok(header_len)
}

/// Parse a header buffer: u64 LE header_len, then that many bytes of UTF-8
/// JSON mapping tensor name to {dtype, shape, data_offsets}. The optional
/// "__metadata__" entry is skipped.
pub fn parse_shard_header(bytes: &[u8]) -> Result<Shard> {
    if bytes.len() < 8 {
        return Err(format!(
            "safetensors: {} bytes is shorter than the 8-byte header length field",
            bytes.len()
        )
        .into());
    }
    let mut len_field = [0u8; 8];
    len_field.copy_from_slice(&bytes[..8]);
    let header_len = u64::from_le_bytes(len_field);
    if header_len == 0 {
        return Err("safetensors: header length is zero".to_string().into());
    }
    let header_len = check_header_len(header_len, (bytes.len() - 8) as u64)?;
    let data_start = 8 + header_len;
    let value: serde_json::Value = serde_json::from_slice(&bytes[8..data_start as usize])
        .map_err(|e| format!("safetensors: header JSON is invalid: {e}"))?;
    let object = value
        .as_object()
        .ok_or_else(|| "safetensors: header JSON is not an object".to_string())?;
    let mut tensors = HashMap::with_capacity(object.len());
    for (name, raw) in object {
        if name == "__metadata__" {
            continue;
        }
        let info: TensorInfo = serde_json::from_value(raw.clone())
            .map_err(|e| format!("safetensors: tensor {name} header is invalid: {e}"))?;
        tensors.insert(name.clone(), info);
    }
    Ok(Shard { tensors, data_start })
}

/// Read only the header of one shard file (8 + header_len bytes); the data
/// region is never touched.
pub fn read_shard_header(path: &Path) -> Result<Shard> {
    let mut file =
        File::open(path).map_err(|e| format!("safetensors: open {}: {e}", path.display()))?;
    let file_len = file.metadata().map(|m| m.len()).unwrap_or(u64::MAX);
    let mut len_field = [0u8; 8];
    file.read_exact(&mut len_field)
        .map_err(|e| format!("safetensors: read header length from {}: {e}", path.display()))?;
    let header_len = u64::from_le_bytes(len_field);
    if header_len == 0 {
        return Err(format!("safetensors: {} has a zero-length header", path.display()).into());
    }
    let header_len = check_header_len(header_len, file_len.saturating_sub(8))?;
    let mut buf = vec![0u8; 8 + header_len as usize];
    buf[..8].copy_from_slice(&len_field);
    file.read_exact(&mut buf[8..])
        .map_err(|e| format!("safetensors: read header from {}: {e}", path.display()))?;
    parse_shard_header(&buf)
}

/// model.safetensors.index.json. total_size lives under metadata in the
/// canonical writer but is also accepted at the top level.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SafetensorsIndex {
    pub weight_map: HashMap<String, String>,
    pub total_size: u64,
}

impl SafetensorsIndex {
    /// Distinct shard file names referenced by the weight map, sorted.
    pub fn shard_files(&self) -> Vec<&str> {
        let mut files: Vec<&str> = self.weight_map.values().map(String::as_str).collect();
        files.sort_unstable();
        files.dedup();
        files
    }
}

/// Load and parse an index.json from disk.
pub fn load_index(path: &Path) -> Result<SafetensorsIndex> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("safetensors: read index {}: {e}", path.display()))?;
    parse_index(&bytes)
}

/// Parse index.json bytes.
pub fn parse_index(bytes: &[u8]) -> Result<SafetensorsIndex> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|e| format!("safetensors: index JSON is invalid: {e}"))?;
    let object = value
        .as_object()
        .ok_or_else(|| "safetensors: index JSON is not an object".to_string())?;
    let raw_map = object
        .get("weight_map")
        .ok_or_else(|| "safetensors: index has no weight_map".to_string())?;
    let weight_map: HashMap<String, String> = serde_json::from_value(raw_map.clone())
        .map_err(|e| format!("safetensors: index weight_map is invalid: {e}"))?;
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

/// Merge the headers of every shard referenced by the weight map into one
/// name -> TensorInfo map. Only the header prefix of each shard is read.
/// A tensor defined by two shards is a hard error.
pub fn merge_shards(
    base_dir: &Path,
    weight_map: &HashMap<String, String>,
) -> Result<HashMap<String, TensorInfo>> {
    let mut files: Vec<&str> = weight_map.values().map(String::as_str).collect();
    files.sort_unstable();
    files.dedup();
    let mut merged: HashMap<String, TensorInfo> = HashMap::new();
    for file in files {
        let shard = read_shard_header(&base_dir.join(file))?;
        for (name, info) in shard.tensors {
            if merged.insert(name.clone(), info).is_some() {
                return Err(format!(
                    "safetensors: tensor {name} is defined by more than one shard ({file})"
                )
                .into());
            }
        }
    }
    Ok(merged)
}

/// Check that the merged shard headers and the index weight_map describe the
/// same key set in both directions, and return the coverage count (the W0
/// 72317/72317 gate). Missing or extra keys are an error with a sample.
pub fn verify_index_count(
    index: &SafetensorsIndex,
    shards: &HashMap<String, TensorInfo>,
) -> Result<usize> {
    let mut missing: Vec<&str> = index
        .weight_map
        .keys()
        .filter(|name| !shards.contains_key(name.as_str()))
        .map(String::as_str)
        .collect();
    let mut extra: Vec<&str> = shards
        .keys()
        .filter(|name| !index.weight_map.contains_key(name.as_str()))
        .map(String::as_str)
        .collect();
    if !missing.is_empty() || !extra.is_empty() {
        missing.sort_unstable();
        extra.sort_unstable();
        return Err(format!(
            "safetensors: index/shard mismatch: {} weight_map keys missing from shards (first: {:?}); {} shard tensors absent from weight_map (first: {:?})",
            missing.len(),
            missing.iter().take(5).collect::<Vec<_>>(),
            extra.len(),
            extra.iter().take(5).collect::<Vec<_>>(),
        )
        .into());
    }
    Ok(index.weight_map.len())
}

/// Coarse tensor family of an official tensor name. This only classifies --
/// it never converts values. F4.2-F4.4 attach the dequant/repack step per
/// class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorClass {
    /// Dense block-quantized linear (official FP8 E4M3), optionally its E8M0
    /// scale tensor.
    DenseFp8 { scale: bool },
    /// Routed expert tensor: the packed MXFP4 weight (I8) and/or its E8M0
    /// per-32-group scale.
    RoutedExpert { packed: bool, scale: bool },
    Norm,
    Embed,
    LmHead,
    Gate,
    Hc,
    Sink,
    Tid2Eid,
    /// DSpark / MTP block. F4 parses and classifies it but does not consume
    /// it; MTP semantics belong to F5.
    Mtp,
    Other,
}

fn is_scale_name(name: &str) -> bool {
    name.ends_with(".scale") || name.ends_with(".weight_scale")
}

fn is_hc_name(name: &str) -> bool {
    name.contains("hc_attn_") || name.contains("hc_ffn_") || name.starts_with("hc_head_")
}

fn is_norm_name(name: &str) -> bool {
    name.ends_with("_norm.weight") || name.ends_with(".norm.weight")
}

/// Classify an official tensor name. Rules follow the F4.0 inventory:
/// mtp.* -> Mtp, embed/head/norm roots, hc_*, attn_sink, gate*, tid2eid,
/// routed experts (.ffn.experts.N.w1|w2|w3 .weight|.scale), everything else
/// carrying a linear weight/scale is a dense block-quantized weight.
pub fn classify(name: &str) -> TensorClass {
    if name.starts_with("mtp.") {
        return TensorClass::Mtp;
    }
    match name {
        "embed.weight" => return TensorClass::Embed,
        "head.weight" => return TensorClass::LmHead,
        "norm.weight" => return TensorClass::Norm,
        _ => {}
    }
    if is_hc_name(name) {
        return TensorClass::Hc;
    }
    if name.ends_with("tid2eid") {
        return TensorClass::Tid2Eid;
    }
    if name.ends_with("attn_sink") {
        return TensorClass::Sink;
    }
    if name.contains(".ffn.experts.") {
        if name.ends_with(".weight") {
            return TensorClass::RoutedExpert {
                packed: true,
                scale: false,
            };
        }
        if is_scale_name(name) {
            return TensorClass::RoutedExpert {
                packed: false,
                scale: true,
            };
        }
        return TensorClass::RoutedExpert {
            packed: false,
            scale: false,
        };
    }
    if name.ends_with(".gate.weight") || name.ends_with(".gate.bias") {
        return TensorClass::Gate;
    }
    if is_norm_name(name) {
        return TensorClass::Norm;
    }
    if name.ends_with(".weight") {
        return TensorClass::DenseFp8 { scale: false };
    }
    if is_scale_name(name) {
        return TensorClass::DenseFp8 { scale: true };
    }
    TensorClass::Other
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn synthetic_shard(header: &str, data: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(8 + header.len() + data.len());
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        bytes
    }

    fn scratch_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock before epoch")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ig-f4-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        dir
    }

    #[test]
    fn parses_header_offsets_and_data_start() {
        let header = r#"{"a.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#;
        let bytes = synthetic_shard(header, &[0u8; 24]);
        let shard = parse_shard_header(&bytes).expect("parse");
        assert_eq!(shard.data_start, 8 + header.len() as u64);
        let a = &shard.tensors["a.weight"];
        assert_eq!(a.dtype, Dtype::F32);
        assert_eq!(a.shape, vec![2, 3]);
        assert_eq!(a.data_offsets, (0, 24));
        assert_eq!(a.numel(), 6);
        assert_eq!(shard.tensors.len(), 1);
    }

    #[test]
    fn skips_metadata_entry() {
        let header =
            r#"{"__metadata__":{"format":"pt"},"b":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}}"#;
        let bytes = synthetic_shard(header, &[0u8; 8]);
        let shard = parse_shard_header(&bytes).expect("parse");
        assert!(!shard.tensors.contains_key("__metadata__"));
        assert_eq!(shard.tensors.len(), 1);
        assert_eq!(shard.tensors["b"].dtype, Dtype::BF16);
    }

    #[test]
    fn rejects_header_len_past_buffer() {
        let mut bytes = 1_000_000u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        let err = parse_shard_header(&bytes).unwrap_err();
        assert!(err.to_string().contains("runs past"), "{err}");
    }

    #[test]
    fn rejects_oversized_header_len() {
        let mut bytes = (MAX_HEADER_LEN + 1).to_le_bytes().to_vec();
        bytes.extend_from_slice(&[0u8; 16]);
        let err = parse_shard_header(&bytes).unwrap_err();
        assert!(err.to_string().contains("cap"), "{err}");
    }

    #[test]
    fn rejects_short_buffer() {
        let err = parse_shard_header(&[1, 2, 3]).unwrap_err();
        assert!(err.to_string().contains("8-byte"), "{err}");
    }

    #[test]
    fn unknown_dtype_maps_to_other() {
        let header = r#"{"x":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}}"#;
        let bytes = synthetic_shard(header, &[0u8; 8]);
        let shard = parse_shard_header(&bytes).expect("parse");
        assert_eq!(shard.tensors["x"].dtype, Dtype::Other("F64".to_string()));
        assert_eq!(shard.tensors["x"].dtype.name(), "F64");
    }

    #[test]
    fn load_index_reads_weight_map_and_metadata_total_size() {
        let dir = scratch_dir("index");
        let path = dir.join("model.safetensors.index.json");
        std::fs::write(
            &path,
            r#"{"metadata":{"total_size":123},"weight_map":{"a":"s1.safetensors","b":"s2.safetensors"}}"#,
        )
        .expect("write index");
        let index = load_index(&path).expect("load index");
        assert_eq!(index.total_size, 123);
        assert_eq!(index.weight_map.len(), 2);
        assert_eq!(index.weight_map["a"], "s1.safetensors");
        assert_eq!(index.shard_files(), vec!["s1.safetensors", "s2.safetensors"]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn load_index_accepts_top_level_total_size() {
        let dir = scratch_dir("index-top");
        let path = dir.join("model.safetensors.index.json");
        std::fs::write(&path, r#"{"total_size":7,"weight_map":{"a":"s1.safetensors"}}"#)
            .expect("write index");
        let index = load_index(&path).expect("load index");
        assert_eq!(index.total_size, 7);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn merge_shards_merges_and_verifies() {
        let dir = scratch_dir("merge");
        let s1 = synthetic_shard(
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            &[0u8; 4],
        );
        let s2 = synthetic_shard(
            r#"{"b":{"dtype":"I8","shape":[2],"data_offsets":[0,2]}}"#,
            &[0u8; 2],
        );
        std::fs::write(dir.join("s1.safetensors"), &s1).unwrap();
        std::fs::write(dir.join("s2.safetensors"), &s2).unwrap();
        let weight_map = HashMap::from([
            ("a".to_string(), "s1.safetensors".to_string()),
            ("b".to_string(), "s2.safetensors".to_string()),
        ]);
        let merged = merge_shards(&dir, &weight_map).expect("merge");
        assert_eq!(merged.len(), 2);
        assert_eq!(merged["b"].dtype, Dtype::I8);
        let index = SafetensorsIndex {
            weight_map,
            total_size: 6,
        };
        assert_eq!(verify_index_count(&index, &merged).expect("verify"), 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn merge_shards_rejects_duplicate_tensor() {
        let dir = scratch_dir("dup");
        let s1 = synthetic_shard(
            r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            &[0u8; 4],
        );
        let s2 = synthetic_shard(
            r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            &[0u8; 4],
        );
        std::fs::write(dir.join("s1.safetensors"), &s1).unwrap();
        std::fs::write(dir.join("s2.safetensors"), &s2).unwrap();
        let weight_map = HashMap::from([
            ("x".to_string(), "s1.safetensors".to_string()),
            ("y".to_string(), "s2.safetensors".to_string()),
        ]);
        let err = merge_shards(&dir, &weight_map).unwrap_err();
        assert!(err.to_string().contains("more than one shard"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn verify_index_count_reports_missing_and_extra() {
        let mut shards = HashMap::new();
        shards.insert(
            "only_shard".to_string(),
            TensorInfo {
                dtype: Dtype::F32,
                shape: vec![1],
                data_offsets: (0, 4),
            },
        );
        let index = SafetensorsIndex {
            weight_map: HashMap::from([("only_index".to_string(), "s.safetensors".to_string())]),
            total_size: 0,
        };
        let err = verify_index_count(&index, &shards).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("1 weight_map keys missing"), "{msg}");
        assert!(msg.contains("1 shard tensors absent"), "{msg}");
    }

    #[test]
    fn classify_official_names() {
        let cases: &[(&str, TensorClass)] = &[
            ("embed.weight", TensorClass::Embed),
            ("head.weight", TensorClass::LmHead),
            ("norm.weight", TensorClass::Norm),
            ("hc_head_fn", TensorClass::Hc),
            ("hc_head_base", TensorClass::Hc),
            ("hc_head_scale", TensorClass::Hc),
            ("layers.0.attn_norm.weight", TensorClass::Norm),
            ("layers.0.ffn_norm.weight", TensorClass::Norm),
            ("layers.0.attn.q_norm.weight", TensorClass::Norm),
            ("layers.0.attn.kv_norm.weight", TensorClass::Norm),
            ("layers.0.attn.compressor.norm.weight", TensorClass::Norm),
            (
                "layers.0.attn.indexer.compressor.norm.weight",
                TensorClass::Norm,
            ),
            ("layers.0.ffn.gate.weight", TensorClass::Gate),
            ("layers.0.ffn.gate.bias", TensorClass::Gate),
            ("layers.0.ffn.gate.tid2eid", TensorClass::Tid2Eid),
            ("layers.0.attn.attn_sink", TensorClass::Sink),
            (
                "layers.0.attn.wq_a.weight",
                TensorClass::DenseFp8 { scale: false },
            ),
            (
                "layers.0.attn.wq_a.scale",
                TensorClass::DenseFp8 { scale: true },
            ),
            (
                "layers.0.attn.wo_b.weight",
                TensorClass::DenseFp8 { scale: false },
            ),
            (
                "layers.0.attn.compressor.wkv.weight",
                TensorClass::DenseFp8 { scale: false },
            ),
            (
                "layers.0.attn.indexer.weights_proj.weight",
                TensorClass::DenseFp8 { scale: false },
            ),
            (
                "layers.0.ffn.shared_experts.w1.weight",
                TensorClass::DenseFp8 { scale: false },
            ),
            (
                "layers.0.ffn.shared_experts.w3.scale",
                TensorClass::DenseFp8 { scale: true },
            ),
            (
                "layers.0.ffn.experts.3.w1.weight",
                TensorClass::RoutedExpert {
                    packed: true,
                    scale: false,
                },
            ),
            (
                "layers.0.ffn.experts.3.w2.scale",
                TensorClass::RoutedExpert {
                    packed: false,
                    scale: true,
                },
            ),
            (
                "layers.12.ffn.experts.255.w3.weight_scale",
                TensorClass::RoutedExpert {
                    packed: false,
                    scale: true,
                },
            ),
            ("layers.0.hc_attn_fn", TensorClass::Hc),
            ("layers.0.hc_ffn_scale", TensorClass::Hc),
            ("mtp.0.ffn.experts.0.w1.weight", TensorClass::Mtp),
            ("mtp.2.confidence_head.weight", TensorClass::Mtp),
            ("layers.0.attn.compressor.ape", TensorClass::Other),
            ("totally.unknown", TensorClass::Other),
        ];
        for (name, want) in cases {
            assert_eq!(classify(name), *want, "classify({name})");
        }
    }

    /// Real official-0731 W0 probe. It needs the 48 shard headers plus
    /// index.json on disk (fetch headers only; the data region is never read)
    /// and passes with SKIP_NO_WEIGHTS when IG_F4_HEADER_DIR is unset. Usage:
    ///   IG_F4_HEADER_DIR=/path cargo test -p ig-engine probe_real_official_headers -- --nocapture
    #[test]
    fn probe_real_official_headers() {
        let Some(dir) = std::env::var_os("IG_F4_HEADER_DIR").map(PathBuf::from) else {
            println!("SKIP_NO_WEIGHTS: IG_F4_HEADER_DIR is unset");
            return;
        };
        let index =
            load_index(&dir.join("model.safetensors.index.json")).expect("load index.json");
        println!(
            "shards={} keys={} total_size={}",
            index.shard_files().len(),
            index.weight_map.len(),
            index.total_size
        );
        let shards = merge_shards(&dir, &index.weight_map).expect("merge shard headers");
        let coverage = verify_index_count(&index, &shards).expect("verify index coverage");
        println!("coverage={coverage}/{}", index.weight_map.len());

        let mut dtypes: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
        let mut classes: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();
        for (name, info) in &shards {
            *dtypes.entry(info.dtype.name()).or_default() += 1;
            *classes.entry(format!("{:?}", classify(name))).or_default() += 1;
        }
        for (dtype, count) in dtypes {
            println!("DTYPE {dtype} {count}");
        }
        for (class, count) in classes {
            println!("CLASS {count} {class}");
        }

        const REPS: &[&str] = &[
            "embed.weight",
            "head.weight",
            "norm.weight",
            "hc_head_fn",
            "hc_head_base",
            "layers.0.attn.wq_a.weight",
            "layers.0.attn.wq_a.scale",
            "layers.0.attn.wo_a.weight",
            "layers.0.ffn.experts.0.w1.weight",
            "layers.0.ffn.experts.0.w1.scale",
            "layers.0.ffn.experts.0.w2.weight",
            "layers.0.ffn.gate.weight",
            "layers.0.ffn.gate.tid2eid",
            "layers.0.attn.attn_sink",
            "layers.0.hc_attn_fn",
        ];
        for key in REPS {
            match shards.get(*key) {
                Some(info) => println!("REP {key} {} {:?}", info.dtype, info.shape),
                None => println!("REP {key} MISSING"),
            }
        }
    }

    fn official_dtype_histogram() -> std::collections::BTreeMap<String, usize> {
        OFFICIAL_0731_DTYPE_HISTOGRAM
            .iter()
            .map(|(k, v)| (k.to_string(), *v))
            .collect()
    }

    /// The official-0731 census frozen in the constants above, re-derived from
    /// the shard headers of the checkpoint in IG_F4_WEIGHTS_DIR. Without that
    /// variable, or without an index in the directory, the test prints
    /// SKIP_NO_WEIGHTS and passes; it reads nothing else.
    #[test]
    fn official_0731_metadata_constants() {
        // Only an explicit weights directory: public CI has none and skips.
        let Some(dir) = std::env::var_os("IG_F4_WEIGHTS_DIR").map(PathBuf::from) else {
            println!("SKIP_NO_WEIGHTS: IG_F4_WEIGHTS_DIR is unset");
            return;
        };
        if !dir.join("model.safetensors.index.json").is_file() {
            println!("SKIP_NO_WEIGHTS: {} not found", dir.display());
            return;
        }
        let (ckpt, census) =
            super::super::load_safetensors_dir(&dir).expect("load official checkpoint");
        assert_eq!(ckpt.shard_count(), OFFICIAL_0731_SHARDS, "shard count");
        assert_eq!(ckpt.tensor_count(), OFFICIAL_0731_TENSORS, "tensor count");
        assert_eq!(
            ckpt.verify().expect("verify"),
            OFFICIAL_0731_TENSORS,
            "index coverage"
        );
        assert_eq!(census.mtp, OFFICIAL_0731_MTP_KEYS, "mtp count");
        assert_eq!(
            census.dense_scale_ok,
            OFFICIAL_0731_DENSE_SCALE - OFFICIAL_0731_MTP_DENSE_SCALE,
            "dense scale count (non-MTP)"
        );
        assert_eq!(
            census.expert_scale_ok,
            OFFICIAL_0731_EXPERT_SCALE - OFFICIAL_0731_MTP_EXPERT_SCALE,
            "expert scale count (non-MTP)"
        );
        assert!(
            census.unsupported_dtype.is_empty(),
            "{:?}",
            census.unsupported_dtype
        );
        assert_eq!(census.dtype_histogram, official_dtype_histogram());
        println!(
            "official-0731 W0: {}/{} tensors, {} shards, mtp {}, dense scale {}, expert scale {}",
            census.coverage,
            ckpt.tensor_count(),
            ckpt.shard_count(),
            census.mtp,
            census.dense_scale_ok,
            census.expert_scale_ok
        );
    }
}
