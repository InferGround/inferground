//! Minimal safetensors header reader.
//!
//! Layout: 8-byte little-endian header length, that many bytes of JSON, then the
//! tensor payload. Data offsets in the JSON are relative to the payload start.
//! Only the header is parsed here; payload bytes are never copied.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Element type as written in the safetensors header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    Bf16,
    F8E4M3,
    F8E5M2,
    /// UE8M0 block scale (one exponent byte per scale). Used by the FP8 path.
    F8E8M0,
    /// Signed byte. Routed-expert weights use this as a packed FP4 container.
    I8,
    I32,
    I64,
    U8,
    Other,
}

impl DType {
    pub fn parse(text: &str) -> Self {
        match text {
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::Bf16,
            "F8_E4M3" => Self::F8E4M3,
            "F8_E5M2" => Self::F8E5M2,
            "F8_E8M0" => Self::F8E8M0,
            "I8" => Self::I8,
            "I32" => Self::I32,
            "I64" => Self::I64,
            "U8" => Self::U8,
            _ => Self::Other,
        }
    }

    /// Byte width, or None for types this build does not know.
    pub fn size(self) -> Option<usize> {
        match self {
            Self::F32 | Self::I32 => Some(4),
            Self::F16 | Self::Bf16 => Some(2),
            Self::F8E4M3 | Self::F8E5M2 | Self::F8E8M0 | Self::I8 | Self::U8 => Some(1),
            Self::I64 => Some(8),
            Self::Other => None,
        }
    }
}

/// One tensor as described by a shard header.
#[derive(Debug, Clone)]
pub struct TensorEntry {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub begin: usize,
    pub end: usize,
}

impl TensorEntry {
    /// Number of elements implied by the shape.
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }
}

/// A parsed shard: header metadata plus where its payload starts.
#[derive(Debug)]
pub struct Shard {
    pub path: PathBuf,
    pub data_start: u64,
    pub tensors: BTreeMap<String, TensorEntry>,
}

/// Reads and parses the header of one safetensors file.
pub fn read_shard(path: &Path) -> Result<Shard, String> {
    let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut len_bytes = [0u8; 8];
    file.read_exact(&mut len_bytes)
        .map_err(|e| format!("read header length of {}: {e}", path.display()))?;
    let header_len = u64::from_le_bytes(len_bytes);
    if header_len == 0 || header_len > 64 * 1024 * 1024 {
        return Err(format!("implausible header length {header_len} in {}", path.display()));
    }
    let mut header = vec![0u8; header_len as usize];
    file.read_exact(&mut header)
        .map_err(|e| format!("read header of {}: {e}", path.display()))?;

    let json: serde_json::Value =
        serde_json::from_slice(&header).map_err(|e| format!("parse header of {}: {e}", path.display()))?;
    let object = json
        .as_object()
        .ok_or_else(|| format!("header of {} is not an object", path.display()))?;

    let mut tensors = BTreeMap::new();
    for (name, value) in object {
        if name == "__metadata__" {
            continue;
        }
        let dtype = value
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("tensor {name} has no dtype"))?;
        let shape = value
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("tensor {name} has no shape"))?
            .iter()
            .map(|v| v.as_u64().map(|n| n as usize).ok_or_else(|| format!("bad shape for {name}")))
            .collect::<Result<Vec<_>, _>>()?;
        let offsets = value
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("tensor {name} has no data_offsets"))?;
        if offsets.len() != 2 {
            return Err(format!("tensor {name} data_offsets must have two entries"));
        }
        let begin = offsets[0].as_u64().ok_or_else(|| format!("bad begin for {name}"))? as usize;
        let end = offsets[1].as_u64().ok_or_else(|| format!("bad end for {name}"))? as usize;
        if end < begin {
            return Err(format!("tensor {name} has end < begin"));
        }
        tensors.insert(
            name.clone(),
            TensorEntry { dtype: DType::parse(dtype), shape, begin, end },
        );
    }

    Ok(Shard { path: path.to_path_buf(), data_start: 8 + header_len, tensors })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_shard(dir: &Path, name: &str, header: &str, payload_len: usize) -> PathBuf {
        let path = dir.join(name);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend(std::iter::repeat(0u8).take(payload_len));
        let mut file = File::create(&path).unwrap();
        file.write_all(&bytes).unwrap();
        path
    }

    #[test]
    fn parses_tensor_metadata_and_offsets() {
        let dir = std::env::temp_dir().join(format!("dsv41f-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let header = r#"{"a":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"b":{"dtype":"BF16","shape":[4],"data_offsets":[24,32]}}"#;
        let path = write_shard(&dir, "model.safetensors", header, 32);
        let shard = read_shard(&path).unwrap();
        assert_eq!(shard.data_start, 8 + header.len() as u64);
        let a = &shard.tensors["a"];
        assert_eq!(a.dtype, DType::F32);
        assert_eq!(a.shape, vec![2, 3]);
        assert_eq!(a.elements(), 6);
        assert_eq!((a.begin, a.end), (0, 24));
        assert_eq!(shard.tensors["b"].dtype, DType::Bf16);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn parses_quantized_dtypes_used_by_v41f() {
        assert_eq!(DType::parse("F8_E8M0"), DType::F8E8M0);
        assert_eq!(DType::parse("F8_E8M0").size(), Some(1));
        assert_eq!(DType::parse("I8"), DType::I8);
        assert_eq!(DType::parse("I8").size(), Some(1));
        assert_eq!(DType::parse("BF16").size(), Some(2));
    }

    #[test]
    fn rejects_truncated_header() {
        let dir = std::env::temp_dir().join(format!("dsv41f-st-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.safetensors");
        std::fs::write(&path, [0u8; 4]).unwrap();
        assert!(read_shard(&path).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
