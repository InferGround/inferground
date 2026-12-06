//! Reads tensor payload bytes for one planned item.
//!
//! The plan decides what to read and where; this module only does bounds-checked
//! I/O and refuses when the declared byte range disagrees with the shape.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use crate::plan::Item;
use crate::safetensors::DType;

/// One tensor's bytes, still on the host.
#[derive(Debug)]
pub struct TensorData {
    pub internal: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

/// The byte count an item's shape and dtype imply.
///
/// The one definition both `load_item` and `load_item_into` validate against, so
/// a caller that reserves a destination from the shape and a caller that lets
/// `load_item` size its own vector cannot disagree.
pub fn item_bytes(item: &Item) -> Result<usize, String> {
    let width = item
        .dtype
        .size()
        .ok_or_else(|| format!("unknown dtype for {}", item.hf_name))?;
    Ok(item.shape.iter().product::<usize>() * width)
}

/// Reads one item exactly into `bytes`, validating the declared range against
/// shape and dtype.
///
/// The destination form exists for the MoE staging path, which writes the
/// checkpoint payload straight into the table the kernel consumes instead of
/// allocating a second vector and copying it there. Like [`load_item`], the read
/// either fills `bytes` completely or returns an error; a partial read is never
/// reported as success.
pub fn load_item_into(item: &Item, bytes: &mut [u8]) -> Result<(), String> {
    let expected = item_bytes(item)?;
    let declared = item.end.saturating_sub(item.begin);
    if declared != expected {
        return Err(format!(
            "{}: header declares {} bytes but shape implies {}",
            item.hf_name, declared, expected
        ));
    }
    if bytes.len() != expected {
        return Err(format!(
            "{}: destination is {} bytes but shape implies {}",
            item.hf_name,
            bytes.len(),
            expected
        ));
    }

    let mut file =
        File::open(&item.shard).map_err(|e| format!("open {}: {e}", item.shard.display()))?;
    // One definition of "where this tensor starts" for the whole crate: the seek
    // here and the shard plan's claimed range must not be two expressions that
    // can drift apart.
    let (start, _) = item.absolute_range();
    file.seek(SeekFrom::Start(start))
        .map_err(|e| format!("seek {}: {e}", item.shard.display()))?;
    file.read_exact(bytes)
        .map_err(|e| format!("read {}: {e}", item.hf_name))?;
    Ok(())
}

/// Reads one item exactly, validating the declared range against shape and dtype.
pub fn load_item(item: &Item) -> Result<TensorData, String> {
    let expected = item_bytes(item)?;
    let mut bytes = vec![0u8; expected];
    load_item_into(item, &mut bytes)?;

    Ok(TensorData { internal: item.internal.clone(), dtype: item.dtype, shape: item.shape.clone(), bytes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{build_plan, Spec};
    use std::io::Write;
    use std::path::{Path, PathBuf};

    fn synth(tag: &str, payload: &[u8]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dsv41f-load-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let header = r#"{"embed.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(payload);
        let path = dir.join("model.safetensors");
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&bytes).unwrap();
        dir
    }

    #[test]
    fn reads_the_declared_range_exactly() {
        let payload: Vec<u8> = (0u8..8).collect();
        let dir = synth("ok", &payload);
        let plan = build_plan(&dir, &Spec::for_layout(40, 3)).unwrap();
        let data = load_item(&plan.items[0]).unwrap();
        assert_eq!(data.bytes, payload);
        assert_eq!(data.dtype, DType::Bf16);
        assert_eq!(data.shape, vec![2, 2]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn reads_into_a_destination_and_refuses_the_wrong_length() {
        let payload: Vec<u8> = (0u8..8).collect();
        let dir = synth("into", &payload);
        let plan = build_plan(&dir, &Spec::for_layout(40, 3)).unwrap();
        let mut dst = vec![0u8; 8];
        load_item_into(&plan.items[0], &mut dst).unwrap();
        assert_eq!(dst, payload, "the in-place form must read the same bytes as load_item");
        let mut short = vec![0u8; 7];
        let err = load_item_into(&plan.items[0], &mut short).unwrap_err();
        assert!(err.contains("destination is 7 bytes"), "unexpected error: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_shape_and_range_disagreement() {
        let dir = synth("mismatch", &[0u8; 8]);
        let mut plan = build_plan(&dir, &Spec::for_layout(40, 3)).unwrap();
        plan.items[0].shape = vec![2, 3]; // implies 12 bytes, header says 8
        let err = load_item(&plan.items[0]).unwrap_err();
        assert!(err.contains("shape implies"), "unexpected error: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn truncation_is_reported() {
        let dir = synth("short", &[0u8; 4]); // header says 8
        let plan = build_plan(&dir, &Spec::for_layout(40, 3)).unwrap();
        assert!(load_item(&plan.items[0]).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[allow(dead_code)]
    fn _unused(_: &Path) {}
}
