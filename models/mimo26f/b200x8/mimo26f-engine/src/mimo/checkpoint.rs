//! Read access to the MiMo-V2.6-Flash checkpoint (read only): tensors by name through
//! `model.safetensors.index.json`, whole or by rows.

use std::ffi::c_void;
use std::path::{Path, PathBuf};

use super::load::Fp8Blocked;
use super::num::Sha256;
use crate::weights::safetensors::{load_index, read_shard_header, read_tensor_range, Dtype, SafetensorsIndex, TensorInfo};
use crate::{Error, Result};

pub struct Checkpoint {
    dir: PathBuf,
    index: SafetensorsIndex,
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Self> {
        let index = load_index(&dir.join("model.safetensors.index.json"))?;
        Ok(Self { dir: dir.to_path_buf(), index })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn shard(&self, name: &str) -> Result<PathBuf> {
        let file = self
            .index
            .weight_map
            .get(name)
            .ok_or_else(|| Error::new(format!("checkpoint: {name} is not in the index")))?;
        Ok(self.dir.join(file))
    }

    pub fn info(&self, name: &str) -> Result<TensorInfo> {
        let shard = read_shard_header(&self.shard(name)?)?;
        shard.tensors.get(name).cloned().ok_or_else(|| Error::new(format!("checkpoint: shard lacks {name}")))
    }

    /// The whole tensor, checked against the expected dtype and shape.
    pub fn bytes(&self, name: &str, dtype: Dtype, shape: &[u64]) -> Result<Vec<u8>> {
        let info = self.info(name)?;
        if info.dtype != dtype || info.shape != shape {
            return Err(Error::new(format!(
                "checkpoint: {name} is {} {:?}, expected {} {:?}",
                info.dtype, info.shape, dtype, shape
            )));
        }
        read_tensor_range(&self.shard(name)?, name, 0, u64::MAX)
    }

    /// Rows `[start, start + count)` of a 2-D tensor.
    pub fn rows(&self, name: &str, start: u64, count: u64) -> Result<Vec<u8>> {
        let info = self.info(name)?;
        let (rows, _) = info.shape_2d().ok_or_else(|| Error::new(format!("checkpoint: {name} is not 2-D")))?;
        if start + count > rows as u64 {
            return Err(Error::new(format!("checkpoint: rows {start}+{count} beyond {name} ({rows} rows)")));
        }
        let row_bytes = info.byte_len() / rows as u64;
        read_tensor_range(&self.shard(name)?, name, start * row_bytes, count * row_bytes)
    }

    /// The whole tensor, mapped read only: every process that maps it reads the one copy in the page cache.
    pub fn map(&self, name: &str) -> Result<MappedTensor> {
        let path = self.shard(name)?;
        let shard = read_shard_header(&path)?;
        let info = shard.tensors.get(name).ok_or_else(|| Error::new(format!("checkpoint: shard lacks {name}")))?;
        MappedTensor::open(&path, shard.data_start + info.data_offsets.0, info.byte_len())
    }

    /// A block-FP8 linear: `<prefix>.weight` e4m3 `[n, k]` and `<prefix>.weight_scale_inv` f32.
    pub fn fp8(&self, prefix: &str, n: usize, k: usize) -> Result<Fp8Blocked> {
        let w = self.bytes(&format!("{prefix}.weight"), Dtype::F8E4M3, &[n as u64, k as u64])?;
        let sname = format!("{prefix}.weight_scale_inv");
        let sinfo = self.info(&sname)?;
        let srows = *sinfo.shape.first().ok_or_else(|| Error::new(format!("checkpoint: {sname} has no shape")))? as usize;
        let s = self.bytes(&sname, Dtype::F32, &[srows as u64, (k / 128) as u64])?;
        Ok(Fp8Blocked::from_bytes(n, k, w, &s, srows))
    }

    /// bf16 tensor as bits.
    pub fn bf16(&self, name: &str, shape: &[u64]) -> Result<Vec<u16>> {
        let b = self.bytes(name, Dtype::BF16, shape)?;
        Ok(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }

    /// SHA-256 of a tensor's stored bytes.
    pub fn sha256(&self, name: &str) -> Result<String> {
        let bytes = read_tensor_range(&self.shard(name)?, name, 0, u64::MAX)?;
        let mut h = Sha256::new();
        h.update(&bytes);
        Ok(h.finish_hex())
    }
}

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

const PROT_READ: i32 = 1;
const MAP_SHARED: i32 = 1;
/// Linux: the mapping's pages are read in before `mmap` returns.
const MAP_POPULATE: i32 = 0x8000;
/// Mappings start on this file offset's multiples (a multiple of every page size in use).
const MAP_ALIGN: u64 = 1 << 16;

/// Bytes of a weight file, mapped read only and read in ([`Checkpoint::map`]).
pub struct MappedTensor {
    base: *mut c_void,
    map_len: usize,
    lead: usize,
    len: usize,
}

// The mapping is read only, and the checkpoint's files do not change while it is open.
unsafe impl Send for MappedTensor {}
unsafe impl Sync for MappedTensor {}

impl MappedTensor {
    /// Maps `[start, start + len)` of `path`. A file that does not hold the range is refused: touching a mapped
    /// page past a file's end kills the process.
    fn open(path: &Path, start: u64, len: u64) -> Result<MappedTensor> {
        use std::os::fd::AsRawFd;
        let e = |m: String| Error::new(format!("checkpoint: map {}: {m}", path.display()));
        let file = std::fs::File::open(path).map_err(|x| e(x.to_string()))?;
        let size = file.metadata().map_err(|x| e(x.to_string()))?.len();
        let end = start.checked_add(len).filter(|&n| n <= size && len > 0);
        let end = end.ok_or_else(|| e(format!("{len} bytes from {start} are not in its {size} bytes")))?;
        let from = start / MAP_ALIGN * MAP_ALIGN;
        let map_len = (end - from) as usize;
        let base = unsafe { mmap(std::ptr::null_mut(), map_len, PROT_READ, MAP_SHARED | MAP_POPULATE, file.as_raw_fd(), from as i64) };
        if base as isize == -1 {
            return Err(e(std::io::Error::last_os_error().to_string()));
        }
        Ok(MappedTensor { base, map_len, lead: (start - from) as usize, len: len as usize })
    }

    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts((self.base as *const u8).add(self.lead), self.len) }
    }
}

impl Drop for MappedTensor {
    fn drop(&mut self) {
        unsafe { munmap(self.base, self.map_len) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mapped_range_reads_the_files_bytes() {
        let p = std::env::temp_dir().join(format!("mimo26f-map-{}", std::process::id()));
        let bytes: Vec<u8> = (0..300_000u32).map(|i| (i * 7 >> 3) as u8).collect();
        std::fs::write(&p, &bytes).unwrap();
        for (start, len) in [(0, 300_000), (1, 10), (65_536, 4096), (65_535, 2), (70_001, 229_999), (299_999, 1)] {
            let m = MappedTensor::open(&p, start as u64, len as u64).unwrap();
            assert_eq!(m.bytes(), &bytes[start..start + len], "{start}+{len}");
        }
        for (start, len) in [(0, 300_001), (299_999, 2), (300_000, 1), (5, 0), (u64::MAX, 2)] {
            assert!(MappedTensor::open(&p, start, len).is_err(), "{start}+{len}");
        }
        std::fs::remove_file(&p).unwrap();
        assert!(MappedTensor::open(&p, 0, 1).is_err());
    }
}
