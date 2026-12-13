//! Sharded safetensors loading (the `model.safetensors.index.json` layout).
//!
//! The original MiniMax-H3 checkpoint stores each component as a set of shards plus an
//! index that maps every tensor name to the shard that holds it:
//!
//! ```text
//! FL2VA/transformer/model.safetensors.index.json
//! FL2VA/transformer/model-00001-of-00013.safetensors
//! ...
//! ```
//!
//! [`crate::safetensors::StFile`] parses one whole file held in memory. A transformer
//! shard is 4.8 GiB and the component totals 61.73 GiB, so that shape does not fit this
//! checkpoint: this module reads the header of one shard at a time, seeks to the tensor,
//! and reads exactly `data_offsets[1] - data_offsets[0]` bytes. Nothing else is resident.
//!
//! The tensor names are the checkpoint's own -- the same spelling the DiT tensor
//! enumeration and the text-tower plan use -- so no renaming layer lives here.

/// True on the fake device (no-CUDA rehearsals, `mxh3_kernels::fake`): weight bytes are not read, the
/// destination is zero-filled after every header / dtype / shape / size check (values are meaningless there).
pub fn skip_weight_reads() -> bool {
    #[cfg(any(feature = "sgl-gate", feature = "nccl-a2a"))]
    {
        mxh3_kernels::fake::enabled()
    }
    #[cfg(not(any(feature = "sgl-gate", feature = "nccl-a2a")))]
    {
        false
    }
}

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::safetensors::{parse_entry, JsonParser, StDtype, StTensor};

/// The index file every sharded component carries.
pub const INDEX_FILE: &str = "model.safetensors.index.json";

/// One parsed shard header, with the payload window it describes.
#[derive(Clone, Debug)]
pub struct Shard {
    path: PathBuf,
    /// Where the payload starts (`8 + header_len`).
    data_start: u64,
    /// Tensors in header order.
    tensors: Vec<StTensor>,
    /// `tensor name -> position in tensors`.
    by_name: BTreeMap<String, usize>,
}

impl Shard {
    /// Open `path`, read its 8-byte header length and its header, and validate every
    /// entry against the real file size. The payload is not read.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let len = fs::metadata(&path)
            .map_err(|exc| format!("safetensors shard {}: {exc}", path.display()))?
            .len();
        if len < 8 {
            return Err(format!(
                "safetensors shard {}: file is {len} bytes, need at least the 8-byte header length",
                path.display()
            ));
        }
        let mut file = File::open(&path)
            .map_err(|exc| format!("safetensors shard {}: {exc}", path.display()))?;
        let mut len_bytes = [0u8; 8];
        file.read_exact(&mut len_bytes).map_err(|exc| {
            format!(
                "safetensors shard {}: reading header length: {exc}",
                path.display()
            )
        })?;
        let header_len = u64::from_le_bytes(len_bytes);
        let data_start = 8u64.checked_add(header_len).ok_or_else(|| {
            format!(
                "safetensors shard {}: header length overflows",
                path.display()
            )
        })?;
        if data_start > len {
            return Err(format!(
                "safetensors shard {}: header length {header_len} runs past the {len} byte file",
                path.display()
            ));
        }
        let mut header = vec![0u8; header_len as usize];
        file.read_exact(&mut header).map_err(|exc| {
            format!(
                "safetensors shard {}: reading header: {exc}",
                path.display()
            )
        })?;
        let text = std::str::from_utf8(&header).map_err(|exc| {
            format!(
                "safetensors shard {}: header is not UTF-8: {exc}",
                path.display()
            )
        })?;
        let value = JsonParser::new(text)
            .parse()
            .map_err(|exc| format!("safetensors shard {}: {exc}", path.display()))?;
        let entries = value.entries().ok_or_else(|| {
            format!(
                "safetensors shard {}: header is not a JSON object",
                path.display()
            )
        })?;
        let payload_len = (len - data_start) as usize;
        let mut tensors = Vec::new();
        let mut by_name = BTreeMap::new();
        for (name, entry) in entries {
            if name == "__metadata__" {
                continue;
            }
            let tensor = parse_entry(name, entry, payload_len)
                .map_err(|exc| format!("safetensors shard {}: {exc}", path.display()))?;
            if by_name.insert(name.clone(), tensors.len()).is_some() {
                return Err(format!(
                    "safetensors shard {}: duplicate tensor {name:?}",
                    path.display()
                ));
            }
            tensors.push(tensor);
        }
        Ok(Self {
            path,
            data_start,
            tensors,
            by_name,
        })
    }

    /// The shard's path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// How many tensors the header declares.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the header declares no tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Every tensor name, in header order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|tensor| tensor.name.as_str())
    }

    /// One tensor's header entry.
    pub fn tensor(&self, name: &str) -> Option<&StTensor> {
        self.by_name.get(name).map(|&at| &self.tensors[at])
    }

    /// Read one tensor's bytes from the payload.
    ///
    /// The length must equal what the shape and dtype imply; a mismatch is reported by
    /// name rather than returned as a short buffer.
    pub fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        let tensor = self.tensor(name).ok_or_else(|| {
            format!(
                "safetensors shard {}: no tensor {name:?} (it declares {} tensors)",
                self.path.display(),
                self.tensors.len()
            )
        })?;
        let want = tensor.end.checked_sub(tensor.begin).ok_or_else(|| {
            format!(
                "safetensors shard {}: {name:?} has begin > end",
                self.path.display()
            )
        })?;
        let implied = tensor.expected_bytes();
        if want != implied {
            return Err(format!(
                "safetensors shard {}: {name:?} stores {want} bytes but {} bits of {:?} {:?} imply {implied}",
                self.path.display(),
                tensor.dtype.size() * 8,
                tensor.dtype,
                tensor.shape
            ));
        }
        let mut file = File::open(&self.path)
            .map_err(|exc| format!("safetensors shard {}: {exc}", self.path.display()))?;
        file.seek(SeekFrom::Start(self.data_start + tensor.begin as u64))
            .map_err(|exc| {
                format!(
                    "safetensors shard {}: seeking {name:?}: {exc}",
                    self.path.display()
                )
            })?;
        let mut bytes = vec![0u8; want];
        if skip_weight_reads() {
            return Ok(bytes);
        }
        file.read_exact(&mut bytes).map_err(|exc| {
            format!(
                "safetensors shard {}: {name:?} is truncated, expected {want} bytes: {exc}",
                self.path.display()
            )
        })?;
        Ok(bytes)
    }

    /// Rows `[row0, row0 + rows)` of a 2-D tensor (its leading dim), as stored (a tensor-parallel
    /// column shard: SGLang's ColumnParallelLinear weight slice on one rank).
    pub fn read_rows(&self, name: &str, row0: usize, rows: usize) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        self.read_rows_into(name, row0, rows, &mut bytes)?;
        Ok(bytes)
    }

    /// [`Shard::read_rows`] into a caller-owned buffer that is reused across tensors (R1 S4c load: no
    /// fresh allocation per tensor; `dst` only grows and is fully overwritten).
    pub fn read_rows_into(&self, name: &str, row0: usize, rows: usize, dst: &mut Vec<u8>) -> Result<(), String> {
        let (t, row_bytes) = self.matrix(name)?;
        if row0 + rows > t.shape[0] {
            return Err(format!("{name:?}: rows {row0}+{rows} past {}", t.shape[0]));
        }
        size_to(dst, rows * row_bytes);
        self.pread(name, dst, self.data_start + (t.begin + row0 * row_bytes) as u64)
    }

    /// Columns `[col0, col0 + cols)` of every row of a 2-D tensor, packed row-major (a tensor-parallel
    /// row shard: SGLang's RowParallelLinear weight slice on one rank).
    pub fn read_cols(&self, name: &str, col0: usize, cols: usize) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        self.read_cols_into(name, col0, cols, &mut bytes)?;
        Ok(bytes)
    }

    /// [`Shard::read_cols`] into a reused buffer, one positioned read per row straight into its packed place
    /// (no covering span of the whole tensor is staged: the rank's host footprint is its slice only).
    pub fn read_cols_into(&self, name: &str, col0: usize, cols: usize, dst: &mut Vec<u8>) -> Result<(), String> {
        use std::os::unix::fs::FileExt;
        let (t, row_bytes) = self.matrix(name)?;
        let elem = t.dtype.size();
        if col0 + cols > t.shape[1] {
            return Err(format!("{name:?}: columns {col0}+{cols} past {}", t.shape[1]));
        }
        let (seg, at) = (cols * elem, col0 * elem);
        size_to(dst, t.shape[0] * seg);
        if skip_weight_reads() {
            dst.fill(0);
            return Ok(());
        }
        let file = File::open(&self.path).map_err(|exc| format!("safetensors shard {}: {exc}", self.path.display()))?;
        for (r, out) in dst.chunks_exact_mut(seg.max(1)).enumerate().take(t.shape[0]) {
            file.read_exact_at(out, self.data_start + (t.begin + r * row_bytes + at) as u64)
                .map_err(|exc| format!("safetensors shard {}: {name:?} is truncated: {exc}", self.path.display()))?;
        }
        Ok(())
    }

    /// The whole tensor into a reused buffer (as [`Shard::read`], same checks).
    pub fn read_into(&self, name: &str, dst: &mut Vec<u8>) -> Result<(), String> {
        let t = self.tensor(name).ok_or_else(|| format!("safetensors shard {}: no tensor {name:?}", self.path.display()))?;
        let want = t.end.checked_sub(t.begin)
            .ok_or_else(|| format!("safetensors shard {}: {name:?} has begin > end", self.path.display()))?;
        if want != t.expected_bytes() {
            return Err(format!("safetensors shard {}: {name:?} stores {want} bytes but {:?} {:?} imply {}",
                               self.path.display(), t.dtype, t.shape, t.expected_bytes()));
        }
        size_to(dst, want);
        self.pread(name, dst, self.data_start + t.begin as u64)
    }

    fn matrix(&self, name: &str) -> Result<(&StTensor, usize), String> {
        let t = self.tensor(name).ok_or_else(|| format!("safetensors shard {}: no tensor {name:?}", self.path.display()))?;
        if t.shape.len() != 2 || t.end - t.begin != t.expected_bytes() {
            return Err(format!("safetensors shard {}: {name:?} is not a dense 2-D tensor ({:?})", self.path.display(),
                               t.shape));
        }
        Ok((t, t.shape[1] * t.dtype.size()))
    }

    fn pread(&self, name: &str, dst: &mut [u8], at: u64) -> Result<(), String> {
        use std::os::unix::fs::FileExt;
        if skip_weight_reads() {
            dst.fill(0);
            return Ok(());
        }
        let file = File::open(&self.path).map_err(|exc| format!("safetensors shard {}: {exc}", self.path.display()))?;
        file.read_exact_at(dst, at)
            .map_err(|exc| format!("safetensors shard {}: {name:?} is truncated: {exc}", self.path.display()))
    }
}

/// Make `dst` exactly `n` bytes long without shrinking its allocation or re-zeroing what it already holds
/// (the caller overwrites all `n` bytes).
pub fn size_to(dst: &mut Vec<u8>, n: usize) {
    if dst.len() < n {
        dst.resize(n, 0);
    } else {
        dst.truncate(n);
    }
}

/// One component's shard set, addressed by tensor name.
#[derive(Clone, Debug)]
pub struct ShardedStore {
    dir: PathBuf,
    /// `tensor name -> shard file name`.
    weight_map: BTreeMap<String, String>,
}

/// A tensor read out of a [`ShardedStore`].
#[derive(Clone, Debug)]
pub struct TensorBytes {
    /// The tensor name.
    pub name: String,
    /// The shard it came from.
    pub shard: String,
    /// Its dtype.
    pub dtype: StDtype,
    /// Its shape (row-major).
    pub shape: Vec<usize>,
    /// Its payload bytes, exactly as stored.
    pub bytes: Vec<u8>,
}

impl ShardedStore {
    /// Open `dir`, reading `model.safetensors.index.json`. Shard files are not opened here.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref().to_path_buf();
        let index = dir.join(INDEX_FILE);
        let text = fs::read_to_string(&index).map_err(|exc| {
            format!(
                "safetensors: cannot read {} (a sharded component needs it): {exc}",
                index.display()
            )
        })?;
        let value = JsonParser::new(&text)
            .parse()
            .map_err(|exc| format!("safetensors: {}: {exc}", index.display()))?;
        let map = value
            .get("weight_map")
            .ok_or_else(|| format!("safetensors: {} has no weight_map", index.display()))?
            .entries()
            .ok_or_else(|| {
                format!(
                    "safetensors: {}.weight_map is not an object",
                    index.display()
                )
            })?;
        let mut weight_map = BTreeMap::new();
        for (name, shard) in map {
            let shard = shard.as_str().ok_or_else(|| {
                format!(
                    "safetensors: {}.weight_map[{name:?}] is not a string",
                    index.display()
                )
            })?;
            if weight_map.insert(name.clone(), shard.to_string()).is_some() {
                return Err(format!(
                    "safetensors: {} maps the tensor {name:?} twice",
                    index.display()
                ));
            }
        }
        if weight_map.is_empty() {
            return Err(format!(
                "safetensors: {}.weight_map is empty",
                index.display()
            ));
        }
        Ok(Self { dir, weight_map })
    }

    /// The component directory.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// How many tensors the index lists.
    pub fn len(&self) -> usize {
        self.weight_map.len()
    }

    /// Whether the index lists no tensors.
    pub fn is_empty(&self) -> bool {
        self.weight_map.is_empty()
    }

    /// Every tensor name the index lists, sorted.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.weight_map.keys().map(|name| name.as_str())
    }

    /// Which shard file holds `name`.
    pub fn shard_of(&self, name: &str) -> Option<&str> {
        self.weight_map.get(name).map(|shard| shard.as_str())
    }

    /// Open the shard that holds `name`.
    pub fn shard_for(&self, name: &str) -> Result<Shard, String> {
        let shard = self.shard_of(name).ok_or_else(|| {
            format!(
                "safetensors: {} does not list the tensor {name:?} (it lists {} tensors)",
                self.dir.join(INDEX_FILE).display(),
                self.weight_map.len()
            )
        })?;
        Shard::open(self.dir.join(shard))
            .map_err(|exc| format!("safetensors: while opening the shard of {name:?}: {exc}"))
    }

    /// One tensor's dtype and shape, without reading its payload.
    ///
    /// This opens the shard's header only, so a whole-component layout check costs a few
    /// hundred kilobytes instead of the component's full size.
    pub fn tensor_meta(&self, name: &str) -> Result<(StDtype, Vec<usize>), String> {
        let shard_name = self.shard_of(name).ok_or_else(|| {
            format!(
                "safetensors: {} does not list the tensor {name:?} (it lists {} tensors)",
                self.dir.join(INDEX_FILE).display(),
                self.weight_map.len()
            )
        })?;
        let shard = Shard::open(self.dir.join(shard_name))
            .map_err(|exc| format!("safetensors: while opening the shard of {name:?}: {exc}"))?;
        let tensor = shard.tensor(name).ok_or_else(|| {
            format!(
                "safetensors: the index puts {name:?} in the shard {shard_name:?}, but that shard's header does not declare it"
            )
        })?;
        Ok((tensor.dtype, tensor.shape.clone()))
    }

    /// Read one tensor by name, opening only its shard.
    pub fn read(&self, name: &str) -> Result<TensorBytes, String> {
        let shard_name = self.shard_of(name).ok_or_else(|| {
            format!(
                "safetensors: {} does not list the tensor {name:?} (it lists {} tensors)",
                self.dir.join(INDEX_FILE).display(),
                self.weight_map.len()
            )
        })?;
        let shard = Shard::open(self.dir.join(shard_name))
            .map_err(|exc| format!("safetensors: while opening the shard of {name:?}: {exc}"))?;
        let tensor = shard
            .tensor(name)
            .ok_or_else(|| {
                format!(
                    "safetensors: the index puts {name:?} in the shard {shard_name:?}, but that shard's header does not declare it"
                )
            })?
            .clone();
        let bytes = shard.read(name)?;
        Ok(TensorBytes {
            name: name.to_string(),
            shard: shard_name.to_string(),
            dtype: tensor.dtype,
            shape: tensor.shape,
            bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::bf16_to_f32;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    /// A throwaway directory under the system temp root.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let at = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("mxh3-st-shard-{}-{at}-{tag}", std::process::id()));
            fs::create_dir_all(&path).expect("temp dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Write a shard whose payload is the concatenation of `tensors`.
    fn write_shard(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut offset = 0usize;
        let mut parts = Vec::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let begin = offset;
            let end = offset + bytes.len();
            offset = end;
            let dims = shape
                .iter()
                .map(|dim| dim.to_string())
                .collect::<Vec<_>>()
                .join(",");
            parts.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{dims}],\"data_offsets\":[{begin},{end}]}}"
            ));
            payload.extend_from_slice(bytes);
        }
        let header = format!("{{{}}}", parts.join(","));
        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&payload);
        fs::write(path, out).expect("write shard");
    }

    fn write_index(dir: &Path, pairs: &[(&str, &str)]) {
        let body = pairs
            .iter()
            .map(|(name, shard)| format!("\"{name}\":\"{shard}\""))
            .collect::<Vec<_>>()
            .join(",");
        fs::write(
            dir.join(INDEX_FILE),
            format!("{{\"metadata\":{{}},\"weight_map\":{{{body}}}}}"),
        )
        .expect("write index");
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn bf16_bits(value: f32) -> u16 {
        (value.to_bits() >> 16) as u16
    }

    #[test]
    fn reads_tensors_across_shards() {
        let dir = TempDir::new("across");
        let a_f32 = f32_bytes(&[1.0, 2.0]);
        write_shard(
            &dir.path().join("a.safetensors"),
            &[("t0", "F32", &[2], &a_f32)],
        );
        let b = [bf16_bits(3.0).to_le_bytes(), bf16_bits(4.0).to_le_bytes()].concat();
        write_shard(
            &dir.path().join("b.safetensors"),
            &[("t1", "BF16", &[2], &b)],
        );
        write_index(
            dir.path(),
            &[("t0", "a.safetensors"), ("t1", "b.safetensors")],
        );

        let store = ShardedStore::open(dir.path()).expect("open store");
        assert_eq!(store.len(), 2);
        assert_eq!(store.shard_of("t0"), Some("a.safetensors"));
        assert_eq!(store.shard_of("t1"), Some("b.safetensors"));

        let t0 = store.read("t0").expect("read t0");
        assert_eq!(t0.dtype, StDtype::F32);
        assert_eq!(t0.shape, vec![2]);
        let values: Vec<f32> = t0
            .bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(values, vec![1.0, 2.0]);

        let t1 = store.read("t1").expect("read t1");
        assert_eq!(t1.dtype, StDtype::BF16);
        let values: Vec<f32> = t1
            .bytes
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        assert_eq!(values, vec![3.0, 4.0]);
    }

    /// The pre-S4c slice readers (whole tensor / covering span, then pack), kept as the reference of the
    /// reused-buffer, row-by-row readers.
    fn span_cols(sh: &Shard, name: &str, col0: usize, cols: usize) -> Vec<u8> {
        let t = sh.tensor(name).unwrap();
        let (row_bytes, elem) = (t.shape[1] * t.dtype.size(), t.dtype.size());
        let span = sh.read(name).unwrap();
        let (seg, at) = (cols * elem, col0 * elem);
        (0..t.shape[0]).flat_map(|r| span[r * row_bytes + at..r * row_bytes + at + seg].to_vec()).collect()
    }

    #[test]
    fn reused_buffer_readers_match_the_span_readers() {
        let dir = TempDir::new("reuse");
        let (r, c) = (7usize, 12usize);
        let m: Vec<u8> = (0..r * c * 2).map(|i| (i * 37 % 251) as u8).collect();
        let small: Vec<u8> = (0..6).map(|i| 200 + i as u8).collect();
        write_shard(&dir.path().join("a.safetensors"),
                    &[("m", "BF16", &[r, c], &m), ("s", "BF16", &[3], &small)]);
        let sh = Shard::open(dir.path().join("a.safetensors")).unwrap();
        // one buffer through shrinking and growing reads: stale tail bytes must never leak into a result
        let mut buf = Vec::new();
        for (col0, cols) in [(0, 12), (3, 4), (9, 3), (0, 1), (5, 7)] {
            sh.read_cols_into("m", col0, cols, &mut buf).unwrap();
            assert_eq!(buf, span_cols(&sh, "m", col0, cols), "cols {col0}+{cols}");
            assert_eq!(sh.read_cols("m", col0, cols).unwrap(), buf);
        }
        for (row0, rows) in [(0, 7), (2, 3), (6, 1)] {
            sh.read_rows_into("m", row0, rows, &mut buf).unwrap();
            assert_eq!(buf, m[row0 * c * 2..(row0 + rows) * c * 2].to_vec());
        }
        sh.read_into("s", &mut buf).unwrap();
        assert_eq!(buf, small);
        sh.read_into("m", &mut buf).unwrap();
        assert_eq!(buf, sh.read("m").unwrap());
        assert!(sh.read_cols_into("m", 10, 3, &mut buf).is_err());
    }

    /// The same equivalence on the real checkpoint when IG_MXH3_CK_DIR names the text_encoder dir (CPU only:
    /// every RowParallel weight of layers 0 and 49, all 8 ranks; skipped otherwise).
    #[test]
    fn reused_buffer_readers_match_on_the_real_encoder() {
        let Ok(dir) = std::env::var("IG_MXH3_CK_DIR") else { return };
        let mut paths: Vec<_> = fs::read_dir(&dir).unwrap().filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors")).collect();
        paths.sort();
        let shards: Vec<Shard> = paths.iter().map(|p| Shard::open(p).unwrap()).collect();
        let mut buf = Vec::new();
        let mut checked = 0;
        for l in [0, 49] {
            for (short, local) in [("self_attn.o_proj.weight", 1024), ("mlp.down_proj.weight", 3200)] {
                let name = format!("model.language_model.layers.{l}.{short}");
                let sh = shards.iter().find(|s| s.tensor(&name).is_some()).unwrap_or_else(|| panic!("{name}"));
                for rank in 0..8 {
                    sh.read_cols_into(&name, rank * local, local, &mut buf).unwrap();
                    assert!(buf == span_cols(sh, &name, rank * local, local), "{name} rank {rank}");
                    checked += 1;
                }
            }
        }
        println!("REAL_ENCODER_SLICES identical={checked}");
    }

    #[test]
    fn missing_tensor_is_named() {
        let dir = TempDir::new("missing-name");
        write_shard(
            &dir.path().join("a.safetensors"),
            &[("t0", "F32", &[1], &f32_bytes(&[0.0]))],
        );
        write_index(dir.path(), &[("t0", "a.safetensors")]);
        let store = ShardedStore::open(dir.path()).expect("open store");
        let error = store.read("nope").expect_err("must refuse");
        assert!(error.contains("does not list the tensor"), "got: {error}");
        assert!(error.contains("nope"), "got: {error}");
    }

    #[test]
    fn missing_shard_is_named() {
        let dir = TempDir::new("missing-shard");
        write_index(dir.path(), &[("t0", "gone.safetensors")]);
        let store = ShardedStore::open(dir.path()).expect("open store");
        let error = store.read("t0").expect_err("must refuse");
        assert!(error.contains("gone.safetensors"), "got: {error}");
    }

    #[test]
    fn truncated_shard_is_refused() {
        let dir = TempDir::new("truncated");
        // Declare 8 bytes of payload, write none.
        let header = "{\"t0\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        fs::write(dir.path().join("a.safetensors"), out).expect("write short shard");
        let error = Shard::open(dir.path().join("a.safetensors")).expect_err("must refuse");
        assert!(error.contains("past the"), "got: {error}");
    }

    #[test]
    fn missing_index_is_named() {
        let dir = TempDir::new("no-index");
        let error = ShardedStore::open(dir.path()).expect_err("must refuse");
        assert!(error.contains(INDEX_FILE), "got: {error}");
    }

    #[test]
    fn index_without_weight_map_is_refused() {
        let dir = TempDir::new("no-map");
        fs::write(dir.path().join(INDEX_FILE), "{\"metadata\":{}}").expect("write index");
        let error = ShardedStore::open(dir.path()).expect_err("must refuse");
        assert!(error.contains("weight_map"), "got: {error}");
    }

    #[test]
    fn tensor_meta_reads_dtype_and_shape_without_the_payload() {
        let dir = TempDir::new("meta");
        write_shard(
            &dir.path().join("a.safetensors"),
            &[("t0", "BF16", &[4, 2], &[0u8; 16])],
        );
        write_index(dir.path(), &[("t0", "a.safetensors")]);
        let store = ShardedStore::open(dir.path()).expect("open store");
        let (dtype, shape) = store.tensor_meta("t0").expect("meta");
        assert_eq!(dtype, StDtype::BF16);
        assert_eq!(shape, vec![4, 2]);
        let error = store.tensor_meta("nope").expect_err("must refuse");
        assert!(error.contains("does not list the tensor"), "got: {error}");
    }

    #[test]
    fn tensor_listed_in_the_wrong_shard_is_named() {
        let dir = TempDir::new("wrong-shard");
        write_shard(
            &dir.path().join("a.safetensors"),
            &[("t0", "F32", &[1], &f32_bytes(&[1.0]))],
        );
        write_index(
            dir.path(),
            &[("t0", "a.safetensors"), ("t9", "a.safetensors")],
        );
        let store = ShardedStore::open(dir.path()).expect("open store");
        let error = store.read("t9").expect_err("must refuse");
        assert!(error.contains("does not declare it"), "got: {error}");
    }
}
