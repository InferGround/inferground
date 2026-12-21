//! The per-layer dump writer for the layer-by-layer comparison with the SGLang reference.
//!
//! A dump tree is one directory: `index-<pid>.jsonl` (one JSON object per line), the tensors as
//! `<rid>/<step>/<site>.<slot>.bin` (raw little-endian bytes, row-major), and after the run
//! `dumps-sha256.tsv` (sha256 TAB bytes TAB path, sorted by path). `scripts/mimo26f/p3-oracle-compare.py`
//! compares such a tree with the SGLang dense-TP1 oracle bit for bit.

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::json;

use super::num::sha256_hex;
use crate::{Error, Result};

/// The writer's version, written into every line as `hook`.
pub const DUMP_WRITER_VERSION: u32 = 1;

/// Element types the contract names, as torch prints them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DumpDtype {
    Bf16,
    F32,
    I64,
}

impl DumpDtype {
    pub fn name(self) -> &'static str {
        match self {
            DumpDtype::Bf16 => "bfloat16",
            DumpDtype::F32 => "float32",
            DumpDtype::I64 => "int64",
        }
    }

    pub fn item_size(self) -> usize {
        match self {
            DumpDtype::Bf16 => 2,
            DumpDtype::F32 => 4,
            DumpDtype::I64 => 8,
        }
    }
}

/// What ran: an eager forward or a CUDA graph replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DumpSource {
    Eager,
    Graph,
}

impl DumpSource {
    fn name(self) -> &'static str {
        match self {
            DumpSource::Eager => "eager",
            DumpSource::Graph => "graph",
        }
    }
}

/// The meta line of one dumped forward.
#[derive(Clone, Debug)]
pub struct ForwardMeta {
    pub rid: String,
    pub step: String,
    pub rank: u32,
    pub source: DumpSource,
    pub batch_rids: Vec<String>,
    /// Prefill: the forward's rows. Decode: `None` (the graph batch size is written instead).
    pub n_rows: Option<usize>,
    /// Decode: the CUDA graph batch size.
    pub graph_bs: Option<usize>,
    pub global_num_tokens: Vec<u64>,
    pub forward_mode: &'static str,
}

/// One dump tree being written by this process.
pub struct DumpWriter {
    root: PathBuf,
    index: File,
    pid: u32,
    seq: u64,
    written: BTreeSet<(String, String, String, String)>,
}

fn io_err(what: &str, path: &Path, e: std::io::Error) -> Error {
    Error::new(format!("dump: {what} {}: {e}", path.display()))
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// A rid, step, site or slot must be a plain path component.
fn check_component(kind: &str, s: &str) -> Result<()> {
    let ok = !s.is_empty()
        && s != "."
        && s != ".."
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.');
    if !ok || (kind != "site" && s.contains('.')) {
        return Err(Error::new(format!("dump: {kind} {s:?} is not a plain name")));
    }
    Ok(())
}

impl DumpWriter {
    /// Create the tree directory (it may exist but must not hold this process's index file).
    pub fn create(root: &Path) -> Result<Self> {
        fs::create_dir_all(root).map_err(|e| io_err("create", root, e))?;
        let pid = std::process::id();
        let path = root.join(format!("index-{pid}.jsonl"));
        let index = OpenOptions::new().create_new(true).append(true).open(&path).map_err(|e| io_err("open", &path, e))?;
        Ok(Self { root: root.to_path_buf(), index, pid, seq: 0, written: BTreeSet::new() })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn line(&mut self, value: serde_json::Value) -> Result<()> {
        let mut text = value.to_string();
        text.push('\n');
        self.index.write_all(text.as_bytes()).map_err(|e| io_err("write index of", &self.root, e))
    }

    /// Write one tensor: `bytes` are the contiguous little-endian elements, `shape` their logical shape.
    #[allow(clippy::too_many_arguments)]
    pub fn tensor(
        &mut self,
        rid: &str,
        step: &str,
        site: &str,
        slot: &str,
        dtype: DumpDtype,
        shape: &[usize],
        bytes: &[u8],
        source: DumpSource,
        rank: u32,
    ) -> Result<()> {
        check_component("rid", rid)?;
        check_component("step", step)?;
        check_component("site", site)?;
        check_component("slot", slot)?;
        let want = shape.iter().product::<usize>() * dtype.item_size();
        if bytes.len() != want {
            return Err(Error::new(format!(
                "dump: {rid}/{step}/{site}.{slot}: {} bytes for shape {shape:?} x {}",
                bytes.len(),
                dtype.item_size()
            )));
        }
        let key = (rid.to_string(), step.to_string(), site.to_string(), slot.to_string());
        if !self.written.insert(key) {
            return Err(Error::new(format!("dump: {rid}/{step}/{site}.{slot} written twice in one forward")));
        }
        let rel = format!("{rid}/{step}/{site}.{slot}.bin");
        let path = self.root.join(&rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| io_err("create", parent, e))?;
        }
        let mut f = OpenOptions::new().create_new(true).write(true).open(&path).map_err(|e| io_err("create", &path, e))?;
        f.write_all(bytes).map_err(|e| io_err("write", &path, e))?;
        self.seq += 1;
        let line = json!({
            "t": "tensor", "rid": rid, "step": step, "site": site, "slot": slot, "path": rel,
            "dtype": dtype.name(), "shape": shape, "bytes": bytes.len(), "source": source.name(),
            "contiguous_src": true, "pid": self.pid, "seq": self.seq, "ts": now(), "rank": rank,
            "hook": DUMP_WRITER_VERSION,
        });
        self.line(line)
    }

    /// Write the meta line of one forward.
    pub fn meta(&mut self, m: &ForwardMeta) -> Result<()> {
        check_component("rid", &m.rid)?;
        check_component("step", &m.step)?;
        self.seq += 1;
        let mut line = json!({
            "t": "meta", "rid": m.rid, "step": m.step, "source": m.source.name(), "batch_rids": m.batch_rids,
            "global_num_tokens_cpu": m.global_num_tokens, "forward_mode": m.forward_mode, "pid": self.pid,
            "seq": self.seq, "rank": m.rank, "hook": DUMP_WRITER_VERSION,
        });
        if let Some(n) = m.n_rows {
            line["n_rows"] = json!(n);
        }
        if let Some(bs) = m.graph_bs {
            line["graph_bs"] = json!(bs);
        }
        self.line(line)
    }

    /// An error line (the comparator lists them; a run that hit one is not a clean candidate).
    pub fn error(&mut self, rid: &str, step: &str, message: &str) -> Result<()> {
        self.seq += 1;
        let line = json!({"t": "error", "rid": rid, "step": step, "message": message, "pid": self.pid,
                          "seq": self.seq, "rank": 0, "hook": DUMP_WRITER_VERSION});
        self.line(line)
    }

    /// Close the index and write `dumps-sha256.tsv` over every `.bin` file under the tree.
    pub fn finish(mut self) -> Result<PathBuf> {
        self.index.flush().map_err(|e| io_err("flush index of", &self.root, e))?;
        write_manifest(&self.root)
    }
}

/// Write `dumps-sha256.tsv` for every `.bin` file below `root` (sorted by relative path).
pub fn write_manifest(root: &Path) -> Result<PathBuf> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).map_err(|e| io_err("list", &dir, e))? {
            let entry = entry.map_err(|e| io_err("list", &dir, e))?;
            let path = entry.path();
            let ty = entry.file_type().map_err(|e| io_err("stat", &path, e))?;
            if ty.is_dir() {
                stack.push(path);
            } else if ty.is_file() && path.extension().is_some_and(|x| x == "bin") {
                let rel = path
                    .strip_prefix(root)
                    .map_err(|_| Error::new(format!("dump: {} outside the tree", path.display())))?
                    .to_string_lossy()
                    .into_owned();
                files.push((rel, path));
            }
        }
    }
    files.sort();
    let mut text = String::new();
    for (rel, path) in files {
        let bytes = fs::read(&path).map_err(|e| io_err("read", &path, e))?;
        text.push_str(&format!("{}\t{}\t{}\n", sha256_hex(&bytes), bytes.len(), rel));
    }
    let out = root.join("dumps-sha256.tsv");
    fs::write(&out, text).map_err(|e| io_err("write", &out, e))?;
    Ok(out)
}

/// Little-endian bytes of bf16 bits.
pub fn bf16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Little-endian bytes of i64 values.
pub fn i64_bytes(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_the_contract_layout() {
        let base = std::env::temp_dir().join(format!("mimo26f-dump-test-{}", std::process::id()));
        let root = base.join("tree");
        let mut w = DumpWriter::create(&root).unwrap();
        w.meta(&ForwardMeta {
            rid: "j7-short-00".into(),
            step: "p0".into(),
            rank: 5,
            source: DumpSource::Eager,
            batch_rids: vec!["j7-short-00".into()],
            n_rows: Some(2),
            graph_bs: None,
            global_num_tokens: vec![0, 0, 0, 0, 0, 2, 0, 0],
            forward_mode: "EXTEND",
        })
        .unwrap();
        w.tensor("j7-short-00", "p0", "input_ids", "all", DumpDtype::I64, &[2], &i64_bytes(&[7, 9]), DumpSource::Eager, 5)
            .unwrap();
        w.tensor("j7-short-00", "p0", "attn_in.0", "x", DumpDtype::Bf16, &[2, 2], &bf16_bytes(&[1, 2, 3, 4]), DumpSource::Eager, 5)
            .unwrap();
        // A second write of the same tensor and a wrong size are refused.
        assert!(w
            .tensor("j7-short-00", "p0", "attn_in.0", "x", DumpDtype::Bf16, &[2, 2], &bf16_bytes(&[1, 2, 3, 4]), DumpSource::Eager, 5)
            .is_err());
        assert!(w.tensor("j7-short-00", "p0", "mlp0", "in", DumpDtype::Bf16, &[2, 2], &[0; 6], DumpSource::Eager, 5).is_err());
        assert!(w.tensor("../x", "p0", "mlp0", "in", DumpDtype::Bf16, &[1], &[0; 2], DumpSource::Eager, 5).is_err());
        let manifest = w.finish().unwrap();
        let text = fs::read_to_string(manifest).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].ends_with("\t8\tj7-short-00/p0/attn_in.0.x.bin"));
        assert!(lines[1].ends_with("\t16\tj7-short-00/p0/input_ids.all.bin"));
        let index = fs::read_to_string(root.join(format!("index-{}.jsonl", std::process::id()))).unwrap();
        let first: serde_json::Value = serde_json::from_str(index.lines().next().unwrap()).unwrap();
        assert_eq!(first["t"], "meta");
        assert_eq!(first["n_rows"], 2);
    }
}
