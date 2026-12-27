//! `engine::kernel_dir` on small stand-in directories (no CUDA, no real library: the check only
//! reads and hashes files). The library is accepted when its bytes and sha256 are the record's and
//! the record's device_digest is the manifest's pin, as strings; the cubin is found in `cubins/` or
//! in the flashinfer-cubin install next to the directory. Every other case is refused, naming what
//! differs.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use hy4f_vit::engine::{kernel_dir, sha256_hex, LIBRARY};
use serde_json::{json, Value};

const KEY: &str = "f50085594b9adcf9cbde7b8ea108c8587fa99b4c/fmha/trtllm-gen/fmhaSm100aKernel_QkvBfloat16OBfloat16H128PackedQkvDenseVarSeqQ256Kv128StaticContext.cubin";
const PIN: &str = "c9726c9716fe14224d1b37dde4b37fec1d5db516bdae77226016740c6bd77ead";
const OTHER: &str = "5ebc8fc9d6a9d19cc02775b6b9b61e1449036b6c2281149ad0514af90a960b64";

/// A fresh directory under the system temporary directory (TMPDIR), left in place.
fn fresh() -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let d = std::env::temp_dir().join(format!("hy4f-vit-kernel-dir-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&d).unwrap();
    d
}

struct Layout {
    lib: Vec<u8>,
    cubin: Vec<u8>,
    record: Value,
    manifest: Value,
    /// true: the cubin in `<dir>/cubins/`; false: in `../flashinfer-cubin/...`
    local_cubin: bool,
}

impl Layout {
    fn good() -> Layout {
        let lib = b"\x7fELF stand-in library bytes".to_vec();
        let cubin = b"\x7fELF stand-in cubin bytes".to_vec();
        let record = json!({"module": LIBRARY, "bytes": lib.len(), "sha256": sha256_hex(&lib), "device_digest": PIN});
        let manifest = json!({
            "group": "vit", "arch": "sm_100a",
            "modules": {LIBRARY: {"built": "host", "device_digest": PIN}},
            "cubins": [{"key": KEY, "function": "fmhaSm100aKernel_QkvBfloat16OBfloat16H128PackedQkvDenseVarSeqQ256Kv128StaticContext",
                        "bytes": cubin.len(), "sha256": sha256_hex(&cubin)}],
        });
        Layout { lib, cubin, record, manifest, local_cubin: false }
    }

    /// Writes `<root>/vit/` (returned) and the cubin beside or inside it.
    fn write(&self, root: &Path) -> PathBuf {
        let dir = root.join("vit");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(LIBRARY), &self.lib).unwrap();
        std::fs::write(dir.join(format!("{LIBRARY}.json")), serde_json::to_vec(&self.record).unwrap()).unwrap();
        std::fs::write(dir.join("manifest.json"), serde_json::to_vec(&self.manifest).unwrap()).unwrap();
        let cubin = if self.local_cubin {
            dir.join("cubins").join(KEY.rsplit('/').next().unwrap())
        } else {
            root.join("flashinfer-cubin/flashinfer_cubin/cubins").join(KEY)
        };
        std::fs::create_dir_all(cubin.parent().unwrap()).unwrap();
        std::fs::write(cubin, &self.cubin).unwrap();
        dir
    }
}

fn refused(l: &Layout, needle: &str) {
    let dir = l.write(&fresh());
    let err = match kernel_dir(&dir) {
        Ok(_) => panic!("accepted; expected a refusal naming {needle:?}"),
        Err(e) => format!("{e:#}"),
    };
    assert!(err.contains(needle), "refusal {err:?} does not name {needle:?}");
}

#[test]
fn a_built_directory_with_the_pinned_device_code_is_accepted() {
    let l = Layout::good();
    let dir = l.write(&fresh());
    let kd = kernel_dir(&dir).unwrap();
    assert_eq!(kd.lib, dir.join(LIBRARY));
    assert_eq!(kd.cubin, l.cubin);
    assert!(kd.cubin_path.ends_with(KEY), "{}", kd.cubin_path.display());
    assert_eq!(kd.record["device_digest"], json!(PIN));

    let mut local = Layout::good();
    local.local_cubin = true;
    let dir = local.write(&fresh());
    assert!(kernel_dir(&dir).unwrap().cubin_path.starts_with(dir.join("cubins")));
}

#[test]
fn another_library_or_other_device_code_is_refused() {
    let mut l = Layout::good();
    l.lib.push(0);
    refused(&l, "is not the library its record");

    let mut l = Layout::good();
    l.record["sha256"] = json!(sha256_hex(b"something else"));
    refused(&l, "is not the library its record");

    let mut l = Layout::good();
    l.record["device_digest"] = json!(OTHER);
    refused(&l, "is not the pinned build");

    let mut l = Layout::good();
    l.record.as_object_mut().unwrap().remove("device_digest");
    refused(&l, "names no device_digest");

    let mut l = Layout::good();
    l.manifest["modules"][LIBRARY]["device_digest"] = Value::Null;
    refused(&l, "pins no device_digest");

    let mut l = Layout::good();
    l.manifest["modules"][LIBRARY]["device_digest"] = json!("C9726C97");
    refused(&l, "pins no device_digest");

    let mut l = Layout::good();
    l.manifest["modules"][LIBRARY] = json!({"sha256": sha256_hex(&Layout::good().lib)});
    refused(&l, "built on the host");
}

#[test]
fn a_missing_or_altered_cubin_is_refused() {
    let mut l = Layout::good();
    l.cubin.push(1);
    refused(&l, "does not match manifest.json");

    let mut l = Layout::good();
    l.manifest["cubins"][0]["key"] = json!(format!("../{KEY}"));
    refused(&l, "is not a plain relative path");

    let l = Layout::good();
    let root = fresh();
    let dir = l.write(&root);
    std::fs::rename(root.join("flashinfer-cubin"), root.join("elsewhere")).unwrap();
    let err = format!("{:#}", kernel_dir(&dir).err().expect("accepted without a cubin"));
    assert!(err.contains("is in neither"), "{err}");
}
