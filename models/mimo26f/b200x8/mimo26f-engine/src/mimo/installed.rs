//! The installed build's artifacts: what the ranks load from `<exe_dir>/inferground-kernels/`, which the build
//! fills from the serve crate's `kernels.toml`. The kernel groups are under `mimo26f/<group>`, the pinned wheels
//! under `runtime/<wheel>`.
//!
//! `installed_kit.json` names every file of the kit with its sha256, its path relative to `inferground-kernels`
//! (`scripts/mimo26f/p4-assemble-kernels.py` writes it with the kernel groups). [`Installed::find`] checks that
//! all of them are there, and [`Installed::stage`] prepares a launch in its run directory: the kit with absolute
//! paths (each rank checks the sha256s before it loads a file), and the compiler-refusal guard with its table
//! and the placeholder toolkit it answers for. So a serving host needs no CUDA toolkit, and nothing is compiled
//! or written under the install.

use std::os::unix::fs::PermissionsExt;
use std::path::{Component, Path, PathBuf};

use serde_json::{json, Value};

use super::launch::{KitLayout, KIT_LAYOUT_KIND};

/// The kit of an installed build.
const KIT: &str = include_str!("installed_kit.json");
/// `kind` of [`KIT`].
const INSTALLED_KIT_KIND: &str = "MIMO26F_INSTALLED_KIT";
/// The host's libpython: DeepGEMM's runtime calls Python's C API. It is the host's own (package libpython3.12).
pub const HOST_LIBPYTHON: &str = "libpython3.12.so.1.0";
/// The ranks' library path, under `inferground-kernels`: the directories of the wheels' libraries, in the order
/// of the binary's own (the `# lib:` lines of `kernels.toml`), then the CuTe DSL runtime's.
pub const LIBRARY_DIRS: [&str; 16] = [
    "runtime/nccl/nvidia/nccl/lib",
    "runtime/torch/torch/lib",
    "runtime/tvm-ffi/tvm_ffi/lib",
    "runtime/nvshmem/nvidia/nvshmem/lib",
    "runtime/cuda/nvidia/cu13/lib",
    "runtime/cublas/nvidia/cu13/lib",
    "runtime/cudnn/nvidia/cudnn/lib",
    "runtime/cufft/nvidia/cu13/lib",
    "runtime/cufile/nvidia/cu13/lib",
    "runtime/curand/nvidia/cu13/lib",
    "runtime/cusparse/nvidia/cu13/lib",
    "runtime/cusparselt/nvidia/cusparselt/lib",
    "runtime/nvrtc/nvidia/cu13/lib",
    "runtime/cupti/nvidia/cu13/lib",
    "runtime/nvjitlink/nvidia/cu13/lib",
    "runtime/cutlass-dsl/nvidia_cutlass_dsl/cu13/lib",
];

/// Calls `f` on every path of a kit: the `path` of each file, and the directories. `f` gets the path, and whether
/// it is a directory's.
fn each_path(kit: &mut Value, f: &mut dyn FnMut(&mut String, bool) -> Result<(), String>) -> Result<(), String> {
    match kit {
        Value::Object(map) => {
            for (k, v) in map.iter_mut() {
                match v {
                    Value::String(s) if k == "path" => f(s, false)?,
                    Value::String(s) if matches!(k.as_str(), "flashinfer_cubins" | "package" | "cache") => f(s, true)?,
                    _ => each_path(v, f)?,
                }
            }
            Ok(())
        }
        Value::Array(items) => items.iter_mut().try_for_each(|v| each_path(v, f)),
        _ => Ok(()),
    }
}

fn parsed_kit() -> Result<Value, String> {
    let kit: Value = serde_json::from_str(KIT).map_err(|e| format!("installed_kit.json: {e}"))?;
    if kit["kind"] != INSTALLED_KIT_KIND {
        return Err(format!("installed_kit.json: kind must be {INSTALLED_KIT_KIND}"));
    }
    Ok(kit)
}

/// A path the workers' environment can carry: absolute, with none of the characters that separate paths there.
fn plain(path: &Path, what: &str) -> Result<(), String> {
    let text = path.to_str().ok_or_else(|| format!("the {what} {} is not UTF-8", path.display()))?;
    if !path.is_absolute() || path.components().any(|c| c == Component::ParentDir) {
        return Err(format!("the {what} {text} must be an absolute path"));
    }
    if text.contains(|c: char| c == ':' || c.is_whitespace()) {
        return Err(format!("the {what} {text:?} must not contain a colon or a space"));
    }
    Ok(())
}

/// An installed build whose files are all there.
#[derive(Clone, Debug)]
pub struct Installed {
    kernels: PathBuf,
}

impl Installed {
    /// The installed build in `kernels` (the `inferground-kernels` directory next to the binary).
    pub fn find(kernels: &Path) -> Result<Installed, String> {
        plain(kernels, "kernel directory")?;
        let missing = |p: &Path, what: &str| format!("mimo26f: the {what} {} is not installed; build with ./build.sh, which fetches it", p.display());
        each_path(&mut parsed_kit()?, &mut |p, directory| {
            let full = kernels.join(&*p);
            match if directory { full.is_dir() } else { full.is_file() } {
                true => Ok(()),
                false => Err(missing(&full, if directory { "directory" } else { "file" })),
            }
        })?;
        for dir in LIBRARY_DIRS {
            let full = kernels.join(dir);
            if !full.is_dir() {
                return Err(missing(&full, "directory"));
            }
        }
        Ok(Installed { kernels: kernels.to_owned() })
    }

    /// Prepares `run_dir` for a launch (`guard` is the library built from `native/guard/no_compile.c`) and returns
    /// the layout its ranks get.
    pub fn stage(&self, run_dir: &Path, guard: &[u8]) -> Result<KitLayout, String> {
        plain(run_dir, "run directory (TMPDIR)")?;
        let io = |what: &str, e: std::io::Error| format!("staging {what} in {}: {e}", run_dir.display());
        let put = |path: &Path, bytes: &[u8], mode: u32| -> Result<(), String> {
            let what = path.display().to_string();
            std::fs::create_dir_all(path.parent().expect("a file in the run directory")).map_err(|e| io(&what, e))?;
            std::fs::write(path, bytes).map_err(|e| io(&what, e))?;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).map_err(|e| io(&what, e))
        };
        let guard_path = run_dir.join("guard/no-compile.so");
        put(&guard_path, guard, 0o755)?;
        // The placeholder toolkit: DeepGEMM's runtime only checks that these exist and can be executed; the guard
        // answers its `nvcc --version`, and nothing is ever compiled.
        let toolkit = run_dir.join("cuda-identity");
        for tool in ["nvcc", "cuobjdump"] {
            let text = format!("#!/bin/sh\necho \"{tool}: a placeholder, the workers never compile\" >&2\nexit 1\n");
            put(&toolkit.join("bin").join(tool), text.as_bytes(), 0o755)?;
        }
        // The path as given and as resolved: the runtime may build its command from either.
        let mut table = format!("version\t{}/bin/nvcc --version 2>&1\n", toolkit.display());
        match toolkit.canonicalize() {
            Ok(real) if real != toolkit => {
                plain(&real, "run directory (TMPDIR)")?;
                table += &format!("version\t{}/bin/nvcc --version 2>&1\n", real.display());
            }
            Ok(_) => {}
            Err(e) => return Err(io("the placeholder toolkit", e)),
        }
        let table_path = run_dir.join("guard/table.tsv");
        put(&table_path, table.as_bytes(), 0o644)?;
        let mut kit = parsed_kit()?;
        each_path(&mut kit, &mut |p, _| {
            *p = self.kernels.join(&*p).display().to_string();
            Ok(())
        })?;
        kit["kind"] = "MIMO26F_P3_KIT".into();
        kit["deepgemm"]["cuda_home"] = toolkit.display().to_string().into();
        let kit_dir = run_dir.join("kit");
        let mut text = serde_json::to_vec_pretty(&kit).expect("kit JSON");
        text.push(b'\n');
        put(&kit_dir.join("kit.json"), &text, 0o644)?;
        let mut layout = KitLayout::from_value(&json!({"kind": KIT_LAYOUT_KIND, "kit": kit_dir}))?;
        layout.preloads = vec![guard_path.display().to_string(), HOST_LIBPYTHON.to_owned()];
        layout.library_dirs = LIBRARY_DIRS.iter().map(|d| self.kernels.join(d)).collect();
        layout.guard_table = Some(table_path);
        Ok(layout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mimo::device::kit::Kit;
    use crate::mimo::device::Stage;
    use crate::mimo::launch::{worker_env, FULL_LAST_LAYER, MAX_POSITIONS};

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mimo26f-installed-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Every path of the kit under `kernels`, with an empty file for each file.
    fn tree(kernels: &Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        each_path(&mut parsed_kit().unwrap(), &mut |p, directory| {
            assert!(!p.starts_with('/') && !p.split('/').any(|s| s == ".." || s.is_empty()), "{p}");
            assert!(p.starts_with("mimo26f/") || p.starts_with("runtime/"), "{p}");
            let full = kernels.join(&*p);
            if directory {
                std::fs::create_dir_all(&full).unwrap();
            } else {
                std::fs::create_dir_all(full.parent().unwrap()).unwrap();
                std::fs::write(&full, b"").unwrap();
                files.push(full);
            }
            Ok(())
        })
        .unwrap();
        for dir in LIBRARY_DIRS {
            std::fs::create_dir_all(kernels.join(dir)).unwrap();
        }
        files
    }

    #[test]
    fn an_installed_build_is_staged_into_the_run_directory() {
        let d = scratch("stage");
        let kernels = d.join("inferground-kernels");
        let files = tree(&kernels);
        // The 21 libraries of S5, the competitor's sampling module and the 3 MTP libraries, the 6 preloads,
        // TVM-FFI, cuBLAS and cuBLASLt, NCCL, the router, the TGV library, the CuTe runtime, the sampler, torch's
        // version file and the draft graph's 10 Triton cubins.
        assert_eq!(files.len(), 50);
        let run = d.join("run");
        let layout = Installed::find(&kernels).unwrap().stage(&run, b"guard").unwrap();
        assert!(layout.device);
        assert_eq!((layout.max_positions, layout.last_layer), (MAX_POSITIONS, FULL_LAST_LAYER));
        assert_eq!(layout.deepgemm_cache.as_deref(), Some(kernels.join("mimo26f/deepgemm").as_path()));
        // The staged kit is a whole S5 kit: every role, with the pins compiled in here.
        let kit = Kit::open(layout.kit.as_ref().unwrap()).unwrap();
        assert_eq!(kit.stage, Stage::S5);
        // The row sampler and the sampled verify need the competitor's sampling module.
        assert!(kit.library("flashinfer_sampling").is_ok());
        // MTP decoding (on by default) needs the kernel group mtp: the verify's libraries and the draft graph's
        // cubins, every fill specialization the engine launches.
        crate::mimo::serve_worker::mtp_libraries(&kit, layout.kit.as_ref().unwrap()).unwrap();
        let mtp = kit.mtp.as_ref().unwrap();
        assert!(mtp.rotate.file.path.starts_with(kernels.join("mimo26f/mtp")));
        assert_eq!(mtp.fill.len(), crate::mimo::device::kit::FILL_CUBIN_PINS.len());
        assert_eq!(kit.cuda_home, run.join("cuda-identity"));
        let mut named: Vec<&PathBuf> = kit.files().into_iter().map(|f| &f.path).collect();
        named.sort();
        let mut files: Vec<&PathBuf> = files.iter().collect();
        files.sort();
        assert_eq!(named, files);
        // No file of the host's: libpython comes from the launcher's preload.
        assert!(kit.preload.iter().all(|f| f.path.starts_with(kernels.join("runtime"))));
        let table = std::fs::read_to_string(layout.guard_table.as_ref().unwrap()).unwrap();
        assert_eq!(table.lines().next().unwrap(), format!("version\t{}/cuda-identity/bin/nvcc --version 2>&1", run.display()));
        for tool in ["nvcc", "cuobjdump"] {
            let mode = std::fs::metadata(run.join("cuda-identity/bin").join(tool)).unwrap().permissions().mode();
            assert_eq!(mode & 0o111, 0o111, "{tool}");
        }
        // The workers' environment: the guard first, the host's libpython, the wheels' libraries.
        let inherited = [("LD_LIBRARY_PATH", "/opt/x"), ("LD_PRELOAD", "/opt/x.so"), ("PATH", "/usr/bin")].map(|(k, v)| (k.to_string(), v.to_string()));
        let env = worker_env(&layout, &inherited);
        let get = |k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
        assert_eq!(get("LD_PRELOAD"), Some(format!("{}/guard/no-compile.so:libpython3.12.so.1.0", run.display()).as_str()));
        let dirs = get("LD_LIBRARY_PATH").unwrap();
        assert!(dirs.starts_with(kernels.join("runtime/nccl").to_str().unwrap()) && !dirs.contains("/opt/x"), "{dirs}");
        assert_eq!(get("IG_MIMO26F_GUARD_TABLE"), layout.guard_table.as_ref().and_then(|t| t.to_str()));
        assert_eq!(get("DG_JIT_CACHE_DIR"), kernels.join("mimo26f/deepgemm").to_str());
        assert_eq!(get("PATH"), Some("/usr/bin"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_missing_file_is_named() {
        let d = scratch("missing");
        let kernels = d.join("inferground-kernels");
        let e = Installed::find(&kernels).unwrap_err();
        assert!(e.contains("not installed") && e.contains("build.sh"), "{e}");
        for file in tree(&kernels) {
            std::fs::remove_file(&file).unwrap();
            let e = Installed::find(&kernels).unwrap_err();
            assert!(e.contains(file.to_str().unwrap()), "{e}");
            std::fs::write(&file, b"").unwrap();
        }
        std::fs::remove_dir_all(kernels.join("runtime/curand")).unwrap();
        assert!(Installed::find(&kernels).unwrap_err().contains("runtime/curand"));
        assert!(Installed::find(Path::new("inferground-kernels")).unwrap_err().contains("absolute"));
        assert!(Installed::find(Path::new("/opt/a b/inferground-kernels")).unwrap_err().contains("colon or a space"));
        let _ = std::fs::remove_dir_all(&d);
    }
}
