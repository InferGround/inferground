//! R-class artifact `deepgemm-jit`: the DeepGEMM JIT instances serve loads,
//! compiled by `prepare` on the CPU into DeepJIT's disk-cache layout.
//!
//! The cache key is DeepJIT's own (`deep_jit/runtime/runtime.hpp`
//! `Runtime::cache_key`): a two-lane FNV-1a over the extra signature, the
//! digest of `nvcc --version`, the joined compiler flags, the post-hook digest
//! (empty) and the source digest, which recursively hashes every included
//! header under one of the include prefixes. Computing it here, with the
//! user's nvcc and the shipped headers, gives the entry name the engine looks
//! up at serve time; the layout is `<root>/cache/<tag>.<key>/kernel.cubin`
//! plus the `.committed` marker (`deep_jit/cache/disk.hpp`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

/// DeepJIT's `hash::FNV1a`: two 64-bit FNV-1a lanes, every update prefixed with
/// its length (little-endian u64), finished with splitmix64 on each lane.
#[derive(Clone)]
pub struct Fnv1a {
    a: u64,
    b: u64,
}

impl Default for Fnv1a {
    fn default() -> Self {
        Self { a: 0xc6a4_a793_5bd1_e995, b: 0xff51_afd7_ed55_8ccd }
    }
}

impl Fnv1a {
    pub fn update(&mut self, data: &[u8]) -> &mut Self {
        let len = (data.len() as u64).to_le_bytes();
        for &byte in len.iter().chain(data) {
            self.a = (self.a ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
            self.b = (self.b ^ u64::from(byte)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        self
    }

    pub fn hex_digest(&self) -> String {
        fn split_mix(mut v: u64) -> u64 {
            v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            v ^ (v >> 31)
        }
        format!("{:016x}{:016x}", split_mix(self.a), split_mix(self.b))
    }
}

fn digest(data: &[u8]) -> String {
    Fnv1a::default().update(data).hex_digest()
}

/// DeepJIT's `Parser`: the source digest with every `#include <prefix...>`
/// header digested recursively (each header once per parser).
pub struct Parser {
    include_dirs: Vec<PathBuf>,
    prefixes: Vec<String>,
    cache: HashMap<String, String>,
}

impl Parser {
    pub fn new(include_dirs: Vec<PathBuf>, prefixes: Vec<String>) -> Self {
        Self { include_dirs, prefixes, cache: HashMap::new() }
    }

    fn include(&self, line: &str) -> Option<String> {
        const SPACE: &[char] = &[' ', '\t', '\x0c', '\x0b'];
        let line = line.trim_start_matches(SPACE).strip_prefix('#')?;
        let line = line.trim_start_matches(SPACE).strip_prefix("include")?;
        let line = line.trim_start_matches(SPACE);
        let open = line.chars().next().filter(|c| *c == '<' || *c == '"')?;
        let close = line[1..].find(['>', '"'])? + 1;
        let name = &line[1..close];
        // DeepJIT panics on these; the shipped sources never use them.
        if open != '<' || !line[close..].starts_with('>') || name.is_empty() {
            return None;
        }
        self.prefixes.iter().any(|p| name.starts_with(p.as_str())).then(|| name.to_string())
    }

    fn header(&mut self, name: &str) -> Result<String> {
        if let Some(hash) = self.cache.get(name) {
            return Ok(hash.clone());
        }
        let path = self
            .include_dirs
            .iter()
            .map(|dir| dir.join(name))
            .find(|p| p.exists())
            .with_context(|| format!("JIT header {name} not found in {:?}", self.include_dirs))?;
        let code = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let hash = self.source(&code)?;
        self.cache.insert(name.to_string(), hash.clone());
        Ok(hash)
    }

    /// `parse_into_hash`: the code itself, then each prefixed include in order.
    pub fn source(&mut self, code: &[u8]) -> Result<String> {
        let mut hash = Fnv1a::default();
        hash.update(code);
        for line in code.split(|b| *b == b'\n') {
            if let Some(name) = self.include(&String::from_utf8_lossy(line)) {
                let header = self.header(&name)?;
                hash.update(header.as_bytes());
            }
        }
        Ok(hash.hex_digest())
    }
}

/// `Runtime::cache_key` for one instance (no post hook).
pub fn cache_key(signature: &str, nvcc_version: &str, flags: &str, source_digest: &str) -> String {
    let mut hash = Fnv1a::default();
    hash.update(signature.as_bytes())
        .update(digest(nvcc_version.as_bytes()).as_bytes())
        .update(flags.as_bytes())
        .update(b"")
        .update(source_digest.as_bytes());
    hash.hex_digest()
}

/// One JIT instance: DeepJIT's cache tag, the generated `kernel.cu`, and the
/// flags its runtime passes (`--gpu-architecture=...` up to the include paths).
#[derive(Debug, Clone, Deserialize)]
pub struct Instance {
    pub tag: String,
    pub flags: String,
    pub source: String,
}

/// The checked-in instance list (`jit/deepgemm-instances.json`).
#[derive(Debug, Clone, Deserialize)]
pub struct InstanceList {
    /// `cutlass-<CUTLASS_VERSION>`, as ds41f-shim builds it.
    pub signature: String,
    pub prefixes: Vec<String>,
    pub instances: Vec<Instance>,
}

pub const INSTANCE_LIST: &str = include_str!("../jit/deepgemm-instances.json");

pub fn instance_list() -> Result<InstanceList> {
    serde_json::from_str(INSTANCE_LIST).context("jit/deepgemm-instances.json")
}

/// DeepEP's JIT instances (the Engram ABI library's runtime, prefix `EP`); their
/// flags carry the NCCL include directory as `{NCCL_INCLUDE}`.
pub const EP_INSTANCE_LIST: &str = include_str!("../jit/ep-instances.json");

pub fn ep_instance_list() -> Result<InstanceList> {
    serde_json::from_str(EP_INSTANCE_LIST).context("jit/ep-instances.json")
}

/// The placeholder of the NCCL include directory in DeepEP's flags.
pub const NCCL_INCLUDE: &str = "{NCCL_INCLUDE}";

/// The include directories ds41f-shim gives DeepJIT (`d41f_shim_vendor.cpp`).
pub fn include_dirs(deep_gemm_root: &Path, cutlass_include: &Path, cuda_home: &Path) -> Vec<PathBuf> {
    vec![
        deep_gemm_root.join("include"),
        cutlass_include.to_path_buf(),
        cuda_home.join("include"),
        cuda_home.join("include").join("cccl"),
    ]
}

/// The runtime wheels (kernels.toml dests under `inferground-kernels/runtime`)
/// whose `nvidia/cu13` trees together form the CUDA home the JIT needs:
/// bin/nvcc, nvvm/bin/cicc, include (crt, cccl, the runtime headers, and cuRAND's:
/// the MoE gate's epilogue includes <curand_kernel.h>, so without them every
/// sm100_bf16_mega_gate instance failed to compile).
pub const TOOLKIT_WHEELS: [&str; 6] =
    ["nvidia-cuda-nvcc", "nvidia-nvvm", "nvidia-cuda-crt", "nvidia-cuda-cccl", "nvidia-cuda-runtime", "nvidia-curand"];

/// The `.assembled` marker's content: the wheels the toolkit was merged from, so a toolkit
/// assembled from another list (one without cuRAND) is assembled again.
pub(crate) fn assembled_marker() -> String {
    TOOLKIT_WHEELS.join("\n") + "\n"
}

/// `out` is a toolkit assembled from today's wheel list.
pub fn toolkit_assembled(out: &Path) -> bool {
    std::fs::read_to_string(out.join(".assembled")).is_ok_and(|m| m == assembled_marker()) && out.join("bin/nvcc").is_file()
}

/// Merge the toolkit wheels' `nvidia/cu13` trees under `runtime` into `out`
/// (copies; wheels unpack without the executable bits, so `bin/*` and
/// `nvvm/bin/*` get 0o755). Idempotent: a complete `out` (its `.assembled`
/// marker naming the same wheels) is kept. Returns `out`.
pub fn assemble_toolkit(runtime: &Path, out: &Path) -> Result<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    if toolkit_assembled(out) {
        return Ok(out.to_path_buf());
    }
    let tmp = out.with_extension(format!("tmp-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    for wheel in TOOLKIT_WHEELS {
        let src = runtime.join(wheel).join("nvidia").join("cu13");
        if !src.is_dir() {
            bail!("CUDA toolkit wheel {wheel} is not installed ({} missing)", src.display());
        }
        copy_tree(&src, &tmp)?;
    }
    for dir in ["bin", "nvvm/bin"] {
        for entry in std::fs::read_dir(tmp.join(dir)).with_context(|| format!("{dir} in the toolkit"))?.flatten() {
            if entry.file_type()?.is_file() {
                std::fs::set_permissions(entry.path(), std::fs::Permissions::from_mode(0o755))?;
            }
        }
    }
    std::fs::write(tmp.join(".assembled"), assembled_marker())?;
    let _ = std::fs::remove_dir_all(out);
    std::fs::rename(&tmp, out).with_context(|| format!("publish {}", out.display()))?;
    Ok(out.to_path_buf())
}

fn copy_tree(src: &Path, dst: &Path) -> Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)?.flatten() {
        let (from, to) = (entry.path(), dst.join(entry.file_name()));
        if entry.file_type()?.is_dir() {
            copy_tree(&from, &to)?;
        } else {
            std::fs::copy(&from, &to).with_context(|| format!("copy {}", from.display()))?;
        }
    }
    Ok(())
}

/// `nvcc --version` exactly as DeepJIT reads it (stdout and stderr together).
pub fn nvcc_version(nvcc: &Path) -> Result<String> {
    let out = Command::new(nvcc).arg("--version").output().with_context(|| format!("run {}", nvcc.display()))?;
    if !out.status.success() {
        bail!("{} --version failed", nvcc.display());
    }
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    Ok(text)
}

/// Compile every instance into `<root>/cache/<tag>.<key>/` (skipping entries
/// already committed), `threads` nvcc processes at a time. Returns the entry
/// names in list order.
/// `subst` fills placeholders in the flags (`{NCCL_INCLUDE}`) before the key
/// is computed, as the runtime builds the same flags.
pub fn build(
    list: &InstanceList,
    root: &Path,
    nvcc: &Path,
    dirs: &[PathBuf],
    threads: usize,
    subst: &[(&str, String)],
) -> Result<Vec<String>> {
    let version = nvcc_version(nvcc)?;
    let mut parser = Parser::new(dirs.to_vec(), list.prefixes.clone());
    let mut filled = Vec::new();
    for inst in &list.instances {
        let mut inst = inst.clone();
        for (from, to) in subst {
            inst.flags = inst.flags.replace(from, to);
        }
        if inst.flags.contains('{') {
            bail!("{}: unfilled placeholder in its flags: {}", inst.tag, inst.flags);
        }
        filled.push(inst);
    }
    let mut jobs = Vec::new();
    for inst in &filled {
        let key = cache_key(&list.signature, &version, &inst.flags, &parser.source(inst.source.as_bytes())?);
        jobs.push((inst, format!("{}.{key}", inst.tag)));
    }
    let names: Vec<String> = jobs.iter().map(|(_, name)| name.clone()).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let errors = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((inst, name)) = jobs.get(i) else { break };
                if let Err(e) = compile_one(inst, name, root, nvcc, dirs) {
                    errors.lock().unwrap().push(format!("{name}: {e:#}"));
                }
            });
        }
    });
    let errors = errors.into_inner().unwrap();
    if !errors.is_empty() {
        bail!("{} of {} JIT instances failed: {}", errors.len(), jobs.len(), errors.join("; "));
    }
    Ok(names)
}

fn compile_one(inst: &Instance, name: &str, root: &Path, nvcc: &Path, dirs: &[PathBuf]) -> Result<()> {
    let entry = root.join("cache").join(name);
    if entry.join(".committed").is_file() {
        return Ok(());
    }
    let tmp = root.join("tmp").join(format!("{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    std::fs::write(tmp.join("kernel.cu"), &inst.source)?;
    let mut cmd = Command::new(nvcc);
    cmd.arg(tmp.join("kernel.cu")).arg("--cubin").arg("--output-file").arg(tmp.join("kernel.cubin"));
    cmd.args(inst.flags.split(' ').filter(|f| !f.is_empty()));
    for dir in dirs {
        cmd.arg("--include-path").arg(dir);
    }
    let out = cmd.output().with_context(|| format!("run {}", nvcc.display()))?;
    if !out.status.success() {
        bail!("nvcc failed: {}", String::from_utf8_lossy(&out.stderr).lines().take(5).collect::<Vec<_>>().join(" | "));
    }
    std::fs::write(tmp.join(".committed"), b"")?;
    std::fs::create_dir_all(entry.parent().unwrap())?;
    if std::fs::rename(&tmp, &entry).is_err() {
        // Another builder committed it first.
        let _ = std::fs::remove_dir_all(&tmp);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vendored_headers() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../vendor/DeepGEMM/deep_gemm/include")
    }

    /// The entry `sm100_fp8_fp4_mega_moe.1ee9d8f3ae0fb6bb6edd3147f45083e4` of the
    /// engine line's warm benchmark cache (DeepJIT built it with nvcc 13.2.86 and the
    /// benchmark overlay headers, byte-identical to the vendored ones): the key computed
    /// here from the vendored headers is that directory name.
    #[test]
    fn cache_key_reproduces_a_deepjit_entry() {
        let source = include_str!("../jit/testdata/sm100_fp8_fp4_mega_moe.kernel.cu");
        let version = include_str!("../jit/testdata/nvcc-13.2.86.version");
        let flags = "--gpu-architecture=sm_100f -O3 --compiler-options=-O3 --ptxas-options=--register-usage-level=10 \
-std=c++20 --compiler-options=-fPIC --compiler-options=-fconcepts --expt-relaxed-constexpr --expt-extended-lambda \
--diag-suppress=39,161,174,177,186,940 --compiler-options=-Wno-deprecated-declarations,-Wno-abi";
        let mut parser = Parser::new(vec![vendored_headers()], vec!["deep_gemm/".into()]);
        let source_digest = parser.source(source.as_bytes()).unwrap();
        assert_eq!(cache_key("cutlass-421", version, flags, &source_digest), "1ee9d8f3ae0fb6bb6edd3147f45083e4");
    }

    /// With nvcc and the CUTLASS headers at hand (`DS41F_JIT_PREPARE_TEST_CUTLASS`,
    /// and `DS41F_CUDA_HOME`, or `DS41F_JIT_PREPARE_TEST_RUNTIME`: an installed
    /// `inferground-kernels/runtime` whose toolkit wheels are assembled first),
    /// compile the test instance and check that the entry lands under the name
    /// DeepJIT gave it. CPU only (nvcc runs no kernel).
    #[test]
    fn build_writes_the_entry_deepjit_looks_up() {
        let Some(cutlass) = std::env::var_os("DS41F_JIT_PREPARE_TEST_CUTLASS") else { return };
        let scratch = std::env::temp_dir().join(format!("dsv41f-jit-toolkit-{}", std::process::id()));
        let cuda = match (std::env::var_os("DS41F_JIT_PREPARE_TEST_RUNTIME"), std::env::var_os("DS41F_CUDA_HOME")) {
            (Some(runtime), _) => assemble_toolkit(Path::new(&runtime), &scratch.join("toolkit")).unwrap(),
            (None, Some(cuda)) => PathBuf::from(cuda),
            (None, None) => return,
        };
        let nvcc = cuda.join("bin/nvcc");
        if nvcc_version(&nvcc).unwrap() != include_str!("../jit/testdata/nvcc-13.2.86.version") {
            return;
        }
        let list = InstanceList {
            signature: "cutlass-421".into(),
            prefixes: vec!["deep_gemm/".into()],
            instances: vec![Instance {
                tag: "sm100_fp8_fp4_mega_moe".into(),
                flags: "--gpu-architecture=sm_100f -O3 --compiler-options=-O3 --ptxas-options=--register-usage-level=10 \
-std=c++20 --compiler-options=-fPIC --compiler-options=-fconcepts --expt-relaxed-constexpr --expt-extended-lambda \
--diag-suppress=39,161,174,177,186,940 --compiler-options=-Wno-deprecated-declarations,-Wno-abi"
                    .into(),
                source: include_str!("../jit/testdata/sm100_fp8_fp4_mega_moe.kernel.cu").into(),
            }],
        };
        let root = std::env::temp_dir().join(format!("dsv41f-jit-build-{}", std::process::id()));
        let deep_gemm_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../vendor/DeepGEMM/deep_gemm");
        let dirs = include_dirs(&deep_gemm_root, Path::new(&cutlass), &cuda);
        let names = build(&list, &root, &nvcc, &dirs, 1, &[]).unwrap();
        assert_eq!(names, ["sm100_fp8_fp4_mega_moe.1ee9d8f3ae0fb6bb6edd3147f45083e4"]);
        let entry = root.join("cache").join(&names[0]);
        assert!(entry.join("kernel.cubin").is_file() && entry.join(".committed").is_file());
        if let Some(keep) = std::env::var_os("DS41F_JIT_PREPARE_TEST_KEEP") {
            std::fs::copy(entry.join("kernel.cubin"), keep).unwrap();
        }
        std::fs::remove_dir_all(&root).unwrap();
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[test]
    fn the_toolkit_is_assembled_from_the_wheels_with_executable_tools() {
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("dsv41f-toolkit-{}", std::process::id()));
        for (wheel, file) in [
            ("nvidia-cuda-nvcc", "bin/nvcc"),
            ("nvidia-nvvm", "nvvm/bin/cicc"),
            ("nvidia-cuda-crt", "include/crt/host_config.h"),
            ("nvidia-cuda-cccl", "include/cccl/cuda/std/version"),
            ("nvidia-cuda-runtime", "include/cuda_runtime.h"),
            ("nvidia-curand", "include/curand_kernel.h"),
        ] {
            let path = root.join("runtime").join(wheel).join("nvidia/cu13").join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, wheel).unwrap();
        }
        let home = assemble_toolkit(&root.join("runtime"), &root.join("toolkit")).unwrap();
        for file in ["bin/nvcc", "nvvm/bin/cicc", "include/crt/host_config.h", "include/cccl/cuda/std/version",
                     "include/cuda_runtime.h", "include/curand_kernel.h"] {
            assert!(home.join(file).is_file(), "{file}");
        }
        assert_eq!(std::fs::metadata(home.join("bin/nvcc")).unwrap().permissions().mode() & 0o777, 0o755);
        // A second call keeps the assembled tree.
        assert_eq!(assemble_toolkit(&root.join("runtime"), &root.join("toolkit")).unwrap(), home);
        // A toolkit assembled from another wheel list (an empty marker: before cuRAND joined) is
        // assembled again.
        std::fs::write(home.join(".assembled"), b"").unwrap();
        std::fs::remove_file(home.join("include/curand_kernel.h")).unwrap();
        assemble_toolkit(&root.join("runtime"), &root.join("toolkit")).unwrap();
        assert!(home.join("include/curand_kernel.h").is_file());
        std::fs::remove_dir_all(&root).unwrap();
        assert!(assemble_toolkit(&root.join("runtime"), &root.join("toolkit")).is_err());
    }

    #[test]
    fn includes_follow_deepjit_rules() {
        let parser = Parser::new(Vec::new(), vec!["deep_gemm/".into()]);
        assert_eq!(parser.include("  #  include <deep_gemm/a.cuh>").as_deref(), Some("deep_gemm/a.cuh"));
        assert_eq!(parser.include("#include <cute/tensor.hpp>"), None);
        assert_eq!(parser.include("#include \"deep_gemm/a.cuh\""), None);
        assert_eq!(parser.include("// #include <deep_gemm/a.cuh>"), None);
    }

    #[test]
    fn the_ep_list_names_nccl_by_placeholder() {
        let list = ep_instance_list().unwrap();
        assert_eq!((list.signature.as_str(), list.prefixes.as_slice()), ("", &["deep_ep/".to_string()][..]));
        assert_eq!(list.instances.len(), 4);
        assert!(list.instances.iter().all(|i| i.flags.contains(&format!("-I{NCCL_INCLUDE}")) && !i.flags.contains("/home/")));
    }

    #[test]
    fn the_instance_list_is_consistent() {
        let list = instance_list().unwrap();
        assert_eq!(list.signature, "cutlass-421");
        assert_eq!(list.prefixes, ["deep_gemm/"]);
        assert!(!list.instances.is_empty());
        let mut seen = std::collections::HashSet::new();
        for inst in &list.instances {
            assert!(inst.tag.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'), "{}", inst.tag);
            assert!(inst.flags.starts_with("--gpu-architecture=sm_100"), "{}", inst.tag);
            assert!(seen.insert((inst.tag.clone(), inst.source.clone(), inst.flags.clone())), "duplicate {}", inst.tag);
        }
    }

    /// Image requests route through the MoE gate with the per-token image mask
    /// (`kHasImageTokenMask`, template position 9 of `sm100_bf16_mega_gate_impl`);
    /// a list collected from text loads alone missed the prefill configurations of
    /// that call site, and serve compiled them on the first image requests (about
    /// 5 s each, 25 in an image acceptance run). Every configuration the gate
    /// heuristic picks for 1..65536 tokens is listed for the four image sites the
    /// non-original gate reaches (kHasMask x kHasPhysicalMap, no force_random).
    #[test]
    fn the_image_mask_gate_sites_are_listed() {
        let list = instance_list().unwrap();
        let gates: Vec<Vec<String>> = list
            .instances
            .iter()
            .filter(|i| i.tag == "sm100_bf16_mega_gate")
            .map(|i| {
                let body = &i.source[i.source.find("_impl<").unwrap() + 6..];
                body[..body.find('>').unwrap()].split(',').map(|p| p.trim().to_string()).collect()
            })
            .collect();
        for mask in ["false", "true"] {
            for physical in ["false", "true"] {
                let site: Vec<&Vec<String>> = gates
                    .iter()
                    .filter(|p| p[1] == "384" && p[9] == "true" && p[10] == mask && p[12] == "false" && p[13] == physical)
                    .collect();
                assert_eq!(site.len(), 20, "image gate site mask={mask} physical={physical}");
                for threads in ["128", "256", "384", "512", "640", "768", "896"] {
                    assert!(site.iter().any(|p| p[2] == threads), "mask={mask} physical={physical} threads={threads}");
                }
            }
        }
    }
}
