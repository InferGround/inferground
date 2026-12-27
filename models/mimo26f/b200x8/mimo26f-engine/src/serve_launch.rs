//! Launch of the eight rank workers of the capacity service this line was derived from (GLM-5.3's),
//! from compiled-in defaults, and the launch helpers `inferground serve` shares with it (worker
//! devices and environment, sessions).
//!
//! What mimo26f runs with. `inferground serve` takes from [`B200X8`] only the settings its serving
//! worker has: `active_per_rank`, `prefix_cache`, `mtp`, `swa_keys` and the front end's limits
//! (mimo26f-serve's profile). That worker schedules as SGLang 0.5.23 does per DP rank
//! (`mimo::device::serve`): prefill first, at most 2,048 prompt rows per rank and step, no mixed
//! steps, no prefill delay, no alignment of the ranks' prompt phases. The other scheduling fields
//! (`chunk_rows`, `resident_tokens`, `mtp_drafts`, `verify_graph`, `policy`, `prefill_delay`,
//! `mixed_steps`, `aligned_prefill`, `lookup_drafts`) are GLM-5.3's values, carried over with the
//! copied capacity service and its tests; none was measured on mimo26f, and the serving worker has
//! no such options. Where the runtime artifacts live is a [`Layout`].
use crate::serve_front::{Spec, WorkerSpec, RANKS};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The "model x hardware" defaults of one build.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Defaults {
    pub active_per_rank: u32,
    pub chunk_rows: u32,
    pub resident_tokens: u32,
    pub score_bytes: u64,
    pub mtp_drafts: u8,
    pub verify_graph: bool,
    pub policy: &'static str,
    pub prefill_delay: Option<u32>,
    pub mixed_steps: bool,
    /// The copied capacity service's aligned prompt phases across the ranks: on every other
    /// extend step each rank chunks the prompts it has not started before its partly prefilled
    /// ones, so the ranks' cheap first-position rows fall on the same steps. The serving worker
    /// does not align its ranks' prompt phases.
    pub aligned_prefill: bool,
    pub lookup_drafts: bool,
    /// The serving worker's prefix cache (`[scheduler] prefix_cache = true`): a radix tree per
    /// rank over its KV pool pages, hits checked against cold runs bit for bit. Off by default,
    /// as in the other models; its throughput against the cache off on the official load is
    /// not part of that check. Off writes no key, so a rank configuration without one runs
    /// with the cache off.
    pub prefix_cache: bool,
    /// MTP decoding on the serving worker (`[scheduler] mtp = true`): the checkpoint's three draft heads
    /// propose three tokens a step and the target verifies them, as SGLang's multi-layer EAGLE worker does.
    /// On by default, with the draft graph: the installed build fetches the kernels it needs (the kernel group
    /// mtp). `[scheduler] mtp = false` or `--disable-speculative-decoding` turns it off. (`mtp_drafts`,
    /// `verify_graph` and `lookup_drafts` are the older service's and the serving worker does not read them.)
    pub mtp: bool,
    /// Keys a sliding-window query reads, itself included (`[scheduler] swa_keys`): 129 by default, SGLang's
    /// FA4 window (128, 0); 128 is the checkpoint's `sliding_window` as the reference implementation's mask
    /// reads it. Either way the prefix cache keeps one page before a hit.
    pub swa_keys: u32,
    /// SGLang's `--prefill-decode-interval` on the serving worker (`[scheduler] prefill_decode_interval`):
    /// after a step in which any rank extended, the next this many steps take no prompt piece on any rank.
    /// 0 (the default) never defers a prefill.
    pub prefill_decode_interval: u32,
    /// The order of a rank's waiting requests (`[scheduler] schedule_policy`, SGLang's `--schedule-policy`):
    /// `fcfs` (the default), or `shortest-prefill-first`, by the prompt tokens in no cache tier; the latter takes
    /// effect with `prefix_cache` only.
    pub schedule_policy: crate::mimo::device::serve::QueuePolicy,
    /// SGLang's prefill delayer on the serving worker (`[scheduler] prefill_delayer_max_delay_passes`, its
    /// `--prefill-delayer-max-delay-passes`): a rank holds a new prompt back until every rank could take one, this
    /// many passes less one at most. 0 (the default) turns it off; SGLang's own default, once on, is 30.
    pub prefill_delayer_max_delay_passes: u32,
    /// The delayer's low watermark in thousandths (`[scheduler] prefill_delayer_low_watermark`, a share of the
    /// KV pools, SGLang's `--prefill-delayer-token-usage-low-watermark`): a rank that could take a prompt and uses
    /// less lets every rank go. 0 (the default): none.
    pub prefill_delayer_low_watermark_permille: u32,
    /// The host tier's full-attention pages per sliding-window unit (`[scheduler] host_swa_ratio`): a cached
    /// prefix needs the sliding-window page of its last page only, so the host keeps one unit per this many
    /// pages of its budget (see `crate::mimo::device::host_tier::host_split`). Read only with a host tier.
    pub host_swa_ratio: u32,
    /// The host tier behind the prefix cache: bytes for the whole server (`--kv-host-cache-size`,
    /// split evenly over the ranks); 0 turns it off. Only with `prefix_cache`.
    pub host_cache_bytes: u64,
    /// The disk tier behind the host tier (`--kv-disk-cache-dir`, `--kv-disk-cache-size`): an
    /// absolute directory shared by every rank, and the size limit of its files.
    pub disk_cache: Option<(std::path::PathBuf, u64)>,
    /// Where `host_cache_bytes` came from, for the ranks' `HOST_TIER` lines: the source
    /// (`auto`, `user`, `default`, `off(default)`), the free host memory and the reserve it was based on.
    pub host_cache_origin: Option<(String, Option<u64>, Option<u64>)>,
    pub sync_timeout_ms: u64,
    /// Front end: requests submitted but not admitted before `Busy` (`--max-queued-requests`).
    pub queue_capacity: usize,
    pub request_timeout: Duration,
    pub ready_timeout: Duration,
}

/// `hw-b200x8`. The serving worker's settings (`active_per_rank`, `resident_tokens`, `prefix_cache`, `mtp`,
/// `swa_keys`) are mimo26f's; the capacity service's scheduling fields are GLM-5.3's (see the module
/// documentation).
pub const B200X8: Defaults = Defaults {
    // Up to 32 running requests per rank (the decode graphs: SGLang's capture list cut at 32).
    active_per_rank: 32,
    // Each rank's full-attention KV pool (`[scheduler] resident_tokens`): the 2^20-token context of one
    // request; the serving worker adds the reserved page 0.
    resident_tokens: 1_048_576,
    // The capacity service's fields, GLM-5.3's values (the serving worker has no such options).
    chunk_rows: 4096,
    score_bytes: 536_870_912,
    mtp_drafts: 3,
    verify_graph: true,
    policy: "prefill_first",
    prefill_delay: None,
    mixed_steps: true,
    aligned_prefill: true,
    lookup_drafts: true,
    prefix_cache: false,
    // On by default: perf.official C256 on 8xB200, 12,530.5 output tok/s with it (draft graph on, mean
    // acceptance length 3.95) against 10,329.5 without.
    mtp: true,
    swa_keys: 129,
    prefill_decode_interval: 0,
    schedule_policy: crate::mimo::device::serve::QueuePolicy::Fcfs,
    prefill_delayer_max_delay_passes: 0,
    prefill_delayer_low_watermark_permille: 0,
    // A unit per 16 pages: a 2,048-token prefix on average.
    host_swa_ratio: crate::mimo::device::host_tier::DEFAULT_GA_PAGES_PER_SWA_UNIT,
    // The server's `--kv-host-cache-size` and disk options replace these at launch.
    host_cache_bytes: 0,
    disk_cache: None,
    host_cache_origin: None,
    sync_timeout_ms: 120_000,
    queue_capacity: 256,
    request_timeout: Duration::from_secs(1500),
    ready_timeout: Duration::from_secs(500),
};

/// A bundle directory and the SHA-256 of its `manifest.json`, as the worker checks it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bundle {
    pub directory: PathBuf,
    pub manifest_sha256: String,
}

/// Where every runtime artifact of one build lives (K artifacts next to the binary, W
/// artifacts under the cache directory). Paths are absolute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub checkpoint: PathBuf,
    pub dense: Bundle,
    pub norm: Bundle,
    pub head: Bundle,
    pub router: Bundle,
    pub moe: Bundle,
    pub prefill: Bundle,
    pub leaves: PathBuf,
    pub fp8: PathBuf,
    pub sdk: PathBuf,
    pub rope: PathBuf,
    pub projection: PathBuf,
    /// DeepGEMM and DeepEP JIT caches, frozen at build time (the worker refuses compilers).
    pub deepgemm_cache: PathBuf,
    pub deepep_cache: PathBuf,
    /// `LD_PRELOAD` of every worker, in order (the compiler-refusal guard first).
    pub preloads: Vec<PathBuf>,
    pub library_directories: Vec<PathBuf>,
    /// The NCCL library whose unique id the front end creates.
    pub nccl_library: PathBuf,
    /// Where the moe bundle's DeepGEMM provider and DeepEP transport find their packages.
    /// `None`: the moe manifest names them (a measured stage); an installed build's moe
    /// manifest carries no host path, so the launcher passes them (`MOE_ROOTS`).
    pub roots: Option<RuntimeRoots>,
    /// The guard's table of accepted commands (`IG_MIMO26F_GUARD_TABLE`), written by
    /// [`stage_installed`]; `None` for a measured stage, whose guard has its table built in.
    pub guard_table: Option<PathBuf>,
}

/// Dependency roots of the moe bundle (see [`Layout::roots`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeRoots {
    /// The DeepGEMM provider package (`deep_gemm/`: `_C.so` and its JIT headers).
    pub deepgemm: PathBuf,
    /// DeepEP's JIT headers (`include/`).
    pub deep_ep: PathBuf,
    /// NCCL headers and library (`include/`, `lib/`).
    pub nccl: PathBuf,
    /// The toolkit directory DeepGEMM and DeepEP are given. Only `bin/nvcc` and
    /// `bin/cuobjdump` must exist and be executable; the guard answers the two commands they
    /// issue, so neither runs. An installed build gets a placeholder toolkit in its run
    /// directory ([`stage_installed`]); no host CUDA toolkit is needed.
    pub cuda: PathBuf,
}

/// The moe manifest key of each root and the worker variable that carries it when the
/// manifest does not.
pub const MOE_ROOTS: [(&str, &str); 4] = [
    ("deepgemm_root", "IG_MIMO26F_MOE_DEEPGEMM_ROOT"),
    ("deep_ep_root", "IG_MIMO26F_MOE_DEEP_EP_ROOT"),
    ("nccl_root", "IG_MIMO26F_MOE_NCCL_ROOT"),
    ("cuda_root", "IG_MIMO26F_MOE_CUDA_ROOT"),
];

impl RuntimeRoots {
    fn env(&self) -> [(&'static str, String); 5] {
        let s = |p: &Path| p.display().to_string();
        [
            (MOE_ROOTS[0].1, s(&self.deepgemm)),
            (MOE_ROOTS[1].1, s(&self.deep_ep)),
            (MOE_ROOTS[2].1, s(&self.nccl)),
            (MOE_ROOTS[3].1, s(&self.cuda)),
            // deep_jit looks for its toolkit in CUDA_HOME first (find_cuda_toolkit).
            ("CUDA_HOME", s(&self.cuda)),
        ]
    }
}

/// `nvcc --version` of the toolkit the frozen DeepGEMM cache was built with (each entry's
/// `compiler_info.version`), part of every DeepGEMM cache key. The workers never run nvcc:
/// the guard (`native/guard/r5-nvcc-version.inc`) answers the version query with these bytes.
pub const NVCC_VERSION: &str = "nvcc: NVIDIA (R) Cuda compiler driver\n\
Copyright (c) 2005-2025 NVIDIA Corporation\n\
Built on Wed_Aug_20_01:58:59_PM_PDT_2025\n\
Cuda compilation tools, release 13.0, V13.0.88\n\
Build cuda_13.0.r13.0/compiler.36424714_0\n";

/// DeepEP's JIT cache digest (`csrc/utils/hash.hpp`): two seeded FNV-1a 64 passes, each with
/// a splitmix64 finish, as 32 lowercase hex digits.
pub fn deepep_digest(data: &[u8]) -> String {
    let mut out = String::with_capacity(32);
    for seed in [0xc6a4_a793_5bd1_e995u64, 0x9e37_79b9_7f4a_7c15] {
        let mut state = seed;
        for &byte in data {
            state = (state ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        state = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        state = (state ^ (state >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        out += &format!("{:016x}", state ^ (state >> 31));
    }
    out
}

/// The cache key DeepEP gives the kernel `name` with source `code` when opened with these
/// roots (`csrc/jit/compiler.hpp`: `name $$ signature $$ flags $$ code`). The flags name the
/// NCCL and DeepEP include directories by absolute path, so the key follows the install; the
/// signature is the frozen nvcc identity the guard serves (13.0) and the arch is B200's.
pub fn deepep_key(name: &str, deep_ep_root: &Path, nccl_root: &Path, code: &[u8]) -> String {
    let flags = format!(
        "-std=c++20 --diag-suppress=39,161,174,177,186,940,3012 --ptxas-options=--register-usage-level=10 \
         -I {}/include -I{}/include --gpu-architecture=sm_100f \
         --compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi -O3 \
         --expt-relaxed-constexpr --expt-extended-lambda",
        nccl_root.display(),
        deep_ep_root.display()
    );
    let mut text = Vec::with_capacity(name.len() + flags.len() + code.len() + 16);
    for (i, part) in [name.as_bytes(), b"NVCC13.0", flags.as_bytes(), code].iter().enumerate() {
        if i > 0 {
            text.extend_from_slice(b"$$");
        }
        text.extend_from_slice(part);
    }
    deepep_digest(&text)
}

/// Prepares the run directory of an installed layout: the guard (`guard` bytes, built from
/// `native/guard/no_compile.c`) and its table, and the DeepEP cache under the keys of this
/// install (each entry a link to the shipped one). Returns the layout the workers get: the
/// guard preloaded first, EP_JIT_CACHE_DIR in the run directory, IG_MIMO26F_GUARD_TABLE set.
pub fn stage_installed(layout: &Layout, run_dir: &Path, guard: &[u8]) -> Result<Layout, String> {
    use std::os::unix::fs::{symlink, PermissionsExt};
    let roots = layout.roots.as_ref().ok_or("only an installed layout is staged")?;
    let io = |what: &str, e: std::io::Error| format!("staging {what}: {e}");
    let guard_dir = run_dir.join("guard");
    std::fs::create_dir_all(&guard_dir).map_err(|e| io("the guard directory", e))?;
    let guard_path = guard_dir.join("no-compile.so");
    std::fs::write(&guard_path, guard).map_err(|e| io("the guard", e))?;
    std::fs::set_permissions(&guard_path, std::fs::Permissions::from_mode(0o755)).map_err(|e| io("the guard", e))?;
    // The placeholder toolkit: DeepGEMM and DeepEP only check that these two exist and are
    // executable; the guard answers their commands, and seccomp refuses any exec.
    let toolkit = run_dir.join("cuda-identity");
    std::fs::create_dir_all(toolkit.join("bin")).map_err(|e| io("the toolkit placeholder", e))?;
    for tool in ["nvcc", "cuobjdump"] {
        let path = toolkit.join("bin").join(tool);
        std::fs::write(&path, format!("#!/bin/sh\necho \"{tool}: placeholder of the GLM-5.3 workers, which never compile\" >&2\nexit 1\n"))
            .map_err(|e| io("the toolkit placeholder", e))?;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).map_err(|e| io("the toolkit placeholder", e))?;
    }
    // Both spellings DeepGEMM and DeepEP may build the nvcc path from: as given and resolved.
    let mut cuda = vec![toolkit.clone()];
    if let Ok(real) = toolkit.canonicalize() {
        if real != toolkit {
            cuda.push(real);
        }
    }
    let mut table = String::new();
    for c in &cuda {
        table += &format!("version\t{}/bin/nvcc --version 2>&1\n", c.display());
    }
    let manifest_path = layout.deepep_cache.join("manifest.json");
    let manifest: Value = serde_json::from_slice(&std::fs::read(&manifest_path).map_err(|e| io("the DeepEP manifest", e))?)
        .map_err(|e| format!("DeepEP manifest {}: {e}", manifest_path.display()))?;
    let kernels = manifest["kernels"].as_array().ok_or("DeepEP manifest has no kernels")?;
    let cache = run_dir.join("deepep");
    std::fs::create_dir_all(cache.join("cache")).map_err(|e| io("the DeepEP cache", e))?;
    for row in kernels {
        let (Some(name), Some(shipped), Some(entry)) = (row["name"].as_str(), row["cache_key"].as_str(), row["entry"].as_str())
        else {
            return Err("DeepEP manifest kernel without name, cache_key or entry".into());
        };
        if name.contains(['/', '\t', '\n']) || entry.contains(['\t', '\n']) || shipped.contains('/') {
            return Err(format!("DeepEP manifest kernel {name} has an unusable name or entry"));
        }
        let source = layout.deepep_cache.join("cache").join(format!("kernel.{name}.{shipped}"));
        let code = std::fs::read(source.join("kernel.cu")).map_err(|e| io(&format!("DeepEP kernel {name}"), e))?;
        let key = deepep_key(name, &roots.deep_ep, &roots.nccl, &code);
        let dir = cache.join("cache").join(format!("kernel.{name}.{key}"));
        symlink(&source, &dir).map_err(|e| io(&format!("DeepEP kernel {name}"), e))?;
        for c in &cuda {
            table += &format!(
                "symbols\t{}/bin/cuobjdump -symbols {}/kernel.cubin 2>&1\tSTT_FUNC         STB_GLOBAL STO_ENTRY      {entry}\n",
                c.display(),
                dir.display()
            );
        }
    }
    let table_path = guard_dir.join("table.tsv");
    std::fs::write(&table_path, table).map_err(|e| io("the guard table", e))?;
    let mut staged = layout.clone();
    if let Some(r) = staged.roots.as_mut() {
        r.cuda = toolkit;
    }
    staged.preloads.insert(0, guard_path);
    staged.deepep_cache = cache;
    staged.guard_table = Some(table_path);
    Ok(staged)
}

/// The kernel groups of an installed build, under `<exe_dir>/inferground-kernels/mimo26f/`
/// (class K: release assets the build fetches and checks against `kernels.toml`).
pub const KERNEL_GROUPS: &[&str] = &[
    "dense", "norm", "head", "router", "moe", "prefill", "leaves", "fp8", "sdk", "projection", "rope",
    "deepgemm", "deepep", "deepgemm-runtime", "deepep-runtime",
];

/// The CuTe DSL runtime the norm kernels load, under `<exe_dir>/inferground-kernels/runtime/`.
const CUTE_DSL_RUNTIME: &str = "cutlass-dsl/nvidia_cutlass_dsl/cu13/lib/libcute_dsl_runtime.so";

/// Wheels of the pinned runtime (`<exe_dir>/inferground-kernels/runtime/<dest>`) whose
/// libraries the CUDA 13 wheels install under `nvidia/cu13/lib`.
const CU13_WHEELS: &[&str] = &["cuda", "cublas", "cufft", "cufile", "curand", "cusparse", "nvrtc", "cupti", "nvjitlink"];

/// Host libraries the workers preload by name (the dynamic loader finds them): the CUDA
/// driver and the Python runtime the DeepGEMM provider links. Prerequisites of the host,
/// never shipped.
pub const HOST_PRELOADS: &[&str] = &["libcuda.so.1", "libpython3.12.so.1.0"];

fn text<'a>(v: &'a Value, what: &str) -> Result<&'a str, String> {
    v.as_str().ok_or_else(|| format!("layout {what} must be text"))
}
fn absolute(v: &Value, what: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(text(v, what)?);
    if !path.is_absolute() || path.components().any(|c| c == std::path::Component::ParentDir) {
        return Err(format!("layout {what} must be an absolute path"));
    }
    Ok(path)
}
fn bundle(v: &Value, what: &str) -> Result<Bundle, String> {
    let digest = text(&v["manifest_sha256"], what)?;
    if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()) {
        return Err(format!("layout {what} manifest_sha256 must be lowercase hexadecimal"));
    }
    Ok(Bundle { directory: absolute(&v["directory"], what)?, manifest_sha256: digest.to_owned() })
}
fn paths(v: &Value, what: &str) -> Result<Vec<PathBuf>, String> {
    v.as_array()
        .ok_or_else(|| format!("layout {what} must be a list"))?
        .iter()
        .map(|p| absolute(p, what))
        .collect()
}

impl Layout {
    /// From the manifest of a measured stage (`derive_inferground_stage.py` output): the same
    /// artifacts, checkpoint, preloads and libraries the official runs used.
    pub fn from_stage_manifest(m: &Value) -> Result<Self, String> {
        let a = &m["artifacts"];
        let nn = &a["nn"];
        Ok(Self {
            checkpoint: absolute(&m["checkpoint"], "checkpoint")?,
            dense: bundle(&nn["dense"], "dense")?,
            norm: bundle(&nn["norm"], "norm")?,
            head: bundle(&nn["head"], "head")?,
            router: bundle(&nn["router"], "router")?,
            moe: bundle(&nn["moe"], "moe")?,
            prefill: bundle(&nn["prefill"], "prefill")?,
            leaves: absolute(&a["leaves"], "leaves")?,
            fp8: absolute(&a["fp8"], "fp8")?,
            sdk: absolute(&a["sdk"], "sdk")?,
            rope: absolute(&a["rope"], "rope")?,
            projection: absolute(&a["projection"], "projection")?,
            deepgemm_cache: absolute(&m["deepgemm"]["path"], "deepgemm")?,
            deepep_cache: absolute(&m["deepep"]["path"], "deepep")?,
            preloads: m["preloads"]
                .as_array()
                .ok_or("layout preloads must be a list")?
                .iter()
                .map(|row| absolute(&row["path"], "preload"))
                .collect::<Result<_, _>>()?,
            library_directories: paths(&m["library_directories"], "library directory")?,
            nccl_library: absolute(&m["nccl_library"], "nccl_library")?,
            roots: None,
            guard_table: None,
        })
    }

    /// The layout of an installed build: every path under `kernels` (the
    /// `inferground-kernels` directory next to the binary) and the checkpoint. The official
    /// stage's preloads and library directories, in its order, with each venv or toolkit
    /// library replaced by the byte-identical one of the pinned runtime (checked by sha256).
    /// The guard, the toolkit placeholder and the DeepEP cache keys of this install are added
    /// per run by [`stage_installed`].
    pub fn from_installed(kernels: &Path, checkpoint: &Path) -> Result<Self, String> {
        for (what, p) in [("kernels directory", kernels), ("checkpoint", checkpoint)] {
            if !p.is_absolute() || p.components().any(|c| c == std::path::Component::ParentDir) {
                return Err(format!("layout {what} must be an absolute path"));
            }
        }
        let g = kernels.join("mimo26f");
        let runtime = kernels.join("runtime");
        let group = |name: &str| -> Result<PathBuf, String> {
            let dir = g.join(name);
            if !dir.is_dir() {
                return Err(format!(
                    "glm-5.3 kernel group {name} is not installed ({}); rebuild with ./build.sh --model mimo26f",
                    dir.display()
                ));
            }
            Ok(dir)
        };
        let bundle = |name: &str| -> Result<Bundle, String> {
            let directory = group(name)?;
            let path = directory.join("manifest.json");
            let bytes = std::fs::read(&path).map_err(|e| format!("glm-5.3 kernel group {name}: {}: {e}", path.display()))?;
            Ok(Bundle { directory, manifest_sha256: crate::mtp_head::sha256_hex(&bytes) })
        };
        let file = |path: PathBuf| -> Result<PathBuf, String> {
            if !path.is_file() {
                return Err(format!("glm-5.3 runtime file is not installed: {}; rebuild with ./build.sh --model mimo26f", path.display()));
            }
            Ok(path)
        };
        let directory = |path: PathBuf| -> Result<PathBuf, String> {
            if !path.is_dir() {
                return Err(format!("glm-5.3 runtime directory is not installed: {}; rebuild with ./build.sh --model mimo26f", path.display()));
            }
            Ok(path)
        };
        let torch = runtime.join("torch/torch/lib");
        let tvm_ffi = runtime.join("tvm-ffi/tvm_ffi/lib");
        let nccl = runtime.join("nccl/nvidia/nccl");
        let nccl_library = file(nccl.join("lib/libnccl.so.2"))?;
        let deepgemm_runtime = group("deepgemm-runtime")?;
        // What the sdk and norm release assets leave to the wheels: the FMHA cubins and the
        // CuTe DSL runtime (byte-identical to the wheels'; the engine loads them from these paths).
        group("flashinfer-cubin")?;
        file(runtime.join(CUTE_DSL_RUNTIME))?;
        // The compiler-refusal guard goes first; [`stage_installed`] puts it in front.
        let mut preloads = vec![PathBuf::from(HOST_PRELOADS[0])];
        preloads.push(file(runtime.join("cuda/nvidia/cu13/lib/libcudart.so.13"))?);
        preloads.push(nccl_library.clone());
        for lib in ["libc10.so", "libc10_cuda.so", "libtorch_cpu.so", "libtorch_cuda.so", "libtorch.so"] {
            preloads.push(file(torch.join(lib))?);
        }
        preloads.push(file(tvm_ffi.join("libtvm_ffi.so"))?);
        preloads.push(PathBuf::from(HOST_PRELOADS[1]));
        preloads.push(file(deepgemm_runtime.join("_C.so"))?);
        let mut library_directories = vec![directory(torch)?, directory(tvm_ffi)?, directory(nccl.join("lib"))?];
        for wheel in CU13_WHEELS {
            library_directories.push(directory(runtime.join(wheel).join("nvidia/cu13/lib"))?);
        }
        for lib in ["cudnn/nvidia/cudnn/lib", "cusparselt/nvidia/cusparselt/lib", "nvshmem/nvidia/nvshmem/lib"] {
            library_directories.push(directory(runtime.join(lib))?);
        }
        Ok(Self {
            checkpoint: checkpoint.to_path_buf(),
            dense: bundle("dense")?,
            norm: bundle("norm")?,
            head: bundle("head")?,
            router: bundle("router")?,
            moe: bundle("moe")?,
            prefill: bundle("prefill")?,
            leaves: group("leaves")?,
            fp8: group("fp8")?,
            sdk: group("sdk")?,
            rope: group("rope")?,
            projection: group("projection")?,
            deepgemm_cache: group("deepgemm")?,
            deepep_cache: group("deepep")?,
            preloads,
            library_directories,
            nccl_library,
            roots: Some(RuntimeRoots {
                deepgemm: deepgemm_runtime,
                deep_ep: group("deepep-runtime")?,
                nccl: directory(nccl)?,
                cuda: PathBuf::new(),
            }),
            guard_table: None,
        })
    }

    fn artifacts(&self) -> Value {
        let b = |b: &Bundle| json!({"directory": b.directory, "manifest_sha256": b.manifest_sha256});
        json!({
            "nn": {"dense": b(&self.dense), "norm": b(&self.norm), "head": b(&self.head),
                   "router": b(&self.router), "moe": b(&self.moe), "prefill": b(&self.prefill)},
            "leaves": self.leaves, "fp8": self.fp8, "sdk": self.sdk,
            "rope": self.rope, "projection": self.projection,
        })
    }
}

/// One rank's worker configuration (`configurations` plus the `service` block of
/// `launch_spec`). The NCCL id comes from the front end (`IG_MIMO26F_NCCL_COOKIE`).
pub fn worker_config(
    layout: &Layout,
    defaults: &Defaults,
    rank: u8,
    session: &str,
    source_commit: &str,
    sync: &Path,
) -> Value {
    let mut service = Map::new();
    service.insert("sync".into(), json!(sync));
    service.insert("sync_timeout_ms".into(), json!(defaults.sync_timeout_ms));
    service.insert("policy".into(), json!(defaults.policy));
    if let Some(delay) = defaults.prefill_delay {
        service.insert("prefill_delay".into(), json!(delay));
    }
    if defaults.mixed_steps {
        service.insert("mixed_steps".into(), json!(true));
    }
    if defaults.aligned_prefill {
        service.insert("aligned_prefill".into(), json!(true));
    }
    if defaults.lookup_drafts {
        service.insert("lookup_drafts".into(), json!(true));
    }
    if defaults.prefix_cache {
        service.insert("prefix_cache".into(), json!(true));
        let host = defaults.host_cache_bytes / RANKS as u64;
        if host > 0 {
            service.insert("host_cache_bytes".into(), json!(host));
            if let Some((source, available, reserve)) = &defaults.host_cache_origin {
                service.insert(
                    "host_cache_origin".into(),
                    json!({"source": source, "available": available, "reserve": reserve}),
                );
            }
            if let Some((dir, bytes)) = &defaults.disk_cache {
                service.insert("disk_cache_dir".into(), json!(dir));
                service.insert("disk_cache_bytes".into(), json!(bytes));
            }
        }
    }
    json!({
        "version": 1, "rank": rank, "session": session, "source_commit": source_commit,
        "checkpoint": layout.checkpoint, "artifacts": layout.artifacts(),
        "active_per_rank": defaults.active_per_rank, "chunk_rows": defaults.chunk_rows,
        "resident_tokens": defaults.resident_tokens, "score_bytes": defaults.score_bytes,
        // Without MTP the worker takes one (unused) draft count.
        "mtp": defaults.mtp_drafts > 0, "mtp_drafts": defaults.mtp_drafts.max(1),
        "verify_graph": defaults.verify_graph,
        "service": Value::Object(service),
    })
}

/// Variables a worker inherits from the launching process; everything else is set here.
/// `TESTKIT_RUN_ID` only marks the process tree (testkit finds and reaps a run's processes
/// by it); no worker reads it.
const INHERITED: &[&str] = &["PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "TZ", "TESTKIT_RUN_ID"];

/// Comma-separated names of further variables every worker inherits unchanged (unset or
/// empty: none), for a deployment's own process-tree markers, e.g. the variable a job
/// runner finds and reaps its processes by. A name the launcher sets itself (`worker_env`)
/// keeps the launcher's value.
pub const INHERIT_ENV: &str = "INFERGROUND_INHERIT_ENV";

/// The names `INHERIT_ENV` lists in `inherited` (blank entries skipped).
fn listed_names(inherited: &[(String, String)]) -> Vec<&str> {
    inherited
        .iter()
        .filter(|(k, _)| k == INHERIT_ENV)
        .flat_map(|(_, v)| v.split(','))
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .collect()
}

/// Refuses a launch from a process that hides the GPUs: `IG_NO_CUDA` set (any non-empty
/// value, as build.sh reads it) or `CUDA_VISIBLE_DEVICES` set to the empty string.
/// `worker_env` gives every worker all eight cards whatever the launcher had, so without
/// this check a CPU-only shell that runs `serve` would still open a context on each card.
/// Call it before anything is written or spawned; `--print-config` never launches.
pub fn refuse_hidden_gpus(inherited: &[(String, String)]) -> Result<(), String> {
    let get = |name: &str| inherited.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str());
    if get("IG_NO_CUDA").is_some_and(|v| !v.is_empty()) {
        return Err("IG_NO_CUDA is set: this process may not use the GPUs, so no workers are \
                    started (serve --print-config needs no workers)"
            .into());
    }
    if get("CUDA_VISIBLE_DEVICES").is_some_and(|v| v.trim().is_empty()) {
        return Err("CUDA_VISIBLE_DEVICES is empty: this process sees no GPUs, so no workers \
                    are started (serve --print-config needs no workers)"
            .into());
    }
    Ok(())
}

/// The GPUs of a launch with no `CUDA_VISIBLE_DEVICES`: all eight, in order (what a broker
/// lease sets too).
pub const DEFAULT_DEVICES: &str = "0,1,2,3,4,5,6,7";

/// The line the launcher prints when it takes `DEFAULT_DEVICES`.
pub const DEFAULT_DEVICES_NOTE: &str =
    "mimo26f: CUDA_VISIBLE_DEVICES is unset; the workers use GPUs 0..7 (export CUDA_VISIBLE_DEVICES to choose others)";

/// The workers' `CUDA_VISIBLE_DEVICES`: the launcher's value when it is set and not blank,
/// unchanged (a deployment may choose other cards or another order; rank R uses the R-th
/// listed card), else `DEFAULT_DEVICES`. The flag is true when the default was taken. A
/// blank value never gets here from a launch: `refuse_hidden_gpus` refuses it first.
pub fn worker_devices(inherited: &[(String, String)]) -> (String, bool) {
    match inherited.iter().find(|(k, _)| k == "CUDA_VISIBLE_DEVICES") {
        Some((_, v)) if !v.trim().is_empty() => (v.clone(), false),
        _ => (DEFAULT_DEVICES.to_owned(), true),
    }
}

/// One rank's environment (`environment` of GLM-5.3's `capacity_runtime.py`): the fixed backend
/// switches, the frozen JIT caches and the preloads. `inherited` supplies `INHERITED`, the
/// names `INHERIT_ENV` lists and any `IG_MIMO26F_DEBUG_*` switch, which is passed through (and
/// reported by the worker), and `CUDA_VISIBLE_DEVICES` (`worker_devices`).
pub fn worker_env(layout: &Layout, rank: u8, inherited: &[(String, String)]) -> Vec<(String, String)> {
    let join = |paths: &[PathBuf]| paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(":");
    let listed = listed_names(inherited);
    let mut env: Vec<(String, String)> = inherited
        .iter()
        .filter(|(k, _)| INHERITED.contains(&k.as_str()) || listed.contains(&k.as_str()) || k.starts_with("IG_MIMO26F_DEBUG_"))
        .cloned()
        .collect();
    let fixed: [(&str, String); 18] = [
        ("LD_PRELOAD", join(&layout.preloads)),
        ("LD_LIBRARY_PATH", join(&layout.library_directories)),
        ("CUDA_VISIBLE_DEVICES", worker_devices(inherited).0),
        ("CUDA_DISABLE_PTX_JIT", "1".into()),
        ("CUDA_MODULE_LOADING", "EAGER".into()),
        ("DG_JIT_CACHE_DIR", layout.deepgemm_cache.display().to_string()),
        ("DG_JIT_USE_NVRTC", "0".into()),
        ("EP_JIT_CACHE_DIR", layout.deepep_cache.display().to_string()),
        ("EP_DISABLE_GIN", "1".into()),
        ("EP_REUSE_NCCL_COMM", "0".into()),
        ("OMP_NUM_THREADS", "1".into()),
        ("TVM_FFI_DISABLE_TORCH_C_DLPACK", "1".into()),
        ("HF_HUB_OFFLINE", "1".into()),
        ("TRANSFORMERS_OFFLINE", "1".into()),
        ("IG_MIMO26F_R5_NATIVE_PREFILL_MOE_DIR", layout.prefill.directory.display().to_string()),
        ("IG_MIMO26F_R6_BF16_MLP_INPUT", "1".into()),
        ("IG_MIMO26F_CAPACITY_RANK", rank.to_string()),
        ("RUST_BACKTRACE", "1".into()),
    ];
    let roots = layout.roots.as_ref().map(RuntimeRoots::env).into_iter().flatten();
    let table = layout.guard_table.iter().map(|t| ("IG_MIMO26F_GUARD_TABLE", t.display().to_string()));
    for (k, v) in fixed.into_iter().chain(roots).chain(table) {
        env.retain(|(name, _)| name != k);
        env.push((k.to_owned(), v));
    }
    env
}

/// What the launcher writes before starting the workers.
pub struct Prepared {
    pub spec: Spec,
    /// (path, contents) of every rank's configuration file.
    pub configs: Vec<(PathBuf, Vec<u8>)>,
}

/// The front end's launch spec for a service run in `run_dir`: every rank runs
/// `exe worker --config <run_dir>/configs/rank-R.json --out <run_dir>/workers`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_launch(
    layout: &Layout,
    defaults: &Defaults,
    exe: &Path,
    worker_args: &[&str],
    run_dir: &Path,
    sync: &Path,
    session: &str,
    source_commit: &str,
    inherited: &[(String, String)],
) -> Prepared {
    let mut workers = Vec::with_capacity(RANKS);
    let mut configs = Vec::with_capacity(RANKS);
    for rank in 0..RANKS as u8 {
        let path = run_dir.join("configs").join(format!("rank-{rank}.json"));
        let config = worker_config(layout, defaults, rank, session, source_commit, sync);
        let mut bytes = serde_json::to_vec(&config).expect("configuration JSON");
        bytes.push(b'\n');
        configs.push((path.clone(), bytes));
        let mut command = vec![exe.display().to_string()];
        command.extend(worker_args.iter().map(|a| (*a).to_owned()));
        command.extend([
            "--config".to_owned(),
            path.display().to_string(),
            "--out".to_owned(),
            run_dir.join("workers").display().to_string(),
        ]);
        workers.push(WorkerSpec { command, env: worker_env(layout, rank, inherited), cwd: run_dir.to_owned() });
    }
    let spec = Spec {
        workers,
        sync: sync.to_owned(),
        control: run_dir.join("control"),
        port: 0,
        active_per_rank: defaults.active_per_rank as usize,
        resident_tokens: u64::from(defaults.resident_tokens),
        queue_capacity: defaults.queue_capacity,
        request_timeout: defaults.request_timeout,
        ready_timeout: defaults.ready_timeout,
        hold_submissions: Vec::new(),
        hold_by_rid: false,
        dp_routing: crate::serve_front::Routing::RoundRobin,
        nccl_library: Some(layout.nccl_library.clone()),
        eos_token_ids: None,
    };
    Prepared { spec, configs }
}

/// The model's EOS ids: the union of `eos_token_id` in `generation_config.json` and
/// `config.json`, each an integer or a list.
pub fn eos_token_ids(checkpoint: &Path) -> Result<Vec<u32>, String> {
    let mut ids = Vec::new();
    for name in ["generation_config.json", "config.json"] {
        let path = checkpoint.join(name);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let v: Value = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        ids.extend(eos_of(&v["eos_token_id"]).map_err(|e| format!("{}: {e}", path.display()))?);
    }
    ids.sort_unstable();
    ids.dedup();
    if ids.is_empty() {
        return Err("the checkpoint names no EOS token".into());
    }
    Ok(ids)
}
fn eos_of(v: &Value) -> Result<Vec<u32>, &'static str> {
    let id = |v: &Value| {
        v.as_u64()
            .filter(|&t| t < u64::from(crate::serve_wire::VOCAB))
            .map(|t| t as u32)
            .ok_or("eos_token_id outside the vocabulary")
    };
    match v {
        Value::Null => Ok(Vec::new()),
        Value::Array(ids) => ids.iter().map(id).collect(),
        other => Ok(vec![id(other)?]),
    }
}

/// A fresh 16-byte session id, lowercase hex.
pub fn new_session() -> Result<String, String> {
    use std::io::Read;
    let mut bytes = [0u8; 16];
    std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut bytes)).map_err(|e| e.to_string())?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

/// The commit this binary was built from (zeros when unknown).
pub const SOURCE_COMMIT: &str = env!("IG_GIT_SHA_FULL");

#[cfg(test)]
mod tests {
    use super::*;

    fn stage() -> Value {
        let b = |n: &str| json!({"directory": format!("/x/{n}"), "manifest_sha256": "ab".repeat(32)});
        json!({
            "checkpoint": "/w/GLM-5.3",
            "artifacts": {"nn": {"dense": b("dense"), "norm": b("norm"), "head": b("head"),
                "router": b("router"), "moe": b("moe"), "prefill": b("prefill")},
                "leaves": "/x/leaves", "fp8": "/x/fp8", "sdk": "/x/sdk", "rope": "/x/rope",
                "projection": "/x/projection"},
            "deepgemm": {"path": "/x/dg"}, "deepep": {"path": "/x/ep"},
            "preloads": [{"path": "/x/guard/no-compile.so"}, {"path": "/lib/libcuda.so.1"}],
            "library_directories": ["/l/a", "/l/b"],
            "nccl_library": "/l/a/libnccl.so.2",
        })
    }

    #[test]
    fn a_rank_configuration_is_the_official_stage_configuration() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let mut config = worker_config(&layout, &B200X8, 3, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        // The copied capacity service keeps GLM-5.3's stage configuration (checkpoint path included):
        // the keys and values GLM-5.3's `configurations` + `launch_spec` write for it.
        let official = json!({"version":1,"rank":3,"session":"0".repeat(32),"source_commit":"1".repeat(40),
            "checkpoint":"/w/GLM-5.3","artifacts":stage()["artifacts"],
            "active_per_rank":32,"chunk_rows":4096,"resident_tokens":1048576,"score_bytes":536870912,
            "mtp":true,"mtp_drafts":3,"verify_graph":true,
            "service":{"sync":"/dev/shm/s","sync_timeout_ms":120000,"policy":"prefill_first",
                "prefill_delay":30,"mixed_steps":true,"lookup_drafts":true}});
        // The differences GLM-5.3 made after that stage: no prefill delay (no key) where the stage
        // ran 30, and aligned prompt phases. The prefix cache is off by default, as there (no key).
        assert!(config["service"].get("prefix_cache").is_none());
        assert!(config["service"].get("prefill_delay").is_none());
        assert_eq!(config["service"]["aligned_prefill"], json!(true));
        // Everything else is that stage configuration, key by key.
        config["service"]["prefill_delay"] = json!(30);
        config["service"].as_object_mut().unwrap().remove("aligned_prefill");
        assert_eq!(config, official);
    }

    #[test]
    fn the_prefix_cache_key_appears_only_when_it_is_on() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        // Off by default.
        assert!(!B200X8.prefix_cache);
        let off = worker_config(&layout, &B200X8, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        assert!(off["service"].get("prefix_cache").is_none());
        let mut d = B200X8.clone();
        d.prefix_cache = true;
        let on = worker_config(&layout, &d, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        assert_eq!(on["service"]["prefix_cache"], json!(true));
    }

    #[test]
    fn the_aligned_prefill_key_appears_only_when_it_is_on() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        assert!(B200X8.aligned_prefill);
        let on = worker_config(&layout, &B200X8, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        assert_eq!(on["service"]["aligned_prefill"], json!(true));
        let mut d = B200X8.clone();
        d.aligned_prefill = false;
        let off = worker_config(&layout, &d, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        assert!(off["service"].get("aligned_prefill").is_none());
    }

    #[test]
    fn without_drafts_a_rank_runs_without_mtp() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let mut d = B200X8.clone();
        d.mtp_drafts = 0;
        d.lookup_drafts = false;
        d.verify_graph = false;
        let config = worker_config(&layout, &d, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        assert_eq!((config["mtp"].clone(), config["mtp_drafts"].clone()), (json!(false), json!(1)));
        assert!(config["service"].get("lookup_drafts").is_none());
        assert_eq!(config["verify_graph"], json!(false));
    }

    #[test]
    fn worker_environments_are_fixed_and_pass_only_named_variables() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let inherited = vec![
            ("PATH".to_owned(), "/bin".to_owned()),
            ("SECRET".to_owned(), "x".to_owned()),
            ("IG_MIMO26F_DEBUG_FIRST_CHUNK".to_owned(), "1024".to_owned()),
            ("CUDA_VISIBLE_DEVICES".to_owned(), "3".to_owned()),
            ("TESTKIT_RUN_ID".to_owned(), "0902c65196f5478ba327bcae5fc3ae0f".to_owned()),
            ("RUNNER_JOB".to_owned(), "job-1234".to_owned()),
        ];
        let env = worker_env(&layout, 5, &inherited);
        let get = |k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
        assert_eq!(get("SECRET"), None);
        assert_eq!(get("PATH"), Some("/bin"));
        assert_eq!(get("IG_MIMO26F_DEBUG_FIRST_CHUNK"), Some("1024"));
        // testkit's process-tree marker reaches every worker, so testkit can reap it; a
        // deployment's own marker only when INFERGROUND_INHERIT_ENV names it.
        assert_eq!(get("TESTKIT_RUN_ID"), Some("0902c65196f5478ba327bcae5fc3ae0f"));
        assert_eq!(get("RUNNER_JOB"), None);
        // The launcher's own GPU choice is kept (worker_devices).
        assert_eq!(get("CUDA_VISIBLE_DEVICES"), Some("3"));
        assert_eq!(get("LD_PRELOAD"), Some("/x/guard/no-compile.so:/lib/libcuda.so.1"));
        assert_eq!(get("IG_MIMO26F_R5_NATIVE_PREFILL_MOE_DIR"), Some("/x/prefill"));
        assert_eq!(get("IG_MIMO26F_CAPACITY_RANK"), Some("5"));
        assert_eq!(env.iter().filter(|(n, _)| n == "CUDA_VISIBLE_DEVICES").count(), 1);
    }

    #[test]
    fn a_launcher_that_hides_the_gpus_starts_no_workers() {
        let env = |pairs: &[(&str, &str)]| -> Vec<(String, String)> {
            pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect()
        };
        // The CPU-only shell of the local tests: both switches.
        let both = refuse_hidden_gpus(&env(&[("IG_NO_CUDA", "1"), ("CUDA_VISIBLE_DEVICES", "")])).unwrap_err();
        assert!(both.contains("IG_NO_CUDA"), "{both}");
        // Either one alone refuses too.
        assert!(refuse_hidden_gpus(&env(&[("IG_NO_CUDA", "1"), ("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")])).is_err());
        assert!(refuse_hidden_gpus(&env(&[("IG_NO_CUDA", "yes")])).is_err());
        let hidden = refuse_hidden_gpus(&env(&[("CUDA_VISIBLE_DEVICES", "")])).unwrap_err();
        assert!(hidden.contains("CUDA_VISIBLE_DEVICES"), "{hidden}");
        assert!(refuse_hidden_gpus(&env(&[("CUDA_VISIBLE_DEVICES", " ")])).is_err());
        // A lease's environment, an unset variable and an empty IG_NO_CUDA launch as before.
        assert_eq!(refuse_hidden_gpus(&env(&[("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")])), Ok(()));
        assert_eq!(refuse_hidden_gpus(&env(&[])), Ok(()));
        assert_eq!(refuse_hidden_gpus(&env(&[("IG_NO_CUDA", "")])), Ok(()));
    }

    #[test]
    fn workers_keep_the_launchers_gpus_and_default_to_all_eight() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let devices = |inherited: &[(&str, &str)]| {
            let inherited: Vec<(String, String)> =
                inherited.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
            let env = worker_env(&layout, 2, &inherited);
            let found: Vec<&str> =
                env.iter().filter(|(k, _)| k == "CUDA_VISIBLE_DEVICES").map(|(_, v)| v.as_str()).collect();
            assert_eq!(found.len(), 1, "{inherited:?}");
            (found[0].to_owned(), worker_devices(&inherited).1, refuse_hidden_gpus(&inherited).is_ok())
        };
        // Unset: all eight in order, the launcher notes the default, the launch goes ahead.
        assert_eq!(devices(&[]), (DEFAULT_DEVICES.to_owned(), true, true));
        assert!(DEFAULT_DEVICES_NOTE.contains("CUDA_VISIBLE_DEVICES is unset"));
        // Set: passed on unchanged, other cards or another order included; no note.
        assert_eq!(devices(&[("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")]), (DEFAULT_DEVICES.to_owned(), false, true));
        assert_eq!(devices(&[("CUDA_VISIBLE_DEVICES", "7,6,5,4,3,2,1,0")]), ("7,6,5,4,3,2,1,0".to_owned(), false, true));
        assert_eq!(
            devices(&[("CUDA_VISIBLE_DEVICES", "GPU-a,GPU-b,GPU-c,GPU-d,GPU-e,GPU-f,GPU-g,GPU-h")]).0,
            "GPU-a,GPU-b,GPU-c,GPU-d,GPU-e,GPU-f,GPU-g,GPU-h"
        );
        // Empty: the launch is refused before any worker exists (refuse_hidden_gpus).
        assert!(!devices(&[("CUDA_VISIBLE_DEVICES", "")]).2);
        assert!(!devices(&[("CUDA_VISIBLE_DEVICES", "  ")]).2);
    }

    #[test]
    fn inferground_inherit_env_passes_the_variables_it_lists_and_nothing_else() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let base = vec![
            ("RUNNER_JOB".to_owned(), "job-1234".to_owned()),
            ("RUNNER_HOST".to_owned(), "h3".to_owned()),
            ("SECRET".to_owned(), "x".to_owned()),
            ("CUDA_VISIBLE_DEVICES".to_owned(), "3".to_owned()),
        ];
        let run = |list: Option<&str>| {
            let mut inherited = base.clone();
            if let Some(list) = list {
                inherited.push((INHERIT_ENV.to_owned(), list.to_owned()));
            }
            worker_env(&layout, 0, &inherited)
        };
        let get = |env: &[(String, String)], k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        // Unset or empty: no further variable.
        for list in [None, Some(""), Some(" , ")] {
            let env = run(list);
            assert_eq!(get(&env, "RUNNER_JOB"), None, "{list:?}");
            assert_eq!(get(&env, "RUNNER_HOST"), None, "{list:?}");
        }
        // Listed names pass unchanged (blanks around a name ignored); unlisted ones do not,
        // nor does the list itself.
        let env = run(Some("RUNNER_JOB, RUNNER_HOST,,ABSENT"));
        assert_eq!(get(&env, "RUNNER_JOB").as_deref(), Some("job-1234"));
        assert_eq!(get(&env, "RUNNER_HOST").as_deref(), Some("h3"));
        assert_eq!(get(&env, "SECRET"), None);
        assert_eq!(get(&env, "ABSENT"), None);
        assert_eq!(get(&env, INHERIT_ENV), None);
        // A listed name the launcher sets keeps the launcher's value.
        let mut inherited = base.clone();
        inherited.push(("OMP_NUM_THREADS".to_owned(), "64".to_owned()));
        inherited.push((INHERIT_ENV.to_owned(), "OMP_NUM_THREADS".to_owned()));
        let env = worker_env(&layout, 0, &inherited);
        assert_eq!(get(&env, "OMP_NUM_THREADS").as_deref(), Some("1"));
        assert_eq!(env.iter().filter(|(n, _)| n == "OMP_NUM_THREADS").count(), 1);
    }

    #[test]
    fn the_launch_spec_names_eight_embedded_workers() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let p = prepare_launch(
            &layout, &B200X8, Path::new("/opt/inferground"), &["worker"], Path::new("/run/s"),
            Path::new("/dev/shm/s"), &"0".repeat(32), &"1".repeat(40), &[],
        );
        assert_eq!(p.spec.workers.len(), 8);
        assert_eq!(
            p.spec.workers[7].command,
            ["/opt/inferground", "worker", "--config", "/run/s/configs/rank-7.json", "--out", "/run/s/workers"]
        );
        assert_eq!((p.spec.active_per_rank, p.spec.resident_tokens, p.spec.queue_capacity), (32, 1048576, 256));
        assert_eq!(p.configs[2].0, PathBuf::from("/run/s/configs/rank-2.json"));
    }

    #[test]
    fn relative_or_parent_paths_are_refused() {
        let mut m = stage();
        m["checkpoint"] = json!("w/GLM-5.3");
        assert!(Layout::from_stage_manifest(&m).is_err());
        let mut m = stage();
        m["artifacts"]["fp8"] = json!("/x/../y");
        assert!(Layout::from_stage_manifest(&m).is_err());
        let mut m = stage();
        m["artifacts"]["nn"]["moe"]["manifest_sha256"] = json!("AB".repeat(32));
        assert!(Layout::from_stage_manifest(&m).is_err());
    }

    /// A minimal installed tree: every kernel group and the runtime libraries the layout
    /// names. Returns the kernel directory and `root`.
    fn installed(root: &Path) -> (PathBuf, PathBuf) {
        let kernels = root.join("inferground-kernels");
        for g in KERNEL_GROUPS {
            std::fs::create_dir_all(kernels.join("mimo26f").join(g)).unwrap();
        }
        for (i, g) in ["dense", "norm", "head", "router", "moe", "prefill"].iter().enumerate() {
            std::fs::write(kernels.join("mimo26f").join(g).join("manifest.json"), format!("{{\"g\":{i}}}")).unwrap();
        }
        let r = kernels.join("runtime");
        // One DeepEP kernel, as the collector ships it.
        let entry = kernels.join("mimo26f/deepep/cache/kernel.barrier.f599136be12e70af233aba042bc47ea8");
        std::fs::create_dir_all(&entry).unwrap();
        std::fs::write(entry.join("kernel.cu"), BARRIER_CU).unwrap();
        std::fs::write(entry.join("kernel.cubin"), b"cubin").unwrap();
        std::fs::write(
            kernels.join("mimo26f/deepep/manifest.json"),
            r#"{"kernels": [{"name": "barrier", "cache_key": "f599136be12e70af233aba042bc47ea8", "entry": "_Z7barrierv"}]}"#,
        )
        .unwrap();
        let mut files = vec![
            kernels.join("mimo26f/deepgemm-runtime/_C.so"),
            kernels.join("mimo26f/flashinfer-cubin/flashinfer_cubin/__init__.py"),
            r.join(CUTE_DSL_RUNTIME),
            r.join("cuda/nvidia/cu13/lib/libcudart.so.13"),
            r.join("nccl/nvidia/nccl/lib/libnccl.so.2"),
            r.join("tvm-ffi/tvm_ffi/lib/libtvm_ffi.so"),
        ];
        for lib in ["libc10.so", "libc10_cuda.so", "libtorch_cpu.so", "libtorch_cuda.so", "libtorch.so"] {
            files.push(r.join("torch/torch/lib").join(lib));
        }
        for w in CU13_WHEELS {
            std::fs::create_dir_all(r.join(w).join("nvidia/cu13/lib")).unwrap();
        }
        for d in ["cudnn/nvidia/cudnn/lib", "cusparselt/nvidia/cusparselt/lib", "nvshmem/nvidia/nvshmem/lib"] {
            std::fs::create_dir_all(r.join(d)).unwrap();
        }
        for f in files {
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, b"elf").unwrap();
        }
        (kernels, root.to_path_buf())
    }

    /// A DeepEP kernel source as the frozen cache holds it (the barrier kernel).
    const BARRIER_CU: &str = "// Includes' hash value: 05e98211a38710c1511b56e944da56c9\n\n\
#include <deep_ep/impls/barrier.cuh>\n\nusing namespace deep_ep::elastic;\n\n\
static void __instantiate_kernel() {\n    \
auto ptr = reinterpret_cast<void*>(&barrier_impl<true, 1, 512, 1, 8, 196500000000, true>);\n}\n";

    #[test]
    fn deepep_keys_are_the_ones_deepep_computes() {
        // Reference values from scripts/mimo26f/capacity-build-deepep-frozen.py's generator,
        // which reproduces all 13 keys of the official cache from its kernel sources.
        assert_eq!(BARRIER_CU.len(), 266);
        assert_eq!(deepep_digest(b"abc"), "6cb682c2bda63e59351d88a9dce78d10");
        assert_eq!(
            deepep_key("barrier", Path::new("/e"), Path::new("/n"), BARRIER_CU.as_bytes()),
            "2531d19e136e6994d4e1cbcefd8d796b"
        );
        assert_ne!(
            deepep_key("barrier", Path::new("/e2"), Path::new("/n"), BARRIER_CU.as_bytes()),
            "2531d19e136e6994d4e1cbcefd8d796b"
        );
    }

    #[test]
    fn staging_an_install_writes_the_guard_its_table_and_the_rekeyed_cache() {
        let root = scratch("stage");
        let (kernels, _) = installed(&root);
        let layout = Layout::from_installed(&kernels, Path::new("/w")).unwrap();
        let run = root.join("run");
        let staged = stage_installed(&layout, &run, b"guard").unwrap();
        assert_eq!(staged.preloads[0], run.join("guard/no-compile.so"));
        assert_eq!(std::fs::read(&staged.preloads[0]).unwrap(), b"guard");
        assert_eq!(staged.preloads[1..], layout.preloads[..]);
        assert_eq!(staged.deepep_cache, run.join("deepep"));
        let roots = layout.roots.as_ref().unwrap();
        let key = deepep_key("barrier", &roots.deep_ep, &roots.nccl, BARRIER_CU.as_bytes());
        let dir = run.join(format!("deepep/cache/kernel.barrier.{key}"));
        assert_eq!(std::fs::read(dir.join("kernel.cubin")).unwrap(), b"cubin");
        let table = std::fs::read_to_string(staged.guard_table.as_ref().unwrap()).unwrap();
        let lines: Vec<&str> = table.lines().collect();
        // The placeholder toolkit: two executables that never run, and the roots name it.
        let cuda = run.join("cuda-identity");
        use std::os::unix::fs::PermissionsExt;
        for tool in ["nvcc", "cuobjdump"] {
            let mode = std::fs::metadata(cuda.join("bin").join(tool)).unwrap().permissions().mode();
            assert_eq!(mode & 0o111, 0o111, "{tool} is not executable");
        }
        assert_eq!(staged.roots.as_ref().unwrap().cuda, cuda);
        assert_eq!(lines[0], format!("version\t{}/bin/nvcc --version 2>&1", cuda.display()));
        assert_eq!(
            lines[1],
            format!(
                "symbols\t{}/bin/cuobjdump -symbols {}/kernel.cubin 2>&1\tSTT_FUNC         STB_GLOBAL STO_ENTRY      _Z7barrierv",
                cuda.display(),
                dir.display()
            )
        );
        let env = worker_env(&staged, 0, &[]);
        let get = |k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        assert_eq!(get("IG_MIMO26F_GUARD_TABLE"), Some(run.join("guard/table.tsv").display().to_string()));
        assert_eq!(get("CUDA_HOME"), Some(cuda.display().to_string()));
        assert_eq!(get("IG_MIMO26F_MOE_CUDA_ROOT"), Some(cuda.display().to_string()));
        assert_eq!(get("EP_JIT_CACHE_DIR"), Some(run.join("deepep").display().to_string()));
        assert!(get("LD_PRELOAD").unwrap().starts_with(&run.join("guard/no-compile.so").display().to_string()));
        assert!(stage_installed(&Layout::from_stage_manifest(&stage()).unwrap(), &run, b"g").is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mimo26f-layout-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn an_installed_build_lays_out_every_artifact_under_the_kernel_directory() {
        let root = scratch("ok");
        let (kernels, _) = installed(&root);
        let layout = Layout::from_installed(&kernels, Path::new("/w/GLM-5.3")).unwrap();
        let g = kernels.join("mimo26f");
        assert_eq!(layout.checkpoint, PathBuf::from("/w/GLM-5.3"));
        assert_eq!(layout.moe.directory, g.join("moe"));
        assert_eq!(layout.moe.manifest_sha256, crate::mtp_head::sha256_hex(br#"{"g":4}"#));
        assert_eq!((layout.rope.clone(), layout.deepgemm_cache.clone()), (g.join("rope"), g.join("deepgemm")));
        // The official preload order after the guard (staged per run): the CUDA driver by name.
        let names: Vec<String> = layout.preloads.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(
            names,
            ["libcuda.so.1", "libcudart.so.13", "libnccl.so.2", "libc10.so", "libc10_cuda.so",
             "libtorch_cpu.so", "libtorch_cuda.so", "libtorch.so", "libtvm_ffi.so", "libpython3.12.so.1.0", "_C.so"]
        );
        assert!(!layout.preloads[0].is_absolute() && layout.preloads[1].is_absolute());
        assert_eq!(layout.nccl_library, kernels.join("runtime/nccl/nvidia/nccl/lib/libnccl.so.2"));
        assert!(layout.library_directories.iter().all(|d| d.starts_with(&kernels)));
        assert_eq!(layout.library_directories.len(), 15);
        let env = worker_env(&layout, 0, &[("IG_MIMO26F_MOE_CUDA_ROOT".into(), "/elsewhere".into())]);
        let get = |k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        assert_eq!(get("IG_MIMO26F_MOE_DEEPGEMM_ROOT"), Some(g.join("deepgemm-runtime").display().to_string()));
        assert_eq!(get("IG_MIMO26F_MOE_DEEP_EP_ROOT"), Some(g.join("deepep-runtime").display().to_string()));
        assert_eq!(get("IG_MIMO26F_MOE_NCCL_ROOT"), Some(kernels.join("runtime/nccl/nvidia/nccl").display().to_string()));
        // The toolkit is the launcher's (set when staging), never an inherited value.
        assert_eq!(get("IG_MIMO26F_MOE_CUDA_ROOT"), Some(String::new()));
        assert_eq!(env.iter().filter(|(n, _)| n == "IG_MIMO26F_MOE_CUDA_ROOT").count(), 1);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_missing_group_or_runtime_file_is_named() {
        let root = scratch("missing");
        let (kernels, _) = installed(&root);
        std::fs::remove_dir_all(kernels.join("mimo26f/deepep-runtime")).unwrap();
        let e = Layout::from_installed(&kernels, Path::new("/w")).unwrap_err();
        assert!(e.contains("kernel group deepep-runtime"), "{e}");
        std::fs::create_dir_all(kernels.join("mimo26f/deepep-runtime")).unwrap();
        std::fs::remove_file(kernels.join("runtime/torch/torch/lib/libtorch_cuda.so")).unwrap();
        let e = Layout::from_installed(&kernels, Path::new("/w")).unwrap_err();
        assert!(e.contains("libtorch_cuda.so"), "{e}");
        std::fs::write(kernels.join("runtime/torch/torch/lib/libtorch_cuda.so"), b"elf").unwrap();
        // What the sdk and norm assets leave to the wheels.
        std::fs::remove_file(kernels.join("runtime").join(CUTE_DSL_RUNTIME)).unwrap();
        let e = Layout::from_installed(&kernels, Path::new("/w")).unwrap_err();
        assert!(e.contains("libcute_dsl_runtime.so"), "{e}");
        std::fs::write(kernels.join("runtime").join(CUTE_DSL_RUNTIME), b"elf").unwrap();
        std::fs::remove_dir_all(kernels.join("mimo26f/flashinfer-cubin")).unwrap();
        let e = Layout::from_installed(&kernels, Path::new("/w")).unwrap_err();
        assert!(e.contains("kernel group flashinfer-cubin"), "{e}");
        assert!(Layout::from_installed(&kernels, Path::new("w")).is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The worker's own bundle check (every member's bytes and sha against its manifest) on a
    /// real installed tree: `IG_MIMO26F_INSTALL=<dir with inferground-kernels/>`.
    #[test]
    #[ignore = "needs IG_MIMO26F_INSTALL"]
    fn an_installed_tree_passes_the_worker_bundle_check() {
        let install = PathBuf::from(std::env::var("IG_MIMO26F_INSTALL").expect("IG_MIMO26F_INSTALL"));
        let layout = Layout::from_installed(&install.join("inferground-kernels"), Path::new("/w")).unwrap();
        for (name, b) in [("dense", &layout.dense), ("norm", &layout.norm), ("head", &layout.head),
                          ("router", &layout.router), ("moe", &layout.moe), ("prefill", &layout.prefill)] {
            let bundle = crate::forward_device::capacity_nn::Bundle {
                directory: b.directory.clone(),
                manifest_sha256: b.manifest_sha256.clone(),
            };
            let manifest = bundle.verify().unwrap_or_else(|e| panic!("{name}: {e}"));
            for key in ["deep_ep_root", "deepgemm_root", "nccl_root", "cuda_root"] {
                assert!(manifest.get(key).is_none(), "{name} still names {key}");
            }
        }
    }

    #[test]
    fn a_measured_stage_sets_no_root_variables() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        assert!(layout.roots.is_none());
        let env = worker_env(&layout, 0, &[]);
        assert!(env.iter().all(|(n, _)| !n.starts_with("IG_MIMO26F_MOE_")));
    }

    #[test]
    fn eos_ids_take_integers_and_lists() {
        assert_eq!(eos_of(&json!([151645, 151672])).unwrap(), vec![151645, 151672]);
        assert_eq!(eos_of(&json!(5)).unwrap(), vec![5]);
        assert_eq!(eos_of(&Value::Null).unwrap(), Vec::<u32>::new());
        assert!(eos_of(&json!([152576])).is_err());
        assert!(eos_of(&json!("x")).is_err());
        assert_eq!(SOURCE_COMMIT.len(), 40);
    }
}
