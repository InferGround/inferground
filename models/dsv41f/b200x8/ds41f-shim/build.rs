// Build gate for ds41f-shim.
//
// Two modes:
//   * default            - mock shim only; any host with a C++ compiler.
//
// Translation units are discovered by glob: every `csrc/*.cpp` is compiled, and
// files ending in `_vendor.cpp` are skipped in mock mode. A new operator group
// therefore only adds files, it never edits this script.
//   * DS41F_WITH_VENDOR=1 - also compile csrc/d41f_shim_vendor.cpp against
//     libtorch and DeepGEMM, and link the torch runtime.
//
// The vendor mode needs the following environment:
//   DS41F_TORCH_DIR    torch install root (contains include/ and lib/)
//   DS41F_VENDOR_DIR   models/dsv41f/b200x8/vendor
//   DS41F_CUTLASS_DIR  CUTLASS include directory
//   DS41F_CUDA_HOME    CUDA toolkit root (default /usr/local/cuda)
//   DS41F_PY_INCLUDE   Python include dir needed by torch headers
//
//   * DS41F_WITH_CUDA_OPS=1 - also compile every `csrc/cuda/*.cu` (offline
//     TileLang exports) with nvcc and add the objects to the archive. This
//     switch is independent of DS41F_WITH_VENDOR: no libtorch is involved.
//
// The CUDA operator mode needs the following environment:
//   DS41F_CUDA_HOME        toolkit root, default /usr/local/cuda
//   DS41F_CUTLASS_DIR      CUTLASS include directory (required; the exported
//                          kernels pull CuTe/CUTLASS headers, and the repo pin
//                          f3fde583 is used instead of vendoring another copy)
//   DS41F_TILELANG_INCLUDE default ../vendor/TileLang/include
//
// Without DS41F_WITH_CUDA_OPS nvcc is never probed and no `.cu` is compiled,
// so hosts without a CUDA toolkit (the sandbox) keep building the mock shim.
// With it, a missing nvcc, CUTLASS tree or TileLang header tree is a hard
// build error instead of a silently truncated archive.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Every `csrc/*.cpp`, sorted for deterministic archives. `*_vendor.cpp` needs
/// libtorch and DeepGEMM, so mock mode must skip them.
fn group_sources(include_vendor: bool) -> Vec<String> {
    let mut sources: Vec<String> = std::fs::read_dir("csrc")
        .expect("read csrc")
        .filter_map(|entry| entry.ok())
        .map(|entry| format!("csrc/{}", entry.file_name().to_string_lossy()))
        .filter(|path| path.ends_with(".cpp"))
        .filter(|path| include_vendor || !path.ends_with("_vendor.cpp"))
        .collect();
    sources.sort();
    assert!(!sources.is_empty(), "no translation units found under csrc/");
    sources
}

fn tool_available(tool: &str) -> bool {
    Command::new(tool)
        .arg("--version")
        .output()
        .map(|out| out.status.success())
        .unwrap_or(false)
}

/// The release path maps oss-core's build.sh exports for compilers a build script runs itself:
/// `INFERGROUND_NVCC_PREFIX_MAP` for nvcc, `INFERGROUND_CC_PREFIX_MAP` for gcc / clang, arguments
/// separated by `\x1f`. Unset (a dev build) means no extra arguments. The maps rewrite the
/// source paths `__FILE__` and debug sections record; they do not change any SASS.
fn prefix_map(nvcc: bool) -> Vec<String> {
    let name = if nvcc { "INFERGROUND_NVCC_PREFIX_MAP" } else { "INFERGROUND_CC_PREFIX_MAP" };
    env::var(name)
        .unwrap_or_default()
        .split('\x1f')
        .filter(|arg| !arg.is_empty())
        .map(str::to_owned)
        .collect()
}

fn compile(compiler: &str, source: &str, object: &PathBuf, args: &[String]) {
    let status = Command::new(compiler)
        .args(args)
        .args(prefix_map(compiler.ends_with("nvcc")))
        .arg("-c")
        .arg(source)
        .arg("-o")
        .arg(object)
        .status()
        .unwrap_or_else(|err| panic!("spawn {compiler}: {err}"));
    assert!(
        status.success(),
        "{source} failed to compile with {compiler}"
    );
}

/// Every `csrc/cuda/*.cu` (offline TileLang exports), sorted for deterministic
/// archives. A tree without CUDA operators has no such directory, which is not
/// an error.
///
/// The sparse indexer has **two** translation units with different requirements,
/// and they are gated separately (2026-10-26):
///
///   * `w6_indexer_mxfp4_cuda.cu` (the pack: norm + rope + E2M1/UE8M0) is always
///     compiled in a device build. Its operands are device memory on the
///     integrated walk, so a device build without it has no legal fallback - the
///     host oracle would read `cudaMalloc` memory on the CPU. The walk stopped at
///     layer 2 step `i1_indexer_qk_pack` with "no compiled pack kernel" while
///     this file was removed along with the selection's.
///   * `w6_indexer_cuda.cu` (the selection) is opt-in through
///     `DS41F_INDEXER_DEVICE`; the walk was written against the host oracle for
///     this entry, and `csrc/w6_indexer_ops.cpp` selects the oracle explicitly
///     when this translation unit is absent.
fn cuda_sources() -> Vec<String> {
    let Ok(entries) = std::fs::read_dir("csrc/cuda") else {
        return Vec::new();
    };
    let mut sources: Vec<String> = entries
        .filter_map(|entry| entry.ok())
        .map(|entry| format!("csrc/cuda/{}", entry.file_name().to_string_lossy()))
        .filter(|path| path.ends_with(".cu"))
        .collect();
    sources.sort();
    if !indexer_device_enabled() {
        sources.retain(|path| !path.ends_with("w6_indexer_cuda.cu"));
    }
    sources
}

/// Whether the sparse indexer's **selection** device translation unit takes part
/// in this build.
///
/// Default **off**. The port links exactly one definition of the dispatching
/// entry, so this switch decides which one: off selects the host oracle branch in
/// `csrc/w6_indexer_ops.cpp` and marks it with `D41F_INDEXER_HOST_ORACLE`, which
/// is the shape the whole-model walk was written against (the Rust driver stages
/// the selection's operands to host before the call); on compiles
/// `csrc/cuda/w6_indexer_cuda.cu` and defines `D41F_INDEXER_DEVICE`, so the C++
/// side leaves the dispatch to that launcher.
///
/// The pack's translation unit is **not** controlled by this switch: it is part
/// of every device build because its operands stay on the device. See
/// [`cuda_sources`].
///
/// Why off by default: the integrated walk stopped at layer 2 step
/// `i2_indexer_select` with `q_sf is [n, 32, 1], expected [n, 32]` - the pack
/// hands the entry a rank-three descriptor and the ABI header states rank two.
/// The caller now presents the gate's rank once, as a view, but the selection's
/// device body has no integrated acceptance yet. Turn it on only for a run that
/// exercises the entry directly, or once the caller's rank-two view has been
/// accepted by an integrated run.
fn indexer_device_enabled() -> bool {
    feature_on("INDEXER_DEVICE")
        || env::var("DS41F_INDEXER_DEVICE").map(|value| !value.is_empty() && value != "0").unwrap_or(false)
}

/// A static build switch is a crate feature (`cuda-ops`, `vendor`, `flashmla`, `indexer-device`,
/// `native-paged-index`), which the serving build turns on through `ds41f-cli/official-shim`, so the
/// public `build.sh` needs no environment for them. Each switch's old environment variable still
/// turns it on, with its old meaning, for internal A/B builds; the public build unsets them.
fn feature_on(feature: &str) -> bool {
    env::var_os(format!("CARGO_FEATURE_{feature}")).is_some()
}

/// Emit one `rerun-if-changed` per file in `dir`. A directory-level watch only
/// tracks the entry list, so a content edit to an existing header or `.cu`
/// would otherwise not rerun this script.
fn emit_tree_reruns(dir: &std::path::Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            emit_tree_reruns(&path);
        } else {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

/// Compile the TileLang exported `.cu` files with nvcc and append the objects.
///
/// The arch is the repo-mandated `-gencode arch=compute_100a,code=sm_100a`
/// spelling. `-arch=sm_100a` is forbidden: it degrades to compute_100 and
/// leaves PTX only, with no sm_100a SASS in the object.
fn compile_cuda_ops(objects: &mut Vec<PathBuf>, out_dir: &std::path::Path) {
    let sources = cuda_sources();
    if sources.is_empty() {
        println!(
            "cargo:warning=ds41f-shim: DS41F_WITH_CUDA_OPS=1 but csrc/cuda holds no .cu files"
        );
        return;
    }
    let cuda_home = env::var("DS41F_CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let cutlass = env::var("DS41F_CUTLASS_DIR").unwrap_or_else(|_| {
        panic!(
            "ds41f-shim: DS41F_WITH_CUDA_OPS=1 needs DS41F_CUTLASS_DIR pointing at a CUTLASS \
             include directory (repo pin f3fde583). Exported TileLang kernels include CuTe."
        )
    });
    let tilelang = env::var("DS41F_TILELANG_INCLUDE")
        .unwrap_or_else(|_| "../vendor/TileLang/include".to_string());
    let probe = std::path::Path::new(&tilelang).join("tl_templates/cuda/common.h");
    assert!(
        probe.is_file(),
        "ds41f-shim: DS41F_WITH_CUDA_OPS=1 but the vendored TileLang headers are missing \
         ({} absent). Expected models/dsv41f/b200x8/vendor/TileLang/include (tilelang==0.1.15); \
         set DS41F_TILELANG_INCLUDE to override.",
        probe.display()
    );
    let nvcc = {
        let local = std::path::Path::new(&cuda_home).join("bin/nvcc");
        if local.is_file() {
            local.display().to_string()
        } else if tool_available("nvcc") {
            "nvcc".to_string()
        } else {
            panic!(
                "ds41f-shim: DS41F_WITH_CUDA_OPS=1 but no nvcc found at {cuda_home}/bin/nvcc or \
                 on PATH. Set DS41F_CUDA_HOME to a CUDA toolkit that knows sm_100a (12.8+)."
            );
        }
    };
    let args: Vec<String> = vec![
        "-std=c++17".into(),
        "-O3".into(),
        "--expt-relaxed-constexpr".into(),
        "-Xcompiler".into(),
        "-fPIC".into(),
        "-gencode".into(),
        "arch=compute_100a,code=sm_100a".into(),
        "-I.".into(),
        "-Icsrc".into(),
        format!("-I{tilelang}"),
        format!("-I{cutlass}"),
    ];
    for source in sources {
        let object = out_dir.join(format!("{}.o", source.replace(['/', '.'], "_")));
        println!("cargo:warning=ds41f-shim: nvcc {source} (gencode compute_100a/sm_100a)");
        let mut source_args = args.clone();
        if source.ends_with("/w4b_compress_prefill_native_cuda.cu") {
            source_args.push("--use_fast_math".into());
        }
        if source.ends_with("/top2_cuda.cu") {
            source_args.push(format!("-I{cuda_home}/include/cccl"));
        }
        compile(&nvcc, &source, &object, &source_args);
        objects.push(object);
    }
}


/// The source and toolchain roots [`compile_flashmla`] builds against.
struct FlashMlaRoots<'a> {
    vendor_dir: &'a str,
    torch: &'a str,
    cuda: &'a str,
    cutlass: &'a str,
    py: &'a str,
}

/// FlashMLA's two fused entries and the kernel instantiations they reference.
///
/// The api translation unit instantiates both the fp8 and the fp4 decode branches
/// even though we refuse `extra_kv` at the ABI, so all twelve kernels are required:
/// compile only the eight fp8 ones and the link file reports four undefined
/// references to the fp4 configurations. Measured on the B200 host: 3.3 MB of objects
/// and about 25 seconds at twelve-way parallelism.
fn compile_flashmla(objects: &mut Vec<PathBuf>, out_dir: &Path, roots: &FlashMlaRoots, original_dso: bool) {
    let &FlashMlaRoots { vendor_dir, torch, cuda, cutlass, py } = roots;
    let api = format!("{vendor_dir}/FlashMLA/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp");
    let core = format!(
        "{vendor_dir}/FlashMLA/csrc/cuda_kernels/sm100/prefill/sparse/\
         fused_norm_rope_attn_rope_cast_fwd/core_attn/instantiations"
    );
    let kernels = [
        "v41_h64_prefill_norm",
        "v41_h64_prefill_nonorm",
        "v41_h128_prefill_norm",
        "v41_h128_prefill_nonorm",
        "v41_h64_decode_norm",
        "v41_h64_decode_nonorm",
        "v41_h128_decode_norm",
        "v41_h128_decode_nonorm",
        "v41fp4_h64_decode_norm",
        "v41fp4_h64_decode_nonorm",
        "v41fp4_h128_decode_norm",
        "v41fp4_h128_decode_nonorm",
    ];

    println!("cargo:rerun-if-env-changed=DS41F_WITH_FLASHMLA");
    println!("cargo:rerun-if-changed={vendor_dir}/FlashMLA/csrc/api");
    println!(
        "cargo:rerun-if-changed={vendor_dir}/FlashMLA/csrc/cuda_kernels/sm100/prefill/sparse/\
         fused_norm_rope_attn_rope_cast_fwd"
    );

    let nvcc = format!("{cuda}/bin/nvcc");
    let base = vec![
        "-std=c++20".to_string(),
        "-O3".to_string(),
        "-gencode".to_string(),
        "arch=compute_100a,code=sm_100a".to_string(),
        // Without this the kernel headers call constexpr host functions from device
        // code and nvcc reports seven such errors.
        "--expt-relaxed-constexpr".to_string(),
        "-Xcompiler".to_string(),
        "-fPIC,-ffunction-sections,-fdata-sections".to_string(),
        "-DFLASH_MLA_IS_BUILD_ON_CUDA".to_string(),
        "-DKERUTILS_IS_BUILD_ON_CUDA".to_string(),
        "-D_GLIBCXX_USE_CXX11_ABI=1".to_string(),
        // The q_b permute entry's device body lives next to the shim, not in the
        // vendor tree, and includes csrc/d41f_abi_permute.h.
        "-I.".to_string(),
        "-Icsrc".to_string(),
        format!("-I{torch}/include"),
        format!("-I{torch}/include/torch/csrc/api/include"),
        format!("-I{cuda}/include"),
        format!("-I{cuda}/include/cccl"),
        format!("-I{py}"),
        format!("-I{vendor_dir}/FlashMLA/csrc"),
        // The kerutils root is the include directory, not its parent.
        format!("-I{vendor_dir}/FlashMLA/csrc/3rdparty/kerutils/include"),
        format!("-I{cutlass}"),
    ];

    let mut sources = Vec::new();
    if !original_dso {
        sources.push((api, true));
        for name in kernels {
            sources.push((format!("{core}/{name}.cu"), false));
        }
        // The vendor q_b permute kernel (`permute_q_b_proj`'s q_b half) and the thin ABI
        // launcher over it. The kernel object is what `-ffunction-sections` was
        // silently discarding: the API translation unit already declares the
        // `permute_q_b_proj` wrapper, but nothing pulled the kernel in until the
        // launcher below referenced it.
        sources.push((
            format!(
                "{vendor_dir}/FlashMLA/csrc/cuda_kernels/sm100/prefill/sparse/\
                 fused_norm_rope_attn_rope_cast_fwd/permute_q_b_proj/kernel.cu"
            ),
            false,
        ));
    }
    sources.push(("csrc/d41f_permute_qb_vendor.cu".to_string(), false));

    for (source, is_api) in sources {
        let mut args = base.clone();
        if is_api {
            // The pinned torch replaces torch/extension.h with torch/torch.h, so the
            // pybind11 module types the registration function needs are not pulled in.
            args.push("-x".to_string());
            args.push("cu".to_string());
            args.push("-include".to_string());
            args.push("pybind11/pybind11.h".to_string());
        }
        let object = out_dir.join(format!(
            "flashmla_{}.o",
            source.rsplit('/').next().unwrap_or("tu").replace('.', "_")
        ));
        let status = std::process::Command::new(&nvcc)
            .args(&args)
            .args(prefix_map(true))
            .arg("-c")
            .arg(&source)
            .arg("-o")
            .arg(&object)
            .status()
            .unwrap_or_else(|error| panic!("cannot run {nvcc}: {error}"));
        assert!(status.success(), "nvcc failed for {source}");
        // These go into the archive and nowhere else. Naming them on the link line
        // as well was how they reached this package's own binaries, but the vendor
        // translation unit now declares the entries strongly under
        // `DS41F_WITH_FLASHMLA`, which makes the linker extract the members for any
        // consumer - and naming them here as well defines the pybind registration
        // function twice, which fails the link with a duplicate symbol.
        objects.push(object);
    }
}

fn archive(archive: &PathBuf, objects: &[PathBuf]) {
    let _ = std::fs::remove_file(archive);
    let mut cmd = Command::new("ar");
    cmd.arg("crs").arg(archive);
    for object in objects {
        cmd.arg(object);
    }
    let status = cmd.status().expect("spawn ar");
    assert!(status.success(), "failed to archive {}", archive.display());
}

fn compile_native_index_topk(out_dir: &std::path::Path, select: &str, cutlass: &str, cuda: &str) -> [PathBuf; 4] {
    // DeepSelect's original SM100 one-wave and multi-wave dispatch variants, and the FP32
    // value-sorted variant DeepInfer's sampler uses for its top logprobs (`_prepare_top_info`:
    // `topk(logprobs, max_top_logprobs, sorted=True, indices_type=int32)`, api.cpp's
    // `topk <= 512` tier).
    let kernels = [
        ("native_index_topk.o", "v3", "bf16_outidx_i32_sv0_si1_rv0_maxtopk_512_numthreads_512_occupancy_1_b_8192_b2_4096_tma_5"),
        ("native_index_topk_multi.o", "v3", "bf16_outidx_i32_sv0_si1_rv0_maxtopk_512_numthreads_256_occupancy_2_b_4096_b2_4096_tma_4"),
        ("native_candidate_topk.o", "v3", "bf16_outidx_i32_sv0_si1_rv0_maxtopk_4096_numthreads_512_occupancy_1_b_8192_b2_4096_tma_3"),
        ("native_logprob_topk.o", "v3_fp32", "fp32_outidx_i32_sv1_si0_rv1_maxtopk_512_numthreads_512_occupancy_1_b_8192_b2_4096_tma_3"),
    ];
    let nvcc = format!("{cuda}/bin/nvcc");
    let mut args = [
        "-O3", "-std=c++20", "-DDEEP_SELECT_IS_BUILD_ON_CUDA",
        "-Wno-deprecated-declarations", "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "--expt-relaxed-constexpr",
        "--expt-extended-lambda", "--use_fast_math", "--ftz=false",
        "--ptxas-options=-v,--register-usage-level=10,--warn-on-spills,--warn-on-double-precision-use",
        "-gencode=arch=compute_100a,code=sm_100a",
        "-Xcompiler", "-fPIC",
    ].map(str::to_owned).to_vec();
    // Line info embeds the source paths in the fatbin; release objects are built without it.
    // `DS41F_NVCC_LINEINFO=1` restores it for profiling (it does not change the SASS).
    if env::var("DS41F_NVCC_LINEINFO").as_deref() == Ok("1") {
        args.extend(["-lineinfo".to_owned(), "--source-in-ptx".to_owned()]);
    }
    args.extend([
        format!("-I{select}"), format!("-I{select}/3rdparty/kerutils/include"),
        format!("-I{cutlass}"), format!("-I{cuda}/include/cccl"),
    ]);
    kernels.map(|(object, family, instance)| {
        let source = format!("{select}/cuda_kernels/{family}/instantiations/value_{instance}.cu");
        let object = out_dir.join(object);
        compile(&nvcc, &source, &object, &args);
        object
    })
}

fn main() {
    println!("cargo:rerun-if-env-changed=DS41F_WITH_NATIVE_PAGED_INDEX");
    println!("cargo:rerun-if-changed=csrc");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=DS41F_WITH_VENDOR");
    for name in ["INFERGROUND_NVCC_PREFIX_MAP", "INFERGROUND_CC_PREFIX_MAP", "DS41F_NVCC_LINEINFO"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    println!("cargo:rerun-if-env-changed=DS41F_ORIGINAL_FLASHMLA_SO");
    println!("cargo:rerun-if-env-changed=DS41F_WITH_CUDA_OPS");
    println!("cargo:rerun-if-env-changed=DS41F_INDEXER_DEVICE");
    println!("cargo:rerun-if-env-changed=DS41F_CUDA_HOME");
    println!("cargo:rerun-if-env-changed=DS41F_CUTLASS_DIR");
    println!("cargo:rerun-if-env-changed=DS41F_TILELANG_INCLUDE");
    for name in ["DS41F_VENDOR_DIR", "DS41F_TORCH_DIR", "DS41F_PY_INCLUDE", "DS41F_WITH_FLASHMLA"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    println!("cargo:rustc-check-cfg=cfg(ds41f_shim_stub)");
    println!("cargo:rustc-check-cfg=cfg(ds41f_shim_vendor)");
    println!("cargo:rustc-check-cfg=cfg(ds41f_cuda_ops)");
    // What `BUILD_CAPS` reports beyond the three cfgs above.
    println!("cargo:rustc-check-cfg=cfg(ds41f_flashmla)");
    println!("cargo:rustc-check-cfg=cfg(ds41f_indexer_device)");
    println!("cargo:rustc-check-cfg=cfg(ds41f_native_paged_index)");

    let cuda_ops = feature_on("CUDA_OPS")
        || env::var("DS41F_WITH_CUDA_OPS").map(|value| !value.is_empty() && value != "0").unwrap_or(false);
    if cuda_ops {
        println!("cargo:rustc-cfg=ds41f_cuda_ops");
        // The archive would keep a stale kernel object after an edit otherwise.
        emit_tree_reruns(std::path::Path::new("csrc/cuda"));
        // Some translation units include TileLang exports verbatim
        // (`#include "../../../vendor/TileLang/kernels/.../kernel.cu"`); those files are
        // part of the objects too, so an edit to one must rebuild them (once, an
        // export-root rewrite of the w4bcd sampler kernels was not picked up).
        for source in cuda_sources() {
            let Ok(text) = std::fs::read_to_string(&source) else {
                continue;
            };
            let dir = std::path::Path::new(&source).parent().unwrap_or(std::path::Path::new("."));
            for line in text.lines() {
                let Some(path) = line.trim().strip_prefix("#include \"").and_then(|rest| rest.strip_suffix('"')) else {
                    continue;
                };
                if path.contains("vendor/") {
                    println!("cargo:rerun-if-changed={}", dir.join(path).display());
                }
            }
        }
    }

    let compiler = ["c++", "g++", "clang++"]
        .iter()
        .find(|tool| tool_available(tool))
        .copied();

    let Some(compiler) = compiler else {
        assert!(
            !cuda_ops,
            "ds41f-shim: DS41F_WITH_CUDA_OPS=1 but no host C++ compiler (c++/g++/clang++) \
             was found; nvcc needs one"
        );
        println!("cargo:rustc-cfg=ds41f_shim_stub");
        println!("cargo:warning=no C++ compiler found: ds41f-shim uses the Rust stub");
        return;
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let archive_path = out_dir.join("libds41f_shim.a");

    // A device build must never fall back to a host oracle body: the oracle reads
    // its operands on the CPU, and the whole-model driver's operands are device
    // memory. Until now the Engram gate had a weak oracle body and a strong
    // launcher in the SAME archive, and GNU ld resolves a symbol by the first
    // archive member that defines it - so which body won depended on object
    // order, and the oracle won in the crashed build. The defines below make the
    // choice explicit: the C++ operator translation units learn whether this is a
    // device build at all, and whether the group's device translation unit is
    // present. `cargo:rerun-if-changed=csrc/cuda` (below, under DS41F_WITH_CUDA_OPS)
    // re-runs this script when a translation unit is added or removed.
    let engram_device = cuda_ops && cuda_sources().iter().any(|p| p.ends_with("w6_engram_cuda.cu"));
    // The EP transport has the same shape of split, but it is a HOST entry whose
    // body is either cudaIpc or a file mapping, not a kernel entry whose body is
    // either a kernel or an oracle. When csrc/cuda/d41f_ep_cuda.cu is compiled it
    // is the only definition of d41f_ep_peer_* / d41f_ep_dispatch / d41f_ep_combine,
    // and the C++ side must define neither a host body nor a refusal. Without the
    // marker, a CUDA-ops build would put the file-mapping body in the archive and a
    // caller holding device pointers would write through them from the CPU.
    let ep_device = cuda_ops && cuda_sources().iter().any(|p| p.ends_with("d41f_ep_cuda.cu"));
    // The sparse indexer's two entries do NOT share one gate. The pack's device
    // translation unit is part of every device build: its operands stay on the
    // device, so without it there is no legal body. The selection's device
    // translation unit is opt-in; when it is absent, the build script marks the
    // C++ file with D41F_INDEXER_HOST_ORACLE, and the Rust driver stages that
    // entry's operands to host before the call (model40.rs indexer_select_call).
    // The device build without the oracle marker still refuses in C++, so the
    // fallback is an explicit build decision rather than an object-order accident.
    let indexer_device =
        cuda_ops && cuda_sources().iter().any(|p| p.ends_with("w6_indexer_cuda.cu"));
    if indexer_device {
        println!("cargo:rustc-cfg=ds41f_indexer_device");
    }
    let indexer_mxfp4_device =
        cuda_ops && cuda_sources().iter().any(|p| p.ends_with("w6_indexer_mxfp4_cuda.cu"));
    // The resident Engram table's fetch is a kernel whenever the device build is
    // on. It has no host fallback in that build: csrc/engram_table_ops.cpp reads
    // a device pointer as a host address otherwise, which is the failure an
    // Engram gate run already paid for with a SIGSEGV.
    // The logits-row top-2 has the same shape of split as the indexer: the
    // kernel translation unit is part of every device build, and when it is
    // compiled it is the only definition of `d41f_top2_row`, so the C++ file must
    // not define the host oracle body as well. Without the marker (a device build
    // with the file removed) the C++ side refuses by name instead of running the
    // oracle on device memory.
    let top2_device = cuda_ops && cuda_sources().iter().any(|p| p.ends_with("top2_cuda.cu"));
    // The bf16 -> f32 widening. Compiled with the CUDA operators; when it
    // is, csrc/bf16_to_f32_ops.cpp leaves the dispatching entry to it.
    let bf16cast_device =
        cuda_ops && cuda_sources().iter().any(|p| p.ends_with("bf16_to_f32_cuda.cu"));
    // The device top-k for the candidate chain.
    let topk_dev_device = cuda_ops && cuda_sources().iter().any(|p| p.ends_with("topk_dev_cuda.cu"));
    // The candidate chain's one-block device body.
    let candidate_chain_device =
        cuda_ops && cuda_sources().iter().any(|p| p.ends_with("candidate_chain_cuda.cu"));
    // The prefill attention operand assembly. Its kernel is part of
    // every device build; when it is compiled it is the only definition of
    // `d41f_prefill_attn_index`, so csrc/prefill_attn_ops.cpp must not define the
    // host body as well.
    let prefill_attn_device =
        cuda_ops && cuda_sources().iter().any(|p| p.ends_with("prefill_attn_cuda.cu"));
    let engram_fetch_device =
        cuda_ops && cuda_sources().iter().any(|p| p.ends_with("w6_engram_fetch_cuda.cu"));
    let indexer_host_oracle = cuda_ops && !indexer_device;

    let vendor = feature_on("VENDOR") || env::var_os("DS41F_WITH_VENDOR").is_some();
    // FlashMLA's header face is nvcc-only, so its objects are compiled by nvcc in
    // their own branch rather than by adding include paths to the C++ side. The
    // switch is separate because it pins sm_100a: a mock build or a host without a
    // B200 should not be dragged into it.
    let flashmla = feature_on("FLASHMLA")
        || env::var("DS41F_WITH_FLASHMLA").map(|value| !value.is_empty() && value != "0").unwrap_or(false);
    let native_paged_index =
        feature_on("NATIVE_PAGED_INDEX") || env::var("DS41F_WITH_NATIVE_PAGED_INDEX").as_deref() == Ok("1");
    let original_flashmla = env::var_os("DS41F_ORIGINAL_FLASHMLA_SO").map(PathBuf::from);
    if let Some(path) = &original_flashmla {
        assert!(vendor && flashmla && path.is_absolute() && path.is_file(),
            "Original FlashMLA requires the vendor build and an absolute library file");
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let mut objects = Vec::new();

    // CUDA operator objects go in first, independently of the vendor branch,
    // and land in the same archive as the C++ shim.
    if cuda_ops {
        compile_cuda_ops(&mut objects, &out_dir);

        // A launcher object that is actually linked needs the CUDA runtime
        // registration entry points (__cudaRegisterFatBinary and friends), and
        // the vendor branch below is not necessarily on. Without this the link
        // fails with undefined __cudaRegisterFatBinary only when the CUDA ops
        // are requested, which is exactly the configuration the host uses.
        let cuda = env::var("DS41F_CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
        println!("cargo:rustc-link-search=native={cuda}/lib64");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{cuda}/lib64");
    }

    if vendor {
        println!("cargo:rustc-cfg=ds41f_shim_vendor");
        let torch = env::var("DS41F_TORCH_DIR").expect("DS41F_TORCH_DIR");
        // The vendored trees ship in the repository next to this crate, so the public build needs no
        // DS41F_VENDOR_DIR; the variable still overrides it for internal builds.
        let vendor_dir = env::var("DS41F_VENDOR_DIR").unwrap_or_else(|_| {
            format!("{}/../vendor", env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"))
        });
        let cutlass = env::var("DS41F_CUTLASS_DIR").expect("DS41F_CUTLASS_DIR");
        let cuda = env::var("DS41F_CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
        let py = env::var("DS41F_PY_INCLUDE").unwrap_or_else(|_| "/usr/include/python3.12".to_string());

        // The vendor translation unit pulls these trees, so their contents must
        // invalidate this script or a stale object keeps old behaviour.
        for dir in [
            format!("{vendor_dir}/DeepGEMM/csrc"),
            format!("{vendor_dir}/DeepGEMM/deep_gemm/include"),
            format!("{vendor_dir}/DeepJIT/include"),
        ] {
            println!("cargo:rerun-if-changed={dir}");
        }

        let mut args: Vec<String> = vec![
            "-std=c++20".into(),
            "-O2".into(),
            "-fPIC".into(),
            "-ffunction-sections".into(),
            "-fdata-sections".into(),
            "-D_GLIBCXX_USE_CXX11_ABI=1".into(),
            "-DD41F_WITH_VENDOR".into(),
            "-DD41F_NO_PYBIND".into(),
            "-I.".into(),
            "-Icsrc".into(),
            format!("-I{torch}/include"),
            format!("-I{torch}/include/torch/csrc/api/include"),
            format!("-I{cuda}/include"),
            format!("-I{cuda}/include/cccl"),
            format!("-I{py}"),
            format!("-I{vendor_dir}/DeepGEMM/csrc"),
            format!("-I{vendor_dir}/DeepGEMM/deep_gemm/include"),
            format!("-I{vendor_dir}/DeepJIT/include"),
            format!("-I{cutlass}"),
        ];

        // The vendor translation unit declares the FlashMLA entries strongly under this
        // switch, which is what makes the linker extract them from the archive for any
        // consumer of this library. A link argument only reaches this package's own
        // binaries, which is why the CLI used to report them as missing.
        if native_paged_index {
            println!("cargo:rustc-cfg=ds41f_native_paged_index");
            let select = format!("{vendor_dir}/DeepSelect/csrc");
            emit_tree_reruns(std::path::Path::new(&select));
            args.extend([
                "-DD41F_WITH_NATIVE_PAGED_INDEX".to_string(),
                "-DDEEP_SELECT_IS_BUILD_ON_CUDA".to_string(),
                format!("-I{select}"),
            ]);
            objects.extend(compile_native_index_topk(&out_dir, &select, &cutlass, &cuda));
        }
        if flashmla {
            println!("cargo:rustc-cfg=ds41f_flashmla");
            args.push("-DDS41F_WITH_FLASHMLA".to_string());
            // The FlashMLA branch compiles the vendor q_b permute kernel
            // and its ABI launcher, so csrc/permute_qb_ops.cpp must leave the
            // dispatching entry to them. Without the kernel object the branch is
            // off and ops.cpp defines the named refusal instead.
            args.push("-DD41F_PERMUTE_QB_DEVICE=1".to_string());
            if let Some(path) = &original_flashmla {
                args.push(format!("-DDS41F_ORIGINAL_FLASHMLA_PATH={:?}", path.to_str().unwrap()));
            }
        }
        if cuda_ops {
            // The device build marker the operator translation units check. It was
            // previously never passed to a C++ compiler, which made every
            // `#ifdef DS41F_WITH_CUDA_OPS` guard in csrc/*.cpp dead code.
            args.push("-DDS41F_WITH_CUDA_OPS=1".to_string());
        }
        if engram_device {
            // The Engram gate's launcher is compiled: it is the only definition of
            // the entry, so csrc/engram_ops.cpp must not define it as well.
            args.push("-DD41F_ENGRAM_DEVICE=1".to_string());
        }
        if ep_device {
            args.push("-DD41F_EP_DEVICE=1".to_string());
        }
        if indexer_device {
            // The indexer launcher is the only definition of d41f_indexer, so
            // csrc/w6_indexer_ops.cpp must not define it as well.
            args.push("-DD41F_INDEXER_DEVICE=1".to_string());
        }
        if indexer_mxfp4_device {
            args.push("-DD41F_INDEXER_MXFP4_DEVICE=1".to_string());
        }
        if engram_fetch_device {
            // csrc/engram_table_ops.cpp then declares the launcher and defines no
            // CPU fetch body; the kernel translation unit is the only body.
            args.push("-DD41F_ENGRAM_FETCH_DEVICE=1".to_string());
        }
        if top2_device {
            // csrc/top2_ops.cpp then leaves both the dispatching entry and its
            // dispatch-kind probe to the kernel translation unit.
            args.push("-DD41F_TOP2_DEVICE=1".to_string());
        }
        if bf16cast_device {
            // Same marker: the kernel translation unit owns the entry in this build.
            args.push("-DD41F_BF16CAST_DEVICE=1".to_string());
        }
        if topk_dev_device {
            // Same marker: csrc/topk_dev_ops.cpp leaves the dispatcher to the kernel.
            args.push("-DD41F_TOPKD_DEVICE=1".to_string());
        }
        if candidate_chain_device {
            // Same marker: csrc/candidate_chain_ops.cpp leaves the dispatcher to the kernel.
            args.push("-DD41F_CANDIDATECHAIN_DEVICE=1".to_string());
        }
        if prefill_attn_device {
            // Same marker: csrc/prefill_attn_ops.cpp leaves the dispatcher to the kernel.
            args.push("-DD41F_PREFILL_ATTN_DEVICE=1".to_string());
        }
        if indexer_host_oracle {
            // The selection's device translation unit is gated off in this device
            // build: csrc/w6_indexer_ops.cpp defines the host oracle entry, and the
            // caller is responsible for staging the operands to host.
            args.push("-DD41F_INDEXER_HOST_ORACLE=1".to_string());
        }

        for source in group_sources(true) {
            let object = out_dir.join(format!("{}.o", source.replace(['/', '.'], "_")));
            compile(compiler, &source, &object, &args);
            objects.push(object);
        }

        if flashmla {
            let roots = FlashMlaRoots { vendor_dir: &vendor_dir, torch: &torch, cuda: &cuda, cutlass: &cutlass, py: &py };
            compile_flashmla(&mut objects, &out_dir, &roots, original_flashmla.is_some());
        }

        archive(&archive_path, &objects);

        println!("cargo:rustc-link-search=native={torch}/lib");
        println!("cargo:rustc-link-search=native={cuda}/lib64");
        println!("cargo:rustc-link-search=native={cuda}/lib64/stubs");
        for lib in [
            "torch",
            "torch_cpu",
            "torch_cuda",
            "c10",
            "c10_cuda",
            "cublas",
            "cublasLt",
            "cudart",
            "nvrtc",
            "cuda",
        ] {
            println!("cargo:rustc-link-lib={lib}");
        }
        println!("cargo:rustc-link-arg=-Wl,-rpath,{torch}/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{cuda}/lib64");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{cuda}/lib64/stubs");
        // Drop the unreferenced pybind registration functions so the binary
        // does not need libpython.
        println!("cargo:rustc-link-arg=-Wl,--gc-sections");
        args.clear();
    } else {
        let mut args: Vec<String> = vec![
            "-std=c++17".into(),
            "-O2".into(),
            "-fPIC".into(),
            "-I.".into(),
            "-Icsrc".into(),
        ];
        // Same markers as the vendor branch: a CUDA-ops build without the vendor
        // tree still must not let the operator translation units fall back to a
        // host body, and still must know when a launcher supplies the entry.
        if cuda_ops {
            args.push("-DDS41F_WITH_CUDA_OPS=1".to_string());
            // The Engram table's host TU includes cuda_runtime.h for the pin when
            // the device build is on; the vendor branch already carries this
            // include, the non-vendor branch did not.
            let cuda = env::var("DS41F_CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
            args.push(format!("-I{cuda}/include"));
        }
        if engram_device {
            args.push("-DD41F_ENGRAM_DEVICE=1".to_string());
        }
        if ep_device {
            args.push("-DD41F_EP_DEVICE=1".to_string());
        }
        if indexer_device {
            args.push("-DD41F_INDEXER_DEVICE=1".to_string());
        }
        if indexer_mxfp4_device {
            args.push("-DD41F_INDEXER_MXFP4_DEVICE=1".to_string());
        }
        if engram_fetch_device {
            // csrc/engram_table_ops.cpp then declares the launcher and defines no
            // CPU fetch body; the kernel translation unit is the only body.
            args.push("-DD41F_ENGRAM_FETCH_DEVICE=1".to_string());
        }
        if top2_device {
            // Same marker as the vendor branch: the kernel translation unit owns
            // the dispatching entry in this build.
            args.push("-DD41F_TOP2_DEVICE=1".to_string());
        }
        if bf16cast_device {
            // Same marker as the vendor branch.
            args.push("-DD41F_BF16CAST_DEVICE=1".to_string());
        }
        if topk_dev_device {
            // Same marker as the vendor branch.
            args.push("-DD41F_TOPKD_DEVICE=1".to_string());
        }
        if candidate_chain_device {
            // Same marker: csrc/candidate_chain_ops.cpp leaves the dispatcher to the kernel.
            args.push("-DD41F_CANDIDATECHAIN_DEVICE=1".to_string());
        }
        if prefill_attn_device {
            // Same marker as the vendor branch.
            args.push("-DD41F_PREFILL_ATTN_DEVICE=1".to_string());
        }
        if indexer_host_oracle {
            // Same marker as the vendor branch: the selection's device body is
            // gated off, so csrc/w6_indexer_ops.cpp defines the host oracle entry.
            args.push("-DD41F_INDEXER_HOST_ORACLE=1".to_string());
        }
        for source in group_sources(false) {
            let object = out_dir.join(format!("{}.o", source.replace(['/', '.'], "_")));
            compile(compiler, &source, &object, &args);
            objects.push(object);
        }
        archive(&archive_path, &objects);
        args.clear();
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=ds41f_shim");
    if let Some(path) = original_flashmla {
        let directory = path.parent().expect("Original FlashMLA library directory");
        let file = path.file_name().and_then(|name| name.to_str()).expect("Original FlashMLA library name");
        println!("cargo:rustc-link-search=native={}", directory.display());
        // A native link library propagates to the CLI through the Rust shim. A
        // link argument here only affects targets in the shim package.
        println!("cargo:rustc-link-lib=dylib:+verbatim={file}");
        println!("cargo:rustc-link-lib=dylib=python3.12");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
