//! Build script for `mxh3-kernels` (MiniMax-H3 line).
//!
//! P3.2-p swap step 1 compiled and linked **this line's own** FMHA closure so
//! the crate has a real CUDA backend. Step 2 (this revision) adds the
//! H3-authored glue TU (`cuda/h3-fmha-glue.cpp`) to the host set and binds it
//! from `src/fmha.rs`; selecting it from the forward pass is still an opt-in
//! runtime switch in `model/src/dit/attention.rs`.
//!
//! The TU set, the flags and the link recipe are not invented here: they are the
//! recipe the P3.1 probe already ran on the B200 (broker job
//! `20260922-221919-0078`, `VERDICT: PASS`), preserved in
//!
//!     scripts/mxh3/h3-fmha-probe/build.sh
//!
//! with the closure read from, and left in, `cuda/fmha-kernels/`. `build.rs`
//! re-expresses that recipe through `cc` so cargo owns the compile and the link.
//!
//! Mechanism (not text) mirrors the sibling kernel crate's `build.rs` in the
//! same repository layout (a different model line; the path is cited in the
//! P3.2-p step-1 report): the `IG_NO_CUDA` / `IG_CUDA_ARCH` env handling, the
//! declarations-only fallback, `cc`-driven nvcc (which rewrites host flags such
//! as `-fPIC` into the `-Xcompiler` form nvcc accepts), the host-compiler
//! probe, and the absolute link search path. What the H3 line does *not* carry
//! over is the sibling's other kernel families, its fatbin arch list and its
//! `IG_NVCC_THREADS` knob -- this closure is 2 device TUs on one exact-arch
//! family, so those do not apply.
//!
//! # What this step explicitly does NOT do
//!
//! * It does not re-vendor anything. The closure stays exactly where P3.1 put
//!   it, under `cuda/fmha-kernels/`, and is compiled in place.
//! * It does not select a backend. The FFI is now bound (step 2 adds the
//!   H3-authored `cuda/h3-fmha-glue.cpp` to the host set, and
//!   `src/fmha.rs` binds it behind `cfg(not(ig_no_cuda))`), but whether the
//!   forward pass calls it is the opt-in runtime switch in
//!   `model/src/dit/attention.rs`; the reference SDPA seam remains the default.
//!   A green build here is a statement about compilation, not about attention.
//!
//! # Build modes
//!
//! * **declarations-only** -- `IG_NO_CUDA` is set *or* `nvcc` is not reachable
//!   (or the target is not Linux). Nothing is compiled, no link directive is
//!   emitted, and `ig_no_cuda` is set, so a CUDA-free host can still
//!   `cargo check` / `cargo test` this crate.
//! * **CUDA** -- the closure is compiled by `cc` (nvcc for `.cu`, the host C++
//!   compiler for `.cpp`) and linked against this line's prebuilt archives plus
//!   `cudart`, `cuda` and `dl`.

/// Where the prebuilt binaries come from: the cubins, archives, objects and tables that are not
/// compiled from source on this host (TRT-LLM's FMHA cubins and archives, the SGLang and torch
/// cubins, SGLang's FA4 objects). `./build.sh` fetches them as the mxh3 kernel asset pinned in
/// `mxh3-serve/kernels.toml` and exports its directory as `IG_MXH3_PREBUILT`; the directory has
/// the layout of `models/mxh3/b200x8` (paths such as `ig-kernels/vendor/...`). Without the
/// variable, a checkout that still carries the files in tree is used.
fn prebuilt_root(crate_dir: &std::path::Path) -> Option<std::path::PathBuf> {
    println!("cargo:rerun-if-env-changed=IG_MXH3_PREBUILT");
    if let Some(dir) = std::env::var_os("IG_MXH3_PREBUILT") {
        let dir = std::path::PathBuf::from(dir);
        assert!(dir.is_dir(), "IG_MXH3_PREBUILT={} is not a directory", dir.display());
        return Some(dir);
    }
    let in_tree = crate_dir.parent()?.to_path_buf();
    // A tree that still carries the files (the asset is unpacked from such a tree).
    let has_cubin = std::fs::read_dir(in_tree.join("ig-kernels/vendor/sglang-0.5.23/jit"))
        .ok()?
        .filter_map(Result::ok)
        .any(|e| e.path().extension().and_then(|x| x.to_str()) == Some("cubin"));
    has_cubin.then_some(in_tree)
}

/// Copy every prebuilt file the crate's sources embed (`include_bytes!(concat!(env!("OUT_DIR"),
/// "/prebuilt/<path>"))`) into `OUT_DIR/prebuilt/<path>`. Without a prebuilt root the files are
/// written empty: only a declarations-only build may do that (it never loads them), so a CUDA
/// build without the asset fails here by name.
fn stage_prebuilt(crate_dir: &std::path::Path, root: Option<&std::path::Path>, allow_empty: bool) {
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let marker = "/prebuilt/";
    let mut wanted = Vec::new();
    let mut stack = vec![crate_dir.join("src")];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("read src") {
            let path = entry.expect("src entry").path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("read source");
            for (at, _) in text.match_indices("env!(\"OUT_DIR\")") {
                let rest = &text[at..];
                if let Some(start) = rest.find(marker) {
                    let tail = &rest[start + marker.len()..];
                    if let Some(end) = tail.find('"') {
                        wanted.push(tail[..end].to_string());
                    }
                }
            }
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    wanted.sort();
    wanted.dedup();
    for rel in &wanted {
        let dst = out.join("prebuilt").join(rel);
        std::fs::create_dir_all(dst.parent().expect("parent")).expect("create prebuilt dir");
        match root {
            Some(root) => {
                let src = root.join(rel);
                std::fs::copy(&src, &dst)
                    .unwrap_or_else(|e| panic!("prebuilt file {} missing ({e})", src.display()));
                println!("cargo:rerun-if-changed={}", src.display());
            }
            None if allow_empty => std::fs::write(&dst, b"").expect("write placeholder"),
            None => panic!(
                "the mxh3 kernel asset is missing: set IG_MXH3_PREBUILT (./build.sh --model mxh3 \
                 fetches it) to build {rel} into a CUDA build"
            ),
        }
    }
}

fn main() {
    // Flipping IG_NO_CUDA changes whether .cu TUs are compiled and whether
    // cudart is linked, so it must invalidate the cached build: otherwise a
    // declarations-only artifact gets reused by a CUDA build, which fails with
    // "undefined symbol: cuda*". Same rationale as the sibling script.
    println!("cargo:rerun-if-env-changed=IG_NO_CUDA");
    // Without this, flipping IG_CUDA_ARCH reuses the cached closure objects and
    // a run that claims to exercise an architecture silently exercises the
    // previous one.
    println!("cargo:rerun-if-env-changed=IG_CUDA_ARCH");
    // `ig_no_cuda` is declared unconditionally so both modes are warning-free.
    println!("cargo:rustc-check-cfg=cfg(ig_no_cuda)");
    println!("cargo:rustc-check-cfg=cfg(ig_no_nccl)");

    let crate_dir = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let prebuilt = prebuilt_root(&crate_dir);
    let declarations_only = std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux")
        || std::env::var_os("IG_NO_CUDA").is_some()
        || nvcc_missing();
    stage_prebuilt(&crate_dir, prebuilt.as_deref(), declarations_only);
    // Without the asset the embedded images are empty placeholders: the tests that read them skip.
    println!("cargo:rustc-check-cfg=cfg(mxh3_no_prebuilt)");
    if prebuilt.is_none() {
        println!("cargo:rustc-cfg=mxh3_no_prebuilt");
    }

    // The closure is CUDA/Linux only. Unlike the sibling script, set the
    // declarations-only cfg here too, so `cfg!(ig_no_cuda)` never reports a
    // CUDA backend on a host that cannot have one.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        println!("cargo:rustc-cfg=ig_no_cuda");
        return;
    }

    // No CUDA toolchain = `IG_NO_CUDA` is set **or** nvcc is unreachable. This
    // is the branch that lets a CUDA-free sandbox compile and test the crate
    // without setting anything.
    let no_cuda = std::env::var_os("IG_NO_CUDA").is_some() || nvcc_missing();
    if no_cuda {
        // Declarations-only: no compilation input and no link directive. The
        // cfg is what lets `src/lib.rs` describe the build truthfully.
        println!("cargo:rustc-cfg=ig_no_cuda");
        return;
    }

    let prebuilt = prebuilt.expect(
        "the mxh3 kernel asset is missing: set IG_MXH3_PREBUILT (./build.sh --model mxh3 fetches it)",
    );
    println!("cargo:rerun-if-changed=cuda");
    // The Ulysses transport (P5.3-b) is a SECOND independent opt-in. `nccl-a2a` asks for the
    // glue, but the glue can only be compiled where `nccl.h` exists -- and the CUDA host
    // that has a toolkit does not necessarily have NCCL. Rather than fail such a host, the
    // build records `ig_no_nccl`, skips the TU and the link, and `src/a2a.rs` compiles its
    // honest "this host has no NCCL" path. The B200 machine has both.
    let nccl_dir = if std::env::var_os("CARGO_FEATURE_NCCL_A2A").is_some() {
        nccl_include_dir(&cuda_home())
    } else {
        None
    };
    if std::env::var_os("CARGO_FEATURE_NCCL_A2A").is_some() && nccl_dir.is_none() {
        println!(
            "cargo:warning=mxh3 kernels: nccl-a2a was requested but nccl.h was not found; \
             the Ulysses transport is compiled out (ig_no_nccl)"
        );
        println!("cargo:rustc-cfg=ig_no_nccl");
    }

    // The H3 closure payload is Sm100a/Sm100f only -- one exact-arch family for
    // the 128-head shape, so the default is a single arch and it keeps the
    // arch-specific suffix (`100a`, not `100`). IG_CUDA_ARCH overrides it with a
    // comma-separated list, e.g. "100a" or "100a,100f".
    //
    // Each entry is emitted in the probe's exact form,
    // `arch=compute_<a>,code=sm_<a>` (SASS only, no PTX floor): that is the
    // recipe every real B200 run so far used. Adding a PTX fallback is a
    // deliberate change that needs real-machine revalidation, not a default.
    let archs: Vec<String> = std::env::var("IG_CUDA_ARCH")
        .map(|value| value.split(',').map(str::to_owned).collect())
        .unwrap_or_else(|_| vec!["100a".to_string()]);
    let list: Vec<&str> = archs
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if list.is_empty() {
        panic!("IG_CUDA_ARCH is set but names no architecture");
    }

    // Point PATH at the toolkit instead of calling `build.compiler()`: cc-rs
    // resolves "nvcc" itself and rewrites host flags like -fPIC into -Xcompiler
    // form for it, and an explicit compiler path loses that translation (nvcc
    // then rejects -fPIC outright).
    let nv = nvcc();
    if nv.contains('/') {
        if let Some(dir) = std::path::Path::new(&nv).parent() {
            let old = std::env::var("PATH").unwrap_or_default();
            std::env::set_var("PATH", format!("{}:{old}", dir.display()));
        }
    }
    println!(
        "cargo:warning=mxh3 kernels: {} archs [{}]",
        nv,
        list.join(",")
    );

    // nvcc rejects host compilers newer than its toolkit supports. Probe a tiny
    // compile with candidate ccbins and take the first one nvcc accepts.
    //
    // The host-compiler choice is OURS, so neutralize any user CXX: a CXX
    // pointing at an absent tool makes cc-rs emit "Compiler family detection
    // failed" and a bogus -ccbin that clashes with the one we pick (nvcc:
    // "incompatible redefinition for option 'compiler-bindir'"). Feed the probe
    // result back through CXX so cc-rs derives exactly one -ccbin from it.
    match pick_ccbin() {
        Some(bin) => std::env::set_var("CXX", bin),
        None => std::env::remove_var("CXX"),
    }

    let cuda_home = cuda_home();
    let fmha_root = "cuda/fmha-kernels";
    let defines = [
        "TLLM_GEN_EXPORT_INTERFACE",
        "TLLM_FMHA_TRTLLM_COMPAT",
        "TLLM_ENABLE_CUDA",
    ];

    // ---- host TUs: the host C++ compiler, exactly as the probe did -----------
    //
    // TLLM_GEN_EXPORT_INTERFACE + TLLM_FMHA_TRTLLM_COMPAT align the headers with
    // upstream's trtllm_gen_fmha OBJECT library. TLLM_ENABLE_CUDA opens
    // KernelParams.h's real implementation (cuTensorMapEncodeTiled descriptor
    // construction); the default #else is a placeholder with a mismatched
    // signature. -Wa,-I is the host assembler's .incbin search path used by
    // cubinAggregator.cpp; it stays a plain host flag, which is exactly why the
    // host TUs are a separate `cc` build from the nvcc one.
    let mut host = cc::Build::new();
    host.cpp(true)
        .flag("-std=c++17")
        .flag("-O2")
        .flag("-fPIC")
        .include(fmha_root)
        .include(format!("{fmha_root}/trtllmGen_fmha_export"))
        .include(format!("{fmha_root}/third_party"))
        .include(format!("{cuda_home}/include"))
        // The H3-authored glue lives one level up, under cuda/.
        .include("cuda")
        // The Ulysses glue needs nccl.h; a non-default install location must be named
        // explicitly (the machine's /usr/include is already a default, so this is a no-op
        // there and a real path when NCCL_HOME or a toolkit-local copy is used).
        .include(
            nccl_dir
                .clone()
                .unwrap_or_else(|| "/usr/include".to_string()),
        );
    for d in defines {
        host.define(d, None);
    }
    // The H3 line's own glue (the extern "C" surface the `mxh3-kernels` Rust
    // crate binds). It is a host TU: it drives the runner and the kernel-faithful
    // host reference, and it never contains device code, so it stays out of the
    // nvcc build. Driving rules and provenance are in the file header.
    host.file("cuda/h3-fmha-glue.cpp")
        .file(format!("{fmha_root}/fmhaRunner.cpp"))
        .file(format!("{fmha_root}/cubin/cubinAggregator.cpp"))
        .file(format!(
            "{fmha_root}/tensorrt_llm/common/cudaDriverWrapper.cpp"
        ))
        .file(format!("{fmha_root}/tensorrt_llm/common/envUtils.cpp"))
        .file(format!("{fmha_root}/tensorrt_llm/common/stringUtils.cpp"))
        .file(format!("{fmha_root}/tensorrt_llm/common/tllmException.cpp"))
        // logger.cpp / assert.cpp were discovered by the linker on the probe
        // (Logger::getLogger, DebugConfig::isCheckDebugEnabled): the prebuilt
        // archives carry the trtllm-gen DSL, not TRT-LLM's common:: support
        // code, so this line must compile it itself.
        .file(format!("{fmha_root}/tensorrt_llm/common/logger.cpp"))
        .file(format!("{fmha_root}/tensorrt_llm/common/assert.cpp"))
        // .incbin search path, relative to the crate root (the build script CWD).
        .flag(format!("-Wa,-I{}", prebuilt.join("ig-kernels/cuda/fmha-kernels/cubin/cubins").display()));
    // The Ulysses a2a glue (P5.3-b) is a second H3-authored host TU in the same archive.
    // It is added only under the `nccl-a2a` feature because it is the one TU here that
    // needs NCCL, and a machine without libnccl must still build this line's closure.
    if nccl_dir.is_some() {
        host.file("cuda/h3-a2a-glue.cpp");
    }
    // P6.1 step 2a: the device primitives + bf16 GEMM glue is a THIRD H3-authored host TU.
    // It needs only cudart/cuBLASLt (no NCCL, no prebuilt archive), so it is gated on its own
    // feature and links its own library below.
    let cuda_ops = std::env::var_os("CARGO_FEATURE_CUDA_OPS").is_some();
    if cuda_ops {
        host.file("cuda/h3-ops-glue.cpp");
    }
    // R1 S1: launchers for the vendored SGLang 0.5.23 kernels (driver API + cuBLAS/cuBLASLt).
    let sgl_kernels = std::env::var_os("CARGO_FEATURE_SGL_KERNELS").is_some();
    if sgl_kernels {
        host.file("cuda/h3-sgl-glue.cpp");
        // R1 S3b: launchers of the vendored SGLang kernels of the video-VAE ViT decoder.
        host.file("cuda/h3-sgl-vae-glue.cpp");
        // R2 FP8 step 1: launchers of SGLang's MXFP8 producers and the block-scaled cuBLASLt GEMM.
        host.file("cuda/h3-sgl-mxfp8-glue.cpp");
        // R2 FP8 step 2: launcher of SGLang's per-tensor FP8 quantizer (q/k/v in front of cuDNN FP8 SDPA).
        host.file("cuda/h3-sgl-fp8attn-glue.cpp");
    }
    host.compile("mxh3_fmha_host");

    // R1 S1-3: cuDNN SDPA built the way torch builds it (cuda/h3-sgl-sdpa.cpp). The library must be
    // the cuDNN 9.24 SGLang loads (its venv's nvidia-cudnn wheel), and the graph is described with
    // cudnn-frontend headers; both locations are named explicitly instead of guessed:
    //   IG_MXH3_CUDNN_DIR          the wheel's nvidia/cudnn directory (include/ + lib/libcudnn.so.9)
    //   IG_MXH3_CUDNN_FE_INCLUDE   the directory holding cudnn_frontend.h
    // The runtime loader must find the same lib/ (LD_LIBRARY_PATH in the payload; ldd is recorded).
    let cudnn = if sgl_kernels {
        let dir = std::env::var("IG_MXH3_CUDNN_DIR")
            .expect("sgl-kernels needs IG_MXH3_CUDNN_DIR (SGLang venv's nvidia/cudnn directory)");
        let fe = std::env::var("IG_MXH3_CUDNN_FE_INCLUDE")
            .expect("sgl-kernels needs IG_MXH3_CUDNN_FE_INCLUDE (directory of cudnn_frontend.h)");
        let mut sdpa = cc::Build::new();
        sdpa.cpp(true)
            .flag("-std=c++17")
            .flag("-O2")
            .flag("-fPIC")
            .flag("-w") // the frontend headers are third-party and noisy
            .include(format!("{dir}/include"))
            .include(&fe)
            .include(format!("{cuda_home}/include"))
            .file("cuda/h3-sgl-sdpa.cpp")
            // R1 S3b: decode convolutions replayed with the engine configs of the cuDNN ledger.
            .file("cuda/h3-cudnn-conv.cpp")
            // R1 S3b: launcher of torch's NNC snakebeta CUBIN (vendor/torch-2.14.1-nnc).
            .file("cuda/h3-nnc-glue.cpp")
            .compile("mxh3_sgl_sdpa");
        Some(dir)
    } else {
        None
    };
    println!("cargo:rerun-if-env-changed=IG_MXH3_CUDNN_DIR");
    println!("cargo:rerun-if-env-changed=IG_MXH3_CUDNN_FE_INCLUDE");

    // R1 S4c: SGLang's FA4 (CuTe DSL) forward objects (vendor/sglang-0.5.23/cute, PROVENANCE.md). Each
    // exported tvm-ffi object is linked unchanged into a shared object whose undefined symbols resolve
    // against the CuTe DSL runtime and tvm-ffi libraries of the same venv (located from
    // IG_MXH3_CUDNN_DIR = <site-packages>/nvidia/cudnn); src/sgl.rs embeds the shared objects and
    // cuda/h3-sgl-fa4-glue.cpp loads them from a memfd. Host link only (no compiler step for device code).
    // R3-1 adds the two non-causal objects of the DiT attention fallback (PROVENANCE.md, R3-1 section).
    if let Some(dir) = &cudnn {
        // In a venv the three wheels share one site-packages; the fetched install keeps each
        // wheel in its own directory, named by IG_MXH3_TVM_FFI_SITE and IG_MXH3_CUTE_DSL_SITE.
        let site = std::path::Path::new(dir)
            .parent()
            .and_then(|p| p.parent())
            .expect("IG_MXH3_CUDNN_DIR must be <site-packages>/nvidia/cudnn")
            .to_path_buf();
        let site_of = |var: &str| {
            println!("cargo:rerun-if-env-changed={var}");
            std::env::var_os(var).map(std::path::PathBuf::from).unwrap_or_else(|| site.clone())
        };
        let tvm_site = site_of("IG_MXH3_TVM_FFI_SITE");
        let cute_site = site_of("IG_MXH3_CUTE_DSL_SITE");
        let tvm_inc = tvm_site.join("tvm_ffi/include");
        let cute_lib = cute_site.join("nvidia_cutlass_dsl/cu13/lib");
        let tvm_lib = tvm_site.join("tvm_ffi/lib");
        for p in [&tvm_inc, &cute_lib, &tvm_lib] {
            assert!(p.is_dir(), "S4c FA4 needs {} (SGLang venv)", p.display());
        }
        cc::Build::new()
            .cpp(true)
            .flag("-std=c++17")
            .flag("-O2")
            .flag("-fPIC")
            .include(&tvm_inc)
            .file("cuda/h3-sgl-fa4-glue.cpp")
            .compile("mxh3_sgl_fa4");
        let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR");
        for obj in ["fa4_fwd_907ca6ac97dc", "fa4_fwd_c64cf2ab0279", "fa4_fwd_1d3edaa2a071", "fa4_fwd_0432cb64c8ef"] {
            let src = prebuilt.join(format!("ig-kernels/vendor/sglang-0.5.23/cute/{obj}.o")).display().to_string();
            let dst = format!("{out_dir}/lib{obj}.so");
            let mut link = std::process::Command::new("cc");
            // A build against a venv needs the venv's directories in the object. In the fetched install they
            // come from the binary's DT_RPATH and the ranks' library path, and the build's own path stays out.
            if std::env::var_os("IG_MXH3_CUTE_DSL_SITE").is_none() {
                link.arg(format!("-Wl,-rpath,{}:{}", cute_lib.display(), tvm_lib.display()));
            }
            let status = link
                .arg("-shared")
                .arg("-o")
                .arg(&dst)
                .arg(&src)
                .arg(format!("-L{}", cute_lib.display()))
                .arg(format!("-L{}", tvm_lib.display()))
                .arg("-lcute_dsl_runtime")
                .arg("-ltvm_ffi")
                .arg(format!("-Wl,-soname,lib{obj}.so"))
                .arg("-Wl,--no-undefined")
                .arg("-Wl,-z,now")
                .status()
                .expect("cc -shared (FA4 object)");
            assert!(status.success(), "linking {src} into {dst} failed");
            println!("cargo:rerun-if-changed={src}");
        }
        println!("cargo:rerun-if-changed=cuda/h3-sgl-fa4-glue.cpp");
    }

    // ---- device TUs: nvcc ----------------------------------------------------
    //
    // No -fPIC here on purpose: cc-rs adds -Xcompiler=-fPIC itself, and a bare
    // -fPIC makes nvcc reject the command line outright.
    let mut dev = cc::Build::new();
    dev.cuda(true)
        .flag("-O3")
        .flag("-std=c++17")
        .flag("--use_fast_math")
        .flag("--default-stream=per-thread")
        // "declared but never referenced": device-only code kept deliberately
        // for kernels that are not driven from this crate yet.
        .flag("--diag-suppress=177")
        .include(fmha_root)
        .include(format!("{fmha_root}/trtllmGen_fmha_export"))
        .include(format!("{fmha_root}/third_party"));
    for d in defines {
        dev.define(d, None);
    }
    dev.file(format!("{fmha_root}/fmhaReduction.cu"))
        .file(format!("{fmha_root}/prepareCustomMask.cu"));
    // P6.1: the H3-authored device kernels (norm family, rope, activations, row ops, the
    // rank-1 row-broadcast bias add and the two boundary casts). Same arch list as the
    // closure's device TUs, so the sm100a codegen is the one the B200 runs.
    if cuda_ops {
        dev.file("cuda/h3-ops-kernels.cu");
    }
    for a in &list {
        dev.flag("-gencode")
            .flag(format!("arch=compute_{a},code=sm_{a}"));
    }
    dev.compile("mxh3_fmha_dev");

    // R1 S3a: the ATen-semantics kernels of the denoise loop (cuda/h3-aten-kernels.cu). A device TU
    // of its own because its numerics must follow torch's build: nvcc's precise defaults, spelled out
    // here, and never --use_fast_math.
    if sgl_kernels {
        let mut aten = cc::Build::new();
        aten.cuda(true)
            .flag("-O3")
            .flag("-std=c++17")
            .flag("-prec-div=true")
            .flag("-prec-sqrt=true")
            .flag("-ftz=false")
            .flag("-fmad=true")
            .file("cuda/h3-aten-kernels.cu")
            // R1 S3b: the decode's ATen-semantics kernels, same precise flags.
            .file("cuda/h3-aten-decode.cu")
            // R1 S4c: the Qwen3-VL text encoder's ATen-semantics kernels, same precise flags.
            .file("cuda/h3-aten-encoder.cu")
            // R3 G2 A1: the Qwen3-VL vision tower's ATen-semantics kernels (N1-N5), same flags.
            .file("cuda/h3-aten-vision.cu");
        for a in &list {
            aten.flag("-gencode").flag(format!("arch=compute_{a},code=sm_{a}"));
        }
        aten.compile("mxh3_aten_dev");

        // R3 G2 A2: the video-VAE encoder's ATen-semantics kernels (N-GN, N-PAD), same precise flags,
        // but as a build of ONE file: cc-rs compiles multi-file CUDA builds with --device-c (relocatable device
        // code), and for RowwiseMomentsCUDAKernel that keeps dead int64 shuffles and adds WARPSYNC.COLLECTIVE
        // fallbacks; compiled whole-program (no --device-c, as libtorch's kernels are) its FP / MUFU sequence is the
        // libtorch sm_100 kernel's, instruction for instruction (checked by a SASS comparison).
        let mut vae_enc = cc::Build::new();
        vae_enc
            .cuda(true)
            .flag("-O3")
            .flag("-std=c++17")
            .flag("-prec-div=true")
            .flag("-prec-sqrt=true")
            .flag("-ftz=false")
            .flag("-fmad=true")
            .file("cuda/h3-aten-vae-enc.cu");
        for a in &list {
            vae_enc.flag("-gencode").flag(format!("arch=compute_{a},code=sm_{a}"));
        }
        vae_enc.compile("mxh3_aten_vae_enc_dev");

        // R3 G8b C-2: ATen's elementwise launch templates (cuda/h3-aten-loops.cu), one file of its
        // own with the same precise flags plus libtorch's --expt-relaxed-constexpr --expt-extended-lambda (the copied
        // templates use std::get / std::apply / std::array and GPU lambdas on the device, as libtorch does).
        let mut loops = cc::Build::new();
        loops
            .cuda(true)
            .flag("-O3")
            .flag("-std=c++17")
            .flag("-prec-div=true")
            .flag("-prec-sqrt=true")
            .flag("-ftz=false")
            .flag("-fmad=true")
            .flag("--expt-relaxed-constexpr")
            .flag("--expt-extended-lambda")
            .file("cuda/h3-aten-loops.cu");
        for a in &list {
            loops.flag("-gencode").flag(format!("arch=compute_{a},code=sm_{a}"));
        }
        loops.compile("mxh3_aten_loops_dev");

        // R3 G8a A2: the audio-VAE encoder's ATen-semantics kernels, same
        // precise flags, a one-file whole-program build like the video-VAE encoder's (no --device-c).
        let mut audio_enc = cc::Build::new();
        audio_enc
            .cuda(true)
            .flag("-O3")
            .flag("-std=c++17")
            .flag("-prec-div=true")
            .flag("-prec-sqrt=true")
            .flag("-ftz=false")
            .flag("-fmad=true")
            .file("cuda/h3-aten-audio-enc.cu");
        for a in &list {
            audio_enc.flag("-gencode").flag(format!("arch=compute_{a},code=sm_{a}"));
        }
        audio_enc.compile("mxh3_aten_audio_enc_dev");
    }

    // ---- this line's prebuilt archives + CUDA runtime/driver ---------------
    //
    // The search path must be ABSOLUTE: rustc resolves a relative -L against its
    // own CWD (the workspace root, models/mxh3/b200x8), not the build script's CWD (the
    // package root), so "cuda/fmha-kernels/lib" would resolve elsewhere and the
    // link would fail with "could not find native static library". Same lesson as
    // the sibling script.
    println!(
        "cargo:rustc-link-search=native={}",
        prebuilt.join("ig-kernels/cuda/fmha-kernels/lib").display()
    );
    // Link order: FmhaLib before Gen (Gen is FmhaLib's undefined closure).
    println!("cargo:rustc-link-lib=static=TrtLlmGenFmhaLib");
    println!("cargo:rustc-link-lib=static=TrtLlmGen");
    // cudart: runtime. cuda: driver API used by cudaDriverWrapper.cpp.
    // dl: that same TU uses dlopen (a no-op on glibc >= 2.34, required below it).
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cuda");
    println!("cargo:rustc-link-lib=dl");
    // NCCL, only when the Ulysses transport was asked for. The B200 machine carries
    // libnccl.so.2 with the matching nccl.h; this sandbox deliberately does not, which is
    // exactly why the feature exists and why the default build never mentions NCCL.
    if nccl_dir.is_some() {
        // The pinned NCCL wheel (NCCL_HOME, ./build.sh) ships only the SONAME file, like the cuDNN
        // wheel below, so it is linked verbatim from its own lib/.
        let wheel_lib = std::env::var("NCCL_HOME").ok().map(|h| format!("{h}/lib"));
        match wheel_lib.filter(|l| {
            let l = std::path::Path::new(l);
            l.join("libnccl.so.2").exists() && !l.join("libnccl.so").exists()
        }) {
            Some(lib) => {
                println!("cargo:rustc-link-search=native={lib}");
                println!("cargo:rustc-link-lib=dylib:+verbatim=libnccl.so.2");
            }
            None => println!("cargo:rustc-link-lib=nccl"),
        }
    }
    // cuBLASLt, only when the P6.1 device ops were asked for. The gelu/GEMM work of the device
    // path routes here; the P6.0 compute-path decision chose this general-purpose library.
    if cuda_ops || sgl_kernels {
        println!("cargo:rustc-link-lib=cublasLt");
    }
    // The SGLang GEMM path calls cublasGemmEx the way torch does (S1a cuBLAS log).
    if sgl_kernels {
        println!("cargo:rustc-link-lib=cublas");
    }
    if let Some(dir) = &cudnn {
        // The wheel ships only the SONAME file (no libcudnn.so dev link), so link it verbatim.
        println!("cargo:rustc-link-search=native={dir}/lib");
        println!("cargo:rustc-link-lib=dylib:+verbatim=libcudnn.so.9");
        // cudnn-frontend 1.33's experimental NVRTC shim is referenced by the headers even though the
        // SDPA path never calls it. The toolkit's libnvrtc.so.13 is byte-identical to the one in
        // SGLang's venv (nvidia/cu13/lib), which is also the NVRTC cuDNN's runtime-compiled engines use.
        println!("cargo:rustc-link-lib=nvrtc");
    }
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_CUDA_OPS");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_SGL_KERNELS");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_NCCL_A2A");
    println!("cargo:rerun-if-env-changed=NCCL_HOME");
    println!("cargo:rustc-link-search=native={cuda_home}/lib64");
}

/// The directory holding `nccl.h`, if this host has one.
///
/// Searched in the order the machine's layouts actually use: an explicit `NCCL_HOME`, the
/// toolkit's own include dir, then the two system include dirs. Returning the directory
/// (not a bool) is what lets the build add the right `-I` for a non-default install.
fn nccl_include_dir(cuda_home: &str) -> Option<String> {
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(home) = std::env::var("NCCL_HOME") {
        candidates.push(format!("{home}/include"));
    }
    candidates.push(format!("{cuda_home}/include"));
    candidates.push("/usr/local/include".to_string());
    candidates.push("/usr/include".to_string());
    candidates
        .into_iter()
        .find(|dir| std::path::Path::new(dir).join("nccl.h").exists())
}

/// The CUDA toolkit root: `CUDA_HOME` when set, otherwise the standard prefix.
/// Kept consistent with the probe's `CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"`.
fn cuda_home() -> String {
    std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into())
}

/// Whether no usable nvcc can be found: `IG_NVCC` override absent/broken, no
/// `nvcc` on PATH, and no `/usr/local/cuda/bin/nvcc`.
fn nvcc_missing() -> bool {
    if let Ok(explicit) = std::env::var("IG_NVCC") {
        return !std::path::Path::new(&explicit).is_file();
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            if dir.join("nvcc").is_file() {
                return false;
            }
        }
    }
    !std::path::Path::new("/usr/local/cuda/bin/nvcc").exists()
}

/// The nvcc to build with. PATH may hold an older toolkit than the one
/// /usr/local/cuda points at, and picking the wrong one silently drops every
/// arch the older toolkit cannot name, so prefer the CUDA_HOME toolkit.
fn nvcc() -> String {
    if let Ok(env) = std::env::var("IG_NVCC") {
        return env;
    }
    let cuda = format!("{}/bin/nvcc", cuda_home());
    if std::path::Path::new(&cuda).exists() {
        return cuda;
    }
    "nvcc".into()
}

/// First candidate host compiler nvcc accepts, or `None` to let nvcc report its
/// own error. `NVCC_CCBIN` short-circuits the probe.
fn pick_ccbin() -> Option<String> {
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(env) = std::env::var("NVCC_CCBIN") {
        return Some(env); // explicit override, no probe
    }
    candidates.push("c++".into());
    for v in ["14", "13", "12", "11", "10"] {
        candidates.push(format!("g++-{v}"));
    }
    let out = std::env::var("OUT_DIR").unwrap_or_else(|_| ".".into());
    let probe = format!("{out}/ccbin_probe.cu");
    std::fs::write(&probe, "int main(){return 0;}\n").ok()?;
    for cand in candidates {
        let ok = std::process::Command::new(nvcc())
            .args([&format!("-ccbin={cand}"), "-c", &probe, "-o"])
            .arg(format!("{out}/ccbin_probe.o"))
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if ok {
            return Some(cand);
        }
    }
    None // let nvcc use its default and report its own error
}
