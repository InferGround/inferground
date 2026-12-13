use std::path::{Path, PathBuf};

/// A build switch: on with the old variable set to `1` (internal A/B builds, as
/// before), or with the crate feature (`CARGO_FEATURE_<FEATURE>`; dsv4pro-serve turns on
/// the official set through ig-engine) in a build that compiles CUDA. A declarations-only
/// build (IG_NO_CUDA or no nvcc) links neither library, so the feature leaves its cfg off
/// there and the protocol test binaries still link (their caps report false).
fn switch(feature: &str, env: &str, cuda_build: bool) -> bool {
    println!("cargo:rerun-if-env-changed={env}");
    std::env::var(env).as_deref() == Ok("1")
        || (cuda_build && std::env::var_os(format!("CARGO_FEATURE_{feature}")).is_some())
}

/// The architecture list: IG_CUDA_ARCH when set, else `100a` under the `hw-b200x8`
/// feature (the official B200 binary), else the default list (`None`: resolved
/// against the toolkit by `default_archs`).
fn arch_request() -> Option<Vec<String>> {
    match std::env::var("IG_CUDA_ARCH") {
        Ok(value) => Some(value.split(',').map(str::to_owned).collect()),
        Err(_) if std::env::var_os("CARGO_FEATURE_HW_B200X8").is_some() => Some(vec!["100a".into()]),
        Err(_) => None,
    }
}

/// The nvcc arguments of build.sh's release prefix map (INFERGROUND_NVCC_PREFIX_MAP,
/// \x1f-separated), so the objects nvcc builds name no host or checkout path.
fn nvcc_prefix_map() -> Vec<String> {
    std::env::var("INFERGROUND_NVCC_PREFIX_MAP").unwrap_or_default()
        .split('\x1f').filter(|arg| !arg.is_empty()).map(str::to_owned).collect()
}

/// Where the FMHA cubin closure (`cubin/`) and the two prebuilt TRT-LLM archives
/// (`lib/`) come from. The public tree does not carry them: they are the
/// `fmha-kernels` release asset of dsv4pro-serve/kernels.toml, whose `env` sets
/// this variable to the unpacked directory. Unset (or empty), the in-tree copy
/// under cuda/fmha-kernels is used. Returned relative to the build script's CWD
/// (the package root) for the in-tree copy, so its compile lines stay as before.
// The name is spelled out where it is read so scripts/build/check-build-env.py sees it.
const FMHA_KERNELS_ENV: &str = "IG_PRO_FMHA_KERNELS_DIR";
const FMHA_TREE: &str = "cuda/fmha-kernels";
/// The files the build needs from that directory (checked before use).
const FMHA_KERNELS_FILES: [&str; 4] = [
    "cubin/kernelMetaInfo.h",
    "cubin/cubinAggregator.cpp",
    "lib/libTrtLlmGen.a",
    "lib/libTrtLlmGenFmhaLib.a",
];

fn fmha_kernels_dir() -> Option<PathBuf> {
    std::env::var_os("IG_PRO_FMHA_KERNELS_DIR").filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// The directory to build from: the variable's, or the in-tree one. Panics with
/// what to do when the needed files are not there (a public checkout without the
/// asset), instead of a compiler error about a missing header.
fn fmha_kernels_root(crate_dir: &Path) -> PathBuf {
    let (root, source) = match fmha_kernels_dir() {
        Some(dir) => (dir, FMHA_KERNELS_ENV.to_string()),
        None => (PathBuf::from(FMHA_TREE), format!("the in-tree {FMHA_TREE} ({FMHA_KERNELS_ENV} unset)")),
    };
    let missing: Vec<&str> =
        FMHA_KERNELS_FILES.iter().copied().filter(|f| !crate_dir.join(&root).join(f).is_file()).collect();
    if !missing.is_empty() || !crate_dir.join(&root).join("cubin/cubins").is_dir() {
        panic!(
            "ig-kernels: the FMHA kernels are missing from {} = {} (missing: {}{}). They are the \
             `fmha-kernels` release asset of models/dsv4/b200x8/dsv4pro-serve/kernels.toml: build with \
             ./build.sh (it fetches the asset and sets {FMHA_KERNELS_ENV}), or set {FMHA_KERNELS_ENV} \
             to the unpacked directory that holds cubin/ and lib/.",
            source,
            crate_dir.join(&root).display(),
            missing.join(", "),
            if crate_dir.join(&root).join("cubin/cubins").is_dir() { "" } else { " cubin/cubins/" },
        );
    }
    // fmhaKernels.h / fmhaReduction.h include "cubin/kernelMetaInfo.h" with quotes, so
    // the compiler finds the in-tree copy next to them before any -I directory. With the
    // asset in use and the in-tree cubin/ still present (an internal checkout), the build
    // would mix the in-tree header with the asset's cubins, and the cache key (which
    // hashes the asset's cubin/ in place of the tree's) would miss the header it used.
    // Refuse unless the two copies are the same.
    let tree = crate_dir.join(FMHA_TREE);
    if root != Path::new(FMHA_TREE) && tree.join("cubin").is_dir() {
        for file in ["cubin/kernelMetaInfo.h", "cubin/cubinAggregator.cpp"] {
            let ours = std::fs::read(tree.join(file)).ok();
            let theirs = std::fs::read(crate_dir.join(&root).join(file)).ok();
            if ours != theirs {
                panic!(
                    "ig-kernels: {FMHA_KERNELS_ENV} = {} and the in-tree {FMHA_TREE}/{file} differ. The quoted \
                     include of cubin/kernelMetaInfo.h resolves to the in-tree copy first, so the build would \
                     mix the two; unset {FMHA_KERNELS_ENV}, or repack the fmha-kernels asset from the tree.",
                    crate_dir.join(&root).display(),
                );
            }
        }
    }
    root
}

fn main() {
    println!("cargo:rerun-if-env-changed=INFERGROUND_NVCC_PREFIX_MAP");
    println!("cargo:rerun-if-env-changed=IG_PRO_FMHA_KERNELS_DIR");
    // `inferground info` caps (ig_kernels::BUILD_CAPS): the architecture request, also
    // in declarations-only builds.
    println!("cargo:rustc-env=IG_KERNELS_CUDA_ARCHS={}", arch_request().map_or("default".into(), |a| a.join(",")));
    // IG_NO_CUDA decides whether this script compiles the .cu files / links cudart: it must rerun
    // when the variable flips, otherwise the output of a no-CUDA build (declarations-only, no
    // link directives) is wrongly cached into a real CUDA build, causing rust-lld
    // "undefined symbol: cuda*" (the first failure hit by the real-GPU compile/link test).
    println!("cargo:rerun-if-env-changed=IG_NO_CUDA");
    // Without this, flipping IG_CUDA_ARCH reuses the cached fatbin: the
    // "verified" run silently tests the OLD arch list (bit us when
    // validating sm_100 on B200 - the arch-100 selftest run actually
    // reused the default-list fatbin).
    println!("cargo:rerun-if-env-changed=IG_CUDA_ARCH");
    // Declare `ig_no_cuda` as a valid cfg (whether set or not, to avoid unexpected_cfgs warnings).
    println!("cargo:rustc-check-cfg=cfg(ig_no_cuda)");
    // Set only when the GCC<=10 FMHA ABI shim is compiled (see fmha()).
    println!("cargo:rustc-check-cfg=cfg(fmha_abi_shim)");
    // A2.5a: the optional DeepEP C ABI backend cfg is always declared (default
    // OFF); it is only set below when IG_EP_DEEPE_CABI=1 in a CUDA build.
    println!("cargo:rustc-check-cfg=cfg(ig_ep_deepe_cabi)");
    // A2.11: the low-latency (LL) half of the C ABI is a second, larger switch
    // on top of it. Declared always, set only for IG_EP_LL=1.
    println!("cargo:rustc-check-cfg=cfg(ig_ep_deepe_ll)");
    // S1 W-D: the DeepGEMM FP8/FP4 tensor-core C ABI is default OFF. The cfg
    // gates the Rust FFI module and the link below; unset means no symbol and
    // no dependency (nm/ldd evidence in the W-D report).
    println!("cargo:rustc-check-cfg=cfg(ig_fp8_gemm)");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return; // kernels are CUDA/Linux; other hosts get an empty crate
    }
    // A2.5a/b: emit the DeepEP C ABI cfg whenever the switch is on, even under
    // IG_NO_CUDA, so the FFI module and the engine's cfg-gated path still
    // type-check; only the link below needs a CUDA build.
    println!("cargo:rerun-if-env-changed=IG_EP_DEEPE_CABI");
    println!("cargo:rerun-if-env-changed=IG_EP_LL");
    println!("cargo:rerun-if-env-changed=DEEPEP_A1_OUT");
    // S1 W-D: same shape as the DeepEP C ABI switch. Emitted before the
    // no-CUDA return so the FFI module type-checks in declarations-only
    // builds; the link below needs a CUDA build.
    println!("cargo:rerun-if-env-changed=DEEPGEMM_CABI_OUT");
    println!("cargo:rerun-if-env-changed=IG_DENSE_FP8");
    println!("cargo:rerun-if-env-changed=DENSE_GEMV_CABI_OUT");
    // SO-4 (IG_DENSE_LT=1): the cuBLASLt fp8 dense GEMM C ABI is a build-time
    // switch as well as a runtime one (the same contract as IG_DENSE_FP8): unset
    // compiles no TU, emits no cfg and links no cuBLASLt, so the default binary
    // does not even grow a libcublasLt dependency. The lease A/B arms share one
    // binary built with the switch on; arm A leaves the runtime variable unset.
    // Cell-4 D2a review fix: declare the cfg next to the other check-cfg
    // lines (the IG_FP8_GEMM pattern) so the cfg-gated module never trips
    // unexpected_cfgs.
    println!("cargo:rustc-check-cfg=cfg(ig_dense_fp8)");
    println!("cargo:rustc-check-cfg=cfg(ig_dense_lt)");
    // P2-M4: the trtllm-gen FP4 expert path is a build-time switch on top of
    // IG_FP8_GEMM (same contract as the rest): unset compiles no TU, emits no
    // cfg and links no symbol from cuda/dg_trtllm_fp4*.cu, so the default build
    // is unchanged. The A/B arms share one binary built with the switch on; arm
    // A leaves IG_EXPERT_TRTLLM unset at runtime.
    println!("cargo:rerun-if-env-changed=IG_TRTLLM_FP4");
    println!("cargo:rustc-check-cfg=cfg(ig_trtllm_fp4)");
    let trtllm_fp4 = std::env::var("IG_TRTLLM_FP4").as_deref() == Ok("1");
    if trtllm_fp4 {
        println!("cargo:rustc-cfg=ig_trtllm_fp4");
    }
    let cuda_build = std::env::var_os("IG_NO_CUDA").is_none() && !nvcc_missing();
    let fp8_gemm = switch("FP8_GEMM", "IG_FP8_GEMM", cuda_build);
    // For ig-engine's mirrored cfg (DEP_IG_KERNELS_FP8_GEMM).
    println!("cargo:fp8_gemm={fp8_gemm}");
    if fp8_gemm {
        println!("cargo:rustc-cfg=ig_fp8_gemm");
    }
    // Cell-4 dense GEMV fp4 C ABI, default OFF (same contract as IG_FP8_GEMM):
    // unset emits nothing and the default binary carries zero dense_gemv symbols.
    let dense_fp8 = std::env::var("IG_DENSE_FP8").as_deref() == Ok("1");
    if dense_fp8 {
        println!("cargo:rustc-cfg=ig_dense_fp8");
    }
    // SO-4 third round: cuBLASLt fp8 dense path for the R=8 batch lane.
    // Default OFF; unset = no TU, no cfg, no cuBLASLt link (byte-identical
    // default build).
    let dense_lt = switch("DENSE_LT", "IG_DENSE_LT", cuda_build);
    println!("cargo:dense_lt={dense_lt}");
    if dense_lt {
        println!("cargo:rustc-cfg=ig_dense_lt");
    }
    let deep_ep_cabi = std::env::var("IG_EP_DEEPE_CABI").as_deref() == Ok("1");
    if deep_ep_cabi {
        println!("cargo:rustc-cfg=ig_ep_deepe_cabi");
    }
    // A2.11 LL: only ever on together with the C ABI. The cfg gates the
    // engine's LL code; the link below additionally needs the LL .so, which
    // deepep-a1-build.sh only produces under the same switch.
    let deep_ep_ll = deep_ep_cabi && std::env::var("IG_EP_LL").as_deref() == Ok("1");
    if deep_ep_ll {
        println!("cargo:rustc-cfg=ig_ep_deepe_ll");
    }
    // No CUDA toolchain = `IG_NO_CUDA` is set **or** nvcc is unavailable (same test as
    // inferground-engine/build.rs): skip nvcc compilation (no cudart link) and build kernels as
    // declarations-only. A sandbox (no nvcc) is then fully green on `cargo check` /
    // `cargo test --workspace` without setting any env var, while a real B200 (nvcc present, no
    // IG_NO_CUDA) compiles the .cu files and links cudart as usual. Also emits the `ig_no_cuda`
    // cfg so GPU-related test targets (tests/selftests.rs, the engine device backend) are
    // excluded at compile time.
    let no_cuda = std::env::var_os("IG_NO_CUDA").is_some() || nvcc_missing();
    if no_cuda {
        println!("cargo:rustc-cfg=ig_no_cuda");
        return;
    }

    let crate_dir = std::env::current_dir().expect("ds kernels: resolve Cargo build directory");

    // A2.5a: optional DeepEP C ABI backend link, default OFF. The shared
    // library is produced by scripts/dsv4/deepep-a1-build.sh (nvcc device-links
    // the upstream dispatch/combine device code); when the switch is unset
    // nothing here runs and the default build is byte-for-byte unchanged.
    if deep_ep_cabi {
        let out = std::env::var("DEEPEP_A1_OUT").unwrap_or_else(|_| {
            format!("{}/../../.deepep-a1-build", crate_dir.display())
        });
        let cabi = format!("{out}/cabi");
        println!("cargo:warning=ds kernels: IG_EP_DEEPE_CABI=1 linking {cabi}/libdeep_ep_cabi.so");
        println!("cargo:rustc-link-search=native={cabi}");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{cabi}");
        println!("cargo:rustc-link-lib=dylib=deep_ep_cabi");
        if deep_ep_ll {
            println!("cargo:warning=ds kernels: IG_EP_LL=1 linking {cabi}/libdeep_ep_ll_cabi.so");
            println!("cargo:rustc-link-lib=dylib=deep_ep_ll_cabi");
        }
    }
    // S1 W-D: link the DeepGEMM C ABI only when IG_FP8_GEMM=1. The shared
    // library comes from scripts/dsv4/deepgemm-build.sh (deep_gemm_cabi.cpp +
    // a minimal torch shim, so no libtorch is involved). Unset: nothing is
    // emitted, so the default binary carries zero dg_ symbols and no
    // libdeep_gemm_cabi dependency.
    if fp8_gemm {
        let out = std::env::var("DEEPGEMM_CABI_OUT").unwrap_or_else(|_| {
            format!("{}/../../.deepgemm-cabi-build", crate_dir.display())
        });
        // A public checkout has no .deepgemm-cabi-build: say what to do instead of a
        // bare "unable to find library -ldeep_gemm_cabi" at the link.
        if !Path::new(&out).join("libdeep_gemm_cabi.so").is_file() {
            panic!(
                "ig-kernels: fp8-gemm is on but {out}/libdeep_gemm_cabi.so does not exist{}. It is the \
                 deepgemm-runtime release asset of models/dsv4/b200x8/dsv4pro-serve/kernels.toml: build with \
                 ./build.sh (it fetches the asset and sets DEEPGEMM_CABI_OUT), or set DEEPGEMM_CABI_OUT \
                 to the directory that holds libdeep_gemm_cabi.so.",
                if std::env::var_os("DEEPGEMM_CABI_OUT").is_some() { "" } else { " (DEEPGEMM_CABI_OUT unset)" },
            );
        }
        println!("cargo:warning=ds kernels: IG_FP8_GEMM=1 linking {out}/libdeep_gemm_cabi.so");
        println!("cargo:rustc-link-search=native={out}");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{out}");
        println!("cargo:rustc-link-lib=dylib=deep_gemm_cabi");
        // ROUTE-E0: the expert-shape route lane links its own host-only
        // library from the same output directory. Its dg_* launcher symbols
        // resolve against libdeep_gemm_cabi.so above at load time. Same
        // switch, same default-off contract: unset emits nothing at all.
        println!("cargo:rustc-link-lib=dylib=deep_gemm_expert_route");
    }
    // Cell-4 dense GEMV fp4 C ABI (IG_DENSE_FP8=1), built by
    // scripts/dsv4/dense-gemv-build.sh with the cutlass include tree.
    // Unset: nothing is emitted; default binaries carry no dense_gemv symbols.
    if dense_fp8 {
        let out = std::env::var("DENSE_GEMV_CABI_OUT").unwrap_or_else(|_| {
            format!("{}/../../.dense-gemv-cabi-build", crate_dir.display())
        });
        println!("cargo:warning=ds kernels: IG_DENSE_FP8=1 linking {out}/libdense_gemv_cabi.so");
        println!("cargo:rustc-link-search=native={out}");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{out}");
        println!("cargo:rustc-link-lib=dylib=dense_gemv_cabi");
    }
    // SO-4 (IG_DENSE_LT=1): link the CUDA toolkit's cuBLASLt for the dense fp8
    // C ABI. The search path is derived from the nvcc this build resolved (so a
    // host whose toolkit lives at /usr/local/cuda-13.0 instead of /usr/local/cuda
    // links the same libraries nvcc compiles against), with the conventional
    // location kept as a fallback.
    if dense_lt {
        println!("cargo:warning=ds kernels: IG_DENSE_LT=1 linking cuBLASLt");
        if let Some(dir) = std::path::Path::new(&nvcc()).parent() {
            if let Some(root) = dir.parent() {
                println!("cargo:rustc-link-search=native={}/lib64", root.display());
            }
        }
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        println!("cargo:rustc-link-lib=dylib=cublasLt");
        println!("cargo:rustc-link-lib=dylib=cublas");
    }
    // rerun-if-changed on a directory only tracks directory entries, so a
    // content edit to a nested .cu/.inc/.cuh did NOT rerun this script (the
    // dsv4_kernels.inc selftest reseed was silently skipped). Walk the tree.
    fn emit_cuda_reruns(dir: &std::path::Path) {
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    emit_cuda_reruns(&p);
                } else {
                    println!("cargo:rerun-if-changed={}", p.display());
                }
            }
        }
    }
    emit_cuda_reruns(std::path::Path::new("cuda"));
    if let Some(dir) = fmha_kernels_dir() {
        emit_cuda_reruns(&dir.join("cubin"));
        emit_cuda_reruns(&dir.join("lib"));
    }
    // The content-addressed cache below can skip cc-rs entirely, so re-assert
    // the compiler-side env switches cc-rs would otherwise have watched. Their
    // values feed the cache key as well, so a changed CXXFLAGS can never reuse
    // an entry that was compiled with the old flags.
    for var in CUDA_COMPILER_ENV {
        println!("cargo:rerun-if-env-changed={var}");
    }
    // One fatbin for every NVIDIA generation the kernels can serve. The
    // floor is dp4a = sm_61 (Pascal / GTX 10-series); nothing newer is
    // required (no tensor cores, no async-copy, static <=48KB shared).
    //
    //   sm_61  SASS  GTX 10-series           + compute_61 PTX: JIT floor
    //   sm_75  SASS  GTX 16 / RTX 20-series    for anything unlisted
    //   sm_86  SASS  RTX 30-series             (sm_70 Volta, sm_80 A100,
    //   sm_89  SASS  RTX 40-series              Hopper, ...)
    //   compute_89 PTX: JIT for sm_90+ (Blackwell RTX 50 etc.) with the
    //   newest ISA the toolkit knows, instead of the sm_61 floor.
    //
    // IG_CUDA_ARCH overrides (e.g. "89" for a fast dev build, or
    // "89,120" once the toolkit codegens Blackwell SASS natively).
    // CUDA 13 dropped sm_61, so the default is filtered against the actual
    // nvcc toolkit while older CUDA toolkits can still retain Pascal.
    // 80 must stay in the list: the int8 mma prefill GEMM gates on
    // cc >= 8 at runtime, so every >= 8.0 device needs a fatbin entry
    // compiled with __CUDA_ARCH__ >= 800 (A100 falling back to the
    // compute_61 floor PTX would silently run the empty stub)
    let archs = arch_request().unwrap_or_else(default_archs);
    let mut build = cc::Build::new();
    // The vendored TUs below need C++17: std::is_same_v and fold expressions in
    // cuda/mmq/common.cuh, std::is_same_v in cuda/idx-topk/indexerTopK.cu. nvcc's
    // default std predates C++17 and only the fmha() blocks passed -std=c++17, so
    // ig_mmq.cu and indexerTopK.cu failed to compile on main (measured 2026-09-22
    // with CUDA 12.8: 29 and 4 errors). Keep this in sync with fmha().
    build
        .cuda(true)
        .flag("-O3")
        .flag("-std=c++17")
        .flag("--use_fast_math");
    for arg in nvcc_prefix_map() {
        build.flag(arg);
    }
    // Point PATH at that toolkit rather than calling build.compiler():
    // cc-rs resolves "nvcc" itself and rewrites host flags like -fPIC
    // into -Xcompiler form for it, and an explicit compiler path loses
    // that translation (nvcc then rejects -fPIC outright).
    let nv = nvcc();
    if nv.contains('/') {
        if let Some(dir) = std::path::Path::new(&nv).parent() {
            let old = std::env::var("PATH").unwrap_or_default();
            std::env::set_var("PATH", format!("{}:{old}", dir.display()));
        }
    }
    println!("cargo:warning=ds kernels: {} archs [{}]", nvcc(), archs.join(","));
    // Per-thread default stream: <<<>>> launches go to the calling
    // thread's stream instead of the legacy NULL stream, which makes
    // them CAPTURABLE into CUDA graphs (the legacy stream cannot begin
    // capture). ds launches all compute from one thread, so intra-
    // thread ordering is unchanged; the async copy paths already use
    // explicit streams with event ordering.
    build.flag("--default-stream=per-thread");
    // nvcc rejects host compilers newer than its toolkit supports (e.g.
    // CUDA 12.0 caps at gcc 12 while distro c++ is gcc 13). Probe a tiny
    // compile with candidate ccbins and take the first one nvcc accepts.
    //
    // The host-compiler choice is OURS, so neutralize any user CXX. A CXX
    // pointing at an absent tool (e.g. CXX=g++-12 with g++-12 not installed)
    // makes cc-rs emit "Compiler family detection failed" and a bogus -ccbin
    // that clashes with the one we pick (nvcc: "incompatible redefinition for
    // option 'compiler-bindir'"). Feed the probe result back through CXX so
    // cc-rs derives exactly one -ccbin from it, instead of building our own.
    let ccbin = pick_ccbin();
    match &ccbin {
        Some(bin) => std::env::set_var("CXX", bin),
        None => std::env::remove_var("CXX"),
    }
    let list: Vec<&str> = archs
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    for (i, a) in list.iter().enumerate() {
        let first = i == 0;
        let last = i + 1 == list.len();
        // lowest arch also embeds its PTX (universal JIT floor); highest
        // embeds its PTX too (best ISA for future GPUs); middles are SASS-only
        let code = if first || last {
            format!("arch=compute_{a},code=[sm_{a},compute_{a}]")
        } else {
            format!("arch=compute_{a},code=sm_{a}")
        };
        build.flag("-gencode").flag(&code);
    }
    // Parallel compilation has two levels; only the TU level is on by default:
    //
    // (1) TU level (on by default, Cargo.toml cc features=["parallel"]): one separate
    //     compiler process per .cpp/.cu (this TU set: 9 nvcc (including the 3 mhc files),
    //     7 g++ for fmha host, 2 nvcc for fmha dev). The tmpxft temp dirs are isolated per
    //     pid, so processes share no state; concurrency slots are coordinated with cargo -j
    //     via the jobserver (default = number of logical cores). cc's compile() blocks until
    //     every TU finishes before printing cargo directives, so link order stays
    //     deterministic. Peak concurrent nvcc = the 9 of the main TU set, RAM on the order of
    //     ~2GB/process, which is safe.
    // (2) arch level (IG_NVCC_THREADS, off by default): runs several -gencode passes in
    //     parallel inside one nvcc process; the device-link stage races on a SHARED temp file
    //     (~_dlink.reg.c) and sporadically fails with "nvlink: Could not read file ...".
    //     Whether a fresh build passes is down to luck, which is worse than a slow build;
    //     keep it off unless you explicitly accept that risk (e.g. set "5").
    // Note: never run several compile() calls concurrently with std::thread. The cargo
    // directive print order would become completion order, making the static library link
    // order (ig_kernels -> ig_fmha_host -> ig_fmha_dev -> TrtLlmGenFmhaLib -> TrtLlmGen)
    // nondeterministic, with sporadic undefined symbols.
    let threads = std::env::var("IG_NVCC_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, 64);
    if threads > 1 {
        build.flag("--threads").flag(threads.to_string());
    }
    // #177-D "declared but never referenced": device-only dead cargo kept
    // deliberately for forward-looking kernels that are not wired into the
    // runtime prefill yet. Suppress instead of deleting so future hooks
    // (FP4/ldmatrix paths) keep their reference implementations.
    build.flag("--diag-suppress=177");
    // CUDA archive reuse: the content-addressed entry is keyed on the CUDA
    // sources plus the effective switches, and deliberately not on
    // IG_EP_DEEPE_CABI, so the cabi-gated prebuild reuses the main build's
    // archives instead of recompiling ~700s of nvcc. A miss compiles exactly
    // as before and then stores the result; any cache problem is a no-op for
    // the build (see the CudaCache doc comment).
    let out_dir = std::env::var_os("OUT_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_default();
    // Check the FMHA inputs before anything compiles (fmha() resolves them again).
    fmha_kernels_root(&crate_dir);
    if trtllm_fp4 {
        trtllm_fp4_artifact(&crate_dir);
    }
    let cache = CudaCache::prepare(&crate_dir, &list, ccbin.as_deref());
    // Defence-asset hook, default off. A self-test drives the compiled build
    // script directly to prove that the debug and the release key/namespace
    // differ and, as a negative check, that a release-profile lookup rejects a
    // debug-marked archive. Production builds never
    // set IG_KERNELS_CACHE_SELFTEST, so nothing here runs for them.
    if let Ok(mode) = std::env::var("IG_KERNELS_CACHE_SELFTEST") {
        cache_selftest(cache.as_ref(), &mode);
        return;
    }
    let cached = !out_dir.as_os_str().is_empty()
        && cache
            .as_ref()
            .map(|entry| entry.materialize(&out_dir))
            .unwrap_or(false);
    match &cache {
        Some(entry) if cached => println!(
            "cargo:warning=ds kernels: CUDA cache hit {}",
            entry.dir.display()
        ),
        Some(entry) => println!(
            "cargo:warning=ds kernels: CUDA cache miss {} (compiling)",
            entry.dir.display()
        ),
        None => {
            println!("cargo:warning=ds kernels: CUDA cache disabled (sha256sum unavailable)")
        }
    }
    build
        .file("cuda/ig_kernels.cu")
        // Approved Pro BF16 gather port, isolated from quantized embedding.
        .file("cuda/pro_bf16_gather.cu")
        .file("cuda/pro_fp8_quant.cu")
        .file("cuda/pro_routing.cu")
        .file("cuda/pro_query_norm.cu")
        .file("cuda/pro_prep.cu")
        .file("cuda/pro_index_score.cu")
        .file("cuda/pro_sparse_guard.cu")
        .file("cuda/pro_decode_metadata.cu")
        // R2 D: NextN input combine (BF16 broadcast add over the mHC lanes).
        .file("cuda/pro_nextn.cu")
        // R3 (measurement only): local-only prefill expert routes.
        .file("cuda/pro_r3_probe.cu")
        // R3-2b: inverse RoPE folded into the WoA FP8 quant.
        .file("cuda/pro_r3_rope_woa.cu")
        // R3 9.25: in-place WQ_B / WoA layouts of the FlashMLA fused prefill attention.
        .file("cuda/pro_r3_mega_layout.cu")
        // Faster in-place Pro layout switches (routed gate/up, WQ_B, WoA); the old ones stay as a fallback.
        .file("cuda/pro_layout_switch.cu")
        // R3 FP4 accuracy simulation for activations (measurement only).
        .file("cuda/pro_r3_fp4_sim.cu")
        // R3 FP4 stage A: BF16 activations to packed MXFP4.
        .file("cuda/pro_r3_fp4_quant.cu")
        // K1 domain-D: upstream llama.cpp MMQ port (Q8_0 case) - separate TU
        // so the ggml shim headers (cuda/mmq/) never mix into ig_kernels.cu
        .file("cuda/ig_mmq.cu")
        // K2-1 debt v3: upstream TRT-LLM IndexerTopK port (three radix
        // tiers) + the extern "C" glue/mask-scatter/selftest TU. The
        // include path makes the vendored tree self-contained (its headers
        // resolve "tensorrt_llm/..." against cuda/idx-topk/, the upstream
        // cpp/ root convention); no other TU references that prefix.
        .file("cuda/idx-topk/indexerTopK.cu")
        .file("cuda/idx_topk_glue.cu")
        .include("cuda/idx-topk")
        // K2-2 domain B: upstream TRT-LLM compressorKernels port (paged KV
        // compress + prefill reduction, verbatim TU) + its extern "C"
        // glue/selftest TU. Same vendored-tree convention as idx-topk:
        // headers resolve "tensorrt_llm/..." against cuda/comp-kernels/.
        .file("cuda/comp-kernels/compressorKernels.cu")
        .file("cuda/comp_kernels_glue.cu")
        .include("cuda/comp-kernels")
        // K2-4 domain C: upstream FlashInfer mhc pair (pre-big-fuse +
        // post, verbatim TUs, flashinfer-ai/flashinfer main csrc/mhc/,
        // Apache-2.0) + its extern "C" glue/selftest TU. The vendored
        // TUs' #include "tvm_ffi_utils.h" resolves against their own
        // directory (the shim replacing the tvm-ffi C++ runtime
        // closure); the glue's "mhc-kernels/..." quote-include resolves
        // relative to cuda/ — no extra include path needed.
        .file("cuda/mhc-kernels/mhc_pre_big_fuse.cu")
        .file("cuda/mhc-kernels/mhc_post.cu")
        .file("cuda/mhc_glue.cu")
        // S1 W-E (D-S1-WE-FP8-ACT): device activation quantisation for the
        // DeepGEMM FP8/FP4 masked path. Always compiled so the content-
        // addressed CUDA cache key never flips with IG_FP8_GEMM; the Rust
        // FFI (`deepgemm_abi`) stays behind the ig_fp8_gemm cfg, so an
        // unset switch leaves the object unreferenced / out of the binary.
        .file("cuda/ig_fp8_act_quant.cu")
        // Cell-4 S1 (routing P1): merged topk-indices -> page-row direct
        // write kernel, always compiled (no cutlass dependency): the
        // IG_ROUTE_P1 switch is a pure runtime lane, so the default build
        // carries the symbol and stays byte-identical with the switch off.
        .file("cuda/routing_p1.cu")
        // Stage-2 P2b (norm/KV/rope fusion): the vendored vLLM 0.29.0
        // fusedDeepseekV4QNormRopeKVRopeQuantInsert port, adapted to this
        // engine's f32 lane + kvq codec (see THIRD_PARTY_NOTICES). Always
        // compiled like routing_p1.cu: IG_NORM_FUSE is a pure runtime lane,
        // so the default build carries the symbols and stays byte-identical
        // with the switch off.
        .file("cuda/fused_qknorm_rope.cu");
    // SO-4 (IG_DENSE_LT=1, default off): the cuBLASLt fp8 dense GEMM C ABI.
    // Compiled only under the build switch, so the default archive carries no
    // dense_lt symbols and links no cuBLASLt.
    if dense_lt {
        build.include("cuda").file("cuda/dense_lt_cabi.cu");
    }
    let cuda_phase_start = std::time::Instant::now();
    if cached {
        // The archives were materialized into OUT_DIR by CudaCache; print the
        // exact cc-rs directives instead of recompiling.
        emit_c_lib(&out_dir, "ig_kernels", true);
    } else {
        build.compile("ig_kernels");
    }
    // P2-M4 (IG_TRTLLM_FP4=1, default OFF): the trtllm-gen FP4 routed-MoE
    // expert path, as its own static archive. Nothing above references it and
    // it references nothing above, so with the switch unset the archive, its
    // TU and its link directive do not exist at all.
    if trtllm_fp4 {
        trtllm_fp4_lib(&crate_dir, &out_dir, &list);
    }
    fmha(&crate_dir, &list, cached.then_some(out_dir.as_path()));
    if !cached {
        if let Some(entry) = &cache {
            entry.store(&out_dir);
        }
    }
    // One greppable line per run: hit/miss plus the wall time of the whole
    // CUDA phase (nvcc/g++ compile and archive on a miss, verify and copy on a
    // hit), so a sync log shows the double-build removal without --timings.
    println!(
        "cargo:warning=ds kernels: CUDA phase {} in {:.1}s",
        if cached { "cache hit" } else { "cache miss (compiled)" },
        cuda_phase_start.elapsed().as_secs_f64()
    );
    println!("cargo:rustc-link-lib=cudart");
    // VMM cross-process device memory sharing (M8-2 multi-process barrier) uses the CUDA
    // **Driver API** (cuMemCreate / cuMemExportToShareableHandle, etc.), so link libcuda.so
    // (the driver; shipped with CUDA 13.0 under the toolchain's /usr/local/cuda/lib64). A real
    // B200 always has the driver; the sandbox ig_no_cuda branch does not link it.
    println!("cargo:rustc-link-lib=cuda");
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
}

/// One content-addressed copy of the three static libraries this build
/// script produces: libig_kernels.a, libig_fmha_host.a and libig_fmha_dev.a.
///
/// Motivation: IG_EP_DEEPE_CABI is a rerun-if-env-changed trigger, so the
/// cabi-gated prebuild reruns this whole build script even though the CUDA
/// sources and every nvcc/g++ flag are identical, and cc-rs then recompiles
/// the same ~700s of CUDA code. Keying the archives on the CUDA content plus
/// the effective switches lets the second run materialize them instead.
///
/// The key deliberately excludes IG_EP_DEEPE_CABI and DEEPEP_A1_OUT: they
/// only change the Rust cfg and the link directives printed below, never the
/// objects. Everything that does change the objects is part of the key: the
/// recursive CUDA tree content, the resolved arch list, the nvcc and host
/// compiler identities, the compiler env switches, the cc-rs version and this
/// build script's own bytes.
///
/// Fail-safe: an unreadable cache, a missing or corrupt entry, a failed copy
/// or a failed hash all fall back to the original cc-rs compile path. A hit
/// only ever copies what that path produced and never changes a flag.
struct CudaCache {
    dir: PathBuf,
    /// The content-addressed key, kept for the self-test hook below.
    key: String,
    /// The per-profile directory name under cuda-build-cache.
    namespace: String,
    /// True when this build script runs for a debug (unoptimised) profile.
    is_debug: bool,
}

/// The three archives cc-rs writes into OUT_DIR for this crate.
const CUDA_LIBS: [&str; 3] = [
    "libig_kernels.a",
    "libig_fmha_host.a",
    "libig_fmha_dev.a",
];

/// Bump when the cache layout or the key inputs change.
///
/// v2: the key now covers the cargo
/// profile (OPT_LEVEL / DEBUG / PROFILE) and entries live in a per-profile
/// namespace, so a debug build can never publish an archive that a release
/// build materialises.
/// v3 keys the sources in the current build directory and includes nvcc's
/// environment-injected flags.
const CUDA_CACHE_SCHEMA: &str = "dsv4-cuda-ccache-v3";

const CUDA_COMPILER_ENV: &[&str] = &[
    "CC",
    "CFLAGS",
    "CXX",
    "CXXFLAGS",
    "CUDAFLAGS",
    "CUDA_PATH",
    "AR",
    "ARFLAGS",
    "NVCC",
    "NVCC_CCBIN",
    "NVCC_PREPEND_FLAGS",
    "NVCC_APPEND_FLAGS",
    "CRATE_CC_NO_DEFAULTS",
    "IG_NVCC",
    "IG_NVCC_THREADS",
];

/// The cargo profile inputs that change the CUDA objects. Cargo exports
/// OPT_LEVEL, DEBUG and PROFILE to every build script; a debug (no --release)
/// build compiles the same sources unoptimised and embeds `<target>/debug`
/// paths into the cubin identifiers. Hashing all of them into the key is what
/// stops the cross-profile collision that poisoned the A2.4 default arm.
fn cargo_profile_inputs() -> String {
    let opt = std::env::var("OPT_LEVEL").unwrap_or_else(|_| "unset".to_string());
    let debug = std::env::var("DEBUG").unwrap_or_else(|_| "unset".to_string());
    let profile = std::env::var("PROFILE").unwrap_or_else(|_| "unset".to_string());
    let assertions =
        std::env::var("CARGO_CFG_DEBUG_ASSERTIONS").unwrap_or_else(|_| "unset".to_string());
    format!("opt_level={opt}\ndebug={debug}\nprofile={profile}\ndebug_assertions={assertions}")
}

/// True when this build script runs for a debug (unoptimised) profile. The
/// archive guard must not reject a debug archive for a debug build: that is
/// its own namespace's legitimate content.
fn debug_profile() -> bool {
    std::env::var("DEBUG").map(|value| value == "true").unwrap_or(false)
        || std::env::var("PROFILE")
            .map(|value| value == "debug")
            .unwrap_or(false)
        || std::env::var("OPT_LEVEL")
            .map(|value| value == "0")
            .unwrap_or(false)
}

/// The per-profile directory under cuda-build-cache. The namespace is derived
/// from PROFILE and sanitised to one path component, so a profile name can
/// never escape the cache root; an unknown name falls back to "unknown".
fn profile_namespace() -> String {
    let profile = std::env::var("PROFILE").unwrap_or_else(|_| "unknown".to_string());
    let safe: String = profile
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if safe.is_empty() {
        "unknown".to_string()
    } else {
        safe
    }
}

/// Byte pattern of an archive produced by a debug-profile build script: the
/// cubin identifier records the producing OUT_DIR, which is
/// `<target>/debug/build/ig-kernels-*` for a debug build. The pattern is
/// target-dir agnostic (CARGO_TARGET_DIR may point outside the repository).
const DEBUG_ARCHIVE_MARKER: &[u8] = b"/debug/build/ig-kernels-";

/// True when one archive carries the debug-profile build identifier.
fn has_debug_marker(path: &Path) -> bool {
    match std::fs::read(path) {
        Ok(data) => data
            .windows(DEBUG_ARCHIVE_MARKER.len())
            .any(|window| window == DEBUG_ARCHIVE_MARKER),
        Err(_) => false,
    }
}

impl CudaCache {
    /// Locate the entry for this configuration. None disables caching (for
    /// example when sha256sum is unavailable); it never fails the build.
    ///
    /// Layout: cuda-build-cache/<profile>/<key>. The profile namespace is the
    /// second, independent defence against the v1 cross-profile collision; the
    /// key itself already covers the same inputs.
    fn prepare(crate_dir: &Path, list: &[&str], ccbin: Option<&str>) -> Option<CudaCache> {
        let key = cache_key(crate_dir, list, ccbin)?;
        let namespace = profile_namespace();
        let dir = cargo_target_dir(crate_dir)
            .join("cuda-build-cache")
            .join(&namespace)
            .join(&key);
        Some(CudaCache {
            dir,
            key,
            namespace,
            is_debug: debug_profile(),
        })
    }

    /// True when the entry is complete, every archive still hashes to the
    /// value recorded when it was stored, and all of them were copied into
    /// out_dir. Anything unexpected means rebuild, so a damaged cache can
    /// never feed the linker.
    fn materialize(&self, out_dir: &Path) -> bool {
        let Ok(manifest) = std::fs::read_to_string(self.dir.join("manifest.sha256")) else {
            return false;
        };
        let mut recorded = Vec::new();
        for line in manifest.lines() {
            let mut fields = line.split_whitespace();
            let (Some(hash), Some(name)) = (fields.next(), fields.next()) else {
                return false;
            };
            recorded.push((hash.to_string(), name.to_string()));
        }
        if recorded.len() != CUDA_LIBS.len() {
            return false;
        }
        for name in CUDA_LIBS {
            let Some((expected, _)) = recorded.iter().find(|(_, recorded)| recorded == name) else {
                return false;
            };
            match sha256_file(&self.dir.join(name)) {
                Some(actual) if &actual == expected => {}
                _ => return false,
            }
        }
        // Defence in depth for the v1-style collision: a release-profile entry
        // must never serve an archive a debug build produced. The manifest can
        // be perfectly intact in that case, so the archives themselves are
        // checked for the debug build identifier. Fail loud, then miss: the
        // caller recompiles under the right profile instead of silently using
        // a debug archive.
        if !self.is_debug {
            for name in CUDA_LIBS {
                if has_debug_marker(&self.dir.join(name)) {
                    println!(
                        "cargo:warning=ds kernels: CUDA cache entry {} REJECTED: {} carries a debug-profile build identifier ({}); recompiling for this profile",
                        self.dir.display(),
                        name,
                        String::from_utf8_lossy(DEBUG_ARCHIVE_MARKER)
                    );
                    return false;
                }
            }
        }
        for name in CUDA_LIBS {
            if std::fs::copy(self.dir.join(name), out_dir.join(name)).is_err() {
                return false;
            }
        }
        true
    }

    /// Persist freshly compiled archives. Best effort: any failure leaves the
    /// build result untouched and only means the next run recompiles.
    fn store(&self, out_dir: &Path) {
        let Some(parent) = self.dir.parent() else {
            return;
        };
        if std::fs::create_dir_all(parent).is_err() {
            return;
        }
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = parent.join(format!(".tmp-{}-{nanos}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        if std::fs::create_dir_all(&tmp).is_err() {
            return;
        }
        let mut manifest = String::new();
        for name in CUDA_LIBS {
            let src = out_dir.join(name);
            let Some(hash) = sha256_file(&src) else {
                let _ = std::fs::remove_dir_all(&tmp);
                return;
            };
            if std::fs::copy(&src, tmp.join(name)).is_err() {
                let _ = std::fs::remove_dir_all(&tmp);
                return;
            }
            manifest.push_str(&format!("{hash}  {name}\n"));
        }
        if std::fs::write(tmp.join("manifest.sha256"), manifest).is_err() {
            let _ = std::fs::remove_dir_all(&tmp);
            return;
        }
        // Publish. cargo serialises builds within one target dir, so this run
        // is the only writer: drop a stale entry first, then rename the fresh
        // directory into place. The drop is what lets a cache entry that
        // materialize rejected (a file no longer matches the manifest, e.g.
        // disk corruption) be replaced instead of forcing a recompile on every
        // subsequent build.
        if self.dir.is_dir() {
            let _ = std::fs::remove_dir_all(&self.dir);
        } else if self.dir.exists() {
            let _ = std::fs::remove_file(&self.dir);
        }
        if std::fs::rename(&tmp, &self.dir).is_err() {
            let _ = std::fs::remove_dir_all(&tmp);
        }
    }
}

/// Self-test hook for scripts/dsv4/cuda-cache-profile-selftest.sh. Modes:
/// "key" reports the resolved profile/namespace/key; "guard" runs the entry
/// lookup including the debug-marker guard and reports hit/miss. The report is
/// written to IG_KERNELS_CACHE_SELFTEST_OUT and echoed on stdout. This is a
/// build-script-only code path with no effect on any production build.
fn cache_selftest(cache: Option<&CudaCache>, mode: &str) {
    let mut report = String::new();
    match mode {
        "key" => match cache {
            Some(entry) => report.push_str(&format!(
                "mode=key\nprofile={}\nopt_level={}\ndebug={}\nnamespace={}\nkey={}\nentry={}\n",
                std::env::var("PROFILE").unwrap_or_default(),
                std::env::var("OPT_LEVEL").unwrap_or_default(),
                std::env::var("DEBUG").unwrap_or_default(),
                entry.namespace,
                entry.key,
                entry.dir.display()
            )),
            None => report.push_str("mode=key\nkey=disabled\n"),
        },
        "guard" => match cache {
            Some(entry) => {
                let out = std::env::var_os("IG_KERNELS_CACHE_SELFTEST_OUT_DIR")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| entry.dir.join("selftest-materialized"));
                let _ = std::fs::create_dir_all(&out);
                let hit = entry.materialize(&out);
                report.push_str(&format!(
                    "mode=guard\nguard={}\nentry={}\n",
                    if hit { "hit" } else { "miss" },
                    entry.dir.display()
                ));
            }
            None => report.push_str("mode=guard\nguard=miss\nreason=cache-disabled\n"),
        },
        other => report.push_str(&format!("mode={other}\nerror=unknown-mode\n")),
    }
    if let Some(path) = std::env::var_os("IG_KERNELS_CACHE_SELFTEST_OUT") {
        let _ = std::fs::write(path, &report);
    }
    print!("{report}");
}

/// The cargo target directory, derived from OUT_DIR
/// (<target>/<profile>/build/<pkg>/out). Falls back to CARGO_TARGET_DIR, then
/// to this workspace's own target (the directory holding Cargo.lock, one level
/// up) when OUT_DIR has an unexpected shape.
fn cargo_target_dir(crate_dir: &Path) -> PathBuf {
    if let Some(out) = std::env::var_os("OUT_DIR") {
        if let Some(target) = Path::new(&out).ancestors().nth(4) {
            if target != Path::new("/") {
                return target.to_path_buf();
            }
        }
    }
    if let Some(target) = std::env::var_os("CARGO_TARGET_DIR") {
        return PathBuf::from(target);
    }
    crate_dir.join("../target")
}

/// Hash everything that can change the three archives into one hex digest.
fn cache_key(crate_dir: &Path, list: &[&str], ccbin: Option<&str>) -> Option<String> {
    // Cargo may reuse this executable across checkouts sharing a target dir.
    // cc-rs resolves cuda/... under the current CWD, so the key must use that
    // same tree. A compile-time CARGO_MANIFEST_DIR could name a prior checkout.
    let cuda = crate_dir.join("cuda");
    // (path relative to cuda/, file). With IG_PRO_FMHA_KERNELS_DIR set, its cubin/ and
    // lib/ stand in for cuda/fmha-kernels/{cubin,lib} under the same relative names, so
    // the key depends on the contents only, not on where they were unpacked.
    let mut files: Vec<(PathBuf, PathBuf)> = Vec::new();
    let external = fmha_kernels_dir().map(|dir| crate_dir.join(dir));
    for path in collect_files(&cuda)? {
        let rel = path.strip_prefix(&cuda).unwrap_or(&path).to_path_buf();
        if external.is_some() && (rel.starts_with("fmha-kernels/cubin") || rel.starts_with("fmha-kernels/lib")) {
            continue;
        }
        files.push((rel, path));
    }
    if let Some(dir) = &external {
        for sub in ["cubin", "lib"] {
            for path in collect_files(&dir.join(sub))? {
                let rel = Path::new("fmha-kernels").join(path.strip_prefix(dir).unwrap_or(&path));
                files.push((rel, path));
            }
        }
    }
    files.sort();
    let nvcc_path = resolve_nvcc_path().unwrap_or_else(|| PathBuf::from(nvcc()));
    let mut blob = Vec::new();
    blob.extend_from_slice(CUDA_CACHE_SCHEMA.as_bytes());
    blob.push(0);
    blob.extend_from_slice(cargo_profile_inputs().as_bytes());
    blob.push(0);
    blob.extend_from_slice(list.join(",").as_bytes());
    blob.push(0);
    blob.extend_from_slice(std::env::consts::ARCH.as_bytes());
    blob.push(0);
    blob.extend_from_slice(nvcc_path.to_string_lossy().as_bytes());
    blob.push(0);
    blob.extend_from_slice(ccbin.unwrap_or("<default>").as_bytes());
    blob.push(0);
    blob.extend_from_slice(cc_version_hint(crate_dir).as_bytes());
    blob.push(0);
    blob.extend_from_slice(include_bytes!("build.rs"));
    blob.push(0);
    // The effective switches (feature or variable): dense_lt changes which TU the archive
    // contains, the prefix map the paths the objects carry; the arch list is `list` above.
    blob.extend_from_slice(format!("dense_lt={}", switch("DENSE_LT", "IG_DENSE_LT", true)).as_bytes());
    blob.push(0);
    blob.extend_from_slice(nvcc_prefix_map().join("\x1f").as_bytes());
    blob.push(0);
    for &var in CUDA_COMPILER_ENV.iter() {
        blob.extend_from_slice(var.as_bytes());
        blob.push(b'=');
        if let Ok(value) = std::env::var(var) {
            blob.extend_from_slice(value.as_bytes());
        }
        blob.push(0);
    }
    if let Ok(output) = std::process::Command::new(&nvcc_path).arg("--version").output() {
        blob.extend_from_slice(&output.stdout);
    }
    blob.push(0);
    if let Some(bin) = ccbin {
        if let Ok(output) = std::process::Command::new(bin).arg("--version").output() {
            blob.extend_from_slice(&output.stdout);
        }
    }
    blob.push(0);
    for (rel, path) in &files {
        blob.extend_from_slice(rel.to_string_lossy().as_bytes());
        blob.push(0);
        let data = std::fs::read(path).ok()?;
        blob.extend_from_slice(&(data.len() as u64).to_le_bytes());
        blob.extend_from_slice(&data);
    }
    sha256_blob(&blob)
}

/// Every regular file under dir, in a deterministic order.
fn collect_files(dir: &Path) -> Option<Vec<PathBuf>> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> Option<()> {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
            .ok()?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                walk(&path, out)?;
            } else if path.is_file() {
                out.push(path);
            }
        }
        Some(())
    }
    let mut out = Vec::new();
    walk(dir, &mut out)?;
    Some(out)
}

/// Hex SHA-256 of a byte stream, via sha256sum. None disables caching.
fn sha256_blob(blob: &[u8]) -> Option<String> {
    use std::io::Write as _;
    let mut child = std::process::Command::new("sha256sum")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .ok()?;
    let mut stdin = match child.stdin.take() {
        Some(stdin) => stdin,
        None => {
            let _ = child.kill();
            return None;
        }
    };
    if stdin.write_all(blob).is_err() {
        let _ = child.kill();
        return None;
    }
    drop(stdin);
    let output = child.wait_with_output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .next()
        .map(str::to_string)
}

/// Hex SHA-256 of one file, via sha256sum.
fn sha256_file(path: &Path) -> Option<String> {
    let output = std::process::Command::new("sha256sum")
        .arg(path)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .next()
        .map(str::to_string)
}

/// Best-effort cc-rs version from the workspace lockfile, so a cc-rs upgrade
/// invalidates entries even when this script's bytes did not change.
fn cc_version_hint(crate_dir: &Path) -> String {
    let lock = crate_dir.join("../Cargo.lock");
    let Ok(text) = std::fs::read_to_string(lock) else {
        return "cc-unknown".to_string();
    };
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        if line.trim() == "name = \"cc\"" {
            if let Some(version) = lines.next() {
                return version.trim().to_string();
            }
        }
    }
    "cc-unknown".to_string()
}

/// The nvcc this build script will invoke, resolved the way cc-rs does.
fn resolve_nvcc_path() -> Option<PathBuf> {
    let configured = nvcc();
    if configured.contains('/') {
        return Some(PathBuf::from(configured));
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join("nvcc");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let fallback = Path::new("/usr/local/cuda/bin/nvcc");
    fallback.is_file().then(|| fallback.to_path_buf())
}

/// cc-rs search path for the nvcc static runtime, or None when the toolkit
/// layout is not the standard one.
fn cuda_cudart_dir() -> Option<PathBuf> {
    let nvcc_path = resolve_nvcc_path()?;
    let mut dir = nvcc_path.parent()?.to_path_buf();
    dir.push("..");
    dir.push("targets");
    dir.push(format!("{}-linux", std::env::consts::ARCH));
    dir.push("lib");
    dir.is_dir().then_some(dir)
}

/// The directives cc-rs prints for one static archive and its cpp/cudart
/// tail. cuda(true) also implies cpp support, so the cpp stdlib is always
/// linked; with_cudart mirrors the cuda(true) cudart default of static.
fn emit_c_lib(out_dir: &Path, name: &str, with_cudart: bool) {
    println!("cargo:rustc-link-lib=static={name}");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=stdc++");
    if with_cudart {
        if let Some(dir) = cuda_cudart_dir() {
            println!("cargo:rustc-link-search=native={}", dir.display());
        }
        println!("cargo:rustc-link-lib=cudart_static");
    }
}
/// Whether nvcc is unavailable (not on PATH and not under /usr/local/cuda either).
fn nvcc_missing() -> bool {
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            if dir.join("nvcc").is_file() {
                return false;
            }
        }
    }
    !std::path::Path::new("/usr/local/cuda/bin/nvcc").exists()
}

/// P2-M4 (IG_TRTLLM_FP4=1, default OFF): the trtllm-gen FP4 routed-MoE expert
/// path, built as its own static archive.
///
/// Three things are load-bearing here:
///
/// 1. The vendored export headers are reached through a SYMLINK SHIM created in
///    OUT_DIR, not through the vendor path directly. The 15 MB
///    `flashinferMetaInfo.h` includes its siblings with the flashinfer layout
///    (`<flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export/*.h>`), while the
///    export directory itself is reached with a quoted include; those headers
///    carry `#pragma once` only, so the whole closure must resolve through ONE
///    path form or every option struct is defined twice. The prototype builds
///    the same shim in its own BUILD dir (proto/p2-m2-build.sh).
/// 2. `-DDG_TRTLLM_FP4_CUBIN_DIR_BUILD=...` is a FALLBACK cubin root only. The
///    library resolves the vendored cubins from the running binary's worktree
///    layout first (or `DG_TRTLLM_FP4_CUBIN_DIR`), so a checkout that moved
///    after the build still works; the compile-time path is the last resort.
/// 3. `--use_fast_math` is deliberately NOT passed. The activation quantiser
///    divides by a power-of-two scale and its E4M3 bytes were proven bitwise
///    against the CPU twin over all 2^32 f32 (`P2M3_SELFTEST`), so an
///    approximate divide would silently invalidate that proof. The rest of the
///    crate compiles with fast math; this archive must not.
/// The vendored trtllm-gen export headers the IG_TRTLLM_FP4 path compiles
/// against. They sit with the flashinfer cubins, which the public tree does not
/// ship (the path is experimental and off in the official build), so a missing
/// tree stops here with that reason instead of a bare "No such file" from nvcc.
fn trtllm_fp4_artifact(manifest: &Path) -> std::path::PathBuf {
    let cubins = manifest.join("vendor/flashinfer/0.6.16.post3/100a/cubins");
    let artifact = cubins
        .join("5988e15c0e6d006c6a64c0f6c6748b4d3150c1af/batched_gemm-3d40263-3e19f0a/include");
    if !artifact
        .join("trtllmGen_bmm_export/BatchedGemmInterface.h")
        .is_file()
    {
        panic!(
            "ds kernels: IG_TRTLLM_FP4=1 is experimental, needs the vendor flashinfer cubins \
             that the public tree does not ship ({} is missing); unset IG_TRTLLM_FP4",
            artifact.display()
        );
    }
    artifact
}

fn trtllm_fp4_lib(manifest: &Path, out_dir: &Path, list: &[&str]) {
    let artifact = trtllm_fp4_artifact(manifest);
    let shim = out_dir.join("trtllm_fp4_include");
    let gemm = shim.join("flashinfer/trtllm/batched_gemm");
    std::fs::create_dir_all(&gemm).expect("ds kernels: create the trtllm-gen include shim");
    for (target, at) in [
        (
            artifact.join("trtllmGen_bmm_export"),
            gemm.join("trtllmGen_bmm_export"),
        ),
        (
            artifact.join("flashinferMetaInfo.h"),
            gemm.join("flashinferMetaInfo.h"),
        ),
    ] {
        let _ = std::fs::remove_file(&at);
        std::os::unix::fs::symlink(&target, &at).unwrap_or_else(|e| {
            panic!(
                "ds kernels: symlink {} -> {} failed: {e}",
                at.display(),
                target.display()
            )
        });
    }
    let cubins = manifest.join("vendor/flashinfer/0.6.16.post3/100a/cubins");
    let mut b = cc::Build::new();
    b.cuda(true)
        .flag("-O3")
        .flag("-std=c++17")
        .flag("--default-stream=per-thread")
        .flag("--diag-suppress=177")
        .include(&shim)
        .include(&gemm)
        .define(
            "DG_TRTLLM_FP4_CUBIN_DIR_BUILD",
            Some(format!("\"{}\"", cubins.display()).as_str()),
        )
        .file("cuda/dg_trtllm_fp4.cu")
        .file("cuda/dg_trtllm_fp4_dev.cu");
    for arg in nvcc_prefix_map() {
        b.flag(arg);
    }
    for (i, a) in list.iter().enumerate() {
        let first = i == 0;
        let last = i + 1 == list.len();
        let code = if first || last {
            format!("arch=compute_{a},code=[sm_{a},compute_{a}]")
        } else {
            format!("arch=compute_{a},code=sm_{a}")
        };
        b.flag("-gencode").flag(&code);
    }
    b.compile("dg_trtllm_fp4");
    println!("cargo:rustc-link-lib=static=dg_trtllm_fp4");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!(
        "cargo:warning=ds kernels: IG_TRTLLM_FP4=1 built libdg_trtllm_fp4.a (trtllm-gen fp4 expert path)"
    );
}

/// K2-3 domain A: upstream TRT-LLM fmhaRunner + payload of 87 SM100 FMHA cubins.
///
/// Mirrors upstream CMake (the trtllm_gen_fmha OBJECT library in
/// trtllmGenKernels/fmha/CMakeLists.txt): macros TLLM_GEN_EXPORT_INTERFACE +
/// TLLM_FMHA_TRTLLM_COMPAT, linking the prebuilt libTrtLlmGenFmhaLib.a
/// (FmhaAutoTuner/Reduction implementations) and libTrtLlmGen.a (the closure of
/// FmhaLib's undefined symbols, such as GenLog). TRTLLM_FMHA_BUILD_DIR is
/// deliberately left undefined: cubins load from the embedded symbols in
/// cubinAggregator.cpp instead of upstream's "read back files from the build
/// directory" fallback (the fmhaKernels.h #ifdef branch is excluded entirely).
/// TLLM_ENABLE_CUDA enables the real implementation in KernelParams.h
/// (cuTensorMapEncodeTiled descriptor construction); the default #else is a
/// placeholder with a mismatched signature (44 params vs 43 in the real call;
/// syntax pre-checking reports no matching function).
///
/// Why two libraries: cc-rs cuda(true) passes flag() verbatim to nvcc, so host
/// assembler options (the .incbin search path -Wa,-I... for cubinAggregator.cpp)
/// would have to be forwarded via -Xcompiler to reach g++, whereas the pure host
/// TUs (fmhaRunner.cpp/cudaDriverWrapper.cpp/envUtils.cpp) are compiled with g++
/// anyway (upstream CMake builds .cpp with the CXX compiler). Passing -Wa,-I
/// straight to g++ needs no translation.
///
/// Link order (static libraries resolve left to right): ig_kernels ->
/// ig_fmha_host (glue/runner reference dev and .a symbols) -> ig_fmha_dev ->
/// TrtLlmGenFmhaLib -> TrtLlmGen. The device path of fmhaReduction.cu has a
/// __CUDA_ARCH__ >= 900 guard, so older archs compile and degrade safely.
fn fmha(crate_dir: &Path, list: &[&str], cached: Option<&Path>) {
    let fmha_root = FMHA_TREE;
    // cubin/ and lib/: IG_PRO_FMHA_KERNELS_DIR (the release asset) or the in-tree copy.
    let kernels = fmha_kernels_root(crate_dir);
    if let Some(out_dir) = cached {
        // The archives were materialized into OUT_DIR by CudaCache; print the
        // cc-rs directive set for the host and device libraries.
        emit_c_lib(out_dir, "ig_fmha_host", false);
        emit_c_lib(out_dir, "ig_fmha_dev", true);
        fmha_tail(crate_dir, &kernels);
        return;
    }
    // host TUs (g++): runner + driver wrapper + env implementation + cubin payload aggregation
    let mut host = cc::Build::new();
    host.cpp(true)
        .flag("-std=c++17")
        .flag("-O2")
        .flag("-fPIC")
        .define("TLLM_GEN_EXPORT_INTERFACE", None)
        .define("TLLM_FMHA_TRTLLM_COMPAT", None)
        .define("TLLM_ENABLE_CUDA", None)
        .include(fmha_root) // "fmhaRunner.h"/"cubin/kernelMetaInfo.h"/"tensorrt_llm/..."
        .include(format!("{fmha_root}/trtllmGen_fmha_export")) // <trtllm/dev|gen/...>
        .include(format!("{fmha_root}/third_party")) // <nlohmann/...> <cutlass/...> <cute/...>
        .include("/usr/local/cuda/include") // g++ needs the CUDA headers for .cpp
        .file(format!("{fmha_root}/fmhaRunner.cpp"))
        // K2-3 glue: extern "C" surface (DsFmhaParams -> TllmGenFmhaRunnerParams)
        // + dense-decode selftest. Host-only TU (runner + cudaMalloc/bf16 host
        // APIs), so it compiles with the g++ host set like fmhaRunner.cpp.
        .file(format!("{fmha_root}/fmha_glue.cpp"))
        .file(format!("{fmha_root}/tensorrt_llm/common/cudaDriverWrapper.cpp"))
        .file(format!("{fmha_root}/tensorrt_llm/common/envUtils.cpp"))
        .file(format!("{fmha_root}/tensorrt_llm/common/stringUtils.cpp"))
        .file(format!("{fmha_root}/tensorrt_llm/common/tllmException.cpp"))
        .file(kernels.join("cubin/cubinAggregator.cpp"))
        // .incbin search path (relative to the crate root, i.e. the build script's cwd,
        // for the in-tree copy)
        .flag(format!("-Wa,-I{}", kernels.join("cubin/cubins").display()));
    let external = kernels != Path::new(FMHA_TREE);
    if external {
        // "cubin/kernelMetaInfo.h" from the asset when cubin/ is not in the tree.
        host.include(&kernels);
        // Any path the host objects record reads as the in-tree one, wherever the
        // asset was unpacked (the release binary must not carry the build host's paths).
        host.flag(format!("-ffile-prefix-map={}={FMHA_TREE}", kernels.display()));
    }
    host.compile("ig_fmha_host");
    // device TUs (nvcc): reduction + custom-mask __global__ kernels
    let mut dev = cc::Build::new();
    dev.cuda(true)
        .flag("-O3")
        .flag("-std=c++17")
        .flag("--use_fast_math")
        .flag("--default-stream=per-thread")
        .flag("--diag-suppress=177")
        .define("TLLM_GEN_EXPORT_INTERFACE", None)
        .define("TLLM_FMHA_TRTLLM_COMPAT", None)
        .define("TLLM_ENABLE_CUDA", None)
        .include(fmha_root)
        .include(format!("{fmha_root}/trtllmGen_fmha_export"))
        .include(format!("{fmha_root}/third_party"))
        .file(format!("{fmha_root}/fmhaReduction.cu"))
        .file(format!("{fmha_root}/prepareCustomMask.cu"));
    if external {
        dev.include(&kernels); // fmhaReduction.h includes "cubin/kernelMetaInfo.h"
    }
    for arg in nvcc_prefix_map() {
        dev.flag(arg);
    }
    for (i, a) in list.iter().enumerate() {
        let first = i == 0;
        let last = i + 1 == list.len();
        let code = if first || last {
            format!("arch=compute_{a},code=[sm_{a},compute_{a}]")
        } else {
            format!("arch=compute_{a},code=sm_{a}")
        };
        dev.flag("-gencode").flag(&code);
    }
    dev.compile("ig_fmha_dev");
    fmha_tail(crate_dir, &kernels);
}

/// The tail directives for the two prebuilt TRT-LLM archives. Shared by the
/// compiling and the cached branch of `fmha` and emitted last so the static
/// archives resolve in
/// `ig_kernels -> ig_fmha_host -> ig_fmha_dev -> TrtLlmGenFmhaLib -> TrtLlmGen`
/// order.
///
/// The search path must be absolute: rustc resolves a relative `-L` against
/// its own CWD (the workspace root, models/dsv4/b200x8, when cargo invokes it), not
/// this build script's CWD (the package root, ig-kernels). A relative
/// "cuda/fmha-kernels/lib" therefore resolves under models/dsv4/b200x8/cuda/... which
/// does not exist, and rustc reports "could not find native static library
/// TrtLlmGenFmhaLib" (the k2v3 three-round incident). The compile-time flags
/// (.include()/-Wa,-I) do run from the build script CWD and are unaffected.
fn fmha_tail(crate_dir: &Path, kernels: &Path) {
    let lib = crate_dir.join(kernels).join("lib");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=TrtLlmGenFmhaLib");
    println!("cargo:rustc-link-lib=static=TrtLlmGen");
    // ABI shim for hosts whose libstdc++ predates GCC 11. Compiled AFTER the two
    // prebuilt archives are announced so the static-archive pass sees their
    // undefined symbols before it reaches the shim (single-pass resolution).
    // Motivating host: Ubuntu 20.04 / GCC 9.4 (GLIBCXX_3.4.28).
    if host_lacks_shim_symbols() {
        println!("cargo:warning=fmha abi shim: host libstdc++ lacks to_chars(float)/__throw_bad_array_new_length; compiling cuda/fmha_abi_shim.cpp");
        println!("cargo:rustc-cfg=fmha_abi_shim");
        cc::Build::new()
            .cpp(true)
            .flag("-std=c++17")
            .flag("-fPIC")
            .flag("-O2")
            .file("cuda/fmha_abi_shim.cpp")
            .compile("ig_fmha_abi_shim");
    }
}

/// True when the host libstdc++ misses the two symbols the prebuilt
/// libTrtLlmGen*.a objects import (`std::to_chars(char*,char*,float)` and
/// `std::__throw_bad_array_new_length`, both libstdc++ from GCC 11 on). Asked
/// of the C++ driver actually used for linking, so a host with several
/// toolchains is judged on the one in play. When the probe cannot answer, the
/// shim is skipped and the real libstdc++ is used.
fn host_lacks_shim_symbols() -> bool {
    let cxx = std::env::var("CXX").unwrap_or_else(|_| "g++".into());
    let lib = std::process::Command::new(&cxx)
        .arg("-print-file-name=libstdc++.so.6")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty() && std::path::Path::new(s).is_file())
        .unwrap_or_else(|| "/usr/lib/x86_64-linux-gnu/libstdc++.so.6".into());
    let output = match std::process::Command::new("nm")
        .args(["-D", "--defined-only", &lib])
        .output()
    {
        Ok(output) if output.status.success() => output,
        _ => return false,
    };
    let text = String::from_utf8_lossy(&output.stdout);
    // `nm -D` prints versioned dynamic symbols as `name@@GLIBCXX_x.y.z`, so an
    // exact-equality test reports "missing" on every host that HAS the symbols.
    // Observed on a build host (GCC 13.3, 2026-09-23): the shim was compiled there even
    // though libstdc++ exports both. Accept an optional `@version` suffix.
    let has = |sym: &str| {
        text.lines().any(|l| {
            l.split_whitespace().last().is_some_and(|name| {
                name == sym
                    || name
                        .strip_prefix(sym)
                        .is_some_and(|rest| rest.starts_with('@'))
            })
        })
    };
    !(has("_ZSt8to_charsPcS_f") && has("_ZSt28__throw_bad_array_new_lengthv"))
}

fn default_archs() -> Vec<String> {
    // 120a (not plain 120): Blackwell's FP4 tensor ops are
    // architecture-SPECIFIC features. mma.kind::f8f6f4 with e2m1
    // operands is rejected on .target sm_120 ("not supported") and
    // accepted on sm_120a. Without an entry here a 5060 Ti JITs the
    // compute_89 PTX floor instead of running native Blackwell SASS
    // (measured neutral for the current kernels, but it is the
    // precondition for any FP4 path).
    // 100a (not plain 100): datacenter Blackwell (B200/GB200), same
    // arch-specific rule as 120a. The plain-sm_100 JIT hazard is
    // observed NUMERICALLY (mma/moe/gqa-mma from the compute_89 floor
    // fail selftests on B200 while native SASS passes - every engine
    // matmul with n_tok>=16 plus grouped MoE ride those kernels), and
    // sm_100a SASS is equally native for B200: the 'a' suffix only
    // widens the allowed instruction set. It is now also load-bearing
    // for the BUILD itself: the vendored TRT-LLM compressorKernels
    // postProcess MXFP4 path emits `cvt.rn.satfinite.e2m1x2.f32`
    // (guarded __CUDA_ARCH__ >= 1000), which ptxas rejects on .target
    // sm_100 ("Instruction 'cvt with .e2m1x2' not supported") and
    // accepts on sm_100a (k2v2 first run 20260909-210624 build-fail).
    // 'a' cubins are exact-arch only: a future sm_10x (e.g. B300)
    // needs its own entry here instead of riding sm_100 minor-compat.
    let requested = ["61", "75", "80", "86", "89", "100a", "120a"];
    let output = std::process::Command::new(nvcc())
        .arg("--list-gpu-arch")
        .output();
    let supported = match output {
        Ok(output) if output.status.success() => String::from_utf8_lossy(&output.stdout)
            .lines()
            .filter_map(|line| line.trim().strip_prefix("compute_"))
            .map(str::to_owned)
            .collect::<std::collections::HashSet<_>>(),
        _ => return requested.iter().map(|arch| (*arch).into()).collect(),
    };

    // --list-gpu-arch reports only compute_120, never compute_120a, so
    // match on the numeric stem and keep the suffix.
    let filtered = requested
        .iter()
        .filter(|arch| supported.contains(arch.trim_end_matches(|c: char| !c.is_ascii_digit())))
        .map(|arch| (*arch).into())
        .collect::<Vec<String>>();
    if filtered.is_empty() {
        requested.iter().map(|arch| (*arch).into()).collect()
    } else {
        filtered
    }
}

/// The nvcc to build with. PATH may hold an older toolkit than the one
/// /usr/local/cuda points at (substrate: /usr/bin/nvcc is 12.0 while
/// /usr/local/cuda is 13.0), and picking the wrong one silently drops
/// every arch the older toolkit cannot name - which is how Blackwell
/// FP4 went missing from the fatbin while the build still succeeded.
/// build.rs already links /usr/local/cuda/lib64, so prefer its nvcc.
fn nvcc() -> String {
    if let Ok(env) = std::env::var("IG_NVCC") {
        return env;
    }
    let cuda = "/usr/local/cuda/bin/nvcc";
    if std::path::Path::new(cuda).exists() {
        return cuda.into();
    }
    "nvcc".into()
}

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
