// Stamp the build with the git sha so --version identifies exactly which
// commit a bug report is against (issue #21: reports arrive with a pasted
// commit hash or nothing at all). Absent git or a tarball build degrades
// to "unknown" rather than failing the build.
use std::process::Command;

/// This crate's directory, read when the script runs, not compiled in with env!: in a target
/// directory shared by two checkouts, cargo can reuse a build script binary compiled in the
/// other checkout (the fingerprint holds paths relative to the workspace and file times, not
/// where the checkout is), and a compiled-in path would name that checkout.
fn crate_dir() -> String {
    std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR for build scripts")
}

/// The directory of an optional C ABI library the binary finds through its rpath: `var` when
/// set, else `default` two levels above this crate. The script re-runs when the variable or the
/// directory changes.
fn abi_dir(var: &str, default: &str) -> String {
    println!("cargo:rerun-if-env-changed={var}");
    let dir = std::env::var(var).unwrap_or_else(|_| format!("{}/../../{default}", crate_dir()));
    println!("cargo:rerun-if-changed={dir}");
    dir
}

fn main() {
    // Re-run in another checkout that shares the target directory. Cargo stores this absolute
    // path relative to the crate, so in the same checkout it matches and stays fresh, while a
    // previous run's path from another checkout no longer does. A watched path outside the tree
    // (an ABI directory given through its variable) does not change with the checkout, and a
    // missing one re-runs every build. Measured with cargo 1.98.
    println!("cargo:rerun-if-changed={}/build.rs", crate_dir());
    let sha = Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".into());
    let dirty = Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=no"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .is_some_and(|o| !o.stdout.is_empty());
    println!(
        "cargo:rustc-env=IG_GIT_SHA={sha}{}",
        if dirty { "-dirty" } else { "" }
    );
    // Re-stamp when HEAD moves; without this the sha sticks at whatever
    // the first build saw. git names the files itself (`rev-parse --git-path`),
    // so they are right at any crate depth and in a worktree (where .git is a
    // file); the branch HEAD points at moves on every commit while HEAD stays.
    let git_out = |args: &[&str]| {
        Command::new("git")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };
    let mut watched = vec!["HEAD".to_string(), "index".to_string(), "packed-refs".to_string()];
    if let Some(branch) = git_out(&["symbolic-ref", "-q", "HEAD"]) {
        watched.push(branch);
    }
    let here = std::env::current_dir().unwrap_or_default();
    for name in watched {
        if let Some(path) = git_out(&["rev-parse", "--git-path", &name]) {
            let path = here.join(path);
            if path.exists() {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
    }
    // A2.5b: the optional DeepEP C ABI engine path shares the switch and cfg
    // name with ig-kernels. Default off: unset means no cfg here and no change
    // anywhere in this crate.
    println!("cargo:rerun-if-env-changed=IG_EP_DEEPE_CABI");
    println!("cargo:rustc-check-cfg=cfg(ig_ep_deepe_cabi)");
    // A2.11: the LL switch mirrors ig-kernels' cfg so the engine's cfg-gated
    // LL path type-checks exactly when the LL .so is linked.
    println!("cargo:rerun-if-env-changed=IG_EP_LL");
    println!("cargo:rustc-check-cfg=cfg(ig_ep_deepe_ll)");
    if std::env::var("IG_EP_DEEPE_CABI").as_deref() == Ok("1")
        && std::env::var("IG_EP_LL").as_deref() == Ok("1")
    {
        println!("cargo:rustc-cfg=ig_ep_deepe_ll");
    }
    if std::env::var("IG_EP_DEEPE_CABI").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=ig_ep_deepe_cabi");
        // The rpath must be emitted by the package that owns the binary: a
        // rustc-link-arg from ig-kernels does not propagate to this crate's
        // bins, so ig-ep-cli would not find libdeep_ep_cabi.so at runtime.
        let out = abi_dir("DEEPEP_A1_OUT", ".deepep-a1-build");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{out}/cabi");
    }
    // S1 W-E: the DeepGEMM FP8/FP4 C ABI switch mirrors ig-kernels' cfg so
    // the engine's cfg-gated FP8 FFN path type-checks exactly when the .so is
    // linked. Default off: unset means no cfg and no change anywhere here.
    // On exactly when ig-kernels turned it on (the `fp8-gemm` feature in a CUDA build, or
    // the old IG_FP8_GEMM=1): its build script exports the decision as
    // DEP_IG_KERNELS_FP8_GEMM, so the two cfgs always agree.
    println!("cargo:rustc-check-cfg=cfg(ig_fp8_gemm)");
    if std::env::var("DEP_IG_KERNELS_FP8_GEMM").as_deref() == Ok("true") {
        println!("cargo:rustc-cfg=ig_fp8_gemm");
        // Same rpath-ownership reason as DeepEP above: ig-cli / ig-ep-cli must
        // find libdeep_gemm_cabi.so at runtime.
        let out = abi_dir("DEEPGEMM_CABI_OUT", ".deepgemm-cabi-build");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{out}");
    }
    // SO-4 third round: the cuBLASLt fp8 dense C ABI switch mirrors
    // ig-kernels' cfg (a build script cfg only reaches its own crate), so the
    // engine's IG_DENSE_LT code type-checks exactly when the ABI is compiled
    // and linked. Default off: unset means no cfg and no change here.
    // R3 9.38: IG_PRO_VERIFY_LANES=4 builds the Pro MTP verify graph with four 32-row lanes
    // (the NextN draft plus two lookup drafts per span); unset keeps the two-lane graph.
    println!("cargo:rerun-if-env-changed=IG_PRO_VERIFY_LANES");
    println!("cargo:rustc-check-cfg=cfg(ig_verify_lanes4)");
    match std::env::var("IG_PRO_VERIFY_LANES").ok().as_deref() {
        None | Some("") | Some("2") => {}
        Some("4") => println!("cargo:rustc-cfg=ig_verify_lanes4"),
        Some(other) => panic!("IG_PRO_VERIFY_LANES must be 2 or 4, not {other}"),
    }
    println!("cargo:rustc-check-cfg=cfg(ig_dense_lt)");
    if std::env::var("DEP_IG_KERNELS_DENSE_LT").as_deref() == Ok("true") {
        println!("cargo:rustc-cfg=ig_dense_lt");
    }
    // P2-M4: the trtllm-gen FP4 expert path. This mirror is LOAD-BEARING and
    // its absence is a silent, expensive failure: a `cargo:rustc-cfg` from
    // ig-kernels' build script reaches ONLY ig-kernels, so without this block
    // the engine's `#[cfg(all(ig_fp8_gemm, ig_trtllm_fp4))]` call site compiles
    // out, nothing references the C ABI, the linker never pulls a member out of
    // libdg_trtllm_fp4.a (a static archive is only searched for undefined
    // symbols), and the binary ships with zero dg_trtllm_fp4 symbols while the
    // archive sits in OUT_DIR -- then refuses `IG_EXPERT_TRTLLM=1` at startup
    // with "built without IG_TRTLLM_FP4=1". Verified on the B200 host
    // (worktree l3): archive present, `nm | grep -c dg_trtllm_fp4` = 0, and the
    // engine object at the previous revision carries 0 references to the ABI.
    // `tests/trtllm_fp4_abi.rs` pins this block and
    // scripts/dsv4/p2-m4-library-selftest.sh asserts the engine object carries
    // the two entry points as undefined references.
    println!("cargo:rerun-if-env-changed=IG_TRTLLM_FP4");
    println!("cargo:rustc-check-cfg=cfg(ig_trtllm_fp4)");
    if std::env::var("IG_TRTLLM_FP4").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=ig_trtllm_fp4");
    }
    // Cell-4 D2c: the dense GEMV fp4 C ABI switch mirrors ig-kernels' cfg so
    // the engine's cfg-gated fp4 decode path type-checks exactly when
    // libdense_gemv_cabi.so is linked. Default off: unset means no cfg and no
    // change anywhere in this crate.
    println!("cargo:rerun-if-env-changed=IG_DENSE_FP8");
    println!("cargo:rustc-check-cfg=cfg(ig_dense_fp8)");
    if std::env::var("IG_DENSE_FP8").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=ig_dense_fp8");
        // Same rpath-ownership reason as DeepEP/DeepGEMM above: ig-cli /
        // ig-ep-cli must find libdense_gemv_cabi.so at runtime.
        let out = abi_dir("DENSE_GEMV_CABI_OUT", ".dense-gemv-cabi-build");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{out}");
    }
}
