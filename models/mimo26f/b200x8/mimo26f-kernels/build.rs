// Build gate for mimo26f-kernels.
//
// Three modes, mirroring the contract the ds41-kernels sibling crate ships:
//
//   * non-Linux        -> empty crate, nothing to do.
//   * IG_NO_CUDA set   -> declarations-only: the crate still exposes the `extern "C"`
//                         surface and this script emits the `mimo26f_no_cuda` cfg so the
//                         source can swap in host stubs. This is what lets a GPU-less
//                         sandbox run `cargo check` / `cargo test`. It is an explicit,
//                         fingerprinted opt-in and the ONLY declarations-only switch.
//   * CUDA host        -> link cudart (the host primitives bind to the runtime API
//                         directly) and compile the `cuda/*.cu` translation units that
//                         exist. None exist yet, so adding the first kernel is a pure
//                         file drop. A CUDA host without a usable nvcc is a NAMED
//                         BUILD ERROR, never a silent declarations-only build.
//
// The mode changes the emitted cfg, so cargo must re-run this script when a switch
// flips; otherwise a declarations-only build can be cached and reused for a real CUDA
// build.

use std::path::{Path, PathBuf};

/// Toolkit locations this image ships, checked in order when `IG_NVCC` is unset. Same
/// fixed assumption as the cudart `-L` below (`/usr/local/cuda`), plus the versioned
/// sibling so a host whose `cuda` symlink is absent still resolves.
const PINNED_NVCC: [&str; 3] = [
    "/usr/local/cuda/bin/nvcc",
    "/usr/local/cuda-12.8/bin/nvcc",
    "/usr/local/cuda-13.0/bin/nvcc",
];

/// Make `p` absolute (build scripts run with the package dir as CWD) and resolve
/// symlinks so two spellings of the same toolkit hash identically.
fn absolute(p: &Path) -> PathBuf {
    let joined = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(p))
            .unwrap_or_else(|_| p.to_path_buf())
    };
    std::fs::canonicalize(&joined).unwrap_or(joined)
}

/// Resolve nvcc to an ABSOLUTE path, once. The point of returning a path instead of
/// re-running `Command::new("nvcc")` is the fingerprint: `main` watches `IG_NVCC` plus
/// this resolved file, so no unrelated PATH entry can force a kernel rebuild.
///
/// Order: explicit `IG_NVCC` (must resolve; a broken pin is an error, not a fall-through)
/// -> ::PINNED_NVCC -> PATH search. The PATH search is a compatibility fallback for a
/// host whose toolkit lives outside the pinned list and that does not source
/// scripts/mimo26f/build-env.sh (which exports an absolute IG_NVCC). It deliberately does
/// NOT get a `rerun-if-env-changed=PATH` line: that line made every login-profile
/// difference (snap dirs, cargo/bin order, ...) look like a different toolkit and
/// re-ran this script, which recompiled the kernels and the whole LTO engine inside a
/// broker lease. The residual hole of the fallback is two DIFFERENT toolkits reachable
/// only through two different PATHs (the file watch cannot see that); the supported pin
/// is `IG_NVCC`, so fix such a host by pinning it, not by fingerprinting PATH.
fn resolve_nvcc() -> Result<PathBuf, String> {
    if let Some(raw) = std::env::var_os("IG_NVCC") {
        let abs = absolute(Path::new(&raw));
        if abs.is_file() {
            return Ok(abs);
        }
        return Err(format!(
            "IG_NVCC={} is not a file (an explicit pin must resolve; \
             clear it to fall back to the pinned list)",
            raw.to_string_lossy()
        ));
    }
    for candidate in PINNED_NVCC {
        let path = Path::new(candidate);
        if path.is_file() {
            return Ok(absolute(path));
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let path = dir.join("nvcc");
            if path.is_file() {
                return Ok(absolute(&path));
            }
        }
    }
    Err(format!(
        "no nvcc found: IG_NVCC unset, none of [{}] exists, and PATH={} has none",
        PINNED_NVCC.join(", "),
        std::env::var("PATH").unwrap_or_else(|_| "<unset>".to_string())
    ))
}

/// The two translation units whose math path must NOT depend on `--use_fast_math`
/// (exact `expf`, no `ftz`). They are compiled into their own `cc::Build` target with the
/// fast-math flag absent; the remaining units keep the crate-wide flag byte for byte,
/// which is what makes the 14 baseline units' SASS an unchanged boundary witness (I-1).
/// The device reference TU `mimo26f_mtp78_normed_ref.cu` joined the fast-math-on target later,
/// so that target now carries 15 units; it is an addition, not a change to any of the 14
/// baseline units.
// The invalid-flag qualification unit also retains its no-fast-math build, and the attention value
// scale (ATen bf16 semantics, subnormal products kept) never had it.
const FASTMATH_OFF_TUS: [&str; 6] = [
    "mimo26f_swiglu.cu",
    "mimo26f_router.cu",
    "mimo26f_r4_invalid.cu",
    "mimo26f_r4_group_rows.cu",
    "mimo26f_r4_device_record.cu",
    "mimo26f_v_scale.cu",
];

/// The absolute `$OUT_DIR`-relative file name of the build-artifact record.
///
/// `G-P6-3.1`(1) reads this file instead of grepping the build log: the predicate is
/// "the record says the two units were built without the flag", and a missing record must
/// be red rather than vacuously green (`grep` finding nothing is not evidence of absence).
const FLAGS_RECORD: &str = "mimo26f_kernel_flags.tsv";

/// One translation unit's build entry, as written to [`FLAGS_RECORD`].
struct TuFlags {
    /// Path relative to the crate root (`cuda/<name>.cu`).
    tu: String,
    /// The `cc::Build` target (the archive name) the unit was compiled into.
    target: &'static str,
    /// The flags handed to nvcc, verbatim and in build order.
    flags: Vec<String>,
}

/// `nvcc --version` in the one-line form the record carries (`V12.8.93`).
///
/// The version is read from the compiler that will actually build the units, so a lane
/// that reads the record can re-run the PTX half of `G-P6-3.1` with the same generator
/// (a 12.8 sandbox reading must not judge a 13.0 node build).
fn nvcc_version(nvcc: &Path) -> String {
    let out = std::process::Command::new(nvcc).arg("--version").output();
    let text = match out {
        Ok(o) => String::from_utf8_lossy(&o.stdout).to_string(),
        Err(_) => return "unknown".to_string(),
    };
    for token in text.split(|c: char| c.is_whitespace() || c == ',') {
        let token = token.trim();
        if let Some(rest) = token.strip_prefix('V') {
            let mut parts = rest.split('.');
            let major = parts.next().unwrap_or("");
            if major.chars().all(|c| c.is_ascii_digit())
                && !major.is_empty()
                && rest.matches('.').count() == 2
            {
                return token.to_string();
            }
        }
    }
    "unknown".to_string()
}

fn kernel_sources() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir("cuda") {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("cu") {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

fn main() {
    println!("cargo:rerun-if-env-changed=IG_NO_CUDA");
    println!("cargo:rerun-if-env-changed=IG_NVCC");
    println!("cargo:rerun-if-env-changed=IG_CUDA_ARCH");
    // There is deliberately NO `rerun-if-env-changed=PATH` here any more (since
    // 2026-10-21). PATH used to be watched because nvcc discovery fell back to it, which
    // made this script's OUTPUT look PATH-dependent; but the broker job's PATH (daemon
    // env + `bash -lc`) never equals the login shell's PATH a prebuild used, so the
    // kernels re-ran their build script, recompiled, and pulled the whole release
    // mimo26f-engine through an LTO rebuild on every lease (observed as 30+ min in
    // `Compiling mimo26f-engine`). The fingerprint is now the resolved ABSOLUTE nvcc file
    // plus `IG_NVCC`, which is stable across unrelated PATH entries.
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=cuda");

    // cfg names this crate emits; declared for every target so `cargo check` on a
    // non-Linux host does not warn about an unknown cfg.
    println!("cargo:rustc-check-cfg=cfg(mimo26f_no_cuda)");
    // Tests that read internal-only files (the internal contract documents) compile
    // only in the internal tree, which lists models/mimo26f/b200x8/INTERNAL-ONLY.txt; the public
    // snapshot leaves that list out.
    // Looked up at run time in the checkout being built, with an absolute trigger inside
    // this checkout either way, because checkouts sharing a target directory reuse one
    // compiled build script (see mimo26f-engine/build.rs).
    println!("cargo:rustc-check-cfg=cfg(mimo26f_internal)");
    let manifest_dir = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let internal = manifest_dir.join("../INTERNAL-ONLY.txt");
    if internal.is_file() {
        println!("cargo:rerun-if-changed={}", internal.display());
        println!("cargo:rustc-cfg=mimo26f_internal");
    } else {
        println!("cargo:rerun-if-changed={}", manifest_dir.join("build.rs").display());
    }

    // The arch list the kernels are compiled for (`none` in a declarations-only build),
    // reported by the serving backend as a build capability (`cuda_arch`).
    let compiled_archs = if std::env::var_os("IG_NO_CUDA").is_some() {
        "none".to_string()
    } else {
        std::env::var("IG_CUDA_ARCH").unwrap_or_else(|_| "100".to_string())
    };
    println!("cargo:rustc-env=IG_MIMO26F_CUDA_ARCHS={compiled_archs}");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }

    // The one explicit declarations-only switch. It is watched above, so flipping it
    // can never leave a cached `mimo26f_no_cuda` behind (the failure mode that cost a device
    // lease when a CPU-only probe cached the cfg for a device lane).
    if std::env::var_os("IG_NO_CUDA").is_some() {
        println!("cargo:rustc-cfg=mimo26f_no_cuda");
        return;
    }

    let nvcc = resolve_nvcc().unwrap_or_else(|why| {
        panic!(
            "mimo26f-kernels build error: nvcc-not-found: {why}. \
             Set IG_NVCC=/absolute/path/to/nvcc (scripts/mimo26f/build-env.sh exports it), \
             or IG_NO_CUDA=1 for an explicit declarations-only build."
        )
    });
    // Watch the resolved toolkit binary: an upgraded/replaced nvcc reruns this script;
    // a different PATH does not. Printed before any early return so a host that resolves
    // nvcc but has no translation units yet still gets the same fingerprint.
    println!("cargo:rerun-if-changed={}", nvcc.display());

    // CUDA toolchain present: bind the extern surface to cudart. The host primitives
    // (DeviceBuf / Stream / Event / Graph) call the runtime API directly, so the link
    // directives are emitted even while no kernel translation unit exists yet; kernels
    // join the same archive as they land.
    //
    // The toolkit location is the project's fixed assumption (the B200 image ships
    // CUDA under /usr/local/cuda), overridable with IG_CUDA_LIB_DIR. Deriving it from
    // the `nvcc` path is wrong: `nvcc` normally comes from PATH, so `parent()` is empty
    // and the emitted `-L` is a relative path the linker cannot resolve. Hardware cycle
    // 1 (2026-09-22) failed exactly that way: "unable to find library -lcudart".
    let cuda_lib = std::env::var("IG_CUDA_LIB_DIR")
        .unwrap_or_else(|_| "/usr/local/cuda/lib64".to_string());
    println!("cargo:rustc-link-search=native={cuda_lib}");
    println!("cargo:rustc-link-lib=dylib=cudart");

    let sources = kernel_sources();
    if sources.is_empty() {
        // A build that ships only the host-side primitives has no translation
        // units. Say so instead of silently linking nothing; once kernels fill
        // cuda/ this branch disappears.
        println!(
            "cargo:warning=mimo26f-kernels: no cuda/*.cu yet (host primitives only); the extern surface links against cudart"
        );
        return;
    }

    // cc-rs locates the CUDA compiler as `NVCC` or the literal `nvcc` from PATH. Pass the
    // absolute path this script resolved and fingerprinted, so the translation units are
    // compiled by exactly the toolkit the fingerprint names (and the compile cannot drift
    // to whatever a daemon PATH happens to resolve).
    std::env::set_var("NVCC", &nvcc);

    // The arch list is untouched by the fast-math split: it is the crate-wide
    // `IG_CUDA_ARCH` contract (default portable `100`), and the de-flagging below only
    // changes which units see `--use_fast_math`.
    let archs = std::env::var("IG_CUDA_ARCH").unwrap_or_else(|_| "100".to_string());

    // Contract: kernels and the cudart calls in host.rs must not disagree about
    // which stream an unqualified launch lands on. The sibling model line compiles
    // with this flag and the host-primitive risk register lists its absence as a latent
    // cross-stream hazard; it was invisible until the first translation unit landed,
    // because the flag only affects nvcc.
    //
    // `--use_fast_math` is NOT crate-wide any more.
    // `mimo26f_swiglu.cu` and `mimo26f_router.cu` are compiled into a second target
    // without it (that is the only way to get an exact `expf` and to drop `ftz`; neither
    // can be pinned from source), while the remaining units keep the flag verbatim (14 at
    // the I-1 baseline, 15 after the MTP-78 normed reference TU joined). cc-rs
    // has no per-file flag, hence the two targets.
    let (fastmath_off, fastmath_on): (Vec<PathBuf>, Vec<PathBuf>) = {
        let mut off = Vec::new();
        let mut on = Vec::new();
        for src in &sources {
            let name = src.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if FASTMATH_OFF_TUS.contains(&name) {
                off.push(src.clone());
            } else {
                on.push(src.clone());
            }
        }
        (off, on)
    };

    // The flags this script owns, in the order they are handed to nvcc. The record below
    // is built from THESE vectors, so the file cannot describe a build it did not run.
    let mut common_flags: Vec<String> = vec!["-O3".to_string()];
    common_flags.push("--default-stream=per-thread".to_string());
    for arch in archs.split(',') {
        common_flags.push("-gencode".to_string());
        common_flags.push(format!("arch=compute_{arch},code=sm_{arch}"));
    }
    // The crate-wide flag order is preserved for the fast-math-on units: `-O3`
    // then `--use_fast_math` then the stream flag then the gencode list (build.rs before
    // the fast-math split passed exactly `-O3 --use_fast_math`, then `--default-stream=per-thread`).
    let mut on_flags: Vec<String> = vec!["-O3".to_string(), "--use_fast_math".to_string()];
    on_flags.extend(common_flags.iter().skip(1).cloned());

    let mut record: Vec<TuFlags> = Vec::with_capacity(sources.len());
    let rel = |path: &Path| -> String {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        format!("cuda/{name}")
    };

    if !fastmath_off.is_empty() {
        let mut build = cc::Build::new();
        build.cuda(true);
        for flag in &common_flags {
            build.flag(flag);
        }
        for src in &fastmath_off {
            build.file(src);
            record.push(TuFlags {
                tu: rel(src),
                target: "mimo26f_kernels_fastmath_off",
                flags: common_flags.clone(),
            });
        }
        build.compile("mimo26f_kernels_fastmath_off");
    }

    {
        let mut build = cc::Build::new();
        build.cuda(true);
        for flag in &on_flags {
            build.flag(flag);
        }
        for src in &fastmath_on {
            build.file(src);
            record.push(TuFlags {
                tu: rel(src),
                target: "mimo26f_kernels",
                flags: on_flags.clone(),
            });
        }
        build.compile("mimo26f_kernels");
    }

    // The build-artifact record (`G-P6-3.1`(1)). Line 1 names the toolkit the units were
    // built with; the following lines are one row per `cuda/*.cu` (16 at the fast-math split, 17 after
    // the device reference TU `mimo26f_mtp78_normed_ref.cu` joined the same target), so a
    // lane can prove which flags each unit saw without trusting a build log. Missing /
    // short / duplicate rows are a RED gate, never a vacuous pass (X-13). The count is the
    // length of `record`, not a literal: the record and the build are produced from the
    // same vector, so they cannot describe different builds.
    record.sort_by(|a, b| a.tu.cmp(&b.tu));
    let mut text = format!("nvcc={} version={}\n", nvcc.display(), nvcc_version(&nvcc));
    for row in &record {
        text.push_str(&format!(
            "tu={}\ttarget={}\tflags={}\n",
            row.tu,
            row.target,
            row.flags.join(" ")
        ));
    }
    let out_dir = std::env::var("OUT_DIR").unwrap_or_else(|_| ".".to_string());
    let record_path = Path::new(&out_dir).join(FLAGS_RECORD);
    if let Err(why) = std::fs::write(&record_path, text) {
        panic!(
            "mimo26f-kernels build error: cannot write the build-artifact record {}: {why}. \
             The record is the compile-face evidence of G-P6-3.1; a build without it is red.",
            record_path.display()
        );
    }
}
