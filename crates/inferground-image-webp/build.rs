//! Builds the WebP decoder of `inferground-image` (its `webp` feature) from the libwebp 1.5.0
//! release source (the version Pillow 11.3.0 bundles) when `INFERGROUND_LIBWEBP_SRC` names it
//! (build.sh sets it from the model's kernels.toml artifact). Only what decoding needs, as
//! the release's makefile.unix lists it: the decoder (`DEC_OBJS`, `DSP_DEC_OBJS`,
//! `UTILS_DEC_OBJS`) and the demuxer with the animation decoder (`DEMUX_OBJS`), which is
//! Pillow's entry point; no encoder, no sharpyuv. The x86-64 baseline (SSE2) paths compile
//! in, SSE4.1 ones do not (the decoded pixels are the same). Without the variable the crate
//! links nothing, as CPU-only builds do.

use std::path::PathBuf;

const VERSION: &str = "1.5.0";
const LISTS: &[&str] = &["DEC_OBJS", "DSP_DEC_OBJS", "UTILS_DEC_OBJS", "DEMUX_OBJS"];

/// The `.c` files of a `NAME = \` list in makefile.unix.
fn list(makefile: &str, name: &str) -> Vec<String> {
    let mut lines = makefile.lines().skip_while(|l| !l.starts_with(&format!("{name} = \\")));
    lines.next().unwrap_or_else(|| panic!("{name} not in makefile.unix"));
    lines
        .take_while(|l| !l.trim().is_empty())
        .map(|l| l.trim().trim_end_matches('\\').trim().replace(".o", ".c"))
        .filter(|f| !f.is_empty())
        .collect()
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(dsimg_webp)");
    println!("cargo:rerun-if-env-changed=INFERGROUND_LIBWEBP_SRC");
    println!("cargo:rerun-if-changed=csrc/webp_shim.c");
    let Some(root) = std::env::var_os("INFERGROUND_LIBWEBP_SRC").filter(|v| !v.is_empty()) else {
        return;
    };
    let root = PathBuf::from(root);
    let configure = std::fs::read_to_string(root.join("configure.ac")).unwrap_or_default();
    assert!(
        configure.contains(&format!("AC_INIT([libwebp], [{VERSION}]")),
        "INFERGROUND_LIBWEBP_SRC={} is not the libwebp {VERSION} release source",
        root.display()
    );
    let makefile = std::fs::read_to_string(root.join("makefile.unix")).expect("makefile.unix");
    let mut b = cc::Build::new();
    b.include(&root).include(root.join("src")).warnings(false).opt_level(2).define("NDEBUG", None);
    for name in LISTS {
        for f in list(&makefile, name) {
            let path = root.join(&f);
            println!("cargo:rerun-if-changed={}", path.display());
            b.file(path);
        }
    }
    b.file("csrc/webp_shim.c").compile("dsimg_webp");
    println!("cargo:rustc-cfg=dsimg_webp");
}
