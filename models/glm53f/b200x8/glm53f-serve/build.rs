//! Builds the workers' compiler-refusal guard (`native/guard/no_compile.c`) from source; the
//! launcher writes it into each run directory (`serve_launch::stage_installed`).
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let source = dir.join("../native/guard");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    for name in ["no_compile.c", "r5-nvcc-version.inc"] {
        println!("cargo:rerun-if-changed={}", source.join(name).display());
    }
    // The host C compiler as cc-rs finds it (CC, CFLAGS and the target), invoked directly:
    // the guard is a shared library, not a static one linked into this crate.
    let compiler = cc::Build::new().cargo_metadata(false).opt_level(2).get_compiler();
    let cc = compiler.path().display().to_string();
    // The official guard's flags; the prefix map keeps build paths out of the library.
    let status = Command::new(compiler.path())
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC"])
        .arg(format!("-ffile-prefix-map={}=guard", source.display()))
        .arg(format!("-I{}", source.display()))
        .arg(source.join("no_compile.c"))
        .arg("-o")
        .arg(out.join("no-compile.so"))
        .status()
        .unwrap_or_else(|e| panic!("{cc}: {e}"));
    assert!(status.success(), "building the compiler-refusal guard failed");
}
