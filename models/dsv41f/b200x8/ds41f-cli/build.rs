// Build gate for ds41f-cli's device memory.
//
// The driver can place its intermediates in `cudaMalloc` memory, which needs
// `libcudart` on the link line. The sandbox has no reason to link a CUDA runtime
// (and must keep building and testing without one), so the reference is compiled
// only under the `cuda-mem` feature and this script is what finds the library for
// it. Without the feature nothing here runs and no CUDA symbol is referenced, so
// the default build stays a plain host binary.
//
// Search order: DS41F_CUDA_HOME, CUDA_HOME, /usr/local/cuda, each with lib64/,
// lib64/stubs/ and lib/ (the stubs tree is what a machine without a driver has).
// A `cuda-mem` build that cannot find libcudart is a hard error: silently falling
// back to "no device buffers" would make the device run refuse every step for a
// reason that belongs at build time.

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=DS41F_CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");

    if std::env::var_os("CARGO_FEATURE_CUDA_MEM").is_none() {
        return;
    }

    let roots: Vec<PathBuf> = [
        std::env::var_os("DS41F_CUDA_HOME").map(PathBuf::from),
        std::env::var_os("CUDA_HOME").map(PathBuf::from),
        Some(PathBuf::from("/usr/local/cuda")),
    ]
    .into_iter()
    .flatten()
    .collect();

    for root in &roots {
        for candidate in [root.join("lib64"), root.join("lib64/stubs"), root.join("lib")] {
            if candidate.join("libcudart.so").is_file() {
                println!("cargo:rustc-link-search=native={}", candidate.display());
                println!("cargo:rustc-link-lib=dylib=cudart");
                // The binary loads libcudart at run time; the GPU host has the
                // toolkit under /usr/local/cuda, but an explicit rpath keeps the
                // run from depending on ldconfig.
                println!("cargo:rustc-link-arg=-Wl,-rpath,{}", candidate.display());
                return;
            }
        }
    }

    panic!(
        "ds41f-cli: --features cuda-mem needs libcudart.so. Looked under {} and their \
         lib64/, lib64/stubs/ and lib/ directories. Set DS41F_CUDA_HOME to a CUDA \
         toolkit root and rebuild.",
        roots.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
    );
}
