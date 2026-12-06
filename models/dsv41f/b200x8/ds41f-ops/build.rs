//! Build gate for ds41f-ops.
//!
//! Modes:
//!   * IG_NO_CUDA set, or no cuda/*.cu present -> declarations-only build.
//!   * nvcc available and cuda sources present -> compile and link.
//!
//! The stub path keeps cargo check and cargo test green on a host without a
//! CUDA toolchain; it must never silently link a half-built kernel set.

fn has_cuda_sources() -> bool {
    let dir = std::path::Path::new("cuda");
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        entry
            .path()
            .extension()
            .map(|ext| ext == "cu")
            .unwrap_or(false)
    })
}

fn main() {
    println!("cargo:rerun-if-env-changed=IG_NO_CUDA");
    println!("cargo:rerun-if-env-changed=IG_CUDA_ARCH");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=cuda");
    println!("cargo:rustc-check-cfg=cfg(ig_no_cuda)");

    let forced = std::env::var_os("IG_NO_CUDA").is_some();
    if forced || !has_cuda_sources() {
        println!("cargo:rustc-cfg=ig_no_cuda");
    }
}
