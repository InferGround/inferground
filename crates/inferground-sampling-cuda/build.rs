// Build of the device sampling library (cuda/sampling.cu).
//
//   * IG_NO_CUDA set -> declarations only: no nvcc, every entry point returns
//                       Error::NotBuilt (CPU checks and tests of the callers).
//   * otherwise      -> nvcc compiles cuda/sampling.cu into a static library linked into
//                       this crate. The pinned upstream headers come from the build's
//                       artifact fetch (kernels.toml, kind = "source"):
//                         INFERGROUND_SAMPLING_FLASHINFER_INCLUDE  FlashInfer 0.7.1 include/
//                         INFERGROUND_SAMPLING_SGLANG_INCLUDE      SGLang v0.5.22 jit include/
//                       IG_NVCC (default <cuda>/bin/nvcc), IG_CUDA_HOME (default
//                       /usr/local/cuda) and IG_SAMPLING_CUDA_ARCH (default 100a).
//
// No host path reaches the object: nvcc runs in a directory of OUT_DIR whose symlinks
// name the source and the two header trees, so every path it is given is relative (the
// file name of a device-side assert keeps the path as passed, which a prefix map does
// not reach), and build.sh's INFERGROUND_NVCC_PREFIX_MAP (\x1f-separated arguments) is
// appended for the rest.
use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(ig_sampling_cuda)");
    for var in [
        "IG_NO_CUDA",
        "IG_NVCC",
        "IG_CUDA_HOME",
        "IG_SAMPLING_CUDA_ARCH",
        "INFERGROUND_SAMPLING_FLASHINFER_INCLUDE",
        "INFERGROUND_SAMPLING_SGLANG_INCLUDE",
        "INFERGROUND_NVCC_PREFIX_MAP",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-changed=cuda/sampling.cu");
    if env::var_os("IG_NO_CUDA").is_some() {
        return;
    }
    let include = |var: &str| -> PathBuf {
        let path = env::var_os(var).map(PathBuf::from).unwrap_or_else(|| {
            panic!(
                "inferground-sampling-cuda: {var} is not set. Build through ./build.sh (it fetches the pinned \
                 headers and exports it), or set IG_NO_CUDA=1 for a declarations-only build."
            )
        });
        assert!(path.is_dir(), "inferground-sampling-cuda: {var}={} is not a directory", path.display());
        path
    };
    let flashinfer = include("INFERGROUND_SAMPLING_FLASHINFER_INCLUDE");
    let sglang = include("INFERGROUND_SAMPLING_SGLANG_INCLUDE");
    let cuda = env::var_os("IG_CUDA_HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/usr/local/cuda"));
    let nvcc = env::var_os("IG_NVCC").map(PathBuf::from).unwrap_or_else(|| cuda.join("bin/nvcc"));
    let arch = env::var("IG_SAMPLING_CUDA_ARCH").unwrap_or_else(|_| "100a".to_owned());
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let object = out.join("sampling.o");
    let root = out.join("nvcc-root");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("nvcc root");
    let crate_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    for (name, target) in [("cuda", crate_dir.join("cuda")), ("flashinfer", flashinfer), ("sglang", sglang)] {
        std::os::unix::fs::symlink(&target, root.join(name)).expect("nvcc root symlink");
    }
    let map = env::var("INFERGROUND_NVCC_PREFIX_MAP").unwrap_or_default();
    let status = Command::new(&nvcc)
        .current_dir(&root)
        .args(["-std=c++17", "-O3", "-Xcompiler", "-fPIC", "-gencode"])
        .arg(format!("arch=compute_{arch},code=sm_{arch}"))
        .args(["-Iflashinfer", "-Isglang"])
        .args(map.split('\x1f').filter(|a| !a.is_empty()))
        .arg("-c")
        .arg("cuda/sampling.cu")
        .arg("-o")
        .arg(&object)
        .status()
        .unwrap_or_else(|e| panic!("inferground-sampling-cuda: cannot run {}: {e}", nvcc.display()));
    assert!(status.success(), "inferground-sampling-cuda: nvcc failed on cuda/sampling.cu");
    let archive = out.join("libig_sampling_cuda.a");
    let _ = std::fs::remove_file(&archive);
    let status = Command::new("ar").arg("crs").arg(&archive).arg(&object).status().expect("ar");
    assert!(status.success(), "inferground-sampling-cuda: ar failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=ig_sampling_cuda");
    println!("cargo:rustc-link-search=native={}", cuda.join("lib64").display());
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-cfg=ig_sampling_cuda");
}
