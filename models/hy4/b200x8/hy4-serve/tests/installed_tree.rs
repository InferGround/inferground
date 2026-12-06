//! CPU check of a real installed tree before its GPU run: the layout resolves, the
//! staged run directory names only files that exist, every DeepEP entry is re-keyed for this
//! install and the guard's table covers each one. No GPU, no worker.
//! `IG_HY4_INSTALL=<dir with inferground-kernels/> IG_HY4_CHECKPOINT=<weights>
//!  cargo test -p hy4-serve --test installed_tree -- --ignored`
use hy4_engine::serve_launch::{deepep_key, stage_installed, Layout};
use std::path::{Path, PathBuf};

#[test]
#[ignore = "needs IG_HY4_INSTALL and IG_HY4_CHECKPOINT"]
fn an_installed_tree_stages_a_complete_run_directory() {
    let install = PathBuf::from(std::env::var("IG_HY4_INSTALL").expect("IG_HY4_INSTALL"));
    let checkpoint = PathBuf::from(std::env::var("IG_HY4_CHECKPOINT").expect("IG_HY4_CHECKPOINT"));
    let layout = Layout::from_installed(&install.join("inferground-kernels"), &checkpoint).unwrap();
    // The P3 stage-a group (the output gate's sigmoid-mul, then the iHC) is a bundle like the others.
    for bundle in [&layout.dense, &layout.norm, &layout.head, &layout.router, &layout.moe, &layout.prefill, &layout.stage_a] {
        assert!(bundle.directory.join("manifest.json").is_file(), "{}", bundle.directory.display());
    }
    let run = std::env::temp_dir().join(format!("hy4-installed-tree-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&run);
    let staged = stage_installed(&layout, &run, hy4_serve::GUARD).unwrap();
    let cuda = staged.roots.as_ref().unwrap().cuda.clone();
    assert_eq!(cuda, run.join("cuda-identity"));
    for p in staged.preloads.iter().filter(|p| p.is_absolute()) {
        assert!(p.is_file(), "missing preload {}", p.display());
    }
    // Every shipped DeepEP kernel under this install's key, linked to its files.
    let roots = layout.roots.as_ref().unwrap();
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(layout.deepep_cache.join("manifest.json")).unwrap()).unwrap();
    let kernels = manifest["kernels"].as_array().unwrap();
    assert_eq!(kernels.len(), 13);
    let table = std::fs::read_to_string(staged.guard_table.as_ref().unwrap()).unwrap();
    for row in kernels {
        let name = row["name"].as_str().unwrap();
        let shipped = layout.deepep_cache.join(format!("cache/kernel.{name}.{}", row["cache_key"].as_str().unwrap()));
        let code = std::fs::read(shipped.join("kernel.cu")).unwrap();
        let key = deepep_key(name, &roots.deep_ep, &roots.nccl, &code);
        let dir = staged.deepep_cache.join(format!("cache/kernel.{name}.{key}"));
        assert!(dir.join("kernel.cubin").is_file() && dir.join("kernel.cu").is_file(), "{}", dir.display());
        let command = format!("{}/bin/cuobjdump -symbols {}/kernel.cubin 2>&1", cuda.display(), dir.display());
        assert!(table.contains(&command), "guard table lacks {command}");
    }
    assert!(table.contains(&format!("version\t{}/bin/nvcc --version 2>&1", cuda.display())));
    assert!(Path::new(&roots.deep_ep).join("include").is_dir());
    assert!(roots.nccl.join("include").is_dir());
    std::fs::remove_dir_all(&run).unwrap();
}
