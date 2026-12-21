//! CPU check of a real installed tree before its GPU run: every file is there, the staged run directory is
//! complete, and a process with a rank's environment loads the whole kit from the install alone, with the
//! compiler-refusal guard in front. No GPU, no CUDA call.
//! `IG_MIMO26F_INSTALL=<dir with inferground-kernels/> cargo test -p mimo26f-serve --test installed_tree -- --ignored`
use std::path::{Path, PathBuf};

use mimo26f_engine::mimo::device::cuda::{load_check, refuse_compilers};
use mimo26f_engine::mimo::device::kit::Kit;
use mimo26f_engine::mimo::installed::Installed;
use mimo26f_engine::mimo::launch::worker_env;

/// The kit the child process loads.
const CHILD_KIT: &str = "IG_MIMO26F_INSTALLED_TREE_KIT";

#[test]
#[ignore = "needs IG_MIMO26F_INSTALL"]
fn an_installed_tree_loads_in_a_ranks_environment() {
    let install = PathBuf::from(std::env::var("IG_MIMO26F_INSTALL").expect("IG_MIMO26F_INSTALL"));
    let kernels = install.join("inferground-kernels");
    let run = std::env::temp_dir().join(format!("mimo26f-installed-tree-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&run);
    let layout = Installed::find(&kernels).unwrap().stage(&run, mimo26f_serve::GUARD).unwrap();
    let kit_dir = layout.kit.clone().unwrap();
    let kit = Kit::open(&kit_dir).unwrap();
    // The DeepGEMM cache the ranks read: whole entries, nothing that would be compiled.
    let entries: Vec<PathBuf> = std::fs::read_dir(kit.deepgemm_cache.join("cache")).unwrap().map(|e| e.unwrap().path()).collect();
    assert!(!entries.is_empty());
    for e in &entries {
        for f in [".committed", "kernel.cu", "kernel.cubin"] {
            assert!(e.join(f).is_file(), "{}", e.join(f).display());
        }
    }
    assert!(kit.deepgemm_package.join("include/deep_gemm").is_dir());
    let inherited = [("PATH", "/usr/bin:/bin")].map(|(k, v)| (k.to_string(), v.to_string()));
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command.env_clear().envs(worker_env(&layout, &inherited)).env("CUDA_VISIBLE_DEVICES", "").env(CHILD_KIT, &kit_dir);
    command.args(["--ignored", "--exact", "a_rank_loads_the_kit", "--nocapture"]);
    let output = command.output().unwrap();
    let text = format!("{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    assert!(output.status.success(), "{text}");
    let loaded: Vec<&str> = text.lines().filter_map(|l| l.strip_prefix("LOADED ")).collect();
    assert!(loaded.len() > 40, "{text}");
    // Everything comes from the install, the run directory (the guard), or the system's own libraries.
    let own = std::env::current_exe().unwrap().display().to_string();
    for path in &loaded {
        let system = ["/usr/lib/", "/lib/", "/usr/lib64/", "/lib64/"].iter().any(|d| path.starts_with(d));
        let ok = Path::new(path).starts_with(&kernels) || Path::new(path).starts_with(&run) || system || *path == own;
        assert!(ok, "{path} is not the install's\n{text}");
    }
    for name in ["libcudart.so", "libtorch_cuda.so", "libnccl.so", "libcute_dsl_runtime.so", "libtvm_ffi.so", "libcublas.so"] {
        let from: Vec<&&str> = loaded.iter().filter(|p| p.contains(name)).collect();
        assert!(from.len() == 1 && Path::new(from[0]).starts_with(&kernels), "{name}: {from:?}");
    }
    assert!(loaded.iter().any(|p| p.contains("libpython3.12.so")), "{text}");
    std::fs::remove_dir_all(&run).unwrap();
}

/// The child of the test above: one rank's process, up to its first CUDA call.
#[test]
#[ignore = "run by an_installed_tree_loads_in_a_ranks_environment"]
fn a_rank_loads_the_kit() {
    let Some(dir) = std::env::var_os(CHILD_KIT) else {
        return;
    };
    let kit = Kit::open(Path::new(&dir)).unwrap();
    let (opened, symbols) = load_check(&kit).unwrap();
    println!("OPENED {} libraries, {symbols} symbols", opened.len());
    // The guard answers DeepGEMM's only command and refuses to start a program.
    assert!(refuse_compilers().unwrap(), "the guard is not preloaded");
    let e = std::process::Command::new("/bin/true").status().unwrap_err();
    assert_eq!(e.raw_os_error(), Some(1), "{e}");
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
    let mut files: Vec<&str> = maps.lines().filter_map(|l| l.find('/').map(|i| &l[i..])).collect();
    files.sort();
    files.dedup();
    for f in files {
        println!("LOADED {f}");
    }
}
