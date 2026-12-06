//! P3 stage A kernel group: the host launch wrapper's C ABI test (`native/r5_stage_a/stage_a_abi_test.c`),
//! compiled with -Wall -Wextra -Werror and run on the CPU against stand-in driver entries (nothing
//! is loaded or launched): every kernel's grid, block, shared memory, PDL attribute and parameter
//! values with Triton's two NULL scratch pointers, every named refusal, and open's checks of the
//! cubin files. The run with the real cubins is the group build's (an internal build script).
//! The driver header is the CUDA toolkit's; without a toolkit the test is skipped loudly.

use std::path::{Path, PathBuf};
use std::process::Command;

const INCLUDES: [&str; 2] = ["/usr/local/cuda-13.0/include", "/usr/local/cuda/include"];

#[test]
fn the_stage_a_abi_test_compiles_with_werror_and_passes() {
    let Some(include) = INCLUDES.iter().map(Path::new).find(|p| p.join("cuda.h").is_file()) else {
        eprintln!("p3-stage-a-abi SKIPPED: no CUDA toolkit header cuda.h under {INCLUDES:?}");
        return;
    };
    let engine = Path::new(env!("CARGO_MANIFEST_DIR"));
    let source = engine.join("../native/r5_stage_a/stage_a_abi_test.c");
    let work = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("p3-stage-a-abi");
    std::fs::create_dir_all(&work).unwrap();
    let program = work.join("stage-a-abi");
    let compiler = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let compiled = Command::new(&compiler)
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"])
        .arg(format!("-I{}", include.display()))
        .arg(&source)
        .arg("-o")
        .arg(&program)
        .output()
        .unwrap_or_else(|e| panic!("the C compiler {compiler} did not start: {e}"));
    assert!(compiled.status.success(), "stage_a_abi_test.c does not compile:\n{}", String::from_utf8_lossy(&compiled.stderr));
    let run = Command::new(&program).arg(&work).output().expect("the stage A ABI test starts");
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success() && stdout.contains("HY4_STAGE_A_ABI PASS"),
            "the stage A ABI test failed:\n{stdout}\n{}", String::from_utf8_lossy(&run.stderr));
}
