//! The C ABI test of `libdense.so`'s host wrappers, compiled and run in the CPU gate.
//!
//! `native/r5_deepgemm/dense.c` wraps DeepGEMM's FP8 GEMM (`r5_deepgemm_dense`) and SGLang's generic
//! act_and_mul (`r5_deepgemm_bf16_silu`). Hy4's layer-0 dense FFN activates 18432 (gate and up split),
//! which the source line's SiLU bound of 16384 refused (the dense layer would have failed on its first
//! step); the bound is now 32768, the GEMMs' own. `dense_test.c` checks the arguments and refusals
//! against stand-in entries, the widths 18432 and 32768 accepted, 33280 and a width that is a multiple
//! of the kernel's 8-BF16 vector but not of 512 refused. Compiled with -Wall -Wextra -Werror against
//! hy4's vendored tvm-ffi C API header, pinned by sha256 (as the bf16, clamp and adapter tests).

use std::path::{Path, PathBuf};
use std::process::Command;

const TVM_FFI_C_API_SHA256: &str = "9c4010e4d6a321fb6749d3f8c5fba0d5b40ab504b3227b418d16aaadad47a6ca";
const DENSE: &str = include_str!("../../native/r5_deepgemm/dense.c");

#[test]
fn the_silu_bound_covers_hy4s_dense_width() {
    assert!(DENSE.contains("|| width < 512 || width > 32768 || width % 512) return -1001;"),
            "r5_deepgemm_bf16_silu must accept Hy4's dense width 18432 (bound 32768, a multiple of 512)");
    assert!(!DENSE.contains("width > 16384"), "the source line's SiLU bound of 16384 refuses Hy4's 18432");
}

#[test]
fn the_dense_abi_test_compiles_with_werror_and_passes() {
    let engine = Path::new(env!("CARGO_MANIFEST_DIR"));
    let source = engine.join("../native/r5_deepgemm/dense_test.c");
    let include = engine.join("../native/vendor/tvm_ffi/include");
    let bytes = std::fs::read(include.join("tvm/ffi/c_api.h")).expect("the vendored tvm-ffi C API header");
    assert_eq!(hy4_engine::mtp_head::sha256_hex(&bytes), TVM_FFI_C_API_SHA256, "the vendored tvm-ffi header changed");
    let work = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("p2-dense-abi");
    std::fs::create_dir_all(&work).unwrap();
    std::fs::write(work.join("tvm_ffi_c_api.h"), "#include \"tvm/ffi/c_api.h\"\n").unwrap();
    let program = work.join("dense-abi");
    let compiler = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let compiled = Command::new(&compiler)
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"])
        .arg(format!("-I{}", work.display()))
        .arg(format!("-I{}", include.display()))
        .arg(&source)
        .arg("-o")
        .arg(&program)
        .output()
        .unwrap_or_else(|e| panic!("the C compiler {compiler} did not start: {e}"));
    assert!(compiled.status.success(), "dense_test.c does not compile:\n{}", String::from_utf8_lossy(&compiled.stderr));
    let run = Command::new(&program).output().expect("the dense ABI test starts");
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success() && stdout.contains("R5_DEEPGEMM_DENSE_ABI_CPU PASS"),
            "the dense ABI test failed:\n{stdout}\n{}", String::from_utf8_lossy(&run.stderr));
}
