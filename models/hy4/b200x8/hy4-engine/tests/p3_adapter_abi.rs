//! P3 S1: the FP8 sparse-MLA adapter's C ABI test, compiled and run in the CPU gate
//! (`native/capacity/fp8_sparse_mla_test.c` is part of hy4's CPU gate).
//!
//! The adapter (`native/capacity/fp8_sparse_mla.c`) is host C code that turns the engine's decode
//! arguments into FlashInfer 0.7.4's 36-argument `trtllm_paged_attention_decode` call, with the
//! layer's attention sinks in argument 23. Its own test checks every argument slot and every
//! refusal (no sinks, another dtype, length, rank or device) against a stand-in decode. Here it
//! is compiled with `-Wall -Wextra -Werror` against the tvm-ffi C API header FlashInfer 0.7.4
//! ships, and run; no GPU and no CUDA library is involved.
//!
//! The header is hy4's own vendored copy (`models/hy4/b200x8/native/vendor/tvm_ffi`, copied byte for
//! byte from a shared crate's vendor tree, its provenance recorded), pinned
//! here by the sha256 of the file in FlashInfer 0.7.4's environment (the two
//! are byte-identical; the internal SDK derivation pins the same value for the environment's
//! copy). If the vendored header changes, this turns red and the adapter's ABI must be checked
//! against the tvm-ffi that the pinned FlashInfer uses before the pin moves.

use std::path::{Path, PathBuf};
use std::process::Command;

/// sha256 of tvm-ffi's `tvm/ffi/c_api.h` as FlashInfer 0.7.4 ships it.
const TVM_FFI_C_API_SHA256: &str = "9c4010e4d6a321fb6749d3f8c5fba0d5b40ab504b3227b418d16aaadad47a6ca";

#[test]
fn the_fp8_adapter_abi_test_compiles_with_werror_and_passes() {
    let engine = Path::new(env!("CARGO_MANIFEST_DIR"));
    let source = engine.join("../native/capacity/fp8_sparse_mla_test.c");
    let include = engine.join("../native/vendor/tvm_ffi/include");
    let header = include.join("tvm/ffi/c_api.h");
    let bytes = std::fs::read(&header)
        .unwrap_or_else(|e| panic!("the vendored tvm-ffi C API header {} is not readable: {e}", header.display()));
    assert_eq!(
        hy4_engine::mtp_head::sha256_hex(&bytes),
        TVM_FFI_C_API_SHA256,
        "the vendored tvm-ffi C API header is no longer FlashInfer 0.7.4's: check the adapter's ABI \
         against the pinned FlashInfer's tvm-ffi before moving this pin"
    );

    // The adapter includes the header by the flat name the source line's build uses.
    let work = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("p3-adapter-abi");
    std::fs::create_dir_all(&work).unwrap();
    std::fs::write(work.join("tvm_ffi_c_api.h"), "#include \"tvm/ffi/c_api.h\"\n").unwrap();
    let program = work.join("fp8-sparse-mla-abi");
    let compiler = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let compiled = Command::new(&compiler)
        .args(["-std=c11", "-O3", "-Wall", "-Wextra", "-Werror"])
        .arg(format!("-I{}", work.display()))
        .arg(format!("-I{}", include.display()))
        .arg(&source)
        .arg("-o")
        .arg(&program)
        .output()
        .unwrap_or_else(|e| panic!("the C compiler {compiler} did not start: {e}"));
    assert!(
        compiled.status.success(),
        "fp8_sparse_mla_test.c does not compile with -Werror:\n{}",
        String::from_utf8_lossy(&compiled.stderr)
    );

    let run = Command::new(&program).output().expect("the ABI test program starts");
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success() && stdout.contains("CAPACITY_FP8_MLA_36_ARGUMENT_ABI_WITH_SINKS PASS"),
        "the adapter's ABI test failed (status {:?}):\n{stdout}\n{}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
}
