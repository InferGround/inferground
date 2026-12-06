//! P2 clamp group: the routed-expert SwiGLU clamp wrappers' C ABI test, compiled and run in the CPU
//! gate (as the FP8 adapter's), with its sources pinned.
//!
//! `native/r5_moe/clamp.c` is host C code that hands the GLM-derived MoE layers' buffers to
//! SGLang's own SwiGLU-clamp + FP8 quantization modules (decode: masked; prefill: contiguous) in
//! the shapes those kernels check, with Hy4's top-k 8 and limit 10.0. `clamp_abi_test.c` checks
//! every argument and that the re-viewed scale tensors address exactly the layers' bytes. It is
//! compiled with -Wall -Wextra -Werror against hy4's vendored tvm-ffi C API header,
//! pinned by sha256 (the header of FlashInfer 0.7.4's environment, as for the adapter's test).

use std::path::{Path, PathBuf};
use std::process::Command;

const TVM_FFI_C_API_SHA256: &str = "9c4010e4d6a321fb6749d3f8c5fba0d5b40ab504b3227b418d16aaadad47a6ca";
const DECODE: &str = include_str!("../../native/r5_moe/decode_layer.c");
const PREFILL: &str = include_str!("../../native/r5_moe/prefill_layer.c");
const CLAMP: &str = include_str!("../../native/r5_moe/clamp.h");
const MOE: &str = include_str!("../src/r5_native_moe.rs");
const MOE_PREFILL: &str = include_str!("../src/r5_native_moe_prefill.rs");
const DENSE: &str = include_str!("../src/r5_native_dense.rs");

#[test]
fn the_clamp_abi_test_compiles_with_werror_and_passes() {
    let engine = Path::new(env!("CARGO_MANIFEST_DIR"));
    let source = engine.join("../native/r5_moe/clamp_abi_test.c");
    let include = engine.join("../native/vendor/tvm_ffi/include");
    let bytes = std::fs::read(include.join("tvm/ffi/c_api.h")).expect("the vendored tvm-ffi C API header");
    assert_eq!(hy4_engine::mtp_head::sha256_hex(&bytes), TVM_FFI_C_API_SHA256, "the vendored tvm-ffi header changed");
    let work = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("p2-clamp-abi");
    std::fs::create_dir_all(&work).unwrap();
    std::fs::write(work.join("tvm_ffi_c_api.h"), "#include \"tvm/ffi/c_api.h\"\n").unwrap();
    let program = work.join("clamp-abi");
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
    assert!(compiled.status.success(), "clamp_abi_test.c does not compile:\n{}", String::from_utf8_lossy(&compiled.stderr));
    let run = Command::new(&program).output().expect("the clamp ABI test starts");
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success() && stdout.contains("HY4_MOE_CLAMP_ABI PASS"),
            "the clamp ABI test failed:\n{stdout}\n{}", String::from_utf8_lossy(&run.stderr));
}

#[test]
fn the_routed_experts_go_through_the_clamp_and_the_dense_and_shared_mlp_do_not() {
    assert!(CLAMP.contains("#define HY4_MOE_SWIGLU_LIMIT 10.0") && CLAMP.contains("#define HY4_MOE_TOPK 8"),
            "Hy4's swiglu_limit 10 and top-k 8");
    // The frozen decode layer (taken again from its source line, renamed) has one body for its eager and
    // route-status entries and no low-latency or quantized-input verify entry.
    assert_eq!(DECODE.matches("hy4_moe_clamp_masked(ops->activation_quant, ops->set_stream, stream, &gate, &act, &act_sf, &mask)").count(), 1,
               "the decode body clamps the routed experts");
    assert!(!DECODE.contains("r10_moe_decode_quantized") && !DECODE.contains("r10_moe_decode_ll"),
            "the decode layer has no quantized-input or low-latency verify entry (the engine refuses the former)");
    assert!(!DECODE.contains("ops->quantize(ops->activation_quant"), "no unclamped activation quantization left in decode");
    assert!(PREFILL.contains("hy4_moe_clamp_contig(ops->silu, ops->set_stream, stream, rank, rows->gate, rows->act,")
            && !PREFILL.contains("r10_silu_mul_quant("), "prefill clamps through SGLang's contiguous module");
    assert!(MOE.contains("module(dir, &manifest, \"libhy4_clamp_masked.so\")?") && MOE.contains("activation.symbol(b\"__tvm_ffi_run\\0\")?"),
            "decode loads the masked clamp module");
    assert!(MOE_PREFILL.contains("lib(\"libhy4_clamp_contig.so\")?") && MOE_PREFILL.contains("silu: activation.symbol(b\"__tvm_ffi_run\\0\")?"),
            "prefill loads the contiguous clamp module into the silu slot");
    // The shared experts and the dense layer keep the plain SwiGLU (SGLang: swiglu_limit None there).
    assert!(DENSE.contains("module(directory, &manifest, \"libactivation.so\")?"), "the dense / shared MLP is not clamped");
}
