//! The prefill MoE workspace bound.
//!
//! A DeepEP prefill round whose expert-aligned rows exceed one rank's workspace (69,632 rows) runs
//! in a block `native/r5_moe/prefill_layer.c` allocates for it; when that allocation fails the step
//! fails and the runtime is poisoned. The scheduler keeps every step within the launch's machine
//! step rows (8 x 1,024 by default, `serve_scheduler::MACHINE_STEP_ROWS`, unit-tested in
//! `serve_scheduler/tests.rs`), so no routing reaches that path there; a launch of more (DFly2's
//! 16,384) holds the largest block in its startup bound (`serve_scheduler::overflow_rows`,
//! `capacity::cache_upper_bound`), so the allocation fits any round. Here:
//!
//!  1. the layer's overflow round, compiled with -Wall -Wextra -Werror against a stand-in CUDA
//!     driver API and run on the CPU (`prefill_overflow_test.c`): the block holds exactly the
//!     round's rows, a failed allocation prints one `HY4_PREFILL_GROUPED_OVERFLOW_FAILED` line and
//!     fails with stage 10, a successful one frees its block after the stream sync;
//!  2. the service plans every step with the census-bound budget and says the bound at start, and a
//!     failed forward names its step in the fatal line.

use std::path::{Path, PathBuf};
use std::process::Command;

const TVM_FFI_C_API_SHA256: &str = "9c4010e4d6a321fb6749d3f8c5fba0d5b40ab504b3227b418d16aaadad47a6ca";
const SERVICE: &str = include_str!("../src/capacity_service.rs");
const MOE: &str = include_str!("../src/r5_native_moe.rs");
const RUNTIME: &str = include_str!("../src/capacity_forward.rs");
const POOLED_PLAN: &str = include_str!("../src/cp_plan.rs");

#[test]
fn a_failed_overflow_allocation_prints_one_line_and_fails_the_round() {
    let engine = Path::new(env!("CARGO_MANIFEST_DIR"));
    let native = engine.join("../native/r5_moe");
    let include = engine.join("../native/vendor/tvm_ffi/include");
    let bytes = std::fs::read(include.join("tvm/ffi/c_api.h")).expect("the vendored tvm-ffi C API header");
    assert_eq!(hy4_engine::mtp_head::sha256_hex(&bytes), TVM_FFI_C_API_SHA256, "the vendored tvm-ffi header changed");
    let work = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("p3-prefill-overflow");
    std::fs::create_dir_all(&work).unwrap();
    std::fs::write(work.join("tvm_ffi_c_api.h"), "#include \"tvm/ffi/c_api.h\"\n").unwrap();
    // The layer includes <cuda.h>: the stand-in declarations take its place.
    std::fs::write(work.join("cuda.h"), "#include \"prefill_overflow_test_cuda.h\"\n").unwrap();
    let program = work.join("prefill-overflow");
    let compiler = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let compiled = Command::new(&compiler)
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-DHY4_CAPACITY_INPUT_TOKENS=4096"])
        .arg(format!("-I{}", work.display()))
        .arg(format!("-I{}", native.display()))
        .arg(format!("-I{}", include.display()))
        .arg(native.join("prefill_overflow_test.c"))
        .arg("-o")
        .arg(&program)
        .output()
        .unwrap_or_else(|e| panic!("the C compiler {compiler} did not start: {e}"));
    assert!(compiled.status.success(), "prefill_overflow_test.c does not compile:\n{}", String::from_utf8_lossy(&compiled.stderr));
    let run = Command::new(&program).output().expect("the prefill overflow test starts");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success() && stdout.contains("HY4_PREFILL_OVERFLOW_TEST PASS bytes=2004902400"),
            "the prefill overflow test failed:\n{stdout}\n{stderr}");
    // 69,760 rows x 28,740 B; the existing overflow line first (at most four per process), then
    // the failure line of each failed allocation, none for the round that ran.
    let overflow = "HY4_PREFILL_GROUPED_OVERFLOW rank=3 rows=69760 workspace=69632";
    let want = [
        overflow,
        "HY4_PREFILL_GROUPED_OVERFLOW_FAILED rank=3 ticket=77 rows=69760 workspace=69632 bytes=2004902400 free=1234567 total=191503007744 status=2",
        overflow,
        "HY4_PREFILL_GROUPED_OVERFLOW_FAILED rank=3 ticket=78 rows=69760 workspace=69632 bytes=2004902400 free=-1 total=-1 status=2",
        overflow,
    ];
    assert_eq!(stderr.lines().collect::<Vec<_>>(), want, "the overflow lines");
}

#[test]
fn the_service_plans_every_step_within_the_census_bound_and_names_a_failed_step() {
    assert!(SERVICE.contains("None => scheduler.plan_in(phase, census).map_err(error)?,")
            && SERVICE.contains("_ => scheduler.plan_in(phase, census).map_err(error)?,")
            && !SERVICE.contains("scheduler.plan(phase)"),
            "every served step is planned with the step census, which bounds the rows of all ranks");
    // Pooled prefill (off by default): a pooled step's rows come from the pooled planner, whose budget of a rank
    // is at most an eighth of the machine step rows the scheduler plans with.
    assert!(SERVICE.contains("scheduler.plan_pooled(&takes).map_err(error)?")
            && SERVICE.contains("machine_rows: scheduler.step_rows(),")
            && POOLED_PLAN.contains("let budget = input.chunk_rows.min(input.machine_rows / CP_RANKS);"),
            "a pooled step stays within the machine step rows");
    assert!(SERVICE.contains("crate::serve_scheduler::prefill_bound_reserved(")
            && SERVICE.contains("crate::serve_scheduler::overflow_rows(step_rows),\n    )")
            && SERVICE.contains("\"capacity-service: rank {} prefill_rows chunk_rows={} least_extend_rows={} step_rows<={} worst_grouped_rows={} workspace_rows={} machine_step_rows={} overflow_rows={}\""),
            "every rank checks the configuration's worst case at start, with the overflow block its bound holds, and says it");
    assert!(RUNTIME.contains("+ crate::serve_scheduler::overflow_reserve_bytes(options.step_rows as usize)")
            && SERVICE.contains("scheduler.set_step_rows(options.step_rows as usize).map_err(error)?;"),
            "the startup bound holds the overflow block of the machine step rows the scheduler plans with");
    assert!(SERVICE.contains(".map_err(|e| error(format!(\"step {} rank {} failed: {e}\", plan.epoch, options.rank)))?;"),
            "a failed forward names its step and rank in CAPACITY_WORKER_FATAL");
    assert!(MOE.contains("budget::NORMAL_GROUPED == crate::serve_scheduler::PREFILL_WORKSPACE_ROWS")
            && MOE.contains("format!(\" (overflow workspace, ticket {})\", self.sequence)"),
            "the scheduler's workspace is the MoE ledger's, and a stage-10 error names the layer's ticket");
}
