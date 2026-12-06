//! ROUTE-E0: default-off lane driver for the expert-shape DeepGEMM route.
//!
//! Minimum first step of the B-16.2 adoption route: run one expert-shaped
//! masked GEMM and one expert-shaped m-grouped contiguous GEMM through the
//! *existing* W-D DeepGEMM C ABI, with MXFP4 weights and MXFP8 activations.
//!
//! Default OFF. Everything here is behind DS_GEMM_EXPERT_ROUTE=1; with the
//! switch unset the binary prints one SKIP line and exits 0 without touching
//! CUDA, the C ABI or any configuration. The engine default expert path
//! (moe_pair_swiglu(_grouped) in real/dsv4.rs) is not referenced at all.
//!
//! Modes (all behind the switch):
//!   --selfcheck        CPU-only plan/alignment/container check
//!   (default)          expert-shape device gate (needs a GPU)
//!   --paired-plan      print the paired A/B plan (CPU-only, no device)
//!   --paired-dump N    print N bit patterns of the shared value source
//!   --paired           paired device A/B (see PAIRED STATUS below)
//! PACKAGE_ROOT = argv[1] or $DG_CABI_PKG (installed DeepGEMM include layout).
//!
//! PAIRED STATUS: the paired arm is specified as follows -- the
//! same batch of tensors, the same shape, the same cell, each side timed by its
//! own segment timer, reported side by side with no ratio. The plan and the
//! value-source dump are implemented and checkable on the host; the device
//! measurement is NOT wired, so --paired says so loudly and exits 3 instead of
//! printing a verdict that was never measured.
//!
//! English-only code (gate: scripts/check-code-english.sh).

const SWITCH: &str = "DS_GEMM_EXPERT_ROUTE";

/// The three arms of the paired device-level A/B.
const PAIRED_ARMS: [&str; 3] = ["deepgemm_mxfp8_mxfp4", "mmq_mxfp4_grouped", "mmq_q8_0_grouped"];
/// Geometry of the paired A/B, shared by the plan and the buffer accounting.
const PAIRED_WORLD: u64 = 8;
const PAIRED_LOCAL_EXPERTS: u64 = 32;
const PAIRED_MASKED_M: u64 = 128;
const PAIRED_CONTIGUOUS_M: u64 = 4096;
const PAIRED_N_EMBD: u64 = 4096;
const PAIRED_N_FF: u64 = 2048;
const PAIRED_ROWS_PER_EXPERT: u64 = 8;
const PAIRED_VALID_ROWS: u64 = PAIRED_LOCAL_EXPERTS * PAIRED_ROWS_PER_EXPERT;

/// Exact buffer and CSR accounting for the mmq side of the paired A/B, derived
/// from the geometry above rather than guessed. Byte sizes are the ones the
/// mmq grouped entry points take; the WEIGHT container is the one piece this
/// lane does not build (see --paired): its layout belongs to ig_mmq.cu and is
/// produced by the engine weight loader, and inventing a copy here would be a
/// new container format, which the ticket forbids.
fn paired_mmq_buffers_json() -> String {
    // MXFP4 weight slab for one local expert: n_ff rows x n_embd cols, 17 B/32.
    let w_mxfp4_bytes = PAIRED_N_FF * PAIRED_N_EMBD * 17 / 32;
    // Q8_0 weight slab for one local expert: n_ff rows x n_embd cols, 34 B/32.
    let w_q8_0_bytes = PAIRED_N_FF * PAIRED_N_EMBD * 34 / 32;
    format!(
        "{{\"weight_container\":\"engine-owned (ig_mmq.cu layout)\",\"w_mxfp4_bytes_per_expert\":{w_mxfp4_bytes},\"w_q8_0_bytes_per_expert\":{w_q8_0_bytes},\"local_experts\":{PAIRED_LOCAL_EXPERTS},\"ids_src1_inv_rows\":{PAIRED_MASKED_M},\"ids_dst_rows\":{PAIRED_MASKED_M},\"expert_bounds_entries\":{},\"out_rows\":{PAIRED_MASKED_M},\"out_cols\":{PAIRED_N_FF},\"valid_rows\":{PAIRED_VALID_ROWS},\"uniform_csr\":true}}",
        PAIRED_LOCAL_EXPERTS + 1
    )
}

/// The result.json.paired_delta schema written when the device arm runs.
fn paired_delta_schema_json() -> String {
    "{\"paired_delta\":{\"per_case\":[{\"case\":\"string\",\"deepgemm_warm_ms\":0.0,\"mmq_mxfp4_warm_ms\":0.0,\"mmq_q8_0_warm_ms\":0.0,\"deepgemm_padded_tflops\":0.0,\"mmq_mxfp4_padded_tflops\":0.0,\"mmq_q8_0_padded_tflops\":0.0,\"delta_ms_mxfp4\":0.0,\"delta_ms_q8_0\":0.0,\"timing_convention\":\"each side own segment timing; cold and warm separate\",\"ratio_withheld\":true,\"ratio_withheld_reason\":\"different conventions: host launcher plus DeepJIT cold compile vs direct kernel launch\"}],\"same_batch\":true,\"same_shape\":true,\"same_cell\":true}}".to_string()
}


/// Bit-for-bit twin of dg_expert::value_at in dg_expert_container.h. The same
/// (seed, group, row, col) yields the same value on both sides, which is what
/// makes "the two arms see the SAME batch of tensors" a checked fact:
/// `dg_expert_plan_check --dump-values N` and `--paired-dump N` must diff clean.
fn value_at(seed: u64, g: u64, row: u64, col: u64) -> f32 {
    let mut x = seed
        ^ g.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ row.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ col.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x % 2_000_001) as f64 / 1_000_000.0 - 1.0) as f32
}

/// Probe points, in lockstep with dg_expert_plan_check_main.cpp dump_values().
fn dump_values(n: usize) {
    for i in 0..n {
        let seed = 0xA0u64 + (i % 3) as u64;
        let g = (i % 7) as u64;
        let row = (i / 3) as u64;
        let col = i as u64 * 37 + 11;
        println!("{:08x}", value_at(seed, g, row, col).to_bits());
    }
}

/// The paired A/B plan: shapes, arms and the paired measurement
/// convention. CPU-only, so it is a build-leg artifact too.
fn paired_plan() {
    let arms = PAIRED_ARMS
        .iter()
        .map(|a| format!("\"{a}\""))
        .collect::<Vec<_>>()
        .join(",");
    println!(
        "{{\"paired\":\"plan\",\"world\":8,\"local_experts\":32,\"masked_m\":128,\"contiguous_m\":4096,\"n_embd\":4096,\"n_ff_exp\":2048,\"arms\":[{}],\"same_batch\":\"value_at twin, seeds 0xA0/0xB0, diffed by --paired-dump\",\"timing\":\"each side keeps its own segment timing; cold and warm listed separately\",\"ratio_withheld\":true,\"ratio_withheld_reason\":\"different conventions: DeepGEMM goes through a host launcher plus DeepJIT cold compile, mmq goes through the existing direct kernel launch\",\"device_measured\":false}}",
        arms
    );
    println!(
        "{{\"paired\":\"buffers\",\"mmq\":{},\"delta_schema\":{}}}",
        paired_mmq_buffers_json(),
        paired_delta_schema_json()
    );
}

/// Paired A/B wiring rehearsal. This mode exists to
/// prove the plumbing in a short lease -- the event ring can be created, recorded
/// and read back, and the paired_delta document can be written -- while making NO
/// performance claim. The document carries performance_claim false and keeps
/// ratio_withheld, so a rehearsal can never be mistaken for the measurement.
fn paired_rehearsal() -> i32 {
    const ITERS: i32 = 5;
    const ROWS: i32 = 2048;
    const COLS: i32 = 4096;
    let provenance =
        std::env::var("DG_PAIRED_PROVENANCE").unwrap_or_else(|_| "unset".to_string());
    let path = std::env::var("DG_PAIRED_DELTA_OUT")
        .unwrap_or_else(|_| "paired_delta.json".to_string());
    #[cfg(all(target_os = "linux", ig_fp8_gemm))]
    {
        let events = match ig_kernels::deepgemm_abi::expert_event_rehearsal(ITERS) {
            Ok(events) => events,
            Err(err) => {
                println!("{{\"paired\":\"rehearsal\",\"verdict\":\"FAIL\",\"error\":\"{err}\"}}");
                return 1;
            }
        };
        println!("{{\"paired\":\"rehearsal\",\"iters\":{ITERS},\"events\":{events}}}");
        let mmq = ig_kernels::deepgemm_abi::expert_slab_md5(0, ROWS, COLS)
            .unwrap_or_else(|e| format!("ERR:{e}"));
        let dg = ig_kernels::deepgemm_abi::expert_slab_md5(1, ROWS, COLS)
            .unwrap_or_else(|e| format!("ERR:{e}"));
        let doc = format!(
            "{{\"paired_delta\":{{\"rehearsal\":true,\"device_measured\":true,\"performance_claim\":false,\"per_case\":[],\"arms\":[\"deepgemm_mxfp8_mxfp4\",\"mmq_mxfp4_grouped\",\"mmq_q8_0_grouped\"],\"ratio_withheld\":true,\"ratio_withheld_reason\":\"wiring rehearsal only: no performance measurement was taken, and the arms keep different timing conventions\"}},\"provenance\":{{\"source\":\"{provenance}\",\"mmq_mxfp4_slab_md5\":\"{mmq}\",\"deepgemm_mxfp4_slab_md5\":\"{dg}\",\"rows\":{ROWS},\"cols\":{COLS}}}}}",
        );
        match std::fs::write(&path, doc) {
            Ok(()) => {
                let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                println!("{{\"paired\":\"delta_written\",\"path\":\"{path}\",\"bytes\":{bytes}}}");
                0
            }
            Err(err) => {
                println!("{{\"paired\":\"delta_write_failed\",\"error\":\"{err}\"}}");
                1
            }
        }
    }
    #[cfg(not(all(target_os = "linux", ig_fp8_gemm)))]
    {
        println!("{{\"paired\":\"rehearsal\",\"verdict\":\"SKIP\",\"reason\":\"built without IG_FP8_GEMM=1\"}}");
        0
    }
}

/// Paired A/B input double-proof (parent item vi): the md5 of the weight slab
/// each arm consumes, both built from the same fp32 source, plus the RFC 1321
/// known-answer test so the digest implementation is not merely self-consistent.
/// CPU-only, so it also runs in the build leg.
fn paired_slabs() -> i32 {
    const ROWS: i32 = 2048;   /* one local expert: n_ff_exp */
    const COLS: i32 = 4096;   /* n_embd                    */
    #[cfg(all(target_os = "linux", ig_fp8_gemm))]
    {
        let kat = ig_kernels::deepgemm_abi::expert_slab_md5(2, 0, 0);
        let mmq = ig_kernels::deepgemm_abi::expert_slab_md5(0, ROWS, COLS);
        let dg = ig_kernels::deepgemm_abi::expert_slab_md5(1, ROWS, COLS);
        match (kat, mmq, dg) {
            (Ok(kat), Ok(mmq), Ok(dg)) => {
                println!(
                    "{{\"paired\":\"slabs\",\"source\":\"value_at seed 0xB0\",\"rows\":{ROWS},\"cols\":{COLS},\"rfc1321_kat\":\"{kat}\",\"mmq_mxfp4_md5\":\"{mmq}\",\"deepgemm_mxfp4_md5\":\"{dg}\",\"device_measured\":false}}"
                );
                0
            }
            (a, b, c) => {
                let e = a.err().or(b.err()).or(c.err()).unwrap_or_default();
                println!("{{\"paired\":\"slabs\",\"verdict\":\"FAIL\",\"error\":\"{e}\"}}");
                1
            }
        }
    }
    #[cfg(not(all(target_os = "linux", ig_fp8_gemm)))]
    {
        println!(
            "{{\"paired\":\"slabs\",\"verdict\":\"SKIP\",\"reason\":\"built without IG_FP8_GEMM=1\"}}"
        );
        0
    }
}

/// Device paired arm: run both mmq arms on the one fp32 source with their own
/// timing, and print each arm slab digest ON THE MACHINE. This is the measurement
/// half of the paired A/B; the DeepGEMM arm keeps its own segment timer inside
/// dg_expert_gate and the payload lists the two side by side with the ratio
/// withheld. Cell: one local expert, 256 compact rows over n_embd 4096.
#[cfg(all(target_os = "linux", ig_fp8_gemm))]
fn paired_device() -> i32 {
    use ig_kernels::{sync, DeviceBuf};
    const ROWS: i32 = 2048;
    const COLS: i32 = 4096;
    const N_TOK: u32 = 256;
    const N_EXPERT: u32 = 1;
    const N_USED: u32 = 1;
    const ITERS: usize = 5;

    extern "C" {
        fn dg_expert_pack_slab(which: i32, rows: i32, cols: i32, out: *mut u8, bytes: i64)
            -> i64;
    }

    let mx_bytes = (ROWS as usize) * (COLS as usize / 32) * 17;
    let q8_bytes = (ROWS as usize) * (COLS as usize / 32) * 34;
    let mut w_mx = vec![0u8; mx_bytes];
    let mut w_q8 = vec![0u8; q8_bytes];
    let n_mx = unsafe { dg_expert_pack_slab(0, ROWS, COLS, w_mx.as_mut_ptr(), mx_bytes as i64) };
    let n_q8 = unsafe { dg_expert_pack_slab(2, ROWS, COLS, w_q8.as_mut_ptr(), q8_bytes as i64) };
    if n_mx != mx_bytes as i64 || n_q8 != q8_bytes as i64 {
        println!("{{\"paired\":\"device\",\"verdict\":\"NOT_WIRED\",\"blocker\":\"slab packer returned {n_mx}/{n_q8}, expected {mx_bytes}/{q8_bytes}\"}}");
        return 3;
    }
    let md5_mx = ig_kernels::deepgemm_abi::expert_slab_md5(0, ROWS, COLS)
        .unwrap_or_else(|e| format!("ERR:{e}"));
    let md5_q8 = ig_kernels::deepgemm_abi::expert_slab_md5(4, ROWS, COLS)
        .unwrap_or_else(|e| format!("ERR:{e}"));
    let mut act = vec![0f32; (N_TOK as usize) * (COLS as usize)];
    for r in 0..N_TOK as u64 {
        for c in 0..COLS as u64 {
            act[(r as usize) * (COLS as usize) + (c as usize)] = value_at(0xA0, 0, r, c);
        }
    }
    let act_bytes: Vec<u8> = act.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ids: Vec<i32> = (0..N_TOK as i32).collect();
    let ids_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bounds: Vec<i32> = vec![0, N_TOK as i32];
    let bounds_bytes: Vec<u8> = bounds.iter().flat_map(|v| v.to_le_bytes()).collect();
    macro_rules! up {
        ($buf:expr, $what:expr) => {
            match DeviceBuf::from_bytes($buf) {
                Ok(b) => b,
                Err(e) => {
                    println!("{{\"paired\":\"device\",\"verdict\":\"NOT_WIRED\",\"blocker\":\"{} upload failed: {e}\"}}", $what);
                    return 3;
                }
            }
        };
    }
    let d_w_mx = up!(&w_mx, "mx weight");
    let d_w_q8 = up!(&w_q8, "q8 weight");
    let d_x = up!(&act_bytes, "activation");
    let d_inv = up!(&ids_bytes, "ids");
    let d_dst = up!(&ids_bytes, "ids");
    let d_bnd = up!(&bounds_bytes, "bounds");
    let mut d_out = match DeviceBuf::alloc((N_TOK as usize) * (ROWS as usize) * 4) {
        Ok(b) => b,
        Err(e) => {
            println!("{{\"paired\":\"device\",\"verdict\":\"NOT_WIRED\",\"blocker\":\"output alloc failed: {e}\"}}");
            return 3;
        }
    };
    let mut cases = String::new();
    for arm in 0..2 {
        let name = if arm == 0 { "mmq_mxfp4_grouped" } else { "mmq_q8_0_grouped" };
        let w = if arm == 0 { &d_w_mx } else { &d_w_q8 };
        let mut cold_ms = -1.0f64;
        let mut warm: Vec<f64> = Vec::new();
        for i in 0..=ITERS {
            let _ = sync();
            let t0 = std::time::Instant::now();
            let ok = if arm == 0 {
                ig_kernels::mmq_mxfp4_grouped_at_j(&mut d_out, 0, w, 0, &d_x, 0, &d_inv, &d_dst, &d_bnd, COLS as u32, ROWS as u32, N_TOK, N_USED, N_EXPERT, N_TOK, N_TOK, 0)
            } else {
                ig_kernels::mmq_q8_0_grouped_at_j(&mut d_out, 0, w, 0, &d_x, 0, &d_inv, &d_dst, &d_bnd, COLS as u32, ROWS as u32, N_TOK, N_USED, N_EXPERT, N_TOK, N_TOK, 0)
            };
            if !ok {
                println!("{{\"paired\":\"device\",\"verdict\":\"NOT_WIRED\",\"blocker\":\"{name} refused the call (arg or scratch)\"}}");
                return 3;
            }
            let _ = sync();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if i == 0 {
                cold_ms = ms;
            } else {
                warm.push(ms);
            }
        }
        warm.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let warm_ms = if warm.is_empty() { -1.0 } else { warm[warm.len() / 2] };
        if !cases.is_empty() {
            cases.push(',');
        }
        cases.push_str(&format!("{{\"case\":\"{name}\",\"cold_ms\":{cold_ms:.6},\"warm_ms\":{warm_ms:.6},\"iters\":{ITERS}}}"));
    }
    println!("{{\"paired\":\"device\",\"mmq_mxfp4_slab_md5\":\"{md5_mx}\",\"mmq_q8_0_slab_md5\":\"{md5_q8}\",\"rows\":{ROWS},\"cols\":{COLS},\"n_tok\":{N_TOK},\"n_expert\":{N_EXPERT},\"cases\":[{cases}],\"ratio_withheld\":true,\"ratio_withheld_reason\":\"each arm keeps its own segment timer; the two are listed side by side\"}}");
    0
}

/// Device paired arm when the FP8 ABI is not linked.
#[cfg(not(all(target_os = "linux", ig_fp8_gemm)))]
fn paired_device() -> i32 {
    println!(
        "{{\"paired\":\"NOT_WIRED\",\"device_measured\":false,\"verdict\":\"NOT_MEASURED\",\"blocker\":\"mmq weight container has no reusable public builder: its layout belongs to ig_mmq.cu and is produced by the engine weight loader, and writing another copy here would be a new container format\",\"wired\":\"timing harness, sync points, buffer/CSR accounting and paired_delta schema are in --paired-plan\",\"reason\":\"the paired device A/B is specified and its device measurement is not implemented; --paired-plan gives the agreed shape, the buffer plan and the delta schema\"}}"
    );
    3
}

#[cfg(all(target_os = "linux", ig_fp8_gemm))]
fn run_lane(selfcheck: bool, pkg: &str) -> i32 {
    if selfcheck {
        return match ig_kernels::deepgemm_abi::expert_plan_check(true) {
            Ok(()) => 0,
            Err(err) => {
                println!(r#"{{"lane":"expert-gemm-route","enabled":1,"mode":"selfcheck","verdict":"FAIL","error":"{}"}}"#, err.replace('"', "'"));
                1
            }
        };
    }
    match ig_kernels::deepgemm_abi::expert_gate(pkg, true) {
        Ok(()) => 0,
        Err(err) => {
            println!(r#"{{"lane":"expert-gemm-route","enabled":1,"mode":"gate","verdict":"FAIL","error":"{}"}}"#, err.replace('"', "'"));
            1
        }
    }
}

/// True when this build actually carries the DeepGEMM C ABI. Without it the
/// lane only reports SKIP; it must not be mistaken for a failed gate.
#[cfg(all(target_os = "linux", ig_fp8_gemm))]
fn lane_linked() -> bool {
    true
}

#[cfg(not(all(target_os = "linux", ig_fp8_gemm)))]
fn lane_linked() -> bool {
    false
}

#[cfg(not(all(target_os = "linux", ig_fp8_gemm)))]
fn run_lane(_selfcheck: bool, _pkg: &str) -> i32 {
    println!(r#"{{"lane":"expert-gemm-route","enabled":1,"verdict":"SKIP","reason":"built without IG_FP8_GEMM=1: the DeepGEMM C ABI is not linked"}}"#);
    0
}

fn main() {
    let mut selfcheck = false;
    let mut paired = false;
    let mut paired_plan_flag = false;
    let mut paired_slabs_flag = false;
    let mut paired_rehearsal_flag = false;
    let mut dump: Option<usize> = None;
    let mut pkg: Option<String> = None;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--selfcheck" => selfcheck = true,
            "--paired" => paired = true,
            "--paired-plan" => paired_plan_flag = true,
            "--paired-slabs" => paired_slabs_flag = true,
            "--paired-rehearsal" => paired_rehearsal_flag = true,
            "--paired-dump" => {
                if i + 1 < args.len() {
                    dump = args[i + 1].parse::<usize>().ok();
                    i += 1;
                }
            }
            other => {
                if !other.starts_with("--") {
                    pkg = Some(other.to_string());
                }
            }
        }
        i += 1;
    }
    if pkg.is_none() {
        pkg = std::env::var("DG_CABI_PKG").ok();
    }

    if std::env::var(SWITCH).as_deref() != Ok("1") {
        // Default-off evidence: one line, nothing else touched. No CUDA call,
        // no C ABI entry point, no engine path.
        println!(r#"{{"lane":"expert-gemm-route","switch":"DS_GEMM_EXPERT_ROUTE","enabled":0,"verdict":"SKIP","reason":"switch unset or != 1"}}"#);
        std::process::exit(0);
    }

    // CPU-only modes: no device, no C ABI.
    if let Some(n) = dump {
        dump_values(n);
        std::process::exit(0);
    }
    if paired_plan_flag {
        paired_plan();
        std::process::exit(0);
    }
    if paired_rehearsal_flag {
        std::process::exit(paired_rehearsal());
    }
    if paired_slabs_flag {
        std::process::exit(paired_slabs());
    }
    if paired {
        std::process::exit(paired_device());
    }

    let root = pkg.unwrap_or_default();
    if lane_linked() && !selfcheck && root.is_empty() {
        println!(r#"{{"lane":"expert-gemm-route","enabled":1,"verdict":"FAIL","stage":"arg","error":"package root missing (argv[1] or DG_CABI_PKG)"}}"#);
        std::process::exit(2);
    }
    std::process::exit(run_lane(selfcheck, &root));
}
