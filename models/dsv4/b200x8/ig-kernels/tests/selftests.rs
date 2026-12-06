//! GPU kernel selftests as a cargo test gate (see scripts/check.sh).
//! Each wrapper runs a device-vs-host reference comparison implemented in
//! ig_kernels.cu. Needs a CUDA GPU; run serially (--test-threads=1).
//! `ig_no_cuda` (IG_NO_CUDA=1, CUDA-less sandbox) excludes this gate: the
//! CUDA symbols are declarations-only there and cannot link.
#![cfg(all(target_os = "linux", not(ig_no_cuda)))]

/// Every wrapper allocates device memory and launches kernels on the default
/// device. cargo runs #[test] functions in parallel by default, and concurrent
/// GPU work made q8_0/mmq/mhc_pre report false; serialise the GPU section here
/// so a plain `cargo test` is safe without --test-threads=1.
static SELFTEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn selftest_serial() -> std::sync::MutexGuard<'static, ()> {
    SELFTEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

macro_rules! selftest {
    ($name:ident) => {
        #[test]
        fn $name() {
            let _serial = selftest_serial();
            ig_kernels::selftest_reseed();
            assert!(ig_kernels::$name(), stringify!($name));
        }
    };
}

selftest!(gqa_selftest);
selftest!(sconv_selftest);
selftest!(q8_0_matmul_selftest);
// Decode lever B, site lm_head (IG_HEAD_PREQ8_REPACK): the split-plane head
// GEMM with the cp.async staging must be bit-identical to both shipped
// launches, and its plane emit must round-trip every block. Its own entry so a
// lease can run just this gate.
selftest!(q8_0_preq8_repack_selftest);
selftest!(mmq_selftest);
selftest!(mmq_grouped_selftest);
selftest!(mmq_mxfp4_selftest);
selftest!(router_selftest);
selftest!(hash_topk_selftest);
selftest!(moe_selftest);
selftest!(glue_selftest);
selftest!(mla_selftest);
selftest!(idx_selftest);
selftest!(idx_topk_radix_selftest);
selftest!(idx_devpath_selftest);
selftest!(route_p1_selftest);
selftest!(comp_paged_selftest);
selftest!(comp_prefill_selftest);
selftest!(comp_postprocess_selftest);
selftest!(comp_chain_selftest);
selftest!(fmha_selftest);
selftest!(mhc_pre_selftest);
selftest!(mhc_post_selftest);
// WP4 (IG_PREFILL_HC_SEED_ROWS): the prefill hc-pool seed fold, arm A (the
// shipped per-(row, slot) copy schedule) against arm B (one launch), whole-pool
// memcmp plus a corruption control that must fail the comparison.
selftest!(mhc_pool_seed_selftest);
selftest!(dsv4_selftest);
selftest!(wing23_fuse_selftest);
selftest!(fuse_ew_selftest);
selftest!(paged_kv_selftest);
selftest!(norm_fuse_selftest);

/// S3 domain timing probe: runs each existing device-vs-host selftest `iters`
/// times and prints one row per domain. This includes the host reference
/// computation and the host<->device transfers, so the number is a self-check
/// round-trip time rather than a pure kernel latency; it is comparable
/// run-to-run and branch-to-branch for the same shapes. Set
/// IG_DOMAIN_TIMING_ITERS to change the iteration count (default 20).
#[test]
fn domain_timings() {
    let _serial = selftest_serial();
    let iters: u32 = std::env::var("IG_DOMAIN_TIMING_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    let cases: [(&str, fn() -> bool); 24] = [
        ("gqa", ig_kernels::gqa_selftest),
        ("sconv", ig_kernels::sconv_selftest),
        ("q8_0_matmul", ig_kernels::q8_0_matmul_selftest),
        ("mmq", ig_kernels::mmq_selftest),
        ("mmq_grouped", ig_kernels::mmq_grouped_selftest),
        ("mmq_mxfp4", ig_kernels::mmq_mxfp4_selftest),
        ("router", ig_kernels::router_selftest),
        ("hash_topk", ig_kernels::hash_topk_selftest),
        ("moe", ig_kernels::moe_selftest),
        ("glue", ig_kernels::glue_selftest),
        ("mla", ig_kernels::mla_selftest),
        ("idx", ig_kernels::idx_selftest),
        ("idx_topk_radix", ig_kernels::idx_topk_radix_selftest),
        ("idx_devpath", ig_kernels::idx_devpath_selftest),
        ("route_p1", ig_kernels::route_p1_selftest),
        ("comp_paged", ig_kernels::comp_paged_selftest),
        ("comp_prefill", ig_kernels::comp_prefill_selftest),
        ("comp_postprocess", ig_kernels::comp_postprocess_selftest),
        ("comp_chain", ig_kernels::comp_chain_selftest),
        ("fmha", ig_kernels::fmha_selftest),
        ("mhc_pre", ig_kernels::mhc_pre_selftest),
        ("mhc_post", ig_kernels::mhc_post_selftest),
        ("dsv4", ig_kernels::dsv4_selftest),
        ("paged_kv", ig_kernels::paged_kv_selftest),
    ];
    for (name, f) in cases {
        ig_kernels::selftest_reseed();
        let t0 = std::time::Instant::now();
        let mut ok = true;
        for _ in 0..iters {
            ok &= f();
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        println!(
            "ig-domain-timing name={} iters={} ok={} ms_per_iter={:.4}",
            name, iters, ok, ms
        );
    }
}
