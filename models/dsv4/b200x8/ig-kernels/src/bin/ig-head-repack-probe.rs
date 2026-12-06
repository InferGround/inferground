//! Decode lever B, site lm_head: single-call probe for the repacked q8_0 head
//! GEMM with the multi-stage cp.async load path.
//!
//! Preregistered thresholds (decode lever B, site lm_head): baseline 349.4 us /
//! 1610 GB/s; CONTINUE at <= 200 us (>= 2.8
//! TB/s), TARGET at 118.7 us (4353 GB/s), FALSIFY at >= 281 us (<= 2.0 TB/s).
//! The probe prints exactly one JSON line with the measured single-call median
//! for both bodies at the head shape, the derived GB/s, the bit-equality of the
//! two outputs, and the verdict implied by those thresholds.
//!
//! The weights are synthetic (deterministic q8_0 blocks) because the question is
//! the byte rate, not a value: the two bodies read the same values, so the
//! equality check below is a real check of the staging, and the timing is a real
//! measurement of the load path.
//!
//! Modes:
//!   (default)    head-shape single-call probe (needs a GPU)
//!   --selftest   only the device equality gate (bit identity vs both shipped
//!                launches plus the plane audit), no big allocation
//!
//! Switch: IG_HEAD_PREQ8_REPACK=1 (default OFF). Unset prints one SKIP line and
//! exits 0 without touching CUDA.
//!
//! English-only code (gate: scripts/check-code-english.sh).

const SWITCH: &str = "IG_HEAD_PREQ8_REPACK";
/// Head shape: K = 4096, N = 129280, M = 8 (the shipped W4 head call).
const HEAD_ROWS: u32 = 129280;
const HEAD_IN_DIM: u32 = 4096;
const HEAD_TOK: u32 = 8;
/// 562.63 MB of q8_0 weights (34 B per block), the byte count the baseline
/// single call moves (349445 ns / 1610 GB/s).
const fn head_weight_bytes(rows: u32, in_dim: u32) -> u64 {
    (rows as u64) * (in_dim as u64 / 32) * 34
}

/// The probe body. Compiled in every build (so a declarations-only
/// `cargo check` type-checks it); only `main` decides whether it runs, and a
/// IG_NO_CUDA build never reaches it.
#[allow(dead_code)]
fn probe_main() {
    if std::env::var(SWITCH).ok().as_deref() != Some("1") {
        println!(
            "SKIP head-repack-probe: {SWITCH} unset (default off; this lane only measures the repacked body)"
        );
        return;
    }
    let selftest_only = std::env::args().any(|a| a == "--selftest");
    let gate = ig_kernels::q8_0_preq8_repack_selftest();
    if selftest_only {
        println!(
            "{{\"probe\":\"head_preq8_repack\",\"mode\":\"selftest\",\"device_gate\":{},\"verdict\":\"{}\"}}",
            gate,
            if gate { "PASS" } else { "FAIL" }
        );
        std::process::exit(if gate { 0 } else { 1 });
    }

    let rows = HEAD_ROWS;
    let in_dim = HEAD_IN_DIM;
    let tok = HEAD_TOK;
    let blocks = in_dim / 32;
    let w_bytes = head_weight_bytes(rows, in_dim);

    // Deterministic q8_0 source: finite positive fp16 scales (exponent 1..=20)
    // and random int8 payloads. The values are irrelevant to the byte rate and
    // identical for both bodies, so equality below is a real check.
    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut src = vec![0u8; w_bytes as usize];
    for blk in src.chunks_exact_mut(34) {
        let exp = 1 + (next() % 20) as u16;
        let man = (next() & 0x3ff) as u16;
        let bits = (exp << 10) | man;
        blk[0..2].copy_from_slice(&bits.to_le_bytes());
        for b in blk[2..].iter_mut() {
            *b = (next() & 0xff) as u8;
        }
    }

    let t0 = std::time::Instant::now();
    let planes = match ig_kernels::q8_0_repack_planes(&src, rows, blocks) {
        Ok(Some(p)) => p,
        Ok(None) => {
            println!("{{\"probe\":\"head_preq8_repack\",\"verdict\":\"FAIL\",\"why\":\"shape refused\"}}");
            std::process::exit(1);
        }
        Err(e) => {
            println!("{{\"probe\":\"head_preq8_repack\",\"verdict\":\"FAIL\",\"why\":\"{e}\"}}");
            std::process::exit(1);
        }
    };
    let repack_ms = t0.elapsed().as_secs_f64() * 1e3;
    let audit = planes.audit;
    let w = match ig_kernels::DeviceBuf::from_bytes(&src) {
        Ok(b) => b,
        Err(e) => {
            println!("{{\"probe\":\"head_preq8_repack\",\"verdict\":\"FAIL\",\"why\":\"{e}\"}}");
            std::process::exit(1);
        }
    };
    drop(src);

    // Activations: the same f32 rows through the shipped q8_0 quantizer, so the
    // two bodies see one (xq, xscale) lane.
    let mut x = vec![0f32; (tok as usize) * (in_dim as usize)];
    for v in x.iter_mut() {
        *v = ((next() % 2000) as f32 - 1000.0) / 997.0;
    }
    let xd = ig_kernels::DeviceBuf::from_f32(&x).expect("x upload");
    let mut xq = ig_kernels::DeviceBuf::alloc((tok as usize) * (in_dim as usize)).expect("xq alloc");
    let mut xscale =
        ig_kernels::DeviceBuf::alloc((tok as usize) * (blocks as usize) * 4).expect("xs alloc");
    ig_kernels::q8_0_quantize(&mut xq, &mut xscale, &xd, in_dim, tok).expect("quantize");
    let o_bytes = (tok as usize) * (rows as usize) * 4;
    let mut out_ref = ig_kernels::DeviceBuf::alloc(o_bytes).expect("out_ref alloc");
    let mut out_got = ig_kernels::DeviceBuf::alloc(o_bytes).expect("out_got alloc");

    // One warm call each, then the bit-equality check on the full output.
    let ok_ref = ig_kernels::matmul_q8_0_preq8(&mut out_ref, &w, &xq, &xscale, in_dim, rows, tok)
        .expect("shipped launch");
    let ok_got = ig_kernels::matmul_q8_0_preq8_repacked(
        &mut out_got, &planes, &xq, &xscale, in_dim, rows, tok,
    )
    .expect("repacked launch");
    ig_kernels::sync().expect("sync");
    if !ok_ref || !ok_got {
        println!(
            "{{\"probe\":\"head_preq8_repack\",\"verdict\":\"FAIL\",\"why\":\"entry refused\",\"shipped\":{ok_ref},\"repacked\":{ok_got}}}"
        );
        std::process::exit(1);
    }
    let a = out_ref.read_f32((tok as usize) * (rows as usize)).expect("read ref");
    let b = out_got.read_f32((tok as usize) * (rows as usize)).expect("read got");
    let mut mismatches: u64 = 0;
    let mut first: i64 = -1;
    for i in 0..a.len() {
        if a[i].to_bits() != b[i].to_bits() {
            if first < 0 {
                first = i as i64;
            }
            mismatches += 1;
        }
    }
    let bit_equal = mismatches == 0;
    drop(a);
    drop(b);

    // Single-call GPU time per body: event-bracketed, one launch per pair, so
    // the number is the kernel duration the preregistration compares against.
    let iters: usize = std::env::var("IG_HEAD_PROBE_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    let mut time_one = |repacked: bool| -> f64 {
        let start = ig_kernels::XTimeEvent::new().expect("ev start");
        let end = ig_kernels::XTimeEvent::new().expect("ev end");
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            start.record().expect("record start");
            if repacked {
                ig_kernels::matmul_q8_0_preq8_repacked(
                    &mut out_got, &planes, &xq, &xscale, in_dim, rows, tok,
                )
                .expect("repacked launch");
            } else {
                ig_kernels::matmul_q8_0_preq8(&mut out_ref, &w, &xq, &xscale, in_dim, rows, tok)
                    .expect("shipped launch");
            }
            end.record().expect("record end");
            end.synchronize().expect("ev sync");
            samples.push(end.elapsed(&start).expect("elapsed"));
        }
        samples.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        samples[samples.len() / 2]
    };
    let us_repacked = time_one(true);
    let us_shipped = time_one(false);

    let gbps = |us: f64| (w_bytes as f64) / (us * 1e3);
    let continue_us = 200.0f64;
    let target_us = 118.7f64;
    let falsify_us = 281.0f64;
    // A pinned plane would make the timing a PCIe measurement, not HBM.
    let planes_pinned = planes.is_pinned();
    let verdict = if !bit_equal || !audit.ok() || planes_pinned {
        "INVALID"
    } else if us_repacked >= falsify_us {
        "FALSIFY"
    } else if us_repacked <= target_us {
        "TARGET"
    } else if us_repacked <= continue_us {
        "CONTINUE"
    } else {
        "BETWEEN"
    };
    println!(
        concat!(
            "{{\"probe\":\"head_preq8_repack\",\"shape\":{{\"rows\":{},\"in_dim\":{},\"tok\":{}}},",
            "\"bytes\":{},\"iters\":{},",
            "\"repacked_us\":{:.1},\"repacked_gbps\":{:.0},",
            "\"shipped_us\":{:.1},\"shipped_gbps\":{:.0},",
            "\"speedup\":{:.2},\"bit_equal\":{},\"mismatches\":{},\"first_diff\":{},",
            "\"audit_ok\":{},\"block_errors\":{},\"multiset_bins\":{},\"planes_pinned\":{},",
            "\"qs_fnv\":\"{:016x}\",\"sf_fnv\":\"{:016x}\",\"repack_ms\":{:.0},",
            "\"gate_device\":{},\"thresholds\":{{\"continue_us\":200.0,\"target_us\":118.7,\"falsify_us\":281.0}},",
            "\"verdict\":\"{}\"}}"
        ),
        rows,
        in_dim,
        tok,
        w_bytes,
        iters,
        us_repacked,
        gbps(us_repacked),
        us_shipped,
        gbps(us_shipped),
        us_shipped / us_repacked.max(1e-9),
        bit_equal,
        mismatches,
        first,
        audit.ok(),
        audit.block_errors,
        audit.multiset_mismatch_bins,
        planes_pinned,
        audit.qs_fnv,
        audit.sf_fnv,
        repack_ms,
        gate,
        verdict
    );
}

#[cfg(not(ig_no_cuda))]
fn main() {
    probe_main();
}

#[cfg(ig_no_cuda)]
fn main() {
    println!(
        "SKIP head-repack-probe: declarations-only (IG_NO_CUDA) build; needs a CUDA device"
    );
}
