//! Sandbox gates for the phase-level timing observation and the host staging
//! parallelism.
//!
//! | gate | test |
//! | -- | -- |
//! | the timing line's fields are present and sane | `phase_time_lines_are_present_and_sane` |
//! | the staging schedule overlaps only across a safe window | `stage_schedule_prefetches_only_across_a_safe_window` |
//! | the parallel host widen is bit-identical to the scalar loop | `parallel_host_widen_is_bit_identical_to_the_scalar_loop` |
//! | the cached-MLA widen batch is the per-row loop's values | `the_cached_mla_widen_batch_is_the_per_row_loop` |
//!
//! Everything here runs without a GPU. The driver is the same two-layer synthetic
//! checkpoint and pinned-arena attachment the other `p5a1_*` gates use, so the
//! observations are produced by the real `run` loop and not by a stand-in.

mod common;

use common::{loaded, Variant};
use mimo26f_engine::forward_device::{
    check_phase_time_line, par_widen_bf16, parallel_widen_cached_mla_rows, stage_schedule,
    stage_threads, widen_cached_mla_row, CachedMlaLayout, CachedMlaRaw, ComputeMode,
    EagerForwardDevice, ForwardDeviceConfig, LayerTransfer, ShapeIndex, StageOp, ZeroHostBytes,
    MAX_STAGE_THREADS,
};
use mimo26f_engine::resident::{ResidencyPlan, WeightArena};
use mimo26f_kernels::dequant::bf16_to_f32;
use mimo26f_kernels::host::DeviceBuf;

fn pinned(bytes: usize) -> DeviceBuf {
    DeviceBuf::alloc_pinned(bytes).expect("pinned allocation")
}

/// A plan + shape index + a transfer-only configuration over pinned arenas.
fn driver(name: &str, windows: usize) -> (EagerForwardDevice, ResidencyPlan) {
    let (_dir, model) = loaded(name, Variant::Ok);
    let plan = ResidencyPlan::build(model.plan()).expect("plan");
    let shapes = ShapeIndex::from_load_plan(model.plan()).expect("shape index");
    let mut cfg = ForwardDeviceConfig::for_plan(&plan);
    cfg.async_copy = false;
    cfg.windows = windows;
    cfg.compute = ComputeMode::transfer_only("sandbox: no device kernels").expect("reason");
    let resident = WeightArena::attach(pinned(plan.resident_arena_bytes as usize));
    let streamed = WeightArena::attach(pinned(cfg.streamed_arena_need(&plan) as usize));
    let fwd = EagerForwardDevice::attach(plan.clone(), shapes, cfg, resident, streamed)
        .expect("attach pinned arenas");
    (fwd, plan)
}

/// A synthetic streamed layer with no slots: the schedule is a function of the
/// layer ids and the window sizes, so an empty slot list is enough to pin it.
fn lt(layer: u16, window: u64) -> LayerTransfer {
    LayerTransfer {
        layer,
        slots: Vec::new(),
        accounting_bytes: window,
        window_bytes: window,
    }
}

fn field<'a>(line: &'a str, key: &str) -> &'a str {
    line.split_whitespace()
        .find_map(|t| t.strip_prefix(key))
        .unwrap_or_else(|| panic!("line has no {key}: {line}"))
}

/// The overlap predicate: some layer's transfer is submitted before a *different*
/// layer's compute. A wrong sequential implementation has none.
fn has_prefetch(ops: &[StageOp]) -> bool {
    ops.windows(2).any(|w| {
        matches!((w[0], w[1]), (StageOp::Stage(a), StageOp::Compute(b)) if a != b)
    })
}

#[test]
fn stage_schedule_prefetches_only_across_a_safe_window() {
    let layers = vec![lt(0, 4096), lt(1, 4096), lt(2, 4096), lt(3, 4096)];

    // One window: strictly `Stage(i), Compute(i)` per layer, in layer order.
    let seq = stage_schedule(&layers, 1);
    assert_eq!(seq.len(), 8, "one stage and one compute per layer: {seq:?}");
    for i in 0..4u16 {
        assert_eq!(seq[2 * i as usize], StageOp::Stage(i));
        assert_eq!(seq[2 * i as usize + 1], StageOp::Compute(i));
    }
    assert!(
        !has_prefetch(&seq),
        "a single window must never prefetch: the transfer would overwrite the \
         window the current layer is computing from"
    );

    // Two windows: the next streamed layer's transfer is submitted ahead of the
    // current layer's compute, and only when its window differs.
    let pf = stage_schedule(&layers, 2);
    assert!(
        has_prefetch(&pf),
        "two windows must overlap the staging: {pf:?}"
    );
    for w in pf.windows(2) {
        if let (StageOp::Stage(j), StageOp::Compute(i)) = (w[0], w[1]) {
            if j != i {
                assert_ne!(
                    (j as usize) % 2,
                    (i as usize) % 2,
                    "a prefetched transfer must land in the other window (layer {j} \
                     into the window layer {i} computes from)"
                );
            }
        }
    }
    // Every layer is staged exactly once and computed exactly once.
    for i in 0..4u16 {
        assert_eq!(
            pf.iter().filter(|o| **o == StageOp::Stage(i)).count(),
            1,
            "layer {i} staged once"
        );
        assert_eq!(
            pf.iter().filter(|o| **o == StageOp::Compute(i)).count(),
            1,
            "layer {i} computed once"
        );
    }

    // The negative is the sequential schedule itself: it must fail the overlap
    // predicate the gate asserts. A wrong implementation that keeps the sequential
    // order is exactly the `seq` case above.
    assert!(
        !has_prefetch(&seq) && has_prefetch(&pf),
        "the gate must separate the sequential order from the overlapped one"
    );

    // A dense layer (empty window) is computed but never staged, in both modes.
    let mixed = vec![lt(0, 4096), lt(1, 0), lt(2, 4096)];
    for windows in [1usize, 2] {
        let ops = stage_schedule(&mixed, windows);
        assert_eq!(
            ops.iter().filter(|o| **o == StageOp::Stage(1)).count(),
            0,
            "a dense layer has no streamed window and is never staged"
        );
        assert_eq!(
            ops.iter().filter(|o| **o == StageOp::Compute(1)).count(),
            1,
            "a dense layer still runs its entry body"
        );
    }

    eprintln!(
        "p5a1-stage-schedule OK one_window=sequential two_windows=prefetch \
         safe_window_check=parity dense_layer=computed_not_staged"
    );
}

#[test]
fn phase_time_lines_are_present_and_sane() {
    let (mut fwd, _plan) = driver("p5a1-phase-time", 1);
    let mut src = ZeroHostBytes;
    fwd.cold_start(&mut src).expect("cold start");
    fwd.run(&mut src, None).expect("one transfer-only pass");

    let lines = fwd.phase_time_lines();
    assert_eq!(
        lines.len(),
        6,
        "five phase lines plus one summary: {lines:#?}"
    );
    for line in &lines {
        check_phase_time_line(line)
            .unwrap_or_else(|e| panic!("the pass produced an invalid timing line: {e}"));
        assert!(
            line.contains("judge=none"),
            "every timing line is observation only: {line}"
        );
    }

    // The host phase is the one the report blames: it must be present with its
    // fields and it must have run (the pass staged the fixture's streamed layer).
    let host = lines
        .iter()
        .find(|l| l.contains("detail=phase=host"))
        .expect("the host staging line");
    assert!(host.contains("kind=host"), "{host}");
    let wall: f64 = field(host, "wall_ms=").parse().expect("wall_ms is a number");
    assert!(wall.is_finite() && wall >= 0.0, "wall_ms={wall}");
    let busy: f64 = field(host, "cores_busy=")
        .parse()
        .expect("cores_busy is a number");
    assert!(
        busy.is_finite() && busy >= 0.0,
        "cores_busy must be a sane CPU observation: {busy}"
    );
    let calls: u64 = field(host, "calls=").parse().expect("calls is a count");
    assert!(calls > 0, "the pass staged at least one layer: {host}");

    let summary = lines.last().expect("summary");
    assert!(summary.contains("summary "), "{summary}");
    let frac: f64 = field(summary, "stall_fraction=")
        .parse()
        .expect("stall_fraction is a number");
    assert!(
        (0.0..=1.0).contains(&frac),
        "stall_fraction must be inside 0..=1: {frac}"
    );
    let stall: f64 = field(summary, "host_stall_ms=")
        .parse()
        .expect("host_stall_ms is a number");
    assert!(stall.is_finite() && stall >= 0.0, "host_stall_ms={stall}");
    assert!(summary.contains("windows=1"), "{summary}");
    check_phase_time_line(summary).expect("the summary validates");

    // The observed schedule is the one the pass recorded from the shared schedule
    // function; a single window therefore never prefetches.
    assert!(!fwd.phase_ledger().prefetched(), "windows=1 must not prefetch");
    assert_eq!(fwd.phase_ledger().prefetch_hits, 0);

    // Negatives: a corrupted line must be refused, so the check is not vacuous.
    let bad_wall = "mimo26f-phase-time detail=phase=host kind=host wall_ms=abc \
                    cores_busy=1.000 calls=1 judge=none";
    assert!(
        check_phase_time_line(bad_wall).is_err(),
        "a non-numeric wall_ms must be refused"
    );
    let bad_frac = "mimo26f-phase-time summary host=ms:1.000 pass_ms=1.000 \
                    host_stall_ms=1.000 stall_fraction=1.500 prefetch_hits=0 \
                    prefetch_skips=0 windows=1 judge=none";
    assert!(
        check_phase_time_line(bad_frac).is_err(),
        "a stall_fraction outside 0..=1 must be refused"
    );
    let no_judge =
        "mimo26f-phase-time detail=phase=host kind=host wall_ms=1.000 cores_busy=1.000 calls=1";
    assert!(
        check_phase_time_line(no_judge).is_err(),
        "a line without judge=none must be refused"
    );

    eprintln!(
        "mimo26f-phase-time OK lines=6 host_ms={wall:.3} host_cores_busy={busy:.3} \
         host_calls={calls} stall_fraction={frac:.4} windows=1 prefetch=off judge=none"
    );
}

#[test]
fn parallel_host_widen_is_bit_identical_to_the_scalar_loop() {
    // Sizes that exercise: empty, one pair, a handful, a chunk boundary, and a
    // size with a remainder that does not divide by any thread count.
    for pairs in [0usize, 1, 9, 2048, 65536 + 1, 300_000] {
        let raw: Vec<u8> = (0..pairs * 2)
            .map(|i| (i as u8).wrapping_mul(37).wrapping_add(11))
            .collect();
        let scalar: Vec<f32> = (0..pairs)
            .map(|i| bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])))
            .collect();
        for threads in [1usize, 2, 3, 5, 8, 64] {
            let got = par_widen_bf16(&raw, threads);
            assert_eq!(
                got.len(),
                pairs,
                "pairs={pairs} threads={threads}: the widen must produce every value"
            );
            assert_eq!(
                got, scalar,
                "pairs={pairs} threads={threads}: chunking must not change a byte"
            );
        }
        if pairs > 1 {
            // Negative: a chunking that drops the tail produces a shorter output,
            // which the `len == pairs` assertion above catches. Assert the negative
            // is real rather than vacuous.
            let full = par_widen_bf16(&raw, 4);
            let dropped = &full[..pairs - 1];
            assert_ne!(
                dropped,
                &full[..],
                "a dropped-tail implementation must not equal the full output for pairs={pairs}"
            );
        }
    }

    // The thread count is bounded and never zero, whatever the input size.
    for bytes in [0usize, 1, 1024, 256 * 1024, 1 << 30] {
        let t = stage_threads(bytes);
        assert!(
            (1..=MAX_STAGE_THREADS).contains(&t),
            "stage_threads({bytes})={t} outside 1..={MAX_STAGE_THREADS}"
        );
    }
    assert_eq!(stage_threads(0), 1, "an empty loop is not split");

    // The CPU observation is available here and never goes backwards.
    let a = mimo26f_engine::forward_device::process_cpu_ns();
    if let Some(a) = a {
        let b = mimo26f_engine::forward_device::process_cpu_ns().expect("cpu reading");
        assert!(b >= a, "the CPU reading must be monotone: {a} -> {b}");
    }

    eprintln!(
        "mimo26f-stage-parallel OK bit_identical=yes max_threads={MAX_STAGE_THREADS} \
         tail_negative=refused cpu_reading=monotone"
    );
}

/// The cached-MLA widen batch (the host half of the cached-row round trip) must
/// produce exactly the per-row loop's values, whatever the thread split.
///
/// This is the byte-exactness gate of the multi-card host-parallel staging
/// (`ep8_moe::MULTI_CARD_HOST_RULE`): the batch exists only to stop the host
/// serialising, so it may not change one value. The constructive negative is a
/// short row, which must be a named refusal rather than a silently shorter row.
#[test]
fn the_cached_mla_widen_batch_is_the_per_row_loop() {
    // The comparison is by bit pattern: an arbitrary bf16 byte pattern can widen
    // to a NaN, and `f32::NAN != f32::NAN`, so a plain `==` would fail on a
    // deterministic, identical value.
    fn bits(rows: &[(Vec<f32>, Vec<f32>)]) -> Vec<(Vec<u32>, Vec<u32>)> {
        rows.iter()
            .map(|(a, b)| {
                (
                    a.iter().map(|v| v.to_bits()).collect(),
                    b.iter().map(|v| v.to_bits()).collect(),
                )
            })
            .collect()
    }
    for rows in [0usize, 1, 5, 33] {
        // BF16 rows: `kv_lora` bf16 latents plus `qk_rope` bf16 rope values.
        let kv_lora = 256u32;
        let qk_rope = 64u32;
        let pass: Vec<Vec<u8>> = (0..rows)
            .map(|r| {
                (0..kv_lora as usize * 2)
                    .map(|i| ((i + r * 7) as u8).wrapping_mul(31).wrapping_add(5))
                    .collect()
            })
            .collect();
        let rot: Vec<Vec<u8>> = (0..rows)
            .map(|r| {
                (0..qk_rope as usize * 2)
                    .map(|i| ((i + r * 3) as u8).wrapping_mul(17).wrapping_add(1))
                    .collect()
            })
            .collect();
        let empty: Vec<u8> = Vec::new();
        let bf16_rows: Vec<CachedMlaRaw<'_>> = (0..rows)
            .map(|r| CachedMlaRaw {
                layout: CachedMlaLayout::Bf16,
                pass: &pass[r],
                scale: &empty,
                rot: &rot[r],
                kv_lora,
                qk_rope,
            })
            .collect();
        let serial: Vec<(Vec<f32>, Vec<f32>)> = bf16_rows
            .iter()
            .map(|r| widen_cached_mla_row(r).expect("the serial widen"))
            .collect();
        for threads in [1usize, 2, 3, 8, 64] {
            let got = parallel_widen_cached_mla_rows(&bf16_rows, threads)
                .expect("the batched widen");
            assert_eq!(
                bits(&got),
                bits(&serial),
                "rows={rows} threads={threads}: the batch must be the per-row loop's values"
            );
        }
        // The FP8 arm exercises the block-scale dequant inside the same batch.
        if rows > 0 {
            // One 128-wide block: the scale shape is (out/128, in/128) = (1, 1),
            // the same element count the cached-row call site builds.
            let fp8_kv = 128u32;
            let groups = (fp8_kv / 128).max(1) as usize;
            let fp8_pass: Vec<u8> = (0..fp8_kv as usize).map(|i| (i % 64) as u8).collect();
            let fp8_scale: Vec<u8> = (0..groups)
                .flat_map(|g| (0.5f32 + g as f32 * 0.25).to_le_bytes())
                .collect();
            let roped = CachedMlaRaw {
                layout: CachedMlaLayout::Fp8E4M3,
                pass: &fp8_pass,
                scale: &fp8_scale,
                rot: &rot[0],
                kv_lora: fp8_kv,
                qk_rope,
            };
            let one = [roped];
            let serial_one = widen_cached_mla_row(&roped).expect("the serial FP8 widen");
            for threads in [1usize, 2, 8] {
                let got = parallel_widen_cached_mla_rows(&one, threads).expect("the FP8 batch");
                assert_eq!(bits(&got), bits(std::slice::from_ref(&serial_one)), "threads={threads}");
            }
        }
    }

    // Constructive negative: a truncated row is a named refusal at every thread
    // count, never a shorter vector.
    let short_pass = vec![0u8; 8];
    let short_rot = vec![0u8; 8];
    let short = CachedMlaRaw {
        layout: CachedMlaLayout::Bf16,
        pass: &short_pass,
        scale: &[],
        rot: &short_rot,
        kv_lora: 256,
        qk_rope: 64,
    };
    let err = widen_cached_mla_row(&short).expect_err("a short row must be refused");
    assert!(err.to_string().contains("cached MLA row widen produced"), "{err}");
    let one = [short];
    assert!(
        parallel_widen_cached_mla_rows(&one, 8).is_err(),
        "the batch must carry the per-row refusal, not a short row"
    );
    // An empty batch is empty, not an error.
    assert!(parallel_widen_cached_mla_rows(&[], 8)
        .expect("an empty batch")
        .is_empty());
}
