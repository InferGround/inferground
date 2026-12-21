//! "Lane slimming": the host decode path's cross-step weight residency.
//!
//! These are the gates for [`mimo26f_engine::host_residency`]: they prove that
//!
//! 1. a second identical `Model::forward_decode` reads **zero** layer/expert tensors while
//!    the first one reads each layer once and each router-selected expert once;
//! 2. switching the cache on never changes a value: the two arms (off / on) produce
//!    bit-identical logits for the same inputs, at the same positions and across a
//!    multi-step walk that selects experts for two different layers;
//! 3. a byte budget that cannot hold the next layer is a **named refusal before the read**,
//!    never a silent fallback to re-reading.
//!
//! The fixture is the shared synthetic checkpoint (2 layers, 8 experts, vocabulary 16), so
//! the wall clock below is a sandbox reading on tiny tensors -- it is printed as evidence
//! that the cache removes the reads, not as a projection of the node's 132 s/step.

mod common;

use std::time::Instant;

use mimo26f_engine::host_residency::E5_RESIDENCY_BYTES_DEFAULT;
use mimo26f_engine::Model;

fn decode(model: &mut Model, req: u32, token: u32, pos: u32) -> Vec<f32> {
    model
        .forward_decode(req, token, pos)
        .unwrap_or_else(|e| panic!("decode token {token} at {pos}: {e}"))
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn two_identical_decodes_read_each_layer_and_expert_once() {
    let (dir, mut before) = common::loaded("p6w4-residency-before", common::Variant::Ok);
    let req = common::boot(&mut before, 256, 2);
    before
        .set_host_residency(None)
        .expect("the pre-P6-W4 arm must be switchable");
    assert!(
        before.residency_stats().is_none(),
        "the off arm must not report a cache"
    );
    let (before_reads_start, before_bytes_start) = before.checkpoint_reads();
    assert_eq!(
        (before_reads_start, before_bytes_start),
        (0, 0),
        "loading reads headers only"
    );

    // Two identical decodes: same token, same position. The second call overwrites its own
    // KV row with the same bytes, so the visible context and the hidden are identical.
    let t0 = Instant::now();
    let before_a0 = decode(&mut before, req, 3, 0);
    let before_us0 = t0.elapsed().as_micros();
    let t1 = Instant::now();
    let before_a1 = decode(&mut before, req, 3, 0);
    let before_us1 = t1.elapsed().as_micros();
    assert_eq!(bits(&before_a0), bits(&before_a1), "identical inputs, identical logits");
    let (before_reads, before_bytes) = before.checkpoint_reads();

    // The residency arm: the default budget, installed explicitly so an inherited
    // `IG_MIMO26F_E5_RESIDENCY=0` in the test environment cannot turn the gate vacuous.
    let mut after = Model::try_load(dir.to_str().unwrap()).expect("second load");
    let req_after = common::boot(&mut after, 256, 2);
    after
        .set_host_residency(Some(E5_RESIDENCY_BYTES_DEFAULT))
        .expect("enable the host cache");
    let (after_reads_start, _) = after.checkpoint_reads();
    assert_eq!(after_reads_start, 0, "loading reads headers only");

    let t0 = Instant::now();
    let after_a0 = decode(&mut after, req_after, 3, 0);
    let after_us0 = t0.elapsed().as_micros();
    let stats_after_first = after.residency_stats().expect("cache enabled");
    let t1 = Instant::now();
    let after_a1 = decode(&mut after, req_after, 3, 0);
    let after_us1 = t1.elapsed().as_micros();
    let stats_after_second = after.residency_stats().expect("cache enabled");
    let (after_reads, after_bytes) = after.checkpoint_reads();

    // (1) The arithmetic is untouched: every logit bit is the off arm's.
    assert_eq!(
        bits(&before_a0),
        bits(&after_a0),
        "residency changed the first decode's logits"
    );
    assert_eq!(
        bits(&before_a1),
        bits(&after_a1),
        "residency changed the second decode's logits"
    );

    // (2) The first decode populated the cache; the second identical decode added no
    // layer/expert read. `reads_total` is the cache's own tensor-read counter.
    assert_eq!(
        stats_after_first.layers_resident, common::LAYERS as usize,
        "every visited layer must be resident"
    );
    assert!(
        stats_after_first.experts_resident > 0 && stats_after_first.reads_total > 0,
        "the first decode must read the selected experts: {:?}",
        stats_after_first
    );
    assert_eq!(
        stats_after_second.reads_total, stats_after_first.reads_total,
        "the second identical decode must not read another layer/expert tensor"
    );
    assert_eq!(
        stats_after_second.bytes_total, stats_after_first.bytes_total,
        "the second identical decode must not read another byte"
    );
    assert!(
        stats_after_second.layer_hits > stats_after_first.layer_hits
            && stats_after_second.expert_hits > stats_after_first.expert_hits,
        "the second decode must be served by hits: first={:?} second={:?}",
        stats_after_first,
        stats_after_second
    );

    // (3) The read-on-every-step arm paid for both decodes; the residency arm paid for one.
    assert!(
        before_reads > after_reads,
        "the cache must remove reads: off={before_reads} on={after_reads}"
    );
    assert!(
        before_bytes > after_bytes,
        "the cache must remove bytes: off={before_bytes} on={after_bytes}"
    );

    // The witness line is the producer's flushed contract.
    let line = after.residency_line().expect("enabled cache has a line");
    assert!(
        line.starts_with("mimo26f-e5-residency detail layers_resident="),
        "unexpected witness line: {line}"
    );
    for field in [
        "layers_resident=",
        "experts_resident=",
        "bytes=",
        "budget_bytes=",
        "reads_total=",
        "bytes_total=",
        "evictions=",
    ] {
        assert!(line.contains(field), "witness line lacks {field}: {line}");
    }
    println!(
        "p6w4-residency detail arm=before reads={before_reads} bytes={before_bytes} \
         decode0_us={before_us0} decode1_us={before_us1} cache=off"
    );
    println!(
        "p6w4-residency detail arm=after reads={after_reads} bytes={after_bytes} \
         decode0_us={after_us0} decode1_us={after_us1} cache=on"
    );
    println!("{line}");

    // (4) A multi-step walk on both arms: different positions select the router's experts
    // again, so this is where a cache that changed arithmetic (wrong expert bytes, stale
    // layer) would surface. Every step stays bit-identical.
    for (token, pos) in [(5u32, 1u32), (7, 2)] {
        let off = decode(&mut before, req, token, pos);
        let on = decode(&mut after, req_after, token, pos);
        assert_eq!(
            bits(&off),
            bits(&on),
            "residency changed the logits of token {token} at position {pos}"
        );
    }
    let final_stats = after.residency_stats().expect("cache enabled");
    println!(
        "p6w4-residency detail arm=after reads={} layers={} experts={} hits={}",
        final_stats.reads_total,
        final_stats.layers_resident,
        final_stats.experts_resident,
        final_stats.layer_hits + final_stats.expert_hits
    );
}

#[test]
fn a_budget_that_cannot_hold_the_next_layer_is_refused_before_the_read() {
    let (_dir, mut model) = common::loaded("p6w4-residency-budget", common::Variant::Ok);
    let req = common::boot(&mut model, 256, 2);
    // A budget far below one layer's non-expert tensors.
    model
        .set_host_residency(Some(1024))
        .expect("the cache accepts a small non-zero budget");
    let (reads_before, bytes_before) = model.checkpoint_reads();
    let err = model
        .forward_decode(req, 3, 0)
        .expect_err("a budget that cannot hold layer 0 must be refused");
    let text = format!("{err}");
    assert!(text.contains("residency:"), "not a named refusal: {text}");
    assert!(text.contains("budget"), "the budget is not named: {text}");
    assert!(
        text.contains("refusing instead of re-reading"),
        "the refusal must reject the silent re-read fallback: {text}"
    );
    // Only the embedding row is read before the first layer is checked (the layer reads are
    // refused before they happen), and nothing is retained.
    let (reads_after, _) = model.checkpoint_reads();
    assert!(
        reads_after <= reads_before + 1,
        "the layer read must be refused before it happens: before={reads_before} \
         after={reads_after} bytes_before={bytes_before}"
    );
    let stats = model.residency_stats().expect("cache enabled");
    assert_eq!(stats.layers_resident, 0, "a refused layer must not be retained");
    assert_eq!(stats.reads_total, 0, "a refused layer must not be counted as a read");

    // A zero budget is the module's named refusal, and the off switch is explicit.
    let zero = model
        .set_host_residency(Some(0))
        .expect_err("a zero budget must be refused");
    assert!(format!("{zero}").contains("residency:"), "{zero}");
    model
        .set_host_residency(None)
        .expect("the off switch is explicit");
    assert!(model.residency_stats().is_none());
}

#[test]
fn the_byte_budget_evicts_expert_sets_explicitly_and_layers_stay_pinned() {
    // Probe the fixture's full retained size with a generous budget.
    let (dir, mut probe) = common::loaded("p6w4-residency-evict", common::Variant::Ok);
    let req = common::boot(&mut probe, 256, 2);
    probe
        .set_host_residency(Some(64 * 1024 * 1024))
        .expect("probe cache");
    let probe_logits = decode(&mut probe, req, 3, 0);
    let full_bytes = probe
        .residency_stats()
        .expect("probe cache")
        .bytes;

    // Four KiB less than that cannot hold all eight expert sets, so the expert tier must
    // evict explicitly. The layers stay pinned: they are what every step reads.
    let mut model = Model::try_load(dir.to_str().unwrap()).expect("second load");
    let req = common::boot(&mut model, 256, 2);
    model
        .set_host_residency(Some(full_bytes - 4096))
        .expect("bounded cache");
    let logits = decode(&mut model, req, 3, 0);
    assert_eq!(
        bits(&probe_logits),
        bits(&logits),
        "evicting an expert set must not change a value"
    );
    let stats = model.residency_stats().expect("bounded cache");
    assert_eq!(
        stats.layers_resident, common::LAYERS as usize,
        "layers must stay pinned under expert pressure"
    );
    assert!(
        stats.expert_evictions >= 1,
        "a budget below the full set must evict explicitly: {stats:?}"
    );
    assert!(
        stats.bytes <= full_bytes - 4096,
        "the retained bytes must respect the budget: {stats:?}"
    );
    println!(
        "p6w4-residency detail arm=evict evictions={} bytes={} layers_resident={} experts_resident={}",
        stats.expert_evictions, stats.bytes, stats.layers_resident, stats.experts_resident
    );
}
