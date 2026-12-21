//! The 1M single-sequence layered-KV gates.
//!
//! | gate | test |
//! | -- | -- |
//! | G-P5A1-10 capacity line, exact literals and line format (sandbox) | `p5a1_1m_capacity_line_is_exact` |
//! | G-P5A1-10 spill/fill bookkeeping and the two guards (sandbox) | `p5a1_1m_spill_fill_bookkeeping_and_guards` |
//! | G-P5A1-10 the 1M run itself (lease, `--ignored`) | `p5a1_1m_single_sequence_run` |
//!
//! The lease test materialises the whole 1M KV set (8192 blocks x 6 904 320 B) plus the
//! 1350-block host tier, so it needs roughly 72 GiB of free host RAM and is `#[ignore]`d
//! out of the default sandbox suite. It is **populated directly**: no 1M forward is run.
//! The gate is capacity plus tiering correctness, not a 1M prefill.
//!
//! Every sandbox test carries a constructive negative: a tampered named line (the exact
//! counts the spec names, 6841 / 1349 / 53 939), a config that is not the 1M geometry,
//! and a full host tier with nothing evictable that must fail by name instead of
//! dropping a block.

use std::time::Instant;

use mimo26f_engine::kv::{KvConfig, KvDtype};
use mimo26f_engine::kv_tier::{HostTwinArena, KvTier, KvTierConfig};
use mimo26f_engine::kv_tier_1m::{
    check_named_line, one_m_kv_config, run_capacity_exercise, ExerciseConfig, OneMCapacity,
    TierObservations, ONE_M_TOKENS,
};

/// The small geometry the bookkeeping gate runs: four MLA layers, the full-layer
/// schedule `[1, 3]`, 128-token blocks, 1024 tokens (eight blocks).
fn small_cfg() -> KvConfig {
    KvConfig {
        layers: 4,
        full_layers: vec![1, 3],
        block_tokens: 128,
        max_tokens: 1024,
        dtype: KvDtype::Fp8E4M3,
    }
}

/// The observation counters the 1M run books: 1350 overflow blocks spilled, 32 of them
/// filled back and re-spilled, all 32 prefetched, no eviction.
fn one_m_observations() -> TierObservations {
    TierObservations {
        spills: 1_382,
        fills: 32,
        prefetch_calls: 32,
        prefetch_hits: 32,
        evictions: 0,
        spill_bytes: 1_382 * 6_904_320,
        fill_bytes: 32 * 6_904_320,
        host_high_water: 1_350,
        live_resident: 6_842,
        live_host: 1_350,
    }
}

#[test]
fn p5a1_1m_capacity_line_is_exact() {
    let cfg = one_m_kv_config();
    assert_eq!(cfg.layers, 78);
    assert_eq!(cfg.full_layers.len(), 21, "the full-layer schedule");
    assert_eq!(cfg.max_tokens, ONE_M_TOKENS);
    assert_eq!(ONE_M_TOKENS, 1_048_576);

    let capacity = OneMCapacity::from_config(&cfg).expect("the 1M capacity");
    capacity.check_literals().expect("the spec's exact literals");
    assert_eq!(capacity.per_token, 53_940);
    assert_eq!(capacity.block_tokens, 128);
    assert_eq!(capacity.block_bytes, 6_904_320);
    assert_eq!(capacity.blocks, 8_192);
    assert_eq!(capacity.one_m_bytes, 56_560_189_440);
    assert_eq!(capacity.kv_budget_bytes, 47_244_640_256);
    assert_eq!(capacity.resident_blocks, 6_842);
    assert_eq!(capacity.host_blocks, 1_350);
    assert_eq!(capacity.deficit_bytes, 9_315_549_184);
    assert_eq!(capacity.host_bytes(), 9_320_832_000);

    // The exact line, with the counters the 1M run books. The two spellings (one_m, and
    // one_m_bytes plus block_tokens/blocks/deficit_bytes) are one union, so every value
    // either spelling names must be present.
    let observations = one_m_observations();
    let line = capacity.named_line(&observations);
    let golden = "mimo26f-kv-tier detail per_token=53940 one_m=56560189440 \
                  resident_blocks=6842 host_blocks=1350 block_bytes=6904320 blocks=8192 \
                  block_tokens=128 one_m_bytes=56560189440 kv_budget_bytes=47244640256 \
                  deficit_bytes=9315549184 host_bytes=9320832000 spills=1382 fills=32 \
                  prefetch_hits=32";
    assert_eq!(line, golden, "the named line format");
    check_named_line(&line, &capacity).expect("the emitted line");
    for pair in [
        "per_token=53940",
        "one_m=56560189440",
        "one_m_bytes=56560189440",
        "block_tokens=128",
        "block_bytes=6904320",
        "blocks=8192",
        "resident_blocks=6842",
        "host_blocks=1350",
        "kv_budget_bytes=47244640256",
        "deficit_bytes=9315549184",
        "spills=1382",
        "fills=32",
        "prefetch_hits=32",
    ] {
        assert!(line.contains(pair), "the line must carry {pair}: {line}");
    }

    // Constructive negative (1): the spec's own one-byte / one-count mutations. The
    // checker is the same one the emitted line goes through, and the rejected lines are
    // built by the same formatter from a tampered capacity.
    let mut tampered = capacity;
    tampered.host_blocks = 1_349;
    let err = check_named_line(&tampered.named_line(&observations), &capacity)
        .expect_err("host_blocks=1349 must be rejected");
    assert_eq!(err.to_string(), "p5a1-1m: line host_blocks = 1349, expected 1350");
    let mut tampered = capacity;
    tampered.resident_blocks = 6_841;
    let err = check_named_line(&tampered.named_line(&observations), &capacity)
        .expect_err("resident_blocks=6841 must be rejected");
    assert_eq!(
        err.to_string(),
        "p5a1-1m: line resident_blocks = 6841, expected 6842"
    );
    let mut tampered = capacity;
    tampered.per_token = 53_939;
    let err = check_named_line(&tampered.named_line(&observations), &capacity)
        .expect_err("per_token=53939 must be rejected");
    assert_eq!(err.to_string(), "p5a1-1m: line per_token = 53939, expected 53940");
    let err = check_named_line("mimo26f-resident detail per_token=53940", &capacity)
        .expect_err("a foreign line prefix must be rejected");
    assert!(err.to_string().starts_with("p5a1-1m: not a mimo26f-kv-tier detail line"));

    // Constructive negative (2): a config that is not the 1M geometry is refused by the
    // literal check instead of producing a plausible-looking line. 8191 blocks is the
    // spec-shaped perturbation (one 128-token block short).
    let mut short = one_m_kv_config();
    short.max_tokens = ONE_M_TOKENS - 128;
    let bogus = OneMCapacity::from_config(&short).expect("the arithmetic still runs");
    assert_eq!(bogus.blocks, 8_191);
    let err = bogus
        .check_literals()
        .expect_err("a non-1M config must not pass the literal check");
    assert_eq!(err.to_string(), "p5a1-1m: capacity blocks = 8191, expected 8192");

    eprintln!(
        "p5a1-1m OK line=\"{line}\" literals=exact tamper_host=rejected tamper_resident=rejected \
         tamper_per_token=rejected non_1m_config=rejected"
    );
}

#[test]
fn p5a1_1m_spill_fill_bookkeeping_and_guards() {
    let cfg = small_cfg();
    let run = ExerciseConfig {
        physical_blocks: 8,
        resident_capacity: 5,
        host_capacity: 3,
        fill_back: 2,
    };
    let outcome = run_capacity_exercise(&cfg, &run).expect("the small tier exercise");

    assert_eq!(outcome.capacity.blocks, 8);
    assert_eq!(outcome.spilled_blocks, 3, "blocks 5, 6, 7 are the overflow");
    assert_eq!(outcome.filled_blocks, 2);
    assert_eq!(outcome.row_checks, 10, "two fills x (3 MLA + 2 indexer) rows");
    assert_eq!(outcome.observations.spills, 5, "3 spill + 2 re-spill");
    assert_eq!(outcome.observations.fills, 2);
    assert_eq!(outcome.observations.prefetch_calls, 2);
    assert_eq!(outcome.observations.prefetch_hits, 2);
    assert_eq!(outcome.observations.evictions, 0, "capacity alone never evicts");
    assert_eq!(outcome.observations.host_high_water, 3);
    assert_eq!(outcome.observations.live_resident, 5);
    assert_eq!(outcome.observations.live_host, 3);
    assert_eq!(outcome.observations.spill_bytes, 5 * 369_664);
    assert_eq!(outcome.observations.fill_bytes, 2 * 369_664);

    // The two guards, by name: a read of a spilled block, a move inside a step window
    // and a step opened while a move is in flight.
    assert_eq!(outcome.guard_refusals.len(), 3);
    assert_eq!(
        outcome.guard_refusals[0],
        "kv: block 5 is spilled, fill it before use"
    );
    assert!(
        outcome.guard_refusals[1].contains("in_step"),
        "{}",
        outcome.guard_refusals[1]
    );
    assert!(
        outcome.guard_refusals[2].contains("moving"),
        "{}",
        outcome.guard_refusals[2]
    );

    // Constructive negative (1): the host tier one slot short of the overflow is
    // refused up front by the accounting check, not silently truncated.
    let short = ExerciseConfig {
        host_capacity: 2,
        ..run
    };
    let err = run_capacity_exercise(&cfg, &short)
        .expect_err("two host slots cannot hold a three-block overflow");
    assert_eq!(
        err.to_string(),
        "p5a1-1m: 2 host slots cannot hold the 3-block overflow"
    );

    // Constructive negative (2): a full host tier with nothing evictable is refused by
    // name and no block is dropped; retiring one block makes the same call succeed.
    let mut tier = KvTier::new(KvTierConfig::for_kv(&cfg, 8, 2).expect("tier geometry"))
        .expect("tier");
    let mut arena = HostTwinArena::new(cfg.clone(), 8).expect("arena");
    let table: Vec<u32> = (0..8).collect();
    let req = arena.attach_request(&table).expect("attach");
    tier.move_to_host(&mut arena, req, &[0, 1]).expect("spill 0,1");
    tier.refresh();
    let err = tier
        .move_to_host(&mut arena, req, &[2])
        .expect_err("a full host tier with nothing evictable must fail by name");
    assert_eq!(err.to_string(), "kv-tier: host tier full, 2 blocks pinned in-flight");
    assert_eq!(tier.host_blocks(), 2, "no block may be dropped");
    assert!(tier.is_resident(2), "the refused block stays on the device");
    tier.retire(1).expect("retire 1");
    tier.move_to_host(&mut arena, req, &[2]).expect("the spill now succeeds");
    assert_eq!(tier.ledger().evictions, 1);

    eprintln!(
        "p5a1-1m-tier OK blocks=8 resident=5 host=3 fill_back=2 spills={} fills={} \
         prefetch_calls={} prefetch_hits={} evictions={} row_checks={} live_resident={} \
         live_host={} host_high_water={} guards=3 host_full=named(no_block_dropped=true)",
        outcome.observations.spills,
        outcome.observations.fills,
        outcome.observations.prefetch_calls,
        outcome.observations.prefetch_hits,
        outcome.observations.evictions,
        outcome.row_checks,
        outcome.observations.live_resident,
        outcome.observations.live_host,
        outcome.observations.host_high_water
    );
}

/// The lease gate itself. `--ignored`: it materialises 8192 x 6 904 320 B of KV plus the
/// 1350-block host tier, so it needs about 72 GiB of free host RAM and must not run in
/// the sandbox suite. The KV rows are written directly; no 1M forward is run.
#[test]
#[ignore = "needs about 72 GiB of free host RAM: materialises the whole 1M KV set plus the \
            1350-block host tier; run with --ignored on the lease node"]
fn p5a1_1m_single_sequence_run() {
    let cfg = one_m_kv_config();
    let capacity = OneMCapacity::from_config(&cfg).expect("the 1M capacity");
    capacity.check_literals().expect("the exact 1M literals");
    let run = ExerciseConfig {
        physical_blocks: capacity.blocks as u32,
        resident_capacity: capacity.resident_blocks as u32,
        host_capacity: capacity.host_blocks as u32,
        fill_back: 32,
    };
    let started = Instant::now();
    let outcome = run_capacity_exercise(&cfg, &run).expect("the 1M capacity exercise");
    let wall_s = started.elapsed().as_secs_f64();

    assert_eq!(outcome.spilled_blocks, 1_350, "the overflow must be >= 1350 blocks");
    assert_eq!(outcome.filled_blocks, 32);
    assert_eq!(outcome.observations.live_resident, 6_842);
    assert_eq!(outcome.observations.live_host, 1_350);
    assert_eq!(outcome.observations.evictions, 0);
    assert_eq!(outcome.observations.spills, 1_382);
    assert_eq!(outcome.observations.fills, 32);
    assert_eq!(outcome.observations.prefetch_calls, 32);
    assert_eq!(outcome.observations.prefetch_hits, 32);
    assert_eq!(outcome.observations.host_high_water, 1_350);
    assert_eq!(outcome.row_checks, 32 * 24, "32 fills x (3 MLA + 21 indexer) rows");
    assert_eq!(outcome.guard_refusals.len(), 3);
    check_named_line(&outcome.line, &capacity).expect("the emitted line");

    eprintln!("{}", outcome.line);
    eprintln!(
        "p5a1-1m-run OK blocks={} resident={} host={} block_bytes={} spills={} fills={} \
         prefetch_calls={} prefetch_hits={} evictions={} spill_bytes={} fill_bytes={} \
         host_bytes={} row_checks={} guards={} wall_s={wall_s:.1}",
        capacity.blocks,
        capacity.resident_blocks,
        capacity.host_blocks,
        capacity.block_bytes,
        outcome.observations.spills,
        outcome.observations.fills,
        outcome.observations.prefetch_calls,
        outcome.observations.prefetch_hits,
        outcome.observations.evictions,
        outcome.observations.spill_bytes,
        outcome.observations.fill_bytes,
        capacity.host_bytes(),
        outcome.row_checks,
        outcome.guard_refusals.len()
    );
    for refusal in &outcome.guard_refusals {
        eprintln!("mimo26f-kv-tier refusal \"{refusal}\"");
    }
}
