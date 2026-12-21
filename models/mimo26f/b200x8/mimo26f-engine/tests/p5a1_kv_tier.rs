//! Sandbox gates for the layered KV host tier.
//!
//! | gate | test |
//! | -- | -- |
//! | G-P5A1-4 LFRU, in-flight protection, prefetch, determinism | `p5a1_lfru_order_and_inflight_protection` |
//! | G-P5A1-5 spilled-block guard is load-bearing | `p5a1_spilled_block_guard_is_load_bearing` |
//! | G-P5A1-6 MLA + indexer-K move together | `p5a1_mla_and_indexer_rows_move_together` |
//! | G-P5A1-7 capture window forbids tier moves | `p5a1_capture_window_forbids_tier_moves` |
//! | G-P5A1-13 step boundary mutual exclusion | `p5a1_tier_moves_are_refused_inside_a_step` |
//! | G-P5A1-15 the 1M capacity literals | `p5a1_one_m_capacity_literals` |
//!
//! Every gate carries an executable negative: a hand-built LFRU table with the
//! protection set emptied, a sentinel written into the arena after a spill, a mover
//! that returns only the MLA region, a forbidden op hidden in a helper function in
//! another file, a move attempted while a step window is open, and a one-byte /
//! round-up perturbation of the 1M capacity arithmetic.
//!
//! Nothing here needs a GPU: the arena stand-in is the host twin
//! ([`HostTwinArena`]), which moves its bytes through the same
//! `spill_blocks`/`fill_blocks` primitives the device path uses.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use mimo26f_engine::kv::{KvConfig, KvDtype, KvHost};
use mimo26f_engine::kv_tier::{
    lfru_score, select_lfru_victim, BlockMover, HostLevel, HostSlot, HostTwinArena, KvTier,
    KvTierConfig, LfruEntry, RetentionPriority,
};
use mimo26f_engine::{Error, Result};
use mimo26f_kernels::host::{Graph, Stream};
use mimo26f_kernels::CaptureGuard;

const BLOCKS: u32 = 8;
const LAYERS: u32 = 4;
const FULL_LAYERS: [u16; 2] = [1, 3];
const BLOCK_TOKENS: u32 = 128;
const MAX_TOKENS: u32 = 1024;
/// 128 * 4 * 656 + 128 * 2 * 132: one whole block, MLA region plus indexer region.
const BLOCK_BYTES: u64 = 369_664;
/// 128 * 4 * 656.
const MLA_REGION_BYTES: u64 = 335_872;
/// A deliberately non-identity logical -> physical map, so "ascending physical
/// order" is distinguishable from "ascending logical order".
const TABLE: [u32; 8] = [3, 0, 5, 1, 7, 2, 4, 6];

const EXPECTED_CAPTURE_REFUSAL: &str = "kv-tier: move refused: the capture window is active \
     (CaptureGuard::active()); tier block moves happen only at a step boundary (I-G3)";

fn kv_cfg() -> KvConfig {
    KvConfig {
        layers: LAYERS,
        full_layers: FULL_LAYERS.to_vec(),
        block_tokens: BLOCK_TOKENS,
        max_tokens: MAX_TOKENS,
        dtype: KvDtype::Fp8E4M3,
    }
}

fn tier_cfg(host_capacity: u32) -> KvTierConfig {
    KvTierConfig::for_kv(&kv_cfg(), BLOCKS, host_capacity).expect("tier geometry")
}

/// A tier plus its attached host-twin arena.
fn boot(host_capacity: u32) -> (KvTier, HostTwinArena) {
    let tier = KvTier::new(tier_cfg(host_capacity)).expect("tier");
    let mut arena = HostTwinArena::new(kv_cfg(), BLOCKS).expect("arena");
    arena.attach_request(&TABLE).expect("attach");
    (tier, arena)
}

/// The logical block that maps to `physical` under [`TABLE`].
fn logical_for(physical: u32) -> u32 {
    TABLE
        .iter()
        .position(|&p| p == physical)
        .expect("physical block is mapped") as u32
}

/// The token position inside `physical`'s logical block.
fn pos_for(physical: u32) -> u32 {
    logical_for(physical) * BLOCK_TOKENS
}

/// Write a recognizable packed MLA row into one physical block (layer 0, token 0).
fn write_mla_pattern(arena: &mut HostTwinArena, physical: u32, pass: u8, scale: u8, rot: u8) {
    arena
        .host_mut()
        .write_mla(
            0,
            0,
            pos_for(physical),
            &[pass; 512],
            &[scale; 16],
            &[rot; 128],
        )
        .expect("mla write");
}

/// Write a recognizable indexer-K row into one physical block.
fn write_indexer_pattern(arena: &mut HostTwinArena, physical: u32, layer: u16, value: u8) {
    arena
        .host_mut()
        .write_indexer_k(0, layer, pos_for(physical), &[value; 132])
        .expect("indexer write");
}

// ---------------------------------------------------------------------------
// G-P5A1-4: LFRU order, in-flight protection, prefetch hits, determinism
// ---------------------------------------------------------------------------

/// Successive LFRU victims, each picked and removed from the same table.
fn lfru_order(entries: &[LfruEntry], step: u64) -> Vec<u32> {
    let mut remaining: Vec<LfruEntry> = entries.to_vec();
    let mut order = Vec::new();
    while let Some(victim) = select_lfru_victim(&remaining, step, &BTreeSet::new()) {
        order.push(victim);
        remaining.retain(|e| e.physical != victim);
    }
    order
}

#[derive(Debug, PartialEq, Eq)]
struct ScriptResult {
    batch_log: Vec<Vec<u32>>,
    spills: u64,
    fills: u64,
    evictions: u64,
    prefetch_calls: u64,
    prefetch_hits: u64,
    host_blocks: u32,
}

/// The scripted policy run: two spills inside capacity, two retirements, an
/// eviction, an in-flight probe, a prefetch hit and a non-prefetched fill.
fn run_lfru_script() -> ScriptResult {
    let (mut tier, mut arena) = boot(2);
    tier.verify_queue_integrity().expect("empty tier");
    assert_eq!(tier.free_queue(HostLevel::Primary).len(), 1);
    assert_eq!(tier.free_queue(HostLevel::Secondary).len(), 1);

    // Step 0: one spill inside capacity.
    assert_eq!(
        tier.move_to_host(&mut arena, 0, &[logical_for(0)]).unwrap(),
        vec![0]
    );
    tier.verify_queue_integrity().expect("after spill 0");
    tier.refresh();

    // Step 1: a second spill, still inside capacity.
    assert_eq!(
        tier.move_to_host(&mut arena, 0, &[logical_for(1)]).unwrap(),
        vec![1]
    );
    tier.verify_queue_integrity().expect("after spill 1");
    assert_eq!(tier.ledger().evictions, 0, "a free slot must never evict");
    assert_eq!(tier.host_blocks(), 2);

    // Step 2: with both blocks retired, a third spill has to evict.
    tier.refresh();
    tier.retire(0).expect("retire 0");
    tier.retire(1).expect("retire 1");
    assert_eq!(
        tier.evict_victim(),
        Some(1),
        "the secondary level is evicted before the primary one"
    );
    // Expiry pinning skips a block until its deadline; in-flight protection skips
    // it outright. With both in force there is no victim at all.
    tier.pin_until(0, 99).expect("pin 0");
    tier.mark_in_flight(1).expect("in flight");
    assert_eq!(
        tier.evict_victim(),
        None,
        "a pinned primary plus an in-flight secondary leaves no victim"
    );
    tier.clear_in_flight(1).expect("clear in flight");
    tier.pin_until(0, 0).expect("unpin 0");
    assert_eq!(tier.evict_victim(), Some(1));
    assert_eq!(
        tier.move_to_host(&mut arena, 0, &[logical_for(2)]).unwrap(),
        vec![2]
    );
    assert!(tier.host_slot(1).is_none(), "the victim must be gone");
    assert!(tier.host_slot(2).is_some());
    assert_eq!(tier.ledger().evictions, 1);
    tier.verify_queue_integrity().expect("after the eviction");

    // Step 3: a prefetched fill counts a hit.
    tier.refresh();
    tier.prefetch(2).expect("prefetch");
    assert_eq!(tier.ledger().prefetch_calls, 1);
    assert_eq!(
        tier.move_to_device(&mut arena, 0, &[logical_for(2)]).unwrap(),
        vec![2]
    );
    assert_eq!(tier.ledger().prefetch_hits, 1);

    // Step 4/5: a fill that was not prefetched must not count.
    tier.refresh();
    assert_eq!(
        tier.move_to_host(&mut arena, 0, &[logical_for(3)]).unwrap(),
        vec![3]
    );
    tier.refresh();
    assert_eq!(
        tier.move_to_device(&mut arena, 0, &[logical_for(3)]).unwrap(),
        vec![3]
    );
    assert_eq!(
        tier.ledger().prefetch_hits,
        1,
        "an unprefetched fill must not count a prefetch hit"
    );
    tier.verify_queue_integrity().expect("final integrity");

    ScriptResult {
        batch_log: tier.batch_log().to_vec(),
        spills: tier.ledger().spills,
        fills: tier.ledger().fills,
        evictions: tier.ledger().evictions,
        prefetch_calls: tier.ledger().prefetch_calls,
        prefetch_hits: tier.ledger().prefetch_hits,
        host_blocks: tier.host_blocks(),
    }
}

#[test]
fn p5a1_lfru_order_and_inflight_protection() {
    assert_eq!(BLOCK_BYTES, kv_cfg().block_bytes());
    assert_eq!(MLA_REGION_BYTES, kv_cfg().mla_region_bytes());

    // -- the pure LFRU order, with exact literals --------------------------
    let entries = [
        LfruEntry {
            physical: 0,
            freq: 4,
            last_touch_step: 0,
        },
        LfruEntry {
            physical: 1,
            freq: 9,
            last_touch_step: 9,
        },
        LfruEntry {
            physical: 2,
            freq: 1,
            last_touch_step: 0,
        },
        LfruEntry {
            physical: 3,
            freq: 100,
            last_touch_step: 10,
        },
        LfruEntry {
            physical: 4,
            freq: 2,
            last_touch_step: 0,
        },
        LfruEntry {
            physical: 5,
            freq: 2,
            last_touch_step: 0,
        },
    ];
    assert_eq!(lfru_score(4, 2), 2.0);
    assert_eq!(lfru_score(3, 0), f64::INFINITY);
    assert_eq!(
        lfru_order(&entries, 10),
        vec![2, 4, 5, 0, 1],
        "score = freq/age, ties towards the smaller block, age 0 never evicted"
    );

    // In-flight protection: exact equality both ways.
    let protected: BTreeSet<u32> = [2u32].into_iter().collect();
    assert_eq!(select_lfru_victim(&entries, 10, &protected), Some(4));
    // Guard-removed variant: with the protection set emptied the same table picks
    // the protected block, which is what makes the protection load-bearing.
    assert_eq!(
        select_lfru_victim(&entries, 10, &BTreeSet::new()),
        Some(2),
        "without the protection set the victim would be the in-flight block"
    );
    assert_eq!(
        select_lfru_victim(&entries[3..4], 10, &BTreeSet::new()),
        None,
        "a block touched in the current step (age 0) is never evicted"
    );

    // -- the tier-level script, run twice ---------------------------------
    let first = run_lfru_script();
    let second = run_lfru_script();
    assert_eq!(
        first, second,
        "the same input must produce the same batch sequence twice"
    );
    assert_eq!(
        first.batch_log,
        vec![vec![0], vec![1], vec![2], vec![2], vec![3], vec![3]]
    );
    assert_eq!(first.spills, 4);
    assert_eq!(first.fills, 2);
    assert_eq!(first.evictions, 1, "capacity alone must never evict more");
    assert_eq!(first.prefetch_calls, 1);
    assert_eq!(first.prefetch_hits, 1);
    assert_eq!(first.host_blocks, 1);

    // -- ascending physical order and the one-batch-per-step rule ----------
    let (mut tier, mut arena) = boot(4);
    let logical = [logical_for(5), logical_for(2), logical_for(7)];
    assert_eq!(
        tier.move_to_host(&mut arena, 0, &logical).unwrap(),
        vec![2, 5, 7],
        "the batch is ascending by physical block, not by the input's logical order"
    );
    let err = tier
        .move_to_host(&mut arena, 0, &[logical_for(4)])
        .expect_err("a second batch in one step must be refused");
    assert_eq!(
        err.to_string(),
        "kv-tier: step 0 already moved a batch (one batch per step)",
        "the one-spill-per-block-per-step rule is the named upstream race fix"
    );
    tier.verify_queue_integrity().expect("integrity after the batch");

    // -- host tier full with nothing evictable: named failure, no block dropped --
    let (mut full, mut arena_full) = boot(2);
    assert_eq!(
        full.move_to_host(&mut arena_full, 0, &[logical_for(0)]).unwrap(),
        vec![0]
    );
    full.refresh();
    assert_eq!(
        full.move_to_host(&mut arena_full, 0, &[logical_for(1)]).unwrap(),
        vec![1]
    );
    full.refresh();
    let err = full
        .move_to_host(&mut arena_full, 0, &[logical_for(2)])
        .expect_err("a full host tier with nothing evictable must fail by name");
    assert_eq!(
        err.to_string(),
        "kv-tier: host tier full, 2 blocks pinned in-flight"
    );
    assert_eq!(full.host_blocks(), 2, "no block may be dropped");
    assert!(full.is_resident(2), "the refused spill stays on the device");
    assert!(full.host_slot(0).is_some() && full.host_slot(1).is_some());
    full.verify_queue_integrity().expect("integrity after the refusal");
    // Retiring a block makes it evictable, and the same call then succeeds.
    full.retire(1).expect("retire 1");
    assert_eq!(
        full.move_to_host(&mut arena_full, 0, &[logical_for(2)]).unwrap(),
        vec![2]
    );
    assert!(full.host_slot(1).is_none());
    assert_eq!(full.ledger().evictions, 1);

    eprintln!(
        "p5a1-lfru OK order=2,4,5,0,1 protected_victim=4 unprotected_victim=2 age0=never \
         pinned+inflight=no_victim batches={} spills={} fills={} evictions={} prefetch_calls={} \
         prefetch_hits={} ascending=2,5,7 one_batch_per_step=refused host_full=refused(named) \
         no_block_dropped=true twice_identical=true",
        first.batch_log.len(),
        first.spills,
        first.fills,
        first.evictions,
        first.prefetch_calls,
        first.prefetch_hits
    );
}

// ---------------------------------------------------------------------------
// G-P5A1-5: the spilled-block guard is load-bearing (sentinel method)
// ---------------------------------------------------------------------------

#[test]
fn p5a1_spilled_block_guard_is_load_bearing() {
    let (mut tier, mut arena) = boot(4);
    let p = 3;

    write_mla_pattern(&mut arena, p, 0x11, 0x12, 0x13);
    let original = arena.host().block_bytes(p).expect("block").to_vec();
    assert_eq!(original.len() as u64, BLOCK_BYTES);

    assert_eq!(
        tier.move_to_host(&mut arena, 0, &[logical_for(p)]).unwrap(),
        vec![p]
    );
    assert!(!tier.is_resident(p));

    // The sentinel: write it into the arena the spill just left behind. The spill
    // only read the block (D2H does not erase), so nothing else would stop a read.
    write_mla_pattern(&mut arena, p, 0xAB, 0xCD, 0xEF);
    let sentinel = arena.host().block_bytes(p).expect("block").to_vec();
    assert_ne!(sentinel, original, "the sentinel must differ from the spill");

    // (1) The guard raises by name, with the exact literal.
    let err = tier
        .guard_read(p)
        .expect_err("a read of a spilled block must be refused");
    assert_eq!(err.to_string(), "kv: block 3 is spilled, fill it before use");

    // (2) The guard-removed variant does observe the sentinel: this is the
    //     constructive proof that the guard, and not something else, is what stops
    //     a stale read.
    let seen = tier
        .read_arena_bypassing_guard(&mut arena, 0, logical_for(p))
        .expect("the guard-removed read");
    assert_eq!(seen.len() as u64, BLOCK_BYTES);
    assert_eq!(&seen[..512], &[0xABu8; 512][..]);
    assert_eq!(&seen[512..528], &[0xCDu8; 16][..]);
    assert_eq!(&seen[528..656], &[0xEFu8; 128][..]);
    assert_ne!(
        seen, original,
        "a guard-removed variant would hand back the sentinel, not the block"
    );

    // (3) Filling restores the block and opens the guard. One batch per step, so the
    //     fill belongs to the next step boundary.
    tier.refresh();
    assert_eq!(
        tier.move_to_device(&mut arena, 0, &[logical_for(p)]).unwrap(),
        vec![p]
    );
    tier.guard_read(p).expect("the block is resident again");
    assert_eq!(arena.host().block_bytes(p).expect("block"), original.as_slice());

    eprintln!(
        "p5a1-spilled-guard OK physical={p} guard=\"kv: block 3 is spilled, fill it before use\" \
         bypass_read_the_sentinel=true fill_restored=true block_bytes={BLOCK_BYTES}"
    );
}

// ---------------------------------------------------------------------------
// G-P5A1-6: the MLA region and the indexer-K region move together
// ---------------------------------------------------------------------------

/// A mover that hands back only the MLA region: "move only half", constructed.
struct HalfMover<'a> {
    inner: &'a mut HostTwinArena,
    mla_region_bytes: usize,
}

impl BlockMover for HalfMover<'_> {
    fn physical_blocks(&self, req: u32, logical: &[u32]) -> Result<Vec<u32>> {
        self.inner.physical_blocks(req, logical)
    }

    fn spill_blocks(&mut self, req: u32, logical: &[u32]) -> Result<Vec<Vec<u8>>> {
        let mut payloads = self.inner.spill_blocks(req, logical)?;
        for payload in &mut payloads {
            payload.truncate(self.mla_region_bytes);
        }
        Ok(payloads)
    }

    fn fill_blocks(&mut self, req: u32, logical: &[u32], payloads: &[Vec<u8>]) -> Result<()> {
        self.inner.fill_blocks(req, logical, payloads)
    }
}

#[test]
fn p5a1_mla_and_indexer_rows_move_together() {
    let (mut tier, mut arena) = boot(4);
    let p = 5;
    let mla = MLA_REGION_BYTES as usize;

    write_mla_pattern(&mut arena, p, 0x21, 0x22, 0x23);
    write_indexer_pattern(&mut arena, p, 1, 0x31);
    write_indexer_pattern(&mut arena, p, 3, 0x32);
    let whole = arena.host().block_bytes(p).expect("block").to_vec();
    assert_eq!(whole.len() as u64, BLOCK_BYTES);
    assert_eq!(&whole[mla..mla + 132], &[0x31u8; 132][..]);
    assert_eq!(&whole[mla + 132..mla + 264], &[0x32u8; 132][..]);

    // One spill call carries both regions.
    assert_eq!(
        tier.move_to_host(&mut arena, 0, &[logical_for(p)]).unwrap(),
        vec![p]
    );
    let slot = tier.host_slot(p).expect("host slot").clone();
    assert_eq!(slot.payload.len() as u64, BLOCK_BYTES);
    assert_eq!(&slot.payload[..512], &[0x21u8; 512][..]);
    assert_eq!(&slot.payload[mla..mla + 132], &[0x31u8; 132][..]);
    assert_eq!(&slot.payload[mla + 132..mla + 264], &[0x32u8; 132][..]);

    // One fill call returns both regions, byte for byte (the next step boundary: one
    // batch per step).
    write_mla_pattern(&mut arena, p, 0xEE, 0xEE, 0xEE);
    write_indexer_pattern(&mut arena, p, 1, 0xEE);
    tier.refresh();
    assert_eq!(
        tier.move_to_device(&mut arena, 0, &[logical_for(p)]).unwrap(),
        vec![p]
    );
    assert_eq!(arena.host().block_bytes(p).expect("block"), whole.as_slice());

    // Negative 1: a mover that drops the indexer region is refused by name, and
    // nothing is mutated (fail-fast).
    let (mut tier2, mut arena2) = boot(4);
    {
        let mut half = HalfMover {
            inner: &mut arena2,
            mla_region_bytes: mla,
        };
        let err = tier2
            .move_to_host(&mut half, 0, &[logical_for(p)])
            .expect_err("a half move must be refused");
        assert_eq!(
            err.to_string(),
            format!(
                "kv-tier: indexer row missing for physical block {p} (payload is {mla} B, a whole \
                 block is {BLOCK_BYTES} B: the MLA region and the indexer-K region move in the \
                 same call)"
            )
        );
    }
    assert!(tier2.is_resident(p), "a refused move must not change the tier");
    assert_eq!(tier2.host_blocks(), 0);

    // Negative 2: a hand-built half slot is refused at both entrances.
    let (mut tier3, _arena3) = boot(4);
    let half_slot = HostSlot::new(
        p,
        0,
        HostLevel::Primary,
        RetentionPriority::Normal,
        vec![0u8; mla],
    );
    let err = tier3
        .check_whole_block(&half_slot)
        .expect_err("a hand-built half slot must be refused");
    assert_eq!(
        err.to_string(),
        format!(
            "kv-tier: indexer row missing for physical block {p} (payload is {mla} B, a whole \
             block is {BLOCK_BYTES} B: the MLA region and the indexer-K region move in the same \
             call)"
        )
    );
    let err = tier3
        .install_slot(half_slot)
        .expect_err("a hand-built half slot must not install");
    assert!(err.to_string().starts_with(&format!(
        "kv-tier: indexer row missing for physical block {p}"
    )));
    assert_eq!(tier3.host_blocks(), 0);

    eprintln!(
        "p5a1-whole-block OK physical={p} block_bytes={BLOCK_BYTES} mla_bytes={MLA_REGION_BYTES} \
         indexer_rows=2 half_mover=refused half_slot=refused roundtrip=byte-identical"
    );
}

// ---------------------------------------------------------------------------
// G-P5A1-7: the capture window forbids tier moves
// ---------------------------------------------------------------------------

/// The forbidden operations of gate G-P5A1-7(a), exactly as the spec lists them.
const FORBIDDEN_IN_CAPTURE: [&str; 11] = [
    "DeviceBuf::alloc",
    ".write(",
    ".read(",
    "pinned_alloc",
    "h2d_async",
    "d2h_async",
    ".sync(",
    "read_block",
    "read_topk",
    "fill_blocks",
    "spill_blocks",
];

fn read_rust_sources(dir: &Path) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&current)
            .expect("read_dir")
            .map(|e| e.expect("dir entry").path())
            .collect();
        entries.sort();
        for entry in entries {
            if entry.is_dir() {
                stack.push(entry);
            } else if entry.extension().map(|e| e == "rs").unwrap_or(false) {
                let text = std::fs::read_to_string(&entry).expect("source file");
                out.push((entry.display().to_string(), text));
            }
        }
    }
    out
}

/// Blank out comments and string/char literals (and any non-ASCII byte), so a
/// forbidden op cannot hide in prose and cannot be faked by a string.
fn strip_code(src: &str) -> String {
    let mut bytes: Vec<u8> = src
        .bytes()
        .map(|b| if b < 0x80 { b } else { b' ' })
        .collect();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        let c = bytes[i];
        if c == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            while i < n && bytes[i] != b'\n' {
                bytes[i] = b' ';
                i += 1;
            }
        } else if c == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            bytes[i] = b' ';
            bytes[i + 1] = b' ';
            i += 2;
            while i < n {
                if bytes[i] == b'*' && i + 1 < n && bytes[i + 1] == b'/' {
                    bytes[i] = b' ';
                    bytes[i + 1] = b' ';
                    i += 2;
                    break;
                }
                if bytes[i] != b'\n' {
                    bytes[i] = b' ';
                }
                i += 1;
            }
        } else if c == b'"' {
            bytes[i] = b' ';
            i += 1;
            while i < n {
                if bytes[i] == b'\\' {
                    bytes[i] = b' ';
                    i += 1;
                    if i < n {
                        bytes[i] = b' ';
                        i += 1;
                    }
                } else if bytes[i] == b'"' {
                    bytes[i] = b' ';
                    i += 1;
                    break;
                } else {
                    if bytes[i] != b'\n' {
                        bytes[i] = b' ';
                    }
                    i += 1;
                }
            }
        } else if c == b'\'' {
            let mut k = i + 1;
            let mut closed = false;
            while k < n && k <= i + 3 {
                if bytes[k] == b'\\' {
                    k += 2;
                    continue;
                }
                if bytes[k] == b'\'' {
                    closed = true;
                    break;
                }
                if bytes[k] == b'\n' {
                    break;
                }
                k += 1;
            }
            if closed {
                for byte in bytes.iter_mut().take(k.min(n - 1) + 1).skip(i) {
                    if *byte != b'\n' {
                        *byte = b' ';
                    }
                }
                i = k + 1;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    String::from_utf8(bytes).expect("ascii after stripping")
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// One parsed function definition: a top-level free function (`owner == None`) or a
/// method of `owner` (the type of the enclosing `impl` block).
#[derive(Debug, Clone)]
struct FnDef {
    owner: Option<String>,
    name: String,
    body: String,
    file: String,
}

/// A definition identity. The name alone is not an identity: two `impl` blocks in
/// different modules may each define `fn alloc`, and following the *name* is what
/// produced the false positive this walker was rewritten to remove.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct DefKey {
    owner: Option<String>,
    name: String,
    file: String,
}

impl DefKey {
    fn rendered(&self) -> String {
        match &self.owner {
            Some(owner) => format!("{owner}::{}", self.name),
            None => self.name.clone(),
        }
    }
}

/// The byte offset of the `}` closing the `{` at `open` (braces only; the source is
/// already stripped of comments and string/char literals).
fn body_end(b: &[u8], open: usize) -> usize {
    let n = b.len();
    let mut depth = 0i32;
    let mut k = open;
    while k < n {
        match b[k] {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return k;
                }
            }
            _ => {}
        }
        k += 1;
    }
    n.saturating_sub(1)
}

/// The `{ ... }` range of every `impl` block, with the type it is an `impl` for:
/// the last identifier at angle-bracket depth 0 in the header (`impl<T> Foo<T>`
/// and `impl Trait for Foo` both give `Foo`).
fn impl_ranges(src: &str) -> Vec<(usize, usize, String)> {
    let b = src.as_bytes();
    let n = b.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 4 <= n {
        let is_impl = b[i..i + 4] == *b"impl"
            && (i == 0 || !is_ident(b[i - 1]))
            && (i + 4 == n || !is_ident(b[i + 4]));
        if !is_impl {
            i += 1;
            continue;
        }
        let mut j = i + 4;
        let mut angle = 0i32;
        let mut owner: Option<String> = None;
        while j < n {
            match b[j] {
                b'<' => angle += 1,
                b'>' => angle -= 1,
                b'{' if angle <= 0 => break,
                _ => {}
            }
            if is_ident_start(b[j]) && (j == 0 || !is_ident(b[j - 1])) {
                let start = j;
                let mut k = j;
                while k < n && is_ident(b[k]) {
                    k += 1;
                }
                if angle <= 0 {
                    owner = Some(src[start..k].to_string());
                }
                j = k;
                continue;
            }
            j += 1;
        }
        if j < n && b[j] == b'{' {
            let end = body_end(b, j);
            if let Some(owner) = owner {
                out.push((j, end, owner));
            }
            i = end + 1;
            continue;
        }
        i += 1;
    }
    out
}

/// Every `fn <name>` definition in one source as `(name, body_start, body_end)`.
/// Declaration-only trait methods (`fn f(...);`) yield no body and are skipped.
fn collect_fn_spans(src: &str) -> Vec<(String, usize, usize)> {
    let b = src.as_bytes();
    let n = b.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let is_fn = b[i] == b'f'
            && i + 2 < n
            && b[i + 1] == b'n'
            && (i == 0 || !is_ident(b[i - 1]))
            && (b[i + 2] == b' ' || b[i + 2] == b'\t' || b[i + 2] == b'\n');
        if !is_fn {
            i += 1;
            continue;
        }
        let mut j = i + 2;
        while j < n && !is_ident_start(b[j]) {
            j += 1;
        }
        let name_start = j;
        while j < n && is_ident(b[j]) {
            j += 1;
        }
        let name = src[name_start..j].to_string();
        let mut depth = 0i32;
        let mut body_start = None;
        while j < n {
            match b[j] {
                b'(' => depth += 1,
                b')' => depth -= 1,
                b';' if depth == 0 => break,
                b'{' if depth == 0 => {
                    body_start = Some(j);
                    break;
                }
                _ => {}
            }
            j += 1;
        }
        let Some(start) = body_start else {
            i = name_start.max(i + 1);
            continue;
        };
        let end = body_end(b, start);
        out.push((name, start, end));
        i = name_start.max(i + 1);
    }
    out
}

/// Parse one file into definitions, tagging every `fn` with the innermost `impl`
/// type that contains it (`None` for a top-level free function).
fn parse_defs(path: &str, src: &str) -> Vec<FnDef> {
    let stripped = strip_code(src);
    let impls = impl_ranges(&stripped);
    let mut out = Vec::new();
    for (name, start, end) in collect_fn_spans(&stripped) {
        let mut owner: Option<(usize, &String)> = None;
        for (s, e, ty) in &impls {
            if start >= *s && start < *e && owner.is_none_or(|(best, _)| e - s < best) {
                owner = Some((e - s, ty));
            }
        }
        out.push(FnDef {
            owner: owner.map(|(_, ty)| ty.clone()),
            name,
            body: stripped[start..=end].to_string(),
            file: path.to_string(),
        });
    }
    out
}

/// A call site the walker will follow. Only forms whose *definition* is known
/// statically are followed, so a same-named `fn` in an unrelated `impl` block is
/// not reachability (that name collision was the walker's false positive).
#[derive(Debug, Clone, PartialEq, Eq)]
enum CallTarget {
    /// A bare `name(` in the caller's own module, or `crate::a::b::name(`.
    Free { module: Option<String>, name: String },
    /// `Type::method(`, `Self::method(` or `self.method(` inside `impl Type`.
    Method { owner: String, name: String },
}

/// What a source corpus' walk produced.
#[derive(Debug, Default)]
struct ClosureReport {
    /// The rendered `owner::name` (or `name`) of every reachable definition.
    reachable: Vec<String>,
    /// `(rendered name, forbidden token)` for every token found in a reachable body.
    hits: Vec<(String, String)>,
    /// Definitions whose bodies were scanned (the vacuity guard).
    scanned_keys: usize,
}

impl ClosureReport {
    fn contains(&self, rendered: &str) -> bool {
        self.reachable.iter().any(|name| name == rendered)
    }
}

fn build_index(files: &[(String, String)]) -> BTreeMap<DefKey, Vec<FnDef>> {
    let mut index: BTreeMap<DefKey, Vec<FnDef>> = BTreeMap::new();
    for (path, src) in files {
        for def in parse_defs(path, src) {
            index
                .entry(DefKey {
                    owner: def.owner.clone(),
                    name: def.name.clone(),
                    file: def.file.clone(),
                })
                .or_default()
                .push(def);
        }
    }
    index
}

/// Skip a balanced `<...>` starting at `open`.
fn skip_angles(b: &[u8], open: usize) -> usize {
    let n = b.len();
    let mut depth = 0i32;
    let mut k = open;
    while k < n {
        match b[k] {
            b'<' => depth += 1,
            b'>' => {
                depth -= 1;
                if depth == 0 {
                    return k + 1;
                }
            }
            _ => {}
        }
        k += 1;
    }
    n
}

/// The followable targets of a `::`-qualified path.
///
/// A single segment is a same-module free call; two segments are an associated
/// item (`Type::method`, `Self::method`); three or more are `crate::module::name`
/// or `crate::module::Type::method`. External crate paths (for example
/// `mimo26f_kernels::host::DeviceBuf::alloc`) are not followed: their sources are not
/// in the corpus, and a forbidden op written in the caller's own body is still
/// caught by the token scan of that body.
fn targets_from_path(segments: &[String]) -> Vec<CallTarget> {
    match segments.len() {
        0 => Vec::new(),
        1 => vec![CallTarget::Free {
            module: None,
            name: segments[0].clone(),
        }],
        2 => vec![CallTarget::Method {
            owner: segments[0].clone(),
            name: segments[1].clone(),
        }],
        _ => {
            if segments[0] != "crate" {
                return Vec::new();
            }
            let name = segments[segments.len() - 1].clone();
            let mut out = vec![CallTarget::Free {
                module: Some(segments[1..segments.len() - 1].join("/")),
                name: name.clone(),
            }];
            if segments.len() >= 4 {
                out.push(CallTarget::Method {
                    owner: segments[segments.len() - 2].clone(),
                    name,
                });
            }
            out
        }
    }
}

/// Every followable call site in `body`, with the enclosing `impl` type when there
/// is one. A receiver-typed call (`.name(`) is deliberately **not** followed by
/// name; the single exception is `self.name(`, whose type is statically known.
fn call_targets(body: &str, owner: Option<&str>) -> Vec<CallTarget> {
    let b = body.as_bytes();
    let n = b.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        if !is_ident_start(b[i]) || (i > 0 && is_ident(b[i - 1])) {
            i += 1;
            continue;
        }
        let mut self_call = false;
        if i > 0 && b[i - 1] == b'.' {
            let dot = i - 1;
            let mut q = dot;
            while q > 0 && is_ident(b[q - 1]) {
                q -= 1;
            }
            if &body[q..dot] == "self" && owner.is_some() {
                self_call = true;
            } else {
                i += 1;
                continue;
            }
        }
        let mut segments: Vec<String> = Vec::new();
        let mut cursor = i;
        loop {
            let seg_start = cursor;
            let mut e = cursor;
            while e < n && is_ident(b[e]) {
                e += 1;
            }
            segments.push(body[seg_start..e].to_string());
            cursor = e;
            let mut k = cursor;
            while k < n && b[k].is_ascii_whitespace() {
                k += 1;
            }
            if k + 1 < n && b[k] == b':' && b[k + 1] == b':' {
                k += 2;
                while k < n && b[k].is_ascii_whitespace() {
                    k += 1;
                }
                if k < n && b[k] == b'<' {
                    k = skip_angles(b, k);
                    while k < n && b[k].is_ascii_whitespace() {
                        k += 1;
                    }
                }
                if k < n && is_ident_start(b[k]) {
                    cursor = k;
                    continue;
                }
            }
            break;
        }
        let mut k = cursor;
        while k < n && b[k].is_ascii_whitespace() {
            k += 1;
        }
        if k < n && b[k] == b'(' {
            if self_call {
                if let Some(owner) = owner {
                    out.push(CallTarget::Method {
                        owner: owner.to_string(),
                        name: segments[0].clone(),
                    });
                }
            } else {
                out.extend(targets_from_path(&segments));
            }
        }
        i = cursor.max(i + 1);
    }
    out
}

/// True when `file` is the module file of the module path `segments`.
fn module_matches(file: &str, module: &str) -> bool {
    file.ends_with(&format!("{module}.rs")) || file.ends_with(&format!("{module}/mod.rs"))
}

/// The definitions a target resolves to, given the caller's file.
///
/// A bare call is resolved **within the caller's own file first**; the crate-wide
/// name fallback covers a `use`-imported item (a documented residual: two modules
/// that both define a same-named free function are then both scanned).
fn resolve_target(
    index: &BTreeMap<DefKey, Vec<FnDef>>,
    target: &CallTarget,
    from_file: &str,
) -> Vec<DefKey> {
    let mut out = Vec::new();
    for key in index.keys() {
        let hit = match target {
            CallTarget::Method { owner, name } => {
                key.owner.as_deref() == Some(owner.as_str()) && &key.name == name
            }
            CallTarget::Free { module: None, name } => {
                key.owner.is_none() && &key.name == name && key.file == from_file
            }
            CallTarget::Free {
                module: Some(module),
                name,
            } => key.owner.is_none() && &key.name == name && module_matches(&key.file, module),
        };
        if hit {
            out.push(key.clone());
        }
    }
    if out.is_empty() {
        if let CallTarget::Free { module: None, name } = target {
            for key in index.keys() {
                if key.owner.is_none() && &key.name == name {
                    out.push(key.clone());
                }
            }
        }
    }
    out
}

/// The reachable-definition closure of `entry` over the supplied corpus, plus the
/// forbidden tokens found in the reachable bodies (gate G-P5A1-7a).
fn reachable_closure(sources: &[(String, String)], entry: &str) -> ClosureReport {
    let index = build_index(sources);
    let mut work: Vec<DefKey> = index
        .keys()
        .filter(|key| key.owner.is_none() && key.name == entry)
        .cloned()
        .collect();
    let mut seen: BTreeSet<DefKey> = BTreeSet::new();
    while let Some(key) = work.pop() {
        if !seen.insert(key.clone()) {
            continue;
        }
        let Some(defs) = index.get(&key) else {
            continue;
        };
        for def in defs {
            for target in call_targets(&def.body, def.owner.as_deref()) {
                for next in resolve_target(&index, &target, &def.file) {
                    if !seen.contains(&next) {
                        work.push(next);
                    }
                }
            }
        }
    }
    let mut report = ClosureReport::default();
    for key in &seen {
        let Some(defs) = index.get(key) else {
            continue;
        };
        report.scanned_keys += 1;
        let rendered = key.rendered();
        report.reachable.push(rendered.clone());
        for def in defs {
            for token in FORBIDDEN_IN_CAPTURE {
                if def.body.contains(token) {
                    report.hits.push((rendered.clone(), token.to_string()));
                }
            }
        }
    }
    report.reachable.sort();
    report.reachable.dedup();
    report
}

/// Synthetic corpus: a top-level helper in a **second** file that calls
/// `fill_blocks`, called bare from the entry (the hidden-helper red proof).
fn synthetic_hidden_top_level_helper() -> Vec<(String, String)> {
    vec![
        (
            "src/device_step.rs".to_string(),
            "fn run_capture_body() -> u32 { hidden_helper() }\n".to_string(),
        ),
        (
            "src/elsewhere.rs".to_string(),
            "fn hidden_helper() -> u32 { fill_blocks() }\nfn fill_blocks() -> u32 { 1 }\n"
                .to_string(),
        ),
    ]
}

/// Synthetic corpus of the regression: an `impl` method named `alloc` whose body
/// does the host round trip, **not** called from the entry, while the reachable
/// body merely mentions `KvTables::new(` and `.alloc(`.
fn synthetic_unrelated_impl() -> Vec<(String, String)> {
    vec![
        (
            "src/device_step.rs".to_string(),
            "fn run_capture_body() -> u32 {\n    let table = KvTables::new(1, 1, 128);\n    \
             let scratch = block_buf.alloc(16);\n    let _ = table;\n    let _ = scratch;\n    0\n}\n"
                .to_string(),
        ),
        (
            "src/forward_device.rs".to_string(),
            "struct WeightArena;\nimpl WeightArena {\n    pub fn alloc(&mut self, bytes: usize) \
             -> usize {\n        let _ = DeviceBuf::alloc(bytes);\n        bytes\n    }\n    \
             pub fn new() -> Self { WeightArena }\n}\n"
                .to_string(),
        ),
    ]
}

/// Synthetic corpus: a `Type::method(` edge must resolve to the impl method.
fn synthetic_method_edge() -> Vec<(String, String)> {
    vec![
        (
            "src/device_step.rs".to_string(),
            "fn run_capture_body() -> u32 { Helper::leak() }\n".to_string(),
        ),
        (
            "src/elsewhere.rs".to_string(),
            "struct Helper;\nimpl Helper {\n    fn leak() -> u32 {\n        d2h_async()\n    }\n}\n"
                .to_string(),
        ),
    ]
}

/// Synthetic corpus: a `crate::module::name(` edge must resolve to the module's
/// top-level free function.
fn synthetic_module_path() -> Vec<(String, String)> {
    vec![
        (
            "src/device_step.rs".to_string(),
            "fn run_capture_body() -> u32 { crate::weights::plan::helper() }\n".to_string(),
        ),
        (
            "src/weights/plan.rs".to_string(),
            "fn helper() -> u32 { h2d_async() }\n".to_string(),
        ),
    ]
}

#[test]
fn p5a1_capture_window_forbids_tier_moves() {
    // (a) The reachable-definition closure of the capture body, over all of src.
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let files = read_rust_sources(&src_dir);
    assert!(files.len() >= 15, "the engine source tree must be scanned");
    let report = reachable_closure(&files, "run_capture_body");
    assert!(
        report.contains("run_capture_body"),
        "run_capture_body must resolve, otherwise this check is vacuous"
    );
    assert!(report.scanned_keys >= 1, "the walk must scan the entry's body");
    assert!(
        report.hits.is_empty(),
        "no function reachable from run_capture_body may contain a host round trip: {:?}",
        report.hits
    );

    // Walker self-tests over synthetic corpora: the durable defence against the
    // name-collision false positive (an unrelated module's `fn alloc`/`fn new` is
    // not reachability). The first two are the positive and the negative the fix
    // must satisfy; the others pin the `Type::method` and `crate::module::name`
    // edges, and the loop re-checks every forbidden token separately.
    let hidden = reachable_closure(&synthetic_hidden_top_level_helper(), "run_capture_body");
    assert!(
        hidden.contains("run_capture_body") && hidden.contains("hidden_helper"),
        "a bare call must reach a top-level helper in another file: {:?}",
        hidden.reachable
    );
    assert!(
        hidden
            .hits
            .iter()
            .any(|(name, token)| name == "hidden_helper" && token == "fill_blocks"),
        "the hidden top-level helper's fill_blocks must be flagged: {:?}",
        hidden.hits
    );
    for token in FORBIDDEN_IN_CAPTURE {
        let corpus = vec![
            (
                "src/device_step.rs".to_string(),
                "fn run_capture_body() -> u32 { hidden_helper() }\n".to_string(),
            ),
            (
                "src/elsewhere.rs".to_string(),
                format!("fn hidden_helper() -> u32 {{ {token} 0 }}\n"),
            ),
        ];
        let scanned = reachable_closure(&corpus, "run_capture_body");
        assert!(
            scanned
                .hits
                .iter()
                .any(|(name, hit)| name == "hidden_helper" && hit == token),
            "every forbidden token must be caught when a helper in another file carries it \
             ('{token}'): {:?}",
            scanned.hits
        );
    }

    // Negative: the exact regression. The unrelated `impl WeightArena { fn alloc }`
    // must not be reachable, so its DeviceBuf::alloc must not be reported.
    let unrelated = reachable_closure(&synthetic_unrelated_impl(), "run_capture_body");
    assert!(
        unrelated.contains("run_capture_body") && unrelated.reachable.len() == 1,
        "an unrelated impl method must not be reachable: {:?}",
        unrelated.reachable
    );
    assert!(
        unrelated.hits.is_empty(),
        "an unrelated impl method named `alloc`/`new` must not be flagged: {:?}",
        unrelated.hits
    );

    // Positive: `Type::method(` resolves to the impl method ...
    let method_edge = reachable_closure(&synthetic_method_edge(), "run_capture_body");
    assert!(
        method_edge.contains("Helper::leak"),
        "a Type::method call must resolve to the impl method: {:?}",
        method_edge.reachable
    );
    assert!(
        method_edge
            .hits
            .iter()
            .any(|(name, token)| name == "Helper::leak" && token == "d2h_async"),
        "{:?}",
        method_edge.hits
    );
    // ... and `crate::module::name(` resolves to the module's free function.
    let module_edge = reachable_closure(&synthetic_module_path(), "run_capture_body");
    assert!(
        module_edge.contains("helper"),
        "a crate::module::name call must resolve to that module's free function: {:?}",
        module_edge.reachable
    );
    assert!(
        module_edge.hits.iter().any(|(_, token)| token == "h2d_async"),
        "{:?}",
        module_edge.hits
    );

    // (b) Runtime: inside a real capture window the mover entry refuses by name.
    // The kernel `Error` is a `&'static str`, so the message is leaked through the
    // crate's own convention (`Box::leak`) to travel as the graph error.
    let (mut tier, mut arena) = boot(4);
    let stream = Stream::new_nonblocking().expect("stream");
    assert!(!CaptureGuard::active());

    let captured = Graph::capture_on(&stream, || {
        tier.move_to_host(&mut arena, 0, &[logical_for(3)])
            .map(|_| ())
            .map_err(|e| mimo26f_kernels::Error(Box::leak(e.to_string().into_boxed_str())))
    });
    let err = match captured {
        Ok(_) => panic!("a tier move inside a capture window must be refused"),
        Err(e) => e,
    };
    assert_eq!(
        err.0, EXPECTED_CAPTURE_REFUSAL,
        "the refusal must be the tier's own explicit CaptureGuard check"
    );
    assert!(!CaptureGuard::active(), "the capture guard must be released");
    assert!(tier.is_resident(3), "a refused move must not mutate the tier");
    assert_eq!(tier.host_blocks(), 0);

    // Known-bad control: outside the window the very same call is allowed, so the
    // refusal above is the guard and not an unrelated precondition.
    assert_eq!(
        tier.move_to_host(&mut arena, 0, &[logical_for(3)]).unwrap(),
        vec![3]
    );

    eprintln!(
        "p5a1-capture-legality OK files={} reachable_functions={} forbidden_hits={} \
         walker_self_tests=5 runtime_refusal=named capture_guard_explicit=true \
         outside_window=allowed",
        files.len(),
        report.reachable.len(),
        report.hits.len()
    );
}

// ---------------------------------------------------------------------------
// G-P5A1-13: step-boundary mutual exclusion
// ---------------------------------------------------------------------------

#[test]
fn p5a1_tier_moves_are_refused_inside_a_step() {
    let (mut tier, mut arena) = boot(4);

    // Normal sequencing succeeds twice.
    for _ in 0..2 {
        let window = tier.begin_step().expect("a step window opens");
        drop(window);
    }

    // A nested step window is refused.
    let window = tier.begin_step().expect("a step window opens");
    let err = tier
        .begin_step()
        .expect_err("a nested step window must be refused");
    assert!(err.to_string().contains("already active (in_step)"), "{err}");

    // A move inside a step is refused, naming `in_step`.
    let err = tier
        .move_to_host(&mut arena, 0, &[logical_for(3)])
        .expect_err("a move inside a step must be refused");
    assert_eq!(
        err.to_string(),
        "kv-tier: move refused: a step window is active (in_step); tier block moves happen only \
         at a step boundary"
    );
    drop(window);

    // The fill direction is refused by the same guard.
    let window = tier.begin_step().expect("a step window opens");
    let err = tier
        .move_to_device(&mut arena, 0, &[logical_for(3)])
        .expect_err("a fill inside a step must be refused");
    assert!(err.to_string().contains("in_step"), "{err}");
    drop(window);

    // Opening a step while a move is in flight is refused, naming `moving`.
    let batch = tier.begin_move_batch().expect("a move batch opens");
    let err = tier
        .begin_step()
        .expect_err("a step while a move is in flight must be refused");
    assert_eq!(
        err.to_string(),
        "kv-tier: step window refused: a tier move is in flight (moving); opening a step while a \
         move is in flight is refused"
    );
    // A second move batch is refused by the same state.
    let err = tier
        .begin_move_batch()
        .expect_err("a second move batch must be refused");
    assert!(err.to_string().contains("moving"), "{err}");
    drop(batch);

    // Once the batch drains, both directions work again.
    let window = tier.begin_step().expect("a step window opens");
    drop(window);
    assert_eq!(
        tier.move_to_host(&mut arena, 0, &[logical_for(3)]).unwrap(),
        vec![3]
    );
    tier.refresh();
    for _ in 0..2 {
        let window = tier.begin_step().expect("a step window opens after a refresh");
        drop(window);
    }
    tier.verify_queue_integrity().expect("final integrity");

    eprintln!(
        "p5a1-step-window OK normal_sequence=2x moves_inside_step=refused(in_step) \
         step_while_moving=refused(moving) second_batch=refused(moving) after_drain=allowed"
    );
}

// ---------------------------------------------------------------------------
// G-P5A1-15: the 1M capacity literals, recomputed from the geometry
// ---------------------------------------------------------------------------

/// 44 GiB: the per-card KV budget of the parallel plan.
const KV_BUDGET_GIB: u64 = 44;

/// The gate's criteria are equalities with exact literals, so every number travels
/// through this checker; feeding it a perturbed computation is a real rejection.
fn exact(name: &str, got: u64, want: u64) -> Result<()> {
    if got != want {
        return Err(Error::new(format!(
            "p5a1-one-m: {name} = {got}, expected {want}"
        )));
    }
    Ok(())
}

/// The per-token KV budget from its geometry parts, so a one-byte perturbation is
/// constructible without touching `KvConfig`.
fn per_token_from_parts(layers: u64, full_layers: u64, mla_bytes: u64, row_bytes: u64) -> u64 {
    layers * mla_bytes + full_layers * row_bytes
}

/// G-P5A1-15: the 1M capacity numbers, all exact, all derived from
/// `KvConfig`/`KvGeometry`/`KvHost` rather than re-typed here.
#[test]
fn p5a1_one_m_capacity_literals() {
    // The real geometry: 78 trunk layers; the 21 `full` layers of `indexer_types`
    // ({0,1,2} plus every i >= 6 with (i - 6) % 4 == 0); FP8 KV;
    // 128-token blocks. 1M = 2^20 = 1 048 576 tokens.
    let full_layers: Vec<u16> = (0..78u16)
        .filter(|&i| i <= 2 || (i >= 6 && (i - 6) % 4 == 0))
        .collect();
    assert_eq!(full_layers.len(), 21, "the full-layer schedule");
    let cfg = KvConfig {
        layers: 78,
        full_layers,
        block_tokens: 128,
        max_tokens: 1 << 20,
        dtype: KvDtype::Fp8E4M3,
    };

    // (1) Per-token bytes: the config accessor, and independently the parts.
    let per_token_bytes = cfg.per_token_bytes();
    let parts = per_token_from_parts(
        cfg.layers as u64,
        cfg.full_layers.len() as u64,
        KvDtype::Fp8E4M3.mla_bytes() as u64,
        KvDtype::Fp8E4M3.indexer_row_bytes() as u64,
    );
    exact("per_token", per_token_bytes.total, 53_940).expect("per_token");
    exact("per_token_from_parts", parts, 53_940).expect("the parts must agree");
    exact("per_token_mla", per_token_bytes.mla, 51_168).expect("the MLA part");
    exact("per_token_indexer", per_token_bytes.indexer, 2_772).expect("the indexer part");
    exact("block_tokens", cfg.block_tokens as u64, 128).expect("block_tokens");

    // (2) One block's payload, through `KvConfig` and through `KvGeometry`.
    let one_m_blocks = cfg.blocks_per_request() as u64;
    exact("one_m_blocks", one_m_blocks, 8_192).expect("the 1M block count");
    let block_bytes = cfg.block_bytes();
    exact("block_bytes", block_bytes, 6_904_320).expect("block_bytes");
    let geom = cfg
        .geometry(one_m_blocks as u32, one_m_blocks as u32)
        .expect("1M geometry");
    exact("geometry.block_bytes", geom.block_bytes, 6_904_320).expect("geometry block_bytes");
    exact("geometry.per_token_mla", geom.per_token_mla as u64, 656).expect("packed MLA row");
    exact("geometry.row_bytes", geom.row_bytes as u64, 132).expect("indexer K row");
    exact("geometry.layers", geom.layers as u64, 78).expect("geometry layers");
    exact("geometry.full_layers", geom.full_layers as u64, 21).expect("geometry full layers");
    exact("geometry.block_tokens", geom.block_tokens as u64, 128).expect("geometry block_tokens");

    // `KvHost` (its own API) must hand out payloads of exactly that length, and
    // `KvConfig::capacity` the whole 1M byte count.
    let host = KvHost::with_blocks(cfg.clone(), 2).expect("a two-block host twin");
    assert_eq!(host.physical_blocks(), 2);
    exact(
        "KvHost.block_bytes",
        host.block_bytes(1).expect("block 1").len() as u64,
        6_904_320,
    )
    .expect("the host twin's payload length");
    let capacity = cfg.capacity(one_m_blocks as u32).expect("1M capacity");
    exact("one_m_bytes", capacity.bytes, 56_560_189_440).expect("the 1M byte count");
    exact("one_m_tokens", capacity.tokens as u64, 1_048_576).expect("the 1M token count");
    assert_eq!(capacity.tokens as u64, 1u64 << 20, "1M is 2^20 exactly");

    // (3) The resident/host split against the 44 GiB budget.
    let kv_budget_bytes = KV_BUDGET_GIB * 1024 * 1024 * 1024;
    exact("kv_budget_bytes", kv_budget_bytes, 47_244_640_256).expect("44 GiB");
    let resident_blocks = kv_budget_bytes / block_bytes; // floor
    let remainder = kv_budget_bytes % block_bytes;
    exact("resident_blocks", resident_blocks, 6_842).expect("the resident block count");
    exact("remainder", remainder, 5_282_816).expect("the 44 GiB remainder");
    assert_eq!(
        resident_blocks * block_bytes + remainder,
        kv_budget_bytes,
        "floor + remainder must reconstitute the budget exactly"
    );
    let host_blocks = one_m_blocks - resident_blocks;
    exact("host_blocks", host_blocks, 1_350).expect("the host block count");
    exact(
        "host_blocks_bytes",
        host_blocks * block_bytes,
        9_320_832_000,
    )
    .expect("the host tier's bytes (distinct from the deficit)");
    let deficit_bytes = capacity.bytes - kv_budget_bytes;
    exact("deficit_bytes", deficit_bytes, 9_315_549_184).expect("the deficit");

    // Negative (1): the spec's one-byte mutation, 53 940 -> 53 939, must break the
    // literal. It is constructed from the same parts (one byte short in total), so
    // the rejected value is a computed budget, not a bare constant.
    let perturbed = per_token_from_parts(78, 21, 656, 132) - 1;
    exact("perturbed_per_token", perturbed, 53_939).expect("exactly one byte less");
    assert_ne!(perturbed, per_token_bytes.total);
    let err = exact("per_token", perturbed, 53_940)
        .expect_err("a one-byte per-token perturbation must be rejected");
    assert_eq!(err.to_string(), "p5a1-one-m: per_token = 53939, expected 53940");
    // The same mutation on the indexer width (one byte less per full layer, 21 bytes
    // in total) is rejected as well: the check is an equality, not a tolerance.
    let per_layer_short = per_token_from_parts(78, 21, 656, 131);
    exact("per_layer_short", per_layer_short, 53_919).expect("21 bytes less");
    exact("per_token", per_layer_short, 53_940)
        .expect_err("an off-by-one indexer width must be rejected too");

    // Negative (2): rounding instead of flooring must break it. The exact quotient
    // leaves more than half a block (remainder 5 282 816 of 6 904 320), so half-up
    // rounding and the ceiling both give 6843 - one block more than the budget holds.
    let rounded_half_up = (kv_budget_bytes + block_bytes / 2) / block_bytes;
    let rounded_up = kv_budget_bytes.div_ceil(block_bytes);
    exact("rounded_half_up", rounded_half_up, 6_843).expect("the half-up count");
    exact("rounded_up", rounded_up, 6_843).expect("the ceiling count");
    assert_eq!(rounded_half_up, rounded_up);
    assert!(
        rounded_half_up * block_bytes > kv_budget_bytes,
        "the rounded resident count does not fit the 44 GiB budget"
    );
    assert!(remainder > block_bytes / 2, "the quotient really does round up");
    let err = exact("resident_blocks", rounded_half_up, 6_842)
        .expect_err("a rounded resident_blocks must be rejected");
    assert_eq!(
        err.to_string(),
        "p5a1-one-m: resident_blocks = 6843, expected 6842"
    );
    let err = exact("host_blocks", one_m_blocks - rounded_half_up, 1_350)
        .expect_err("the host_blocks that follows from the rounded count must be rejected");
    assert_eq!(err.to_string(), "p5a1-one-m: host_blocks = 1349, expected 1350");

    eprintln!(
        "p5a1-one-m OK per_token={} block_tokens={} block_bytes={block_bytes} \
         one_m_blocks={one_m_blocks} one_m_bytes={} kv_budget_bytes={kv_budget_bytes} \
         resident_blocks={resident_blocks} host_blocks={host_blocks} deficit_bytes={deficit_bytes}",
        per_token_bytes.total, cfg.block_tokens, capacity.bytes
    );
}
