//! Placement gates (sandbox, no GPU).
//!
//! These are the *formal* gates promoted out of the B1 bridge feasibility spike
//! (`tests/p5d5_bridge_feasibility.rs`). The spike file
//! stays as the provenance record; this file is the judged artifact and carries
//! the gate names.
//!
//! Only the two legs the spike proved load-bearing are landed here, because the
//! rest of the placement gates (G-P5D5-1..12) need B1's `RankArena` to exist:
//!
//! | gate | test | constructive negative |
//! | -- | -- | -- |
//! | G-P5D5-0 (id-space leg) | `p5d5_per_rank_blocks_partition_and_are_disjoint` | a per-rank restart that replays another rank's global block id is out of that rank's window and overlaps (red); a dropped request leaves the union short (red) |
//! | G-P5D5-0b (`table_stride` joint condition) | `p5d5_table_stride_joint_condition_is_required` | a device row `== table_stride` is the named `request out of table range`; a stride the arena ctor accepts but that violates the joint condition fails by name; a stride below `blocks_per_request()` is refused by name |
//! | G-P5D5-0 (device-row leg, V-3) | `p5d5_attach_request_at_names_the_global_row` / `p5d5_attach_request_at_refusals_are_named` | a named global row is attachable and reads through the gate with the same `u32`; a row `== table_stride` is the named `request out of table range`; a stride violating the joint condition is named at the address; a busy row is the named `not free` |
//! | G-P5D5-0/1 (B1 bridge) | `p5d5_rank_arena_attach_gate_refuses_foreign_before_any_write` / `p5d5_rank_arena_window_collision_is_named` / `p5d5_rank_arena_alloc_partitions_the_global_ids` | a foreign request is the frozen `CrossRank` and the device double records no row; a write-before-gate path records one (red); a global id in another rank's window, or a replayed block id, is named |
//! | G-P5D5-0b (assembly replay) | `p5d5_rank_arena_joint_stride_names_before_write` / `p5d5_arena_ctor_gains_the_request_bound` | a stride the ctor accepts but that violates the joint condition is named with its exact `table_stride` before any write; the ctor surface takes the bound and solves the joint condition; the small bound is a no-op |
//! | G-P5D5-2 (scope derivation, B2) | `p5d5_attention_scope_flips_only_with_real_placement` | each of the five witnesses falsified (cards=1 / a local-only table / no arena installed / an installed wrapper that never refused / no gated step) keeps `replicated`; a claim the witnesses contradict is the named `mimo26f-dp-attn: attention scope claim ...` refusal |
//! | G-P5D5-2 (scope derivation, B2) | `p5d5_rank_arena_reports_installed_and_placement_refusals` | the two new arena accessors are witnesses, not labels: a constructed arena is not installed, registration alone is not a placement, only the placement gate moves the refusal counter |
//! | G-P5D5-2 (scope derivation, B2) | `p5d5_attention_scope_is_derived_not_declared` / `p5d5_attention_scope_reports_replicated_until_a_stage_is_gated` | the scope accessor carries no scope literal and delegates to the derivation; the rendered line prints all five witnesses; a live placement with no gated stage stays `replicated` and `install_placement` refuses another rank's arena |
//! | G-P5D5-3 (per-rank execution, B3) | `p5d5_per_rank_attention_union_is_complete` | four ranks walk the same admitted set; the union of the attended sets is the set exactly once each, and dropping one rank's run leaves a request unattended (red) |
//! | G-P5D5-3 (per-rank execution, B3) | `p5d5_per_rank_attention_refuses_foreign_and_touches_no_device` | a foreign request is refused by the one gate and writes no device row; a read-before-gate path records the foreign indexer-K read (red proof the negative has teeth) |
//! | G-P5D5-3 (per-rank execution, B3) | `p5d5_owned_attention_flips_the_line_only_with_install_placement` | the loop runs and the arena is live, but no `install_placement` keeps the line `replicated`; `install_placement` then flips it to `scope=owned ... kv=per-rank` |
//! | G-P5D5-3 (per-rank execution, B3) | `p5d5_rank_attention_line_and_loop_ordering` | the per-rank loop gates (`OwnedAttention::begin` then the device `gate`) before any `RankArena::alloc`; the rendered rank line is recomputable |
//! | G-P5D5-4 (per-process top-k, B4) | `p5d5_topk_stamp_is_per_process_rank` | same forward/rank: the full layer publishes and the shared layer takes the frozen `Reuse` (`stats()==(n,n)`); a stamp whose rank is not the process's `my_rank`, and a later forward with no `reset_forward`, are the frozen named refusals |
//! | G-P5D5-4 (per-process top-k, B4) | `p5d5_per_rank_topk_union_covers_admitted_once` | four processes walk the same admitted set and select only their own; the union of the per-rank selections is the set exactly once each; a diverged owner table makes a non-owner selection red |
//! | G-P5D5-4 (per-process top-k, B4) | `p5d5_topk_line_and_loop_ordering_are_recomputable` | the ownership gate precedes `select` in the per-process loop, the stamp rank is `my_rank` in both the loop and the product path, and the rendered `mimo26f-p5d5-topk` line is recomputable |
//!
//! Everything here is host-side arithmetic on `KvConfig`/`KvGeometry`/`BlockPool`,
//! `KvTables` and `ReqOwnership`; nothing allocates device memory, so it runs with
//! `IG_NO_CUDA=1` and costs no GPU lease. The V-3 device-row leg pins the additive
//! `KvDevice::attach_request_at` signature at compile time and replays the two
//! host-visible calls it composes (`KvTables::attach_owned` plus `upload_table`'s
//! row-window guards), because the byte write itself needs a CUDA build. The B2
//! scope gate builds the forward over the pinned fixture (declarations-only device,
//! pinned host arenas) so no device memory is needed there either.

use std::cell::RefCell;

use mimo26f_engine::dp_attn::{
    check_stamp, overlap, DpAttnError, KvDevice as GatedKvDevice, OwnedKv, ReqOwnership,
    StampedTopkChain, TopkStamp,
};
mod common;

use common::{loaded, Variant};
use mimo26f_engine::forward_device::{
    ComputeMode, EagerForwardDevice, ForwardDeviceConfig, RankAttentionRun, RankTopkRun, ShapeIndex,
};
use mimo26f_engine::kv::{KvConfig, KvDtype};
use mimo26f_engine::kv_ledger::RequestKv;
use mimo26f_engine::ownership::{BlockPool, BlockSet};
use mimo26f_engine::rank_arena::{
    joint_table_stride, ArenaBridge, ArenaDevice, AttentionScopeWitness, PlacementWitness,
    RankArena,
};
use mimo26f_engine::resident::{ResidencyPlan, WeightArena};
use mimo26f_engine::{Error as EngineError, Result as EngineResult};
use mimo26f_kernels::host::DeviceBuf;
use mimo26f_kernels::kv_dev::{KvDevice, KvGeometry, KvTables};
use mimo26f_kernels::sparse::SparsePlan;
use mimo26f_kernels::Fp8Result;

const LAYERS: u32 = 4;
const FULL_LAYERS: [u16; 2] = [1, 3];
const BLOCK_TOKENS: u32 = 128;
/// `blocks_per_request() == ceil(512 / 128) == 4`.
const MAX_TOKENS: u32 = 512;
/// Per-rank physical block capacity upper bound (`B_max`); `rank_base(r) = r * B_max`.
const B_MAX: u32 = 8;
/// Request slots per rank's pool (`KvGeometry::table_stride`).
const SLOT_SPAN: u32 = 8;
/// Global request admission bound: the device row table needs one row per global
/// id, so the joint condition is `table_stride >= max(blocks_per_request(),
/// max_global_req + 1)`.
const GLOBAL_REQ_BOUND: u32 = 8;
const CARDS: u8 = 4;
/// Requests admitted for the id-space gate; `owner_rank(req) = seq % cards`, so
/// two requests land on each rank.
const REQUESTS: u32 = 8;
const BLOCKS_PER_REQ: u32 = 2;
/// G-P5D5-0 device-row leg: the global request row the bridge attaches, expressed
/// with the same `rank_base(rank) + local` translation as the block-id leg, so
/// `rank_base(1, B_MAX) + 1 == 9`. It sits above the stride-8 fixture `table_stride`,
/// which is why the joint condition applies.
const GLOBAL_ROW: u32 = B_MAX + 1;
/// The joint-condition stride for `GLOBAL_ROW`:
/// `max(blocks_per_request(), GLOBAL_ROW + 1) == 10`.
const JOINT_STRIDE: u32 = GLOBAL_ROW + 1;

fn kv_cfg() -> KvConfig {
    KvConfig {
        layers: LAYERS,
        full_layers: FULL_LAYERS.to_vec(),
        block_tokens: BLOCK_TOKENS,
        max_tokens: MAX_TOKENS,
        dtype: KvDtype::Fp8E4M3,
    }
}

/// The block-id translation, the bridge's only job: local id ->
/// global id. `B_max` is shared geometry, identical on every rank, so this is
/// zero-communication and the pool itself never learns a rank.
fn rank_base(rank: u8, b_max: u32) -> u32 {
    rank as u32 * b_max
}

fn global_block(rank: u8, local: u32, b_max: u32) -> u32 {
    rank_base(rank, b_max) + local
}

/// The G-P5D5-0 id-space invariant predicate: a global block number belongs to
/// `rank` iff it lies in `[rank_base(rank), rank_base(rank) + B_max)`.
fn in_rank_window(global: u32, rank: u8) -> bool {
    global >= rank_base(rank, B_MAX) && global < rank_base(rank, B_MAX) + B_MAX
}

/// The G-P5D5-0 completeness predicate: the union of every rank's blocks holds
/// exactly one entry per allocated block, no more (duplicate) and no fewer
/// (dropped request).
fn union_is_complete(union_len: usize, expected: usize) -> bool {
    union_len == expected
}

/// G-P5D5-0 (id-space leg): each rank's `BlockPool` keeps the local `[0, B_max)`
/// id space and the bridge's `rank_base(rank) + local` turns the per-rank sets
/// into a globally disjoint, fully covering set whose every block lives in its
/// owner's window. The pool is deliberately base-agnostic; the invariant is the
/// bridge/judge's obligation, not the pool's.
#[test]
fn p5d5_per_rank_blocks_partition_and_are_disjoint() {
    // admission_seq(req) = req, so owner_rank(req) = req % cards. The owner table
    // is the single source of truth (no second request -> card table).
    let mut own = ReqOwnership::new(CARDS).expect("a non-zero card count");
    for req in 0..REQUESTS {
        own.admit(req, req as u64).expect("in-order admission");
    }

    let mut per_rank: Vec<Vec<u32>> = vec![Vec::new(); CARDS as usize];
    // (global block, owning request) pairs, for the per-block attribution check.
    let mut attributed: Vec<(u32, u32)> = Vec::new();

    for rank in 0..CARDS {
        // A fresh per-rank pool restarts its local ids at 0; that restart is the
        // (A) setup the bridge translates, not a defect.
        let geom = kv_cfg()
            .geometry(B_MAX, SLOT_SPAN)
            .expect("a well formed per-rank pool geometry");
        let mut pool = BlockPool::new(&geom).expect("the pool accepts the geometry");

        let mut local_slot = 0u32;
        for req in 0..REQUESTS {
            if own.owner_rank(req).expect("admitted above") != rank {
                continue;
            }
            let local = pool.alloc(BLOCKS_PER_REQ).expect("two local blocks");
            pool.attach_owned(&BlockSet {
                req_slot: local_slot,
                epoch: 0,
                blocks: local.clone(),
            })
            .expect("a local disjoint set is accepted");
            local_slot += 1;

            for &i in &local {
                let g = global_block(rank, i, B_MAX);
                // Per-block attribution: the block must live in its request's
                // owner window, so a bridge that mixed the two axes goes red.
                assert_eq!(
                    own.owner_rank(req).expect("admitted above"),
                    rank,
                    "the block's rank must equal owner_rank(req)"
                );
                assert!(
                    in_rank_window(g, rank),
                    "global block {g} is outside rank {rank}'s window"
                );
                per_rank[rank as usize].push(g);
                attributed.push((g, req));
            }
        }
    }

    // Pairwise disjoint: no global id is claimed by two ranks.
    for a in 0..CARDS as usize {
        for b in (a + 1)..CARDS as usize {
            assert_eq!(
                overlap(&per_rank[a], &per_rank[b]),
                0,
                "rank {a} and rank {b} windows must be disjoint"
            );
        }
    }

    // Complete: the union covers every request's blocks, with no duplicates.
    let mut all_global: Vec<u32> = per_rank.iter().flatten().copied().collect();
    all_global.sort_unstable();
    all_global.dedup();
    let expected = (REQUESTS * BLOCKS_PER_REQ) as usize;
    assert!(
        union_is_complete(all_global.len(), expected),
        "the union must hold every request's blocks exactly once"
    );

    // Negative 1 (constructive): rank 1 replays rank 0's global ids -- the (B)
    // per-rank-restart mistake. The ids are out of rank 1's window and intersect
    // rank 0's set, so both the invariant leg and `overlap` go red rather than
    // "a correct implementation with overlap > 0".
    let replayed = per_rank[0].clone();
    assert!(
        replayed.iter().any(|&g| !in_rank_window(g, 1)),
        "a replayed global id must violate rank 1's window"
    );
    assert!(
        overlap(&per_rank[0], &replayed) > 0,
        "a replayed global id must be judged as an overlap"
    );

    // Negative 2 (constructive): dropping one request's blocks leaves the union
    // short by exactly that request's block count, so the completeness predicate
    // would go red.
    let victim = per_rank[0][0];
    let short: Vec<u32> = all_global.iter().copied().filter(|&g| g != victim).collect();
    assert_eq!(short.len(), expected - 1, "a dropped block leaves the union short");
    assert!(
        !union_is_complete(short.len(), expected),
        "a missing request must fail the completeness predicate"
    );

    // The per-block attribution is total: every block maps to one of the
    // requests, and that request's owner window contains it.
    assert_eq!(attributed.len(), expected, "every block is attributed once");
    for &(g, req) in &attributed {
        assert!(
            in_rank_window(g, own.owner_rank(req).expect("admitted above")),
            "block {g} is not inside owner_rank({req})'s window"
        );
    }
}

/// G-P5D5-0b: `table_stride` is a conflated axis -- it is *both* the per-request
/// block cap and the device row count (`table_bytes = table_stride^2 * 4`). The
/// arena must therefore meet the joint condition
/// `table_stride >= max(blocks_per_request(), max_global_req + 1)`; a stride that
/// only covers `blocks_per_request()` is accepted by the ctor and only names the
/// failure when a global row is addressed.
#[test]
fn p5d5_table_stride_joint_condition_is_required() {
    let cfg = kv_cfg();
    let bpr = cfg.blocks_per_request();
    assert_eq!(bpr, 4, "512 tokens / 128 per block needs 4 blocks");
    assert!(
        bpr < GLOBAL_REQ_BOUND,
        "the fixture must separate the two axes or the joint condition has no teeth"
    );

    // Positive: the joint-condition stride covers every global row, and its cost
    // is the quadratic table size.
    let stride = bpr.max(GLOBAL_REQ_BOUND);
    let geom: KvGeometry = cfg
        .geometry(B_MAX, stride)
        .expect("the joint condition is accepted");
    assert_eq!(geom.table_stride, stride);
    let (off, len) = geom
        .table_row_window(GLOBAL_REQ_BOUND - 1)
        .expect("the maximum global row is in range");
    assert_eq!(off, (GLOBAL_REQ_BOUND - 1) as usize * len);
    assert_eq!(len, stride as usize * 4);
    geom.check_table_allocation(geom.table_bytes() as usize)
        .expect("the stride-sized table holds every global row");
    assert_eq!(
        geom.table_bytes(),
        stride as u64 * stride as u64 * 4,
        "the table cost is quadratic in the stride"
    );

    // Negative 1 (constructive): a global row at the bound is the named capacity
    // refusal -- never a silent alias onto another request's row.
    let err = geom
        .table_row_window(stride)
        .expect_err("a global row at table_stride is out of range");
    assert!(
        err.to_string().contains("request out of table range"),
        "the row bound must be a named refusal, got: {err}"
    );

    // Negative 2 (constructive): the arena ctor has no req-bound parameter, so a
    // stride that satisfies `>= blocks_per_request()` but violates the joint
    // condition is *accepted here*; the missing half is named only when a global
    // row is addressed. This is exactly why per-rank arena assembly must pass the
    // global bound, not `blocks_per_request()`.
    let undersized = cfg
        .geometry(B_MAX, bpr)
        .expect("the ctor accepts a per-request-only stride: it takes no request bound");
    assert_eq!(undersized.table_stride, bpr);
    let err = undersized
        .table_row_window(GLOBAL_REQ_BOUND - 1)
        .expect_err("a stride below the global row bound must not silently serve that row");
    assert!(
        err.to_string().contains("request out of table range"),
        "a stride violating the joint condition must be named, got: {err}"
    );

    // Negative 3 (constructive): the other half of the joint condition.
    // `table_stride < blocks_per_request()` is refused by name at construction.
    let err = cfg
        .geometry(B_MAX, bpr - 1)
        .expect_err("a stride below blocks_per_request() is refused");
    assert!(
        err.to_string().contains("cannot cover max_tokens"),
        "the per-request half must be a named refusal, got: {err}"
    );

    // Negative 4 (constructive): the one-row table sizing class -- a one-row allocation
    // (`table_stride * 4`) cannot hold every row.
    let one_row = stride as usize * 4;
    assert!(
        geom.check_table_allocation(one_row).is_err(),
        "a one-row allocation must be judged too small"
    );
}

// ===========================================================================
// G-P5D5-0 device-row leg (V-3): the additive named-row attach
// ===========================================================================

/// The host-visible composition of `KvDevice::attach_request_at`: the work order's
/// two calls, in the same order. `attach_owned` names the row (and carries the row
/// range and busy-row refusals); `upload_table` then writes the explicit row window
/// `table_row_window(row)` after `padded_table_row` has padded the tail. The byte
/// write is the only step that needs a CUDA build, so the gate replays the rest here
/// and pins the signature at compile time, exactly as the sizing gate twins `upload_table`'s
/// window arithmetic.
fn attach_request_at_host(
    geom: &KvGeometry,
    tables: &mut KvTables,
    row: u32,
    table: &[u32],
) -> Fp8Result<()> {
    tables.attach_owned(row, table)?;
    let (off, len) = geom.table_row_window(row)?;
    geom.padded_table_row(table)?;
    geom.check_table_allocation(off + len)
}

/// The host twin of the arena's row table: the same `KvTables` the arena keeps,
/// behind the engine's gated-read trait. A read resolves `req` through
/// `KvTables::physical`, so the `u32` the gate passes is literally the table row --
/// the "global request id == device row" claim, made executable.
struct TableBackedKv {
    tables: KvTables,
    reads: RefCell<Vec<u32>>,
}

impl TableBackedKv {
    fn new(tables: KvTables) -> Self {
        Self {
            tables,
            reads: RefCell::new(Vec::new()),
        }
    }

    fn reads(&self) -> Vec<u32> {
        self.reads.borrow().clone()
    }
}

impl GatedKvDevice for TableBackedKv {
    fn read_mla(&self, req: u32, pos: u32) -> EngineResult<Vec<u8>> {
        self.reads.borrow_mut().push(req);
        let physical = self
            .tables
            .physical(req, pos)
            .map_err(|e| EngineError::new(e.to_string()))?;
        Ok(vec![physical as u8])
    }

    fn read_indexer_k(&self, req: u32, layer: u16, pos: u32) -> EngineResult<Vec<u8>> {
        self.reads.borrow_mut().push(req);
        let physical = self
            .tables
            .physical(req, pos)
            .map_err(|e| EngineError::new(e.to_string()))?;
        Ok(vec![physical as u8 ^ layer as u8])
    }

    fn read_mla_params(&self, req: u32, _pos: u32) -> EngineResult<Vec<u8>> {
        self.reads.borrow_mut().push(req);
        Ok(vec![req as u8])
    }
}

/// G-P5D5-0 (device-row leg): `KvDevice::attach_request_at(row, table)` is the
/// additive named-row attach the bridge's global request id needs. The gate pins
/// the entry point's signature at compile time, attaches the global row
/// `rank_base(1) + 1 == 9`, and then reads through `OwnedKv` with the *same* `u32`.
#[test]
fn p5d5_attach_request_at_names_the_global_row() {
    // Compile-time signature pin: the additive entry keeps this exact shape. A
    // rename or a signature change fails to compile here, in the stub build.
    let _signature = KvDevice::attach_request_at as fn(&mut KvDevice, u32, &[u32]) -> Fp8Result<()>;

    let bpr = kv_cfg().blocks_per_request();
    assert_eq!(bpr, 4, "512 tokens / 128 per block needs 4 blocks");

    // The global row, expressed with the same `rank_base(rank) + local` translation
    // the block-id leg uses: `rank_base(1, B_MAX) == 8`, so this is row 9.
    let global_row = rank_base(1, B_MAX) + 1;
    assert_eq!(global_row, GLOBAL_ROW);
    assert!(
        global_row >= GLOBAL_REQ_BOUND,
        "the fixture must leave the stride-8 table, or the joint condition has no teeth"
    );

    // The joint condition `table_stride >= max(blocks_per_request(), global_row + 1)`.
    let stride = bpr.max(global_row + 1);
    assert_eq!(stride, JOINT_STRIDE);
    let geom = kv_cfg()
        .geometry(B_MAX, stride)
        .expect("the joint condition is accepted");
    let mut tables = KvTables::new(B_MAX, stride, BLOCK_TOKENS).expect("a table geometry");
    let blocks = vec![0u32, 1];

    // Positive: the named row is attached, the rows below it stay sparse, and its
    // device row window exists inside the stride-sized table.
    attach_request_at_host(&geom, &mut tables, global_row, &blocks)
        .expect("a named global row is attachable");
    assert_eq!(tables.table(global_row), Some(&blocks[..]));
    assert_eq!(tables.attached(), 1, "rows 0..8 stay unattached");
    assert!(
        tables.table(0).is_some_and(|t| t.is_empty()),
        "an unattached row reads as empty, never as another request's blocks"
    );
    let (off, len) = geom
        .table_row_window(global_row)
        .expect("the global row has a device window");
    assert_eq!(off, global_row as usize * stride as usize * 4);
    assert_eq!(len, stride as usize * 4);
    geom.check_table_allocation(geom.table_bytes() as usize)
        .expect("the stride-sized table holds the global row");

    // Reading through the gated path with the *same* u32: request id == table row,
    // and the device is asked for exactly the id the gate admitted.
    let mut own = ReqOwnership::new(CARDS).expect("a non-zero card count");
    own.admit(global_row, global_row as u64).expect("in-order admission");
    assert_eq!(own.owner_rank(global_row).expect("admitted above"), 1);
    // The foreign row is admitted before the gate borrows `own`, so the refusal is
    // about ownership rather than about admission order.
    let foreign = global_row + 1;
    own.admit(foreign, foreign as u64).expect("in-order admission");
    assert_eq!(own.owner_rank(foreign).expect("admitted above"), 2);

    let dev = TableBackedKv::new(tables);
    let gate = OwnedKv::new(&dev, &own, 1).expect("rank 1 is in range");
    let out = gate
        .read_k(global_row, BLOCK_TOKENS)
        .expect("rank 1 reads its own row");
    assert_eq!(out, vec![1u8], "row 9's logical block 1 is physical block 1");
    assert_eq!(dev.reads(), vec![global_row], "gate key == device row == 9");

    // Constructive negative: a foreign global row is refused by name before the
    // device is touched, so the same u32 cannot drift across ranks.
    let err = gate
        .read_k(foreign, 0)
        .expect_err("row 10 belongs to rank 2, not to rank 1");
    assert_eq!(
        err,
        DpAttnError::CrossRank {
            req: foreign,
            owner: 2,
            mine: 1
        },
        "the frozen CrossRank name carries the refusal"
    );
    assert_eq!(
        dev.reads(),
        vec![global_row],
        "a refused global row must never reach the device"
    );
}

/// G-P5D5-0 (device-row leg), refusals: the named-row attach reuses the existing
/// `Fp8Error` names at the three points the work order pins, and the
/// `global_req_bound <= blocks_per_request()` case needs no stride change.
#[test]
fn p5d5_attach_request_at_refusals_are_named() {
    let bpr = kv_cfg().blocks_per_request();
    let global_row = GLOBAL_ROW;
    let stride = JOINT_STRIDE;
    let geom = kv_cfg()
        .geometry(B_MAX, stride)
        .expect("the joint condition is accepted");
    let mut tables = KvTables::new(B_MAX, stride, BLOCK_TOKENS).expect("a table geometry");
    let blocks = vec![0u32, 1];
    attach_request_at_host(&geom, &mut tables, global_row, &blocks)
        .expect("the global row is attachable");

    // Negative 1 (constructive): a row `== table_stride` is the existing named
    // capacity refusal. Both guards the entry runs name it the same way, and it can
    // never alias onto another request's row.
    let at_bound = tables
        .attach_owned(stride, &blocks)
        .expect_err("row 10 has no table row");
    assert!(
        at_bound.to_string().contains("request out of table range"),
        "the row bound must be a named refusal, got: {at_bound}"
    );
    let window = geom
        .table_row_window(stride)
        .expect_err("row 10 has no device window");
    assert!(
        window.to_string().contains("request out of table range"),
        "the device row bound must be the same named refusal, got: {window}"
    );

    // Negative 2 (constructive): re-attaching a busy row is the existing named
    // `not free` refusal -- a bridge cannot silently alias two requests onto one row.
    let busy = tables
        .attach_owned(global_row, &[2, 3])
        .expect_err("row 9 is already attached");
    assert!(
        busy.to_string().contains("not free"),
        "a busy named row must be refused by name, got: {busy}"
    );

    // Negative 3 (constructive): a stride that satisfies `>= blocks_per_request()`
    // but violates the joint condition is accepted by the ctor (it takes no request
    // bound) and named only when the global row is addressed -- exactly the point the
    // named-row attach addresses it. Nothing is left half-attached.
    let undersized = kv_cfg()
        .geometry(B_MAX, bpr)
        .expect("the ctor accepts a per-request-only stride: it takes no request bound");
    assert_eq!(undersized.table_stride, bpr);
    let mut short_tables = KvTables::new(B_MAX, bpr, BLOCK_TOKENS).expect("a table geometry");
    let joint = attach_request_at_host(&undersized, &mut short_tables, global_row, &blocks)
        .expect_err("a stride violating the joint condition must not serve row 9");
    assert!(
        joint.to_string().contains("request out of table range"),
        "a stride violating the joint condition must be named, got: {joint}"
    );
    assert_eq!(
        short_tables.attached(),
        0,
        "a refused named row must not be left attached"
    );

    // Positive: when `max_global_req + 1 <= blocks_per_request()` the ctor's own
    // stride already covers every global row, so per-rank arena assembly needs no
    // stride change at all. This is the zero-cost half of the joint condition.
    let bound = bpr;
    assert!(
        bound <= bpr,
        "the fixture must be the no-change case of the joint condition"
    );
    let unchanged = kv_cfg()
        .geometry(B_MAX, bpr)
        .expect("the ctor's own stride covers the global bound");
    assert_eq!(unchanged.table_stride, bpr, "no stride change is needed");
    for row in 0..bound {
        unchanged
            .table_row_window(row)
            .expect("every global row below the bound is addressable");
    }
    unchanged
        .check_table_allocation(unchanged.table_bytes() as usize)
        .expect("the unchanged stride sizes its own table");
    let mut ok_tables = KvTables::new(B_MAX, bpr, BLOCK_TOKENS).expect("a table geometry");
    attach_request_at_host(&unchanged, &mut ok_tables, bound - 1, &blocks)
        .expect("row 3 is attachable with no stride change");
    assert_eq!(ok_tables.attached(), 1);
}

// ===========================================================================
// B1: the `BlockPool <-> KvDevice` bridge and `RankArena::attach/alloc`
// ===========================================================================

/// A recording `ArenaDevice`: the host double for the V-3 named-row attach. It
/// records `(row, table)` in call order, so "a refused placement wrote no device
/// row" is an executable assertion without a GPU (the real `KvDevice` refuses
/// allocation by name in this declarations-only build, which is why the bridge is
/// generic over the row-attach surface).
#[derive(Default)]
struct RecordingArenaDevice {
    rows: RefCell<Vec<(u32, Vec<u32>)>>,
    /// The KV / indexer-K rows the double served, in call order: the rank-KV wiring
    /// step's per-rank row surface (the real `KvDevice` serves the same entries).
    kv_rows: RefCell<Vec<(u32, u32, u32)>>,
}

impl RecordingArenaDevice {
    fn rows(&self) -> Vec<(u32, Vec<u32>)> {
        self.rows.borrow().clone()
    }
}

impl ArenaDevice for RecordingArenaDevice {
    fn attach_request_at(&mut self, row: u32, table: &[u32]) -> Fp8Result<()> {
        self.rows.borrow_mut().push((row, table.to_vec()));
        Ok(())
    }

    fn write_kv_row(&mut self, req: u32, layer: u32, pos: u32, _valid_len: u32) -> Fp8Result<()> {
        self.kv_rows.borrow_mut().push((req, layer, pos));
        Ok(())
    }

    fn read_kv_row(&mut self, req: u32, layer: u32, pos: u32) -> Fp8Result<()> {
        self.kv_rows.borrow_mut().push((req, layer, pos));
        Ok(())
    }

    fn write_indexer_row(&mut self, req: u32, full_index: u32, pos: u32) -> Fp8Result<()> {
        self.kv_rows.borrow_mut().push((req, full_index, pos));
        Ok(())
    }

    fn read_indexer_row(&mut self, req: u32, full_index: u32, pos: u32) -> Fp8Result<()> {
        self.kv_rows.borrow_mut().push((req, full_index, pos));
        Ok(())
    }
}

/// The deliberately wrong order: write the device row, then (if at all) gate.
/// The B1 gates use it to prove the ordering assertion has teeth -- this path
/// leaves a row behind for a request the gate would have refused.
fn tampered_write_first<D: ArenaDevice>(dev: &mut D, row: u32, table: &[u32]) {
    let _ = dev.attach_request_at(row, table);
}

/// G-P5D5-1 (placement gate): the bridge's `attach`/`alloc` run the one frozen
/// `gate_read` **first**, so a foreign request is the frozen `CrossRank` refusal
/// (the same text as the read/stage gate) and the device double records no row
/// and no pool block is consumed. A write-before-gate path is exactly what the
/// negative below makes visible.
#[test]
fn p5d5_rank_arena_attach_gate_refuses_foreign_before_any_write() {
    let geom = kv_cfg()
        .geometry(B_MAX, JOINT_STRIDE)
        .expect("the joint-condition stride");
    let mut arena = RankArena::new(1, geom, RecordingArenaDevice::default()).expect("rank 1");
    let mut own = ReqOwnership::new(CARDS).expect("a non-zero card count");
    own.admit(GLOBAL_ROW, 1).expect("rank 1's request");
    // The foreign request is a *valid device row* (`< table_stride`) so the red
    // below is about the gate ordering, not about the row bound.
    let foreign = GLOBAL_ROW - 1;
    own.admit(foreign, 2).expect("rank 2's request");

    // A foreign request is refused by the frozen name, before any device row.
    let err = arena
        .attach(foreign, &own)
        .expect_err("rank 2's request belongs to rank 2");
    assert_eq!(
        err,
        DpAttnError::CrossRank {
            req: foreign,
            owner: 2,
            mine: 1
        },
        "the placement gate reuses the frozen refusal, never a new text"
    );
    assert!(
        arena.device().rows().is_empty(),
        "a refused attach must not write a device row"
    );
    let err = arena
        .alloc(foreign, BLOCKS_PER_REQ, &own)
        .expect_err("rank 2's request belongs to rank 2");
    assert_eq!(
        err,
        DpAttnError::CrossRank {
            req: foreign,
            owner: 2,
            mine: 1
        }
    );
    assert!(
        arena.device().rows().is_empty(),
        "a refused alloc must not write a device row"
    );
    assert_eq!(
        arena.pool().free_count(),
        B_MAX,
        "a refused alloc must not consume a physical block"
    );
    assert!(arena.blocks().is_empty(), "no global id is placed for a foreign request");

    // An unadmitted request is `NotAdmitted`, never silently "mine".
    let unadmitted = GLOBAL_REQ_BOUND + 4;
    assert_eq!(
        arena
            .attach(unadmitted, &own)
            .expect_err("unadmitted request"),
        DpAttnError::NotAdmitted { req: unadmitted }
    );
    assert!(arena.device().rows().is_empty());

    // Positive: registration alone writes no row, and the first alloc writes
    // exactly one row keyed by the global request id (== the gate key), whose
    // entries are the bridge's global block ids.
    arena
        .attach(GLOBAL_ROW, &own)
        .expect("rank 1's own request registers");
    assert!(
        arena.device().rows().is_empty(),
        "registration without blocks writes no row"
    );
    let globals = arena
        .alloc(GLOBAL_ROW, BLOCKS_PER_REQ, &own)
        .expect("rank 1 allocates its own request");
    assert_eq!(globals, vec![rank_base(1, B_MAX), rank_base(1, B_MAX) + 1]);
    assert!(globals.iter().all(|&g| in_rank_window(g, 1)));
    assert_eq!(
        arena.device().rows(),
        vec![(GLOBAL_ROW, globals.clone())],
        "the device row is the global request id and the table is the global blocks"
    );
    assert_eq!(arena.blocks(), globals.as_slice());

    // Constructive tampered path: the wrong order leaves a foreign row behind,
    // which is exactly what the real path's empty record rules out.
    let mut tampered = RecordingArenaDevice::default();
    tampered_write_first(&mut tampered, foreign, &[0, 1]);
    assert_eq!(
        tampered.rows(),
        vec![(foreign, vec![0, 1])],
        "a write-before-gate path is observable, so the empty record is evidence"
    );
}

/// G-P5D5-0 (id-space leg through the bridge): the bridge is the only translator
/// and the judge of the id-space invariant. A global block id in another rank's
/// window -- the shape a replayed per-rank restart produces -- and a local id
/// beyond `b_max` are both named, and a global id placed by another request is a
/// named collision, never a silent overlap.
#[test]
fn p5d5_rank_arena_window_collision_is_named() {
    let mut rank0 = ArenaBridge::new(0, B_MAX, JOINT_STRIDE).expect("rank 0 bridge");
    let mut rank1 = ArenaBridge::new(1, B_MAX, JOINT_STRIDE).expect("rank 1 bridge");
    assert_eq!(rank1.base(), rank_base(1, B_MAX));
    assert_eq!(rank1.window_end(), rank_base(1, B_MAX) + B_MAX);

    // Rank 0 places its own window; rank 1 replaying one of those global ids is
    // outside rank 1's window and is named, not accepted as overlap.
    rank0.register(0).expect("rank 0 registers");
    rank1.register(GLOBAL_ROW).expect("rank 1 registers");
    assert_eq!(rank0.place_globals(0, &[0, 1]).expect("rank 0's window"), vec![0, 1]);
    let err = rank1
        .place_globals(GLOBAL_ROW, &[rank_base(0, B_MAX) + 1])
        .expect_err("rank 0's global block is outside rank 1's window");
    assert!(
        err.to_string().contains("outside rank 1's id window [8, 16)"),
        "the replayed window must be named, got: {err}"
    );

    // The translation half: a local id at `b_max` would leave the window.
    let err = rank1
        .global_block(B_MAX)
        .expect_err("local block 8 leaves rank 1's window");
    assert!(
        err.to_string().contains("outside rank 1's block window (b_max=8)"),
        "the local id bound must be named, got: {err}"
    );

    // A global id another request already placed is a named collision.
    rank1.register(GLOBAL_ROW - 4).expect("a second rank 1 request");
    assert_eq!(
        rank1.place_blocks(GLOBAL_ROW, &[0, 1]).expect("rank 1's table"),
        vec![8, 9]
    );
    let err = rank1
        .place_blocks(GLOBAL_ROW - 4, &[0])
        .expect_err("global block 8 already belongs to another request");
    assert!(
        err.to_string().contains("already placed by global request 9"),
        "a replayed global block must be a named collision, got: {err}"
    );
    assert_eq!(rank1.block_owner(8), Some(GLOBAL_ROW));

    // The identical repeat is idempotent (it is not a second placement).
    assert_eq!(
        rank1.place_blocks(GLOBAL_ROW, &[0, 1]).expect("identical repeat"),
        vec![8, 9]
    );
    assert_eq!(rank1.blocks(), &[8, 9], "a repeat must not double-record");
}

/// G-P5D5-0b (assembly replay): a stride the ctor accepts because it covers
/// `blocks_per_request()` but that violates the joint condition is named with its
/// exact `table_stride` **before** any write or allocation. The joint solution
/// then addresses the same row and writes the global table.
#[test]
fn p5d5_rank_arena_joint_stride_names_before_write() {
    let bpr = kv_cfg().blocks_per_request();
    assert_eq!(bpr, 4);
    assert!(
        bpr < GLOBAL_ROW + 1,
        "the fixture must separate the two axes of the joint condition"
    );

    let undersized = kv_cfg()
        .geometry(B_MAX, bpr)
        .expect("the ctor takes a per-request-only stride: it takes no request bound");
    assert_eq!(undersized.table_stride, bpr);
    let mut arena =
        RankArena::new(1, undersized, RecordingArenaDevice::default()).expect("rank 1 arena");
    let mut own = ReqOwnership::new(CARDS).expect("a non-zero card count");
    own.admit(GLOBAL_ROW, 1).expect("rank 1's request");
    let err = arena
        .alloc(GLOBAL_ROW, BLOCKS_PER_REQ, &own)
        .expect_err("row 9 has no device row at stride 4");
    assert_eq!(
        err.to_string(),
        format!(
            "mimo26f-dp-attn: global request {GLOBAL_ROW} exceeds this rank's device table \
             (table_stride={bpr})"
        ),
        "the joint-condition violation must be named with its exact numbers"
    );
    assert!(
        arena.device().rows().is_empty(),
        "the named refusal must precede any device write"
    );
    assert!(arena.blocks().is_empty(), "nothing is placed on a refused row");
    assert_eq!(
        arena.pool().free_count(),
        B_MAX,
        "the row bound is judged before the pool allocation"
    );

    // The joint-condition solution serves the same row.
    let joint = kv_cfg()
        .geometry(B_MAX, JOINT_STRIDE)
        .expect("the joint condition is accepted");
    let mut arena = RankArena::new(1, joint, RecordingArenaDevice::default()).expect("rank 1");
    let globals = arena
        .alloc(GLOBAL_ROW, BLOCKS_PER_REQ, &own)
        .expect("row 9 is addressable at the joint stride");
    assert_eq!(globals, vec![8, 9]);
    assert_eq!(arena.device().rows(), vec![(GLOBAL_ROW, vec![8, 9])]);
}

/// G-P5D5-0 (complete leg): four per-rank arenas allocate each owned request's
/// blocks through the bridge; the global ids are pairwise disjoint, in their
/// owner's window, and their union is complete. A rank never places another
/// rank's request (the gate), and the device rows are the global request ids.
#[test]
fn p5d5_rank_arena_alloc_partitions_the_global_ids() {
    let mut own = ReqOwnership::new(CARDS).expect("a non-zero card count");
    for req in 0..REQUESTS {
        own.admit(req, req as u64).expect("in-order admission");
    }

    let mut per_rank: Vec<Vec<u32>> = vec![Vec::new(); CARDS as usize];
    for rank in 0..CARDS {
        let geom = kv_cfg()
            .geometry(B_MAX, JOINT_STRIDE)
            .expect("the joint-condition stride");
        let mut arena = RankArena::new(rank, geom, RecordingArenaDevice::default())
            .expect("a per-rank arena");
        for req in 0..REQUESTS {
            if own.owner_rank(req).expect("admitted above") != rank {
                continue;
            }
            let globals = arena.alloc(req, BLOCKS_PER_REQ, &own).expect("own request");
            for &g in &globals {
                assert!(
                    in_rank_window(g, rank),
                    "global block {g} is outside rank {rank}'s window"
                );
            }
            per_rank[rank as usize].extend(globals);
        }
        // Every owned request registered one device row keyed by its global id.
        let rows: Vec<u32> = arena.device().rows().into_iter().map(|(row, _)| row).collect();
        assert_eq!(
            rows.len(),
            REQUESTS as usize / CARDS as usize,
            "rank {rank} writes one row per owned request"
        );
        for row in rows {
            assert_eq!(
                own.owner_rank(row).expect("admitted above"),
                rank,
                "a device row is only ever written for this rank's own request"
            );
        }
    }

    for a in 0..CARDS as usize {
        for b in (a + 1)..CARDS as usize {
            assert_eq!(
                overlap(&per_rank[a], &per_rank[b]),
                0,
                "rank {a} and rank {b} global id windows must be disjoint"
            );
        }
    }
    let mut all: Vec<u32> = per_rank.iter().flatten().copied().collect();
    all.sort_unstable();
    all.dedup();
    assert_eq!(
        all.len(),
        (REQUESTS * BLOCKS_PER_REQ) as usize,
        "the union must hold every request's blocks exactly once"
    );
}

/// G-P5D5-0b (ctor surface): `joint_table_stride` is the joint condition's
/// solution, the ctor now takes the request bound and solves it there, and the
/// small bound is the zero-cost no-op the single-card paths keep passing.
#[test]
fn p5d5_arena_ctor_gains_the_request_bound() {
    let bpr = kv_cfg().blocks_per_request();
    // Small bound (and the "no bound" 0): stride unchanged, byte-identical arena.
    assert_eq!(joint_table_stride(bpr, 0), bpr);
    assert_eq!(joint_table_stride(bpr, bpr), bpr);
    assert_eq!(joint_table_stride(bpr, bpr - 1), bpr);
    // Large bound: the joint solution, which is what the device row table needs.
    assert_eq!(joint_table_stride(bpr, GLOBAL_REQ_BOUND), GLOBAL_REQ_BOUND);
    assert_eq!(
        joint_table_stride(bpr, GLOBAL_REQ_BOUND),
        bpr.max(GLOBAL_REQ_BOUND)
    );

    // The ctor surface takes the bound and solves the joint condition inside it;
    // the old per-request-only stride line is gone, so a regression to
    // `blocks_per_request()` alone cannot compile green here.
    let src = include_str!("../src/forward_device.rs");
    let body = src
        .split("pub fn install_kv_arena_reserving(")
        .nth(1)
        .expect("the arena ctor declaration exists");
    assert!(
        body.contains("global_req_bound"),
        "the arena ctor must take the request-bound parameter"
    );
    assert!(
        body.contains("joint_table_stride("),
        "the arena ctor must solve the joint condition at assembly time"
    );
    assert!(
        !body.contains("let stride = cfg.blocks_per_request();"),
        "the per-request-only stride line must not come back"
    );
    let mtp = include_str!("../src/mtp78_device.rs");
    assert!(
        mtp.contains("install_kv_arena_reserving(kv_cfg, position, 1, 0)"),
        "the single-card MTP78 path must pass the no-bound no-op"
    );
}

// ===========================================================================
// B2: the attention scope is derived from five witnesses, never declared
// ===========================================================================

/// G-P5D5-2: the attention scope flips to `owned` only when all five witnesses hold,
/// and a claim the witnesses contradict is refused by name.
/// Every witness here is the real one: `cards`/`foreign_count` come from the
/// ownership table and `installed`/`placement_refusals` from an actual `RankArena`
/// over a recording device; only the stage step count is a scalar, because no
/// sandbox build can run a device attention stage.
#[test]
fn p5d5_attention_scope_flips_only_with_real_placement() {
    // rank 1 owns req 1; req 2 is rank 2's, the foreign request the gate refuses.
    let mut own = ReqOwnership::new(CARDS).expect("a non-zero card count");
    own.admit(1, 1).expect("rank 1's request");
    own.admit(2, 2).expect("rank 2's foreign request");
    assert_eq!(own.foreign_count(1), 1, "one foreign request for rank 1");

    let geom = kv_cfg().geometry(B_MAX, JOINT_STRIDE).expect("the joint stride");

    // Witnesses 3 and 4 come from the arena, never from a literal: it placed its
    // own request and refused the foreign one.
    let mut live = RankArena::new(1, geom, RecordingArenaDevice::default()).expect("rank 1 arena");
    live.alloc(1, BLOCKS_PER_REQ, &own).expect("rank 1 places its own request");
    let refused = live.attach(2, &own).expect_err("rank 2's request is foreign");
    assert_eq!(refused, DpAttnError::CrossRank { req: 2, owner: 2, mine: 1 });
    assert!(live.installed(), "an arena that wrote a named row is installed");
    assert_eq!(live.placement_refusals(), 1, "the placement gate refused once");
    // Witness 6 (the rank-KV wiring step): the arena's device actually served the
    // rank's KV and indexer-K rows. A block-placement plan alone is not the storage
    // the attention reads, so `owned` also needs this row witness.
    live.write_request_rows(1, &own, 2, 4, &[1, 3])
        .expect("rank 1's rows are served");
    assert!(live.kv_wired());
    assert_eq!(live.witness(), PlacementWitness::new(true, 1, live.kv_rows_written() + live.indexer_k_rows_written()));

    let steps = 3u64;
    let owned =
        AttentionScopeWitness::new(own.cards(), own.foreign_count(1), live.witness(), steps);
    assert!(owned.gate_owned(), "the gate half is live");
    assert!(owned.placement_owned(), "the placement half is live");
    assert_eq!(owned.scope(), "owned", "all five witnesses hold");
    owned.check_claim("owned").expect("the derived claim is accepted");

    // Witness 1: a one-card table, built for real.
    let mut one = ReqOwnership::new(1).expect("one card");
    one.admit(0, 0).expect("req 0");
    let w = AttentionScopeWitness::new(one.cards(), own.foreign_count(1), live.witness(), steps);
    assert_eq!(w.scope(), "replicated");
    assert_eq!(w.missing_witness(), "cards>1");

    // Witness 2: a local-only multi-card table (no admission replay, the
    // negative). It really has zero foreign requests.
    let mut local_only = ReqOwnership::new(CARDS).expect("cards");
    local_only.admit(1, 1).expect("only rank 1's request is known here");
    assert_eq!(local_only.foreign_count(1), 0);
    let w = AttentionScopeWitness::new(
        local_only.cards(),
        local_only.foreign_count(1),
        live.witness(),
        steps,
    );
    assert_eq!(w.scope(), "replicated", "a local-only table must not claim owned");
    assert_eq!(w.missing_witness(), "foreign_count>0");

    // Witness 3: no per-rank arena installed. A constructed-but-unused arena is
    // not installed; `not_installed` is the single-card state.
    let fresh = RankArena::new(1, geom, RecordingArenaDevice::default()).expect("rank 1 arena");
    assert!(!fresh.installed());
    assert_eq!(fresh.placement_refusals(), 0);
    assert_eq!(fresh.witness(), PlacementWitness::not_installed());
    let w = AttentionScopeWitness::new(own.cards(), 1, fresh.witness(), steps);
    assert_eq!(w.scope(), "replicated");
    assert_eq!(w.missing_witness(), "rank_arena.installed");

    // Witness 4: the arena is installed but never refused -- only wrapped. This is
    // G-P5D5-2 negative 2: an installed wrapper with no refusal witness.
    let mut wrapped = RankArena::new(1, geom, RecordingArenaDevice::default()).expect("rank 1 arena");
    wrapped.alloc(1, BLOCKS_PER_REQ, &own).expect("its own request only");
    assert!(wrapped.installed() && wrapped.placement_refusals() == 0);
    let w = AttentionScopeWitness::new(own.cards(), 1, wrapped.witness(), steps);
    assert_eq!(w.scope(), "replicated");
    assert_eq!(w.missing_witness(), "rank_arena.placement_refusals>0");

    // The named case: placement installed and a foreign request gated (refused),
    // but no attention stage admitted through the stage gate yet. It must not
    // claim `owned`.
    let no_stage = AttentionScopeWitness::new(own.cards(), 1, live.witness(), 0);
    assert_eq!(no_stage.scope(), "replicated");
    assert_eq!(no_stage.missing_witness(), "attention_gated_steps>0");
    assert!(!no_stage.gate_owned(), "the gate half needs a gated step");

    // Orthogonality: a live gate over a replicated placement is exactly
    // `gate=owned, scope=replicated`, and a replicated gate over a live placement
    // is still `replicated`.
    let gate_only = AttentionScopeWitness::new(4, 1, PlacementWitness::not_installed(), 9);
    assert!(gate_only.gate_owned() && !gate_only.placement_owned());
    assert_eq!(gate_only.scope(), "replicated");
    let placement_only = AttentionScopeWitness::new(4, 1, live.witness(), 0);
    assert!(!placement_only.gate_owned() && placement_only.placement_owned());
    assert_eq!(placement_only.scope(), "replicated");
    assert_eq!(
        AttentionScopeWitness::new(4, 1, live.witness(), 1).scope(),
        "owned",
        "both halves live is the only owned state"
    );

    // The claim judge: a claim the witnesses contradict is a named refusal, never
    // a silently printed string. Over-claims and under-claims are both refused.
    for (w, claimed, witness) in [
        (no_stage, "owned", "attention_gated_steps>0"),
        (
            AttentionScopeWitness::new(1, 0, PlacementWitness::not_installed(), 0),
            "owned",
            "cards>1",
        ),
        (
            AttentionScopeWitness::new(4, 0, live.witness(), steps),
            "owned",
            "foreign_count>0",
        ),
        (
            AttentionScopeWitness::new(4, 1, fresh.witness(), steps),
            "owned",
            "rank_arena.installed",
        ),
        (
            AttentionScopeWitness::new(4, 1, wrapped.witness(), steps),
            "owned",
            "rank_arena.placement_refusals>0",
        ),
        (owned, "replicated", "none"),
    ] {
        let err = w
            .check_claim(claimed)
            .expect_err("the witnesses contradict the claim");
        let text = err.to_string();
        assert!(
            text.starts_with("mimo26f-dp-attn: attention scope claim '"),
            "the refusal names the claim and the frozen prefix: {text}"
        );
        assert!(
            text.contains(&format!("first missing witness: {witness}")),
            "the refusal names the first missing witness: {text}"
        );
        assert!(
            text.contains("derived="),
            "the refusal names the derived scope: {text}"
        );
    }
}

/// The two new B1 accessors are the placement half's own witnesses: a fresh arena
/// is not installed, registration alone writes no row, only a real placement makes
/// it installed, and the refusal counter moves only for the placement gate (never
/// for a successful placement). It is the arena's counter, not the read-gate entry
/// closure's.
#[test]
fn p5d5_rank_arena_reports_installed_and_placement_refusals() {
    let mut own = ReqOwnership::new(CARDS).expect("cards");
    own.admit(1, 1).expect("rank 1's request");
    own.admit(2, 2).expect("rank 2's foreign request");
    let geom = kv_cfg().geometry(B_MAX, JOINT_STRIDE).expect("the joint stride");
    let mut arena = RankArena::new(1, geom, RecordingArenaDevice::default()).expect("rank 1 arena");

    assert!(!arena.installed(), "a constructed arena is not installed");
    assert_eq!(arena.placement_refusals(), 0);
    assert_eq!(arena.witness(), PlacementWitness::not_installed());

    // Registration alone writes no device row, so it is not a placement.
    arena.attach(1, &own).expect("rank 1 registers");
    assert!(!arena.installed(), "registration without blocks is not installed");
    assert_eq!(arena.placement_refusals(), 0);

    // A foreign refusal moves the arena's own counter and places nothing.
    arena.attach(2, &own).expect_err("rank 2's request is foreign");
    assert_eq!(arena.placement_refusals(), 1);
    assert!(!arena.installed());
    assert!(arena.device().rows().is_empty());
    arena.alloc(2, BLOCKS_PER_REQ, &own).expect_err("foreign alloc");
    assert_eq!(arena.placement_refusals(), 2, "both refusals are counted");
    assert!(arena.device().rows().is_empty());
    assert!(arena.blocks().is_empty());

    // The successful placement flips `installed` and does not move the refusals.
    arena.alloc(1, BLOCKS_PER_REQ, &own).expect("rank 1 places");
    assert!(arena.installed());
    assert_eq!(arena.placement_refusals(), 2, "a placement is not a refusal");
    // The row witness is still zero: a block placement is not a served KV row, so
    // the arena cannot carry an `owned` claim yet (the rank-KV wiring step).
    assert_eq!(arena.witness(), PlacementWitness::new(true, 2, 0));
    assert!(!arena.kv_wired());
    arena.attach(2, &own).expect_err("still foreign");
    assert_eq!(arena.placement_refusals(), 3, "the counter is monotone");
}

/// G-P5D5-2 negative 3: the scope must be derived, not a constant. The device's
/// `attention_scope`/`attention_gate_owned` delegate to the witness derivation,
/// the rendered line prints every witness the claim was derived from, and
/// `install_placement` reads the arena's own accessors.
#[test]
fn p5d5_attention_scope_is_derived_not_declared() {
    let src = include_str!("../src/forward_device.rs");
    let flat = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();

    let scope = src
        .split("pub fn attention_scope(")
        .nth(1)
        .expect("the scope accessor exists");
    let scope = flat(scope.split("pub fn ").next().expect("a body"));
    assert!(
        scope.contains("self.attention_scope_witness().scope()"),
        "attention_scope must derive from the witness, not a literal: {scope}"
    );
    assert!(
        !scope.contains("\"replicated\"") && !scope.contains("\"owned\""),
        "attention_scope must not return a scope literal: {scope}"
    );

    let gate = src
        .split("pub fn attention_gate_owned(")
        .nth(1)
        .expect("the gate accessor exists");
    let gate = flat(gate.split("pub fn ").next().expect("a body"));
    assert!(
        gate.contains("self.attention_scope_witness().gate_owned()"),
        "attention_gate_owned must read the shared witness: {gate}"
    );

    let line = src
        .split("pub fn attention_line(")
        .nth(1)
        .expect("the line accessor exists");
    let line = flat(line.split("pub fn ").next().expect("a body"));
    for field in [
        "scope={}",
        "cards={}",
        "gated_steps={}",
        "foreign={}",
        "arena_installed={}",
        "placement_refusals={}",
        "kv={}",
    ] {
        assert!(
            line.contains(&flat(field)),
            "the attention line must print the witness field {field}: {line}"
        );
    }
    assert!(
        line.contains("ifscope==\"owned\"{\"per-rank\"}else{\"single-process\"}"),
        "the kv field must be derived by the same quantity: {line}"
    );

    let install = src
        .split("pub fn install_placement<")
        .nth(1)
        .expect("the placement accessor exists");
    let install = flat(install.split("pub fn ").next().expect("a body"));
    assert!(
        install.contains("arena.witness()"),
        "install_placement must read the arena's own witnesses: {install}"
    );
    assert!(
        install.contains("arena.rank()!=self.my_rank"),
        "install_placement must refuse another rank's witnesses: {install}"
    );

    // The five witnesses and the one derivation. The scope literals may appear
    // only in `AttentionScopeWitness::scope`.
    let arena = include_str!("../src/rank_arena.rs");
    let scope_fn = arena
        .split("pub const fn scope(&self)")
        .nth(1)
        .expect("the derivation exists");
    let scope_fn = flat(scope_fn.split("pub fn missing_witness").next().expect("a body"));
    assert!(scope_fn.contains("\"owned\"") && scope_fn.contains("\"replicated\""));
    for witness in [
        "cards>1",
        "foreign_count>0",
        "rank_arena.installed",
        "rank_arena.placement_refusals>0",
        "attention_gated_steps>0",
    ] {
        assert!(
            flat(arena).contains(&flat(witness)),
            "the derivation must name the witness {witness}"
        );
    }
}

/// A forward over the pinned fixture: the same sandbox driver shape the KV host-tier
/// tests use (declarations-only device, pinned host arenas).
///
/// The fixture tag carries a per-call sequence: `loaded` materialises a
/// process+tag keyed temp directory and rewrites it from scratch, so a shared tag
/// lets one test's rewrite delete another's directory while the harness runs the
/// tests of one binary in parallel.
fn scope_device() -> EagerForwardDevice {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (_dir, model) = loaded(&format!("mimo26f-p5d5-scope-{seq}"), Variant::Ok);
    let plan = ResidencyPlan::build(model.plan()).expect("plan");
    let shapes = ShapeIndex::from_load_plan(model.plan()).expect("shape index");
    let mut cfg = ForwardDeviceConfig::for_plan(&plan);
    cfg.async_copy = false;
    cfg.compute =
        ComputeMode::transfer_only("sandbox: attention scope derivation probe").expect("reason");
    let resident = WeightArena::attach(
        DeviceBuf::alloc_pinned(plan.resident_arena_bytes as usize).expect("pinned resident"),
    );
    let streamed = WeightArena::attach(
        DeviceBuf::alloc_pinned(cfg.streamed_arena_need(&plan) as usize).expect("pinned streamed"),
    );
    EagerForwardDevice::attach(plan, shapes, cfg, resident, streamed).expect("attach pinned arenas")
}

/// G-P5D5-2 on the product surface: a forward with no per-rank placement reports
/// `replicated`, and even a live placement plus a refused foreign request does not
/// claim `owned` until an attention stage has actually been admitted through the
/// gate. `install_placement` refuses another rank's arena by name.
#[test]
fn p5d5_attention_scope_reports_replicated_until_a_stage_is_gated() {
    let mut fwd = scope_device();
    assert_eq!(fwd.attention_scope(), "replicated", "no placement is installed");
    assert!(
        !fwd.attention_gate_owned(),
        "the one-card default has no foreign request"
    );
    let line = fwd.attention_line();
    for field in [
        "scope=replicated",
        "gate=none",
        "cards=1",
        "gated_steps=0",
        "foreign=0",
        "arena_installed=no",
        "placement_refusals=0",
        "kv=single-process",
    ] {
        assert!(
            line.contains(field),
            "the fresh line must be truthful ({field}): {line}"
        );
    }

    // Witnesses 1+2: a real multi-card table with a foreign request for rank 1.
    let mut own = ReqOwnership::new(CARDS).expect("cards");
    own.admit(1, 1).expect("rank 1's request");
    own.admit(2, 2).expect("rank 2's foreign request");
    assert_eq!(own.foreign_count(1), 1);
    fwd.install_ownership(own.clone(), 1).expect("rank 1");
    assert_eq!(
        fwd.attention_scope(),
        "replicated",
        "the gate half alone is not a placement"
    );
    assert!(
        !fwd.attention_gate_owned(),
        "no stage has been admitted through the gate yet"
    );

    // Witnesses 3+4: a per-rank arena that placed its own request and refused the
    // foreign one. The witnesses come from the arena's own accessors.
    let geom = kv_cfg().geometry(B_MAX, JOINT_STRIDE).expect("the joint stride");
    let mut arena = RankArena::new(1, geom, RecordingArenaDevice::default()).expect("rank 1 arena");
    arena.alloc(1, BLOCKS_PER_REQ, &own).expect("rank 1 places");
    arena.attach(2, &own).expect_err("rank 2's request is foreign");
    assert!(arena.installed() && arena.placement_refusals() == 1);

    // Another rank's arena is refused by name: the rank axis has one source.
    let other = RankArena::new(0, geom, RecordingArenaDevice::default()).expect("rank 0 arena");
    let err = fwd.install_placement(&other).expect_err("rank 0 witnesses on rank 1");
    assert!(
        err.to_string().contains("placement witnesses for rank 0 cannot be installed on rank 1"),
        "the cross-rank placement refusal is named: {err}"
    );

    fwd.install_placement(&arena).expect("rank 1 placement");
    // Placement installed and a foreign request gated, but no attention stage yet:
    // the line must stay replicated and print the witness that is missing.
    let line = fwd.attention_line();
    assert!(line.contains("arena_installed=yes"), "{line}");
    assert!(line.contains("placement_refusals=1"), "{line}");
    assert!(line.contains("gated_steps=0"), "{line}");
    assert!(line.contains("foreign=1"), "{line}");
    assert!(line.contains("cards=4"), "{line}");
    assert!(line.contains("scope=replicated"), "{line}");
    assert!(line.contains("kv=single-process"), "{line}");
    let w = fwd.attention_scope_witness();
    assert_eq!(w.missing_witness(), "attention_gated_steps>0");
    w.check_claim("replicated").expect("the truthful claim is accepted");
    assert!(
        w.check_claim("owned").is_err(),
        "no gated attention step yet, so `owned` must be refused"
    );
    assert!(
        !fwd.attention_gate_owned(),
        "the gate witness is a stage count, not a table lookup"
    );
}

// ===========================================================================
// B3: the per-rank attention step over owned requests only
// ===========================================================================

/// The admitted set the B3 gates use: `owner_rank(req) = req % CARDS`, so each of
/// the four ranks owns two of the eight requests and six are foreign to it.
fn admitted_all() -> (ReqOwnership, Vec<u32>) {
    let mut own = ReqOwnership::new(CARDS).expect("a non-zero card count");
    for req in 0..REQUESTS {
        own.admit(req, req as u64).expect("in-order admission");
    }
    let all = own.admitted_requests();
    assert_eq!(
        all,
        (0..REQUESTS).collect::<Vec<u32>>(),
        "the batch axis is the one owner vector, in ascending id order"
    );
    (own, all)
}

/// The requests `rank` owns, in ascending order, read from the one table.
fn owned_by(own: &ReqOwnership, rank: u8, all: &[u32]) -> Vec<u32> {
    all.iter()
        .copied()
        .filter(|&req| own.owner_rank(req).expect("admitted above") == rank)
        .collect()
}

/// G-P5D5-3 (union leg): every rank runs the per-rank attention step over the
/// **same** admitted set and attends exactly the requests it owns. The union of
/// the attended sets is then the admitted set, exactly once each -- so no request
/// is silently unattended -- and the per-rank partitions are recomputable rather
/// than trusted. Dropping one rank's run (or letting a rank skip a request it
/// owns) leaves the union short, which is the red this predicate exists for.
#[test]
fn p5d5_per_rank_attention_union_is_complete() {
    let (own, all) = admitted_all();
    let mut fwd = scope_device();
    let mut runs: Vec<RankAttentionRun> = Vec::new();
    let mut per_rank_blocks: Vec<Vec<u32>> = vec![Vec::new(); CARDS as usize];

    for rank in 0..CARDS {
        fwd.install_ownership(own.clone(), rank).expect("rank in range");
        let geom = kv_cfg()
            .geometry(B_MAX, JOINT_STRIDE)
            .expect("the joint-condition stride");
        let mut arena = RankArena::new(rank, geom, RecordingArenaDevice::default())
            .expect("a per-rank arena");
        let run = fwd
            .run_owned_attention(&mut arena, BLOCKS_PER_REQ)
            .expect("the per-rank step runs");

        let mine = owned_by(&own, rank, &all);
        assert_eq!(
            run.attended(),
            mine.as_slice(),
            "rank {rank} attends exactly the requests it owns"
        );
        assert_eq!(
            run.refused().len(),
            all.len() - mine.len(),
            "rank {rank} refuses every foreign request, not silently skips it"
        );
        assert!(
            run.partitions(),
            "attended and refused together cover the admitted set: {run:?}"
        );
        assert!(
            run.blocks().iter().all(|&b| in_rank_window(b, rank)),
            "every global id rank {rank} places is in its own window"
        );
        per_rank_blocks[rank as usize] = run.blocks();
        assert!(
            run.line().contains("union=complete"),
            "the rank line derives its own union verdict: {}",
            run.line()
        );
        runs.push(run);
    }

    assert!(
        RankAttentionRun::union_is_complete(&runs, &all),
        "the four ranks' attended sets must cover the admitted set exactly once"
    );
    assert!(
        RankAttentionRun::ownership_respected(&runs, &own),
        "no rank may attend another rank's request or refuse its own"
    );

    // The per-rank global block windows are pairwise disjoint and their union is
    // complete: the bridge's `rank_base(rank) + local` translation at work.
    for a in 0..CARDS as usize {
        for b in (a + 1)..CARDS as usize {
            assert_eq!(
                overlap(&per_rank_blocks[a], &per_rank_blocks[b]),
                0,
                "rank {a} and rank {b} must not place the same global block"
            );
        }
    }
    let mut union: Vec<u32> = per_rank_blocks.iter().flatten().copied().collect();
    union.sort_unstable();
    union.dedup();
    assert_eq!(
        union.len(),
        (REQUESTS * BLOCKS_PER_REQ) as usize,
        "every admitted request's blocks are placed exactly once across ranks"
    );

    // Negative: rank 1's run dropped from the union -- rank 1 did not attend its
    // own req1/req5 and no other rank may attend them, so the union is short.
    assert!(
        !RankAttentionRun::union_is_complete(&runs[..1], &all),
        "a rank that skips its own requests must leave the union incomplete"
    );
    // Negative: only rank 0's run -- the requests rank 0 refused are unattended.
    assert!(
        !RankAttentionRun::union_is_complete(&runs[..2], &all),
        "a request refused by a non-owner and unattended by its owner is a hole"
    );
}

/// A gated-read double: it records every indexer-K/MLA read that reaches it, so
/// "the gate refused before the device" is executable without a GPU.
#[derive(Default)]
struct RecordingGatedKv {
    reads: RefCell<Vec<u32>>,
}

impl RecordingGatedKv {
    fn reads(&self) -> Vec<u32> {
        self.reads.borrow().clone()
    }
}

impl GatedKvDevice for RecordingGatedKv {
    fn read_mla(&self, req: u32, pos: u32) -> EngineResult<Vec<u8>> {
        self.reads.borrow_mut().push(req);
        Ok(vec![(req as u8).wrapping_add(pos as u8)])
    }

    fn read_indexer_k(&self, req: u32, layer: u16, pos: u32) -> EngineResult<Vec<u8>> {
        self.reads.borrow_mut().push(req);
        Ok(vec![(req as u8)
            .wrapping_add(layer as u8)
            .wrapping_add(pos as u8)])
    }

    fn read_mla_params(&self, req: u32, pos: u32) -> EngineResult<Vec<u8>> {
        self.reads.borrow_mut().push(req);
        Ok(vec![(req as u8).wrapping_add(pos as u8)])
    }
}

/// The deliberately wrong order for the per-rank step: touch the device surface
/// first and gate afterwards (here the gate is not reached at all). It exists so
/// the "the device was untouched" assertions below have teeth.
fn tampered_read_first(kv: &RecordingGatedKv, req: u32) {
    let _ = kv.read_indexer_k(req, 1, 0);
}

/// G-P5D5-3 (refusal leg): a foreign request's attention is refused by the stage
/// gate and never executed here. The device double records nothing for it: no
/// device row through the arena, and no indexer-K/MLA read through the read gate.
/// The tampered read-before-gate path is shown to reach the device, so the
/// "untouched" assertion is a measurement and not a tautology.
#[test]
fn p5d5_per_rank_attention_refuses_foreign_and_touches_no_device() {
    let (own, all) = admitted_all();
    let foreign = 0u32; // rank 0's request, refused by rank 1
    let mine = owned_by(&own, 1, &all);
    assert_eq!(mine, vec![1, 5]);

    // The per-rank loop: rank 1 attends req1/req5 and refuses the other six.
    let mut fwd = scope_device();
    fwd.install_ownership(own.clone(), 1).expect("rank 1");
    let geom = kv_cfg()
        .geometry(B_MAX, JOINT_STRIDE)
        .expect("the joint-condition stride");
    let mut arena =
        RankArena::new(1, geom, RecordingArenaDevice::default()).expect("rank 1 arena");
    let run = fwd
        .run_owned_attention(&mut arena, BLOCKS_PER_REQ)
        .expect("the per-rank step runs");
    assert_eq!(run.attended(), mine.as_slice());
    assert!(
        run.refused().contains(&foreign),
        "rank 0's request is refused by rank 1, never attended"
    );

    // The arena wrote one device row per attended request and nothing for a
    // foreign one; every row is this rank's own global request id.
    let rows: Vec<u32> = arena
        .device()
        .rows()
        .into_iter()
        .map(|(row, _)| row)
        .collect();
    assert_eq!(rows, vec![1, 5], "one device row per owned request, in order");
    assert!(
        !rows.contains(&foreign),
        "the refused foreign request wrote no device row"
    );
    assert_eq!(
        arena.pool().free_count(),
        B_MAX - BLOCKS_PER_REQ * mine.len() as u32,
        "a refused foreign request consumes no physical block"
    );

    // The tampered write-first path does reach the device, so "no foreign row"
    // above is load bearing.
    let mut tampered = RecordingArenaDevice::default();
    tampered_write_first(&mut tampered, foreign, &[rank_base(1, B_MAX)]);
    assert_eq!(
        tampered.rows().len(),
        1,
        "the ungated write-first path leaves a foreign row behind (the negative is real)"
    );

    // The read gate: rank 1's indexer-K read for a foreign request is refused by
    // the one gate before the device, and the owned request reads normally.
    let kv = RecordingGatedKv::default();
    let gated = OwnedKv::new(&kv, &own, 1).expect("rank 1 is in range");
    let err = gated
        .read_indexer_k(foreign, 1, 0)
        .expect_err("req0 belongs to rank 0");
    assert_eq!(
        err.to_string(),
        "dp-attn: request 0 KV belongs to rank 0, not rank 1"
    );
    assert!(
        kv.reads().is_empty(),
        "the refused read never reached the indexer-K device"
    );
    gated
        .read_indexer_k(1, 1, 0)
        .expect("req1 is rank 1's to read");
    assert_eq!(kv.reads(), vec![1]);

    // The same read without the gate: the device records the foreign request, so
    // the emptiness above is exactly what the gate buys.
    tampered_read_first(&kv, foreign);
    assert_eq!(
        kv.reads(),
        vec![1, 0],
        "a read-before-gate path reaches the device for a foreign request (red)"
    );
}

/// G-P5D5-3 (witness leg): the per-rank loop makes the gate half live (a gated
/// step, a real foreign count) and the arena placement half live (an installed
/// arena that refused foreign requests), but the scope is still **derived** from
/// the run's installed witnesses. Without `install_placement` the line keeps the
/// truthful `replicated` shape; installing the rank's own arena flips it to
/// `scope=owned ... arena_installed=yes placement_refusals>=1 kv=per-rank`
/// without touching the derivation.
#[test]
fn p5d5_owned_attention_flips_the_line_only_with_install_placement() {
    let (own, all) = admitted_all();
    let mut fwd = scope_device();
    let mine = owned_by(&own, 0, &all);
    let foreign = all.len() - mine.len();

    // The single-process shape stays truthful before any placement is installed.
    let fresh = fwd.attention_line();
    assert!(fresh.contains("scope=replicated"), "{fresh}");
    assert!(fresh.contains("arena_installed=no"), "{fresh}");
    assert!(fresh.contains("kv=single-process"), "{fresh}");

    fwd.install_ownership(own.clone(), 0).expect("rank 0");
    let geom = kv_cfg()
        .geometry(B_MAX, JOINT_STRIDE)
        .expect("the joint-condition stride");
    let mut arena =
        RankArena::new(0, geom, RecordingArenaDevice::default()).expect("rank 0 arena");
    let kv_requests: Vec<RequestKv> = all
        .iter()
        .map(|&req| RequestKv::new(req, 2))
        .collect();
    let run = fwd
        .run_owned_attention_rows(&mut arena, BLOCKS_PER_REQ, &kv_requests, 4, &[1, 3])
        .expect("the per-rank step runs");
    assert_eq!(run.attended(), mine.as_slice());
    assert!(
        arena.installed() && arena.placement_refusals() as usize == foreign,
        "the loop left a live placement: installed with one refusal per foreign request"
    );

    // The loop ran, but the run's placement was not fed to the derivation: the
    // line must stay `replicated` and print the missing witness by name.
    let line = fwd.attention_line();
    for field in [
        "scope=replicated",
        "gate=owned",
        "cards=4",
        "rank=0",
        "foreign=6",
        "arena_installed=no",
        "placement_refusals=0",
        "kv=single-process",
    ] {
        assert!(
            line.contains(field),
            "the un-installed line must stay truthful ({field}): {line}"
        );
    }
    assert!(line.contains(&format!("gated_steps={}", mine.len())), "{line}");
    assert_eq!(
        fwd.attention_scope_witness().missing_witness(),
        "rank_arena.installed",
        "the derivation names the first missing witness"
    );

    // `install_placement` feeds the arena's own witnesses; the derivation is
    // unchanged and the line flips to the per-rank shape.
    fwd.install_placement(&arena).expect("rank 0's own arena");
    let line = fwd.attention_line();
    for field in [
        "scope=owned",
        "gate=owned",
        "cards=4",
        "gated_steps=2",
        "foreign=6",
        "arena_installed=yes",
        "placement_refusals=6",
        "kv=per-rank",
    ] {
        assert!(
            line.contains(field),
            "the installed line must derive the per-rank shape ({field}): {line}"
        );
    }
    let w = fwd.attention_scope_witness();
    assert_eq!(w.missing_witness(), "none");
    w.check_claim("owned").expect("the derived owned claim is accepted");
    assert!(
        w.check_claim("replicated").is_err(),
        "an under-claim contradicts the witnesses too"
    );

    // Another rank's arena cannot be installed over this rank's run.
    let other = RankArena::new(1, geom, RecordingArenaDevice::default()).expect("rank 1 arena");
    let err = fwd
        .install_placement(&other)
        .expect_err("rank 1 witnesses on rank 0");
    assert!(
        err.to_string()
            .contains("placement witnesses for rank 1 cannot be installed on rank 0"),
        "the cross-rank placement refusal is named: {err}"
    );

    // And the per-rank step itself refuses an arena bound to another rank: the
    // rank axis has exactly one source, `my_rank`.
    let mut other_mut =
        RankArena::new(1, geom, RecordingArenaDevice::default()).expect("rank 1 arena");
    let err = fwd
        .run_owned_attention(&mut other_mut, BLOCKS_PER_REQ)
        .expect_err("rank 1's arena cannot run rank 0's step");
    assert!(
        err.to_string()
            .contains("rank 0's attention step cannot run over rank 1's arena"),
        "the per-rank step names the arena-rank mismatch: {err}"
    );
}

/// G-P5D5-3 (ordering leg): the per-rank loop must gate before any device
/// surface. The source order is pinned (`OwnedAttention::begin` and the device
/// `gate` before `RankArena::alloc`), and the executable negative above shows
/// what a read-before-gate path costs. The rendered rank line is the artifact the
/// p5b judge recomputes the union from.
#[test]
fn p5d5_rank_attention_line_and_loop_ordering() {
    let src = include_str!("../src/forward_device.rs");
    let flat = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();

    let loop_body = src
        .split("pub fn run_owned_attention<")
        .nth(1)
        .expect("the per-rank loop exists");
    // Take only the function body: stop at the next method in the impl block.
    let loop_body = loop_body
        .split("pub fn attention_scope_witness")
        .next()
        .expect("a body");
    let loop_body = flat(loop_body);
    let gate_at = loop_body
        .find("self.owned_attention_stage_for(req)")
        .expect("the loop gates each request");
    let place_at = loop_body
        .find("arena.alloc(req,blocks_per_request,&self.ownership)")
        .expect("the loop places each owned request's blocks");
    assert!(
        gate_at < place_at,
        "the per-rank loop must gate before it places or reads anything: {loop_body}"
    );

    let stage = src
        .split("fn owned_attention_stage_for(")
        .nth(1)
        .expect("the per-request stage gate exists");
    let stage = flat(stage.split("fn owned_attention_stage(").next().expect("a body"));
    let begin_at = stage
        .find("OwnedAttention::new(&self.ownership,self.my_rank)?.begin(req)?")
        .expect("the stage boundary gate is OwnedAttention::begin");
    let device_at = stage
        .find("letgate=self.owned_device_kv()?;gate.gate(req)?;")
        .expect("the device gate is the shared OwnedDeviceKv composition");
    let count_at = stage
        .find("self.attention_gated_steps+=1;")
        .expect("only an admitted stage is counted");
    assert!(
        begin_at < device_at && device_at < count_at,
        "the gate must precede the device surface and the counter: {stage}"
    );

    // Neither the loop nor the per-request stage reaches a bare KV/indexer-K entry
    // point: the only device surface the loop touches is the gated
    // `RankArena::alloc`, so another rank's KV/indexer-K cannot be read here. The
    // reads themselves are composed by the layer body, which runs only for an
    // attended request.
    for entry in ["read_mla", "read_indexer_k", "read_mla_params"] {
        assert!(
            !loop_body.contains(entry),
            "the per-rank loop must not reach the bare {entry} entry: {loop_body}"
        );
        assert!(
            !stage.contains(entry),
            "the stage gate must not reach the bare {entry} entry: {stage}"
        );
    }

    // The rendered rank line: the fields the judge needs, all recomputable.
    let (own, all) = admitted_all();
    let mut fwd = scope_device();
    fwd.install_ownership(own.clone(), 2).expect("rank 2");
    let geom = kv_cfg()
        .geometry(B_MAX, JOINT_STRIDE)
        .expect("the joint-condition stride");
    let mut arena =
        RankArena::new(2, geom, RecordingArenaDevice::default()).expect("rank 2 arena");
    let run = fwd
        .run_owned_attention(&mut arena, BLOCKS_PER_REQ)
        .expect("the per-rank step runs");
    let line = run.line();
    assert!(line.starts_with("mimo26f-p5d5-rank-attention detail="), "{line}");
    for field in [
        "cards=4",
        "rank=2",
        "admitted=<0,1,2,3,4,5,6,7>",
        "attended=<2,6>",
        "refused=<0,1,3,4,5,7>",
        "union=complete",
    ] {
        assert!(line.contains(field), "the rank line must print {field}: {line}");
    }
    assert_eq!(run.rank(), 2);
    assert_eq!(run.cards(), CARDS);
    assert_eq!(run.admitted(), all.as_slice());
}

// ===========================================================================
// B4: the per-process top-k chain, stamped with this process's rank
// ===========================================================================

/// The plan the B4 gates drive: layer 0 is full (it selects), layer 3 is shared
/// and reuses layer 0 within the same forward (the frozen `TopkChain` rule).
fn topk_plan() -> SparsePlan {
    SparsePlan::from_full_layers(4, &[0]).expect("a well formed layer plan")
}

/// The sequence slot a request occupies in the admitted batch: its index in
/// ascending id order, so every process derives the same slot from the one owner
/// vector (the same value [`EagerForwardDevice::run_owned_topk`] uses).
fn admitted_seq(all: &[u32], req: u32) -> u32 {
    all.iter().position(|&r| r == req).expect("admitted above") as u32
}

/// G-P5D5-4: the top-k stamp is per process. A full layer publishes each owned
/// request's set stamped `(forward_id, my_rank)`; the shared layer that follows in
/// the same forward takes the frozen `Reuse` and the chain's stats are `(n, n)`.
/// A live set whose rank is not this process's rank, and a later forward that
/// never called `reset_forward`, are the two frozen named refusals -- so a stamp
/// written as a constant rank (or keyed on request 0's owner) cannot pass.
#[test]
fn p5d5_topk_stamp_is_per_process_rank() {
    let (own, all) = admitted_all();
    let rank = 2u8;
    let mine = owned_by(&own, rank, &all);
    assert_eq!(mine, vec![2, 6]);
    let foreign = all.len() - mine.len();

    let mut fwd = scope_device();
    fwd.install_ownership(own.clone(), rank).expect("rank 2 in range");
    let forward = fwd.begin_topk_forward();
    assert_eq!(forward, 1, "the first forward id is 1");
    assert_eq!(fwd.forward_id(), forward);
    let mut chain: StampedTopkChain<u32> = StampedTopkChain::new(topk_plan());

    // Full layer 0: this process selects a fresh set for every request it owns.
    let calls = RefCell::new(Vec::new());
    let run = fwd
        .run_owned_topk(&mut chain, 0, |req| {
            calls.borrow_mut().push(req);
            Ok(req + 100)
        })
        .expect("the full layer selects");
    assert_eq!(run.selected(), mine.as_slice());
    assert!(run.reused().is_empty(), "a full layer never reuses");
    assert_eq!(run.refused().len(), foreign);
    assert_eq!(run.forward_id(), forward);
    assert!(run.partitions(), "selected and refused cover the admitted set");
    assert_eq!(chain.stats(), (mine.len() as u32, 0));
    assert_eq!(
        calls.into_inner(),
        mine,
        "only owned requests ever reach the top-k selector"
    );

    // The stamp carries this process's rank, never request 0's owner: request 0 is
    // rank 0's, so a `owner_rank_of(0)` stamp would read rank 0 here.
    assert_eq!(own.owner_rank(0).expect("admitted"), 0);
    for &req in &mine {
        let seq = admitted_seq(&all, req);
        assert_eq!(
            chain.stamp(seq),
            Some(TopkStamp { forward_id: forward, owner_rank: rank }),
            "the published set for request {req} is stamped with my_rank"
        );
    }

    let line = run.line();
    assert!(line.starts_with("mimo26f-p5d5-topk detail="), "{line}");
    for field in [
        "cards=4",
        "rank=2",
        "forward=1",
        "admitted=<0,1,2,3,4,5,6,7>",
        "selected=<2,6>",
        "reused=<>",
        "refused=<0,1,3,4,5,7>",
        "union=complete",
    ] {
        assert!(line.contains(field), "the top-k line must print {field}: {line}");
    }

    // Shared layer 3 in the same forward: every owned request takes the frozen
    // `Reuse`; the selector is never consulted, so it would panic if it were.
    let run = fwd
        .run_owned_topk(&mut chain, 3, |req| -> EngineResult<u32> {
            panic!("a shared layer must never select (request {req})")
        })
        .expect("the shared layer reuses");
    assert!(run.selected().is_empty(), "a shared layer publishes nothing");
    assert_eq!(run.reused(), mine.as_slice());
    assert_eq!(chain.stats(), (mine.len() as u32, mine.len() as u32));
    let line = run.line();
    for field in ["selected=<>", "reused=<2,6>", "refused=<0,1,3,4,5,7>", "union=complete"] {
        assert!(line.contains(field), "the reuse line must print {field}: {line}");
    }

    // Negative (constructive): a live set planted with another process's rank at a
    // slot this process owns is refused by the frozen cross-rank message.
    let mut foreign_chain: StampedTopkChain<u32> = StampedTopkChain::new(topk_plan());
    let seq = admitted_seq(&all, mine[0]);
    foreign_chain
        .publish(0, seq, 7u32, TopkStamp { forward_id: forward, owner_rank: 0 })
        .expect("a set published on rank 0 is planted at rank 2's slot");
    let err = fwd
        .run_owned_topk(&mut foreign_chain, 3, |_| Ok(0u32))
        .expect_err("rank 0's set may not be consumed by rank 2");
    assert_eq!(
        err.to_string(),
        "graph: index set for sequence 2 was published on rank 0 in forward 1, \
         but rank 2 forward 1 is consuming it"
    );
    // A stamp written as a constant rank 0 would have accepted it: that is the red
    // this refusal is load bearing against.
    check_stamp(
        TopkStamp { forward_id: forward, owner_rank: 0 },
        TopkStamp { forward_id: forward, owner_rank: 0 },
        seq,
    )
    .expect("a constant-0 consumer stamp would have gone green");

    // Negative (constructive): the second forward skips `chain.reset_forward`, so
    // the process-owned chain still carries forward 1's stamp and the frozen
    // cross-forward message fires instead of a silent reuse.
    let mut carried: StampedTopkChain<u32> = StampedTopkChain::new(topk_plan());
    fwd.run_owned_topk(&mut carried, 0, Ok).expect("forward 1 full layer");
    let second = fwd.begin_topk_forward();
    assert_eq!(second, forward + 1);
    fwd.run_owned_topk(&mut carried, 3, |_| Ok(0u32))
        .expect_err("forward 1's set may not be reused without a reset");
    let err = fwd
        .run_owned_topk(&mut carried, 3, |_| -> EngineResult<u32> {
            panic!("a stale carry is a named refusal, never a recompute")
        })
        .expect_err("the stale carry is still refused");
    assert_eq!(err.to_string(), "graph: index set for sequence 2 is from forward 1, not 2");

    // A fresh forward, cleared properly, is green again.
    carried.reset_forward();
    let run = fwd
        .run_owned_topk(&mut carried, 0, Ok)
        .expect("a properly reset forward selects again");
    assert_eq!(run.selected(), mine.as_slice());
    assert_eq!(run.forward_id(), second);
}

/// G-P5D5-4 (union leg): every process runs the per-process top-k step over the
/// **same** admitted set and selects exactly the requests it owns. The union of
/// the per-rank selections is then the admitted set, exactly once each, and no
/// foreign request is ever handed to the selector (no cross-rank top-k read).
/// Dropping a process's run leaves its own requests unattended (red), and judging
/// a run against a diverged owner table makes a non-owner selection red.
#[test]
fn p5d5_per_rank_topk_union_covers_admitted_once() {
    let (own, all) = admitted_all();
    let mut runs: Vec<RankTopkRun> = Vec::new();
    // One process per rank walks the same admitted set, exactly as the B3 union
    // gate does: the ownership table and the forward id move rank by rank.
    let mut fwd = scope_device();

    for rank in 0..CARDS {
        fwd.install_ownership(own.clone(), rank).expect("rank in range");
        fwd.begin_topk_forward();
        let mut chain: StampedTopkChain<u32> = StampedTopkChain::new(topk_plan());
        let read = RefCell::new(Vec::new());
        let run = fwd
            .run_owned_topk(&mut chain, 0, |req| {
                read.borrow_mut().push(req);
                Ok(req)
            })
            .expect("the per-process step selects");
        let mine = owned_by(&own, rank, &all);
        assert_eq!(run.selected(), mine.as_slice(), "rank {rank} selects only its own");
        assert!(run.partitions(), "rank {rank} partitions the admitted set");
        assert_eq!(
            read.into_inner(),
            mine,
            "the selector is never handed a foreign request on rank {rank}"
        );
        assert!(
            run.selected()
                .iter()
                .all(|&r| own.owner_rank(r).expect("admitted") == rank),
            "every selection belongs to its rank"
        );
        assert!(
            run.refused()
                .iter()
                .all(|&r| own.owner_rank(r).expect("admitted") != rank),
            "every refusal is a foreign request"
        );
        assert!(run.line().contains("union=complete"), "{}", run.line());
        runs.push(run);
    }

    assert!(
        RankTopkRun::union_is_complete(&runs, &all),
        "the four processes' selections must cover the admitted set exactly once"
    );
    assert!(
        RankTopkRun::ownership_respected(&runs, &own),
        "no process may select another rank's request or refuse its own"
    );

    // Negative: rank 1's run dropped from the union -- req1/req5 are unattended.
    assert!(
        !RankTopkRun::union_is_complete(&runs[..1], &all),
        "a process that skips its own requests must leave the union incomplete"
    );

    // Negative: the same runs judged against a diverged one-card table, where
    // rank 1's selections are another rank's requests.
    let mut single = ReqOwnership::new(1).expect("one card");
    for req in 0..REQUESTS {
        single.admit(req, req as u64).expect("in-order admission");
    }
    assert!(
        !RankTopkRun::ownership_respected(&runs[1..2], &single),
        "a selection by a rank that does not own the request is red"
    );
}

/// G-P5D5-4 (ordering and product leg): the per-process loop decides ownership
/// before it ever calls the selector, its stamp rank is `my_rank` (not request
/// 0's owner), it reuses the frozen `StampedTopkChain` surface unchanged, and the
/// product forward stamps and checks its index carry with `my_rank` too. The
/// rendered line is the artifact the p5b judge recomputes the partition from.
#[test]
fn p5d5_topk_line_and_loop_ordering_are_recomputable() {
    let src = include_str!("../src/forward_device.rs");
    let flat = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();

    let loop_body = src
        .split("pub fn run_owned_topk<")
        .nth(1)
        .expect("the per-process top-k step exists");
    let loop_body = loop_body
        .split("pub fn install_placement")
        .next()
        .expect("a body");
    let loop_body = flat(loop_body);
    assert!(
        loop_body.contains("chain:&mutStampedTopkChain<T>"),
        "the frozen stamped chain is the only selection surface: {loop_body}"
    );
    let gate_at = loop_body
        .find("self.owner_rank_of(req)")
        .expect("the loop decides ownership per request");
    let select_at = loop_body
        .find("letindices=select(req)?")
        .expect("the loop selects for an owned request");
    assert!(
        gate_at < select_at,
        "the ownership gate must precede the top-k read: {loop_body}"
    );
    assert!(
        loop_body.contains("TopkStamp{forward_id:self.forward_id,owner_rank:self.my_rank}"),
        "the loop's stamp rank is the process's my_rank: {loop_body}"
    );
    assert!(
        !loop_body.contains("owner_rank_of(0)"),
        "the loop's stamp must not key on request 0's owner: {loop_body}"
    );
    for entry in ["read_mla", "read_indexer_k", "read_mla_params", "index_carry"] {
        assert!(
            !loop_body.contains(entry),
            "the per-process top-k loop must not reach {entry}: {loop_body}"
        );
    }

    // The product path stamps and checks its carry with `my_rank` too; no product
    // stamp keys on request 0's owner any more.
    assert!(
        !flat(src).contains("owner_rank_of(0)"),
        "no product stamp may key on request 0's owner"
    );
    assert_eq!(
        src.matches("owner_rank: self.my_rank").count(),
        3,
        "the loop stamp plus the product publish and reuse check all use my_rank"
    );

    // The rendered line, from a real rank run: every field the judge recomputes.
    let (own, all) = admitted_all();
    let mut fwd = scope_device();
    fwd.install_ownership(own, 2).expect("rank 2");
    fwd.begin_topk_forward();
    let mut chain: StampedTopkChain<u32> = StampedTopkChain::new(topk_plan());
    let run = fwd
        .run_owned_topk(&mut chain, 0, Ok)
        .expect("the per-process step selects");
    let line = run.line();
    assert!(line.starts_with("mimo26f-p5d5-topk detail="), "{line}");
    for field in [
        "cards=4",
        "rank=2",
        "forward=1",
        "admitted=<0,1,2,3,4,5,6,7>",
        "selected=<2,6>",
        "reused=<>",
        "refused=<0,1,3,4,5,7>",
        "union=complete",
    ] {
        assert!(line.contains(field), "the top-k line must print {field}: {line}");
    }
    assert_eq!(run.rank(), 2);
    assert_eq!(run.cards(), CARDS);
    assert_eq!(run.admitted(), all.as_slice());
}
