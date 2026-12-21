//! Rank-KV wiring sandbox gates: the per-rank arena is the arena the
//! attention path reads.
//!
//! The producer's `p5d5-forward` lane used to run the B3 ownership/refusal loop
//! over a per-rank `KvDevice` arena while the trunk's attention read one
//! process-wide arena, so the canonical attention line had to stay
//! `scope=replicated kv=single-process`. This file gates the wiring that closes
//! that gap: [`EagerForwardDevice::run_owned_attention_rows`] drives the **rank
//! arena's** KV and indexer-K rows, at the rank's geometry, addressed by the
//! global request id, so `scope=owned kv=per-rank` is derived from rows that were
//! actually served.
//!
//! | gate | test | constructive negative |
//! | -- | -- | -- |
//! | (a) an owned request reads/writes only its rank's rows | `p5d5_owned_request_rows_stay_in_its_rank_arena` | a foreign request's row write/read is the frozen named refusal and records no row |
//! | (b) two ranks are disjoint and their union is the B7 ledger | `p5d5_two_ranks_row_sets_are_disjoint_and_match_the_ledger` | the union's row count is recomputed against `PerRankKvLedger`, not asserted |
//! | (c) an under-budget rank refuses before allocation | `p5d5_under_budget_rank_refuses_before_allocation` | the same requests fit the per-card budget, so the refusal is the budget, named before any arena exists |
//! | (d) the single-card path is byte-identical | `p5d5_single_card_lines_are_pinned_and_unchanged` | the no-binding attention line and the plan-only placement line are pinned by digest |
//! | (e) a body built for rank `r` reports `r` | `p5d5_rank_body_binds_its_own_rank` | a forward bound to another rank (and the one-card default) is refused by name |
//! | (f) four ranks' owner/row sets are disjoint and match the ledger | `p5d5_four_rank_rows_and_owner_sets_are_disjoint_and_match_the_ledger` | the union's rows are recomputed against `PerRankKvLedger`, and no row is written twice |
//!
//! Everything here is host-side: the row surface is the [`ArenaDevice`] trait's
//! per-rank entries, which the recording double below serves without device
//! memory, and the real `KvDevice` serves through the very same entries on a
//! lease. Nothing allocates device memory, so it runs with `IG_NO_CUDA=1`.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use mimo26f_engine::dp_attn::ReqOwnership;
use mimo26f_engine::forward_device::{
    ComputeMode, EagerForwardDevice, ForwardDeviceConfig, RankAttentionRun, ShapeIndex,
};
use mimo26f_engine::kv::{KvConfig, KvDtype};
use mimo26f_engine::kv_ledger::{PerRankKvLedger, RankTierBudget, RequestKv, SpillPolicy};
use mimo26f_engine::rank_arena::{ArenaDevice, RankArena, RankGeometry};
use mimo26f_engine::resident::{ResidencyPlan, WeightArena};
use mimo26f_engine::{RankBinding, RankExecutionBody, RankPlan};
use mimo26f_kernels::host::DeviceBuf;
use mimo26f_kernels::Fp8Result;

mod common;

use common::{loaded, Variant};

const LAYERS: u32 = 4;
const FULL_LAYERS: [u16; 2] = [1, 3];
const BLOCK_TOKENS: u32 = 128;
const MAX_TOKENS: u32 = 512;
const B_MAX: u32 = 8;
const JOINT_STRIDE: u32 = 10;
const CARDS: u8 = 4;
const BLOCKS_PER_REQ: u32 = 2;
/// One past the largest global request id the tests admit: the joint condition's
/// request axis (`max(blocks_per_request()=4, 8) == 8`).
const GLOBAL_REQ_BOUND: u32 = 8;

fn kv_cfg() -> KvConfig {
    KvConfig {
        layers: LAYERS,
        full_layers: FULL_LAYERS.to_vec(),
        block_tokens: BLOCK_TOKENS,
        max_tokens: MAX_TOKENS,
        dtype: KvDtype::Fp8E4M3,
    }
}

fn rank_base(rank: u8, b_max: u32) -> u32 {
    u32::from(rank) * b_max
}

/// One recorded row operation: the kind, the **global request id** it was
/// addressed with, the layer/full-index, the position, and the physical block the
/// arena's own table resolved it to. The physical block is the load-bearing
/// field: it is what makes "this rank's rows" checkable rather than the request id
/// alone.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RecordedRow {
    kind: &'static str,
    req: u32,
    layer: u32,
    pos: u32,
    physical: u32,
    read: bool,
}

/// The host double for the per-rank row surface: it holds the device block tables
/// the arena attached (`attach_request_at`) and resolves each row through them,
/// exactly as `KvGeometry::physical_block` does, so a row addressed at another
/// rank's request or another rank's global id is visible in the recording.
#[derive(Default)]
struct RecorderState {
    tables: BTreeMap<u32, Vec<u32>>,
    rows: Vec<RecordedRow>,
}

/// `Rc` on purpose: a clone is a second **handle** on the one recorder (a plain
/// `RefCell` clone would deep-copy the state and hide every row the arena wrote).
#[derive(Clone)]
struct RecordingRankKv {
    block_tokens: u32,
    state: std::rc::Rc<RefCell<RecorderState>>,
}

impl RecordingRankKv {
    fn new(block_tokens: u32) -> Self {
        Self {
            block_tokens,
            state: std::rc::Rc::new(RefCell::new(RecorderState::default())),
        }
    }

    fn rows(&self) -> Vec<RecordedRow> {
        self.state.borrow().rows.clone()
    }

    /// Resolve `(req, pos)` to the physical block the arena's table holds.
    fn physical(&self, req: u32, pos: u32) -> Fp8Result<u32> {
        let logical = pos / self.block_tokens;
        let state = self.state.borrow();
        let table = state.tables.get(&req).ok_or(mimo26f_kernels::Fp8Error::InvalidArgument(
            "the row's request has no attached block table",
        ))?;
        table
            .get(logical as usize)
            .copied()
            .ok_or(mimo26f_kernels::Fp8Error::InvalidArgument(
                "the row's logical block is outside the attached table",
            ))
    }

    fn record(
        &self,
        kind: &'static str,
        req: u32,
        layer: u32,
        pos: u32,
        read: bool,
    ) -> Fp8Result<()> {
        let physical = self.physical(req, pos)?;
        self.state.borrow_mut().rows.push(RecordedRow {
            kind,
            req,
            layer,
            pos,
            physical,
            read,
        });
        Ok(())
    }
}

impl ArenaDevice for RecordingRankKv {
    fn attach_request_at(&mut self, row: u32, table: &[u32]) -> Fp8Result<()> {
        self.state.borrow_mut().tables.insert(row, table.to_vec());
        Ok(())
    }

    fn write_kv_row(&mut self, req: u32, layer: u32, pos: u32, _valid_len: u32) -> Fp8Result<()> {
        self.record("kv", req, layer, pos, false)
    }

    fn read_kv_row(&mut self, req: u32, layer: u32, pos: u32) -> Fp8Result<()> {
        self.record("kv", req, layer, pos, true)
    }

    fn write_indexer_row(&mut self, req: u32, full_index: u32, pos: u32) -> Fp8Result<()> {
        self.record("indexer", req, full_index, pos, false)
    }

    fn read_indexer_row(&mut self, req: u32, full_index: u32, pos: u32) -> Fp8Result<()> {
        self.record("indexer", req, full_index, pos, true)
    }
}

/// The forward over the pinned fixture: declarations-only device, pinned host
/// arenas, no compute. It is the same construction the B2/B3 scope gates use.
fn scope_device() -> EagerForwardDevice {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (_dir, model) = loaded(&format!("mimo26f-p5d5-rank-kv-{seq}"), Variant::Ok);
    let plan = ResidencyPlan::build(model.plan()).expect("plan");
    let shapes = ShapeIndex::from_load_plan(model.plan()).expect("shape index");
    let mut cfg = ForwardDeviceConfig::for_plan(&plan);
    cfg.async_copy = false;
    cfg.compute =
        ComputeMode::transfer_only("sandbox: per-rank KV row routing probe").expect("reason");
    let resident = WeightArena::attach(
        DeviceBuf::alloc_pinned(plan.resident_arena_bytes as usize).expect("pinned resident"),
    );
    let streamed = WeightArena::attach(
        DeviceBuf::alloc_pinned(cfg.streamed_arena_need(&plan) as usize).expect("pinned streamed"),
    );
    EagerForwardDevice::attach(plan, shapes, cfg, resident, streamed).expect("attach pinned arenas")
}

fn arena_for(rank: u8, dev: RecordingRankKv) -> RankArena<RecordingRankKv> {
    let geom = kv_cfg()
        .geometry(B_MAX, JOINT_STRIDE)
        .expect("the joint-condition stride");
    RankArena::new(rank, geom, dev).expect("a per-rank arena")
}

/// The FNV-1a 64 of a rendered line: the digest the byte-identity gate pins.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// (a) An owned request's KV and indexer-K rows are written and read in **its**
/// rank's arena, at that rank's global block ids. A foreign request is the frozen
/// `gate_read` refusal by name and records no row: the row route has no
/// "neighbour" fallback, so the arena cannot silently serve another rank's data.
#[test]
fn p5d5_owned_request_rows_stay_in_its_rank_arena() {
    let mut own = ReqOwnership::new(CARDS).expect("a non-zero card count");
    // `owner_rank(req) = seq % cards`, so request 1 belongs to rank 1.
    own.admit(1, 1).expect("rank 1's request");
    own.admit(2, 2).expect("rank 2's request");

    let dev = RecordingRankKv::new(BLOCK_TOKENS);
    let mut arena = arena_for(1, dev.clone());
    arena.alloc(1, BLOCKS_PER_REQ, &own).expect("rank 1 places its request");
    let (kv, indexer) = arena
        .write_request_rows(1, &own, 3, LAYERS, &FULL_LAYERS)
        .expect("rank 1's rows are served");
    // 3 positions x 4 layers, and 3 positions x 2 full layers: the B7 products.
    assert_eq!((kv, indexer), (3 * u64::from(LAYERS), 3 * FULL_LAYERS.len() as u64));
    assert!(arena.kv_wired(), "rows were served, so the arena is the wired one");
    assert_eq!(arena.kv_rows_written(), kv);
    assert_eq!(arena.indexer_k_rows_written(), indexer);

    let rows = dev.rows();
    assert_eq!(rows.len() as u64, kv + indexer, "one recorded row per served row");
    assert!(
        rows.iter().all(|row| row.req == 1),
        "every served row is addressed by rank 1's own global request id: {rows:?}"
    );
    assert!(
        rows.iter()
            .all(|row| (rank_base(1, B_MAX)..rank_base(1, B_MAX) + B_MAX).contains(&row.physical)),
        "every served row resolves to a block of rank 1's window: {rows:?}"
    );
    // The reads go through the same arena: one MLA row and one indexer-K row back.
    let (kv_reads, indexer_reads) = arena
        .read_request_rows(1, &own, 3, LAYERS, &FULL_LAYERS)
        .expect("rank 1 reads its own rows back");
    assert_eq!((kv_reads, indexer_reads), (1, 1));
    let rows = dev.rows();
    assert_eq!(rows.iter().filter(|row| row.read).count(), 2);
    assert!(rows.iter().filter(|row| row.read).all(|row| row.req == 1));

    // The foreign request: the frozen refusal, by name, and no new row.
    let before = dev.rows().len();
    let err = arena
        .write_request_rows(2, &own, 3, LAYERS, &FULL_LAYERS)
        .expect_err("rank 2's request is foreign to rank 1");
    assert!(
        err.to_string().contains("KV belongs to rank 2, not rank 1"),
        "the refusal is the frozen CrossRank text: {err}"
    );
    let err = arena
        .read_request_rows(2, &own, 3, LAYERS, &FULL_LAYERS)
        .expect_err("a foreign row read is refused too");
    assert!(err.to_string().contains("KV belongs to rank 2, not rank 1"), "{err}");
    assert_eq!(
        dev.rows().len(),
        before,
        "a refused request records no device row: the gate precedes the row entries"
    );
    assert_eq!(arena.row_refusals(), 2, "both refusals are on the row route's own counter");
    assert!(
        arena.row_witness_line(CARDS).contains("witness=per-rank judge=fit"),
        "the arena's own line says it is the wired one: {}",
        arena.row_witness_line(CARDS)
    );
}

/// (b) Two ranks with disjoint requests produce **disjoint** row sets, and the
/// union's row count is the B7 ledger's own totals for those two ranks. The ledger
/// is built first (the pre-allocation gate), so the identity is recomputed from
/// the ledger's rows rather than asserted from the arena's.
#[test]
fn p5d5_two_ranks_row_sets_are_disjoint_and_match_the_ledger() {
    let plan = RankPlan::contiguous(2).expect("two cards");
    let mut own = ReqOwnership::new(2).expect("two-card ownership");
    own.admit(0, 0).expect("request 0");
    own.admit(1, 1).expect("request 1");
    // The footprint the attention step is told: request 0 has 5 positions, request
    // 1 has 3 -- deliberately different, so a rank's row count cannot be inferred
    // from the other's.
    let requests = vec![RequestKv::new(0, 5), RequestKv::new(1, 3)];
    let ledger = PerRankKvLedger::build(
        &plan,
        &own,
        &kv_cfg(),
        &requests,
        RankTierBudget::per_card(),
        SpillPolicy::Refuse,
    )
    .expect("the two ranks fit the per-card budget");

    let mut all_rows: BTreeSet<(&'static str, u32, u32, u32)> = BTreeSet::new();
    let mut total_rows = 0u64;
    for rank in 0..2u8 {
        let mut fwd = scope_device();
        fwd.install_ownership(own.clone(), rank).expect("rank in range");
        let dev = RecordingRankKv::new(BLOCK_TOKENS);
        let mut arena = arena_for(rank, dev.clone());
        let run: RankAttentionRun = fwd
            .run_owned_attention_rows(
                &mut arena,
                BLOCKS_PER_REQ,
                &requests,
                LAYERS,
                &FULL_LAYERS,
            )
            .expect("the wired attention step runs");
        assert_eq!(run.attended(), &[u32::from(rank)], "rank {rank} attends its own request");
        assert!(run.rank_kv_wired(), "the step drove the rank arena's rows: {run:?}");

        let row = ledger.row(rank).expect("the ledger has every bound rank");
        assert_eq!(
            run.kv_rows(),
            row.kv_rows(),
            "rank {rank}'s arena wrote the rows its B7 ledger accounts"
        );
        assert_eq!(run.indexer_k_rows(), row.indexer_k_rows(), "rank {rank} indexer-K");
        assert_eq!(arena.kv_rows_written(), row.kv_rows());
        assert_eq!(arena.indexer_k_rows_written(), row.indexer_k_rows());

        // The disjointness: no rank may address a row (request, layer, pos) that
        // another rank addressed, and every physical block is in its own window.
        for recorded in dev.rows() {
            assert!(
                (rank_base(rank, B_MAX)..rank_base(rank, B_MAX) + B_MAX)
                    .contains(&recorded.physical),
                "rank {rank}'s row is outside its block window: {recorded:?}"
            );
            if !recorded.read {
                assert!(
                    all_rows.insert((
                        recorded.kind,
                        recorded.req,
                        recorded.layer,
                        recorded.pos
                    )),
                    "the two ranks' row sets are disjoint: {recorded:?}"
                );
            }
        }
        total_rows += run.kv_rows() + run.indexer_k_rows();
    }
    let ledger_rows: u64 = (0..2u8)
        .map(|rank| {
            let row = ledger.row(rank).expect("bound rank");
            row.kv_rows() + row.indexer_k_rows()
        })
        .sum();
    assert_eq!(
        total_rows, ledger_rows,
        "the union of the two ranks' rows is exactly the B7 ledger's two rows"
    );
    assert_eq!(all_rows.len() as u64, ledger_rows, "no row is written twice");
}

/// (e) A body built for rank `r` reports rank `r`, and a forward bound to another
/// rank is refused **by name**.
///
/// This is the regression gate for the eight-card lane's `rank-body` refusal: the
/// producer opened one `EagerForwardDevice` per rank process but left it at the
/// one-card default (`my_rank = 0`), so rank 7's body was refused with
/// `rank 7 execution body was handed a forward bound to rank 0`. The binding is
/// installed at open time from the same `ReqOwnership` table now, and the two
/// negatives pin that the refusal still exists for an unbound or foreign forward:
/// the fix makes the foreign case unreachable, it does not make it acceptable.
#[test]
fn p5d5_rank_body_binds_its_own_rank() {
    let mut own = ReqOwnership::new(CARDS).expect("four-card ownership");
    for req in 0..u32::from(CARDS) {
        // `owner_rank(req) = seq % cards`, so request `req` belongs to rank `req`.
        own.admit(req, u64::from(req)).expect("in-order admission");
    }

    // Constructive: one body per bound rank, each over its own binding, its own
    // geometry and its own arena. Every body reports its own rank.
    for rank in 0..CARDS {
        let geometry = RankGeometry::derive(rank, CARDS, B_MAX, BLOCKS_PER_REQ, GLOBAL_REQ_BOUND)
            .expect("a per-rank geometry");
        let local = geometry.local_geometry(&kv_cfg()).expect("the pool half");
        let mut fwd = scope_device();
        fwd.install_ownership(own.clone(), rank).expect("rank in range");
        let arena = RankArena::new(rank, local, RecordingRankKv::new(BLOCK_TOKENS))
            .expect("a per-rank arena");
        let body = RankExecutionBody::new(
            RankBinding::new(rank, CARDS).expect("binding"),
            geometry,
            fwd,
            arena,
        )
        .expect("a coherent body");
        assert_eq!(body.rank(), rank, "the body reports its own rank");
        assert_eq!(
            body.forward().my_rank(),
            rank,
            "the forward is bound to the body's own rank"
        );
        assert_eq!(body.cards(), CARDS);
        assert_eq!(
            body.forward().cards(),
            CARDS,
            "the forward's ownership table is the arm's"
        );
        println!(
            "rank-body rank={} binding={} cards={}",
            body.rank(),
            body.forward().my_rank(),
            body.cards()
        );
    }

    // Negative 1 -- the observed defect: the one-card default forward (my_rank 0,
    // cards 1) handed to a rank-1 body. The refusal names both ranks.
    let geometry = RankGeometry::derive(1, CARDS, B_MAX, BLOCKS_PER_REQ, GLOBAL_REQ_BOUND)
        .expect("rank 1 geometry");
    let local = geometry.local_geometry(&kv_cfg()).expect("the pool half");
    let unbound = scope_device();
    assert_eq!(
        (unbound.my_rank(), unbound.cards()),
        (0, 1),
        "a forward opened without a binding keeps the one-card default"
    );
    let err = RankExecutionBody::new(
        RankBinding::new(1, CARDS).expect("binding"),
        geometry,
        unbound,
        RankArena::new(1, local, RecordingRankKv::new(BLOCK_TOKENS)).expect("rank 1 arena"),
    )
    .expect_err("rank 1's body cannot accept the one-card default forward");
    assert_eq!(
        err.to_string(),
        "mimo26f-dp-attn: rank 1 execution body was handed a forward bound to rank 0"
    );
    println!("refused-by-name: {err}");

    // Negative 2 -- a forward bound to another rank of the same table.
    let geometry = RankGeometry::derive(1, CARDS, B_MAX, BLOCKS_PER_REQ, GLOBAL_REQ_BOUND)
        .expect("rank 1 geometry");
    let local = geometry.local_geometry(&kv_cfg()).expect("the pool half");
    let mut foreign = scope_device();
    foreign.install_ownership(own.clone(), 2).expect("rank 2 in range");
    let err = RankExecutionBody::new(
        RankBinding::new(1, CARDS).expect("binding"),
        geometry,
        foreign,
        RankArena::new(1, local, RecordingRankKv::new(BLOCK_TOKENS)).expect("rank 1 arena"),
    )
    .expect_err("rank 1's body cannot accept rank 2's forward");
    assert_eq!(
        err.to_string(),
        "mimo26f-dp-attn: rank 1 execution body was handed a forward bound to rank 2"
    );
    println!("refused-by-name: {err}");
}

/// (f) Four rank bodies' owner sets and row sets are disjoint, and the union of
/// their rows is the B7 ledger's rows.
///
/// Extends (b) from two raw forwards to a full `RankExecutionBody` per rank, so
/// the binding the body's forward carries is the rank the attention step and its
/// per-rank ledger row are keyed to. The footprints differ per rank on purpose,
/// so a rank's row count cannot be inferred from another's, and the union is
/// recomputed from the ledger rather than asserted.
#[test]
fn p5d5_four_rank_rows_and_owner_sets_are_disjoint_and_match_the_ledger() {
    let footprints: [u64; 4] = [5, 3, 2, 4];
    let plan = RankPlan::contiguous(CARDS).expect("four cards");
    let mut own = ReqOwnership::new(CARDS).expect("four-card ownership");
    for req in 0..u32::from(CARDS) {
        own.admit(req, u64::from(req)).expect("in-order admission");
    }
    let requests: Vec<RequestKv> = (0..u32::from(CARDS))
        .map(|req| RequestKv::new(req, footprints[req as usize]))
        .collect();
    let ledger = PerRankKvLedger::build(
        &plan,
        &own,
        &kv_cfg(),
        &requests,
        RankTierBudget::per_card(),
        SpillPolicy::Refuse,
    )
    .expect("the four ranks fit the per-card budget");

    let mut attended_by: BTreeMap<u32, u8> = BTreeMap::new();
    let mut written: BTreeSet<(&'static str, u32, u32, u32)> = BTreeSet::new();
    let mut union_rows = 0u64;
    for rank in 0..CARDS {
        let geometry = RankGeometry::derive(rank, CARDS, B_MAX, BLOCKS_PER_REQ, GLOBAL_REQ_BOUND)
            .expect("a per-rank geometry");
        let local = geometry.local_geometry(&kv_cfg()).expect("the pool half");
        let mut fwd = scope_device();
        fwd.install_ownership(own.clone(), rank).expect("rank in range");
        let dev = RecordingRankKv::new(BLOCK_TOKENS);
        let arena = RankArena::new(rank, local, dev.clone()).expect("a per-rank arena");
        let mut body = RankExecutionBody::new(
            RankBinding::new(rank, CARDS).expect("binding"),
            geometry,
            fwd,
            arena,
        )
        .expect("a coherent body");
        // B7: this body's own ledger row, installed before the step runs.
        body.install_kv_ledger(ledger.clone())
            .expect("the body's own ledger row");
        let run = body
            .run_attention_with_rank_rows(BLOCKS_PER_REQ, &requests, LAYERS, &FULL_LAYERS)
            .expect("the wired attention step runs");
        assert_eq!(run.rank(), rank, "the run is keyed to the body's rank");
        assert_eq!(run.cards(), CARDS);
        assert_eq!(
            run.attended(),
            &[u32::from(rank)],
            "rank {rank} attends exactly its own request"
        );
        assert_eq!(run.refused().len(), CARDS as usize - 1);
        for &req in run.attended() {
            assert!(
                attended_by.insert(req, rank).is_none(),
                "request {req} was attended by more than one rank: {attended_by:?}"
            );
        }

        let row = body.kv_ledger_rows().expect("the body's B7 row").clone();
        assert_eq!(row.tokens(), footprints[rank as usize]);
        assert_eq!(run.kv_rows(), row.kv_rows(), "rank {rank} KV rows");
        assert_eq!(run.indexer_k_rows(), row.indexer_k_rows(), "rank {rank} indexer-K rows");
        assert_eq!(body.arena().kv_rows_written(), row.kv_rows());
        let line = body.attention_line();
        assert!(
            line.contains("scope=owned") && line.contains("kv=per-rank"),
            "a rank with a binding and served rows derives owned/per-rank: {line}"
        );
        assert!(line.contains(&format!(" rank={rank} ")), "{line}");
        assert!(
            body.kv_ledger_line()
                .expect("the body's ledger line")
                .contains(&format!(" rank={rank} ")),
            "the ledger line is keyed to the body's rank"
        );

        // The row sets: every physical block is in this rank's own window, and no
        // row this rank wrote is one another rank wrote.
        for recorded in dev.rows() {
            assert!(
                (rank_base(rank, B_MAX)..rank_base(rank, B_MAX) + B_MAX)
                    .contains(&recorded.physical),
                "rank {rank}'s row is outside its block window: {recorded:?}"
            );
            if !recorded.read {
                assert!(
                    written.insert((
                        recorded.kind,
                        recorded.req,
                        recorded.layer,
                        recorded.pos
                    )),
                    "the four ranks' row sets are disjoint: {recorded:?}"
                );
            }
        }
        union_rows += run.kv_rows() + run.indexer_k_rows();
    }

    // The owner sets partition the admitted requests.
    assert_eq!(attended_by.len(), CARDS as usize);
    assert_eq!(
        attended_by.keys().copied().collect::<Vec<_>>(),
        (0..u32::from(CARDS)).collect::<Vec<_>>(),
        "every admitted request is attended by exactly one rank"
    );
    // The union of the served rows is the B7 ledger's rows, row for row.
    let ledger_rows: u64 = (0..CARDS)
        .map(|rank| {
            let row = ledger.row(rank).expect("bound rank");
            row.kv_rows() + row.indexer_k_rows()
        })
        .sum();
    assert_eq!(
        union_rows, ledger_rows,
        "the union of the four ranks' rows is exactly the B7 ledger's four rows"
    );
    assert_eq!(written.len() as u64, ledger_rows, "no row is written twice");
    assert_eq!(
        ledger.total_tokens(),
        footprints.iter().sum::<u64>(),
        "the ledger's tokens are the four ranks' ownership rows"
    );
}

/// (c) A rank whose arena is too small refuses **before** anything is allocated:
/// `PerRankKvLedger::build` is the arm's pre-allocation gate, and the refusal names
/// the budget. The same requests fit the per-card budget, so the red is the budget
/// and not the footprint.
#[test]
fn p5d5_under_budget_rank_refuses_before_allocation() {
    let plan = RankPlan::contiguous(2).expect("two cards");
    let mut own = ReqOwnership::new(2).expect("two-card ownership");
    own.admit(0, 0).expect("request 0");
    own.admit(1, 1).expect("request 1");
    let requests = vec![RequestKv::new(0, 5), RequestKv::new(1, 3)];

    // 1 KiB per card: far below one rank's 5 x (4 x 656 + 2 x 132) bytes.
    let tiny = RankTierBudget::new(1024, 0).expect("a non-zero device budget");
    let err = PerRankKvLedger::build(&plan, &own, &kv_cfg(), &requests, tiny, SpillPolicy::Refuse)
        .expect_err("a rank over its tier budget is refused");
    assert!(
        err.to_string().contains("exceeds the device tier budget"),
        "the refusal names the budget: {err}"
    );
    // And with the judged budget the same arm builds, so the red above is the
    // budget rather than a request the ledger cannot account.
    let ledger = PerRankKvLedger::build(
        &plan,
        &own,
        &kv_cfg(),
        &requests,
        RankTierBudget::per_card(),
        SpillPolicy::Refuse,
    )
    .expect("the same arm fits the per-card budget");
    assert!(ledger.row(0).expect("rank 0").kv_rows() > 0);
}

/// (d) The single-card / no-binding path is byte-identical: the canonical
/// attention line and a plan-only arena's placement line are pinned by digest, and
/// the placement-only attention step still writes **no** rank rows (so the scope
/// stays `replicated`). This is the gate that keeps the e2e/p5b lanes and the
/// `MIMO26F-E5_OK` / `MIMO26F-E5_TOLERANCE` anchors out of this change's blast radius.
#[test]
fn p5d5_single_card_lines_are_pinned_and_unchanged() {
    let mut fwd = scope_device();
    // No binding: the default one-card ownership table, no placement installed.
    let line = fwd.attention_line();
    // The single-card line with the wiring's new (zero) row witness: the added
    // field is the sixth witness, and on a path that serves no rank rows it is 0,
    // so the derived scope and the `kv=` field are unchanged.
    const PINNED: &str = "mimo26f-p5b-attention detail=scope=replicated gate=none cards=1 \
rank=0 gated_steps=0 foreign=0 arena_installed=no placement_refusals=0 kv_rows=0 \
kv=single-process peer=none";
    assert_eq!(line, PINNED, "the no-binding attention line is unchanged");
    assert_eq!(
        format!("{:016x}", fnv1a64(line.as_bytes())),
        format!("{:016x}", fnv1a64(PINNED.as_bytes())),
        "the line's digest is the pinned one"
    );

    // A plan-only arena (B1 placement double) placed a request but served no rows:
    // the placement line must still say plan-only, and the scope must stay
    // `replicated` even with a live placement.
    let mut own = ReqOwnership::new(CARDS).expect("cards");
    own.admit(1, 1).expect("rank 1's request");
    own.admit(2, 2).expect("rank 2's request");
    fwd.install_ownership(own.clone(), 1).expect("rank 1");
    let dev = RecordingRankKv::new(BLOCK_TOKENS);
    let mut arena = arena_for(1, dev.clone());
    let run = fwd
        .run_owned_attention(&mut arena, BLOCKS_PER_REQ)
        .expect("the placement-only step still runs");
    assert_eq!(run.kv_rows(), 0);
    assert_eq!(run.indexer_k_rows(), 0);
    assert!(!run.rank_kv_wired());
    assert!(!arena.kv_wired(), "no row was served, so the arena is a plan");
    assert_eq!(dev.rows().len(), 0, "the placement-only form serves no row");
    fwd.install_placement(&arena).expect("placement witnesses");
    let line = fwd.attention_line();
    assert!(line.contains("scope=replicated"), "{line}");
    assert!(line.contains("kv_rows=0"), "{line}");
    assert!(line.contains("kv=single-process"), "{line}");
    assert_eq!(
        fwd.attention_scope_witness().missing_witness(),
        "rank_arena.kv_rows>0",
        "a plan-only arena is missing the row witness, not the plan"
    );
    assert!(
        arena
            .row_witness_line(CARDS)
            .contains("witness=plan-only judge=none"),
        "a plan-only arena says so: {}",
        arena.row_witness_line(CARDS)
    );
}

// ===========================================================================
// The indexer-K row address: the layer id is not the full-layer position
// ===========================================================================

/// The official checkpoint's `indexer_types` schedule: `full` = `{0,1,2}` union
/// `{i >= 6, (i - 6) % 4 == 0}`, 21 full layers out of the 78 trunk layers. The
/// indexer-K cache is addressed by the layer's **position** in this set
/// (`0..21`), never by the layer id: the ids reach 74, while the arena's block
/// carries exactly 21 indexer-K rows per token.
fn official_full_layers() -> Vec<u16> {
    let mut layers = vec![0u16, 1, 2];
    let mut layer = 6u16;
    while u32::from(layer) < TRUNK_LAYERS {
        layers.push(layer);
        layer += 4;
    }
    layers
}

const TRUNK_LAYERS: u32 = 78;
const INDEXER_POSITIONS: u32 = 21;
const FULL_INDEX_ROW_BYTES: u64 = 132;

/// A `KvDevice`-shaped double for the **indexer geometry guard**: it reproduces
/// the two named checks the real device runs before its kernel (`kv: full layer
/// index out of range` for `full_index >= geom.full_layers`, `kv: layer out of
/// range` for `layer >= geom.layers`), so a caller that addresses an indexer row
/// with a **layer id** is refused here exactly as the real `KvDevice` refuses it
/// on a lease. The bytes are never allocated: the row is recorded by its
/// `(request, index, position)` address and resolved through the arena's table.
#[derive(Clone)]
struct StrictRankKv {
    block_tokens: u32,
    layers: u32,
    indexer_positions: u32,
    state: std::rc::Rc<RefCell<RecorderState>>,
}

impl StrictRankKv {
    fn new(block_tokens: u32, layers: u32, indexer_positions: u32) -> Self {
        Self {
            block_tokens,
            layers,
            indexer_positions,
            state: std::rc::Rc::new(RefCell::new(RecorderState::default())),
        }
    }

    fn rows(&self) -> Vec<RecordedRow> {
        self.state.borrow().rows.clone()
    }

    fn physical(&self, req: u32, pos: u32) -> Fp8Result<u32> {
        let logical = pos / self.block_tokens;
        let state = self.state.borrow();
        let table = state.tables.get(&req).ok_or(mimo26f_kernels::Fp8Error::InvalidArgument(
            "the row's request has no attached block table",
        ))?;
        table
            .get(logical as usize)
            .copied()
            .ok_or(mimo26f_kernels::Fp8Error::InvalidArgument(
                "the row's logical block is outside the attached table",
            ))
    }

    fn record(
        &self,
        kind: &'static str,
        req: u32,
        index: u32,
        pos: u32,
        read: bool,
    ) -> Fp8Result<()> {
        let physical = self.physical(req, pos)?;
        self.state.borrow_mut().rows.push(RecordedRow {
            kind,
            req,
            layer: index,
            pos,
            physical,
            read,
        });
        Ok(())
    }
}

impl ArenaDevice for StrictRankKv {
    fn attach_request_at(&mut self, row: u32, table: &[u32]) -> Fp8Result<()> {
        self.state.borrow_mut().tables.insert(row, table.to_vec());
        Ok(())
    }

    fn write_kv_row(&mut self, req: u32, layer: u32, pos: u32, _valid_len: u32) -> Fp8Result<()> {
        if layer >= self.layers {
            return Err(mimo26f_kernels::Fp8Error::InvalidArgument("kv: layer out of range"));
        }
        self.record("kv", req, layer, pos, false)
    }

    fn read_kv_row(&mut self, req: u32, layer: u32, pos: u32) -> Fp8Result<()> {
        if layer >= self.layers {
            return Err(mimo26f_kernels::Fp8Error::InvalidArgument("kv: layer out of range"));
        }
        self.record("kv", req, layer, pos, true)
    }

    fn write_indexer_row(&mut self, req: u32, full_index: u32, pos: u32) -> Fp8Result<()> {
        if full_index >= self.indexer_positions {
            return Err(mimo26f_kernels::Fp8Error::InvalidArgument(
                "kv: full layer index out of range",
            ));
        }
        self.record("indexer_k", req, full_index, pos, false)
    }

    fn read_indexer_row(&mut self, req: u32, full_index: u32, pos: u32) -> Fp8Result<()> {
        if full_index >= self.indexer_positions {
            return Err(mimo26f_kernels::Fp8Error::InvalidArgument(
                "kv: full layer index out of range",
            ));
        }
        self.record("indexer_k", req, full_index, pos, true)
    }
}

fn official_cfg() -> KvConfig {
    KvConfig {
        layers: TRUNK_LAYERS,
        full_layers: official_full_layers(),
        block_tokens: BLOCK_TOKENS,
        max_tokens: MAX_TOKENS,
        dtype: KvDtype::Fp8E4M3,
    }
}

/// (g) The per-rank arena serves the official geometry: `positions x 78` MLA rows
/// and `positions x 21` indexer-K rows for its own request. The indexer rows are
/// addressed by the layer's **position in the full-layer set** (`0..21`), not by
/// its layer id (which reaches 74); a row addressed by id is refused by the
/// device's own geometry guard, so this gate is red on the pre-fix route.
///
/// Constructive negative: a foreign request is the frozen named refusal and
/// records no row.
#[test]
fn p5d5_rank_arena_serves_official_indexer_positions() {
    let full = official_full_layers();
    assert_eq!(full.len() as u32, INDEXER_POSITIONS);
    assert_eq!(full.last().copied(), Some(74), "the layer ids are not the indices");
    let cfg = official_cfg();
    let geom = cfg.geometry(B_MAX, JOINT_STRIDE).expect("the official geometry");
    assert_eq!(geom.layers, TRUNK_LAYERS);
    assert_eq!(geom.full_layers, INDEXER_POSITIONS);
    assert_eq!(geom.row_bytes, FULL_INDEX_ROW_BYTES as u32);

    let dev = StrictRankKv::new(BLOCK_TOKENS, geom.layers, geom.full_layers);
    let mut own = ReqOwnership::new(CARDS).expect("a non-zero card count");
    own.admit(0, 0).expect("rank 0's request");
    own.admit(1, 1).expect("rank 1's request");
    let mut arena = RankArena::new(0, geom, dev.clone()).expect("rank 0's arena");
    let globals = arena.alloc(0, BLOCKS_PER_REQ, &own).expect("rank 0 places request 0");
    assert_eq!(globals, vec![0, 1], "rank 0's own window");

    let positions = 3u32;
    let (kv, indexer) = arena
        .write_request_rows(0, &own, positions, TRUNK_LAYERS, &full)
        .expect("the official row shape is served");
    assert_eq!(kv, u64::from(positions) * u64::from(TRUNK_LAYERS));
    assert_eq!(indexer, u64::from(positions) * u64::from(INDEXER_POSITIONS));

    let rows = dev.rows();
    assert_eq!(rows.len() as u64, kv + indexer);
    for pos in 0..positions {
        let indices: Vec<u32> = rows
            .iter()
            .filter(|row| row.kind == "indexer_k" && row.pos == pos && !row.read)
            .map(|row| row.layer)
            .collect();
        let want: Vec<u32> = (0..INDEXER_POSITIONS).collect();
        assert_eq!(
            indices, want,
            "position {pos} must address the 21 full-layer positions, not the layer ids"
        );
    }

    let (kv_reads, indexer_reads) = arena
        .read_request_rows(0, &own, positions, TRUNK_LAYERS, &full)
        .expect("the last rows read back");
    assert_eq!((kv_reads, indexer_reads), (1, 1));
    let rows = dev.rows();
    let indexer_read = rows
        .iter()
        .find(|row| row.kind == "indexer_k" && row.read)
        .expect("the indexer read is recorded");
    assert_eq!(
        (indexer_read.layer, indexer_read.pos),
        (INDEXER_POSITIONS - 1, positions - 1),
        "the read addresses the last full-layer position, not layer 74"
    );

    // A foreign request is refused by name before any row is addressed.
    let before = dev.rows().len();
    let err = arena
        .write_request_rows(1, &own, positions, TRUNK_LAYERS, &full)
        .expect_err("rank 1's request is foreign to rank 0");
    assert!(
        err.to_string().contains("KV belongs to rank 1, not rank 0"),
        "the frozen named refusal: {err}"
    );
    assert_eq!(dev.rows().len(), before, "a refused request writes no row");

    // A device that cannot serve the whole set still yields a one-line, fully
    // named refusal: kind, request, layer id, full-layer position, the arena's
    // capacity and the device's own reason. This is the line a lease reads from
    // `raw.log`, so it must not be split across lines or lose an address field.
    let short_dev = StrictRankKv::new(BLOCK_TOKENS, geom.layers, 3);
    let mut short_arena = RankArena::new(0, geom, short_dev).expect("a short device arena");
    short_arena.alloc(0, BLOCKS_PER_REQ, &own).expect("place request 0");
    let err = short_arena
        .write_request_rows(0, &own, 1, TRUNK_LAYERS, &full)
        .expect_err("the device reserves three indexer rows");
    let message = err.to_string();
    assert!(message.contains("kind=indexer_k"), "{message}");
    assert!(message.contains("layer=6"), "the first refused layer id: {message}");
    assert!(message.contains("full_index=3"), "its position: {message}");
    assert!(
        message.contains(&format!("indexer_positions={}", geom.full_layers)),
        "the arena's capacity: {message}"
    );
    assert!(!message.contains('\n'), "the refusal is one line: {message:?}");
}

/// (h) An arena whose block reserves fewer indexer-K positions than the request's
/// full-layer set refuses **before any write**: the named refusal carries the
/// request, both arithmetic sides (needed vs reserved rows and bytes), and the
/// device sees no call at all. A partial write here would leave the arena half
/// served while the B7 ledger accounts the whole request, so the refusal is the
/// only honest outcome.
#[test]
fn p5d5_insufficient_indexer_space_refuses_before_any_write() {
    // Two indexer-K positions per token; the route asks for three.
    let cfg = KvConfig {
        layers: 4,
        full_layers: vec![0, 2],
        block_tokens: BLOCK_TOKENS,
        max_tokens: MAX_TOKENS,
        dtype: KvDtype::Fp8E4M3,
    };
    let geom = cfg.geometry(B_MAX, JOINT_STRIDE).expect("the two-position geometry");
    assert_eq!(geom.full_layers, 2);
    let dev = StrictRankKv::new(BLOCK_TOKENS, geom.layers, geom.full_layers);
    let mut own = ReqOwnership::new(CARDS).expect("a non-zero card count");
    own.admit(0, 0).expect("rank 0's request");
    let mut arena = RankArena::new(0, geom, dev.clone()).expect("rank 0's arena");
    arena.alloc(0, BLOCKS_PER_REQ, &own).expect("rank 0 places request 0");

    let err = arena
        .write_request_rows(0, &own, 2, 4, &[0, 2, 3])
        .expect_err("three full layers do not fit two indexer positions");
    let message = err.to_string();
    assert!(message.contains("indexer-K"), "the kind is named: {message}");
    assert!(message.contains("global request 0"), "the request is named: {message}");
    assert!(message.contains("needs 3"), "the requested rows are named: {message}");
    assert!(message.contains("reserves 2"), "the reserved rows are named: {message}");
    assert!(
        message.contains("full layer 3 at full_index=2"),
        "the first out-of-region layer and its index are named: {message}"
    );
    assert!(
        message.contains(&format!("{}", 3 * FULL_INDEX_ROW_BYTES)),
        "the requested bytes are named: {message}"
    );
    assert!(
        message.contains(&format!("{}", 2 * FULL_INDEX_ROW_BYTES)),
        "the reserved bytes are named: {message}"
    );
    assert_eq!(
        dev.rows().len(),
        0,
        "the refusal precedes every device row entry: no partial write"
    );
    assert_eq!(arena.kv_rows_written(), 0, "no KV row was served");
    assert_eq!(arena.indexer_k_rows_written(), 0, "no indexer-K row was served");
    assert_eq!(arena.row_refusals(), 1, "the refusal is on the row route's counter");

    // The same shape at the capacity boundary is served: the refusal is the
    // geometry, not a blanket rejection of a three-row route.
    let (kv, indexer) = arena
        .write_request_rows(0, &own, 2, 4, &[0, 2])
        .expect("two full layers fit");
    assert_eq!((kv, indexer), (8, 4));
}

/// (i) The two row kinds are counted **separately** and each rank's counters are
/// the B7 ledger's own rows for that rank: `kv_rows = tokens x layers` and
/// `indexer_k_rows = tokens x full_layers`, with the official 78/21 geometry.
/// The reads are counted separately too. This is the per-rank identity the lane's
/// in-process cross-check consumes, exercised at the geometry that exposed the
/// layer-id/full-index defect.
#[test]
fn p5d5_rows_are_counted_separately_and_match_the_ledger_per_rank() {
    let full = official_full_layers();
    let cfg = official_cfg();
    let plan = RankPlan::contiguous(2).expect("two cards");
    let mut own = ReqOwnership::new(2).expect("two-card ownership");
    own.admit(0, 0).expect("request 0");
    own.admit(1, 1).expect("request 1");
    let requests = vec![RequestKv::new(0, 2), RequestKv::new(1, 3)];
    let ledger = PerRankKvLedger::build(
        &plan,
        &own,
        &cfg,
        &requests,
        RankTierBudget::per_card(),
        SpillPolicy::Refuse,
    )
    .expect("the two ranks fit the per-card budget");

    for rank in 0..2u8 {
        let mut fwd = scope_device();
        fwd.install_ownership(own.clone(), rank).expect("rank in range");
        let geom = cfg.geometry(B_MAX, JOINT_STRIDE).expect("the official geometry");
        let dev = StrictRankKv::new(BLOCK_TOKENS, geom.layers, geom.full_layers);
        let mut arena = RankArena::new(rank, geom, dev).expect("the per-rank arena");
        let run = fwd
            .run_owned_attention_rows(&mut arena, 1, &requests, TRUNK_LAYERS, &full)
            .expect("the official row route runs");

        let row = ledger.row(rank).expect("the ledger has every bound rank");
        assert_eq!(
            arena.kv_rows_written(),
            row.kv_rows(),
            "rank {rank}'s MLA rows are its B7 kv_rows"
        );
        assert_eq!(
            arena.indexer_k_rows_written(),
            row.indexer_k_rows(),
            "rank {rank}'s indexer-K rows are its B7 indexer_k_rows"
        );
        assert_eq!(
            arena.kv_rows_written() + arena.indexer_k_rows_written(),
            row.kv_rows() + row.indexer_k_rows(),
            "the two kinds are counted separately and sum to the ledger's total"
        );
        assert_eq!(arena.kv_rows_read(), 1, "one MLA read per rank");
        assert_eq!(arena.indexer_k_rows_read(), 1, "one indexer-K read per rank");
        assert_eq!(run.kv_rows(), row.kv_rows());
        assert_eq!(run.indexer_k_rows(), row.indexer_k_rows());
        assert!(arena.kv_wired());
        // The per-rank witness line a lease reads: both kinds by name, the reads,
        // and the bytes this rank's arena reserved for each kind.
        println!("{}", arena.row_witness_line(2));
    }
}
