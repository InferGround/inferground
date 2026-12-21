//! `BlockPool <-> KvDevice` bridge feasibility spike.
//!
//! This file is the executable form of the per-rank KV bridge feasibility spike.
//! It proves,
//! purely host-side (no GPU, no lease), that the already-landed mechanisms can
//! carry the spec's (A) global id space in the bridge, and it carries one
//! constructive negative per load-bearing claim:
//!
//! | claim | positive | constructive negative |
//! | -- | -- | -- |
//! | `BlockPool` is base-agnostic; `rank_base(rank)+local` partitions the block ids | `spike_global_block_ids_partition_by_rank` | rank 1 replaying rank 0's global block id is out of range and overlaps (red) |
//! | `KvTables::attach` is push-only; an explicit global row needs an additive entry | `spike_push_only_attach_cannot_express_a_sparse_global_row` | a busy explicit row is refused by name |
//! | `table_stride` is the request-row capacity and covers the global bound | `spike_table_stride_covers_the_global_request_bound` | a global row at the bound is refused by name; a stride below `blocks_per_request()` is refused by name |
//! | The gate key is the device row and survives a global id | `spike_gate_key_equals_the_global_device_row` | a foreign/unadmitted global id is refused before the device is touched |
//!
//! Everything here is arithmetic on `KvGeometry`, `KvTables`, `BlockPool` and
//! `ReqOwnership`; nothing allocates device memory.

use std::cell::RefCell;

use mimo26f_engine::dp_attn::{overlap, DpAttnError, KvDevice, OwnedKv, ReqOwnership};
use mimo26f_engine::kv::{KvConfig, KvDtype};
use mimo26f_engine::ownership::{BlockPool, BlockSet};
use mimo26f_engine::Result;
use mimo26f_kernels::kv_dev::KvTables;

const LAYERS: u32 = 4;
const FULL_LAYERS: [u16; 2] = [1, 3];
const BLOCK_TOKENS: u32 = 128;
/// `blocks_per_request() == ceil(512 / 128) == 4`.
const MAX_TOKENS: u32 = 512;
/// Per-rank physical block capacity upper bound (`B_max`); `rank_base(r) = r * B_max`.
const B_MAX: u32 = 8;
/// Local pool slots per rank (`KvGeometry::table_stride`).
const SLOT_SPAN: u32 = 8;
/// Global request admission bound: the device table needs one row per global id,
/// so `table_stride` must be at least this (and at least `blocks_per_request()`).
const GLOBAL_REQ_BOUND: u32 = 8;
const CARDS: u8 = 4;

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
/// zero-communication.
fn rank_base(rank: u8, b_max: u32) -> u32 {
    rank as u32 * b_max
}

fn global_block(rank: u8, local: u32, b_max: u32) -> u32 {
    rank_base(rank, b_max) + local
}

/// `BlockPool` keeps a local `[0, B_max)` id space, and the bridge's
/// `rank_base(rank) + local` turns per-rank local sets into a globally disjoint,
/// fully covering block-id set. The pool itself is not changed: `alloc` returns
/// `0..B_max` on every rank (a per-rank local restart), and `attach_owned`'s
/// uniqueness scan stays local.
#[test]
fn spike_global_block_ids_partition_by_rank() {
    let mut all_global: Vec<u32> = Vec::new();
    let mut per_rank: Vec<Vec<u32>> = Vec::new();

    for rank in 0..CARDS {
        let geom = kv_cfg()
            .geometry(B_MAX, SLOT_SPAN)
            .expect("a well formed per-rank pool geometry");
        let mut pool = BlockPool::new(&geom).expect("the pool accepts the geometry");
        // A fresh per-rank pool restarts its local ids at 0; that is the (A) setup.
        let local = pool.alloc(2).expect("two local blocks per rank");
        assert_eq!(local, vec![0, 1], "the pool id space is local, not global");
        let set = BlockSet {
            req_slot: rank as u32,
            epoch: 0,
            blocks: local.clone(),
        };
        pool.attach_owned(&set).expect("a local disjoint set is accepted");

        let globals: Vec<u32> = local
            .iter()
            .map(|&i| global_block(rank, i, B_MAX))
            .collect();
        // The G-P5D5-0 id-space invariant leg: every global block number lies in
        // `[rank_base(rank), rank_base(rank) + B_max)`.
        for &g in &globals {
            assert!(
                g >= rank_base(rank, B_MAX) && g < rank_base(rank, B_MAX) + B_MAX,
                "global block {g} is outside rank {rank}'s window"
            );
        }
        assert_eq!(overlap(&all_global, &globals), 0, "rank windows are disjoint");
        all_global.extend(globals.iter().copied());
        per_rank.push(globals);
    }

    // The union covers every request's blocks: `CARDS` ranks x 2 blocks, no dupes.
    all_global.sort_unstable();
    all_global.dedup();
    assert_eq!(all_global.len(), (CARDS as usize) * 2, "the union is complete");

    // Constructive negative: rank 1 replays rank 0's global block ids (the (B)
    // per-rank-restart mistake). The ids are out of rank 1's window and intersect
    // rank 0's set, so the invariant leg and `overlap` both go red -- rather than
    // "a correct implementation with overlap > 0".
    let replayed = per_rank[0].clone();
    assert!(
        replayed.iter().any(|&g| !(rank_base(1, B_MAX)..rank_base(1, B_MAX) + B_MAX).contains(&g)),
        "a replayed global block id must violate rank 1's window"
    );
    assert!(
        overlap(&per_rank[0], &replayed) > 0,
        "a replayed global block id must be judged as an overlap"
    );
}

/// `KvTables::attach` assigns the smallest empty row -- it cannot name a
/// sparse global row. `KvTables::attach_owned(slot, blocks)` already can, which
/// is exactly the additive `attach_request_at(row, table)` the spec's A-3 names.
/// No kernel change is involved: the row is a host-side table offset.
#[test]
fn spike_push_only_attach_cannot_express_a_sparse_global_row() {
    let mut tables = KvTables::new(B_MAX, SLOT_SPAN, BLOCK_TOKENS)
        .expect("a well formed table geometry");
    let blocks = vec![0u32, 1];

    // Push-only: the returned row is the allocation order, not the global id.
    let pushed = tables.attach(&blocks).expect("push-only attach succeeds");
    assert_eq!(pushed, 0, "attach cannot be told to use global row 5");

    // Explicit global row: `attach_owned` names it and leaves rows 1..4 sparse.
    let explicit = tables
        .attach_owned(5, &blocks)
        .expect("attach_owned names the global row");
    assert_eq!(explicit, 5);
    assert_eq!(tables.table(5), Some(&blocks[..]));
    assert_eq!(tables.attached(), 2, "rows 1..4 stay unattached (sparse)");
    assert!(
        tables.table(1).is_some_and(|t| t.is_empty()),
        "an unattached row reads as empty, never as another request's blocks"
    );
    // The sparse row resolves through the one logical -> physical rule.
    assert_eq!(tables.physical(5, BLOCK_TOKENS).expect("row 5 resolves"), 1);

    // Constructive negative: the explicit row is one-shot; a busy row is refused
    // by name (so a bridge cannot silently alias two requests onto one row).
    let err = tables
        .attach_owned(5, &blocks)
        .expect_err("row 5 is busy; the second attach must be refused");
    assert!(
        err.to_string().contains("not free"),
        "a busy explicit row must be a named refusal, got: {err}"
    );
}

/// The device row bound is `KvGeometry::table_stride`. It is the
/// same knob as the per-request block cap, and `geometry_reserving` already
/// enforces `table_stride >= blocks_per_request()`; the bridge's joint condition
/// is `table_stride >= max(blocks_per_request(), global_req_bound)`. A sparse
/// global row `R < table_stride` is already addressable: the device table is
/// `table_stride` rows and `table_bytes = table_stride^2 * 4`.
#[test]
fn spike_table_stride_covers_the_global_request_bound() {
    let geom = kv_cfg()
        .geometry(B_MAX, GLOBAL_REQ_BOUND)
        .expect("the joint condition is accepted");
    assert_eq!(geom.table_stride, GLOBAL_REQ_BOUND);

    // Row `GLOBAL_REQ_BOUND - 1` (the maximum global id) is addressable, and the
    // stride-sized allocation holds every row.
    let (off, len) = geom
        .table_row_window(GLOBAL_REQ_BOUND - 1)
        .expect("the maximum global row is in range");
    assert_eq!(off, (GLOBAL_REQ_BOUND - 1) as usize * len);
    assert_eq!(len, GLOBAL_REQ_BOUND as usize * 4);
    geom.check_table_allocation(geom.table_bytes() as usize)
        .expect("the stride-sized table holds every global row");
    assert_eq!(
        geom.table_bytes(),
        GLOBAL_REQ_BOUND as u64 * GLOBAL_REQ_BOUND as u64 * 4
    );

    // Negative 1: a global id at the bound is the named capacity refusal.
    let err = geom
        .table_row_window(GLOBAL_REQ_BOUND)
        .expect_err("a global row at table_stride is out of range");
    assert!(
        err.to_string().contains("request out of table range"),
        "the row bound must be a named refusal, got: {err}"
    );

    // Negative 2: the old one-row allocation cannot hold every row.
    let one_row = geom.table_stride as usize * 4;
    assert!(
        geom.check_table_allocation(one_row).is_err(),
        "a one-row allocation must be judged too small"
    );

    // Negative 3: the joint condition's other half. `table_stride` below
    // `blocks_per_request()` is refused by name before any arena exists.
    assert!(
        kv_cfg().geometry(B_MAX, 3).is_err(),
        "table_stride < blocks_per_request() must be refused"
    );
}

/// A device KV surface that records every request id it is actually asked to
/// read, so the test can prove the gate key is the device row -- and that a
/// refused read never reaches the device.
#[derive(Default)]
struct RecordingKv {
    read: RefCell<Vec<u32>>,
}

impl RecordingKv {
    fn reads(&self) -> Vec<u32> {
        self.read.borrow().clone()
    }
}

impl KvDevice for RecordingKv {
    fn read_mla(&self, req: u32, pos: u32) -> Result<Vec<u8>> {
        self.read.borrow_mut().push(req);
        Ok(vec![(req as u8).wrapping_add(pos as u8)])
    }

    fn read_indexer_k(&self, req: u32, layer: u16, pos: u32) -> Result<Vec<u8>> {
        self.read.borrow_mut().push(req);
        Ok(vec![(req as u8)
            .wrapping_add(layer as u8)
            .wrapping_add(pos as u8)])
    }

    fn read_mla_params(&self, req: u32, pos: u32) -> Result<Vec<u8>> {
        self.read.borrow_mut().push(req);
        Ok(vec![(req as u8).wrapping_add(pos as u8)])
    }
}

/// Q4: `OwnedKv::read_k` passes the *same* `req` to `gate_read` and to the
/// wrapped device read, so the gate key and the device row cannot drift. A
/// global request id (above the local slot span) is a legal key with no change to
/// the frozen `DpAttnError` surface: `CrossRank` / `NotAdmitted` already name the
/// two failures a global id space can produce.
#[test]
fn spike_gate_key_equals_the_global_device_row() {
    // Global request ids: rank 2's third request sits at a global base far above
    // the local slot range, so a local-id reinterpretation would be visible.
    let req_base: u32 = 100;
    let mine = req_base + 3;
    let foreign = req_base + 4;
    let mut own = ReqOwnership::new(CARDS).expect("a non-zero card count");
    own.admit(mine, 2).expect("the global id admits to rank 2");
    own.admit(foreign, 3).expect("the global id admits to rank 3");

    let dev = RecordingKv::default();
    let gate = OwnedKv::new(&dev, &own, 2).expect("rank 2 is in range");

    // The positive: the global id is the key and the device row, unchanged.
    gate.read_k(mine, 0).expect("the global id belongs to rank 2");
    assert_eq!(
        dev.reads(),
        vec![mine],
        "the gate key must be exactly the id the device was asked for"
    );

    // Negative: a foreign global id is refused by name and never reaches the
    // device, with no new error variant.
    let err = gate
        .read_k(foreign, 0)
        .expect_err("the foreign global id must be refused");
    assert_eq!(
        err,
        DpAttnError::CrossRank {
            req: foreign,
            owner: 3,
            mine: 2
        }
    );
    assert_eq!(
        dev.reads(),
        vec![mine],
        "a refused global id must not touch the device"
    );

    // Negative: an unadmitted global id is `NotAdmitted`, not silently "mine".
    let unadmitted = req_base + 9;
    assert_eq!(
        gate.read_k(unadmitted, 0).expect_err("unadmitted"),
        DpAttnError::NotAdmitted { req: unadmitted }
    );
    assert_eq!(dev.reads(), vec![mine]);
}

/// The frozen `DpAttnError` surface is 9 variants. The exhaustive `match` below
/// is the pin: adding or removing a variant makes this function fail to compile,
/// so the spike's "no frozen variant changes" claim is enforced, not asserted.
fn variant_name(e: &DpAttnError) -> &'static str {
    match e {
        DpAttnError::CrossRank { .. } => "CrossRank",
        DpAttnError::AlreadyOwned { .. } => "AlreadyOwned",
        DpAttnError::OutOfOrder { .. } => "OutOfOrder",
        DpAttnError::NotAdmitted { .. } => "NotAdmitted",
        DpAttnError::SharedCrossRank { .. } => "SharedCrossRank",
        DpAttnError::SharedCrossForward { .. } => "SharedCrossForward",
        DpAttnError::OwnerRange { .. } => "OwnerRange",
        DpAttnError::Empty { .. } => "Empty",
        DpAttnError::Chain(_) => "Chain",
    }
}

#[test]
fn spike_dp_attn_error_surface_is_frozen() {
    let all = [
        DpAttnError::CrossRank {
            req: 0,
            owner: 1,
            mine: 0,
        },
        DpAttnError::AlreadyOwned { req: 0, owner: 0 },
        DpAttnError::OutOfOrder {
            req: 0,
            seq: 0,
            last: 1,
        },
        DpAttnError::NotAdmitted { req: 0 },
        DpAttnError::SharedCrossRank {
            seq: 0,
            r0: 0,
            f0: 0,
            r1: 1,
            f1: 0,
        },
        DpAttnError::SharedCrossForward {
            seq: 0,
            f0: 0,
            f1: 1,
        },
        DpAttnError::OwnerRange {
            what: "cards",
            value: 0,
            cards: 0,
        },
        DpAttnError::Empty { what: "what" },
        DpAttnError::Chain("chain".to_string()),
    ];
    assert_eq!(all.len(), 9, "the frozen DpAttnError surface has 9 variants");
    let mut names: Vec<&str> = all.iter().map(variant_name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), 9, "every variant is distinct and named exactly once");
}
