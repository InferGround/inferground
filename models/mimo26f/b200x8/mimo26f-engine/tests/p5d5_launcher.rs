//! Sandbox gates: the rank binding, the per-rank device geometry, the
//! per-rank execution body and the one-card-one-process launcher.
//!
//! | gate | test |
//! | -- | -- |
//! | G-P5D5-5 rank binding is unique per execution body | `p5d5_rank_binding_is_unique_per_execution_body` |
//! | G-P5D5-0b/3 per-rank device geometry covers its own global ids | `p5d5_rank_geometry_covers_its_own_global_ids` |
//! | G-P5D5-5 one process per card, evidence echoed into the lane log | `p5d5_launcher_starts_one_process_per_card` |
//! | G-P5D5-6 structural leg: the new host paths are registered threaded | `p5d5_launcher_host_paths_are_registered_threaded` |
//! | G-P5D5-3/4 the body refuses another rank's arena/forward/request | `p5d5_rank_body_refuses_another_ranks_surfaces` |
//! | B7 wiring: the per-rank ledger is computed and installed before allocation | `p5d5_per_rank_kv_ledger_is_computed_before_allocation` |
//!
//! Every negative here is constructive: a duplicate body, a short body list, a
//! body that self-reports another rank, an under-sized device geometry, a local
//! pool geometry used as the device half, and a serial launcher entry appended to
//! a copy of the checked table. The launcher spawns real `/bin/sh` children, so
//! "one OS process per card" is observed rather than declared. Nothing here needs
//! a GPU.

use std::cell::RefCell;

use mimo26f_engine::dp_attn::{ReqOwnership, StampedTopkChain};
use mimo26f_engine::ep8_moe::{
    check_multi_card_host_parallelism, multi_card_host_paths, MultiCardHostPath,
    MULTI_CARD_HOST_RULE,
};
use mimo26f_engine::forward_device::{
    ComputeMode, EagerForwardDevice, ForwardDeviceConfig, ShapeIndex,
};
use mimo26f_engine::kv::{KvConfig, KvDtype};
use mimo26f_engine::kv_ledger::{
    check_witness_line, LedgerGeometry, RankTierBudget, RequestKv, SpillPolicy,
};
use mimo26f_engine::rank_arena::{ArenaDevice, RankArena, RankGeometry};
use mimo26f_engine::resident::{ResidencyPlan, WeightArena};
use mimo26f_engine::{
    arm_dp_attention_kv, assemble_rank_geometries, CardLauncher, RankBinding, RankExecutionBody,
    RankPlan, WorkerProgram,
};
use mimo26f_kernels::host::DeviceBuf;
use mimo26f_kernels::sparse::SparsePlan;
use mimo26f_kernels::Fp8Result;

mod common;

use common::{loaded, Variant};

/// `blocks_per_request() == ceil(512 / 128) == 4`.
const MAX_TOKENS: u32 = 512;
const BLOCK_TOKENS: u32 = 128;
/// Per-rank physical block capacity upper bound (`B_max`); `rank_base(r) = r * B_max`.
const B_MAX: u32 = 8;
/// Requests admitted for the rank gates; `owner_rank(req) = seq % cards`.
const CARDS: u8 = 4;
const REQUESTS: u32 = 8;
const BLOCKS_PER_REQ: u32 = 2;
/// The joint-condition stride for a bound of 8 requests:
/// `max(blocks_per_request()=4, max_global_req + 1 = 8) == 8`.
const GLOBAL_REQ_BOUND: u32 = 8;

fn kv_cfg() -> KvConfig {
    KvConfig {
        layers: 4,
        full_layers: vec![1, 3],
        block_tokens: BLOCK_TOKENS,
        max_tokens: MAX_TOKENS,
        dtype: KvDtype::Fp8E4M3,
    }
}

/// A recording `ArenaDevice`: the host double for the V-3 named-row attach.
#[derive(Default)]
struct RecordingArenaDevice {
    rows: RefCell<Vec<(u32, Vec<u32>)>>,
    /// The KV / indexer-K rows this double served (the real `KvDevice` serves the
    /// same per-rank entries on a lease).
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

/// The admitted set every rank gate uses: eight requests, two per rank.
fn admitted_all() -> (ReqOwnership, Vec<u32>) {
    let mut own = ReqOwnership::new(CARDS).expect("a non-zero card count");
    for req in 0..REQUESTS {
        own.admit(req, req as u64).expect("in-order admission");
    }
    let all = own.admitted_requests();
    (own, all)
}

/// A forward over the pinned fixture bound to `rank`, the same sandbox driver
/// shape the device-forward tests use (declarations-only device, pinned host arenas).
fn rank_device(own: &ReqOwnership, rank: u8, tag: &str) -> EagerForwardDevice {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (_dir, model) = loaded(&format!("mimo26f-p5d5-{tag}-{seq}"), Variant::Ok);
    let plan = ResidencyPlan::build(model.plan()).expect("plan");
    let shapes = ShapeIndex::from_load_plan(model.plan()).expect("shape index");
    let mut cfg = ForwardDeviceConfig::for_plan(&plan);
    cfg.async_copy = false;
    cfg.compute = ComputeMode::transfer_only("sandbox: per-rank launcher probe").expect("reason");
    let resident = WeightArena::attach(
        DeviceBuf::alloc_pinned(plan.resident_arena_bytes as usize).expect("pinned resident"),
    );
    let streamed = WeightArena::attach(
        DeviceBuf::alloc_pinned(cfg.streamed_arena_need(&plan) as usize).expect("pinned streamed"),
    );
    let mut fwd = EagerForwardDevice::attach(plan, shapes, cfg, resident, streamed)
        .expect("attach pinned arenas");
    fwd.install_ownership(own.clone(), rank).expect("rank in range");
    fwd
}

/// A correct per-rank body: its own rank, its own geometry, its own arena.
fn body(own: &ReqOwnership, rank: u8, tag: &str) -> RankExecutionBody<RecordingArenaDevice> {
    let geometry = RankGeometry::derive(
        rank,
        CARDS,
        B_MAX,
        kv_cfg().blocks_per_request(),
        GLOBAL_REQ_BOUND,
    )
    .expect("a per-rank geometry");
    let local = geometry.local_geometry(&kv_cfg()).expect("the pool/bridge half");
    let arena = RankArena::new(rank, local, RecordingArenaDevice::default()).expect("arena");
    RankExecutionBody::new(
        RankBinding::new(rank, CARDS).expect("binding"),
        geometry,
        rank_device(own, rank, tag),
        arena,
    )
    .expect("a coherent body")
}

// ===========================================================================
// G-P5D5-5: the rank binding is unique per execution body
// ===========================================================================

/// G-P5D5-5: `cards` execution bodies each report one rank, all distinct and
/// covering `0..cards`. Two bodies with the same rank, a body list that disagrees
/// with `cards`, and a body whose rank is outside the card count are all named
/// refusals rather than a short but green run.
#[test]
fn p5d5_rank_binding_is_unique_per_execution_body() {
    let plan = RankPlan::new(CARDS, &[0, 1, 2, 3]).expect("the contiguous plan");
    assert_eq!(plan.cards(), CARDS);
    assert_eq!(plan.ranks(), &[0, 1, 2, 3]);
    assert!(plan.ranks().len() == CARDS as usize, "one body per card");
    for rank in 0..CARDS {
        assert!(plan.covers(rank), "rank {rank} must be bound");
    }
    let line = plan.line();
    assert!(
        line.starts_with("mimo26f-p5d5-rank-plan detail="),
        "the plan line is named: {line}"
    );
    assert!(line.contains("bodies=4"), "{line}");
    assert!(line.contains("ranks=<0,1,2,3>"), "{line}");

    // Every binding is in range and carries the plan's card count.
    for binding in plan.bindings() {
        assert_eq!(binding.cards(), CARDS);
        assert_eq!(binding.rank(), binding.rank());
        assert!(binding.rank() < CARDS);
    }

    // Negative 1: two execution bodies claim rank 2.
    let err = RankPlan::new(CARDS, &[0, 1, 2, 2]).expect_err("a duplicate rank");
    assert_eq!(
        err.to_string(),
        "mimo26f-dp-attn: rank 2 is bound by two execution bodies",
        "the duplicate-rank refusal line is frozen"
    );

    // Negative 2: one execution body claims cards=8 (the body list is short).
    let err = RankPlan::new(8, &[0]).expect_err("one body cannot cover eight cards");
    assert_eq!(
        err.to_string(),
        "mimo26f-dp-attn: cards=8 but 1 execution bodies",
        "the body count is judged against cards"
    );

    // Negative 3: a body whose rank is outside the card count.
    let err = RankPlan::new(CARDS, &[0, 1, 2, 4]).expect_err("rank 4 is outside cards=4");
    assert_eq!(
        err.to_string(),
        "mimo26f-dp-attn: rank=4 is out of range (cards=4)",
        "an out-of-range body is named: {err}"
    );

    // Negative 4: cards=0 has no bodies at all.
    let err = RankPlan::new(0, &[]).expect_err("zero cards");
    assert!(err.to_string().contains("cards=0 has no execution bodies"), "{err}");

    // The binding refuses a rank outside its own card count too.
    assert!(RankBinding::new(4, CARDS).is_err());
    assert!(RankBinding::new(0, 0).is_err());
}

// ===========================================================================
// The per-rank device geometry (B1's open item, wired here)
// ===========================================================================

/// G-P5D5-0b/3 (geometry leg): each rank derives its **own** device geometry and
/// `table_stride` from its own bounds, so the kernel's guard
/// (`KvGeometry::padded_table_row`: `entry < geom.blocks`) holds for that rank's
/// **global** ids. The local pool half stays `b_max` while the device half covers
/// `rank_base(rank) + b_max`; the kernel guard run on the local geometry, and a
/// geometry whose stride is below the joint condition, are named refusals.
#[test]
fn p5d5_rank_geometry_covers_its_own_global_ids() {
    let cfg = kv_cfg();
    let bpr = cfg.blocks_per_request();
    assert_eq!(bpr, 4);

    for rank in 0..CARDS {
        let geometry =
            RankGeometry::derive(rank, CARDS, B_MAX, bpr, GLOBAL_REQ_BOUND).expect("geometry");
        let base = rank as u32 * B_MAX;
        assert_eq!(geometry.base(), base, "rank_base(r) = r * B_max");
        assert_eq!(geometry.window_end(), base + B_MAX);
        assert_eq!(
            geometry.table_stride(),
            GLOBAL_REQ_BOUND,
            "the joint condition is max(blocks_per_request, global_req_bound)"
        );

        // The pool/bridge half keeps the local id space.
        let local = geometry.local_geometry(&cfg).expect("the local half");
        assert_eq!(
            local.blocks, B_MAX,
            "the pool half must stay the per-rank block capacity"
        );
        assert_eq!(local.table_stride, geometry.table_stride());

        // The device half covers this rank's **global** ids.
        let device = geometry.device_geometry(&cfg).expect("the device half");
        assert_eq!(
            device.blocks,
            base + B_MAX,
            "rank {rank}'s device geometry must cover [base, base + b_max)"
        );
        assert_eq!(device.table_stride, geometry.table_stride());

        // This rank's own globals pass the kernel guard, and the row window is
        // addressable for the largest global request id.
        let globals = [base, base + 1];
        geometry
            .check_global_entries(&device, &globals)
            .expect("this rank's global ids are live blocks of its own geometry");
        device
            .table_row_window(GLOBAL_REQ_BOUND - 1)
            .expect("the joint stride addresses the largest global request id");
        assert!(device.padded_table_row(&globals).is_ok());
    }

    // Constructive negative 1: a rank-1 assembly whose device half is the *local*
    // pool geometry. The named refusal is the under-sized geometry, and the kernel
    // guard itself rejects rank 1's global id 8 -- the red B1 named.
    let geometry =
        RankGeometry::derive(1, CARDS, B_MAX, bpr, GLOBAL_REQ_BOUND).expect("rank 1 geometry");
    let local_only = geometry.local_geometry(&cfg).expect("the local pool geometry");
    let err = geometry
        .check_device_geometry(&local_only)
        .expect_err("8 blocks cannot cover rank 1's global ids");
    assert_eq!(
        err.to_string(),
        "mimo26f-dp-attn: rank 1 device geometry covers 8 block(s), but its global ids need 16 \
         (base=8 + b_max=8)"
    );
    assert!(
        local_only.padded_table_row(&[8, 9]).is_err(),
        "the kernel guard on the local geometry must reject rank 1's global ids"
    );
    geometry
        .check_global_entries(&local_only, &[8, 9])
        .expect_err("the per-rank guard runs the geometry check first");

    // Constructive negative 2: a geometry that covers the global ids but whose
    // stride violates the joint condition is named with its exact numbers.
    let short = cfg
        .geometry(B_MAX * 2, bpr)
        .expect("the ctor takes the per-request-only stride");
    let err = geometry
        .check_device_geometry(&short)
        .expect_err("stride 4 is below the joint condition");
    assert_eq!(
        err.to_string(),
        "mimo26f-dp-attn: rank 1 device table stride 4 is below the joint condition \
         max(blocks_per_request=4, global_req_bound=8)"
    );

    // Constructive negative 3: a zero per-rank capacity has no geometry.
    let err = RankGeometry::derive(0, CARDS, 0, bpr, GLOBAL_REQ_BOUND)
        .expect_err("b_max=0 is not a per-rank geometry");
    assert_eq!(
        err.to_string(),
        "mimo26f-dp-attn: rank 0 has no per-card KV arena geometry (b_max=0)"
    );

    // Constructive negative 4: a rank outside the card count.
    assert!(RankGeometry::derive(4, CARDS, B_MAX, bpr, GLOBAL_REQ_BOUND).is_err());

    // The per-rank parallel assembly is the serial loop's result, in plan order.
    let plan = RankPlan::new(CARDS, &[0, 1, 2, 3]).expect("plan");
    let serial =
        assemble_rank_geometries(&plan, B_MAX, bpr, GLOBAL_REQ_BOUND).expect("serial assembly");
    let parallel = mimo26f_engine::dp_launcher::assemble_rank_geometries_with_threads(
        &plan,
        B_MAX,
        bpr,
        GLOBAL_REQ_BOUND,
        4,
    )
    .expect("parallel assembly");
    assert_eq!(serial, parallel, "the parallel assembly preserves the plan's order");
    assert_eq!(
        serial.iter().map(|g| g.rank()).collect::<Vec<u8>>(),
        vec![0, 1, 2, 3]
    );
    assert!(serial[1].line().contains("device_blocks=16"), "{}", serial[1].line());
}

// ===========================================================================
// The one-card-one-process launcher
// ===========================================================================

/// The `/bin/sh` worker fixture: it reads its rank from the launcher's explicit
/// binding and prints the two evidence lines the lane judge's optional per-rank
/// blocks parse. `printf` keeps the exact field shape `RankAttentionRun::line()`
/// and `RankTopkRun::line()` produce.
fn worker_script() -> String {
    let attention = "printf 'mimo26f-p5d5-rank-attention detail=cards=%s rank=%s \
        admitted=<> attended=<> refused=<> blocks=<> union=complete\\n' \
        \"$IG_MIMO26F_P5D5_CARDS\" \"$IG_MIMO26F_P5D5_RANK\"";
    let topk = "printf 'mimo26f-p5d5-topk detail=cards=%s rank=%s forward=1 \
        admitted=<> selected=<> reused=<> refused=<> union=complete\\n' \
        \"$IG_MIMO26F_P5D5_CARDS\" \"$IG_MIMO26F_P5D5_RANK\"";
    format!("{attention}; {topk}")
}

fn shell_launcher(plan: RankPlan, script: &str) -> CardLauncher {
    CardLauncher::new(
        plan,
        WorkerProgram::new("/bin/sh", vec!["-c".to_string(), script.to_string()]),
    )
    .expect("a launcher")
}

#[cfg(target_os = "linux")]
#[test]
fn collective_launcher_reaps_blocked_peers_when_a_high_rank_exits() {
    let plan = RankPlan::new(2, &[0, 1]).unwrap();
    let launcher = shell_launcher(
        plan,
        r#"if [ "$IG_MIMO26F_P5D5_RANK" = 0 ]; then exec sleep 10; fi; exit 73"#,
    );
    let run = launcher.spawn().unwrap();
    let pids = run.pids();
    let start = std::time::Instant::now();
    let error = run.wait().unwrap_err().to_string();
    assert!(error.contains("rank 1"), "{error}");
    assert!(error.contains("73"), "{error}");
    assert!(start.elapsed() < std::time::Duration::from_secs(4));
    assert!(pids
        .iter()
        .all(|pid| !std::path::Path::new(&format!("/proc/{pid}")).exists()));
}

/// G-P5D5-5 (launcher leg): the launcher starts exactly one OS process per bound
/// rank, hands each its rank explicitly, and echoes the per-rank evidence lines
/// into the lane log. A worker that self-reports another rank cannot pass the
/// binding check, and a worker that dies fails the run by name.
#[test]
fn p5d5_launcher_starts_one_process_per_card() {
    let plan = RankPlan::new(CARDS, &[0, 1, 2, 3]).expect("plan");
    let launcher = shell_launcher(plan.clone(), &worker_script());
    let line = launcher.line();
    assert!(line.starts_with("mimo26f-p5d5-launcher detail="), "{line}");
    assert!(line.contains("processes=4"), "{line}");

    // The rank binding is the launcher's: one env pair per child, no rank input
    // from the child.
    let command = launcher.command_for(2).expect("rank 2 is bound");
    let envs: Vec<(String, String)> = command
        .get_envs()
        .map(|(k, v)| {
            (
                k.to_string_lossy().to_string(),
                v.unwrap_or_default().to_string_lossy().to_string(),
            )
        })
        .collect();
    assert!(
        envs.contains(&("IG_MIMO26F_P5D5_RANK".to_string(), "2".to_string())),
        "the child's rank comes from the launcher: {envs:?}"
    );
    assert!(envs.contains(&("IG_MIMO26F_P5D5_CARDS".to_string(), "4".to_string())));
    assert!(launcher.command_for(4).is_err(), "an unbound rank has no command");

    // One process per card, all alive before any is waited for.
    let run = launcher.spawn().expect("the process group starts");
    assert_eq!(run.pids().len(), CARDS as usize, "one process per card");
    let mut pids = run.pids();
    pids.sort_unstable();
    pids.dedup();
    assert_eq!(pids.len(), CARDS as usize, "each card is its own process");
    let log = run.wait().expect("every worker exits zero");

    assert_eq!(log.cards(), CARDS);
    assert_eq!(log.rank_attention_lines().len(), CARDS as usize);
    assert_eq!(log.topk_lines().len(), CARDS as usize);
    assert!(
        log.covers_all_ranks(&plan),
        "every bound rank produced both evidence lines: {:?}",
        log.lines()
    );
    assert_eq!(log.first_missing_rank(&plan), None);
    for rank in 0..CARDS {
        let lines = log.lines_of(rank);
        assert_eq!(lines.len(), 2, "rank {rank} printed two lines");
        assert!(lines.iter().any(|l| l.contains(&format!("rank={rank}"))));
    }

    // Echoing into the lane log preserves every line.
    let mut echoed = Vec::new();
    log.echo(&mut echoed).expect("the log echoes");
    let echoed = String::from_utf8(echoed).expect("utf-8");
    assert_eq!(echoed.lines().count(), (CARDS as usize) * 2);
    assert!(echoed.contains("mimo26f-p5d5-rank-attention detail="));
    assert!(echoed.contains("mimo26f-p5d5-topk detail="));

    // Constructive negative 1: a worker that self-reports rank 0 for every card
    // contradicts the launcher's binding and is detected, rank by rank.
    let mislabeled = "printf 'mimo26f-p5d5-rank-attention detail=cards=%s rank=0 \
        admitted=<> attended=<> refused=<> blocks=<> union=complete\\n' \
        \"$IG_MIMO26F_P5D5_CARDS\"; \
        printf 'mimo26f-p5d5-topk detail=cards=%s rank=0 forward=1 admitted=<> selected=<> \
        reused=<> refused=<> union=complete\\n' \"$IG_MIMO26F_P5D5_CARDS\"";
    let log = shell_launcher(plan.clone(), mislabeled)
        .run()
        .expect("the mislabeled workers still exit zero");
    assert!(
        !log.covers_all_ranks(&plan),
        "a worker that reports another rank must not satisfy the binding"
    );
    assert_eq!(log.first_missing_rank(&plan), Some(1));

    // Constructive negative 2: a worker that dies leaves a named refusal.
    let pool = plan.clone();
    let err = shell_launcher(pool, "exit 3")
        .run()
        .expect_err("a dead worker is a refusal")
        .to_string();
    // Every worker exits 3 at once; the refusal names whichever rank the launcher saw
    // first, which depends on scheduling. Any bound rank, the same words otherwise.
    let named_rank = (0..CARDS).find(|rank| {
        err == format!("mimo26f-dp-attn: rank {rank} worker exited with status exit status: 3")
    });
    assert!(named_rank.is_some(), "the refusal names a bound rank and its status: {err}");
}

/// G-P5D5-6 (structural leg): every new multi-card host path B5 adds -- the
/// one-card-one-process launcher and the per-rank arena assembly -- is registered
/// in `multi_card_host_paths()` with `threaded: true`, and a copy of the table
/// with a serial launcher entry is refused by name.
#[test]
fn p5d5_launcher_host_paths_are_registered_threaded() {
    let paths = multi_card_host_paths();
    check_multi_card_host_parallelism(&paths)
        .expect("the landed table must stay threaded");

    let launcher = paths
        .iter()
        .find(|p| p.path.contains("dp_launcher.rs:CardLauncher::spawn"))
        .expect("the launcher must be registered");
    assert!(launcher.threaded, "the launcher is one process per card");
    assert!(
        launcher.helper.contains("process"),
        "the launcher's helper names the process split: {}",
        launcher.helper
    );
    let assembly = paths
        .iter()
        .find(|p| p.path.contains("dp_launcher.rs:assemble_rank_geometries"))
        .expect("the per-rank assembly must be registered");
    assert!(assembly.threaded, "the per-rank assembly is threaded");

    // Constructive negative: the same table with a serial launcher entry.
    let mut serial: Vec<MultiCardHostPath> = paths;
    serial.push(MultiCardHostPath {
        path: "dp_launcher.rs:serial_launcher",
        helper: "a serial loop over cards",
        threaded: false,
    });
    let err = check_multi_card_host_parallelism(&serial).expect_err("a serial entry is refused");
    let msg = err.to_string();
    assert!(msg.contains(MULTI_CARD_HOST_RULE), "{msg}");
    assert!(msg.contains("dp_launcher.rs:serial_launcher"), "{msg}");
}

// ===========================================================================
// The per-rank execution body
// ===========================================================================

/// G-P5D5-3/4: the execution body owns its own `RankArena` and its own `my_rank`.
/// Another rank's arena, a forward bound to another rank, and a geometry for
/// another rank are all named refusals, so a rank has no way to execute another
/// rank's request. A coherent body attends only its own requests, flips the
/// scope through its own placement witnesses, and stamps its top-k chain with its
/// own rank.
#[test]
fn p5d5_rank_body_refuses_another_ranks_surfaces() {
    let (own, all) = admitted_all();
    let binding = RankBinding::new(1, CARDS).expect("rank 1");
    let geometry =
        RankGeometry::derive(1, CARDS, B_MAX, kv_cfg().blocks_per_request(), GLOBAL_REQ_BOUND)
            .expect("rank 1 geometry");
    let local = geometry.local_geometry(&kv_cfg()).expect("the local half");

    // Negative: another rank's arena.
    let other = RankArena::new(0, local, RecordingArenaDevice::default()).expect("rank 0 arena");
    let err = RankExecutionBody::new(
        binding,
        geometry,
        rank_device(&own, 1, "body-arena"),
        other,
    )
    .expect_err("rank 0's arena on rank 1's body");
    assert_eq!(
        err.to_string(),
        "mimo26f-dp-attn: rank 1 execution body was handed rank 0's arena"
    );

    // Negative: a forward bound to another rank.
    let arena = RankArena::new(1, local, RecordingArenaDevice::default()).expect("rank 1 arena");
    let err = RankExecutionBody::new(
        binding,
        geometry,
        rank_device(&own, 0, "body-forward"),
        arena,
    )
    .expect_err("rank 0's forward on rank 1's body");
    assert_eq!(
        err.to_string(),
        "mimo26f-dp-attn: rank 1 execution body was handed a forward bound to rank 0"
    );

    // Negative: another rank's geometry.
    let wrong = RankGeometry::derive(0, CARDS, B_MAX, 4, GLOBAL_REQ_BOUND).expect("rank 0 geom");
    let arena = RankArena::new(1, local, RecordingArenaDevice::default()).expect("rank 1 arena");
    let err = RankExecutionBody::new(
        binding,
        wrong,
        rank_device(&own, 1, "body-geometry"),
        arena,
    )
    .expect_err("rank 0's geometry on rank 1's body");
    assert!(
        err.to_string().contains("rank 1 execution body was handed rank 0's geometry"),
        "{err}"
    );

    // Green: a coherent rank-1 body attends exactly req1 and req5, refuses the
    // rest, and flips its own scope through its own placement witnesses.
    let mut b1 = body(&own, 1, "body-run");
    // The wired form: the arena the attention step reads is the rank's own arena,
    // so its placement witnesses are about rows the device actually served.
    let kv_requests: Vec<mimo26f_engine::kv_ledger::RequestKv> = all
        .iter()
        .map(|&req| mimo26f_engine::kv_ledger::RequestKv::new(req, 2))
        .collect();
    let run = b1
        .run_attention_with_rank_rows(BLOCKS_PER_REQ, &kv_requests, 4, &[0, 1])
        .expect("the B3 step runs");
    let mine: Vec<u32> = all
        .iter()
        .copied()
        .filter(|&req| own.owner_rank(req).expect("admitted") == 1)
        .collect();
    assert_eq!(run.attended(), mine.as_slice(), "only its own requests");
    assert!(run.partitions(), "attended + refused cover the admitted set");
    assert!(
        run.blocks().iter().all(|&block| (B_MAX..2 * B_MAX).contains(&block)),
        "every global id is in rank 1's window: {:?}",
        run.blocks()
    );
    assert!(
        mimo26f_engine::forward_device::RankAttentionRun::ownership_respected(
            std::slice::from_ref(&run),
            &own,
        ),
        "no foreign request was attended"
    );
    // Only this body's own requests wrote a device row, keyed by their global id.
    let rows = b1.arena().device().rows();
    assert_eq!(rows.len(), mine.len(), "one row per attended request");
    for (row, placed) in &rows {
        assert_eq!(own.owner_rank(*row).expect("admitted"), 1, "row {row} is rank 1's");
        for &block in placed {
            assert!(
                (B_MAX..2 * B_MAX).contains(&block),
                "rank 1's row entry {block} must be in its own window"
            );
        }
    }
    let attention = b1.attention_line();
    assert!(attention.contains("rank=1"), "{attention}");
    assert!(attention.contains("scope=owned"), "its own placement witnesses flip it: {attention}");
    assert!(attention.contains("kv=per-rank"), "{attention}");
    assert!(b1.rank_line().contains("rank=1"), "{}", b1.rank_line());

    // G-P5D5-4 on the body: the top-k chain is stamped with this body's rank and
    // only its own requests reach the selector.
    let plan = SparsePlan::from_full_layers(4, &[0]).expect("a layer plan");
    let mut chain: StampedTopkChain<u32> = StampedTopkChain::new(plan);
    b1.begin_topk_forward();
    let read = RefCell::new(Vec::new());
    let topk = b1
        .run_topk_layer(&mut chain, 0, |req| {
            read.borrow_mut().push(req);
            Ok(req)
        })
        .expect("the B4 step selects");
    assert_eq!(topk.selected(), mine.as_slice(), "only its own requests");
    assert_eq!(read.into_inner(), mine, "the selector never sees a foreign request");
    assert_eq!(topk.rank(), 1, "the run carries the body's rank");
    let lines = RankExecutionBody::<RecordingArenaDevice>::evidence_lines(&run, &topk);
    assert_eq!(lines.len(), 2);
    assert!(lines[0].starts_with("mimo26f-p5d5-rank-attention detail="));
    assert!(lines[1].starts_with("mimo26f-p5d5-topk detail="));
    assert!(lines[0].contains("union=complete"), "{}", lines[0]);
    assert!(lines[1].contains("union=complete"), "{}", lines[1]);
}

/// The child half of the launcher protocol on a real per-rank body: the worker
/// binds the rank the launcher handed it, runs that card's owned attention (B3)
/// and owned top-k (B4), and echoes both evidence lines to its stdout -- which is
/// exactly what `CardLauncher` collects into the lane log.
#[test]
fn p5d5_worker_protocol_runs_the_body_and_echoes_evidence() {
    let (own, _all) = admitted_all();
    let binding = RankBinding::new(2, CARDS).expect("rank 2");
    let mut out: Vec<u8> = Vec::new();
    let observed = RefCell::new(Vec::new());
    mimo26f_engine::worker_main_with(&mut out, binding, |binding| {
        observed.borrow_mut().push(binding.rank());
        let mut b2 = body(&own, binding.rank(), "worker");
        let attention = b2.run_attention(BLOCKS_PER_REQ)?;
        let plan = SparsePlan::from_full_layers(4, &[0]).expect("a layer plan");
        let mut chain: StampedTopkChain<u32> = StampedTopkChain::new(plan);
        b2.begin_topk_forward();
        let topk = b2.run_topk_layer(&mut chain, 0, Ok)?;
        Ok(RankExecutionBody::<RecordingArenaDevice>::evidence_lines(
            &attention, &topk,
        ))
    })
    .expect("the worker protocol runs the body");

    assert_eq!(observed.into_inner(), vec![2], "the worker ran with its bound rank");
    let text = String::from_utf8(out).expect("utf-8");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2, "one attention and one top-k line: {text}");
    assert!(lines[0].starts_with("mimo26f-p5d5-rank-attention detail="), "{}", lines[0]);
    assert!(lines[1].starts_with("mimo26f-p5d5-topk detail="), "{}", lines[1]);
    assert!(lines[0].contains("rank=2"), "{}", lines[0]);
    assert!(lines[1].contains("rank=2"), "{}", lines[1]);
    assert!(lines[0].contains("union=complete"), "{}", lines[0]);

    // A body that produces no line is refused, not echoed as an empty block.
    let err = mimo26f_engine::worker_main_with(&mut Vec::new(), binding, |_| Ok(Vec::new()))
        .expect_err("an empty evidence block is a refusal");
    assert_eq!(
        err.to_string(),
        "mimo26f-dp-attn: rank 2 worker produced no evidence line"
    );
}

/// B7 boundary: the per-rank KV/indexer-K byte ledger is B7's subject. B5 must not
/// guess it -- a global total or a cards-divided scalar is not a per-rank
/// quantity -- so the entry point is a named refusal rather than a fabricated
/// number.
#[test]
fn p5d5_per_rank_kv_ledger_is_computed_before_allocation() {
    let cfg = kv_cfg();
    let plan = RankPlan::contiguous(CARDS).expect("four cards");
    let (own, all) = admitted_all();
    let requests: Vec<RequestKv> = all.iter().map(|&req| RequestKv::new(req, 4)).collect();
    let geometry =
        LedgerGeometry::from_config(&cfg, mimo26f_kernels::indexer::INDEX_TOPK).expect("geometry");
    let per_token = geometry.per_token_bytes();
    assert_eq!(per_token, 4 * 656 + 2 * 132, "the small geometry's per-token cost");
    // Two requests of four tokens per rank: 8 tokens, 23104 B per rank.
    let per_rank_bytes = 8 * per_token;
    assert_eq!(per_rank_bytes, 23_104);

    // The arm's B7 gate: the ledger is built for the same plan B6 judges.
    let budget = RankTierBudget::new(per_rank_bytes, 0).expect("a budget that exactly fits");
    let ledger = arm_dp_attention_kv(&plan, &own, &cfg, &requests, budget, SpillPolicy::Spill)
        .expect("the arm fits its budget");
    assert_eq!(ledger.cards(), CARDS);
    assert_eq!(ledger.ranks(), &[0, 1, 2, 3]);
    assert_eq!(ledger.rows().len(), CARDS as usize);
    for row in ledger.rows() {
        assert_eq!(row.tokens(), 8, "two four-token requests per rank");
        assert_eq!(row.total_bytes(), per_rank_bytes);
        assert_eq!(row.spilled_bytes(), 0);
    }

    // The body's arm setup installs the ledger **before** any KV arena is
    // installed (the arena here is the host bridge half only), and renders its own
    // witness line from that ledger.
    let mut armed = body(&own, 2, "kv-ledger");
    armed.install_kv_ledger(ledger.clone()).expect("the arm installs");
    let line = armed.kv_ledger_line().expect("the installed ledger renders");
    assert!(
        line.starts_with(
            "mimo26f-p5d5-kv-ledger detail cards=4 rank=2 ranks=<0,1,2,3> tokens=8 layers=4 \
             full_layers=2"
        ),
        "{line}"
    );
    assert!(line.contains("kv_bytes=20992"), "{line}");
    assert!(line.contains("indexer_bytes=2112"), "{line}");
    assert!(line.contains("budget=23104"), "{line}");
    let checked = check_witness_line(ledger.geometry(), CARDS, &budget, &line)
        .expect("the body's witness line adds up");
    assert_eq!(checked.rank, 2);
    assert_eq!(checked.total_bytes, per_rank_bytes);

    // A body that was never armed is refused by name, not given a global number.
    let unarmed = body(&own, 0, "kv-ledger-unarmed");
    let err = unarmed.kv_ledger_line().expect_err("no ledger installed");
    assert!(
        err.to_string().contains("has no per-rank KV byte ledger installed"),
        "{err}"
    );

    // Over budget: the arm is refused **before any body is built**, so no arena
    // can be allocated for a rank that does not fit.
    let tight = RankTierBudget::new(per_rank_bytes - 1, 0).expect("one byte short");
    let err = arm_dp_attention_kv(&plan, &own, &cfg, &requests, tight, SpillPolicy::Spill)
        .expect_err("one byte over the device tier is refused before allocation");
    assert!(
        err.to_string()
            .contains("per-rank kv ledger: rank 0 kv_bytes=23104 exceeds the host tier budget 0"),
        "{err}"
    );

    // A ledger keyed to a different rank set is refused by the body too.
    let two_plan = RankPlan::contiguous(2).expect("two cards");
    let mut two_own = ReqOwnership::new(2).expect("two-card ownership");
    two_own.admit(0, 0).expect("admission");
    two_own.admit(1, 1).expect("admission");
    let two_requests = vec![RequestKv::new(0, 4), RequestKv::new(1, 4)];
    let two_ledger = arm_dp_attention_kv(
        &two_plan,
        &two_own,
        &cfg,
        &two_requests,
        RankTierBudget::new(4 * per_token, 0).expect("a two-rank budget"),
        SpillPolicy::Spill,
    )
    .expect("a two-card ledger");
    let err = armed
        .install_kv_ledger(two_ledger)
        .expect_err("a two-card ledger cannot arm a four-card body");
    assert!(
        err.to_string()
            .contains("was handed a KV ledger for 2 card(s), not 4"),
        "{err}"
    );

    // Worker binding: a process started without the launcher's explicit binding is
    // refused by name rather than defaulting to rank 0.
    if !RankBinding::worker_env_present() {
        let err = RankBinding::from_worker_env().expect_err("no binding in this process");
        assert!(
            err.to_string()
                .contains("was started without an explicit rank binding"),
            "{err}"
        );
    }
    let binding = RankBinding::new(3, CARDS).expect("rank 3");
    let env = binding.worker_env();
    assert!(env.contains(&("IG_MIMO26F_P5D5_RANK".to_string(), "3".to_string())));
    assert!(binding.line().contains("rank=3"), "{}", binding.line());
}
