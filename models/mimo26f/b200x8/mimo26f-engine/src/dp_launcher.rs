//! Data-parallel launch: the rank binding, the per-rank execution body, and the
//! one-card-one-process launcher.
//!
//! By design there is only one parallel tier: **one process per card, threads
//! inside the process**. This module is the host half of that decision and holds
//! no device surface of its own, so every rule here is judgeable without a GPU:
//!
//! * [`RankPlan`] is the rank binding: `ranks.len() == cards`, every rank
//!   distinct and covering `0..cards`. A duplicate, a gap, or a body count that
//!   disagrees with `cards` is a named refusal, never a silently short run.
//! * [`RankExecutionBody`] is one rank's execution body: it owns its own
//!   [`RankArena`], its own [`EagerForwardDevice`] bound to its own `my_rank`, and
//!   its own [`RankGeometry`]. A body handed another rank's arena or a forward
//!   bound to another rank is refused by name -- the rank axis has one source.
//! * [`CardLauncher`] starts **one OS process per bound rank**, with the rank
//!   binding handed to the child explicitly (`IG_MIMO26F_P5D5_RANK`), and
//!   [`LaneLog`] echoes the `RankAttentionRun::line()` / `RankTopkRun::line()`
//!   evidence each child printed into the lane log, so the lane judge's optional
//!   per-rank blocks see them.
//!
//! The per-rank KV byte ledger is **B7's subject**: [`per_rank_kv_bytes`] is the
//! real per-rank computation now (a row of [`PerRankKvLedger`], keyed to the same
//! [`RankPlan`] B6 judges), and [`arm_dp_attention_kv`] is the arm's
//! pre-allocation gate, so an over-budget rank is refused before any arena exists.

use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use mimo26f_kernels::kv_dev::KvGeometry;

use crate::dp_attn::{DpAttnError, DpAttnResult, StampedTopkChain};
use crate::forward_device::{
    process_cpu_ns_of, EagerForwardDevice, RankAttentionRun, RankTopkRun,
};
use crate::kv::KvConfig;
use crate::kv_ledger::{PerRankKvLedger, RankKvRows, RankTierBudget, RequestKv, SpillPolicy};
use crate::rank_arena::{ArenaDevice, RankArena, RankGeometry};

/// The environment variable the launcher hands a card worker its rank through.
/// It is the **only** rank source of a worker process (one axis, one source).
pub const WORKER_RANK_ENV: &str = "IG_MIMO26F_P5D5_RANK";

/// The environment variable the launcher hands a card worker the card count
/// through.
pub const WORKER_CARDS_ENV: &str = "IG_MIMO26F_P5D5_CARDS";

/// A named refusal carried as the frozen [`DpAttnError::Chain`] variant, the same
/// carrier [`crate::rank_arena`] uses, so the rendered text is exactly the
/// `mimo26f-dp-attn: ...` line.
fn named(message: String) -> DpAttnError {
    DpAttnError::Chain(message)
}

/// One execution body's explicit rank binding: `my_rank` plus the card count it
/// was bound against. Both are explicit -- a worker never infers its rank from a
/// local device ordinal or a request id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RankBinding {
    rank: u8,
    cards: u8,
}

impl RankBinding {
    pub fn new(rank: u8, cards: u8) -> DpAttnResult<Self> {
        if cards == 0 {
            return Err(named(
                "a rank binding needs a non-zero card count".to_string(),
            ));
        }
        if rank >= cards {
            return Err(DpAttnError::OwnerRange {
                what: "rank",
                value: rank as i64,
                cards,
            });
        }
        Ok(Self { rank, cards })
    }

    pub const fn rank(&self) -> u8 {
        self.rank
    }

    pub const fn cards(&self) -> u8 {
        self.cards
    }

    /// The `(name, value)` pairs that carry this binding to a child process.
    pub fn worker_env(&self) -> [(String, String); 2] {
        [
            (WORKER_RANK_ENV.to_string(), self.rank.to_string()),
            (WORKER_CARDS_ENV.to_string(), self.cards.to_string()),
        ]
    }

    /// Bind a worker process from the launcher's environment.
    ///
    /// The launcher is the only rank source, so a
    /// worker started without the binding is refused by name rather than
    /// defaulting to rank 0 -- the "not initialised is not a rank" rule.
    pub fn from_worker_env() -> DpAttnResult<Self> {
        let rank = worker_env_value(WORKER_RANK_ENV)?.parse::<u8>().map_err(|_| {
            named(format!(
                "the rank worker's {WORKER_RANK_ENV} is not a rank number"
            ))
        })?;
        let cards = worker_env_value(WORKER_CARDS_ENV)?.parse::<u8>().map_err(|_| {
            named(format!(
                "the rank worker's {WORKER_CARDS_ENV} is not a card count"
            ))
        })?;
        Self::new(rank, cards)
    }

    /// Whether this process was started as a card worker at all.
    pub fn worker_env_present() -> bool {
        std::env::var(WORKER_RANK_ENV).is_ok()
    }

    pub fn line(&self) -> String {
        format!(
            "mimo26f-p5d5-rank-binding detail=cards={} rank={}",
            self.cards, self.rank
        )
    }
}

fn worker_env_value(key: &str) -> DpAttnResult<String> {
    std::env::var(key).map_err(|_| {
        named(format!(
            "the rank worker was started without an explicit rank binding ({key})"
        ))
    })
}

/// The launcher's rank binding table: one execution body per card, ranks distinct
/// and covering `0..cards`.
///
/// This type names exactly three failures:
/// `cards=<c> but <n> execution bodies`, `rank <m> is bound by two execution
/// bodies`, and (the gap form) `rank <m> is not bound by any execution body`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankPlan {
    cards: u8,
    ranks: Vec<u8>,
}

impl RankPlan {
    /// Bind one execution body per card. `ranks` is the list of ranks the bodies
    /// reported, in launch order; the plan is refused unless it is exactly
    /// `0..cards`, each once.
    pub fn new(cards: u8, ranks: &[u8]) -> DpAttnResult<Self> {
        if cards == 0 {
            return Err(named(
                "cards=0 has no execution bodies to bind".to_string(),
            ));
        }
        if ranks.len() != cards as usize {
            return Err(named(format!(
                "cards={cards} but {} execution bodies",
                ranks.len()
            )));
        }
        let mut seen: BTreeSet<u8> = BTreeSet::new();
        for &rank in ranks {
            if rank >= cards {
                return Err(DpAttnError::OwnerRange {
                    what: "rank",
                    value: rank as i64,
                    cards,
                });
            }
            if !seen.insert(rank) {
                return Err(named(format!(
                    "rank {rank} is bound by two execution bodies"
                )));
            }
        }
        for rank in 0..cards {
            if !seen.contains(&rank) {
                return Err(named(format!(
                    "rank {rank} is not bound by any execution body"
                )));
            }
        }
        Ok(Self {
            cards,
            ranks: ranks.to_vec(),
        })
    }

    /// Bind `cards` execution bodies in rank order (`0..cards`), the launcher's
    /// own default plan.
    pub fn contiguous(cards: u8) -> DpAttnResult<Self> {
        let ranks: Vec<u8> = (0..cards).collect();
        Self::new(cards, &ranks)
    }

    pub const fn cards(&self) -> u8 {
        self.cards
    }

    /// The bound ranks, in launch order.
    pub fn ranks(&self) -> &[u8] {
        &self.ranks
    }

    pub fn bindings(&self) -> Vec<RankBinding> {
        self.ranks
            .iter()
            .map(|&rank| RankBinding {
                rank,
                cards: self.cards,
            })
            .collect()
    }

    pub fn covers(&self, rank: u8) -> bool {
        self.ranks.contains(&rank)
    }

    /// The per-rank geometry for every bound rank, in the plan's order.
    pub fn geometries(
        &self,
        b_max: u32,
        blocks_per_request: u32,
        global_req_bound: u32,
    ) -> DpAttnResult<Vec<RankGeometry>> {
        assemble_rank_geometries(self, b_max, blocks_per_request, global_req_bound)
    }

    pub fn line(&self) -> String {
        format!(
            "mimo26f-p5d5-rank-plan detail=cards={} bodies={} ranks=<{}>",
            self.cards,
            self.ranks.len(),
            self.ranks
                .iter()
                .map(|r| r.to_string())
                .collect::<Vec<_>>()
                .join(",")
        )
    }
}

/// Derive one [`RankGeometry`] per bound rank, in parallel over `threads` bounded
/// chunks, preserving the plan's rank order.
///
/// This is the **per-rank arena assembly** host path the project rule
/// (`ep8_moe::MULTI_CARD_HOST_RULE`) requires to be registered as threaded: the
/// derivation is independent per rank, so a multi-card assembly must not serialise
/// it. A worker that dies before publishing leaves a named refusal at its plan
/// index rather than a silently missing geometry.
pub fn assemble_rank_geometries(
    plan: &RankPlan,
    b_max: u32,
    blocks_per_request: u32,
    global_req_bound: u32,
) -> DpAttnResult<Vec<RankGeometry>> {
    assemble_rank_geometries_with_threads(plan, b_max, blocks_per_request, global_req_bound, 0)
}

/// [`assemble_rank_geometries`] with an explicit worker count. `threads == 0`
/// asks the machine (`available_parallelism`), clamped to the rank count; the
/// result is the serial loop's, by plan index.
pub fn assemble_rank_geometries_with_threads(
    plan: &RankPlan,
    b_max: u32,
    blocks_per_request: u32,
    global_req_bound: u32,
    threads: usize,
) -> DpAttnResult<Vec<RankGeometry>> {
    let ranks = plan.ranks();
    let n = ranks.len();
    if n == 0 {
        return Err(named(
            "a rank plan with no bodies has no geometry to assemble".to_string(),
        ));
    }
    let cards = plan.cards();
    let threads = if threads == 0 {
        std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1)
    } else {
        threads
    }
    .clamp(1, n);
    let mut slots: Vec<Option<DpAttnResult<RankGeometry>>> = (0..n).map(|_| None).collect();
    if threads <= 1 {
        for (i, &rank) in ranks.iter().enumerate() {
            slots[i] = Some(RankGeometry::derive(
                rank,
                cards,
                b_max,
                blocks_per_request,
                global_req_bound,
            ));
        }
    } else {
        let per = n.div_ceil(threads);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (t, chunk) in ranks.chunks(per).enumerate() {
                let base = t * per;
                handles.push(scope.spawn(move || {
                    let local: Vec<DpAttnResult<RankGeometry>> = chunk
                        .iter()
                        .map(|&rank| {
                            RankGeometry::derive(
                                rank,
                                cards,
                                b_max,
                                blocks_per_request,
                                global_req_bound,
                            )
                        })
                        .collect();
                    (base, local)
                }));
            }
            for handle in handles {
                let Ok((base, local)) = handle.join() else {
                    continue;
                };
                for (k, v) in local.into_iter().enumerate() {
                    if let Some(slot) = slots.get_mut(base + k) {
                        *slot = Some(v);
                    }
                }
            }
        });
    }
    slots
        .into_iter()
        .enumerate()
        .map(|(i, slot)| {
            slot.unwrap_or_else(|| {
                Err(named(format!(
                    "the per-rank geometry worker holding plan index {i} failed before \
                     publishing its geometry"
                )))
            })
        })
        .collect()
}

/// One rank's execution body: its own rank binding, its own [`RankGeometry`], its
/// own forward bound to that rank, and its own [`RankArena`].
///
/// The constructor is the rank-coherence gate: a body cannot own another rank's
/// arena or a forward bound to another rank, so "a rank executing another rank's
/// request" has no place to enter. [`Self::run_attention`] is the B3 step,
/// [`Self::run_topk_layer`] the B4 step, and [`Self::evidence_lines`] the
/// `RankAttentionRun::line()` / `RankTopkRun::line()` pair the lane log echoes.
pub struct RankExecutionBody<D> {
    binding: RankBinding,
    geometry: RankGeometry,
    forward: EagerForwardDevice,
    arena: RankArena<D>,
    /// B7: the arm's per-rank KV ledger, installed **before** any arena is
    /// allocated. A body without one keeps reporting no witness line; the arm
    /// setup calls [`Self::install_kv_ledger`] first.
    kv_ledger: Option<PerRankKvLedger>,
}

impl<D> std::fmt::Debug for RankExecutionBody<D> {
    /// The body's identity, without the forward's (non-`Debug`) internals: the
    /// binding and the geometry are what a failure message can name.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RankExecutionBody")
            .field("binding", &self.binding)
            .field("geometry", &self.geometry)
            .finish_non_exhaustive()
    }
}

impl<D: ArenaDevice> RankExecutionBody<D> {
    pub fn new(
        binding: RankBinding,
        geometry: RankGeometry,
        forward: EagerForwardDevice,
        arena: RankArena<D>,
    ) -> DpAttnResult<Self> {
        if geometry.rank() != binding.rank() || geometry.cards() != binding.cards() {
            return Err(named(format!(
                "rank {} execution body was handed rank {}'s geometry (cards={})",
                binding.rank(),
                geometry.rank(),
                geometry.cards()
            )));
        }
        if forward.my_rank() != binding.rank() {
            return Err(named(format!(
                "rank {} execution body was handed a forward bound to rank {}",
                binding.rank(),
                forward.my_rank()
            )));
        }
        if arena.rank() != binding.rank() {
            return Err(named(format!(
                "rank {} execution body was handed rank {}'s arena",
                binding.rank(),
                arena.rank()
            )));
        }
        Ok(Self {
            binding,
            geometry,
            forward,
            arena,
            kv_ledger: None,
        })
    }

    pub const fn binding(&self) -> RankBinding {
        self.binding
    }

    pub const fn rank(&self) -> u8 {
        self.binding.rank()
    }

    pub const fn cards(&self) -> u8 {
        self.binding.cards()
    }

    pub const fn geometry(&self) -> RankGeometry {
        self.geometry
    }

    pub fn forward(&self) -> &EagerForwardDevice {
        &self.forward
    }

    pub fn forward_mut(&mut self) -> &mut EagerForwardDevice {
        &mut self.forward
    }

    pub fn arena(&self) -> &RankArena<D> {
        &self.arena
    }

    pub fn arena_mut(&mut self) -> &mut RankArena<D> {
        &mut self.arena
    }

    /// The device-geometry guard for this rank's own assembly: the arena's
    /// geometry must cover this rank's global ids, judged before any run.
    pub fn check_device_geometry(&self, device: &KvGeometry) -> DpAttnResult<()> {
        self.geometry.check_device_geometry(device)
    }

    /// B7: install this body's per-rank KV byte ledger row.
    ///
    /// The arm setup calls this **before** allocating/installing the rank's KV
    /// arena: [`PerRankKvLedger::build`] already refused the arm when any bound
    /// rank exceeded its tier budget, and this call refuses a ledger whose card
    /// count or rank set is not this body's. The stored ledger is the body's own
    /// witness source ([`Self::kv_ledger_line`]), never a global scalar.
    pub fn install_kv_ledger(&mut self, ledger: PerRankKvLedger) -> DpAttnResult<()> {
        if ledger.cards() != self.cards() {
            return Err(named(format!(
                "rank {} execution body was handed a KV ledger for {} card(s), not {}",
                self.rank(),
                ledger.cards(),
                self.cards()
            )));
        }
        ledger.row(self.rank())?;
        self.kv_ledger = Some(ledger);
        Ok(())
    }

    /// The B7 witness line for this body's rank, rendered from the installed
    /// ledger. A body the arm never armed is refused by name rather than printing
    /// a guessed or global number.
    pub fn kv_ledger_line(&self) -> DpAttnResult<String> {
        let ledger = self.kv_ledger.as_ref().ok_or_else(|| {
            named(format!(
                "rank {} execution body has no per-rank KV byte ledger installed (B7 gates the \
                 arm before allocation)",
                self.rank()
            ))
        })?;
        ledger.line(self.rank())
    }

    /// This body's ledger row, when the arm installed one.
    pub fn kv_ledger_rows(&self) -> DpAttnResult<&RankKvRows> {
        let ledger = self.kv_ledger.as_ref().ok_or_else(|| {
            named(format!(
                "rank {} execution body has no per-rank KV byte ledger installed (B7 gates the \
                 arm before allocation)",
                self.rank()
            ))
        })?;
        ledger.row(self.rank())
    }

    /// Run this rank's B3 attention step and install the placement witnesses the
    /// B2 scope derivation reads from **this** body's arena. A body that ran but
    /// never installed a placement keeps reporting the truthful `replicated`
    /// scope.
    pub fn run_attention(&mut self, blocks_per_request: u32) -> crate::Result<RankAttentionRun> {
        let run = self
            .forward
            .run_owned_attention(&mut self.arena, blocks_per_request)?;
        self.forward.install_placement(&self.arena)?;
        Ok(run)
    }

    /// Run this rank's B3 attention step **with the rank arena's KV rows** and
    /// install the placement witnesses the B2 scope derivation reads from **this**
    /// body's arena.
    ///
    /// This is the wired form: every owned request's MLA rows (one per trunk
    /// layer per position) and indexer-K rows (one per full layer per position)
    /// are written and read back in this rank's device at this rank's geometry,
    /// addressed by the global request id. The witnesses installed afterwards are
    /// therefore about storage the attention step actually touched, and the
    /// placement line reports `witness=per-rank kv_arena=per-rank` from the
    /// arena's own row counters -- never from a flag.
    ///
    /// A rank whose arena cannot serve the rows is a named refusal (there is no
    /// downgrade to the process-wide arena), so a body that installed a binding
    /// can never end up claiming `owned` over bytes it did not read.
    pub fn run_attention_with_rank_rows(
        &mut self,
        blocks_per_request: u32,
        positions: &[RequestKv],
        layers: u32,
        full_layers: &[u16],
    ) -> crate::Result<RankAttentionRun> {
        let run = self.forward.run_owned_attention_rows(
            &mut self.arena,
            blocks_per_request,
            positions,
            layers,
            full_layers,
        )?;
        self.forward.install_placement(&self.arena)?;
        Ok(run)
    }

    /// Run this rank's B3 attention step **without** installing its placement
    /// witnesses.
    ///
    /// This is the honest form for an arm whose trunk still attends one
    /// process-wide KV arena ([`EagerForwardDevice::install_kv_arena_reserving`]):
    /// the per-rank arena holds the block-placement plan and its device rows, but
    /// not the KV bytes the attention reads. Installing its witnesses would let
    /// [`Self::attention_line`] derive `scope=owned` over a single-process KV
    /// arena, so the caller that cannot wire the arena to the attention must not
    /// call [`Self::install_placement`] either. The loop, the stage gate and the
    /// arena's own placement refusals all still run and are reported through
    /// [`Self::placement_line`]; only the *claim* stays `replicated`.
    pub fn run_attention_without_placement(
        &mut self,
        blocks_per_request: u32,
    ) -> crate::Result<RankAttentionRun> {
        self.forward
            .run_owned_attention(&mut self.arena, blocks_per_request)
    }

    /// Start a new forward on this body's per-process top-k chain (B4).
    pub fn begin_topk_forward(&mut self) -> u64 {
        self.forward.begin_topk_forward()
    }

    /// Run this body's B4 top-k step for one layer. The stamp the chain carries
    /// is `(forward_id, my_rank)` of **this** process, so two bodies can never
    /// share a chain.
    pub fn run_topk_layer<T, F>(
        &self,
        chain: &mut StampedTopkChain<T>,
        layer: u16,
        select: F,
    ) -> crate::Result<RankTopkRun>
    where
        F: FnMut(u32) -> crate::Result<T>,
    {
        self.forward.run_owned_topk(chain, layer, select)
    }

    /// The two evidence lines the lane judge's optional per-rank blocks read.
    pub fn evidence_lines(attention: &RankAttentionRun, topk: &RankTopkRun) -> Vec<String> {
        vec![attention.line(), topk.line()]
    }

    /// The `mimo26f-p5b-attention` line this body renders, from its own witnesses.
    pub fn attention_line(&self) -> String {
        self.forward.attention_line()
    }

    /// The placement plan's own witness line (B1/B3/B7): the **global** block ids
    /// this rank's arena placed, the named refusals its placement gate produced,
    /// and -- derived from the arena's own row counters -- whether that arena is
    /// the storage the attention path reads.
    ///
    /// `witness=plan-only kv_arena=single-process` is the honest state of an arena
    /// that only placed blocks: it holds the plan, not the KV bytes the attention
    /// reads. `witness=per-rank kv_arena=per-rank` is printed only once the arena's
    /// device has actually served the rank's KV and indexer-K rows
    /// ([`RankArena::kv_wired`]), so the two fields cannot be flipped by a flag:
    /// the same counters the scope derivation reads decide them.
    pub fn placement_line(&self) -> String {
        let blocks = self
            .arena
            .blocks()
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let wired = self.arena.kv_wired();
        format!(
            "mimo26f-p5d5-placement detail cards={} rank={} blocks=<{}> placement_refusals={} \
             kv_rows={} indexer_k_rows={} kv_reads={} indexer_k_reads={} row_refusals={} \
             witness={} kv_arena={} judge={}",
            self.cards(),
            self.rank(),
            blocks,
            self.arena.placement_refusals(),
            self.arena.kv_rows_written(),
            self.arena.indexer_k_rows_written(),
            self.arena.kv_rows_read(),
            self.arena.indexer_k_rows_read(),
            self.arena.row_refusals(),
            if wired { "per-rank" } else { "plan-only" },
            if wired { "per-rank" } else { "single-process" },
            if wired { "fit" } else { "none" },
        )
    }

    pub fn rank_line(&self) -> String {
        format!(
            "mimo26f-p5d5-rank-body detail=cards={} rank={} base={} device_blocks={} \
             table_stride={}",
            self.cards(),
            self.rank(),
            self.geometry.base(),
            self.geometry.device_blocks(),
            self.geometry.table_stride(),
        )
    }
}

/// A worker program the launcher starts once per card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerProgram {
    program: PathBuf,
    args: Vec<String>,
}

impl WorkerProgram {
    pub fn new(program: impl Into<PathBuf>, args: Vec<String>) -> Self {
        Self {
            program: program.into(),
            args,
        }
    }

    pub fn program(&self) -> &PathBuf {
        &self.program
    }

    pub fn args(&self) -> &[String] {
        &self.args
    }
}

/// The one-card-one-process launcher: one OS process per bound rank, each handed
/// its rank explicitly and nothing else.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardLauncher {
    plan: RankPlan,
    worker: WorkerProgram,
}

impl CardLauncher {
    pub fn new(plan: RankPlan, worker: WorkerProgram) -> DpAttnResult<Self> {
        if worker.program.as_os_str().is_empty() {
            return Err(named(
                "the launcher has no worker program to start".to_string(),
            ));
        }
        Ok(Self { plan, worker })
    }

    pub fn plan(&self) -> &RankPlan {
        &self.plan
    }

    /// The exact command one card's process is started with. The rank binding is
    /// the launcher's (`IG_MIMO26F_P5D5_RANK`); the child has no way to choose it.
    pub fn command_for(&self, rank: u8) -> DpAttnResult<Command> {
        if !self.plan.covers(rank) {
            return Err(named(format!(
                "rank {rank} is not bound by any execution body"
            )));
        }
        let binding = RankBinding::new(rank, self.plan.cards())?;
        let mut command = Command::new(&self.worker.program);
        command.args(&self.worker.args);
        for (key, value) in binding.worker_env() {
            command.env(key, value);
        }
        Ok(command)
    }

    /// Start **one process per bound rank**, all of them before any is waited for,
    /// and hand back the running group. It is the process-group handle B6's
    /// `pass_cores_busy_group` aggregation samples `/proc/<pid>/stat` through.
    pub fn spawn(&self) -> DpAttnResult<LauncherRun> {
        let mut run = LauncherRun {
            plan: self.plan.clone(),
            children: Vec::with_capacity(self.plan.ranks().len()),
        };
        for &rank in self.plan.ranks() {
            let mut command = self.command_for(rank)?;
            command.stdout(Stdio::piped());
            let child = command.spawn().map_err(|e| {
                named(format!(
                    "rank {rank} worker '{}' could not be started: {e}",
                    self.worker.program.display()
                ))
            })?;
            run.children.push((rank, child));
        }
        Ok(run)
    }

    /// Start the group, wait for all of it, and collect the lane log.
    pub fn run(&self) -> DpAttnResult<LaneLog> {
        self.spawn()?.wait()
    }

    pub fn line(&self) -> String {
        format!(
            "mimo26f-p5d5-launcher detail=cards={} processes={} program={} binding={}",
            self.plan.cards(),
            self.plan.ranks().len(),
            self.worker.program.display(),
            WORKER_RANK_ENV,
        )
    }
}

/// A started process group: one child per bound rank. `pids` is what the
/// process-group `pass_cores_busy` aggregation (B6) reads.
#[derive(Debug)]
pub struct LauncherRun {
    plan: RankPlan,
    children: Vec<(u8, Child)>,
}

impl LauncherRun {
    pub fn plan(&self) -> &RankPlan {
        &self.plan
    }

    /// The child pids, in plan order. A multi-card pass must sample these while
    /// the group is alive; a single-execution-body pass has exactly one.
    pub fn pids(&self) -> Vec<u32> {
        self.children.iter().map(|(_, child)| child.id()).collect()
    }

    /// Drain all rank logs while watching the collective group for a failed rank.
    pub fn wait(mut self) -> DpAttnResult<LaneLog> {
        thread::scope(|scope| {
            let readers: Vec<_> = self
                .children
                .iter_mut()
                .map(|(rank, child)| {
                    let rank = *rank;
                    let output = child.stdout.take();
                    (rank, scope.spawn(move || read_rank_stdout(rank, output)))
                })
                .collect();
            if let Err(error) = self.wait_for_collective() {
                // Peers can be blocked in a collective, with their stdout still open.
                self.terminate_workers();
                return Err(error);
            }
            let per_rank = readers
                .into_iter()
                .map(|(rank, reader)| {
                    let lines = reader
                        .join()
                        .map_err(|_| named(format!("rank {rank} stdout reader panicked")))??;
                    Ok((rank, lines))
                })
                .collect::<DpAttnResult<Vec<_>>>()?;
            Ok(LaneLog {
                cards: self.plan.cards(),
                per_rank,
            })
        })
    }

    fn wait_for_collective(&mut self) -> DpAttnResult<()> {
        loop {
            let mut pending = false;
            for (rank, child) in &mut self.children {
                match child.try_wait().map_err(|e| {
                    named(format!("rank {rank} worker status could not be read: {e}"))
                })? {
                    Some(status) if !status.success() => {
                        return Err(named(format!(
                            "rank {rank} worker exited with status {status}"
                        )));
                    }
                    Some(_) => {}
                    None => pending = true,
                }
            }
            if !pending {
                self.children.clear();
                return Ok(());
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn terminate_workers(&mut self) {
        for (_, child) in &mut self.children {
            let _ = child.kill();
        }
        for (_, mut child) in self.children.drain(..) {
            let _ = child.wait();
        }
    }

    /// The shared body of [`Self::wait`] and [`Self::wait_measured`]. When a
    /// `window` is handed in, each child's final `/proc/<pid>/stat` is sampled
    /// after its stdout closed and **before** it is reaped, and the group
    /// aggregate is returned alongside the lane log.
    fn wait_impl(
        mut self,
        window: Option<HostParallelWindow>,
    ) -> DpAttnResult<(LaneLog, Option<GroupCoresBusy>)> {
        let mut per_rank: Vec<(u8, Vec<String>)> = Vec::with_capacity(self.children.len());
        let mut ends: Vec<u128> = Vec::new();
        for (rank, child) in &mut self.children {
            let lines = read_rank_stdout(*rank, child.stdout.take())?;
            if window.is_some() {
                // The child has closed stdout and is a zombie: its final
                // `utime + stime` is still readable, and it disappears at `wait`.
                let cpu = process_cpu_ns_of(child.id()).ok_or_else(|| {
                    named(format!(
                        "rank {rank} worker /proc/{}/stat could not be read before reaping",
                        child.id()
                    ))
                })?;
                ends.push(cpu);
            }
            let status = child.wait().map_err(|e| {
                named(format!("rank {rank} worker could not be reaped: {e}"))
            })?;
            if !status.success() {
                return Err(named(format!(
                    "rank {rank} worker exited with status {status}"
                )));
            }
            per_rank.push((*rank, lines));
        }
        let group = match window {
            Some(w) => Some(w.finish_with(&ends)?),
            None => None,
        };
        Ok((
            LaneLog {
                cards: self.plan.cards(),
                per_rank,
            },
            group,
        ))
    }
}

impl Drop for LauncherRun {
    fn drop(&mut self) {
        self.terminate_workers();
    }
}

fn read_rank_stdout(rank: u8, output: Option<std::process::ChildStdout>) -> DpAttnResult<Vec<String>> {
    let mut bytes = Vec::new();
    if let Some(mut output) = output {
        output.read_to_end(&mut bytes).map_err(|e| {
            named(format!("rank {rank} worker stdout could not be read: {e}"))
        })?;
    }
    Ok(String::from_utf8_lossy(&bytes)
        .lines()
        .map(str::trim_end)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect())
}

/// The collected lane log: every card process's stdout, grouped by the rank the
/// launcher bound it to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneLog {
    cards: u8,
    per_rank: Vec<(u8, Vec<String>)>,
}

impl LaneLog {
    pub const fn cards(&self) -> u8 {
        self.cards
    }

    /// Every line, in plan order.
    pub fn lines(&self) -> Vec<&str> {
        self.per_rank
            .iter()
            .flat_map(|(_, lines)| lines.iter().map(String::as_str))
            .collect()
    }

    /// The lines collected from `rank`'s process.
    pub fn lines_of(&self, rank: u8) -> Vec<&str> {
        self.per_rank
            .iter()
            .filter(|(r, _)| *r == rank)
            .flat_map(|(_, lines)| lines.iter().map(String::as_str))
            .collect()
    }

    /// Every line whose text starts with `prefix`.
    pub fn lines_with_prefix(&self, prefix: &str) -> Vec<&str> {
        self.lines()
            .into_iter()
            .filter(|line| line.starts_with(prefix))
            .collect()
    }

    /// Convenience accessors for the two optional per-rank evidence blocks the
    /// lane judge reads.
    pub fn rank_attention_lines(&self) -> Vec<&str> {
        self.lines_with_prefix("mimo26f-p5d5-rank-attention")
    }

    pub fn topk_lines(&self) -> Vec<&str> {
        self.lines_with_prefix("mimo26f-p5d5-topk")
    }

    /// Echo every collected line into `out` (the lane log), so the judge's
    /// optional per-rank blocks see the evidence the workers produced.
    pub fn echo(&self, out: &mut impl Write) -> std::io::Result<()> {
        for line in self.lines() {
            writeln!(out, "{line}")?;
        }
        Ok(())
    }

    /// Whether every bound rank produced both an attention and a top-k line, and
    /// whether each line's own `rank=` field agrees with the rank the launcher
    /// bound that process to. A process that self-reports another rank is a
    /// binding violation, so a worker cannot improve its lot by printing a
    /// different rank.
    pub fn covers_all_ranks(&self, plan: &RankPlan) -> bool {
        plan.ranks().iter().all(|&rank| {
            let lines = self.lines_of(rank);
            let attention = lines
                .iter()
                .filter(|line| line.starts_with("mimo26f-p5d5-rank-attention"))
                .count();
            let topk = lines
                .iter()
                .filter(|line| line.starts_with("mimo26f-p5d5-topk"))
                .count();
            attention == 1
                && topk == 1
                && lines.iter().all(|line| {
                    parse_field(line, "rank=").is_none_or(|reported| reported == rank.to_string())
                })
        })
    }

    /// The first rank whose evidence is missing or self-contradicting, by name.
    pub fn first_missing_rank(&self, plan: &RankPlan) -> Option<u8> {
        plan.ranks().iter().copied().find(|&rank| {
            let lines = self.lines_of(rank);
            let attention = lines
                .iter()
                .filter(|line| line.starts_with("mimo26f-p5d5-rank-attention"))
                .count();
            let topk = lines
                .iter()
                .filter(|line| line.starts_with("mimo26f-p5d5-topk"))
                .count();
            attention != 1
                || topk != 1
                || lines.iter().any(|line| {
                    parse_field(line, "rank=")
                        .is_some_and(|reported| reported != rank.to_string())
                })
        })
    }
}

/// Read one `key=value` field out of a rendered line. The value ends at the first
/// whitespace, which is how the lane judge reads them too.
fn parse_field(line: &str, key: &str) -> Option<String> {
    line.split_whitespace()
        .find_map(|token| token.strip_prefix(key).map(|v| v.to_string()))
}

// ===========================================================================
// B6: the process-group `pass_cores_busy` aggregate and its judgement
// ===========================================================================

/// The serial ceiling: one executor process pegged at one
/// core reads `pass_cores_busy == 1.0`, so the aggregate must be **strictly
/// above** this to be a split. It is a structural floor, not a speed target.
pub const SERIAL_CEILING_CORES_BUSY: f64 = 1.0;

/// The smallest number of busy executor processes a multi-card lane must show.
/// The only parallel tier is one process per card, so a
/// single process that used more than one core -- the excluded "one process,
/// many cards, threads" tier -- is not a parallel lane.
pub const MIN_PARALLEL_EXECUTORS: usize = 2;

/// One executor's contribution to the process-group aggregate: its pid, the
/// `utime + stime` delta it consumed, and the pass wall the delta is charged
/// against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassCpuWindow {
    pub pid: u32,
    pub cpu_ns: u128,
    pub wall_ns: u128,
}

/// The process-group reading:
/// `sum_i(cpu_ns_i) / max_i(wall_ns_i)` -- total executor CPU over the longest
/// single executor's pass wall. A single executor reads `<= 1.0`; N concurrent
/// one-process-per-card executors read `~N`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroupCoresBusy {
    /// Executors that contributed a window (the process-group size).
    pub executors: usize,
    /// Executors that consumed CPU in the window.
    pub busy_executors: usize,
    /// The aggregated `utime + stime` delta, in nanoseconds.
    pub cpu_ns: u128,
    /// The longest pass wall in the group, in nanoseconds.
    pub wall_ns: u128,
    /// The aggregate itself: `cpu_ns / wall_ns`.
    pub cores_busy: f64,
}

impl GroupCoresBusy {
    /// The judged token: `parallel` when the aggregate is computable, strictly
    /// above the serial ceiling, and at least [`MIN_PARALLEL_EXECUTORS`] executors
    /// were busy; `serial` when a multi-card group fell at or below the ceiling
    /// (or used a single executor); `unmeasured` when nothing could be read; and
    /// `none` for the single-card exemption (the rule is about multi-card work).
    pub fn judge(&self, cards: u8) -> &'static str {
        judge_host_parallel(cards, self)
    }

    /// The named witness line the lane log carries for the judge script.
    pub fn line(&self, cards: u8) -> String {
        format!(
            "mimo26f-p5d5-cores-busy-group detail=cards={} executors={} busy={} cpu_ns={} \
             wall_ns={} cores_busy={:.3} ceiling={:.1} judge={}",
            cards,
            self.executors,
            self.busy_executors,
            self.cpu_ns,
            self.wall_ns,
            self.cores_busy,
            SERIAL_CEILING_CORES_BUSY,
            self.judge(cards)
        )
    }
}

/// The process-group aggregate over explicit executor windows.
///
/// An empty group, a zero longest wall, or a non-finite sum is a **named
/// refusal** -- the aggregate cannot be computed, and "cannot compute" must never
/// read as a silent pass.
pub fn aggregate_group_cpu(windows: &[PassCpuWindow]) -> DpAttnResult<GroupCoresBusy> {
    if windows.is_empty() {
        return Err(named(
            "the process-group pass_cores_busy aggregate cannot be computed: the group has \
             no executor window (missing pids); an unmeasured group never \
             passes"
                .to_string(),
        ));
    }
    let wall_ns = windows.iter().map(|w| w.wall_ns).max().unwrap_or(0);
    if wall_ns == 0 {
        return Err(named(
            "the process-group pass_cores_busy aggregate cannot be computed: the longest \
             pass wall is zero".to_string(),
        ));
    }
    let cpu_ns: u128 = windows.iter().map(|w| w.cpu_ns).sum();
    let busy_executors = windows.iter().filter(|w| w.cpu_ns > 0).count();
    let cores_busy = cpu_ns as f64 / wall_ns as f64;
    if !cores_busy.is_finite() {
        return Err(named(
            "the process-group pass_cores_busy aggregate is not finite".to_string(),
        ));
    }
    Ok(GroupCoresBusy {
        executors: windows.len(),
        busy_executors,
        cpu_ns,
        wall_ns,
        cores_busy,
    })
}

/// One rank's self-reported pass numbers, as printed on its
/// `mimo26f-phase-time summary` line: `pass_cores_busy` and `pass_ms`.
///
/// These are the numbers the lane-log recomputation uses, and they exclude
/// startup and binding **by construction**: the child's pass clock opens when
/// its pass opens, not when the process starts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankPassReading {
    pub cores_busy: f64,
    pub pass_ms: f64,
}

/// Parse one rendered `mimo26f-phase-time summary` line into its
/// [`RankPassReading`]. `None` when either field is missing or unreadable, so a
/// truncated line cannot be silently counted as zero.
pub fn parse_rank_pass_reading(line: &str) -> Option<RankPassReading> {
    if !line.starts_with("mimo26f-phase-time summary") {
        return None;
    }
    let cores_busy: f64 = parse_field(line, "pass_cores_busy=")?.parse().ok()?;
    let pass_ms: f64 = parse_field(line, "pass_ms=")?.parse().ok()?;
    if !(cores_busy.is_finite() && cores_busy >= 0.0) || !(pass_ms.is_finite() && pass_ms >= 0.0) {
        return None;
    }
    Some(RankPassReading {
        cores_busy,
        pass_ms,
    })
}

/// The process-group aggregate recomputed from the per-rank printed numbers:
/// `sum_i(cores_busy_i * pass_wall_i) / max_i(pass_wall_i)`, with
/// `cpu_i = cores_busy_i * pass_wall_i`. An empty set, a zero longest wall, or a
/// non-finite result is a named refusal.
pub fn aggregate_rank_readings(readings: &[RankPassReading]) -> DpAttnResult<GroupCoresBusy> {
    if readings.is_empty() {
        return Err(named(
            "the process-group pass_cores_busy aggregate cannot be computed from the lane \
             log: no rank printed a pass reading".to_string(),
        ));
    }
    let wall_ms = readings
        .iter()
        .map(|r| r.pass_ms)
        .fold(0.0_f64, f64::max);
    if !(wall_ms.is_finite() && wall_ms > 0.0) {
        return Err(named(
            "the process-group pass_cores_busy aggregate cannot be computed from the lane \
             log: the longest printed pass wall is zero or non-finite"
                .to_string(),
        ));
    }
    let cpu_ns: u128 = readings
        .iter()
        .map(|r| (r.cores_busy * r.pass_ms * 1e6) as u128)
        .sum();
    let busy_executors = readings.iter().filter(|r| r.cores_busy > 0.0).count();
    let wall_ns = (wall_ms * 1e6) as u128;
    if wall_ns == 0 {
        return Err(named(
            "the process-group pass_cores_busy aggregate cannot be computed from the lane \
             log: the longest printed pass wall rounds to zero".to_string(),
        ));
    }
    let cores_busy = cpu_ns as f64 / wall_ns as f64;
    if !cores_busy.is_finite() {
        return Err(named(
            "the process-group pass_cores_busy aggregate recomputed from the lane log is \
             not finite"
                .to_string(),
        ));
    }
    Ok(GroupCoresBusy {
        executors: readings.len(),
        busy_executors,
        cpu_ns,
        wall_ns,
        cores_busy,
    })
}

/// The judged token for a group reading.
///
/// `cards <= 1` is the documented exemption (the rule is about multi-card
/// tests), so a single-card lane stays `judge=none` and the new judgement never
/// fires on it.
pub fn judge_host_parallel(cards: u8, group: &GroupCoresBusy) -> &'static str {
    if cards <= 1 {
        return "none";
    }
    if group.executors == 0 || group.wall_ns == 0 || !group.cores_busy.is_finite() {
        return "unmeasured";
    }
    if group.cores_busy > SERIAL_CEILING_CORES_BUSY
        && group.busy_executors >= MIN_PARALLEL_EXECUTORS
    {
        return "parallel";
    }
    "serial"
}

/// The gate form of [`judge_host_parallel`]: `parallel` and the single-card
/// exemption pass; `serial`, a single-executor multi-card lane, and an
/// uncomputable aggregate are **named refusals**, never a silent pass.
pub fn check_host_parallel_judgement(cards: u8, group: &GroupCoresBusy) -> DpAttnResult<&'static str> {
    match judge_host_parallel(cards, group) {
        "parallel" => Ok("parallel"),
        "none" => Ok("none"),
        "unmeasured" => Err(named(format!(
            "the {cards}-card lane's process-group pass_cores_busy aggregate cannot be \
             computed (executors={}, wall_ns={}); an unmeasured multi-card host pass must \
             not pass silently",
            group.executors, group.wall_ns
        ))),
        _ => {
            if group.busy_executors < MIN_PARALLEL_EXECUTORS {
                Err(named(format!(
                    "the {cards}-card lane's host pass ran on {} busy executor(s); the only \
                     parallel tier is one process per card, so at least \
                     {MIN_PARALLEL_EXECUTORS} executor processes must be busy \
                     (pass_cores_busy={:.3})",
                    group.busy_executors, group.cores_busy
                )))
            } else {
                Err(named(format!(
                    "the {cards}-card lane serialised its host pass: process-group \
                     pass_cores_busy={:.3} is not above the serial ceiling {:.1}",
                    group.cores_busy, SERIAL_CEILING_CORES_BUSY
                )))
            }
        }
    }
}

/// A live sampling window over the process group's `/proc/<pid>/stat`
/// readings.
///
/// The window is bounded by construction: `start` samples every executor pid
/// immediately after the launcher has spawned the whole group (the latest
/// instant before any child's pass can start), and `finish` samples again after
/// the group has been reaped. Startup and binding are therefore charged to
/// **both** the numerator and the denominator of the same executor, and because
/// binding is single-threaded that cannot lift a one-executor group above the
/// ceiling; the exact startup-excluded view is each rank's printed
/// [`RankPassReading`], which the lane-log recomputation uses instead. The
/// `/proc` window is the external cross-check that does not trust the child's
/// own line.
#[derive(Debug)]
pub struct HostParallelWindow {
    started: Instant,
    samples: Vec<(u32, u128)>,
}

impl HostParallelWindow {
    /// Sample every executor pid. An empty pid list or an unreadable stat is a
    /// named refusal, so a missing pid cannot be read as a zero-CPU executor.
    pub fn start(pids: &[u32]) -> DpAttnResult<Self> {
        if pids.is_empty() {
            return Err(named(
                "the process-group cores-busy window has no executor pid to sample".to_string(),
            ));
        }
        let mut samples = Vec::with_capacity(pids.len());
        for &pid in pids {
            let cpu_ns = process_cpu_ns_of(pid).ok_or_else(|| {
                named(format!(
                    "the process-group cores-busy window cannot read /proc/{pid}/stat"
                ))
            })?;
            samples.push((pid, cpu_ns));
        }
        Ok(Self {
            started: Instant::now(),
            samples,
        })
    }

    /// Sample every pid again and aggregate over the launcher-observed window.
    ///
    /// The pids must not have been reaped yet: a reaped process has no
    /// `/proc/<pid>/stat`, so the reading would vanish. [`LauncherRun::wait_measured`]
    /// samples at the right edge (after each child's stdout closed, before it is
    /// reaped) through [`Self::finish_with`].
    pub fn finish(self) -> DpAttnResult<GroupCoresBusy> {
        let mut ends = Vec::with_capacity(self.samples.len());
        for (pid, _) in &self.samples {
            ends.push(process_cpu_ns_of(*pid).ok_or_else(|| {
                named(format!(
                    "the process-group cores-busy window cannot re-read /proc/{pid}/stat \
                     (was the process reaped before the window closed?)"
                ))
            })?);
        }
        self.finish_with(&ends)
    }

    /// Finish from explicit end readings, aligned to the start-sample order. A
    /// length mismatch is a named refusal, so a missing executor cannot be
    /// dropped from the aggregate.
    pub fn finish_with(self, ends: &[u128]) -> DpAttnResult<GroupCoresBusy> {
        if ends.len() != self.samples.len() {
            return Err(named(format!(
                "the process-group cores-busy window has {} start sample(s) but {} end \
                 reading(s)",
                self.samples.len(),
                ends.len()
            )));
        }
        let wall_ns = self.started.elapsed().as_nanos();
        let mut windows = Vec::with_capacity(self.samples.len());
        for ((pid, cpu0), cpu1) in self.samples.iter().zip(ends) {
            windows.push(PassCpuWindow {
                pid: *pid,
                cpu_ns: cpu1.saturating_sub(*cpu0),
                wall_ns,
            });
        }
        aggregate_group_cpu(&windows)
    }
}

impl LauncherRun {
    /// Open the B6 `/proc` sampling window over this group's pids, immediately
    /// after the whole group was spawned.
    pub fn begin_pass_window(&self) -> DpAttnResult<HostParallelWindow> {
        HostParallelWindow::start(&self.pids())
    }

    /// Wait for the group **and** measure its process-group aggregate: each child's
    /// stdout is drained, its final `/proc/<pid>/stat` is sampled while it is
    /// still a zombie (before it is reaped), and the window is closed once the
    /// whole group has exited. A child that dies fails the run by name before any
    /// aggregate is reported.
    pub fn wait_measured(self, window: HostParallelWindow) -> DpAttnResult<(LaneLog, GroupCoresBusy)> {
        let (log, group) = self.wait_impl(Some(window))?;
        let group = group.ok_or_else(|| {
            named("the measured launcher wait lost its process-group window".to_string())
        })?;
        Ok((log, group))
    }
}

impl LaneLog {
    /// Every rank's printed pass reading, in plan order. A line that looks like a
    /// summary but does not parse is dropped from the set, which makes the
    /// aggregate smaller (more conservative) rather than silently larger.
    pub fn rank_pass_readings(&self) -> Vec<RankPassReading> {
        self.lines()
            .into_iter()
            .filter_map(parse_rank_pass_reading)
            .collect()
    }

    /// The process-group aggregate recomputed from this lane log's
    /// printed per-rank numbers. A lane that printed no usable reading is a named
    /// refusal.
    pub fn group_pass_cores_busy(&self) -> DpAttnResult<GroupCoresBusy> {
        aggregate_rank_readings(&self.rank_pass_readings())
    }

    /// The judged group witness line for this lane log, with
    /// the launcher's card count and the `judge=` token.
    pub fn group_cores_busy_line(&self) -> DpAttnResult<String> {
        let group = self.group_pass_cores_busy()?;
        Ok(group.line(self.cards()))
    }

    /// The lane's `mimo26f-phase-time summary` line with its `pass_cores_busy`
    /// swapped for the process-group aggregate and its judge token set by the
    /// process-group judgement -- the literal wiring of the `pass_cores_busy`
    /// line's `judge=`.
    ///
    /// One rank's summary line supplies the phase split; the reading and the
    /// token come from the whole group. A lane with no summary line, or with no
    /// usable printed reading, is a named refusal.
    pub fn judged_summary_line(&self) -> DpAttnResult<String> {
        let group = self.group_pass_cores_busy()?;
        let judge = judge_host_parallel(self.cards(), &group);
        let base = self
            .lines()
            .into_iter()
            .find(|line| line.starts_with("mimo26f-phase-time summary "))
            .ok_or_else(|| {
                named(
                    "the lane log carries no mimo26f-phase-time summary line to judge".to_string(),
                )
            })?;
        let mut parts: Vec<String> = base.split_whitespace().map(str::to_string).collect();
        for part in parts.iter_mut() {
            if part.starts_with("pass_cores_busy=") {
                *part = format!("pass_cores_busy={:.3}", group.cores_busy);
            }
        }
        match parts.last_mut() {
            Some(last) if last.starts_with("judge=") => *last = format!("judge={judge}"),
            _ => {
                return Err(named(
                    "the lane's summary line carries no trailing judge token".to_string(),
                ))
            }
        }
        Ok(parts.join(" "))
    }
}

/// B7: the DP-attention arm's **pre-allocation** KV gate.
///
/// Builds the per-rank KV / indexer-K byte ledger for the same [`RankPlan`] B6
/// judges and refuses the whole arm -- before any rank allocates an arena -- when
/// any bound rank would exceed its device, host or total tier budget. The returned
/// ledger is the arm's witness source: install it on each body with
/// [`RankExecutionBody::install_kv_ledger`] and render
/// [`PerRankKvLedger::line`] per rank.
pub fn arm_dp_attention_kv(
    plan: &RankPlan,
    own: &crate::dp_attn::ReqOwnership,
    cfg: &KvConfig,
    requests: &[RequestKv],
    budget: RankTierBudget,
    policy: SpillPolicy,
) -> DpAttnResult<PerRankKvLedger> {
    PerRankKvLedger::build(plan, own, cfg, requests, budget, policy)
}

/// B7: the **real** per-rank KV / indexer-K byte computation, replacing B5's named
/// refusal.
///
/// Returns the rank's whole KV footprint (`kv_bytes + indexer_k_bytes`) from the
/// ledger row, never a global total divided by the card count. A rank outside the
/// ledger's rank set is refused by name. Callers that need the split, the row
/// counts or the per-layer detail use [`PerRankKvLedger::row`].
pub fn per_rank_kv_bytes(ledger: &PerRankKvLedger, rank: u8) -> DpAttnResult<u64> {
    Ok(ledger.row(rank)?.total_bytes())
}

/// The child half of the launcher protocol: what one card's process does with the
/// rank binding the launcher handed it.
///
/// The worker binds its rank from the environment ([`RankBinding::from_worker_env`],
/// the launcher's only rank source), runs that card's owned attention (B3) and
/// owned top-k (B4) through a [`RankExecutionBody`] inside `run`, and echoes the
/// `RankAttentionRun::line()` / `RankTopkRun::line()` evidence to stdout so the
/// launcher's [`LaneLog`] carries it into the lane log. A worker started without
/// the binding is refused by name rather than defaulting to a rank.
pub fn worker_main<F>(run: F) -> DpAttnResult<()>
where
    F: FnOnce(RankBinding) -> DpAttnResult<Vec<String>>,
{
    let binding = RankBinding::from_worker_env()?;
    let mut out = std::io::stdout();
    worker_main_with(&mut out, binding, run)
}

/// [`worker_main`] with an explicit binding and writer: the sandbox-testable form.
/// The body runs once and its evidence lines are written in order; a body that
/// produced no line is a named refusal, so a worker cannot exit green with an
/// empty lane-log block.
pub fn worker_main_with<W, F>(out: &mut W, binding: RankBinding, run: F) -> DpAttnResult<()>
where
    W: Write,
    F: FnOnce(RankBinding) -> DpAttnResult<Vec<String>>,
{
    let lines = run(binding)?;
    if lines.is_empty() {
        return Err(named(format!(
            "rank {} worker produced no evidence line",
            binding.rank()
        )));
    }
    for line in &lines {
        writeln!(out, "{line}")
            .map_err(|e| named(format!("rank {} worker stdout failed: {e}", binding.rank())))?;
    }
    Ok(())
}
