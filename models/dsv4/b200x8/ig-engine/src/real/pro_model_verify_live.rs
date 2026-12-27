//! R2 D-3b: a live decode episode on the MTP verify graph.
//!
//! Same transaction as the B32 live episode without the device future: each
//! replay's completion is exchanged and committed on every owner before the
//! next plan is staged. Degenerate mode (no drafts, MTP planner off): every
//! span is one row, lane 1 stays empty and lane 0 carries the decode.
use super::*;

/// Rows of a verify span and lanes of the verify graph.
const LANES: usize = crate::pro_schedule::MTP_VERIFY_LANES;

fn early_commit() -> bool {
    static EARLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EARLY.get_or_init(|| std::env::var("IG_PRO_VERIFY_EARLY_COMMIT").as_deref() == Ok("1"))
}

/// R2 E-20 (`IG_PRO_VERIFY_REPORT_AFTER_LAUNCH=1`, with the early commit): in
/// a continuation this rank launches the next step before it reports the
/// completed one and reads the coordinator's receipt, so both overlap the
/// replay. The event order the coordinator sees is unchanged.
fn report_after_launch() -> bool {
    static AFTER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AFTER.get_or_init(|| std::env::var("IG_PRO_VERIFY_REPORT_AFTER_LAUNCH").as_deref() == Ok("1"))
}

/// Profiling only (`IG_PRO_VERIFY_HOST_TIMING=1`): per-step host phase wall
/// times of the verify episodes, accumulated across episodes and summarized
/// every 100 steps on every rank.
#[derive(Default, Clone, Copy)]
struct HostTotals {
    steps: u64,
    phases: [f64; 8],
}

thread_local! {
    static HOST_TOTALS: std::cell::Cell<HostTotals> = const { std::cell::Cell::new(HostTotals { steps: 0, phases: [0.0; 8] }) };
}

#[derive(Default)]
struct HostTiming {
    enabled: bool,
    owner: usize,
    steps: u64,
    /// [replay + readback, completion, exchange completed, commit + journal,
    ///  exchange committed + prepare, prepare replay, exchange prepared, stage]
    phases: [f64; 8],
    clock: Option<std::time::Instant>,
}

impl HostTiming {
    fn new(owner: usize) -> Self {
        Self { enabled: std::env::var("IG_PRO_VERIFY_HOST_TIMING").as_deref() == Ok("1"), owner, ..Self::default() }
    }

    fn start(&mut self) {
        if self.enabled {
            self.clock = Some(std::time::Instant::now());
        }
    }

    fn mark(&mut self, phase: usize) {
        if let Some(clock) = self.clock.as_mut() {
            let now = std::time::Instant::now();
            self.phases[phase] += (now - *clock).as_secs_f64() * 1e3;
            *clock = now;
        }
    }

    fn step(&mut self) {
        if !self.enabled {
            return;
        }
        let mut totals = HOST_TOTALS.with(|cell| cell.get());
        totals.steps += 1;
        for (total, phase) in totals.phases.iter_mut().zip(&mut self.phases) {
            *total += *phase;
            *phase = 0.0;
        }
        HOST_TOTALS.with(|cell| cell.set(totals));
        if totals.steps % 100 == 0 {
            let names = ["replay_readback", "completion", "exchange_completed", "commit_journal",
                "exchange_committed", "prepare_replay", "exchange_prepared", "stage"];
            let mut per_step: serde_json::Map<String, serde_json::Value> = names.iter().zip(totals.phases)
                .map(|(name, total)| (name.to_string(), json!(total / totals.steps as f64))).collect();
            let launch = crate::real::pro_model::b32_graph::GRAPH_LAUNCH_NS.with(|cell| cell.get());
            per_step.insert("graph_launch".into(), json!(launch as f64 / 1e6 / totals.steps as f64));
            eprintln!("PRO_VERIFY_HOST_TIMING {}", json!({"owner": self.owner, "steps": totals.steps, "per_step_ms": per_step}));
        }
    }
}

/// Profiling only (`IG_PRO_EPISODE_TIMING=1`): host wall ms of one verify
/// episode's start (up to its first replay) and of its eager handoff, one
/// line per episode on every rank.
struct EpisodeTiming {
    clock: Option<std::time::Instant>,
    parts: Vec<(&'static str, f64)>,
}

impl EpisodeTiming {
    fn new() -> Self {
        let enabled = std::env::var("IG_PRO_EPISODE_TIMING").as_deref() == Ok("1");
        Self { clock: enabled.then(std::time::Instant::now), parts: Vec::new() }
    }

    fn enabled(&self) -> bool {
        self.clock.is_some()
    }

    fn mark(&mut self, part: &'static str) {
        if let Some(clock) = self.clock.as_mut() {
            let now = std::time::Instant::now();
            self.parts.push((part, (now - *clock).as_secs_f64() * 1e3));
            *clock = now;
        }
    }

    fn emit(&self, owner: usize, slots: usize, replays: usize) {
        if self.enabled() {
            let parts: serde_json::Map<String, serde_json::Value> =
                self.parts.iter().map(|(name, ms)| (name.to_string(), json!(ms))).collect();
            eprintln!("PRO_VERIFY_EPISODE_TIMING {}", json!({"owner": owner, "slots": slots, "replays": replays, "ms": parts}));
        }
    }
}

impl ProModel {
    pub(super) fn run_slot_verify_live_epoch(
        &mut self,
        id: StepId,
        arm_before_replay: bool,
        mut exchange: impl FnMut(B32WitnessEvent<'_>) -> Result<B32WitnessCommand>,
    ) -> Result<()> {
        let mut episode = EpisodeTiming::new();
        self.reseed_prepared_b32_raw(id)?;
        episode.mark("start_reseed");
        let first = self.slot_epoch.as_ref().and_then(|state| state.prepared.as_ref())
            .ok_or("Pro MTP verify live start lost its prepared plan")?;
        let reuse = self.b32_journal_buffers.take();
        let mut journal = B32LiveJournal::new(self, &first.plan, self.rank.rank(), reuse)?;
        episode.mark("start_journal");
        if episode.enabled() {
            let (free, _) = ig_kernels::mem_info(self.owner.device)?;
            episode.parts.push(("free_mib", free as f64 / 1048576.0));
        }
        self.packed_backend.as_mut().ok_or("Pro MTP verify packed backend is absent")?.graph_raw_state = true;
        let (mut state, first) = self.begin_b32_graph_witness(id, true)?;
        // A long plan runs the long verify graph; the episode keeps that geometry.
        let geometry = super::super::b32_graph::plan_geometry(&first);
        let mut bucket = self.verify_bucket_slot(geometry).take().ok_or("Pro MTP verify graph is not resident")?;
        episode.mark("start_begin");
        let slots = journal.slots.len();
        let mut replays_seen = 0;
        let owner = self.rank.rank();
        let context = self.geometry_context(geometry);
        let mtp = super::super::nextn::mtp_enabled() && self.nextn.is_some();
        // R2 D-3d: the verify graph carries the accept and NextN draft.
        let device_nextn = mtp && bucket.has_nextn();
        let result = (|| -> Result<(StepId, Vec<[Vec<CompressionResumeRow>; 2]>)> {
            let packed = state.packed.as_mut().ok_or("Pro MTP verify episode pages are absent")?;
            packed.pages.mark_dispatched(id)?;
            let mut plan = first;
            let mut replays = 1;
            let mut rows = {
                let backend = self.packed_backend.as_mut().ok_or("Pro MTP verify packed backend is absent")?;
                unsafe { bucket.stage(&backend.runtime, &mut backend.layers, backend.nextn_layer.as_mut().filter(|_| device_nextn),
                    &packed.pages, &plan, owner, self.tp_head.as_mut().map(|head| head.penalty_state()))? }
            };
            episode.mark("start_stage");
            if arm_before_replay
                && !matches!(exchange(B32WitnessEvent::Armed(id))?, B32WitnessCommand::Launch(step) if step == id)
            {
                return Err("Pro MTP verify release differs from its prepared step".into());
            }
            let mut timing = HostTiming::new(owner);
            timing.start();
            episode.mark("start_armed");
            // R3 online expert balance: the prefill run before this decode episode has ended on
            // every rank; all of them are here before their first replay.
            if let Some(runtime) = self.packed_experts.as_mut() {
                runtime.balance_step(false, &self.transport)?;
            }
            crate::real::pro_megamoe_runtime::ensure_decode_layout()?;
            let mut replay = unsafe { bucket.replay()? };
            timing.mark(0);
            episode.mark("start_replay");
            // R2 D-5 O-5b: this step's packet lets this rank continue past it;
            // `continued` marks a plan this rank built itself (its other ranks'
            // batches are shapes only, so only this rank's commit is checked).
            let mut continuing = false;
            let mut continued = false;
            // What the next continuation vacates (from the grant), and
            // this rank's vacated spans not yet retired (pages and slot still held).
            let mut vacate_next: Vec<(usize, SlotId)> = Vec::new();
            let mut vacated: Vec<(RequestId, SlotId)> = Vec::new();
            // A receipt's retirements, applied once the step in flight
            // with it has drained (the pages retire nothing while a step is pending).
            let mut receipt_retire: Vec<(RequestId, SlotId)> = Vec::new();
            loop {
                // R2 D-3c: with MTP the NextN layer extends next drafts from
                // this replay (eager, every owner: MegaMoE and the TP head are
                // collectives); otherwise lane 0 alone carries the decode.
                // R2 D-3d: the verify graph already drafted on the device.
                let lanes = replay.lanes;
                let drafts = match (&replay.nextn, mtp) {
                    (Some(nextn), true) => device_drafts(&plan, owner, &lanes, nextn)?,
                    (None, true) => self.verify_nextn_drafts(&bucket, &plan, owner, &rows, &lanes, &packed.pages,
                        &mut state.sample_pairs)?,
                    (_, false) => Vec::new(),
                };
                let mut local = if mtp {
                    verify_slot_completion(&plan, owner, &lanes, &drafts)?
                } else {
                    graph_slot_completion(&plan, owner, lanes[0])?
                };
                if mtp {
                    reject_grammar_drafts(&plan.ranks[owner], &mut local, &lanes)?;
                }
                // P2.1c: the sampling variant drew the sampled spans' rows (accept,
                // drafts and tokens already follow the draws): check the draws and
                // add the logprobs of the committed tokens.
                let graph_step = bucket.sampling_step();
                if graph_step {
                    graph_logprobs(&mut bucket, &plan.ranks[owner], &mut local)?;
                    graph_commit_penalties(&mut bucket, &plan.ranks[owner], &local)?;
                }
                // Device sampling: the other sampled spans (all without the stage,
                // those whose logits the request edits with it) draw from the bonus lane's logits, projected
                // again by every rank (the decision reads the common plan).
                if plan.ranks.iter().any(|batch| batch.sampling.iter().flatten()
                    .any(|sampling| !graph_step || !super::super::device_sampling::graph_handles(sampling)))
                {
                    self.sample_verify_bonus(&bucket, &plan, owner, &mut local, graph_step)?;
                }
                if mtp {
                    self.rewind_rejected_nextn(&plan, &local)?;
                }
                if let Some(state) = replay.device_state.as_ref() {
                    check_device_state(&plan, &local, state)?;
                }
                // The long prefix cache: room for every resident's next steps, reported with
                // this completion (the serving layer ends the episode without it).
                packed.note_long_room()?;
                packed.note_kv_used();
                timing.mark(1);
                // R2 D-3e (`IG_PRO_VERIFY_EARLY_COMMIT=1`): report the completion and
                // commit it locally while the coordinator plans; the eight-owner
                // commit read afterwards must carry this rank's completion unchanged.
                // `done`: the eight-owner commit once read (`None` inside while
                // pending, `Some(None)` for a receipt-only commit).
                let mut done: Option<Option<Box<[RankCompletion; DP_OWNERS]>>> = None;
                // R2 E-20: a continuation reports this step after the next launch.
                let defer_report = continuing && early_commit() && report_after_launch();
                if !early_commit() {
                    done = Some(match exchange(B32WitnessEvent::Completed(&local))? {
                        B32WitnessCommand::Commit(all) => own_or_all_commit(&plan, &local, all, continued)?,
                        B32WitnessCommand::CommitOwn => None,
                        _ => return Err("Pro MTP verify requires eight completions before the next step".into()),
                    });
                } else if !defer_report
                    && !matches!(exchange(B32WitnessEvent::Drained(&local))?, B32WitnessCommand::Pending)
                {
                    return Err("Pro MTP verify early commit expects no reply to its completion".into());
                }
                timing.mark(2);
                let index_rows = stage_verify_index_rows(&mut journal.slots, &plan, &local)?;
                // R2 E-5: without the BF16 shadow no handoff reads the journal rows.
                if !index_rows.is_empty() && !crate::real::pro_block_attention::c4_no_shadow() {
                    if queued_journal() {
                        // R2 D-4a-4: ordered before the next replay on origin; drained at handoff.
                        let table = &mut journal.tables[journal.next_table];
                        unsafe { bucket.append_c4_journal_queued(&mut journal.index, &index_rows, table)? };
                        journal.next_table ^= 1;
                        journal.queued = true;
                    } else {
                        bucket.append_c4_journal(&mut journal.index, &index_rows)?;
                    }
                }
                let mut live_rows = verify_committed_rows(&packed.pages, &plan, &local)?;
                packed.pages.commit_drained(&local)?;
                retire_vacated(&mut state.slots, packed, &mut vacated, &std::mem::take(&mut receipt_retire))?;
                advance_verify_slot_cursors(&mut state.slots, &plan, &local);
                timing.mark(3);
                if continuing {
                    // R2 D-5 O-5b: the coordinator proved the successor is this
                    // step's two-row continuation; run it now and read the
                    // coordinator's receipt of it after its replay.
                    if replays >= B32_LIVE_MAX_REPLAYS || done.is_some() {
                        return Err("Pro MTP verify continuation exceeds its episode or lost its early commit".into());
                    }
                    let vacate = std::mem::take(&mut vacate_next);
                    let next = Arc::new(continuation_plan(&plan, &local, owner, &vacate)?);
                    // This rank's vacated spans leave the cohort now; their pages and
                    // slot stay until their retirement arrives.
                    let leaving = vacate_spans(&plan.ranks[owner], owner, &vacate, &mut journal.slots, &mut live_rows)?;
                    prepare_verify_replay(&state.slots, &mut packed.pages, packed.prefix_cache.as_mut(), &plan, None, &local, &next, owner, context,
                        &leaving, geometry, true)?;
                    vacated.extend(leaving);
                    state.last_step = next.id.ordinal;
                    timing.mark(5);
                    packed.pages.mark_dispatched(next.id)?;
                    rows = {
                        let backend = self.packed_backend.as_mut().ok_or("Pro MTP verify packed backend is absent")?;
                        unsafe { bucket.stage(&backend.runtime, &mut backend.layers, backend.nextn_layer.as_mut().filter(|_| device_nextn),
                            &packed.pages, &next, owner, self.tp_head.as_mut().map(|head| head.penalty_state()))? }
                    };
                    timing.mark(7);
                    timing.step();
                    let receipt = if defer_report {
                        unsafe { bucket.launch()? };
                        timing.mark(0);
                        if !matches!(exchange(B32WitnessEvent::Drained(&local))?, B32WitnessCommand::Pending) {
                            return Err("Pro MTP verify early commit expects no reply to its completion".into());
                        }
                        timing.mark(2);
                        let receipt = exchange(B32WitnessEvent::AwaitReceipt { step: next.id, batch: &next.ranks[owner] })?;
                        timing.mark(4);
                        replay = unsafe { bucket.collect()? };
                        timing.mark(0);
                        receipt
                    } else {
                        crate::real::pro_megamoe_runtime::ensure_decode_layout()?;
                        replay = unsafe { bucket.replay()? };
                        timing.mark(0);
                        exchange(B32WitnessEvent::AwaitReceipt { step: next.id, batch: &next.ranks[owner] })?
                    };
                    replays += 1;
                    let masks;
                    (continuing, masks) = match receipt {
                        B32WitnessCommand::Receipt { continue_next, vacate, retire, masks } => {
                            // The continuation just replayed is still pending in the pages:
                            // its predecessor's retirements wait for its commit above.
                            receipt_retire.extend(retire);
                            vacate_next = vacate;
                            (continue_next, masks)
                        }
                        _ => return Err("Pro MTP verify continuation expects the coordinator's receipt".into()),
                    };
                    // D3: the continued step's grammar spans draw under its receipt's masks.
                    plan = with_receipt_masks(next, owner, masks)?;
                    continued = true;
                    continue;
                }
                let done = match done {
                    Some(all) => all,
                    None => {
                        let all = match exchange(B32WitnessEvent::AwaitCommit(plan.id))? {
                            B32WitnessCommand::Commit(all) => own_or_all_commit(&plan, &local, all, continued)?,
                            B32WitnessCommand::CommitOwn => None,
                            _ => return Err("Pro MTP verify requires eight completions before the next step".into()),
                        };
                        timing.mark(2);
                        all
                    }
                };
                // R2 E-4 F5a: finished spans retire inside the episode.
                let mut command = exchange(B32WitnessEvent::Committed(plan.id))?;
                let mut retired = Vec::new();
                while let B32WitnessCommand::Retire(retiring) = command {
                    // Spans vacated by an earlier continuation retire first.
                    let (earlier, current): (Vec<_>, Vec<_>) = retiring.iter().copied()
                        .partition(|pair| vacated.contains(pair));
                    retire_vacated(&mut state.slots, packed, &mut vacated, &earlier)?;
                    if !current.is_empty() {
                        retire_verify_spans(&mut state.slots, packed, &mut journal.slots, &mut live_rows,
                            &plan.ranks[owner], &current)?;
                    }
                    retired.extend(retiring);
                    command = exchange(B32WitnessEvent::Retired(plan.id))?;
                }
                let next = match command {
                    B32WitnessCommand::Prepare(next) if replays < B32_LIVE_MAX_REPLAYS => next,
                    B32WitnessCommand::FinishWithEagerHandoff => {
                        if !vacated.is_empty() {
                            return Err("Pro MTP verify episode ends with vacated spans not retired".into());
                        }
                        replays_seen = replays;
                        return Ok((plan.id, live_rows));
                    }
                    other => {
                        let name = match other {
                            B32WitnessCommand::Commit(_) => "commit",
                            B32WitnessCommand::Prepare(_) => "prepare (replay limit)",
                            B32WitnessCommand::PrepareOverlap(..) => "prepare_overlap",
                            B32WitnessCommand::Launch(_) => "launch",
                            B32WitnessCommand::LaunchWithFuture(..) => "launch_with_future",
                            B32WitnessCommand::CollectFuture(_) => "collect_future",
                            B32WitnessCommand::PrepareFutureContinuation(..) => "prepare_future_continuation",
                            B32WitnessCommand::ContinueFuture(..) => "continue_future",
                            B32WitnessCommand::Finish => "finish",
                            B32WitnessCommand::FinishWithEagerHandoff => "finish_with_eager_handoff",
                            B32WitnessCommand::Pending => "pending",
                            B32WitnessCommand::CommitOwn => "commit_own",
                            B32WitnessCommand::LaunchContinuing(..) => "launch_continuing",
                            B32WitnessCommand::Receipt { .. } => "receipt",
                            B32WitnessCommand::Retire(_) => "retire",
                        };
                        return Err(format!("Pro MTP verify expects a fresh plan or an eager handoff, not {name}").into());
                    }
                };
                timing.mark(4);
                prepare_verify_replay(&state.slots, &mut packed.pages, packed.prefix_cache.as_mut(), &plan, done.as_deref(), &local, &next, owner, context,
                    &retired, geometry, false)?;
                state.last_step = next.id.ordinal;
                continued = false;
                timing.mark(5);
                let launch = exchange(B32WitnessEvent::Prepared(next.id))?;
                timing.mark(6);
                packed.pages.mark_dispatched(next.id)?;
                continuing = match launch {
                    B32WitnessCommand::Launch(step) if step == next.id => false,
                    B32WitnessCommand::LaunchContinuing(step, vacate) if step == next.id => {
                        vacate_next = vacate;
                        true
                    }
                    _ => return Err("Pro MTP verify launch differs from the prepared step".into()),
                };
                rows = {
                    let backend = self.packed_backend.as_mut().ok_or("Pro MTP verify packed backend is absent")?;
                    unsafe { bucket.stage(&backend.runtime, &mut backend.layers, backend.nextn_layer.as_mut().filter(|_| device_nextn),
                        &packed.pages, &next, owner, self.tp_head.as_mut().map(|head| head.penalty_state()))? }
                };
                timing.mark(7);
                timing.step();
                crate::real::pro_megamoe_runtime::ensure_decode_layout()?;
                replay = unsafe { bucket.replay()? };
                timing.mark(0);
                replays += 1;
                plan = next;
            }
        })();
        let result = result.and_then(|(step, rows)| {
            episode.mark("episode");
            // B-1: recycle the many small eager restore temporaries; drain once.
            let pool = (std::env::var("IG_PRO_EAGER_POOL").as_deref() != Ok("0"))
                .then(ig_kernels::device_pool::enter);
            let relaxed = pool.is_some().then(ig_kernels::device_pool::relaxed);
            if journal.queued {
                bucket.drain_origin()?;
                journal.queued = false;
            }
            episode.mark("finish_drain");
            let mut split = [0.0; 3];
            journal.restore(self, step, rows, episode.enabled().then_some(&mut split))?;
            crate::real::pro_compressor::log_handoff("verify restore");
            for (part, ms) in ["finish_compressors", "finish_shadow", "finish_publish_free"].into_iter().zip(split) {
                episode.parts.push((part, ms));
            }
            episode.mark("finish_restore_total");
            if let Some(relaxed) = relaxed {
                relaxed.finish()?;
            }
            drop(pool);
            episode.mark("finish_relaxed");
            state.graph_owns_compression = false;
            let backend = self.packed_backend.as_mut().ok_or("Pro MTP verify packed backend is absent")?;
            bucket.park(step, &mut backend.layers)?;
            episode.mark("finish_park");
            Ok(())
        });
        match &result {
            Ok(()) => {
                bucket.streams_drain();
                episode.mark("finish_streams");
                episode.emit(owner, slots, replays_seen);
                *self.verify_bucket_slot(geometry) = Some(bucket);
            }
            Err(_) => {
                if let Some(backend) = self.packed_backend.as_mut() {
                    let _ = bucket.destroy(&mut backend.layers);
                }
            }
        }
        self.slot_epoch = Some(state);
        self.healthy = result.is_ok();
        result
    }
}

/// `IG_PRO_BONUS_FROM_GRAPH=1` (off when unset; `inferground serve` sets it from
/// `[scheduler] bonus_from_graph`, on by default): after a sampling replay, the
/// spans the graph's sampling stage leaves alone (grammar spans) draw from the
/// stage's FP32 head logits of this rank's 64 rows instead of a second TP8
/// projection of the same rows (two AllGathers, the head GEMM, a drain). The
/// draws are those of the projection when the two give the same logits.
/// `IG_PRO_BONUS_FROM_GRAPH_CHECK=N` (diagnostic, with the switch only):
/// every Nth such step also projects as before, compares the drawn rows'
/// logits byte for byte and commits the projection's draws.
/// Unset, empty or `0`: off. Anything else is refused.
fn bonus_from_graph() -> Result<(bool, u64)> {
    static SWITCH: std::sync::OnceLock<std::result::Result<(bool, u64), String>> = std::sync::OnceLock::new();
    let parsed = SWITCH.get_or_init(|| {
        let parsed = parse_bonus_from_graph(
            std::env::var("IG_PRO_BONUS_FROM_GRAPH").ok().as_deref(),
            std::env::var("IG_PRO_BONUS_FROM_GRAPH_CHECK").ok().as_deref(),
        );
        if let Ok((true, check)) = parsed {
            // One line per process, so a run can confirm the switch reached every worker.
            eprintln!("PRO_BONUS_FROM_GRAPH on check={check}");
        }
        parsed
    });
    parsed.clone().map_err(Into::into)
}

fn parse_bonus_from_graph(on: Option<&str>, check: Option<&str>) -> std::result::Result<(bool, u64), String> {
    let on = match on {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(text) => return Err(format!("IG_PRO_BONUS_FROM_GRAPH={text}: expected 0 or 1")),
    };
    let check = match check {
        None | Some("") => 0,
        Some(text) => text.parse::<u64>()
            .map_err(|_| format!("IG_PRO_BONUS_FROM_GRAPH_CHECK={text}: expected 0 or N >= 1"))?,
    };
    if check > 0 && !on {
        return Err("IG_PRO_BONUS_FROM_GRAPH_CHECK needs IG_PRO_BONUS_FROM_GRAPH=1".into());
    }
    Ok((on, check))
}

/// The bonus draws may read the graph's head logits: the replay was the
/// sampling variant, and no span of any rank asks for min-p (the stage's min-p
/// chain uses the logits as scratch). `sampling` is every span's sampling of
/// the common plan, so every rank decides alike (the projection it replaces is
/// a collective).
fn bonus_from_graph_eligible<'a>(
    sampling: impl IntoIterator<Item = &'a crate::pro_schedule::SpanSampling>, graph_step: bool,
) -> bool {
    graph_step && !sampling.into_iter().any(|sampling| sampling.min_p > 0.0)
}

/// Steps that drew bonus rows from the graph's head logits, and the checks.
static BONUS_GRAPH_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BONUS_GRAPH_CHECKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BONUS_GRAPH_ROWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BONUS_GRAPH_MISMATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl ProModel {
    /// Device sampling: replace the argmax of every span sampled with parameters
    /// by a draw from its bonus-lane logits. The replay's NextN head pass has
    /// overwritten the TP head buffers, so every rank (the plan is common)
    /// projects the bonus lane's head input again on the replay stream, a
    /// collective in the captured order, then draws its own rows. Steps
    /// without a sampled span skip this entirely. With
    /// `IG_PRO_BONUS_FROM_GRAPH=1` a sampling replay's bonus rows draw from the
    /// graph stage's FP32 head logits instead ([`bonus_from_graph`]).
    fn sample_verify_bonus(
        &mut self, bucket: &super::super::b32_graph::B32VerifyBucket, plan: &RankLocalStepPlan, owner: usize,
        local: &mut RankCompletion, graph_step: bool,
    ) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        const GRAPH_ROWS: usize = super::super::device_sampling::GRAPH_ROWS;
        let lane: Vec<Option<i32>> = local.sequences.iter().map(|done| done.sampled_token).collect();
        let picks = super::super::device_sampling::lane_picks(&plan.ranks[owner], &lane, graph_step)?;
        let input = bucket.bonus_head_input()?;
        let rows = input.rows;
        let (from_graph, check_every) = bonus_from_graph()?;
        let spans = plan.ranks.iter().flat_map(|batch| batch.sampling.iter().flatten());
        let graph_logits = if from_graph && bonus_from_graph_eligible(spans, graph_step) {
            if rows != GRAPH_ROWS {
                return Err("Pro verify bonus head rows differ from the graph's head pass".into());
            }
            bucket.drain_origin()?;
            Some(bucket.graph_head_logits()?)
        } else {
            None
        };
        let head = self.tp_head.as_mut().ok_or("Pro MTP verify sampling needs the TP8 head")?;
        let step = graph_logits.map(|_| BONUS_GRAPH_STEPS.fetch_add(1, Relaxed) + 1);
        let check = step.is_some_and(|step| check_every > 0 && step % check_every == 0);
        let drawn = match graph_logits {
            Some(logits) if !check => head.sample_f32_rows(logits, GRAPH_ROWS, &picks)?,
            _ => {
                let projected = unsafe { head.enqueue_graph_projection(&self.transport, input, bucket.origin().raw()) };
                let drained = bucket.drain_origin();
                projected?;
                drained?;
                if let (Some(logits), Some(step)) = (graph_logits.filter(|_| check), step) {
                    let differ = head.compare_projected_rows(rows * DP_OWNERS, owner * rows, logits, rows, &picks)?;
                    let checks = BONUS_GRAPH_CHECKS.fetch_add(1, Relaxed) + 1;
                    let compared = BONUS_GRAPH_ROWS.fetch_add(picks.len() as u64, Relaxed) + picks.len() as u64;
                    let mismatched = BONUS_GRAPH_MISMATCHES.fetch_add(differ.len() as u64, Relaxed) + differ.len() as u64;
                    if !differ.is_empty() && mismatched <= 64 {
                        eprintln!("PRO_BONUS_FROM_GRAPH_MISMATCH step={step} rows={differ:?}");
                    }
                    eprintln!("PRO_BONUS_FROM_GRAPH_CHECK steps={step} checked={checks} rows={compared} mismatched_rows={mismatched}");
                }
                head.sample_rows(rows * DP_OWNERS, owner * rows, rows, &picks)?
            }
        };
        if let Some(step) = step.filter(|step| step % 1024 == 0) {
            eprintln!("PRO_BONUS_FROM_GRAPH_STEPS {step}");
        }
        for (pick, drawn) in picks.iter().zip(drawn) {
            // D3: a grammar row repeats its drawn bonus as the next placeholder draft (the
            // planner keeps it only with `verify_continue_grammar`; its drafts never accept,
            // `reject_grammar_drafts`), so its next span has the two rows a continuation needs.
            let done = local.sequences.get_mut(pick.span).ok_or("Pro MTP verify sampled span is outside the completion")?;
            done.sampled_token = Some(drawn.token);
            done.draft = pick.sampling.grammar.then_some(drawn.token);
            done.logprobs = drawn.logprob.into_iter().collect();
        }
        Ok(())
    }
}

/// P2.1c: after a sampling-variant replay, the logprobs of each committed
/// token of the spans the variant drew that asked for them: commit j of span
/// i came from its row j (lane A row i, then its lane-B draft row).
fn graph_logprobs(
    bucket: &mut super::super::b32_graph::B32VerifyBucket, batch: &RankBatch, local: &mut RankCompletion,
) -> Result<()> {
    let mut wanted = Vec::new();
    let mut owners = Vec::new();
    let mut draft_row = 0;
    for (index, (span, done)) in batch.sequences.iter().zip(&local.sequences).enumerate() {
        let verify = span.tokens.len() >= 2;
        let sampling = batch.span_sampling(index).filter(|sampling| super::super::device_sampling::graph_handles(sampling));
        if let Some(top) = sampling.and_then(|sampling| sampling.top_logprobs) {
            let committed: Vec<i32> = done.accepted.iter().copied().chain(done.sampled_token).collect();
            for (commit, &token) in committed.iter().enumerate() {
                let row = match commit {
                    0 => index,
                    1 if verify => MAX_PLANNER_SLOTS_PER_OWNER + draft_row,
                    _ => return Err("Pro verify graph logprobs cover two-row spans".into()),
                };
                wanted.push((row, token, top));
                owners.push(index);
            }
        }
        if verify {
            draft_row += 1;
        }
    }
    let logprobs = bucket.graph_logprobs(&wanted)?;
    for (index, logprob) in owners.into_iter().zip(logprobs) {
        local.sequences[index].logprobs.push(logprob);
    }
    Ok(())
}

/// P2.1d: the tokens each penalized span committed in a sampling replay (its
/// accepted drafts, then its bonus) join the span's penalty state, in order.
fn graph_commit_penalties(
    bucket: &mut super::super::b32_graph::B32VerifyBucket, batch: &RankBatch, local: &RankCompletion,
) -> Result<()> {
    let commits = penalty_commits(batch, local)?;
    if commits.is_empty() {
        return Ok(());
    }
    bucket.graph_commit_penalties(&commits)
}

fn penalty_commits(batch: &RankBatch, local: &RankCompletion) -> Result<Vec<(i32, i32, f32, f32, f32)>> {
    if local.sequences.len() != batch.sequences.len() {
        return Err("Pro verify graph penalty commits differ from the batch".into());
    }
    let mut commits = Vec::new();
    for (index, (span, done)) in batch.sequences.iter().zip(&local.sequences).enumerate() {
        let Some(s) = batch.span_sampling(index).filter(|s| s.penalizes()) else { continue };
        if !super::super::device_sampling::graph_handles(s) {
            continue;
        }
        for token in done.accepted.iter().copied().chain(done.sampled_token) {
            commits.push((span.slot.index as i32, token, s.frequency_penalty, s.presence_penalty, s.repetition_penalty));
        }
    }
    Ok(commits)
}

/// R2 D-3d: the device drafts of one owner, after checking that the device
/// accept and next bonus equal the host's from the same argmax lanes.
fn device_drafts(
    plan: &RankLocalStepPlan,
    owner: usize,
    lanes: &[[Option<i32>; MAX_PLANNER_SLOTS_PER_OWNER]; LANES],
    nextn: &super::super::b32_graph::NextnReplay,
) -> Result<Vec<Option<i32>>> {
    let batch = &plan.ranks[owner];
    let host = super::super::b32_graph::host_accept(batch, lanes)?;
    for (index, &(accept, bonus)) in host.iter().enumerate() {
        if usize::from(nextn.accept[index]) != accept || nextn.next_bonus[index] != bonus {
            return Err(format!(
                "Pro MTP device accept differs from the host at span {index}: device ({}, {}), host ({accept}, {bonus})",
                nextn.accept[index], nextn.next_bonus[index],
            ).into());
        }
    }
    batch.sequences.iter().enumerate()
        .map(|(index, _)| nextn.drafts[index].map(Some).ok_or("Pro MTP device draft was absent".into()))
        .collect()
}

/// R2 D-3c: one owner's completion of a verify replay. Lane 0 holds every
/// span's bonus-row argmax, lane k every verify span's k-th draft-row argmax
/// in span order; a span accepts its drafts until the first one that differs
/// from the argmax of the row before it (R3 9.38).
fn verify_slot_completion(
    plan: &RankLocalStepPlan,
    owner: usize,
    lanes: &[[Option<i32>; MAX_PLANNER_SLOTS_PER_OWNER]; LANES],
    drafts: &[Option<i32>],
) -> Result<RankCompletion> {
    let batch = &plan.ranks[owner];
    if drafts.len() != batch.sequences.len() && !drafts.is_empty() {
        return Err("Pro MTP verify drafts differ from the owner's spans".into());
    }
    let accepts = super::super::b32_graph::host_accept(batch, lanes)?;
    let mut lane_rows = [0; LANES];
    let sequences = batch.sequences.iter().zip(accepts).enumerate().map(|(index, (span, (accepted, sampled)))| {
        for used in &mut lane_rows[..span.tokens.len()] {
            *used += 1;
        }
        SequenceCompletion { logprobs: Vec::new(),
            request: span.request,
            slot: span.slot,
            positions: span.positions.clone(),
            sampled_token: Some(sampled),
            accepted: batch.tokens[span.tokens.start + 1..span.tokens.start + 1 + accepted].to_vec(),
            draft: drafts.get(index).copied().flatten(),
        }
    }).collect::<Vec<_>>();
    if lanes.iter().zip(lane_rows).any(|(lane, used)| lane[used..].iter().any(Option::is_some)) {
        return Err("Pro MTP verify graph published a padded lane".into());
    }
    Ok(RankCompletion { step: plan.id, owner, sequences })
}

/// Slot cursors after a verify commit: each span keeps its accepted rows.
fn advance_verify_slot_cursors(slots: &mut [SlotCursor], plan: &RankLocalStepPlan, completion: &RankCompletion) {
    let phase = plan.rank_modes[completion.owner];
    for (sequence, span) in completion.sequences.iter().zip(&plan.ranks[completion.owner].sequences) {
        slots[sequence.slot.index] = SlotCursor {
            generation: sequence.slot.generation,
            request: Some(sequence.request),
            position: sequence.committed_end(span, phase),
        };
    }
}

/// The eager handoff window of every span at its committed end.
fn verify_committed_rows(
    pages: &PagedKv, plan: &RankLocalStepPlan, completion: &RankCompletion,
) -> Result<Vec<[Vec<CompressionResumeRow>; 2]>> {
    let phase = plan.rank_modes[completion.owner];
    pages.b32_decode_rows(plan.id)?.zip(&completion.sequences).map(|((span, map), done)| {
        let end = done.committed_end(span, phase);
        let collect = |pool| -> Result<Vec<_>> {
            Ok(map.b32_compression_commit_rows_at(pool, end)?.collect::<std::result::Result<_, _>>()?)
        };
        Ok([collect(CachePool::C4)?, collect(CachePool::C128)?])
    }).collect()
}

/// An eight-owner commit of `plan`. A plan this rank continued into itself
/// holds only shapes for the other ranks (the coordinator's receipt checked
/// them), so it checks this rank's completion and commits as receipt-only.
fn own_or_all_commit(
    plan: &RankLocalStepPlan, local: &RankCompletion, all: Box<[RankCompletion; DP_OWNERS]>, continued: bool,
) -> Result<Option<Box<[RankCompletion; DP_OWNERS]>>> {
    if continued {
        if all.get(local.owner) != Some(local) {
            return Err("Pro packed commit differs from this rank's drained completion".into());
        }
        return Ok(None);
    }
    validate_packed_commit(plan, local, &all)?;
    Ok(Some(all))
}

/// R2 D-5 O-5b: the verify step after `plan` on rank `owner`, as the planner
/// builds it (`complete_step` then `plan_rank`): the same spans at their
/// committed ends, each `[bonus, draft]`. The other ranks keep `plan`'s
/// batches, read only for their shapes; the coordinator's receipt checks
/// this rank's part against its own plan.
fn continuation_plan(
    plan: &RankLocalStepPlan, local: &RankCompletion, owner: usize, vacate: &[(usize, SlotId)],
) -> Result<RankLocalStepPlan> {
    let batch = &plan.ranks[owner];
    if plan.mode != RankLocalMode::Decode || local.owner != owner || local.step != plan.id
        || local.sequences.len() != batch.sequences.len()
    {
        return Err("Pro MTP verify continuation needs this rank's decode completion".into());
    }
    // With `verify_continue_sampled` the planner grants a plain sampled
    // request (no grammar, penalties, logit bias or logprobs) a continuation: the
    // verify graph drew its rows on the device (P2.1c), and `done.sampled_token` is
    // that draw. Anything else sampled still never continues.
    // D3: a grammar request whose mask is its only edit continues too (`verify_continue_grammar`);
    // its rows draw after the replay under the masks of the continued step's receipt.
    if batch.sampling.iter().flatten()
        .any(|sampling| !sampling.grammar_only() && (sampling.top_logprobs.is_some() || sampling.edits_logits()))
    {
        return Err("Pro MTP verify continuation carries a sampled span the graph does not draw alone".into());
    }
    let vacated = |rank: usize, slot: SlotId| vacate.iter().any(|&(o, s)| o == rank && s == slot);
    if vacate.iter().any(|&(o, s)| o >= DP_OWNERS || !plan.ranks[o].sequences.iter().any(|span| span.slot == s)) {
        return Err("Pro MTP verify continuation vacates a slot outside its producer".into());
    }
    let mut own = RankBatch::default();
    for (index, (span, done)) in batch.sequences.iter().zip(&local.sequences).enumerate() {
        if done.request != span.request || done.slot != span.slot {
            return Err("Pro MTP verify continuation needs the same two-row spans".into());
        }
        // A vacated (finishing) span leaves the continuation.
        if vacated(owner, span.slot) {
            continue;
        }
        let (Some(bonus), Some(draft)) = (done.sampled_token, done.draft) else {
            return Err("Pro MTP verify continuation lacks a bonus or NextN draft".into());
        };
        if span.tokens.len() != 2 {
            return Err("Pro MTP verify continuation needs the same two-row spans".into());
        }
        if !batch.sampling.is_empty() {
            own.sampling.push(batch.sampling.get(index).cloned().flatten().map(without_mask));
        }
        let start = done.committed_end(span, Some(Phase::Decode));
        let offset = own.tokens.len();
        own.tokens.extend([bonus, draft]);
        own.sequences.push(crate::pro_schedule::SequenceSpan {
            request: span.request, slot: span.slot, tokens: offset..offset + 2, positions: start..start + 2, sample: true,
        });
    }
    if !own.sampling.is_empty() && own.sampling.iter().all(Option::is_none) {
        own.sampling.clear();
    }
    // The other ranks' batches are read for their shapes only; their vacated spans
    // leave them too, so the shapes are the coordinator's.
    let mut ranks: [RankBatch; DP_OWNERS] = std::array::from_fn(|rank| without_vacated(&plan.ranks[rank], |slot| vacated(rank, slot)));
    ranks[owner] = own;
    // The producer's masks are spent: a continued step's come with its receipt.
    for batch in &mut ranks {
        for sampling in batch.sampling.iter_mut().flatten() {
            sampling.mask = None;
        }
    }
    // As the planner plans it: a rank left without spans has no phase, and the global
    // token offsets follow the ranks' token counts (unchanged when nothing is vacated).
    let rank_modes = std::array::from_fn(|rank| plan.rank_modes[rank].filter(|_| !ranks[rank].sequences.is_empty()));
    let global_token_offsets = crate::pro_schedule::global_token_offsets(&ranks);
    if ranks.iter().all(|batch| batch.sequences.is_empty()) {
        return Err("Pro MTP verify continuation vacates every span".into());
    }
    Ok(RankLocalStepPlan {
        id: StepId { epoch: plan.id.epoch, ordinal: plan.id.ordinal.checked_add(1).ok_or("Pro step counter exhausted")? },
        mode: plan.mode,
        rank_modes,
        ranks,
        global_token_offsets,
    })
}

/// `sampling` without its token mask.
fn without_mask(sampling: crate::pro_schedule::SpanSampling) -> crate::pro_schedule::SpanSampling {
    crate::pro_schedule::SpanSampling { mask: None, ..sampling }
}

/// D3: a grammar request's verify span (`verify_continue_grammar` plans `[bonus,
/// placeholder]`) never accepts its placeholder: the completion keeps the bonus row
/// alone, whose token (lane 0's argmax here) the masked draw after the replay replaces.
fn reject_grammar_drafts(
    batch: &RankBatch, local: &mut RankCompletion, lanes: &[[Option<i32>; MAX_PLANNER_SLOTS_PER_OWNER]; LANES],
) -> Result<()> {
    for (index, (span, done)) in batch.sequences.iter().zip(&mut local.sequences).enumerate() {
        if span.tokens.len() == 2 && batch.span_sampling(index).is_some_and(|sampling| sampling.grammar) {
            done.accepted.clear();
            done.sampled_token = Some(lanes[0].get(index).copied().flatten()
                .ok_or("Pro MTP verify grammar span lacks its bonus argmax")?);
            done.draft = None;
        }
    }
    Ok(())
}

/// D3: the continued step `next` (this rank built it without masks) with the token masks
/// its receipt carries for this rank, one entry per entry of the batch's `sampling`:
/// every grammar span takes one, no other span does.
fn with_receipt_masks(
    next: Arc<RankLocalStepPlan>, owner: usize, masks: Vec<Option<String>>,
) -> Result<Arc<RankLocalStepPlan>> {
    let batch = &next.ranks[owner];
    if !batch.sampling.iter().flatten().any(|sampling| sampling.grammar) {
        if masks.iter().any(Option::is_some) {
            return Err("Pro MTP verify receipt carries masks for a step without a grammar span".into());
        }
        return Ok(next);
    }
    if masks.len() != batch.sampling.len() {
        return Err("Pro MTP verify receipt masks differ from the continued step's spans".into());
    }
    // The plan is this rank's own (built for this continuation); a shared one is copied.
    let mut owned = Arc::try_unwrap(next).unwrap_or_else(|shared| RankLocalStepPlan {
        id: shared.id,
        mode: shared.mode,
        rank_modes: shared.rank_modes,
        ranks: std::array::from_fn(|rank| without_vacated(&shared.ranks[rank], |_| false)),
        global_token_offsets: shared.global_token_offsets,
    });
    for (sampling, mask) in owned.ranks[owner].sampling.iter_mut().zip(masks) {
        match (sampling.as_mut(), mask) {
            (Some(sampling), Some(mask)) if sampling.grammar => sampling.mask = Some(mask),
            (Some(sampling), None) if !sampling.grammar => {}
            (None, None) => {}
            _ => return Err("Pro MTP verify receipt masks differ from the continued step's grammar spans".into()),
        }
    }
    Ok(Arc::new(owned))
}

/// `batch` less the spans whose slot `vacated` names (tokens re-packed in order).
fn without_vacated(batch: &RankBatch, vacated: impl Fn(SlotId) -> bool) -> RankBatch {
    if !batch.sequences.iter().any(|span| vacated(span.slot)) {
        return RankBatch { tokens: batch.tokens.clone(), sequences: batch.sequences.clone(), sampling: batch.sampling.clone() };
    }
    let mut out = RankBatch::default();
    for (index, span) in batch.sequences.iter().enumerate() {
        if vacated(span.slot) {
            continue;
        }
        let offset = out.tokens.len();
        out.tokens.extend_from_slice(&batch.tokens[span.tokens.clone()]);
        out.sequences.push(crate::pro_schedule::SequenceSpan { tokens: offset..offset + span.tokens.len(), ..span.clone() });
        if !batch.sampling.is_empty() {
            out.sampling.push(batch.sampling.get(index).cloned().flatten());
        }
    }
    if out.sampling.iter().all(Option::is_none) {
        out.sampling.clear();
    }
    out
}

/// Whether `next` can replay in an episode of `geometry`. A plan the coordinator sent shows
/// every rank's positions and must have that geometry. In a plan this rank continued itself
/// (`continued`) the other ranks' spans keep the positions of the last plan the coordinator
/// sent: spans that have passed the short context since then still look short, and once this
/// rank's own long spans and the ones that were long in that plan have left, the whole plan
/// does. There the coordinator's grant decides (`ProScheduler::continuation_keeps_geometry`
/// reads every rank's current positions), and this rank checks its own spans, which are
/// current: none may pass the short context in a short episode. A short span is at home in
/// either geometry.
fn keeps_episode_geometry(
    next: &RankLocalStepPlan, owner: usize, geometry: crate::real::pro_packed_attention::AttentionGeometry, continued: bool,
) -> bool {
    use crate::real::pro_packed_attention::AttentionGeometry;
    if !continued {
        return super::super::b32_graph::plan_geometry(next) == geometry;
    }
    geometry == AttentionGeometry::Long
        || next.ranks[owner].sequences.iter().all(|span| span.positions.end <= crate::pro_geometry::SHORT_MAX_CONTEXT)
}

/// The next verify plan keeps the same requests, starts at each committed
/// end, and feeds back the committed bonus token and the NextN draft.
/// `continued`: this rank built `next` itself ([`continuation_plan`]).
#[allow(clippy::too_many_arguments)]
fn prepare_verify_replay(
    slots: &[SlotCursor],
    pages: &mut PagedKv,
    cache: Option<&mut crate::pro_prefix_cache::ProPrefixCache>,
    committed: &RankLocalStepPlan,
    done: Option<&[RankCompletion; DP_OWNERS]>,
    local: &RankCompletion,
    next: &RankLocalStepPlan,
    owner: usize,
    context: usize,
    retired: &[(RequestId, SlotId)],
    geometry: crate::real::pro_packed_attention::AttentionGeometry,
    continued: bool,
) -> Result<()> {
    // R2 D-3e: a receipt-only commit checks this rank; every rank checks its own.
    let own = [owner];
    let all: Vec<usize> = (0..DP_OWNERS).collect();
    let checked: &[usize] = if done.is_some() { &all } else { &own };
    let contiguous = checked.iter().map(|&rank| {
            let completed = done.map_or(local, |all| &all[rank]);
            ((((&next.ranks[rank], completed), &committed.ranks[rank]), &committed.rank_modes[rank]), rank)
        })
        .all(|((((batch, completed), prior), phase), rank)| {
            if completed.sequences.len() != prior.sequences.len() {
                return false;
            }
            // R2 E-4 F5a: the committed spans in order, less the retired ones:
            // this rank's own retirements exactly; another rank's are its own
            // check, so here they may only drop spans.
            let mut kept = completed.sequences.iter().zip(&prior.sequences).filter(|(prev, _)| {
                rank != owner || !retired.iter().any(|&(request, slot)| prev.request == request && prev.slot == slot)
            });
            let mut matched = 0;
            for span in &batch.sequences {
                let found = kept.by_ref().find(|(prev, _)| prev.request == span.request || !episode_retire_enabled());
                let Some((prev, prior_span)) = found else { return false };
                if !(span.request == prev.request && span.slot == prev.slot
                    && span.positions.start == prev.committed_end(prior_span, *phase)
                    && Some(batch.tokens[span.tokens.start]) == prev.sampled_token
                    && (span.tokens.len() == 1 || Some(batch.tokens[span.tokens.start + 1]) == prev.draft))
                {
                    return false;
                }
                matched += 1;
            }
            let dropped = completed.sequences.len() - matched;
            let own_dropped = if rank == owner { retired.len() } else { 0 };
            dropped == own_dropped || (rank != owner && episode_retire_enabled())
        });
    if !super::super::b32_graph::verify_plan_eligible(next, context)
        || !keeps_episode_geometry(next, owner, geometry, continued)
        || next.id.epoch != committed.id.epoch || next.id.ordinal <= committed.id.ordinal || !contiguous
    {
        return Err("Pro MTP verify replay requires the same requests at their committed ends, tokens and drafts".into());
    }
    rank_local_sizes(next, committed.id.epoch, context, MAX_PLANNER_SLOTS_PER_OWNER,
        MAX_PLANNER_SLOTS_PER_OWNER, FULL_PREFILL_PROMPT)?;
    for span in &next.ranks[owner].sequences {
        if slots[span.slot.index].check(span.request, span.slot, span.positions.start, Phase::Decode)? {
            return Err("Pro MTP verify replay cannot open a fresh slot".into());
        }
    }
    super::packed_slots::prepare_continuation(pages, cache, next)
}

/// R2 E-4 F5a: retire finished spans of the committed step inside the live
/// verify episode: free their pages and slot, and drop them from the journal
/// cohort and the handoff rows, which follow the committed plan's span order.
fn retire_verify_spans(
    slots: &mut [SlotCursor],
    packed: &mut super::packed_slots::PackedEpoch,
    cohort: &mut Vec<B32LiveSlot>,
    rows: &mut Vec<[Vec<CompressionResumeRow>; 2]>,
    batch: &RankBatch,
    retiring: &[(RequestId, SlotId)],
) -> Result<()> {
    // The cohort is the committed plan's spans less those already retired.
    let mut spans = batch.sequences.iter();
    if !episode_retire_enabled() || retiring.is_empty() || cohort.len() != rows.len()
        || !cohort.iter().all(|live| spans.any(|span| span.request == live.request && span.slot == live.slot))
    {
        return Err("Pro MTP verify retirement needs R2_PRO_EPISODE_RETIRE=1 and the committed cohort".into());
    }
    for &(request, slot) in retiring {
        let index = cohort.iter().position(|live| live.request == request && live.slot == slot)
            .ok_or("Pro MTP verify retirement is not a live span of this episode")?;
        let cursor = slots.get_mut(slot.index).ok_or("Pro slot retirement index invalid")?;
        if cursor.generation != slot.generation || cursor.request != Some(request) {
            return Err("Pro MTP verify retirement identity differs".into());
        }
        // Form B: with the prefix cache the pages go to the tree.
        packed.retire_request(request, slot)?;
        cursor.request = None;
        cohort.remove(index);
        rows.remove(index);
    }
    Ok(())
}

/// This rank's spans of the committed `batch` that the continuation
/// vacates leave the journal cohort and the handoff rows (which follow the cohort);
/// returns their (request, slot) for the replay check and the later retirement.
fn vacate_spans(
    batch: &RankBatch,
    owner: usize,
    vacate: &[(usize, SlotId)],
    cohort: &mut Vec<B32LiveSlot>,
    rows: &mut Vec<[Vec<CompressionResumeRow>; 2]>,
) -> Result<Vec<(RequestId, SlotId)>> {
    let mut leaving = Vec::new();
    for &(_, slot) in vacate.iter().filter(|(rank, _)| *rank == owner) {
        let span = batch.sequences.iter().find(|span| span.slot == slot)
            .ok_or("Pro MTP verify continuation vacates a span outside the committed step")?;
        if cohort.len() != rows.len() {
            return Err("Pro MTP verify vacate needs the committed cohort".into());
        }
        let index = cohort.iter().position(|live| live.request == span.request && live.slot == slot)
            .ok_or("Pro MTP verify vacate is not a live span of this episode")?;
        cohort.remove(index);
        rows.remove(index);
        leaving.push((span.request, slot));
    }
    Ok(leaving)
}

/// Retire spans an earlier continuation vacated: free their pages
/// and slot (they left the cohort when vacated).
fn retire_vacated(
    slots: &mut [SlotCursor],
    packed: &mut super::packed_slots::PackedEpoch,
    vacated: &mut Vec<(RequestId, SlotId)>,
    retiring: &[(RequestId, SlotId)],
) -> Result<()> {
    for &(request, slot) in retiring {
        let index = vacated.iter().position(|&pair| pair == (request, slot))
            .ok_or("Pro MTP verify retirement in a receipt names a span no continuation vacated")?;
        let cursor = slots.get_mut(slot.index).ok_or("Pro slot retirement index invalid")?;
        if cursor.generation != slot.generation || cursor.request != Some(request) {
            return Err("Pro MTP verify retirement identity differs".into());
        }
        packed.retire_request(request, slot)?;
        cursor.request = None;
        vacated.remove(index);
    }
    Ok(())
}

impl ProModel {
    /// R2 D-3c: the NextN draft of every local span after a verify replay.
    /// Row inputs are the target argmax and the replay's pre-head residual
    /// rows in token order; the draft comes from row `accept_len - 1`.
    #[allow(clippy::too_many_arguments)]
    fn verify_nextn_drafts(
        &mut self,
        bucket: &super::super::b32_graph::B32VerifyBucket,
        plan: &RankLocalStepPlan,
        owner: usize,
        rows: &super::super::verify::VerifyRows,
        lanes: &[[Option<i32>; MAX_PLANNER_SLOTS_PER_OWNER]; LANES],
        pages: &PagedKv,
        pairs: &mut DeviceBuf,
    ) -> Result<Vec<Option<i32>>> {
        let batch = &plan.ranks[owner];
        let head = tp_head::HeadRows::from_plan(plan, self.rank)?;
        let count = rows.rows();
        let mut argmax = vec![0; count];
        let mut residual = Vec::with_capacity(count);
        let final_residual = bucket.final_residual()?;
        let lane_bytes = MAX_PLANNER_SLOTS_PER_OWNER * HC_ROW_BYTES;
        let mut placed: Vec<Option<ProBf16Activation>> = (0..count).map(|_| None).collect();
        for lane in 0..LANES {
            for (index, &row) in rows.order[lane].iter().enumerate() {
                argmax[row] = lanes[lane][index].ok_or("Pro MTP verify lane sample was absent")?;
                let mut data = allocate(&self.owner, HC_ROW_BYTES)?;
                ig_kernels::copy_d2d_async(&mut data, 0, final_residual.buffer(), lane * lane_bytes + index * HC_ROW_BYTES, HC_ROW_BYTES)?;
                placed[row] = Some(ProBf16Activation { data, rows: 1, cols: HC_COLS, owner: self.owner.child() });
            }
        }
        ig_kernels::sync_per_thread()?;
        for row in placed {
            residual.push(row.ok_or("Pro MTP verify row has no residual")?);
        }
        let accept: Vec<usize> = super::super::b32_graph::host_accept(batch, lanes)?
            .into_iter().map(|(accepted, _)| accepted + 1).collect();
        let drafts = self.nextn_decode_drafts(plan.id, rows, &argmax, &mut residual, &accept, &head, pages, pairs)?;
        Ok(drafts.into_iter().map(Some).collect())
    }

    /// The NextN cursor of a verify span drops its rejected draft rows.
    fn rewind_rejected_nextn(&mut self, plan: &RankLocalStepPlan, local: &RankCompletion) -> Result<()> {
        let Some(nextn) = self.nextn.as_mut() else { return Ok(()) };
        for (done, span) in local.sequences.iter().zip(&plan.ranks[local.owner].sequences) {
            if span.tokens.len() >= 2 && done.accepted.len() + 1 < span.tokens.len() {
                let attention = nextn.block.wide_packed_slot_mut(span.slot.index)?;
                if attention.next_position() == span.positions.end {
                    attention.rewind_to(span.positions.start + done.accepted.len() + 1)?;
                }
            }
        }
        Ok(())
    }
}

/// C4 journal rows completed by a verify commit: a window ends at position q
/// when q is a multiple of 4 within the committed rows; the bonus row
/// (lane 0) completes q = start + 1, draft row k (lane k) q = start + k + 1.
fn stage_verify_index_rows(
    slots: &mut [B32LiveSlot], plan: &RankLocalStepPlan, completion: &RankCompletion,
) -> Result<Vec<(usize, usize, usize)>> {
    let batch = &plan.ranks[completion.owner];
    let phase = plan.rank_modes[completion.owner];
    if slots.len() != completion.sequences.len() {
        return Err("Pro MTP verify journal cohort differs".into());
    }
    let mut rows = Vec::new();
    // Rows the earlier spans hold in each lane (lane k has the spans of more than k rows).
    let mut lane_rows = [0; LANES];
    for ((slot, done), span) in slots.iter_mut().zip(&completion.sequences).zip(&batch.sequences) {
        if done.request != slot.request || done.slot != slot.slot || span.positions.start != slot.cursor {
            return Err("Pro MTP verify journal request, generation or cursor differs".into());
        }
        let end = done.committed_end(span, phase);
        if end - slot.first > B32_LIVE_MAX_REPLAYS {
            return Err("Pro MTP verify journal exceeds its window capacity".into());
        }
        for q in slot.cursor + 1..=end {
            if q.is_multiple_of(4) {
                let lane = q - 1 - slot.cursor;
                rows.push((lane, lane_rows[lane], slot.slot.index * LIVE_C4_WINDOWS + q / 4 - slot.first / 4 - 1));
            }
        }
        for used in &mut lane_rows[..span.tokens.len()] {
            *used += 1;
        }
        slot.cursor = end;
    }
    Ok(rows)
}

/// R2 D-4a-4: queue the verify C4 journal copies on origin instead of
/// draining per row (`IG_PRO_VERIFY_QUEUED_JOURNAL=0` keeps the drained copy).
fn queued_journal() -> bool {
    std::env::var("IG_PRO_VERIFY_QUEUED_JOURNAL").as_deref() != Ok("0")
}

thread_local! {
    /// R2 D-5 O-1: (checked steps, skipped non-uniform steps).
    static DEVICE_STATE_CHECKS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// R2 D-5 O-1: the device step state of a uniform step (every span two
/// tokens, slot `i` = span `i`) equals the host commit: each slot's new
/// length is the span's committed end and its bonus the sampled token.
fn check_device_state(
    plan: &RankLocalStepPlan, local: &RankCompletion, state: &super::super::b32_graph::DeviceStateReplay,
) -> Result<()> {
    let batch = &plan.ranks[local.owner];
    let phase = plan.rank_modes[local.owner];
    // The device step state is SGLang's two-row accept chain (wider spans: R3 9.38 W2).
    let uniform = LANES == 2 && batch.sequences.iter().all(|span| span.tokens.len() == 2);
    let (mut checked, mut skipped) = DEVICE_STATE_CHECKS.with(|cell| cell.get());
    if uniform {
        if state.new_seq_lens.len() != batch.sequences.len() || state.bonus.len() != batch.sequences.len() {
            return Err("Pro verify device state covers a different span count".into());
        }
        for (index, (span, done)) in batch.sequences.iter().zip(&local.sequences).enumerate() {
            // D3: a grammar span's bonus is the masked draw after the replay and its
            // placeholder never accepts; the device state holds the plain argmax chain.
            if batch.span_sampling(index).is_some_and(|sampling| sampling.grammar) {
                continue;
            }
            let end = done.committed_end(span, phase) as i64;
            if state.new_seq_lens[index] != end || Some(state.bonus[index]) != done.sampled_token {
                return Err(format!(
                    "Pro verify device state differs at span {index}: device ({}, {}), host ({end}, {:?})",
                    state.new_seq_lens[index], state.bonus[index], done.sampled_token,
                ).into());
            }
        }
        checked += 1;
    } else {
        skipped += 1;
    }
    DEVICE_STATE_CHECKS.with(|cell| cell.set((checked, skipped)));
    if (checked + skipped) % 200 == 0 {
        eprintln!("PRO_VERIFY_DEVICE_STATE {}", json!({"owner": local.owner, "checked": checked, "skipped": skipped}));
    }
    Ok(())
}

#[cfg(test)]
mod continuation_tests {
    use super::*;
    use crate::pro_schedule::{Config, ProScheduler, SequenceCompletion, SpanSampling};

    fn completions(plan: &RankLocalStepPlan, rows: &[(i32, i32, Vec<i32>)]) -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            step: plan.id,
            owner,
            sequences: plan.ranks[owner].sequences.iter().zip(rows).map(|(span, (token, draft, accepted))| {
                SequenceCompletion { logprobs: Vec::new(), request: span.request, slot: span.slot,
                    positions: span.positions.clone(), sampled_token: Some(*token), accepted: accepted.clone(),
                    draft: Some(*draft) }
            }).collect(),
        })
    }

    /// The continuation of a verify step with a plain sampled span, as this
    /// rank builds it, is the step the planner plans after granting it: same id,
    /// spans, positions, `[bonus, draft]` tokens and per-span sampling. A span that
    /// asks for logprobs still refuses a continuation.
    #[test]
    fn a_sampled_continuation_is_the_planners_next_step() {
        let config = Config { slots_per_owner: 2, max_waiting_per_owner: 2, max_context: 64, prefill_tokens_per_owner: 8 };
        let mut scheduler = ProScheduler::new(config, 7).unwrap();
        scheduler.enable_mtp().unwrap();
        scheduler.enable_sampled_drafts().unwrap();
        scheduler.enable_verify_continue_sampled().unwrap();
        let hot = SpanSampling { temperature: 0.7, top_k: 40, top_p: 0.9, min_p: 0.0, seed: 17, top_logprobs: None,
                                 ..SpanSampling::default() };
        scheduler.submit_sampled(0, vec![1, 2, 3, 4], 16, &[], 0, Some(hot.clone())).unwrap();
        scheduler.submit_sampled(0, vec![5, 6, 7, 8], 16, &[], 0, None).unwrap();
        let prefill = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        scheduler.mark_dispatched(prefill.id).unwrap();
        scheduler.complete_step(prefill.id, &completions(&prefill, &[(10, 11, vec![]), (20, 21, vec![])])).unwrap();
        let verify = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        assert!(verify.ranks[0].has_sampling() && verify.ranks[0].sequences.iter().all(|span| span.tokens.len() == 2));
        scheduler.mark_dispatched(verify.id).unwrap();
        assert!(scheduler.verify_continuation(verify.id).unwrap());
        // The sampled span rejects its draft, the greedy one accepts it.
        let done = completions(&verify, &[(30, 31, vec![]), (40, 41, vec![21])]);
        let continued = continuation_plan(&verify, &done[0], 0, &[]).unwrap();
        scheduler.complete_step(verify.id, &done).unwrap();
        let planned = scheduler.prepare_rank_local_step([false; DP_OWNERS]).unwrap().unwrap();
        assert_eq!(continued.id, planned.id);
        assert_eq!(continued.ranks[0], planned.ranks[0]);
        assert_eq!(continued.ranks[0].sampling, vec![Some(hot.clone()), None]);
        // Logprobs are not drawn by the graph alone: no continuation is built.
        let mut asking: RankLocalStepPlan = serde_json::from_value(serde_json::to_value(&*verify).unwrap()).unwrap();
        asking.ranks[0].sampling[0] = Some(SpanSampling { top_logprobs: Some(1), ..hot });
        assert!(continuation_plan(&asking, &done[0], 0, &[]).is_err());
    }

    /// Near its length limit a request keeps its two-row span and the
    /// continuation; one that reaches the limit in the producer finishes there (Length)
    /// and rides the continuation as `finishing`, which this rank builds exactly as the
    /// planner plans it.
    #[test]
    fn a_continuation_near_the_length_limit_is_the_planners_next_step() {
        let config = Config { slots_per_owner: 2, max_waiting_per_owner: 2, max_context: 64, prefill_tokens_per_owner: 8 };
        let planner = |near_max: bool| {
            let mut scheduler = ProScheduler::new(config, 7).unwrap();
            scheduler.enable_mtp().unwrap();
            if near_max {
                scheduler.enable_verify_continue_near_max().unwrap();
            }
            scheduler.submit(0, vec![1, 2, 3, 4], 3).unwrap();
            scheduler.submit(0, vec![5, 6, 7, 8], 16).unwrap();
            let prefill = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
            scheduler.mark_dispatched(prefill.id).unwrap();
            scheduler.complete_step(prefill.id, &completions(&prefill, &[(10, 11, vec![]), (20, 21, vec![])])).unwrap();
            let verify = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
            scheduler.mark_dispatched(verify.id).unwrap();
            (scheduler, verify)
        };
        let (mut off, verify) = planner(false);
        assert!(!off.verify_continuation(verify.id).unwrap());
        assert_eq!(off.continuation_blockers(verify.id).unwrap(), ["near_max_output"]);
        let (mut scheduler, verify) = planner(true);
        assert!(scheduler.verify_continuation(verify.id).unwrap());
        // The first request accepts its draft and its bonus reaches the limit (3 tokens).
        let done = completions(&verify, &[(30, 31, vec![11]), (40, 41, vec![])]);
        let continued = continuation_plan(&verify, &done[0], 0, &[]).unwrap();
        let events = scheduler.complete_step(verify.id, &done).unwrap();
        let first = events.iter().filter(|event| event.request == verify.ranks[0].sequences[0].request).collect::<Vec<_>>();
        assert_eq!(first.iter().map(|event| event.token).collect::<Vec<_>>(), [Some(11), Some(30)]);
        assert_eq!(first.last().unwrap().finish, Some(crate::pro_schedule::Finish::Length));
        let planned = scheduler.prepare_rank_local_step([false; DP_OWNERS]).unwrap().unwrap();
        assert_eq!(continued.id, planned.id);
        assert_eq!(continued.ranks[0], planned.ranks[0]);
        assert!(planned.ranks[0].sequences.iter().all(|span| span.tokens.len() == 2));
    }

    /// D3: with `verify_continue_grammar` a grammar request decodes on `[bonus,
    /// placeholder]` spans and keeps the continuation; the rank's continuation (built
    /// without masks, also from a masked producer) is the planner's next step; the planner
    /// refuses a grammar completion that accepts its placeholder or does not repeat its
    /// bonus; the receipt's masks fill the grammar spans and nothing else. Without the
    /// switch the grammar span is one row and ends the continuation.
    #[test]
    fn a_grammar_continuation_is_the_planners_next_step() {
        let config = Config { slots_per_owner: 2, max_waiting_per_owner: 2, max_context: 64, prefill_tokens_per_owner: 8 };
        let grammar = SpanSampling { grammar: true, ..SpanSampling::default() };
        let planner = |on: bool| {
            let mut scheduler = ProScheduler::new(config, 7).unwrap();
            scheduler.enable_mtp().unwrap();
            scheduler.enable_sampled_drafts().unwrap();
            scheduler.enable_verify_continue_sampled().unwrap();
            if on {
                scheduler.enable_verify_continue_grammar().unwrap();
            }
            scheduler.submit_sampled(0, vec![1, 2, 3, 4], 16, &[], 0, Some(grammar.clone())).unwrap();
            scheduler.submit_sampled(0, vec![5, 6, 7, 8], 16, &[], 0, None).unwrap();
            let prefill = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
            scheduler.mark_dispatched(prefill.id).unwrap();
            scheduler.complete_step(prefill.id, &completions(&prefill, &[(10, 11, vec![]), (20, 21, vec![])])).unwrap();
            let verify = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
            scheduler.mark_dispatched(verify.id).unwrap();
            (scheduler, verify)
        };
        let (mut off, verify) = planner(false);
        assert_eq!(verify.ranks[0].sequences[0].tokens.len(), 1, "no draft for a grammar request");
        assert_eq!(off.continuation_blockers(verify.id).unwrap(), ["sampling", "span_shape"]);
        assert!(!off.verify_continuation(verify.id).unwrap());

        let (mut scheduler, verify) = planner(true);
        assert!(verify.ranks[0].sequences.iter().all(|span| span.tokens.len() == 2));
        assert_eq!(verify.ranks[0].sampling, vec![Some(grammar.clone()), None]);
        assert!(scheduler.continuation_blockers(verify.id).unwrap().is_empty());
        assert!(scheduler.verify_continuation(verify.id).unwrap());

        // The device accepted the grammar span's placeholder on the plain argmax (lane 0
        // row 0 is its draft 11); the rank rejects it and keeps lane 0's token as the bonus.
        let mut lanes = [[None; MAX_PLANNER_SLOTS_PER_OWNER]; LANES];
        lanes[0][0] = Some(11);
        lanes[0][1] = Some(44);
        lanes[1][0] = Some(55);
        lanes[1][1] = Some(66);
        let mut local = verify_slot_completion(&verify, 0, &lanes, &[Some(77), Some(88)]).unwrap();
        assert_eq!((local.sequences[0].accepted.clone(), local.sequences[0].sampled_token), (vec![11], Some(55)));
        reject_grammar_drafts(&verify.ranks[0], &mut local, &lanes).unwrap();
        assert_eq!((local.sequences[0].accepted.clone(), local.sequences[0].sampled_token, local.sequences[0].draft),
                   (vec![], Some(11), None));
        assert_eq!((local.sequences[1].accepted.clone(), local.sequences[1].draft), (vec![], Some(88)), "greedy untouched");
        // Its masked draw: the bonus row at the position after the bonus.
        let picks = super::super::device_sampling::lane_picks(&verify.ranks[0], &[Some(11), Some(44)], true).unwrap();
        assert_eq!(picks.iter().map(|pick| (pick.span, pick.position)).collect::<Vec<_>>(),
                   [(0, verify.ranks[0].sequences[0].positions.start as u64 + 1)]);

        // The planner refuses a placeholder accepted or not repeating the bonus.
        for bad in [(30, 30, vec![11]), (30, 31, vec![])] {
            let (mut fresh, verify) = planner(true);
            assert!(fresh.verify_continuation(verify.id).unwrap());
            let refused = fresh.complete_step(verify.id, &completions(&verify, &[bad.clone(), (40, 41, vec![21])]));
            assert!(matches!(refused, Err(crate::pro_schedule::ScheduleError::InvalidCompletion)), "{bad:?}");
        }

        // The drawn bonus 30 repeats as the placeholder; the greedy span accepts its draft.
        let done = completions(&verify, &[(30, 30, vec![]), (40, 41, vec![21])]);
        let continued = continuation_plan(&verify, &done[0], 0, &[]).unwrap();
        let mut masked: RankLocalStepPlan = serde_json::from_value(serde_json::to_value(&*verify).unwrap()).unwrap();
        let mask = crate::pro_schedule::encode_mask(&vec![u32::MAX; crate::pro_schedule::MASK_WORDS]);
        masked.ranks[0].sampling[0].as_mut().unwrap().mask = Some(mask.clone());
        assert_eq!(continuation_plan(&masked, &done[0], 0, &[]).unwrap(), continued, "a producer's masks are spent");
        scheduler.complete_step(verify.id, &done).unwrap();
        let planned = scheduler.prepare_rank_local_step([false; DP_OWNERS]).unwrap().unwrap();
        assert_eq!(continued.id, planned.id);
        assert_eq!(continued.ranks[0], planned.ranks[0]);
        let first = &planned.ranks[0].sequences[0];
        assert_eq!(&planned.ranks[0].tokens[first.tokens.clone()], &[30, 30]);

        // The receipt's masks: one per sampling entry, on the grammar spans only.
        let next = Arc::new(continued);
        let filled = with_receipt_masks(next.clone(), 0, vec![Some(mask.clone()), None]).unwrap();
        assert_eq!(filled.ranks[0].sampling[0].as_ref().unwrap().mask.as_deref(), Some(mask.as_str()));
        assert_eq!(filled.ranks[0].sampling[1], None);
        for wrong in [vec![Some(mask.clone())], vec![None, None], vec![Some(mask.clone()), Some(mask.clone())], vec![]] {
            assert!(with_receipt_masks(next.clone(), 0, wrong.clone()).is_err(), "{:?}", wrong.len());
        }
        // A rank without a grammar span takes none.
        assert!(Arc::ptr_eq(&with_receipt_masks(next.clone(), 1, Vec::new()).unwrap(), &next));
        assert!(with_receipt_masks(next, 1, vec![Some(mask)]).is_err());
    }

    /// A continuation past finishing requests, as this rank builds it with
    /// the grant's vacate list, is the step the planner plans after releasing them: this
    /// rank's batch equal, another rank's vacated span gone from its shape too; a vacate
    /// naming a slot outside the producer is refused.
    #[test]
    fn a_vacating_continuation_is_the_planners_next_step() {
        let config = Config { slots_per_owner: 2, max_waiting_per_owner: 2, max_context: 64, prefill_tokens_per_owner: 8 };
        let mut scheduler = ProScheduler::new(config, 7).unwrap();
        scheduler.enable_mtp().unwrap();
        scheduler.enable_verify_continue_near_max().unwrap();
        scheduler.enable_verify_continue_finishing().unwrap();
        let short = scheduler.submit(0, vec![1, 2, 3, 4], 3).unwrap();
        let long = scheduler.submit(0, vec![5, 6, 7, 8], 16).unwrap();
        let other = scheduler.submit(1, vec![9, 9, 9, 9], 3).unwrap();
        let prefill = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        scheduler.mark_dispatched(prefill.id).unwrap();
        scheduler.complete_step(prefill.id, &completions(&prefill, &[(10, 11, vec![]), (20, 21, vec![])])).unwrap();
        let verify = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        scheduler.mark_dispatched(verify.id).unwrap();
        assert!(scheduler.verify_continuation(verify.id).unwrap());
        assert_eq!(scheduler.continuation_vacate(verify.id), []);
        // `short` (rank 0) and `other` (rank 1, first span) reach their limit of 3.
        let done = completions(&verify, &[(30, 31, vec![11]), (40, 41, vec![])]);
        let first = continuation_plan(&verify, &done[0], 0, &[]).unwrap();
        scheduler.complete_step(verify.id, &done).unwrap();
        let next = scheduler.prepare_rank_local_step([false; DP_OWNERS]).unwrap().unwrap();
        scheduler.mark_dispatched(next.id).unwrap();
        assert_eq!(first.ranks[0], next.ranks[0]);
        // Both finishing requests ride `next`; its continuation vacates their slots.
        assert!(scheduler.verify_continuation(next.id).unwrap());
        let vacate = scheduler.continuation_vacate(next.id);
        let slot_of = |rank: usize, request| next.ranks[rank].sequences.iter().find(|span| span.request == request).unwrap().slot;
        assert_eq!(vacate, [(0, slot_of(0, short)), (1, slot_of(1, other))]);
        let done = completions(&next, &[(32, 33, vec![]), (42, 43, vec![])]);
        let continued = continuation_plan(&next, &done[0], 0, &vacate).unwrap();
        scheduler.complete_step(next.id, &done).unwrap();
        let planned = scheduler.prepare_rank_local_step([false; DP_OWNERS]).unwrap().unwrap();
        assert_eq!(continued.id, planned.id);
        assert_eq!(continued.ranks[0], planned.ranks[0]);
        assert_eq!(continued.ranks[0].sequences.iter().map(|span| span.request).collect::<Vec<_>>(), [long]);
        assert_eq!(continued.ranks[1].sequences.len(), planned.ranks[1].sequences.len());
        assert!(continued.ranks[1].sequences.is_empty());
        // Rank 1 lost its only span: no phase there, and the offsets follow the tokens
        // (a run on 8x B200 failed on exactly these).
        assert_eq!(continued.rank_modes, planned.rank_modes);
        assert_eq!(continued.global_token_offsets, planned.global_token_offsets);
        // A vacate outside the producer is refused.
        let stray = SlotId { owner: 0, index: 1, generation: 99 };
        assert!(continuation_plan(&next, &done[0], 0, &[(0, stray)]).is_err());
    }

    /// One request, finishing
    /// in a continued step, must not be continued into an empty step.
    #[test]
    fn a_continuation_that_would_vacate_every_span_is_refused() {
        let config = Config { slots_per_owner: 2, max_waiting_per_owner: 2, max_context: 64, prefill_tokens_per_owner: 8 };
        let mut scheduler = ProScheduler::new(config, 7).unwrap();
        scheduler.enable_mtp().unwrap();
        scheduler.enable_verify_continue_near_max().unwrap();
        scheduler.enable_verify_continue_finishing().unwrap();
        scheduler.submit(0, vec![1, 2, 3, 4], 3).unwrap();
        let prefill = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        scheduler.mark_dispatched(prefill.id).unwrap();
        scheduler.complete_step(prefill.id, &completions(&prefill, &[(10, 11, vec![])])).unwrap();
        let verify = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        scheduler.mark_dispatched(verify.id).unwrap();
        assert!(scheduler.verify_continuation(verify.id).unwrap());
        scheduler.complete_step(verify.id, &completions(&verify, &[(30, 31, vec![11])])).unwrap();
        let next = scheduler.prepare_rank_local_step([false; DP_OWNERS]).unwrap().unwrap();
        scheduler.mark_dispatched(next.id).unwrap();
        // Its only request finished in `verify`: nothing would stay in the continuation.
        assert!(!scheduler.verify_continuation(next.id).unwrap());
        assert_eq!(scheduler.continuation_blockers(next.id).unwrap(), ["all_finishing"]);
        assert_eq!(scheduler.continuation_vacate(next.id), []);
        let slot = next.ranks[0].sequences[0].slot;
        let done = completions(&next, &[(32, 33, vec![])]);
        assert!(continuation_plan(&next, &done[0], 0, &[(0, slot)]).is_err());
    }

    /// The serving planner's long geometry: 32 slots, 9,472 positions, 2048-row chunks, a long
    /// region of 100 pages per owner, continuations past finishing requests.
    fn long_continuing_scheduler() -> ProScheduler {
        let mut scheduler = ProScheduler::new_full_prefill_8192(93, 8).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
        scheduler.enable_variable_prefill_rows(crate::pro_schedule::BIG_VARLEN_PREFILL_ROWS).unwrap();
        scheduler.enable_variable_whole_spans().unwrap();
        scheduler.enable_no_mixed_steps().unwrap();
        scheduler.enable_mtp().unwrap();
        scheduler.enable_verify_continue_near_max().unwrap();
        scheduler.enable_verify_continue_finishing().unwrap();
        scheduler.enable_long_requests(100).unwrap();
        scheduler
    }

    /// Every draft rejected: one bonus token and a new draft per sampled span.
    fn rejected_drafts(plan: &RankLocalStepPlan) -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            step: plan.id,
            owner,
            sequences: plan.ranks[owner].sequences.iter().map(|span| SequenceCompletion {
                logprobs: Vec::new(), accepted: Vec::new(),
                request: span.request, slot: span.slot, positions: span.positions.clone(),
                sampled_token: span.sample.then_some(300 + owner as i32),
                draft: span.sample.then_some(400 + owner as i32),
            }).collect(),
        })
    }

    /// `passes` dispatched passes of `scheduler`, every draft rejected, a continued pass
    /// planned without admissions. At each decode pass the grant must agree with the
    /// blockers. As in the workers, every rank continues its own plan: from the plan the
    /// coordinator sent last, each granted continuation is built on the one before, so the
    /// other ranks' positions stay those of that plan. Every such continuation must pass the
    /// rank's check against the geometry of the running episode, which is the geometry of the
    /// planner's own step, and carry the planner's batch for that rank.
    /// Returns, for each decode pass carrying `watch`, its span's start, rows and blockers.
    fn drive_continuations(scheduler: &mut ProScheduler, watch: RequestId, passes: usize)
        -> Vec<(usize, usize, Vec<&'static str>)>
    {
        let geometry_of = super::super::super::b32_graph::plan_geometry;
        let mut seen = Vec::new();
        let mut admit = true;
        // Every rank's continuation of its producer, when that was granted.
        let mut own: Option<Vec<RankLocalStepPlan>> = None;
        for _ in 0..passes {
            let Some(plan) = scheduler.prepare_rank_local_step([admit; DP_OWNERS]).unwrap() else { break };
            scheduler.mark_dispatched(plan.id).unwrap();
            let done = rejected_drafts(&plan);
            admit = true;
            let continued = own.take();
            if let Some(views) = &continued {
                for (owner, view) in views.iter().enumerate() {
                    assert_eq!((view.id, &view.ranks[owner]), (plan.id, &plan.ranks[owner]), "owner {owner}");
                    assert!(keeps_episode_geometry(view, owner, geometry_of(&plan), true), "owner {owner}, step {:?}", plan.id);
                }
            }
            if plan.mode == RankLocalMode::Decode {
                let granted = scheduler.verify_continuation(plan.id).unwrap();
                let blockers = scheduler.continuation_blockers(plan.id).unwrap();
                assert_eq!(granted, blockers.is_empty(), "{blockers:?}");
                if granted {
                    let vacate = scheduler.continuation_vacate(plan.id);
                    own = Some((0..DP_OWNERS).map(|owner| {
                        let producer = continued.as_ref().map_or(&*plan, |views| &views[owner]);
                        let next = continuation_plan(producer, &done[owner], owner, &vacate).unwrap();
                        assert!(keeps_episode_geometry(&next, owner, geometry_of(&plan), true), "owner {owner}, step {:?}", plan.id);
                        next
                    }).collect());
                    admit = false;
                }
                if let Some(span) = plan.ranks.iter().flat_map(|batch| &batch.sequences).find(|span| span.request == watch) {
                    seen.push((span.positions.start, span.tokens.len(), blockers));
                }
            }
            scheduler.complete_step(plan.id, &done).unwrap();
        }
        seen
    }

    /// A long request finishing beside a short one: its passes continue while it rides
    /// them, and the pass whose continuation would vacate it (leaving a short plan in the
    /// long graph's episode) is refused for the geometry alone.
    #[test]
    fn a_long_request_finishing_beside_a_short_one_ends_the_continuation() {
        let mut scheduler = long_continuing_scheduler();
        let long = scheduler.submit(0, (0..10_000).map(|t| 100 + t % 50).collect(), 3).unwrap();
        scheduler.submit(1, vec![120; 10], 64).unwrap();
        let seen = drive_continuations(&mut scheduler, long, 40);
        let two_row: Vec<_> = seen.iter().filter(|(_, rows, _)| *rows == 2).collect();
        assert!(two_row.len() >= 2, "{seen:?}");
        let (last, earlier) = two_row.split_last().unwrap();
        assert!(earlier.iter().all(|(_, _, blockers)| blockers.is_empty()), "{seen:?}");
        assert_eq!(last.2, ["geometry_change"], "{seen:?}");
        // The refused pass still carries the long span (the plan is long); only the
        // short span would stay in its continuation.
        assert!(last.0 > crate::pro_geometry::SHORT_MAX_CONTEXT);
    }

    /// A request whose prompt fits the short context but whose `max_tokens` takes it past
    /// (a long reservation) is not continued across 9,472: from the pass whose continuation
    /// could end past the short context while it ends within it, until it ends past it.
    #[test]
    fn a_request_crossing_the_short_context_is_not_continued_across_it() {
        let short = crate::pro_geometry::SHORT_MAX_CONTEXT;
        let mut scheduler = long_continuing_scheduler();
        let id = scheduler.submit(0, (0..(short - 6) as i32).map(|t| 100 + t % 50).collect(), 64).unwrap();
        let seen = drive_continuations(&mut scheduler, id, 30);
        let mut refused = 0;
        for (start, rows, blockers) in seen.iter().filter(|(_, rows, _)| *rows == 2) {
            let crossing = start + 4 > short && start + 2 <= short;
            assert_eq!(blockers.as_slice(), if crossing { &["geometry_change"][..] } else { &[][..] }, "start {start}, rows {rows}");
            refused += usize::from(crossing);
        }
        assert_eq!(refused, 2, "{seen:?}");
        assert!(seen.iter().any(|(start, _, _)| start + 2 > short), "{seen:?}");
    }

    /// Two requests on two ranks pass 9,472 while decoding, and the one that passed first
    /// finishes first. Between the plan that started the long episode and that finish every
    /// step continued, so the finishing rank still holds the other request at its position
    /// before the crossing: without its own request the rank's plan looks short, and a check
    /// against the plan's geometry stopped the worker, and with it the server. The planner's
    /// step is long (the other request has passed 9,472), and the continuation runs on.
    #[test]
    fn a_rank_whose_last_long_request_leaves_continues_the_long_episode() {
        let short = crate::pro_geometry::SHORT_MAX_CONTEXT;
        let prompt = |tokens: usize| (0..tokens as i32).map(|t| 100 + t % 50).collect::<Vec<_>>();
        let mut scheduler = long_continuing_scheduler();
        let first = scheduler.submit(0, prompt(short - 20), 60).unwrap();
        let second = scheduler.submit(1, prompt(short - 40), 200).unwrap();
        let geometry_of = super::super::super::b32_graph::plan_geometry;
        let mut own: Option<Vec<RankLocalStepPlan>> = None;
        let mut looked_short = 0;
        for _ in 0..200 {
            let Some(plan) = scheduler.prepare_rank_local_step([own.is_none(); DP_OWNERS]).unwrap() else { break };
            scheduler.mark_dispatched(plan.id).unwrap();
            let done = rejected_drafts(&plan);
            let producers = own.take();
            if plan.mode == RankLocalMode::Decode && scheduler.verify_continuation(plan.id).unwrap() {
                let vacate = scheduler.continuation_vacate(plan.id);
                let views: Vec<_> = (0..DP_OWNERS).map(|owner| {
                    let producer = producers.as_ref().map_or(&*plan, |views| &views[owner]);
                    continuation_plan(producer, &done[owner], owner, &vacate).unwrap()
                }).collect();
                for (owner, view) in views.iter().enumerate() {
                    looked_short += usize::from(geometry_of(view) != geometry_of(&plan));
                    assert!(keeps_episode_geometry(view, owner, geometry_of(&plan), true), "owner {owner}, step {:?}", plan.id);
                }
                if !vacate.is_empty() {
                    assert!(plan.ranks[0].sequences.iter().all(|span| span.request == first));
                    assert!(plan.ranks[1].sequences.iter().all(|span| span.request == second && span.positions.end > short));
                }
                own = Some(views);
            }
            scheduler.complete_step(plan.id, &done).unwrap();
        }
        assert!(looked_short > 0, "no continued plan looked short in the long episode");
    }

    /// A plan of the coordinator's must have the episode's geometry; a continued plan answers
    /// for its own rank's spans only, and none may be past 9,472 in a short episode.
    #[test]
    fn a_continued_plan_answers_for_its_own_spans_only() {
        use crate::real::pro_packed_attention::AttentionGeometry::{Long, Short};
        let mut scheduler = long_continuing_scheduler();
        scheduler.submit(0, (0..10_000).map(|t| 100 + t % 50).collect(), 8).unwrap();
        scheduler.submit(1, vec![120; 10], 64).unwrap();
        let plan = loop {
            let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
            scheduler.mark_dispatched(plan.id).unwrap();
            if plan.mode == RankLocalMode::Decode && plan.ranks[0].sequences.iter().any(|span| span.tokens.len() == 2) {
                break plan;
            }
            scheduler.complete_step(plan.id, &rejected_drafts(&plan)).unwrap();
        };
        assert!(keeps_episode_geometry(&plan, 1, Long, false) && !keeps_episode_geometry(&plan, 1, Short, false));
        assert!(keeps_episode_geometry(&plan, 0, Long, true) && !keeps_episode_geometry(&plan, 0, Short, true));
        assert!(keeps_episode_geometry(&plan, 1, Long, true) && keeps_episode_geometry(&plan, 1, Short, true));
    }

    /// A closed loop of the real planner over eight owners (requests on
    /// several owners, random accepts, stop ids and length limits, admissions between
    /// continuations). At every granted continuation, each owner's continuation with the
    /// grant's vacate list equals the planner's next step: id, every rank's phase, the
    /// global token offsets, and that owner's batch.
    #[test]
    fn eight_owner_continuations_with_vacates_are_the_planners_next_steps() {
        let config = Config { slots_per_owner: 3, max_waiting_per_owner: 4, max_context: 256, prefill_tokens_per_owner: 16 };
        let mut scheduler = ProScheduler::new(config, 7).unwrap();
        scheduler.enable_mtp().unwrap();
        scheduler.enable_verify_continue_stop_ids_with_diag(None).unwrap();
        scheduler.enable_verify_continue_near_max().unwrap();
        scheduler.enable_verify_continue_finishing().unwrap();
        let mut seed = 0x2b2b_u64;
        let mut next_random = move |bound: u64| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 33) % bound };
        let (mut granted, mut vacating, mut submitted) = (0, 0, 0);
        let mut continuing = false;
        let mut carried = None;
        for step in 0..600 {
            if !continuing && submitted < 120 && next_random(3) == 0 && carried.is_none() {
                let owner = next_random(DP_OWNERS as u64) as usize;
                let prompt = (0..1 + next_random(12)).map(|i| 1 + i as i32).collect::<Vec<_>>();
                if scheduler.submit_with_stops(owner, prompt, 2 + next_random(12) as usize, &[99], 0).is_ok() {
                    submitted += 1;
                }
            }
            let plan = match carried.take() {
                Some(plan) => plan,
                None => match scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap() {
                    Some(plan) => plan,
                    None => continue,
                },
            };
            scheduler.mark_dispatched(plan.id).unwrap();
            let decode = plan.mode == RankLocalMode::Decode;
            let grant = decode && scheduler.verify_continuation(plan.id).unwrap();
            let vacate = scheduler.continuation_vacate(plan.id);
            let done: [RankCompletion; DP_OWNERS] = std::array::from_fn(|owner| RankCompletion {
                step: plan.id, owner,
                sequences: plan.ranks[owner].sequences.iter().map(|span| {
                    let tokens = &plan.ranks[owner].tokens[span.tokens.clone()];
                    let accepted = if decode && tokens.len() == 2 && next_random(2) == 0 { vec![tokens[1]] } else { vec![] };
                    let bonus = if next_random(9) == 0 { 99 } else { 100 + next_random(1000) as i32 };
                    SequenceCompletion { logprobs: Vec::new(), request: span.request, slot: span.slot,
                        positions: span.positions.clone(), sampled_token: Some(bonus), accepted,
                        draft: Some(100 + next_random(1000) as i32) }
                }).collect(),
            });
            let continued: Option<Vec<_>> = grant.then(|| (0..DP_OWNERS)
                .map(|owner| continuation_plan(&plan, &done[owner], owner, &vacate).unwrap()).collect());
            scheduler.complete_step(plan.id, &done).unwrap();
            continuing = grant;
            if let Some(continued) = continued {
                granted += 1;
                vacating += usize::from(!vacate.is_empty());
                let planned = scheduler.prepare_rank_local_step([false; DP_OWNERS]).unwrap()
                    .unwrap_or_else(|| panic!("step {step}: no planned successor of a granted continuation"));
                for (owner, own) in continued.iter().enumerate() {
                    assert_eq!(own.id, planned.id, "step {step} owner {owner}");
                    assert_eq!(own.rank_modes, planned.rank_modes, "step {step} owner {owner}");
                    assert_eq!(own.global_token_offsets, planned.global_token_offsets, "step {step} owner {owner}");
                    assert_eq!(own.ranks[owner], planned.ranks[owner], "step {step} owner {owner}");
                }
                // The planner's successor is the step the workers already run: it is next.
                carried = Some(planned);
            }
        }
        assert!(granted > 50 && vacating > 10, "granted {granted}, vacating {vacating}");
    }
}

#[cfg(test)]
mod bonus_from_graph_tests {
    use super::*;
    use crate::pro_schedule::SpanSampling;

    #[test]
    fn bonus_from_graph_switch_is_off_by_default_and_refuses_unknown_values() {
        for off in [None, Some(""), Some("0")] {
            assert_eq!(parse_bonus_from_graph(off, None), Ok((false, 0)));
            assert_eq!(parse_bonus_from_graph(off, Some("0")), Ok((false, 0)));
        }
        assert_eq!(parse_bonus_from_graph(Some("1"), None), Ok((true, 0)));
        assert_eq!(parse_bonus_from_graph(Some("1"), Some("")), Ok((true, 0)));
        assert_eq!(parse_bonus_from_graph(Some("1"), Some("32")), Ok((true, 32)));
        for bad in ["2", "on", "true", " 1", "1 "] {
            assert!(parse_bonus_from_graph(Some(bad), None).is_err(), "{bad}");
        }
        for bad in ["x", "-1", "1.5"] {
            assert!(parse_bonus_from_graph(Some("1"), Some(bad)).is_err(), "{bad}");
        }
        // The check compares against draws that only happen with the switch on.
        assert!(parse_bonus_from_graph(None, Some("32")).is_err());
        assert!(parse_bonus_from_graph(Some("0"), Some("1")).is_err());
    }

    #[test]
    fn bonus_rows_read_the_graph_logits_only_after_a_sampling_replay_without_min_p() {
        let hot = SpanSampling { temperature: 0.7, top_k: 40, top_p: 0.9, ..SpanSampling::default() };
        let grammar = SpanSampling { grammar: true, temperature: 0.7, ..SpanSampling::default() };
        let min_p = SpanSampling { min_p: 0.05, ..hot.clone() };
        assert!(bonus_from_graph_eligible([&hot, &grammar], true));
        // The plain variant replayed: the stage never wrote the logits.
        assert!(!bonus_from_graph_eligible([&hot, &grammar], false));
        // A min-p span anywhere (any rank): the stage's min-p chain may have used them as scratch.
        assert!(!bonus_from_graph_eligible([&hot, &grammar, &min_p], true));
        assert!(!bonus_from_graph_eligible([&min_p], true));
        // The stage takes the min-p chain only for `min_p > 0`, so a NaN min-p leaves the logits alone.
        let nan = SpanSampling { min_p: f32::NAN, ..hot.clone() };
        assert!(bonus_from_graph_eligible([&nan, &grammar], true));
        assert!(bonus_from_graph_eligible(std::iter::empty(), true));
    }

    /// Whenever the plan allows the graph's logits, the stage of every rank
    /// staged without the min-p chain (the predicate covers the stage's rule).
    #[test]
    fn eligible_plans_never_stage_the_min_p_chain() {
        use super::super::super::device_sampling::{GraphParams, GraphRow};
        let request = crate::pro_schedule::RequestId { epoch: 1, ordinal: 1 };
        let base = SpanSampling { temperature: 0.7, top_k: 40, top_p: 0.9, ..SpanSampling::default() };
        for min_ps in [[0.0, 0.0], [0.0, 0.1], [0.2, 0.0], [f32::NAN, 0.0], [-0.1, 0.0]] {
            let spans: Vec<SpanSampling> = min_ps.iter().map(|&min_p| SpanSampling { min_p, ..base.clone() }).collect();
            let rows: Vec<GraphRow> = spans.iter().enumerate().map(|(row, sampling)| GraphRow {
                row, sampling: sampling.clone(), position: 9, slot: row, request, draft: None,
            }).collect();
            let chain = GraphParams::new(&rows).unwrap().min_p_chain;
            if bonus_from_graph_eligible(&spans, true) {
                assert!(!chain, "{min_ps:?}");
            }
        }
    }
}
