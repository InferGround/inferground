//! Opt-in NDJSON adapter for the native Pro slot execution path.

use super::{emit, ProModel, R};
use ig_engine::pro_schedule::{RankCompletion, RankLocalStepPlan, RequestId, SlotId, StepId, StepPlan,
    DP_OWNERS};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use std::sync::Arc;

/// R2 D-3e (`IG_PRO_VERIFY_HOST_TIMING=1`): graph-epoch exchange cost split
/// into the reply emit, the blocking wait for the next packet and its decode,
/// per incoming op, with the CPUs the decode ran on; accumulated across
/// episodes and printed to stderr every 200 exchanges.
#[derive(Default)]
struct ExchangeTiming {
    count: u64,
    ops: std::collections::BTreeMap<String, [f64; 4]>,
    cpus: std::collections::BTreeMap<i32, u64>,
}

static TRASH: std::sync::OnceLock<std::sync::Mutex<std::sync::mpsc::Sender<Value>>> = std::sync::OnceLock::new();

/// R2 D-3e: start the thread that frees the large step packets off the
/// critical path. Call before the control thread is pinned to its CPU.
pub(super) fn start_discard() -> R<()> {
    let (sender, values) = std::sync::mpsc::channel::<Value>();
    std::thread::Builder::new()
        .name("pro-slot-discard".into())
        .spawn(move || for value in values { drop(value) })?;
    TRASH.set(std::sync::Mutex::new(sender)).map_err(|_| "Pro slot discard thread started twice")?;
    Ok(())
}

fn discard(value: Value) {
    if let Some(trash) = TRASH.get() {
        if let Ok(sender) = trash.lock() {
            let _ = sender.send(value);
        }
    }
}

thread_local! {
    static EXCHANGE_TIMING: std::cell::RefCell<ExchangeTiming> = std::cell::RefCell::default();
}

fn exchange_timing_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("IG_PRO_VERIFY_HOST_TIMING").as_deref() == Ok("1"))
}

fn add_exchange_timing(rank: usize, op: &str, [emit, wait, decode]: [std::time::Duration; 3]) {
    if !exchange_timing_enabled() {
        return;
    }
    // SAFETY: sched_getcpu has no preconditions.
    let cpu = unsafe { libc::sched_getcpu() };
    EXCHANGE_TIMING.with_borrow_mut(|timing| {
        let row = timing.ops.entry(op.to_owned()).or_default();
        for (sum, value) in row.iter_mut().zip([emit, wait, decode]) {
            *sum += value.as_secs_f64() * 1e3;
        }
        row[3] += 1.0;
        *timing.cpus.entry(cpu).or_default() += 1;
        timing.count += 1;
        if timing.count % 200 == 0 {
            let ops: serde_json::Map<String, Value> = timing.ops.iter().map(|(op, [emit, wait, decode, n])| {
                (op.clone(), json!({"n": n, "emit_ms": emit / n, "wait_ms": wait / n, "decode_ms": decode / n}))
            }).collect();
            let cpus: serde_json::Map<String, Value> =
                timing.cpus.iter().map(|(cpu, n)| (cpu.to_string(), json!(n))).collect();
            eprintln!("PRO_SLOT_EXCHANGE_TIMING {}", json!({"rank": rank, "ops": ops, "cpus": cpus}));
        }
    });
}

#[derive(Default)]
pub(super) struct SlotProtocol {
    active: bool,
    prepared: Option<(StepId, String)>,
    completed: Option<(StepId, String)>,
    /// The long prefix cache: the prepared step this rank refused (nothing of it staged); only
    /// its discard follows.
    refused: Option<StepId>,
    /// Shortest prefill first: the prompts of the requests waiting for this owner.
    waiting: WaitingPrompts,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GraphAssets {
    mhc_bridge: super::PackedArtifact,
    mhc_norm: super::PackedArtifact,
    mhc_cubin: super::PackedArtifact,
    tvm_runtime: super::PackedArtifact,
    /// The Q-LoRA RMSNorm cubin the engine launches (cute-norm `q_lora_rmsnorm.cubin`).
    q_lora_cubin: super::PackedArtifact,
    /// What launch templates exported from official runs before the in-repo launcher
    /// name instead (the bridge without source, the CuTe DSL module and its runtime):
    /// accepted so such a template only has to add `q_lora_cubin`, never loaded.
    #[serde(default, rename = "q_lora_bridge")]
    _q_lora_bridge: Option<super::PackedArtifact>,
    #[serde(default, rename = "q_lora_kernel")]
    _q_lora_kernel: Option<super::PackedArtifact>,
    #[serde(default, rename = "cute_runtime")]
    _cute_runtime: Option<super::PackedArtifact>,
    tvm_ffi: super::PackedArtifact,
    compressor_projection: super::PackedArtifact,
    compressor_reduce: super::PackedArtifact,
    post_pre_bridge: super::PackedArtifact,
    post_pre: super::PackedArtifact,
    post_pre_norm: super::PackedArtifact,
    score_bridge: super::PackedArtifact,
    score_cubin: super::PackedArtifact,
    terminal_bridge: super::PackedArtifact,
    terminal_mhc: super::PackedArtifact,
    terminal_rms: super::PackedArtifact,
    lower: Option<LowerGraphAssets>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LowerGraphAssets {
    post_pre_tile2: super::PackedArtifact,
    score_m1: super::PackedArtifact,
    score_m16_aligned: super::PackedArtifact,
    score_unaligned: super::PackedArtifact,
}

impl LowerGraphAssets {
    fn borrow(&self) -> R<ig_engine::B32LowerGraphAssets<'_>> {
        Ok(ig_engine::B32LowerGraphAssets {
            post_pre_tile2: self.post_pre_tile2.borrow()?,
            score_m1: self.score_m1.borrow()?,
            score_m16_aligned: self.score_m16_aligned.borrow()?,
            score_unaligned: self.score_unaligned.borrow()?,
        })
    }
}

impl GraphAssets {
    fn borrow(&self) -> R<ig_engine::B32GraphAssets<'_>> {
        Ok(ig_engine::B32GraphAssets {
            projection: ig_engine::B32GraphProjectionAssets {
                mhc_bridge: self.mhc_bridge.borrow()?,
                mhc_norm: self.mhc_norm.borrow()?,
                mhc_cubin: self.mhc_cubin.borrow()?,
                tvm_runtime: self.tvm_runtime.borrow()?,
                q_lora_cubin: self.q_lora_cubin.borrow()?,
                tvm_ffi: self.tvm_ffi.borrow()?,
            },
            compressor_projection: self.compressor_projection.borrow()?,
            compressor_reduce: self.compressor_reduce.borrow()?,
            mhc: ig_engine::B32GraphMhcAssets {
                bridge: self.post_pre_bridge.borrow()?,
                tvm_runtime: self.tvm_runtime.borrow()?,
                post_pre: self.post_pre.borrow()?,
                learned_norm: self.post_pre_norm.borrow()?,
            },
            score_bridge: self.score_bridge.borrow()?,
            score_cubin: self.score_cubin.borrow()?,
            terminal_bridge: self.terminal_bridge.borrow()?,
            terminal_mhc: self.terminal_mhc.borrow()?,
            terminal_rms: self.terminal_rms.borrow()?,
            lower: self.lower.as_ref().map(LowerGraphAssets::borrow).transpose()?,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Retirement {
    request: RequestId,
    slot: SlotId,
    /// Form B: a finished request's committed tokens (`prompt ++ output`),
    /// for the owner's prefix-cache tree; absent for a cancellation.
    #[serde(default)]
    finished: Option<FinishedRequest>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FinishedRequest {
    tokens: Vec<u32>,
    prompt_len: usize,
    #[serde(default)]
    cache_salt: Option<String>,
}

/// Form B: one request to match in its owner's prefix-cache tree.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PrefixQuery {
    owner: usize,
    request: RequestId,
    prompt: Vec<u32>,
    #[serde(default)]
    cache_salt: Option<String>,
}

/// Shortest prefill first: one waiting request to look up in its owner's tree. The prompt comes
/// with the first lookup only; the owner keeps it while the lookups name the request.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WaitingQuery {
    owner: usize,
    request: RequestId,
    #[serde(default)]
    prompt: Option<Vec<u32>>,
    #[serde(default)]
    cache_salt: Option<String>,
}

/// The prompts and namespaces of an owner's waiting requests, by request (epoch, ordinal).
#[derive(Default)]
struct WaitingPrompts(std::collections::HashMap<(u64, u64), (Option<String>, Vec<u32>)>);

impl WaitingPrompts {
    /// Take in one lookup's `queries` (the whole waiting queue): keep what is new, forget what
    /// is no longer named, and give each query's namespace and prompt in order.
    fn update(&mut self, queries: Vec<WaitingQuery>) -> R<Vec<(Option<&str>, &[u32])>> {
        let key = |request: RequestId| (request.epoch, request.ordinal);
        let named: Vec<(u64, u64)> = queries.iter().map(|query| key(query.request)).collect();
        for query in queries {
            if let Some(prompt) = query.prompt {
                self.0.insert(key(query.request), (query.cache_salt, prompt));
            }
        }
        let keep: std::collections::HashSet<(u64, u64)> = named.iter().copied().collect();
        self.0.retain(|request, _| keep.contains(request));
        named.iter().map(|request| {
            let (salt, prompt) = self.0.get(request).ok_or("a waiting request's prompt never came")?;
            Ok((salt.as_deref(), prompt.as_slice()))
        }).collect()
    }
}

fn field<T: DeserializeOwned>(packet: &Value, name: &str) -> R<T> {
    let value = packet
        .get(name)
        .ok_or_else(|| format!("Pro slot field {name} absent"))?;
    Ok(T::deserialize(value)?)
}

/// R2 D-3e: a merged step packet without completions commits this rank's own
/// (`R2_PRO_COMMIT_RECEIPT_ONLY=1` on the coordinator).
fn commit_command(packet: &Value) -> R<ig_engine::B32WitnessCommand> {
    Ok(match packet.get("completions") {
        None => ig_engine::B32WitnessCommand::CommitOwn,
        Some(_) => ig_engine::B32WitnessCommand::Commit(Box::new(field(packet, "completions")?)),
    })
}

/// The (owner, slot) pairs a granted continuation vacates
/// (`vacate`; absent: none).
/// D3: this rank's token masks riding a continuation receipt (`masks`: per rank, one
/// entry per entry of the continued batch's `sampling`, a mask or null); empty when absent.
fn packet_masks(packet: &Value, rank: usize) -> R<Vec<Option<String>>> {
    match packet.get("masks") {
        None => Ok(Vec::new()),
        Some(value) => {
            let ranks: Vec<Vec<Option<String>>> = serde_json::from_value(value.clone())?;
            if ranks.len() != DP_OWNERS {
                return Err("Pro verify continuation receipt masks cover another rank count".into());
            }
            Ok(ranks.into_iter().nth(rank).unwrap_or_default())
        }
    }
}

fn packet_vacate(packet: &Value) -> R<Vec<(usize, SlotId)>> {
    match packet.get("vacate") {
        None => Ok(Vec::new()),
        Some(value) => Ok(serde_json::from_value(value.clone())?),
    }
}

/// The retirements riding a receipt or a merged step
/// (`retire`: `{"step": committed step, "owners": [[owner, [slot ...]] ...]}`),
/// this rank's part with the step they belong to.
fn packet_retire(packet: &Value, rank: usize) -> R<Option<(StepId, Vec<Retirement>)>> {
    let Some(value) = packet.get("retire") else { return Ok(None) };
    let step: StepId = serde_json::from_value(value["step"].clone())?;
    let owners = value["owners"].as_array().ok_or("Pro merged retirement lacks its owners")?;
    for entry in owners {
        if entry[0].as_u64() == Some(rank as u64) {
            return Ok(Some((step, serde_json::from_value(entry[1].clone())?)));
        }
    }
    Ok(Some((step, Vec::new())))
}

/// This rank's retirements riding a merged packet, checked against
/// the step they belong to; `None` when the packet carries none for this rank.
fn merged_retire(packet: &Value, rank: usize, expected: StepId) -> R<Option<Vec<Retirement>>> {
    let Some((step, slots)) = packet_retire(packet, rank)? else { return Ok(None) };
    if step != expected {
        return Err("Pro merged retirement differs from the committed step".into());
    }
    Ok((!slots.is_empty()).then_some(slots))
}

fn schema(packet: &Value) -> R<()> {
    if packet["wire_schema"].as_u64() != Some(1) {
        return Err("Pro slot wire schema differs".into());
    }
    Ok(())
}

fn plan_digest(plan: &Value) -> R<String> {
    // R2 D-3e: sorted Maps (no `preserve_order`) serialize canonically in place.
    static SORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let sorted = *SORTED.get_or_init(|| serde_json::to_string(&json!({"b": 1, "a": 2})).is_ok_and(|text| text == r#"{"a":2,"b":1}"#));
    let bytes = if sorted {
        serde_json::to_vec(plan)?
    } else {
        let mut canonical = plan.clone();
        canonical.sort_all_objects();
        serde_json::to_vec(&canonical)?
    };
    let digest = ring::digest::digest(&ring::digest::SHA256, &bytes);
    let mut hex = String::with_capacity(64);
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    for &byte in digest.as_ref() {
        hex.push(char::from(DIGITS[(byte >> 4) as usize]));
        hex.push(char::from(DIGITS[(byte & 0x0f) as usize]));
    }
    Ok(hex)
}

fn decode_plan(packet: &Value) -> R<(Arc<StepPlan>, String)> {
    decode_typed_plan(packet)
}

fn decode_typed_plan<T: DeserializeOwned + serde::Serialize>(packet: &Value) -> R<(Arc<T>, String)> {
    decode_plan_keyed(packet, "plan_sha256")
}

/// The plan of `packet` checked against the digest field `digest_key`.
fn decode_plan_keyed<T: DeserializeOwned + serde::Serialize>(packet: &Value, digest_key: &str) -> R<(Arc<T>, String)> {
    schema(packet)?;
    let wire = packet.get("plan").ok_or("Pro slot plan absent")?;
    let clock = prepare_timing::enabled().then(std::time::Instant::now);
    let plan = T::deserialize(wire)?;
    let deserialized = clock.map(|c| c.elapsed());
    if serde_json::to_value(&plan)? != *wire {
        return Err("Pro slot plan contains fields outside the canonical wire shape".into());
    }
    let round_trip = clock.map(|c| c.elapsed());
    let digest = plan_digest(wire)?;
    if let (Some(clock), Some(a), Some(b)) = (clock, deserialized, round_trip) {
        prepare_timing::split(a, b - a, clock.elapsed() - b);
    }
    if packet[digest_key].as_str() != Some(&digest) {
        return Err("Pro slot plan SHA256 differs".into());
    }
    Ok((Arc::new(plan), digest))
}

fn bind_step<'a>(packet: &Value, expected: Option<&'a (StepId, String)>) -> R<(StepId, &'a str)> {
    let id: StepId = field(packet, "step")?;
    let (step, digest) = expected.ok_or("Pro slot step has no matching protocol state")?;
    if id != *step || packet["plan_sha256"].as_str() != Some(digest) {
        return Err("Pro slot step identity or prepared SHA256 differs".into());
    }
    Ok((id, digest))
}

/// R2 E-19b: the command after a chained prefill, read and parsed while that
/// prefill ran; a further `chain_prefill` carries its checked plan too.
pub(super) struct Ahead {
    pub(super) packet: Value,
    pub(super) plan: Option<(Arc<RankLocalStepPlan>, String)>,
}

pub(super) type CommandLines<'a> = dyn Iterator<Item = std::io::Result<String>> + Send + 'a;

/// R2 E-19b (`IG_PRO_CHAIN_READ_AHEAD=1`): a chained prefill reads and parses
/// the next command on a helper thread while it runs.
pub(super) fn chain_read_ahead() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("IG_PRO_CHAIN_READ_AHEAD").as_deref() == Ok("1"))
}

/// The next command line and, for a `chain_prefill`, its checked plan;
/// `None` at the end of input.
fn read_ahead(lines: &mut CommandLines<'_>) -> R<Option<Ahead>> {
    let Some(line) = lines.next() else { return Ok(None) };
    let packet: Value = serde_json::from_str(&line?)?;
    let plan = if packet["op"] == "chain_prefill" {
        Some(decode_plan_keyed::<RankLocalStepPlan>(&packet, "next_plan_sha256")?)
    } else {
        None
    };
    Ok(Some(Ahead { packet, plan }))
}

impl SlotProtocol {
    /// R2 E-19 (`R2_PRO_PREFILL_CHAIN=1` on the coordinator): commit the
    /// completed full prefill from this rank's own completion, then prepare
    /// and launch its successor, already planned while the completed step
    /// ran. The coordinator wrote this packet right after that step's launch,
    /// so this rank reads it as soon as it is done. `plan`: the packet's plan,
    /// already checked by a read-ahead. With `lines` (E-19b) the next command
    /// is read and parsed on a helper thread while the successor runs; the
    /// result is `Some` then (`Some(None)` at the end of input).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn chain_prefill(
        &mut self,
        model: &mut ProModel,
        packet: &Value,
        plan: Option<(Arc<RankLocalStepPlan>, String)>,
        id: u64,
        rank: usize,
        lines: Option<&mut CommandLines<'_>>,
    ) -> R<Option<Option<Ahead>>> {
        schema(packet)?;
        if !self.active || self.prepared.is_some() || !model.packed_slot_attention_enabled() {
            return Err("Pro prefill chain requires an active packed slot epoch".into());
        }
        let (step, _) = bind_step(packet, self.completed.as_ref())?;
        model.commit_packed_slot_step_own(step)?;
        self.completed = None;
        let (plan, digest) = match plan {
            Some(checked) => checked,
            None => decode_plan_keyed::<RankLocalStepPlan>(packet, "next_plan_sha256")?,
        };
        let next = plan.id;
        if next.epoch != step.epoch || Some(next.ordinal) != step.ordinal.checked_add(1)
            || plan.mode != ig_engine::pro_schedule::RankLocalMode::Prefill
        {
            return Err("Pro prefill chain successor does not follow its producer".into());
        }
        model.prepare_rank_local_slot_step(plan)?;
        let mut launch = |protocol: &mut Self| -> R<()> {
            let (completion, _) = model.launch_slot_step(next, false)?;
            let response = json!({"type":"slots_done","id":id,"rank":rank,"owner":rank,
                "plan_sha256":digest,"completion":completion});
            protocol.completed = Some((next, digest.clone()));
            emit(&response)
        };
        let Some(lines) = lines else {
            launch(self)?;
            return Ok(None);
        };
        let helpers = super::cpu_pin::helper_cpus(rank);
        std::thread::scope(|scope| {
            let reader = std::thread::Builder::new().name(format!("pro-chain-read-{rank}"))
                .spawn_scoped(scope, move || -> Result<Option<Ahead>, String> {
                    if let Some(cpus) = helpers {
                        super::cpu_pin::pin_current_thread(&cpus)?;
                    }
                    // The next chained packet lands long before this step ends.
                    super::spin_lines::set_patient(true);
                    read_ahead(lines).map_err(|error| error.to_string())
                })
                .map_err(|error| format!("Pro prefill chain reader: {error}"))?;
            // The reader may wait for a command that follows this step's
            // completion, so a launch failure cannot join it.
            if let Err(error) = launch(self) {
                eprintln!("Pro chained prefill failed: {error}");
                std::process::exit(1);
            }
            let ahead = reader.join().map_err(|_| "Pro prefill chain reader panicked")??;
            Ok(Some(ahead))
        })
    }

    pub(super) fn active(&self) -> bool {
        self.active
    }

    fn bound_step(&self, packet: &Value) -> R<(StepId, &str)> {
        bind_step(packet, self.prepared.as_ref())
    }

    pub(super) fn run_b32_epoch(
        &mut self,
        model: &mut ProModel,
        start: &Value,
        start_id: u64,
        (rank, padded): (usize, bool),
        lines: &mut impl Iterator<Item = std::io::Result<String>>,
    ) -> R<()> {
        use ig_engine::{B32WitnessCommand as Command, B32WitnessEvent as Event};
        schema(start)?;
        let (first, digest) = self.bound_step(start)?;
        let mut digest = digest.to_owned();
        let mut command_id = start_id;
        let mut replays = 0;
        let mut last_commit = first;
        let assets: GraphAssets = field(start, "assets")?;
        let profile = start["op"].as_str().ok_or("Pro B32 graph profile is absent")?;
        let mixed = profile == "start_b32_graph_mixed_epoch";
        let live = profile == "start_b32_graph_live_epoch";
        let physical = if padded {
            model.prepared_padded_decode_b32(first)?.and_then(|vote| vote["rows"].as_u64())
                .ok_or("Padded graph start requires its physical prepared vote")? as usize
        } else {
            32
        };
        let prior_capture = model.resident_b32_capture_step();
        // Form B: in-episode retirements note their finished tokens here.
        let finished_sink = model.prefix_finished_sink();
        // The long prefix cache: each completion reports whether the long region holds every
        // resident's next steps (`None`, and no field, without it).
        let long_room = model.long_room_flag();
        // Form B: a retirement's finished tokens go to the owner's prefix-cache tree
        // (as `retire_slots` does); returns the (request, slot) pairs to retire.
        let note_retire = |slots: Vec<Retirement>| -> R<Vec<(RequestId, SlotId)>> {
            if let Some(sink) = &finished_sink {
                for slot in &slots {
                    if let Some(done) = &slot.finished {
                        ProModel::note_finished(sink, slot.request, done.cache_salt.clone(), done.tokens.clone(),
                            done.prompt_len)?;
                    }
                }
            }
            Ok(slots.into_iter().map(|slot| (slot.request, slot.slot)).collect())
        };
        let capture_step = if padded {
            let expected: Option<StepId> = field(start, "prior_capture_step")?;
            if expected != prior_capture {
                return Err("Pro B32 graph start differs from its resident prepared vote".into());
            }
            Some(prior_capture.unwrap_or(first))
        } else {
            None
        };
        if padded && !live {
            return Err("Padded B32 worker may only run a live graph epoch".into());
        }
        let (finish_op, finish_reply) = match (mixed, live) {
            (true, false) => ("finish_b32_graph_mixed_epoch", "b32_graph_mixed_epoch_finished"),
            (false, true) => ("finish_b32_graph_live_epoch", "b32_graph_live_epoch_finished"),
            _ => ("finish_b32_graph_epoch", "b32_graph_epoch_finished"),
        };
        let arming = match start.get("arm_before_replay") {
            None => false,
            Some(Value::Bool(true)) if !mixed => true,
            _ => return Err("Pro resident FULL arm option requires Boolean true in the strict or live mode".into()),
        };
        let mut ready_future = None;
        // R2 D-3e: a `commit_prepare_replay` packet carries the commit of the
        // completed step and the next plan; the Committed and Prepared events
        // of that step then advance without a round trip.
        let mut staged: Option<(Arc<RankLocalStepPlan>, String)> = None;
        let mut staged_launch: Option<StepId> = None;
        // R2 D-5 O-5b: the staged packet let this rank continue past its step.
        let mut staged_continue = false;
        // R2 D-3e: the step reported by `Drained`, whose commit `AwaitCommit` reads.
        let mut drained: Option<StepId> = None;
        // R2 E-4 F5a: the slots of the in-episode retirement `Retired` reports.
        let mut retired_reply: Option<Value> = None;
        // The staged packet's vacate list (for the continuation of
        // the step it launches) and its retirements (applied after its commit, before
        // its preparation, without replies).
        let mut staged_vacate: Vec<(usize, SlotId)> = Vec::new();
        let mut staged_retire: Option<Vec<(RequestId, SlotId)>> = None;
        let mut staged_retired = false;
        let mut exchange = |event: Event<'_>| {
            if let Some((plan, next_digest)) = staged.take() {
                match event {
                    Event::Committed(step) if !staged_retired => {
                        last_commit = step;
                        // The merged step's retirements first.
                        if let Some(retire) = staged_retire.take() {
                            staged = Some((plan, next_digest));
                            staged_retired = true;
                            return Ok(Command::Retire(retire));
                        }
                    }
                    Event::Retired(_) if staged_retired => staged_retired = false,
                    _ => return Err("Pro merged step expected its commit".into()),
                }
                digest = next_digest;
                staged_launch = Some(plan.id);
                return Ok(Command::Prepare(plan));
            }
            if let Some(expected) = staged_launch.take() {
                let continuing = std::mem::take(&mut staged_continue);
                let vacate = std::mem::take(&mut staged_vacate);
                return match event {
                    Event::Prepared(step) if step == expected && continuing => Ok(Command::LaunchContinuing(step, vacate)),
                    Event::Prepared(step) if step == expected && vacate.is_empty() => Ok(Command::Launch(step)),
                    _ => Err("Pro merged step expected its preparation".into()),
                };
            }
            let emitted = std::time::Instant::now();
            if !matches!(event, Event::AwaitCommit(_) | Event::AwaitReceipt { .. }) {
            let mut response = match event {
                Event::AwaitCommit(_) | Event::AwaitReceipt { .. } => unreachable!("awaits report nothing"),
                Event::Armed(step) => json!({
                    "type": "b32_graph_armed", "id": command_id, "rank": rank, "owner": rank,
                    "step": step, "plan_sha256": digest, "captures":1, "replays":0,
                }),
                Event::Completed(completion) | Event::Drained(completion)
                | Event::CompletedWithOverlap { completion, .. } => {
                    replays += 1;
                    let mut graph = json!({"layers": 61, "rows": physical, "replays": 1});
                    if padded {
                        graph["real_rows"] = json!(completion.sequences.len());
                        graph["padded_routes_checked"] = json!(true);
                    }
                    let mut reply = json!({
                        "type": "slots_done", "id": command_id, "rank": rank, "owner": rank,
                        "plan_sha256": digest, "completion": completion, "decode_graph": graph,
                    });
                    if exchange_timing_enabled() {
                        let mut spec = libc::timespec { tv_sec: 0, tv_nsec: 0 };
                        // SAFETY: clock_gettime writes into the provided timespec.
                        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut spec) };
                        reply["emit_ns"] = json!(spec.tv_sec as u64 * 1_000_000_000 + spec.tv_nsec as u64);
                    }
                    if let Event::CompletedWithOverlap { wait, .. } = event {
                        reply["overlap_wait"] = serde_json::to_value(wait)?;
                    }
                    if let Some(flag) = &long_room {
                        reply["long_room"] = json!(flag.load(std::sync::atomic::Ordering::SeqCst));
                    }
                    reply
                }
                Event::Committed(step) => {
                    last_commit = step;
                    json!({
                        "type": "slots_committed", "id": command_id, "rank": rank, "owner": rank,
                        "step": step, "plan_sha256": digest,
                    })
                }
                Event::CommittedWithFuture { producer, next } => {
                    last_commit = producer;
                    let hash = plan_digest(&serde_json::to_value(next)?)?;
                    ready_future = Some((next.id, hash.clone()));
                    json!({
                        "type": "slots_committed", "id": command_id, "rank": rank, "owner": rank,
                        "step": producer, "plan_sha256": digest,
                        "future_step": next.id, "future_plan_sha256": hash,
                    })
                }
                Event::Prepared(step) => json!({
                    "type": "slots_prepared", "id": command_id, "rank": rank, "owner": rank,
                    "step": step, "plan_sha256": digest,
                }),
                Event::Retired(step) => json!({
                    "type": "slots_retired", "id": command_id, "rank": rank, "owner": rank,
                    "step": step, "slots": retired_reply.take().ok_or("Pro in-episode retirement lost its slots")?,
                }),
                Event::PreparedWithFuture { step, future, fits } => json!({
                    "type": "slots_prepared", "id": command_id, "rank": rank, "owner": rank,
                    "step": step, "plan_sha256": digest, "future_capacity": fits,
                    "future_sha256": plan_digest(&serde_json::to_value(future)?)?,
                }),
            };
            if let Some(captured) = capture_step {
                response["capture_step"] = json!(captured);
            }
            emit(&response)?;
            if let Event::Drained(completion) = event {
                drained = Some(completion.step);
                return Ok(Command::Pending);
            }
            }
            let waited = std::time::Instant::now();
            let line = lines.next().ok_or("Pro resident FULL command input closed")??;
            let received = std::time::Instant::now();
            let packet: Value = serde_json::from_str(&line)?;
            schema(&packet)?;
            command_id = field(&packet, "id")?;
            let op: String = field(&packet, "op")?;
            let decoded = match (event, op.as_str()) {
                (Event::Completed(completion) | Event::CompletedWithOverlap { completion, .. }, "commit_slots") => {
                    bind_step(&packet, Some(&(completion.step, digest.clone())))?;
                    Ok(Command::Commit(Box::new(field(&packet, "completions")?)))
                }
                (Event::Completed(completion), "commit_prepare_replay") if live && packet.get("future").is_none() => {
                    bind_step(&packet, Some(&(completion.step, digest.clone())))?;
                    staged = Some(decode_plan_keyed::<RankLocalStepPlan>(&packet, "next_plan_sha256")?);
                    staged_continue = packet["continue_next"].as_bool() == Some(true);
                    staged_vacate = packet_vacate(&packet)?;
                    staged_retire = merged_retire(&packet, rank, completion.step)?.map(note_retire).transpose()?;
                    commit_command(&packet)
                }
                (Event::AwaitCommit(step), "commit_slots" | "commit_prepare_replay") if drained == Some(step) => {
                    drained = None;
                    bind_step(&packet, Some(&(step, digest.clone())))?;
                    if op == "commit_prepare_replay" {
                        if !live || packet.get("future").is_some() {
                            return Err("Pro merged step requires the live profile without a future".into());
                        }
                        staged = Some(decode_plan_keyed::<RankLocalStepPlan>(&packet, "next_plan_sha256")?);
                        staged_continue = packet["continue_next"].as_bool() == Some(true);
                        staged_vacate = packet_vacate(&packet)?;
                        staged_retire = merged_retire(&packet, rank, step)?.map(note_retire).transpose()?;
                    }
                    commit_command(&packet)
                }
                // R2 D-5 O-5b: this rank continued on its own; the receipt
                // carries the coordinator's plan digest once its own part matches.
                (Event::AwaitReceipt { step, batch }, "verify_continue") if live => {
                    let id: StepId = field(&packet, "step")?;
                    let own = plan_digest(&serde_json::to_value(batch)?)?;
                    if id != step || packet["rank_sha256"][rank].as_str() != Some(own.as_str()) {
                        return Err("Pro verify continuation differs from the coordinator's plan".into());
                    }
                    digest = packet["plan_sha256"].as_str().ok_or("Pro verify continuation receipt lacks its digest")?
                        .to_owned();
                    // Retirements of the step this continuation followed.
                    let prior = StepId { epoch: step.epoch, ordinal: step.ordinal.saturating_sub(1) };
                    let retire = merged_retire(&packet, rank, prior)?.map(note_retire).transpose()?.unwrap_or_default();
                    Ok(Command::Receipt { continue_next: packet["continue_next"].as_bool() == Some(true),
                                          vacate: packet_vacate(&packet)?, retire, masks: packet_masks(&packet, rank)? })
                }
                // R2 E-4 F5a: finished spans retire inside the live episode.
                (Event::Committed(step) | Event::Retired(step), "retire_slots")
                    if live && ig_engine::episode_retire_enabled() =>
                {
                    let retired: StepId = field(&packet, "step")?;
                    if retired != step {
                        return Err("Pro in-episode retirement differs from the committed step".into());
                    }
                    let slots: Vec<Retirement> = field(&packet, "slots")?;
                    if let Some(sink) = &finished_sink {
                        for slot in &slots {
                            if let Some(done) = &slot.finished {
                                ProModel::note_finished(sink, slot.request, done.cache_salt.clone(), done.tokens.clone(),
                                    done.prompt_len)?;
                            }
                        }
                    }
                    retired_reply = Some(packet["slots"].clone());
                    Ok(Command::Retire(slots.into_iter().map(|slot| (slot.request, slot.slot)).collect()))
                }
                (Event::Committed(_) | Event::Retired(_), "prepare_rank_local_slots") => {
                    let (plan, next_digest) = decode_typed_plan::<RankLocalStepPlan>(&packet)?;
                    digest = next_digest;
                    if let Some(value) = packet.get("future") {
                        if !live || packet["future_sha256"].as_str() != Some(&plan_digest(value)?) {
                            return Err("Pro overlap preparation request digest differs".into());
                        }
                        let future: ig_engine::pro_overlap::DecodeFuture = field(&packet, "future")?;
                        if future.producer != plan.id {
                            return Err("Pro overlap preparation producer differs".into());
                        }
                        Ok(Command::PrepareOverlap(plan, Box::new(future)))
                    } else {
                        Ok(Command::Prepare(plan))
                    }
                }
                (Event::PreparedWithFuture { step, fits: true, .. },
                 "replay_b32_graph_epoch" | "advance_b32_overlap_followup")
                    if packet.get("future").is_some() =>
                {
                    bind_step(&packet, Some(&(step, digest.clone())))?;
                    let value = packet.get("future").expect("validated future field");
                    if !live || packet["future_sha256"].as_str() != Some(&plan_digest(value)?) {
                        return Err("Pro overlap future digest or profile differs".into());
                    }
                    let future: ig_engine::pro_overlap::DecodeFuture = field(&packet, "future")?;
                    if future.producer != step {
                        return Err("Pro overlap producer differs from the agreed step".into());
                    }
                    let future = Box::new(future);
                    Ok(if op == "advance_b32_overlap_followup" {
                        Command::ContinueFuture(step, future)
                    } else {
                        Command::LaunchWithFuture(step, future)
                    })
                }
                (Event::Armed(step) | Event::Prepared(step) | Event::PreparedWithFuture { step, .. },
                 "replay_b32_graph_epoch") if packet.get("future").is_none() => {
                    bind_step(&packet, Some(&(step, digest.clone())))?;
                    Ok(Command::Launch(step))
                }
                (Event::CommittedWithFuture { next, .. }, "collect_b32_overlap_followup" | "prepare_b32_overlap_followup") => {
                    let (step, checked) = bind_step(&packet, ready_future.as_ref())?;
                    if step != next.id {
                        return Err("Pro overlap successor step differs".into());
                    }
                    digest = checked.to_owned();
                    ready_future = None;
                    if op == "collect_b32_overlap_followup" {
                        Ok(Command::CollectFuture(step))
                    } else {
                        let value = packet.get("future").ok_or("Pro overlap continuation lacks a typed future")?;
                        if packet["future_sha256"].as_str() != Some(&plan_digest(value)?) {
                            return Err("Pro overlap continuation preparation digest differs".into());
                        }
                        let future: ig_engine::pro_overlap::DecodeFuture = field(&packet, "future")?;
                        if future.producer != step {
                            return Err("Pro overlap continuation producer differs".into());
                        }
                        Ok(Command::PrepareFutureContinuation(step, Box::new(future)))
                    }
                }
                (Event::PreparedWithFuture { step, .. }, "collect_b32_overlap_followup")
                    if packet.get("future").is_none() =>
                {
                    bind_step(&packet, Some(&(step, digest.clone())))?;
                    Ok(Command::CollectFuture(step))
                }
                (Event::Committed(step) | Event::Retired(step), op) if op == finish_op => {
                    bind_step(&packet, Some(&(step, digest.clone())))?;
                    Ok(if mixed || live { Command::FinishWithEagerHandoff } else { Command::Finish })
                }
                _ => Err("Pro resident FULL command is out of phase".into()),
            };
            add_exchange_timing(rank, &op, [waited - emitted, received - waited, received.elapsed()]);
            discard(packet);
            decoded
        };
        if live {
            model.run_slot_b32_live_epoch(first, assets.borrow()?, arming, &mut exchange)?;
        } else if mixed {
            model.run_slot_b32_mixed_epoch(first, assets.borrow()?, &mut exchange)?;
        } else {
            model.run_slot_b32_graph_epoch(first, assets.borrow()?, arming, &mut exchange)?;
        }
        self.prepared = None;
        let captures = usize::from(!padded || prior_capture.is_none());
        let mut response = json!({"type":finish_reply,"id":command_id,"rank":rank,"owner":rank,
                      "step":last_commit,"plan_sha256":digest,"captures":captures,"replays":replays});
        if padded && assets.lower.is_some() {
            response["physical_rows"] = json!(physical);
        }
        if let Some(captured) = capture_step {
            if model.resident_b32_capture_step() != Some(captured) {
                return Err("Pro B32 graph finish lost its captured executable".into());
            }
            response["capture_step"] = json!(captured);
        }
        emit(&response)
    }

    pub(super) fn handle(
        &mut self,
        model: &mut ProModel,
        op: &str,
        packet: &Value,
        id: u64,
        rank: usize,
        max_context: usize,
    ) -> R<()> {
        match op {
            "begin_slots" => {
                schema(packet)?;
                if self.prepared.is_some() || self.completed.is_some() {
                    return Err("Pro slot epoch cannot replace an unfinished step".into());
                }
                let epoch: u64 = field(packet, "epoch")?;
                model.begin_slot_epoch(epoch)?;
                self.active = true;
                if let Some(cpu) = super::cpu_pin::listed_cpu("IG_PRO_MAIN_CPUS", rank) {
                    super::cpu_pin::pin_current_thread(&[cpu])?;
                }
                let mut response = json!({"type":"slots_begun","id":id,"rank":rank,"owner":rank,
                    "epoch":epoch,"slots_per_owner":model.slot_capacity(),"max_context":max_context});
                if model.packed_slot_attention_enabled() {
                    response["attention_backend"] = json!("packed_flashmla_v4_eager");
                }
                emit(&response)?;
            }
            "prime_b32_slot_graph" => {
                schema(packet)?;
                if !self.active || self.prepared.is_some() || self.completed.is_some() {
                    return Err("Pro B32 startup capture requires an idle initialized slot epoch".into());
                }
                let assets: GraphAssets = field(packet, "assets")?;
                let step = model.prime_b32_slot_graph(assets.borrow()?)?;
                // Measurement only (for the long-context memory budget): free and
                // total VRAM on this rank once the resident graphs are captured.
                let device = ig_kernels::get_device();
                if let Ok((free, total)) = ig_kernels::mem_info(device) {
                    eprintln!("PRO_MEM_AFTER_PRIME {}", json!({"rank": rank, "device": device, "free_bytes": free,
                        "total_bytes": total}));
                }
                let buckets = model.resident_decode_capture_buckets();
                let mut reply = json!({"type":op,"id":id,"rank":rank,"owner":rank,
                                      "capture_step":step,"captures":buckets.len(),"rows":32});
                if assets.lower.is_some() {
                    reply["physical_buckets"] = json!(buckets);
                }
                emit(&reply)?;
            }
            "prepare_slots" | "prepare_rank_local_slots" => {
                if !self.active || self.prepared.is_some() || self.completed.is_some() {
                    return Err("Pro slot protocol is inactive or has an unfinished step".into());
                }
                let vote = packet.get("full_decode_b32_vote");
                let strict = matches!(vote, Some(Value::Bool(true)));
                let padded = vote.and_then(Value::as_str) == Some("padded");
                if vote.is_some() && (op != "prepare_rank_local_slots" || !(strict || padded)) {
                    return Err("Pro B32 vote requires an explicit rank-local prepare".into());
                }
                let timed = prepare_timing::enabled().then(std::time::Instant::now);
                let (step, digest) = if op == "prepare_rank_local_slots" {
                    let (plan, digest) = decode_typed_plan::<RankLocalStepPlan>(packet)?;
                    let step = plan.id;
                    ig_engine::pro_hbm_serving::note_step(serving_step_shape(&plan, rank));
                    if let Some(clock) = timed {
                        prepare_timing::mark_prefill(plan.mode != ig_engine::pro_schedule::RankLocalMode::Decode, clock.elapsed());
                    }
                    if let Err(error) = model.prepare_rank_local_slot_step(plan) {
                        // The long prefix cache: this owner's long region cannot hold the step
                        // even after eviction; nothing of it is staged. The coordinator discards
                        // it everywhere and retracts a request here instead of this worker failing.
                        // The same for the short region (host write-throughs in flight keep tree
                        // pages locked): `short_room` names the requests instead.
                        let refusal = if let Some(short) = error.downcast_ref::<ig_engine::pro_paged_kv::LongRoomShort>() {
                            ("long_short", &short.requests)
                        } else if let Some(short) = error.downcast_ref::<ig_engine::pro_paged_kv::ShortRoomShort>() {
                            ("short_room", &short.requests)
                        } else {
                            return Err(error);
                        };
                        let mut reply = json!({"type":"slots_prepared","id":id,"rank":rank,"owner":rank,
                            "step":step,"plan_sha256":digest});
                        reply[refusal.0] = json!(refusal.1);
                        emit(&reply)?;
                        self.prepared = Some((step, digest));
                        self.refused = Some(step);
                        return Ok(());
                    }
                    if let Some(clock) = timed {
                        prepare_timing::mark_model(clock.elapsed());
                    }
                    (step, digest)
                } else {
                    let (plan, digest) = decode_plan(packet)?;
                    let step = plan.id;
                    ig_engine::pro_hbm_serving::note_step(format!("step {:?} phase {:?}", plan.id, plan.phase));
                    model.prepare_slot_step(plan)?;
                    (step, digest)
                };
                let mut response = json!({"type":"slots_prepared","id":id,"rank":rank,"owner":rank,
                    "step":step,"plan_sha256":digest,"hbm_reserve_dips":ig_engine::pro_hbm_serving::dips()});
                if strict {
                    response["full_decode_b32_vote"] = json!(model.prepared_full_decode_b32(step)?);
                }
                if padded {
                    // R2 D-2: without the MTP verify graph, MTP decodes eagerly
                    // and no owner votes for the B32 graph.
                    response["full_decode_b32_vote"] = if std::env::var("IG_PRO_NEXTN_MTP").as_deref() == Ok("1")
                        && !model.verify_graph_resident()
                    {
                        Value::Null
                    } else {
                        json!(model.prepared_padded_decode_b32(step)?)
                    };
                    response["capture_step"] = json!(model.resident_b32_capture_step());
                    // Why the vote is null.
                    if std::env::var("IG_PRO_GRAPH_VOTE_REASONS").as_deref() == Ok("1") {
                        response["graph_vote_reason"] = json!(if std::env::var("IG_PRO_NEXTN_MTP").as_deref() == Ok("1")
                            && !model.verify_graph_resident()
                        {
                            "verify_graph_not_resident".to_string()
                        } else {
                            model.prepared_b32_vote_reason(step)
                        });
                    }
                }
                emit(&response)?;
                if let Some(clock) = timed {
                    prepare_timing::finish(rank, clock.elapsed());
                }
                self.prepared = Some((step, digest));
            }
            "launch_slots_b32_graph" => {
                let (step, digest) = self.bound_step(packet)?;
                let assets: GraphAssets = field(packet, "assets")?;
                let completion = model.launch_slot_b32_graph_witness(step, assets.borrow()?)?;
                let response = json!({"type":"slots_done","id":id,"rank":rank,"owner":rank,
                    "plan_sha256":digest,"completion":completion,
                    "decode_graph":{"layers":61,"rows":32,"replays":1}});
                self.completed = Some((step, digest.to_owned()));
                emit(&response)?;
                self.prepared = None;
            }
            "launch_slots" => {
                let (step, digest) = self.bound_step(packet)?;
                let witness = match packet.get("witness") {
                    None => false,
                    Some(value) => value
                        .as_bool()
                        .ok_or("Pro slot witness flag is not Boolean")?,
                };
                let mut quality = None;
                let (completion, witness, timing) = if packet.get("quality_target").is_some() {
                    if !matches!(std::env::var("PRO_R1_NATIVE_8K_QUALITY").as_deref(), Ok("1"))
                        || witness || !matches!(packet.get("timing"), None | Some(Value::Bool(false)))
                    {
                        return Err("Pro quality logits require the explicit untimed 8K probe".into());
                    }
                    let target: i32 = field(packet, "quality_target")?;
                    let (completion, evidence) = model.launch_slot_step_for_quality(step, target)?;
                    quality = Some(evidence);
                    (completion, None, None)
                } else {
                    match packet.get("timing") {
                        None | Some(Value::Bool(false)) => {
                            let (completion, witness) = model.launch_slot_step(step, witness)?;
                            (completion, witness, None)
                        }
                        Some(Value::Bool(true)) => model.launch_slot_step_with_timing(step, witness, true)?,
                        Some(_) => return Err("Pro slot timing flag is not Boolean".into()),
                    }
                };
                let mut response = json!({"type":"slots_done","id":id,"rank":rank,"owner":rank,
                    "plan_sha256":digest,"completion":completion});
                if let Some(witness) = witness {
                    response["witness"] = witness;
                }
                if let Some(timing) = timing {
                    response["timing"] = timing;
                }
                if let Some(quality) = quality {
                    response["quality"] = quality;
                }
                if model.packed_slot_attention_enabled() {
                    self.completed = Some((step, digest.to_owned()));
                }
                emit(&response)?;
                self.prepared = None;
            }
            "commit_slots" => {
                schema(packet)?;
                let (step, digest) = bind_step(packet, self.completed.as_ref())?;
                let done: [RankCompletion; DP_OWNERS] = field(packet, "completions")?;
                model.commit_packed_slot_step(step, &done)?;
                emit(&json!({"type":"slots_committed","id":id,"rank":rank,"owner":rank,
                    "step":step,"plan_sha256":digest}))?;
                self.completed = None;
            }
            "discard_prepared_slots" => {
                let (step, digest) = self.bound_step(packet)?;
                let digest = digest.to_owned();
                if self.refused.take() != Some(step) {
                    model.discard_prepared_slot_step(step)?;
                }
                emit(
                    &json!({"type":"slots_discarded","id":id,"rank":rank,"owner":rank,
                    "step":step,"plan_sha256":digest}),
                )?;
                self.prepared = None;
            }
            "flush_prefix_cache" => {
                // `/flush_cache`: the front end sends it only with nothing live.
                if !self.active || self.prepared.is_some() || self.completed.is_some() {
                    return Err("Pro prefix flush needs an idle slot epoch".into());
                }
                let tier: String = field(packet, "tier")?;
                // Copies still in flight after the wait are an answer (busy), not a worker failure.
                use ig_engine::pro_prefix_cache::FlushOutcome;
                let (device, host, busy) = match model.flush_prefix_cache(&tier)? {
                    FlushOutcome::Flushed { device, host } => (device, host, Value::Null),
                    FlushOutcome::Busy { write_throughs, backups } =>
                        (0, 0, json!({"write_throughs": write_throughs, "backups": backups})),
                };
                emit(&json!({"type":"prefix_flushed","id":id,"rank":rank,"owner":rank,
                             "device_tokens":device,"host_tokens":host,"busy":busy,
                             "cache_stats":model.prefix_cache_stats()}))?;
            }
            "settle_prefix_backups" => {
                // An idle or stopping server: advance the host and disk copies in flight
                // (nothing evicted). The front end sends it only with nothing live.
                if !self.active || self.prepared.is_some() || self.completed.is_some() {
                    return Err("Pro prefix backup settling needs an idle slot epoch".into());
                }
                let wait_ms: u64 = field(packet, "wait_ms")?;
                let (write_throughs, backups) =
                    model.settle_prefix_backups(std::time::Duration::from_millis(wait_ms))?;
                emit(&json!({"type":"prefix_backups_settled","id":id,"rank":rank,"owner":rank,
                             "write_throughs":write_throughs,"backups":backups,
                             "cache_stats":model.prefix_cache_stats()}))?;
            }
            "match_prefix" => {
                // Form B: each owner matches its own requests and locks the hits.
                if !self.active || self.prepared.is_some() {
                    return Err("Pro prefix match needs an idle slot epoch".into());
                }
                let queries: Vec<PrefixQuery> = field(packet, "requests")?;
                let mut hits = Vec::new();
                // One wave: the host-tier load-backs of these matches go as one copy.
                model.begin_prefix_match_wave();
                for query in queries.iter().filter(|query| query.owner == rank) {
                    let cached = model.match_prefix(query.request, query.cache_salt.as_deref(), &query.prompt)?;
                    hits.push(json!({"request": query.request, "cached_tokens": cached}));
                }
                model.finish_prefix_match_wave()?;
                emit(&json!({"type":"prefix_matched","id":id,"rank":rank,"owner":rank,"hits":hits,
                             "cache_stats":model.prefix_cache_stats()}))?;
            }
            "look_up_prefixes" => {
                // Shortest prefill first: what this owner's tree holds of its waiting requests'
                // prompts now, for the order they are admitted in. Locks and loads nothing.
                if !self.active || self.prepared.is_some() {
                    return Err("Pro prefix lookup needs an idle slot epoch".into());
                }
                let mut queries: Vec<WaitingQuery> = field(packet, "requests")?;
                queries.retain(|query| query.owner == rank);
                let requests: Vec<RequestId> = queries.iter().map(|query| query.request).collect();
                let cached = model.look_up_prefixes(self.waiting.update(queries)?)?;
                let hits: Vec<Value> = requests.iter().zip(cached)
                    .map(|(request, cached)| json!({"request": request, "cached_tokens": cached})).collect();
                emit(&json!({"type":"prefixes_looked_up","id":id,"rank":rank,"owner":rank,"hits":hits}))?;
            }
            "release_prefix_matches" => {
                // Prefix cache: this owner's matches of requests cancelled before their first
                // prefill step ran here (no slot retirement comes for them), released between
                // steps as they were matched.
                if !self.active || self.prepared.is_some() {
                    return Err("Pro prefix release needs an idle slot epoch".into());
                }
                let requests: Vec<RequestId> = field(packet, "requests")?;
                model.release_prefix_matches(&requests)?;
                emit(&json!({"type":"prefix_matches_released","id":id,"rank":rank,"owner":rank,
                             "requests":packet["requests"],"cache_stats":model.prefix_cache_stats()}))?;
            }
            "retire_slots" => {
                let step: StepId = field(packet, "step")?;
                let slots: Vec<Retirement> = field(packet, "slots")?;
                for slot in &slots {
                    if let Some(done) = &slot.finished {
                        model.note_finished_tokens(slot.request, done.cache_salt.clone(), done.tokens.clone(), done.prompt_len)?;
                    }
                }
                let pairs = slots
                    .into_iter()
                    .map(|slot| (slot.request, slot.slot))
                    .collect::<Vec<_>>();
                model.retire_slot_requests(step, &pairs)?;
                emit(
                    &json!({"type":"slots_retired","id":id,"rank":rank,"owner":rank,
                    "step":step,"slots":packet["slots"]}),
                )?;
            }
            _ => return Err("Unknown Pro slot operation".into()),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ig_engine::pro_schedule::{Config, ProScheduler};

    /// The owner keeps a waiting request's prompt from the first lookup that names it to the
    /// first that does not; a prompt it never got is an error, not a miss.
    #[test]
    fn waiting_prompts_are_kept_while_the_lookups_name_them() {
        let queries = |entries: Value| -> Vec<WaitingQuery> { serde_json::from_value(entries).unwrap() };
        let request = |ordinal: u64| json!({"epoch": 1, "ordinal": ordinal});
        let mut waiting = WaitingPrompts::default();
        let first = waiting.update(queries(json!([
            {"owner": 2, "request": request(8), "prompt": [3], "cache_salt": null},
            {"owner": 2, "request": request(7), "prompt": [1, 2], "cache_salt": "tenant"}]))).unwrap();
        assert_eq!(first, [(None, &[3u32][..]), (Some("tenant"), &[1, 2][..])]);
        let second = waiting.update(queries(json!([{"owner": 2, "request": request(7)}]))).unwrap();
        assert_eq!(second, [(Some("tenant"), &[1u32, 2][..])]);
        assert_eq!(waiting.0.len(), 1, "a request no longer named is forgotten");
        assert!(waiting.update(queries(json!([{"owner": 2, "request": request(8)}]))).is_err());
    }

    /// D3: a continuation receipt's `masks` hold one list per rank; a rank reads its own.
    #[test]
    fn a_receipt_hands_each_rank_its_masks() {
        assert!(packet_masks(&json!({}), 3).unwrap().is_empty(), "absent: none");
        let mut ranks = vec![json!([]); DP_OWNERS];
        ranks[3] = json!([null, "AAAA"]);
        let packet = json!({"masks": ranks});
        assert_eq!(packet_masks(&packet, 3).unwrap(), vec![None, Some("AAAA".to_string())]);
        assert!(packet_masks(&packet, 2).unwrap().is_empty());
        assert!(packet_masks(&json!({"masks": [[null]]}), 0).is_err(), "eight ranks");
    }

    #[test]
    fn wire_plan_sha_binds_exact_canonical_typed_payload() {
        let mut scheduler = ProScheduler::new(
            Config {
                slots_per_owner: 2,
                max_waiting_per_owner: 2,
                max_context: 128,
                prefill_tokens_per_owner: 1,
            },
            7,
        )
        .unwrap();
        scheduler.submit(3, vec![13], 2).unwrap();
        let plan = scheduler.prepare_step().unwrap().unwrap();
        let wire = serde_json::to_value(plan.as_ref()).unwrap();
        let digest = plan_digest(&wire).unwrap();
        let mut packet = json!({"wire_schema":1,"plan_sha256":digest,"plan":wire});
        assert_eq!(*decode_plan(&packet).unwrap().0, *plan);
        packet["plan"]["ranks"][3]["tokens"][0] = json!(14);
        assert!(decode_plan(&packet).is_err());
        packet["plan"]["ranks"][3]["sequences"][0]["tokens"]["extra"] = json!(true);
        packet["plan_sha256"] = json!(plan_digest(&packet["plan"]).unwrap());
        assert!(decode_plan(&packet).is_err());
    }

    #[test]
    fn compact_sorted_json_matches_sha256sum_of_fixed_bytes() {
        let value: Value = serde_json::from_str(r#"{"z":[{"b":2,"a":1}],"a":true}"#).unwrap();
        let digest = plan_digest(&value).unwrap();
        assert_eq!(
            digest,
            "4f1cc1676b4591a84b76768886f93f659ac89c3c0ff933f4a0dccb6b2ceda86b"
        );
    }

    #[test]
    fn launch_identity_cannot_drift_from_prepare() {
        let mut protocol = SlotProtocol::default();
        let step = StepId {
            epoch: 1,
            ordinal: 2,
        };
        let digest = "d".repeat(64);
        let packet = json!({"step":step,"plan_sha256":digest});
        assert!(protocol.bound_step(&packet).is_err());
        protocol.prepared = Some((step, digest.clone()));
        assert_eq!(
            protocol.bound_step(&packet).unwrap(),
            (step, digest.as_str())
        );
        let packet = json!({"step":{"epoch":1,"ordinal":3},"plan_sha256":digest});
        assert!(protocol.bound_step(&packet).is_err());
    }

    /// The shipped launch spec's B32 graph assets, as the workers read them: the
    /// Q-LoRA RMSNorm cubin is required and pins the launcher's cubin, and both CuTe DSL
    /// cubins come from the cute-norm group; the names older
    /// exported templates carry instead are accepted and ignored, unknown keys refused.
    #[test]
    fn graph_assets_require_the_qlora_cubin() {
        let spec: Value = serde_json::from_str(include_str!("../../../../dsv4pro-serve/launch/r3u.json")).unwrap();
        let expand = |assets: &Value| -> Value {
            serde_json::from_str(&assets.to_string().replace("{kernels}", "/k")).unwrap()
        };
        let shipped = expand(&spec["go"]["assets"]);
        for gone in ["q_lora_bridge", "q_lora_kernel", "cute_runtime"] {
            assert!(shipped.get(gone).is_none(), "{gone}");
        }
        let cubin = &shipped["q_lora_cubin"];
        assert_eq!(cubin["sha256"], ig_engine::PRO_Q_LORA_CUBIN_SHA256);
        assert_eq!(cubin["path"].as_str().unwrap(), "/k/dsv4pro/cute-norm/q_lora_rmsnorm.cubin");
        assert_eq!(shipped["terminal_rms"]["path"].as_str().unwrap(), "/k/dsv4pro/cute-norm/terminal_rmsnorm.cubin");
        let assets: GraphAssets = serde_json::from_value(shipped.clone()).unwrap();
        let borrowed = assets.borrow().unwrap();
        assert_eq!(borrowed.projection.q_lora_cubin.sha256, ig_engine::PRO_Q_LORA_CUBIN_SHA256);
        assert_eq!(borrowed.projection.q_lora_cubin.path, std::path::Path::new(cubin["path"].as_str().unwrap()));
        // An exported template that still names the old entries, with the cubin added.
        let mut exported = shipped.clone();
        for old in ["q_lora_bridge", "q_lora_kernel", "cute_runtime"] {
            exported[old] = shipped["tvm_ffi"].clone();
        }
        assert!(serde_json::from_value::<GraphAssets>(exported.clone()).is_ok());
        // Without the cubin it does not parse; nor does an unknown key.
        exported.as_object_mut().unwrap().remove("q_lora_cubin");
        assert!(serde_json::from_value::<GraphAssets>(exported).is_err());
        let mut unknown = shipped;
        unknown["q_lora_extra"] = unknown["q_lora_cubin"].clone();
        assert!(serde_json::from_value::<GraphAssets>(unknown).is_err());
    }
}

/// Profiling only (`R2_PRO_PREPARE_TIMING=1`): where a worker's
/// `prepare_rank_local_slots` time goes, summarized per plan kind (prefill /
/// decode) every 32 prepares of that kind on every rank.
pub(crate) mod prepare_timing {
    use std::cell::RefCell;
    use std::time::Duration;

    #[derive(Default, Clone, Copy)]
    struct Sums { n: u64, parse: f64, deserialize: f64, round_trip: f64, digest: f64, decode: f64, model: f64, total: f64, line_kb: f64 }

    #[derive(Default)]
    struct State { sums: [Sums; 2], current: Sums, prefill: bool, decode_at: f64 }

    thread_local! { static STATE: RefCell<State> = RefCell::new(State::default()); }

    pub(crate) fn enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("R2_PRO_PREPARE_TIMING").as_deref() == Ok("1"))
    }

    fn ms(d: Duration) -> f64 { d.as_secs_f64() * 1e3 }

    /// The main loop's parse of this packet's line.
    pub(crate) fn parsed(line_bytes: usize, parse: Duration) {
        STATE.with(|s| { let mut s = s.borrow_mut(); s.current = Sums { parse: ms(parse), line_kb: line_bytes as f64 / 1024.0, ..Sums::default() }; });
    }

    pub(crate) fn split(deserialize: Duration, round_trip: Duration, digest: Duration) {
        STATE.with(|s| { let mut s = s.borrow_mut(); s.current.deserialize = ms(deserialize); s.current.round_trip = ms(round_trip); s.current.digest = ms(digest); });
    }

    pub(crate) fn mark_prefill(prefill: bool, decoded: Duration) {
        STATE.with(|s| { let mut s = s.borrow_mut(); s.prefill = prefill; s.current.decode = ms(decoded); s.decode_at = ms(decoded); });
    }

    pub(crate) fn mark_model(elapsed: Duration) {
        STATE.with(|s| { let mut s = s.borrow_mut(); s.current.model = ms(elapsed) - s.decode_at; });
    }

    pub(crate) fn finish(rank: usize, elapsed: Duration) {
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            let kind = usize::from(!s.prefill);
            let c = s.current;
            let t = &mut s.sums[kind];
            t.n += 1; t.parse += c.parse; t.deserialize += c.deserialize; t.round_trip += c.round_trip;
            t.digest += c.digest; t.decode += c.decode; t.model += c.model; t.total += ms(elapsed); t.line_kb += c.line_kb;
            if t.n % 32 == 0 {
                let n = t.n as f64;
                eprintln!("PRO_PREPARE_TIMING {}", serde_json::json!({"rank": rank, "kind": if kind == 0 { "prefill" } else { "decode" },
                    "n": t.n, "parse_ms": t.parse / n, "deserialize_ms": t.deserialize / n, "round_trip_ms": t.round_trip / n,
                    "digest_ms": t.digest / n, "decode_ms": t.decode / n, "model_prepare_ms": t.model / n, "handler_ms": t.total / n,
                    "line_kb": t.line_kb / n}));
            }
        });
    }
}

/// One line naming this rank's part of a served step, for the HBM reserve dip
/// log: the step, its mode, the rank's token count and its spans as
/// `request@positions`.
fn serving_step_shape(plan: &RankLocalStepPlan, rank: usize) -> String {
    let batch = &plan.ranks[rank];
    let spans: Vec<String> = batch.sequences.iter()
        .map(|span| format!("{:?}@{:?}", span.request, span.positions)).collect();
    format!("step {:?} mode {:?} tokens {} spans [{}]", plan.id, plan.mode, batch.tokens.len(), spans.join(" "))
}
