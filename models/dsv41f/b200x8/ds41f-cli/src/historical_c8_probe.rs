//! Run the historical A132 prefill and reset policy under the C8 two-wave load.

use super::closed_loop_batch_probe::closed_loop_dispatch_ledger::ClockAnchor;
use super::{resident_session, GenerationModel, GraphArm, MeasuredPhase, Plan};
use crate::decode40::{
    batch_decode::NativeDecodeBatch, decode_native_sampler::NativeSampler,
    historical_c8_two_owner_requested, run_generate_inner, ResidentPublication,
};
use crate::layer0::EpConfig;
use serde_json::{json, Value};
use std::path::Path;
use std::time::Instant;

const OUTPUT_TOKENS: usize = 16;
const CYCLES: usize = 5;
const WAVE_REQUESTS: usize = 2;
const A132_STAGE_BYTES: u64 = 2_820_096_000;
// Same fixed C8 workload as the reference and the packed scheduler's CPU test.
const INTER_WAVE_PLACEHOLDERS: usize = 55;
const TRAILING_PLACEHOLDERS: usize = 1;

fn placeholder_schedule(warmup: bool) -> [usize; 3] {
    [if warmup { 0 } else { 54 }, INTER_WAVE_PLACEHOLDERS, TRAILING_PLACEHOLDERS]
}

pub(super) fn check_plan(plan: &Plan) -> Result<(), String> {
    if !matches!(plan.prompt_tokens, 16 | 512 | 1024)
        || plan.requests.len() != WAVE_REQUESTS
        || plan.requests.iter().any(|row| row.role != "request")
        || plan.requests[0].prompt_sha256 == plan.requests[1].prompt_sha256
    {
        return Err(
            "Historical C8 requires two distinct frozen requests at N16, N512 or N1024".into(),
        );
    }
    Ok(())
}

struct Runtime<'a> {
    dir: &'a Path,
    out: &'a Path,
    plan: &'a Plan,
    ep: EpConfig,
    session: Option<Value>,
    graph_owner: Option<String>,
    request_count: u64,
    placeholder: Option<NativeDecodeBatch>,
    placeholder_sampler: Option<NativeSampler>,
    placeholder_replays: u64,
    last_launch: Option<u64>,
}

impl Runtime<'_> {
    fn session_identity(&self) -> Result<String, String> {
        let session = serde_json::to_vec(&self.session).map_err(|error| error.to_string())?;
        Ok(crate::tapio::sha256_hex(&session))
    }

    fn observe_launch(&mut self, sequence: u64) -> Result<(), String> {
        if sequence == 0 || self.last_launch.is_some_and(|prior| prior.checked_add(1) != Some(sequence)) {
            return Err("Historical C8 native launch sequence has a gap".into());
        }
        self.last_launch = Some(sequence);
        Ok(())
    }

    fn run_placeholders(
        &mut self,
        count: usize,
        model: &mut GenerationModel,
        clock: &ClockAnchor,
        dispatches: &mut Vec<Value>,
    ) -> Result<(), String> {
        for _ in 0..count {
            let real = model.retained_graph.as_ref().ok_or("Historical C8 needs the real graph first")?;
            let warm_eager = self.placeholder.is_none();
            if warm_eager {
                let mut idle = NativeDecodeBatch::new(
                    &model.geo, &model.topo, 1, self.plan.prompt_tokens + OUTPUT_TOKENS,
                )?;
                idle.enable_historical_placeholder_graph(self.plan.rank as i32, real, &model.weights)?;
                self.placeholder = Some(idle);
            }
            let idle = self.placeholder.as_mut().ok_or("Historical C8 placeholder lost its owner")?;
            let sampler = self.placeholder_sampler.as_ref().ok_or("Missing historical placeholder sampler")?;
            let started = Instant::now();
            idle.step_historical_placeholder(real, &model.geo, &model.topo, &mut model.weights, sampler)?;
            let returned = Instant::now();
            let witness = idle.take_dispatch_graph_witness();
            let mut dispatch = json!({
                "phase": "decode", "path": "eager", "started_ns": clock.at(started)?,
                "returned_ns": clock.at(returned)?, "width": 1, "rows": [],
            });
            if let Some(witness) = witness {
                if warm_eager || witness.width != 1
                    || self.graph_owner.as_deref() == Some(witness.owner.to_string().as_str())
                {
                    return Err("Historical placeholder recorded the wrong native graph owner or width".into());
                }
                self.observe_launch(witness.sequence)?;
                self.placeholder_replays += 1;
                dispatch["path"] = json!("native_graph");
                dispatch["graph_launch"] = json!({
                    "api": "cudaGraphLaunch", "owner": witness.owner.to_string(),
                    "width": witness.width, "sequence": witness.sequence,
                });
            } else if !warm_eager {
                return Err("Historical C8 placeholder did not replay its native graph".into());
            }
            dispatches.push(dispatch);
        }
        Ok(())
    }

    fn cycle(
        &mut self,
        index: usize,
        inputs: &[Vec<usize>],
        model: &mut GenerationModel,
    ) -> Result<Value, String> {
        let path = self.out.join(format!("cycle-{index}"));
        let clock = ClockAnchor::sample()?;
        let mut submitted = clock.origin();
        let mut requests = Vec::with_capacity(WAVE_REQUESTS);
        let mut dispatches = Vec::with_capacity(WAVE_REQUESTS * OUTPUT_TOKENS);
        let mut checks = Vec::with_capacity(WAVE_REQUESTS);
        let two_owner = self.placeholder_sampler.is_some();
        let schedule = if two_owner { placeholder_schedule(index == 0) } else { [0; 3] };
        for (request, (ids, row)) in inputs.iter().zip(&self.plan.requests).enumerate() {
            self.run_placeholders(schedule[request], model, &clock, &mut dispatches)?;
            let submitted_ns = clock.at(submitted)?;
            let mut next_submission = None;
            let mut on_completion = |ready| next_submission = Some(ready);
            let mut publication = ResidentPublication {
                origin: clock.origin(),
                on_completion: &mut on_completion,
            };
            let report = run_generate_inner(
                self.dir,
                &path,
                ids,
                OUTPUT_TOKENS,
                None,
                Some(40),
                false,
                GraphArm::Replay,
                Some(self.ep.clone()),
                Some(model),
                false,
                false,
                Some(&mut publication),
            )?;
            submitted =
                next_submission.ok_or("Historical C8 request did not publish completion")?;
            let tokens = report["generated_token_ids"]
                .as_array()
                .ok_or("Missing baseline output IDs")?;
            if !tokens
                .iter()
                .map(Value::as_u64)
                .eq(row.expected_ids.iter().map(|&id| Some(id as u64)))
                || report["input_sha256"] != row.prompt_sha256
            {
                return Err(format!(
                    "Historical C8 frozen history differs at request {request}: {tokens:?}"
                ));
            }
            let session = resident_session(&report["engine_session"], self.plan.rank)?;
            if self.session.as_ref().is_some_and(|old| *old != session) {
                return Err("Historical C8 EP session changed between requests".into());
            }
            self.session = Some(session);

            let graph = &report["graph_replay_all"];
            let owner = &graph["torch_model_owner"];
            let id = owner["owner_id"]
                .as_u64()
                .filter(|&id| id != 0)
                .ok_or("Historical C8 native owner missing")?
                .to_string();
            let resident = &graph["resident_request"];
            let is_reset = self.request_count != 0;
            let reset = &resident["reset"];
            let reset_bytes = match self.plan.prompt_tokens {
                16 => 6_025_760,
                512 => 16_552_480,
                1024 => 27_406_880,
                _ => return Err("Unexpected historical prompt length".into()),
            };
            let prefill_bytes = self.plan.prompt_tokens * 129_280 * size_of::<f32>();
            let capture = &report["prefill_logits_capture"];
            let stage = &report["token_ready"]["first_gap_phases"];
            if graph["steps_replayed"] != 15
                || graph["eager_prefix_steps"] != 0
                || owner["cumulative_replays"] != (self.request_count + 1) * 15
                || self.graph_owner.as_ref().is_some_and(|old| *old != id)
                || resident["reused"] != is_reset
                || resident["captures_in_request"] != usize::from(!is_reset)
                || (is_reset && reset["bytes"] != reset_bytes)
                || (!is_reset && !reset.is_null())
                || stage["stage_rechecked_bytes"] != A132_STAGE_BYTES
                || stage["stage_proof_reused"] != false
                || capture["bytes"] != prefill_bytes
                || capture["rows"] != self.plan.prompt_tokens
                || capture["last_only"] != false
                || report["logits_evidence"]["decode_step_rows_read"] != 0
            {
                return Err(format!("Historical C8 policy differs at request {}: capture={capture} stage={stage} reset={reset}", self.request_count));
            }
            self.graph_owner = Some(id.clone());

            let publication = &report["resident_publication"];
            let ready_ns = publication["ready_ns"]
                .as_array()
                .ok_or("Historical C8 lost publication edges")?
                .iter()
                .map(|value| clock.absolute(value.as_u64().ok_or("Invalid publication time")?))
                .collect::<Result<Vec<_>, _>>()?;
            if ready_ns.len() != OUTPUT_TOKENS
                || ready_ns[OUTPUT_TOKENS - 1] != clock.at(submitted)?
            {
                return Err(
                    "Historical C8 client completion differs from engine publication".into(),
                );
            }
            let prefill_start = clock.absolute(
                publication["prefill_started_ns"]
                    .as_u64()
                    .ok_or("Historical C8 prefill launch is missing")?,
            )?;
            dispatches.push(json!({
                "phase": "prefill", "path": "eager", "started_ns": prefill_start,
                "returned_ns": ready_ns[0],
                "rows": [{"request": request, "token_range": [0, self.plan.prompt_tokens]}],
            }));
            let replays = publication["replays"]
                .as_array()
                .ok_or("Historical C8 graph edges are missing")?;
            for (step, replay) in replays.iter().enumerate() {
                let prediction = step + 1;
                let start = clock.absolute(
                    replay["started_ns"]
                        .as_u64()
                        .ok_or("Historical C8 replay clock is missing")?,
                )?;
                if replay["owner"] != id
                    || !(ready_ns[step] <= start && start < ready_ns[prediction])
                {
                    return Err(
                        "Historical C8 replay escaped the actual output publication edges".into(),
                    );
                }
                let sequence = if two_owner {
                    let actual = replay["sequence"].as_u64().ok_or("Missing historical graph launch witness")?;
                    self.observe_launch(actual)?;
                    actual
                } else {
                    self.request_count * 15 + prediction as u64
                };
                dispatches.push(json!({
                    "phase": "decode", "path": "native_graph", "started_ns": start,
                    "returned_ns": ready_ns[prediction],
                    "graph_launch": {"api": "cudaGraphLaunch", "owner": id, "width": 1,
                                     "sequence": sequence},
                    "rows": [{"request": request, "prediction": prediction,
                              "context_len": self.plan.prompt_tokens + prediction, "input_token": tokens[step]}],
                }));
            }
            requests.push(json!({
                "index": request, "input_sha256": row.prompt_sha256,
                "seed": row.sample_seed.ok_or("Missing frozen workload seed")?,
                "token_ids": tokens, "submitted_ns": submitted_ns, "ready_ns": ready_ns,
                "refill_of": (request == 1).then_some(0),
            }));
            let mut policy = json!({
                "index": request, "full_prefill_logits_d2h_bytes": prefill_bytes,
                "decode_logits_d2h_bytes": 0, "stage_rechecked_bytes": A132_STAGE_BYTES,
                "host_prefill_top2": true, "request_cache_reset": reset,
            });
            let verified = &report["stage_cache"]["reverify"];
            if verified["method"].is_string() {
                policy["stage_verification"] = verified.clone();
                policy["stage_verify_ns"] = stage["stage_verify_ns"].clone();
            }
            checks.push(policy);
            self.request_count += 1;
        }
        self.run_placeholders(schedule[2], model, &clock, &mut dispatches)?;
        let mut cycle = json!({
            "cycle": index.saturating_sub(1), "start_ns": clock.at(clock.origin())?,
            "end_ns": clock.at(Instant::now())?, "preemptions": 0,
            "requests": requests, "dispatches": dispatches, "historical_policy": checks,
        });
        if two_owner {
            let session = resident_session(
                &model.weights.ep_session_json().ok_or("Missing historical C8 EP session")?, self.plan.rank,
            )?;
            if self.session.as_ref() != Some(&session) {
                return Err("Historical C8 placeholder moved the resident EP session".into());
            }
            cycle["ep_session_identity"] = json!(self.session_identity()?);
        }
        Ok(cycle)
    }
}

pub(super) fn run(
    dir: &Path,
    out: &Path,
    model: &mut GenerationModel,
    plan: &Plan,
    ep: EpConfig,
    inputs: &[Vec<usize>],
    load_ns: u64,
    phase: &MeasuredPhase,
) -> Result<Value, String> {
    let mut runtime = Runtime {
        dir,
        out,
        plan,
        ep,
        session: None,
        graph_owner: None,
        request_count: 0,
        placeholder: None,
        placeholder_sampler: historical_c8_two_owner_requested()?.then(|| NativeSampler::load(1)).transpose()?,
        placeholder_replays: 0,
        last_launch: None,
    };
    let warmup = runtime.cycle(0, inputs, model)?;
    phase.boundary("ready", "go")?;
    let cycles = (1..=CYCLES)
        .map(|index| runtime.cycle(index, inputs, model))
        .collect::<Result<Vec<_>, _>>()?;
    phase.boundary("done", "closed")?;
    let placeholder_closed = runtime.placeholder.take().map(|mut idle| {
        idle.finish_graph()?.ok_or("Missing historical placeholder graph close receipt".to_owned())
    }).transpose()?;
    if let Some(placeholder) = &placeholder_closed {
        let expected = placeholder_schedule(true).iter().sum::<usize>() - 1
            + CYCLES * placeholder_schedule(false).iter().sum::<usize>();
        if placeholder["real_replays"] != expected || runtime.placeholder_replays != expected as u64
            || placeholder["owner"]["owner_id"].as_u64().map(|id| id.to_string()) == runtime.graph_owner
            || placeholder["other_graph_upload_bindings"].as_u64().unwrap_or(0) == 0
        {
            return Err("Historical placeholder native teardown, replay count or upload protection differs".into());
        }
    }
    let mut retained = model
        .retained_graph
        .take()
        .ok_or("Historical C8 lost the native owner")?;
    let closed = retained
        .graph
        .finish_torch_model()?
        .ok_or("Historical C8 native teardown failed")?;
    if closed["real_replays"] != runtime.request_count * 15 {
        return Err("Historical C8 native owner omitted replays at teardown".into());
    }
    let mut result = json!({
        "state": "R10_HISTORICAL_C8_LIVE_DIAGNOSTIC_PASS", "formal_performance_qualification": false,
        "rank": plan.rank, "pid": std::process::id(), "purpose": plan.purpose, "prompt_tokens": plan.prompt_tokens,
        "loaded_once": true, "warmups_excluded": true, "load_ns": load_ns,
        "ep_session_identity": runtime.session_identity()?, "ep_session_stable": true,
        "token_ready_boundary": "request_output_publication",
        "prefill_boundary": "first_prefill_dispatch_to_first_output_publication",
        "graph_owner_closed": closed, "warmup": warmup, "cycles": cycles,
    });
    if let Some(placeholder) = placeholder_closed {
        result["placeholder_graph_owner_closed"] = placeholder;
    }
    Ok(result)
}

const N16_PROMPT_TOKENS: usize = 16;
const N16_WIDTH: usize = 8;
const N16_CASES: usize = 4;
const N16_SEED_BYTES: usize = 6_025_760;
const N512_PROMPT_TOKENS: usize = 512;
const N512_WIDE_WIDTH: usize = 32;

fn historical_wave_width(plan: &Plan) -> usize {
    if plan.purpose == super::HISTORICAL_N512_WIDE_WARMED_PURPOSE {
        N512_WIDE_WIDTH
    } else {
        N16_WIDTH
    }
}
const N512_SEED_BYTES: usize = 16_552_480;
const DENY_COMPILER_SHA256: &str = "581521a6810396c1d02a2bbbe9fde30bd4810496d43cd2248e8807889e8bad0a";

pub(super) fn check_n16_wave_plan(plan: &Plan, warmed: bool) -> Result<(), String> {
    check_width8_wave_plan(plan, N16_PROMPT_TOKENS, warmed)
}

pub(super) fn check_n512_wave_plan(plan: &Plan, warmed: bool) -> Result<(), String> {
    check_width8_wave_plan(plan, N512_PROMPT_TOKENS, warmed)
}

fn check_width8_wave_plan(plan: &Plan, prompt: usize, warmed: bool) -> Result<(), String> {
    let rows = &plan.requests;
    let width = historical_wave_width(plan);
    if width == N512_WIDE_WIDTH && (prompt != N512_PROMPT_TOKENS || !warmed) {
        return Err("Historical width 32 requires warmed N512".into());
    }
    let requested = if warmed { 2 * width } else { width };
    if plan.prompt_tokens != prompt || rows.len() != requested {
        return Err(format!("Historical N{prompt} diagnostic requires {requested} requests per rank"));
    }
    let distinct: std::collections::BTreeSet<_> = rows[..N16_CASES].iter()
        .map(|request| &request.prompt_sha256).collect();
    if distinct.len() != N16_CASES || rows.iter().enumerate().any(|(i, row)| {
        let case = &rows[i % N16_CASES];
        row.role != "request" || row.expected_ids.len() != OUTPUT_TOKENS
            || row.sample_seed.is_none() || row.prompt_sha256 != case.prompt_sha256
            || row.expected_ids != case.expected_ids || row.sample_seed != case.sample_seed
    }) {
        return Err(format!("Historical N{prompt} requires four frozen cases repeated in fixed issue order"));
    }
    Ok(())
}

pub(super) fn admit_n16_wave_environment(warmed: bool) -> Result<(), String> {
    for name in [
        "DS41F_HEAD_F32", "DS41F_DEVICE_TOP2", "DS41F_R10_DISPATCH_LEDGER",
        "DS41F_COMPRESS_PROJ_FP32", "DS41F_COMPRESS_PREFILL_NATIVE_FAST_MATH",
    ] {
        if std::env::var(name).as_deref() != Ok("1") {
            return Err(format!("Historical N16 wave requires {name}=1"));
        }
    }
    for name in [
        "DS41F_R10_BATCH_PACKED_PREFILL", "DS41F_R10_NATIVE_DECODE_INDEX_K",
        "DS41F_R10_NATIVE_INDEX_K_ALL", "DS41F_R10_NATIVE_PAGED_INDEX",
        "DS41F_R9_PREFILL_LAST_LOGITS_ONLY", "DS41F_R9_PREFILL_SEED_FINGERPRINT_ONLY",
        "DS41F_R9_COMPRESS_REUSE_COMPLETED_PAGES", "DS41F_R9_SWA_SEED_TAIL_CHECK",
        "DS41F_R9_SWA_SEED_RECORD_SF", "DS41F_R9_SWA_SEED_BATCH_SF",
        "DS41F_R10_SWA_DEVICE_SEED", "DS41F_R10_RESET_DEVICE_COMPARE",
        "DS41F_RESIDENT_STAGE_VERIFY_ONCE",
        "DS41F_PREFILL_DIAG", "DS41F_TAPS", "DS41F_LOGITS_ROW",
        "DS41F_R10_MOE_DIRECT_SYM_INPUTS", "DS41F_R10_NATIVE_PREFILL_CANDIDATES",
        "DS41F_R10_NATIVE_PREFILL_INDEX_SELECT", "DS41F_R10_NATIVE_PREFILL",
        "DS41F_R10_NATIVE_ENGRAM_HASH_COMPARE",
    ] {
        match std::env::var(name).as_deref() {
            Ok("" | "0") | Err(std::env::VarError::NotPresent) => {}
            _ => return Err(format!("Historical N16 wave requires {name} to be inactive")),
        }
    }
    let parallel = std::env::var("DS41F_R10_HISTORICAL_PARALLEL_STAGE");
    let native_kv = std::env::var("DS41F_R10_NATIVE_DECODE_KV");
    if warmed {
        if parallel.as_deref() != Ok("1") || native_kv.as_deref() != Ok("1") {
            return Err("Warmed historical N16 requires parallel exact expert checks and private native idle KV".into());
        }
    } else if !matches!(parallel.as_deref(), Ok("" | "0") | Err(std::env::VarError::NotPresent)) {
        return Err("Historical N16 one-wave anchor requires its serial expert checks".into());
    }
    require_pinned_compiler_denial()
}

fn require_pinned_compiler_denial() -> Result<(), String> {
    let compiler = std::path::PathBuf::from(std::env::var_os("DG_JIT_NVCC_COMPILER")
        .ok_or("Historical diagnostic requires the pinned compiler-denial wrapper")?);
    let meta = std::fs::symlink_metadata(&compiler).map_err(|e| e.to_string())?;
    if !compiler.is_absolute() || !meta.is_file() || meta.len() != 2_501
        || crate::tapio::sha256_hex(&std::fs::read(compiler).map_err(|e| e.to_string())?)
            != DENY_COMPILER_SHA256
    {
        return Err("Historical diagnostic compiler-denial wrapper identity differs".into());
    }
    require_no_compiler_requests()
}

/// The R9 teacher environment this historical diagnostic was recorded in: the stage directory
/// that holds the task-owned JIT root, the compiler-denying CUDA_HOME, and the directory where
/// the denial wrapper records compiler requests. They are deployment paths, so they come from
/// `DS41F_HISTORICAL_STAGE_DIR`, `DS41F_HISTORICAL_NO_COMPILE_CUDA_HOME` and
/// `DS41F_HISTORICAL_JIT_REQUESTS_DIR`; without them the diagnostic refuses to run.
fn historical_paths() -> Result<(std::ffi::OsString, std::ffi::OsString, std::ffi::OsString), String> {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty())
        .ok_or_else(|| format!("Historical diagnostic requires {name}"));
    Ok((var("DS41F_HISTORICAL_STAGE_DIR")?, var("DS41F_HISTORICAL_NO_COMPILE_CUDA_HOME")?,
        var("DS41F_HISTORICAL_JIT_REQUESTS_DIR")?))
}

fn require_no_compiler_requests() -> Result<(), String> {
    let job = std::env::var("DS41F_RUN_ID").map_err(|e| e.to_string())?;
    let root = std::env::var_os("R9_TEACHER_JIT_ROOT").ok_or("Missing task-owned JIT stage")?;
    let root = Path::new(&root);
    let name = format!("r9-teacher-{job}");
    let (stage, no_compile, requests_root) = historical_paths()?;
    if root.parent() != Some(Path::new(&stage))
        || root.file_name().and_then(|x| x.to_str()) != Some(&name)
        || std::env::var_os("CUDA_HOME").as_deref() != Some(no_compile.as_os_str())
    {
        return Err("Historical diagnostic requires the historical no-compile paths".into());
    }
    let requests = Path::new(&requests_root).join(format!("r9-teacher-jit-requests-{job}"));
    let meta = std::fs::symlink_metadata(&requests).map_err(|e| e.to_string())?;
    if !meta.is_dir() || std::fs::read_dir(requests).map_err(|e| e.to_string())?.next().is_some() {
        return Err("Historical diagnostic recorded a compiler request".into());
    }
    Ok(())
}

pub(super) fn check_n512_packed_plan(plan: &Plan) -> Result<(), String> {
    check_plan(plan)?;
    if plan.prompt_tokens != 512 || plan.requests.iter().any(|row| row.sample_seed.is_none()) {
        return Err("Historical packed prefill requires two distinct frozen N512 requests with seeds".into());
    }
    Ok(())
}

pub(super) fn admit_n512_packed_environment() -> Result<(), String> {
    for name in [
        "DS41F_HEAD_F32", "DS41F_REF_ARITH", "DS41F_COMPRESS_PROJ_FP32",
        "DS41F_COMPRESS_PREFILL_NATIVE_FAST_MATH", "DS41F_R10_NATIVE_DECODE_KV",
    ] {
        if std::env::var(name).as_deref() != Ok("1") {
            return Err(format!("Historical N512 packed prefill requires {name}=1"));
        }
    }
    for name in [
        "DS41F_R10_NATIVE_DECODE_INDEX_K", "DS41F_R10_NATIVE_INDEX_K_ALL",
        "DS41F_R10_NATIVE_PAGED_INDEX", "DS41F_R10_NATIVE_PREFILL",
        "DS41F_PREFILL_TOP2", "DS41F_PREFILL_DIAG", "DS41F_TAPS",
        "DS41F_R10_PACKED_PREFILL_BASELINE", "DS41F_R10_PACKED_PREFILL_POST_PUBLICATION_RESET",
        "DS41F_R10_PREFILL_REUSE_GATHERED_KV", "DS41F_R10_PREFILL_MLA_REUSE_NATIVE_CONTEXT",
        "DS41F_R10_PREFILL_MOE_DIRECT_SYM_INPUTS", "DS41F_R10_PREFILL_S14_PACKED_SF",
        "DS41F_R10_BATCH_FIRST_DIFF", "DS41F_R10_NATIVE_ENGRAM_HASH_COMPARE",
    ] {
        if !matches!(std::env::var(name).as_deref(), Ok("" | "0") | Err(std::env::VarError::NotPresent)) {
            return Err(format!("Historical N512 packed prefill requires {name} to be inactive"));
        }
    }
    require_pinned_compiler_denial()
}

pub(super) fn run_n512_packed(
    model: &mut GenerationModel,
    plan: &Plan,
    inputs: Vec<Vec<usize>>,
    plan_bytes: &[u8],
    load_ns: u64,
    phase: &MeasuredPhase,
) -> Result<Value, String> {
    use crate::decode40::{
        batch_decode::PackedPrefillRequest, bit_diff, build_caches, resident_graph, run_prompt_forward,
        top2_row, with_historical_c8_real_policy, SeedProbeOptions,
    };
    use crate::model40::{PrefillCapture, TapSink};

    const PROMPT: usize = 512;
    let [first, second] = inputs.as_slice() else {
        return Err("Missing the two historical N512 prompts".into());
    };
    let requests = [
        PackedPrefillRequest { request: 0, slot: 0, prompt: first, tokens: 0..PROMPT },
        PackedPrefillRequest { request: 1, slot: 1, prompt: second, tokens: 0..PROMPT },
    ];
    let original_attention = match std::env::var("DS41F_R10_HISTORICAL_N512_PACKED_ORIGINAL_ATTENTION").as_deref() {
        Ok("1") => true,
        Ok("0" | "") | Err(std::env::VarError::NotPresent) => false,
        _ => return Err("DS41F_R10_HISTORICAL_N512_PACKED_ORIGINAL_ATTENTION must be 0 or 1".into()),
    };
    if original_attention {
        crate::layer0::set_logits_full(true);
    }
    let mut batch = NativeDecodeBatch::new(&model.geo, &model.topo, 2, PROMPT + OUTPUT_TOKENS)?;
    let clock = ClockAnchor::sample()?;
    phase.boundary("ready", "go")?;
    let batch_started = clock.at(Instant::now())?;
    let (tokens, published, work, packed_captures) =
        batch.prefill_historical_n512(model, &requests, original_attention)?;
    let batch_published = clock.at(published)?;
    drop(batch);

    let options = SeedProbeOptions {
        swa_tail_check: None, reuse_completed_pages: false, direct_swa_scales: false,
        batch_swa_scales: false, bound_tables: false,
    };
    let seed = |model: &mut GenerationModel, capture: &PrefillCapture| {
        resident_graph::verify_historical_n512_capture(&model.geo, capture)?;
        let (seed, _, _, _) = with_historical_c8_real_policy(true, || {
            crate::decbuf::in_resident_prefill(|| crate::allocpool::outside_slots(|| {
                build_caches(&model.geo, &model.topo, capture, Default::default(), Default::default(),
                    PROMPT, OUTPUT_TOKENS, &mut model.weights, false, &options)
            }))
        })?;
        Ok::<_, String>(seed)
    };
    let base_session = resident_session(
        &model.weights.ep_session_json().ok_or("Packed prefill did not execute EP")?,
        plan.rank,
    )?;
    let row_bytes = model.geo.vocab * size_of::<f32>();
    let mut controls = Vec::with_capacity(2);
    for (lane, ids) in inputs.iter().enumerate() {
        let legacy_started = clock.at(Instant::now())?;
        let mut legacy = PrefillCapture::new(PROMPT, PROMPT - 1);
        let mut sink = TapSink::collect();
        model.weights.set_decode_mode(true);
        crate::layer0::set_logits_full(true);
        let legacy_work = with_historical_c8_real_policy(true, || crate::decbuf::in_resident_prefill(|| {
            if original_attention {
                prove_historical_scalar_prefill(model, ids, &mut legacy, &mut sink).map(Some)
            } else {
                run_prompt_forward(&model.geo, &model.topo, ids, &mut model.weights,
                    &model.tap_layers, &mut legacy, &mut sink, false, "historical N512 scalar control")?;
                Ok::<_, String>(None)
            }
        }))?;
        let logits = legacy.logits.as_deref().ok_or("Historical scalar prefill omitted logits")?;
        let top = logits.get((PROMPT - 1) * row_bytes..)
            .ok_or("Historical scalar prefill omitted the completion row")
            .and_then(|row| top2_row(row).map_err(|_| "Historical scalar prefill logits are malformed"))?;
        let legacy_published = clock.at(Instant::now())?;
        controls.push((legacy, legacy_started, legacy_published, top, legacy_work));
    }
    let mut rows = Vec::with_capacity(2);
    let mut all_equal = work["native_tail_differences"].as_array()
        .ok_or("Missing historical native tail evidence")?.is_empty();
    for (lane, (mut packed, (mut legacy, legacy_started, legacy_published, top, legacy_work))) in
        packed_captures.into_iter().zip(controls).enumerate()
    {
        let original_work = if let Some(scalar) = legacy_work {
            let packed_taps = json!(packed.historical_taps.take().ok_or("Missing packed tap census")?);
            let packed_attention = &work["legacy_attention_steps"][lane];
            let attention_equal = packed_attention == &scalar["attention_steps"];
            let tap_work_equal = packed_taps == scalar["tap_calls_and_materialized_bytes"];
            all_equal &= attention_equal && tap_work_equal;
            Some(json!({
                "same_attention_steps": attention_equal,
                "same_tap_work": tap_work_equal,
                "packed_attention_steps": packed_attention,
                "packed_tap_calls_and_materialized_bytes": packed_taps,
                "scalar": scalar,
            }))
        } else {
            None
        };
        let packed_seed = seed(model, &packed)?;
        let legacy_seed = seed(model, &legacy)?;
        let current = resident_session(
            &model.weights.ep_session_json().ok_or("Historical scalar prefill did not execute EP")?,
            plan.rank,
        )?;
        if current != base_session {
            return Err("Historical N512 prefill comparison changed its EP transport".into());
        }
        let seed_check = resident_graph::compare_historical_n512_seeds(&model.geo, &legacy_seed, &packed_seed)?;

        let legacy_logits = legacy.logits.take().ok_or("Missing verified scalar logits")?;
        let packed_logits = packed.logits.take().ok_or("Missing verified packed logits")?;
        let (different_bytes, first_byte) = bit_diff(&legacy_logits, &packed_logits);
        let layer_sources = legacy.sources.iter().map(|(&layer, old)| {
            let new = &packed.sources[&layer];
            json!({
                "layer": layer,
                "projection_different_bytes": bit_diff(&legacy.attn_normed[&layer], &packed.attn_normed[&layer]).0,
                "pre_rope_different_bytes": bit_diff(&old.pre_rope, &new.pre_rope).0,
                "dense_different_bytes": bit_diff(&old.dense, &new.dense).0,
                "packed_page_different_bytes": bit_diff(&old.store, &new.store).0,
            })
        }).collect::<Vec<_>>();
        let swa_input_different_layers = legacy.kv_swa.iter()
            .filter(|(layer, value)| **value != packed.kv_swa[*layer])
            .map(|(&layer, _)| layer).collect::<Vec<_>>();
        let teacher = plan.requests[lane].expected_ids[0];
        let same_token = top.nonfinite == 0 && top.top1 == tokens[lane] && top.top1 == teacher;
        all_equal &= different_bytes == 0 && same_token && seed_check["all_equal"] == true
            && swa_input_different_layers.is_empty()
            && layer_sources.iter().all(|source| [
                "projection_different_bytes", "pre_rope_different_bytes",
                "dense_different_bytes", "packed_page_different_bytes",
            ].into_iter().all(|field| source[field] == 0));
        let mut row = json!({
            "request": lane, "input_sha256": plan.requests[lane].prompt_sha256,
            "legacy_prefill_started_ns": legacy_started, "legacy_first_token_ns": legacy_published,
            "packed_first_token_ns": batch_published, "legacy_token": top.top1,
            "packed_token": tokens[lane], "teacher_token": teacher, "legacy_nonfinite_terminal_logits": top.nonfinite,
            "logits": {
                "rows": PROMPT, "bytes": legacy_logits.len(), "different_bytes": different_bytes,
                "first_byte_offset": first_byte, "first_row": first_byte.map(|offset| offset / row_bytes),
                "first_column": first_byte.map(|offset| (offset % row_bytes) / size_of::<f32>()),
                "legacy_sha256": crate::tapio::sha256_hex(&legacy_logits),
                "packed_sha256": crate::tapio::sha256_hex(&packed_logits),
            },
            "legacy_seed": seed_check,
            "source_capture": layer_sources,
            "swa_input_different_layers": swa_input_different_layers,
        });
        if let Some(original_work) = original_work {
            row["legacy_prefill_work"] = original_work;
        }
        rows.push(row);
    }
    phase.boundary("done", "closed")?;
    require_no_compiler_requests()?;
    Ok(json!({
        "state": if all_equal { "R10_HISTORICAL_N512_PAIRED_PREFILL_EXACT" }
                  else { "R10_HISTORICAL_N512_PAIRED_PREFILL_MISMATCH" },
        "purpose": plan.purpose, "rank": plan.rank, "pid": std::process::id(),
        "plan_sha256": crate::tapio::sha256_hex(plan_bytes), "load_ns": load_ns,
        "prompt_tokens": PROMPT, "packed_prefill_started_ns": batch_started,
        "packed_first_token_ns": batch_published, "packed_work": work, "requests": rows,
        "ep_session_identity": crate::tapio::sha256_hex(&serde_json::to_vec(&base_session).map_err(|e| e.to_string())?),
        "compiler_requests": 0, "formal_paired_blocks": 0,
    }))
}

pub(super) fn admit_n512_wave_environment(warmed: bool, width32: bool) -> Result<(), String> {
    if width32 && HistoricalN512OriginalWork::from_env(N512_PROMPT_TOKENS, warmed)?.is_none() {
        return Err("Historical N512 width 32 requires a verified original-work oracle".into());
    }
    admit_n512_packed_environment()?;
    for name in ["DS41F_DEVICE_TOP2", "DS41F_R10_HISTORICAL_PARALLEL_STAGE", "DS41F_R10_DISPATCH_LEDGER"] {
        if std::env::var(name).as_deref() != Ok("1") {
            return Err(format!("Historical N512 width-eight wave requires {name}=1"));
        }
    }
    for name in [
        "DS41F_R10_BATCH_PACKED_PREFILL", "DS41F_R10_CLOSED_LOOP_GRAPH",
        "DS41F_R10_CLOSED_LOOP_PLACEHOLDER_GRAPH", "DS41F_RESIDENT_STAGE_VERIFY_ONCE",
        "DS41F_R9_PREFILL_LAST_LOGITS_ONLY", "DS41F_R9_PREFILL_SEED_FINGERPRINT_ONLY",
        "DS41F_R9_COMPRESS_REUSE_COMPLETED_PAGES", "DS41F_R9_SWA_SEED_TAIL_CHECK",
        "DS41F_R9_SWA_SEED_RECORD_SF", "DS41F_R9_SWA_SEED_BATCH_SF",
        "DS41F_R10_SWA_DEVICE_SEED", "DS41F_R10_RESET_DEVICE_COMPARE",
        "DS41F_R10_PREFILL_EMBED_BEFORE_ENGRAM", "DS41F_R10_PREFILL_STRIDED_SWA",
        "DS41F_R10_NATIVE_PREFILL_CANDIDATES", "DS41F_R10_NATIVE_PREFILL_INDEX_SELECT",
        "DS41F_R10_MOE_DIRECT_SYM_INPUTS",
    ] {
        if !matches!(std::env::var(name).as_deref(), Ok("" | "0") | Err(std::env::VarError::NotPresent)) {
            return Err(format!("Historical N512 width-eight wave requires {name} to be inactive"));
        }
    }
    if warmed {
        for name in ["DS41F_R10_BATCH_GRAPH_COMPARE", "DS41F_R10_ENGRAM_WAIT14_IN_GRAPH",
                     "DS41F_R10_ENGRAM_CPU_PREFETCH", "DS41F_R10_SAMPLER_PRESTAGE"] {
            if !matches!(std::env::var(name).as_deref(), Ok("" | "0") | Err(std::env::VarError::NotPresent)) {
                return Err(format!("Warmed historical N512 requires {name} to be inactive"));
            }
        }
    }
    Ok(())
}

const HISTORICAL_N512_SCALAR_PREFILL: &str = "DS41F_R10_HISTORICAL_N512_SCALAR_PREFILL";
const HISTORICAL_N512_ORIGINAL_WORK: &str = "DS41F_R10_HISTORICAL_N512_WARMED_ORIGINAL_WORK";

struct HistoricalN512OriginalWork {
    oracle_sha256: String,
    tap_census_sha256: String,
}

impl HistoricalN512OriginalWork {
    fn from_env(prompt: usize, warmed: bool) -> Result<Option<Self>, String> {
        let required_digest = |name| {
            let value = std::env::var(name).map_err(|_| format!("{name} is required"))?;
            if value.len() != 64 || !value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
                return Err(format!("{name} must be a lowercase SHA256"));
            }
            Ok(value)
        };
        match std::env::var(HISTORICAL_N512_ORIGINAL_WORK).as_deref() {
            Ok("0" | "") | Err(std::env::VarError::NotPresent) => Ok(None),
            Ok("1") if prompt == N512_PROMPT_TOKENS && warmed => Ok(Some(Self {
                oracle_sha256: required_digest("DS41F_R10_HISTORICAL_N512_ORACLE_SHA256")?,
                tap_census_sha256: required_digest("DS41F_R10_HISTORICAL_N512_TAP_CENSUS_SHA256")?,
            })),
            Ok("1") => Err(format!("{HISTORICAL_N512_ORIGINAL_WORK} requires the warmed N512 width-eight run")),
            _ => Err(format!("{HISTORICAL_N512_ORIGINAL_WORK} must be 0 or 1")),
        }
    }

    fn verify_pair(
        &self,
        topology: &crate::model40::Topology,
        work: &mut Value,
        captures: &[crate::model40::PrefillCapture; 2],
    ) -> Result<(), String> {
        let routes = work["legacy_attention_steps"].as_array()
            .filter(|rows| rows.len() == captures.len())
            .ok_or("A132 packed prefill omitted one original attention lane")?;
        let mut taps = Vec::with_capacity(captures.len());
        for (lane, (route, capture)) in routes.iter().zip(captures).enumerate() {
            let observed: Vec<String> = serde_json::from_value(route.clone()).map_err(|e| e.to_string())?;
            if historical_attention_census(topology, &observed)? != observed {
                return Err(format!("A132 packed prefill lane {lane} contains unexpected attention steps"));
            }
            let counts = capture.historical_taps.as_ref().ok_or("A132 packed prefill omitted full tap evidence")?;
            let bytes = serde_json::to_vec(counts).map_err(|e| e.to_string())?;
            if crate::tapio::sha256_hex(&bytes) != self.tap_census_sha256 {
                return Err(format!("A132 packed prefill lane {lane} tap census differs from the verified oracle"));
            }
            taps.push(counts);
        }
        work["legacy_tap_census"] = json!(taps);
        Ok(())
    }
}

fn historical_scalar_prefill_mode(prompt: usize, warmed: bool) -> Result<bool, String> {
    match std::env::var(HISTORICAL_N512_SCALAR_PREFILL).as_deref() {
        Ok("0" | "") | Err(std::env::VarError::NotPresent) => Ok(false),
        Ok("1") if prompt == N512_PROMPT_TOKENS && !warmed => Ok(true),
        Ok("1") => Err(format!("{HISTORICAL_N512_SCALAR_PREFILL} requires the single N512 width-eight wave")),
        _ => Err(format!("{HISTORICAL_N512_SCALAR_PREFILL} must be 0 or 1")),
    }
}

fn historical_attention_census(
    topology: &crate::model40::Topology,
    steps: &[String],
) -> Result<Vec<String>, String> {
    let is_attention = |id: &str| matches!(id, "s11_attention" | "i3_indexer_sparse_attn" | "c2_shared_kv_attn");
    let scopes = topology.scopes();
    let expected: Vec<_> = (0..topology.layers).flat_map(|layer| {
        crate::model40::layer_steps(layer, &scopes).into_iter()
            .filter(|step| is_attention(step.id))
            .map(move |step| format!("L{layer:02}:{}", step.id))
    }).collect();
    let actual: Vec<_> = steps.iter().filter(|step| {
        step.split_once(':').is_some_and(|(_, id)| is_attention(id))
    }).cloned().collect();
    if expected.len() != 82 || actual != expected {
        return Err("A132 N512 attention execution differs from the original 40/8/34 step route".into());
    }
    Ok(actual)
}

fn prove_historical_scalar_prefill(
    model: &mut GenerationModel,
    ids: &[usize],
    capture: &mut crate::model40::PrefillCapture,
    sink: &mut crate::model40::TapSink<'_>,
) -> Result<Value, String> {
    if ids.len() != N512_PROMPT_TOKENS || capture.n != ids.len()
        || capture.seed_and_fingerprint_only || capture.last_context_row || capture.last_bf16_rows
        || capture.last_logits_only || model.topo.layers != 40 || model.geo.vocab != 129280
        || model.geo.hidden != 5120 || model.geo.heads != 64 || model.geo.head_dim != 512
        || model.topo.kv_sources != [2, 8, 14, 20]
        || model.topo.index_sources != [2, 8, 14, 20, 24, 28, 32, 36]
    {
        return Err("A132 scalar prefill proof needs the original full-capture N512 geometry".into());
    }
    capture.historical_taps = Some(Default::default());
    let mut graphs = crate::prefillgraph::PrefillGraphs::off();
    let outcome = crate::model40::walk_model(&model.geo, &model.topo, ids, &mut model.weights,
        sink, &model.tap_layers, false, Some(capture), &mut graphs)?;
    if !outcome.completed || outcome.tap_write_ns != 0 {
        return Err(format!("A132 scalar N512 prefill did not finish its collect-only eager walk: {:?}", outcome.first_failure));
    }
    let attention = historical_attention_census(&model.topo, &outcome.steps_ok)?;
    let taps = capture.historical_taps.take().ok_or("A132 scalar N512 prefill omitted tap evidence")?;
    for (name, calls, bytes) in [
        ("t00_residual_in", 40, ids.len() * model.geo.hidden * size_of::<f32>()),
        ("t08_q_b", 40, ids.len() * model.geo.heads * model.geo.head_dim * size_of::<f32>()),
        ("t09_context", 40, ids.len() * model.geo.heads * model.geo.head_dim),
        ("t13_out_norm", 1, ids.len() * model.geo.hidden * size_of::<f32>()),
        ("t14_logits", 1, ids.len() * model.geo.vocab * size_of::<f32>()),
    ] {
        if taps.get(name) != Some(&[calls, calls * bytes]) {
            return Err(format!("A132 scalar N512 prefill omitted full {name} materialization: {:?}", taps.get(name)));
        }
    }
    Ok(json!({"attention_steps": attention, "tap_calls_and_materialized_bytes": taps,
        "completed_steps": outcome.steps_ok.len(), "tap_write_ns": outcome.tap_write_ns}))
}

struct HistoricalWaveRuntime {
    real: NativeDecodeBatch,
    prompt: usize,
    width: usize,
    original_work: Option<HistoricalN512OriginalWork>,
    idle: Option<NativeDecodeBatch>,
    sampler: Option<NativeSampler>,
    storage_identity: String,
    idle_storage_identity: Option<String>,
    session: Option<Value>,
    owner: Option<u64>,
    idle_owner: Option<u64>,
    last_sequence: Option<u64>,
    real_replays: usize,
    idle_replays: usize,
}

impl HistoricalWaveRuntime {
    fn new(model: &GenerationModel, prompt: usize, width: usize, warmed: bool) -> Result<Self, String> {
        let original_work = HistoricalN512OriginalWork::from_env(prompt, warmed)?;
        let real = match (prompt, width) {
            (N16_PROMPT_TOKENS, N16_WIDTH) => NativeDecodeBatch::new_historical_n16(&model.geo, &model.topo)?,
            (N512_PROMPT_TOKENS, N16_WIDTH) => NativeDecodeBatch::new_historical_n512(&model.geo, &model.topo)?,
            (N512_PROMPT_TOKENS, N512_WIDE_WIDTH) if original_work.is_some() => {
                NativeDecodeBatch::new_historical_n512_wide(&model.geo, &model.topo)?
            }
            _ => return Err("Historical width 32 requires N512 and the original-work oracle".into()),
        };
        let storage_identity = real.kv_storage_identity();
        let sampler = warmed.then(|| NativeSampler::load(1)).transpose()?;
        Ok(Self {
            real, prompt, width, original_work, idle: None, sampler, storage_identity, idle_storage_identity: None,
            session: None, owner: None, idle_owner: None, last_sequence: None,
            real_replays: 0, idle_replays: 0,
        })
    }

    fn check_session(&mut self, model: &GenerationModel, rank: usize) -> Result<(), String> {
        let current = resident_session(
            &model.weights.ep_session_json().ok_or("Historical N16 did not run EP")?, rank,
        )?;
        if self.session.as_ref().is_some_and(|previous| previous != &current) {
            return Err("Historical N16 EP transport changed".into());
        }
        self.session = Some(current);
        Ok(())
    }

    fn observe(
        &mut self,
        witness: crate::decode40::batch_decode::GraphLaunchWitness,
        width: usize,
    ) -> Result<Value, String> {
        let (owner, other, count) = if width == self.width {
            (&mut self.owner, self.idle_owner, &mut self.real_replays)
        } else {
            (&mut self.idle_owner, self.owner, &mut self.idle_replays)
        };
        if witness.width != width || witness.sequence == 0 || witness.owner == 0
            || owner.is_some_and(|old| old != witness.owner) || other == Some(witness.owner)
            || self.last_sequence.is_some_and(|old| old.checked_add(1) != Some(witness.sequence))
        {
            return Err("Historical N16 graph launch changed owner, width, or sequence".into());
        }
        *owner = Some(witness.owner);
        *count += 1;
        self.last_sequence = Some(witness.sequence);
        Ok(json!({"api": "cudaGraphLaunch", "owner": witness.owner.to_string(),
            "width": width, "sequence": witness.sequence}))
    }

    fn placeholders(
        &mut self,
        count: usize,
        model: &mut GenerationModel,
        rank: usize,
        clock: &ClockAnchor,
        dispatches: &mut Vec<Value>,
    ) -> Result<(), String> {
        for _ in 0..count {
            let warm = self.idle.is_none();
            if warm {
                let mut idle = NativeDecodeBatch::new(&model.geo, &model.topo, 1,
                    self.prompt + OUTPUT_TOKENS)?;
                idle.bind_historical_n16_idle(rank as i32, &self.real)?;
                let identity = idle.kv_storage_identity();
                if identity == self.storage_identity {
                    return Err("Historical N16 idle and real cache identities alias".into());
                }
                self.idle_storage_identity = Some(identity);
                self.idle = Some(idle);
            }
            let idle = self.idle.as_mut().ok_or("Historical N16 idle graph is missing")?;
            let sampler = self.sampler.as_ref().ok_or("Historical N16 idle sampler is missing")?;
            let started = clock.at(Instant::now())?;
            idle.step_historical_n16_idle(&self.real, &model.geo, &model.topo, &mut model.weights, sampler)?;
            let returned = clock.at(Instant::now())?;
            let mut dispatch = json!({"phase": "decode", "path": if warm { "eager" } else { "native_graph" },
                "width": 1, "started_ns": started, "returned_ns": returned, "rows": []});
            match (warm, idle.take_dispatch_graph_witness()) {
                (true, None) => {},
                (false, Some(witness)) => dispatch["graph_launch"] = self.observe(witness, 1)?,
                _ => return Err("Historical N16 idle graph launch differs from the warmed schedule".into()),
            }
            dispatches.push(dispatch);
        }
        Ok(())
    }

    fn wave(
        &mut self,
        model: &mut GenerationModel,
        plan: &Plan,
        inputs: &[Vec<usize>],
        first_request: usize,
        starts: &[u64],
        clock: &ClockAnchor,
        dispatches: &mut Vec<Value>,
        parallel: bool,
        scalar_n512: bool,
    ) -> Result<(Vec<Value>, bool), String> {
        if self.prompt == N512_PROMPT_TOKENS && !scalar_n512 {
            return self.n512_wave(model, plan, inputs, first_request, starts, clock, dispatches);
        }
        use crate::decode40::{
            build_caches, complete_stage_verification, row_fingerprint, run_prompt_forward,
            top2_row, verify_cache_layers_with,
            with_historical_c8_real_policy, SeedProbeOptions,
        };
        use crate::layer0;
        use crate::model40::{PrefillCapture, TapSink};

        let prompt = self.prompt;
        if inputs.len() != N16_WIDTH || inputs.iter().any(|ids| ids.len() != prompt) {
            return Err(format!("Historical N{prompt} runner requires exactly eight full prompts"));
        }
        let mut inputs = inputs.to_vec();
        let first_real = self.owner.is_none();
        let row_bytes = model.geo.vocab * size_of::<f32>();
        let full_bytes = prompt * row_bytes;
        let mut requests = Vec::with_capacity(N16_WIDTH);
        let mut tokens = vec![Vec::with_capacity(OUTPUT_TOKENS); N16_WIDTH];
        let mut ready_ns = vec![Vec::with_capacity(OUTPUT_TOKENS); N16_WIDTH];
        for (slot, ids) in inputs.iter_mut().enumerate() {
            let request = first_request + slot;
            let prefill_started_ns = clock.at(Instant::now())?;
            model.weights.set_decode_mode(true);
            let mut capture = PrefillCapture::new(prompt, prompt - 1);
            let mut sink = TapSink::collect();
            layer0::set_logits_full(true);
            let mut prefill = || with_historical_c8_real_policy(true, || crate::decbuf::in_resident_prefill(|| {
                if scalar_n512 {
                    crate::decbuf::without_decode_reuse(|| {
                        prove_historical_scalar_prefill(model, ids, &mut capture, &mut sink).map(Some)
                    })
                } else {
                    run_prompt_forward(&model.geo, &model.topo, ids, &mut model.weights,
                        &model.tap_layers, &mut capture, &mut sink, false, "historical width-eight prompt")
                        .map(|_| None)
                }
            }));
            let legacy_work = if first_real {
                prefill()?
            } else {
                self.real.with_historical_n16_real_bindings(prefill)?
            };
            let logits = capture.logits.as_deref().filter(|row| row.len() == full_bytes)
                .ok_or("Historical scalar prefill omitted full FP32 logits")?;
            let top = top2_row(&logits[full_bytes - row_bytes..])?;
            if top.nonfinite != 0 {
                return Err(format!("Historical N{prompt} prefill logits are not finite at slot {slot}"));
            }
            ids.push(top.top1);
            tokens[slot].push(top.top1);
            let published_ns = clock.at(Instant::now())?;
            ready_ns[slot].push(published_ns);

            let fingerprint = row_fingerprint(&capture, prompt - 1, model.topo.layers)?;
            let fingerprint_ns = clock.at(Instant::now())?;
            let revision = model.weights.stage_cache_revision();
            let stage = verify_cache_layers_with(&mut model.weights, &model.geo, &model.topo, Some(parallel || scalar_n512))?;
            let stage_bytes = stage["rows"].as_array().into_iter().flatten()
                .filter_map(|row| row["bytes"].as_u64()).sum::<u64>();
            if !complete_stage_verification(&stage, model.topo.layers)
                || stage_bytes != A132_STAGE_BYTES || model.weights.stage_cache_revision() != revision
            {
                return Err(format!("Historical N16 expert stage proof failed at slot {slot}: {stage}"));
            }
            let stage_verified_ns = clock.at(Instant::now())?;
            let options = SeedProbeOptions {
                swa_tail_check: None, reuse_completed_pages: false, direct_swa_scales: false,
                batch_swa_scales: false, bound_tables: false,
            };
            if scalar_n512 {
                crate::decode40::resident_graph::verify_historical_n512_capture(&model.geo, &capture)?;
            }
            let swa_records = std::mem::take(&mut capture.device_swa_records);
            let index_pages = std::mem::take(&mut capture.native_index_pages);
            let build = || with_historical_c8_real_policy(true, || {
                let prefill = || crate::decbuf::in_resident_prefill(|| crate::allocpool::outside_slots(|| {
                    build_caches(&model.geo, &model.topo, &capture, swa_records, index_pages,
                        prompt, OUTPUT_TOKENS, &mut model.weights, false, &options)
                }));
                if scalar_n512 { crate::decbuf::without_decode_reuse(prefill) } else { prefill() }
            });
            let (seed, swa_proof, source_proof, _) = if first_real {
                build()?
            } else {
                self.real.with_historical_n16_real_bindings(build)?
            };
            let (bytes, expected_seed_bytes) = if scalar_n512 {
                (self.real.install_historical_n512_seed(&model.geo, slot, &seed)?, N512_SEED_BYTES)
            } else {
                (self.real.install_historical_n16_seed(slot, &seed)?, N16_SEED_BYTES)
            };
            if bytes != expected_seed_bytes || swa_proof.len() != 40 || source_proof.len() != 4
                || self.real.kv_storage_identity() != self.storage_identity
            {
                return Err(format!("Historical N{prompt} cache install proof failed at slot {slot}"));
            }
            let seed_verified_ns = clock.at(Instant::now())?;
            self.check_session(model, plan.rank)?;
            let mut dispatch = json!({
                "phase": "prefill", "path": "historical_eager", "started_ns": prefill_started_ns,
                "returned_ns": published_ns,
                "rows": [{"request": request, "slot": slot, "token_range": [0, prompt]}],
            });
            if let Some(work) = legacy_work {
                dispatch["a132_eager_prefill"] = work;
            }
            dispatches.push(dispatch);
            requests.push(json!({
                "index": request, "slot": slot, "input_sha256": plan.requests[request].prompt_sha256,
                "submitted_ns": starts[slot],
                "refill_of": (first_request != 0).then_some(slot), "host_prefill_top2": true,
                "full_prefill_logits_d2h_bytes": logits.len(),
                "fingerprint_finished_ns": fingerprint_ns, "prompt_fingerprint": fingerprint,
                "stage_verified_ns": stage_verified_ns, "stage_rechecked_bytes": stage_bytes,
                "stage_verification": stage, "seed_verified_ns": seed_verified_ns,
                "seed": {"swa_spans": swa_proof.len(), "source_spans": 5 * source_proof.len(),
                    "bytes": bytes, "comparison_d2h_bytes": 2 * bytes,
                    "all_seed_bytes_exact": true, "all_seed_addresses_retained": true},
            }));
        }

        self.decode_wave(model, plan, &mut inputs, first_request, clock, dispatches, &mut tokens, &mut ready_ns)?;
        Ok(finish_historical_requests(requests, &tokens, &ready_ns, plan, first_request))
    }

    #[allow(clippy::too_many_arguments)]
    fn n512_wave(
        &mut self,
        model: &mut GenerationModel,
        plan: &Plan,
        inputs: &[Vec<usize>],
        first_request: usize,
        starts: &[u64],
        clock: &ClockAnchor,
        dispatches: &mut Vec<Value>,
    ) -> Result<(Vec<Value>, bool), String> {
        use crate::decode40::{
            batch_decode::PackedPrefillRequest, build_caches, complete_stage_verification,
            resident_graph, verify_cache_layers_with, with_historical_c8_real_policy, SeedProbeOptions,
        };

        let prompt = N512_PROMPT_TOKENS;
        let width = self.width;
        if inputs.len() != width || starts.len() != width || inputs.iter().any(|ids| ids.len() != prompt) {
            return Err(format!("Historical N512 wave requires {width} complete prompts"));
        }
        let mut inputs = inputs.to_vec();
        let first_real = self.owner.is_none();
        let mut requests = Vec::with_capacity(width);
        let mut tokens = vec![Vec::with_capacity(OUTPUT_TOKENS); width];
        let mut ready_ns = vec![Vec::with_capacity(OUTPUT_TOKENS); width];
        let options = SeedProbeOptions {
            swa_tail_check: None, reuse_completed_pages: false, direct_swa_scales: false,
            batch_swa_scales: false, bound_tables: false,
        };
        let use_original_work = self.original_work.is_some();
        if use_original_work {
            // Original head materializes all 512 rows per lane. Its local
            // logits scope lives only inside the synchronized pair.
            crate::layer0::set_logits_full(true);
        }
        for (pair, ids) in inputs.chunks_exact_mut(2).enumerate() {
            let started_ns = clock.at(Instant::now())?;
            let mut prefill = || {
                let mut batch = NativeDecodeBatch::new(&model.geo, &model.topo, 2, prompt + OUTPUT_TOKENS)?;
                let packed = std::array::from_fn(|lane| PackedPrefillRequest {
                    request: lane, slot: lane, prompt: &ids[lane], tokens: 0..prompt,
                });
                let result = batch.prefill_historical_n512(model, &packed, use_original_work)?;
                Ok((batch, result))
            };
            // Keep the producer on the first-wave allocation path after decode
            // has enabled role reuse. Later waves also protect the live graph.
            let (batch, (first_tokens, published, mut work, captures)) = crate::decbuf::without_decode_reuse(|| {
                if first_real {
                    prefill()
                } else {
                    self.real.with_historical_n16_real_bindings(|| crate::decbuf::in_resident_prefill(prefill))
                }
            })?;
            let published_ns = clock.at(published)?;
            for (lane, &token) in first_tokens.iter().enumerate() {
                let slot = 2 * pair + lane;
                ids[lane].push(token);
                tokens[slot].push(token);
                ready_ns[slot].push(published_ns);
            }
            drop(batch);
            if let Some(proof) = self.original_work.as_ref() {
                proof.verify_pair(&model.topo, &mut work, &captures)?;
            }
            if !work["native_tail_differences"].as_array().is_some_and(Vec::is_empty) {
                return Err("Historical N512 wave packed compressor tail differs from the original".into());
            }
            self.check_session(model, plan.rank)?;
            dispatches.push(json!({
                "phase": "prefill", "path": "historical_eager",
                "started_ns": started_ns, "returned_ns": published_ns,
                "rows": (0..2).map(|lane| {
                    let slot = 2 * pair + lane;
                    json!({"request": first_request + slot, "slot": slot, "token_range": [0, prompt]})
                }).collect::<Vec<_>>(),
                "work": work,
            }));
            for (lane, capture) in captures.into_iter().enumerate() {
                let slot = 2 * pair + lane;
                let logits_bytes = capture.logits.as_ref().ok_or("Historical N512 missing FP32 logits")?.len();
                if logits_bytes != prompt * model.geo.vocab * size_of::<f32>() {
                    return Err("Historical N512 prefill omitted full FP32 logits".into());
                }
                let revision = model.weights.stage_cache_revision();
                let stage = verify_cache_layers_with(&mut model.weights, &model.geo, &model.topo, Some(true))?;
                let stage_bytes = stage["rows"].as_array().into_iter().flatten()
                    .filter_map(|row| row["bytes"].as_u64()).sum::<u64>();
                if !complete_stage_verification(&stage, model.topo.layers)
                    || stage_bytes != A132_STAGE_BYTES || model.weights.stage_cache_revision() != revision
                {
                    return Err(format!("Historical N512 expert stage proof failed at slot {slot}: {stage}"));
                }
                let stage_verified_ns = clock.at(Instant::now())?;
                resident_graph::verify_historical_n512_capture(&model.geo, &capture)?;
                let (bytes, swa_proof, source_proof) = crate::decbuf::without_decode_reuse(|| {
                    let mut build = || with_historical_c8_real_policy(true, || {
                        crate::decbuf::in_resident_prefill(|| crate::allocpool::outside_slots(|| {
                            build_caches(&model.geo, &model.topo, &capture, Default::default(), Default::default(),
                                prompt, OUTPUT_TOKENS, &mut model.weights, false, &options)
                        }))
                    });
                    let (seed, swa_proof, source_proof, _) = if first_real {
                        build()?
                    } else {
                        self.real.with_historical_n16_real_bindings(build)?
                    };
                    let bytes = self.real.install_historical_n512_seed(&model.geo, slot, &seed)?;
                    Ok::<_, String>((bytes, swa_proof, source_proof))
                })?;
                if bytes != N512_SEED_BYTES || swa_proof.len() != 40 || source_proof.len() != 4
                    || self.real.kv_storage_identity() != self.storage_identity
                {
                    return Err(format!("Historical N512 cache install proof failed at slot {slot}"));
                }
                let seed_verified_ns = clock.at(Instant::now())?;
                self.check_session(model, plan.rank)?;
                requests.push(json!({
                    "index": first_request + slot, "slot": slot, "input_sha256": plan.requests[first_request + slot].prompt_sha256,
                    "submitted_ns": starts[slot], "refill_of": (first_request != 0).then_some(slot),
                    "host_prefill_top2": true, "full_prefill_logits_d2h_bytes": logits_bytes,
                    "stage_verified_ns": stage_verified_ns, "stage_rechecked_bytes": stage_bytes,
                    "stage_verification": stage, "seed_verified_ns": seed_verified_ns,
                    "seed": {"swa_spans": swa_proof.len(), "source_spans": 5 * source_proof.len(),
                        "bytes": bytes, "comparison_d2h_bytes": 2 * bytes,
                        "all_seed_bytes_exact": true, "all_seed_addresses_retained": true},
                }));
            }
        }

        crate::decbuf::set_decode_path();
        self.decode_wave(model, plan, &mut inputs, first_request, clock, dispatches, &mut tokens, &mut ready_ns)?;
        Ok(finish_historical_requests(requests, &tokens, &ready_ns, plan, first_request))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_wave(
        &mut self,
        model: &mut GenerationModel,
        plan: &Plan,
        inputs: &mut [Vec<usize>],
        first_request: usize,
        clock: &ClockAnchor,
        dispatches: &mut Vec<Value>,
        tokens: &mut [Vec<usize>],
        ready_ns: &mut [Vec<u64>],
    ) -> Result<(), String> {
        use crate::decode40::{batch_decode::BatchDecodeRequest, with_historical_c8_real_policy};
        let first_real = self.owner.is_none();
        if first_real {
            self.real.enable_historical_n16_graph(plan.rank as i32)?;
        }
        for prediction in 1..OUTPUT_TOKENS {
            let scheduled: Vec<_> = inputs.iter().enumerate()
                .map(|(slot, ids)| BatchDecodeRequest { slot, ids }).collect();
            let started_ns = clock.at(Instant::now())?;
            let next = with_historical_c8_real_policy(true, || {
                self.real.step_historical_n16(&model.geo, &model.topo, &mut model.weights, &scheduled)
            })?;
            if next.len() != self.width {
                return Err("Historical dispatch did not return every requested row".into());
            }
            for (slot, (&token, ids)) in next.iter().zip(inputs.iter_mut()).enumerate() {
                ids.push(token);
                tokens[slot].push(token);
            }
            let returned_ns = clock.at(Instant::now())?;
            let witness = self.real.take_dispatch_graph_witness();
            let mut dispatch = json!({
                "phase": "decode", "path": if first_real && prediction == 1 { "eager" } else { "native_graph" },
                "width": next.len(), "started_ns": started_ns, "returned_ns": returned_ns,
                "rows": (0..self.width).map(|slot| json!({"request": first_request + slot, "slot": slot,
                    "prediction": prediction, "context_len": inputs[slot].len() - 1,
                    "input_token": tokens[slot][prediction - 1]})).collect::<Vec<_>>(),
            });
            match (first_real && prediction == 1, witness) {
                (true, None) => {},
                (false, Some(witness)) => dispatch["graph_launch"] = self.observe(witness, self.width)?,
                _ => return Err("Historical decode graph launch differs from its admitted schedule".into()),
            }
            for row in ready_ns.iter_mut() {
                row.push(returned_ns);
            }
            dispatches.push(dispatch);
        }
        self.check_session(model, plan.rank)
    }
}

fn finish_historical_requests(
    mut requests: Vec<Value>,
    tokens: &[Vec<usize>],
    ready_ns: &[Vec<u64>],
    plan: &Plan,
    first_request: usize,
) -> (Vec<Value>, bool) {
    // Keep each rank in the same EP work when a prediction differs, then compare
    // its completed token history against the frozen input at teardown.
    let mut all_exact = true;
    for (slot, request) in requests.iter_mut().enumerate() {
        request["token_ids"] = json!(tokens[slot]);
        request["ready_ns"] = json!(ready_ns[slot]);
        let first = tokens[slot].iter().zip(&plan.requests[first_request + slot].expected_ids)
            .enumerate().find(|(_, (actual, expected))| actual != expected);
        if let Some((prediction, (actual, expected))) = first {
            request["first_difference"] = json!({
                "prediction": prediction, "actual": actual, "expected": expected,
            });
            all_exact = false;
        } else {
            request["first_difference"] = Value::Null;
        }
    }
    (requests, all_exact)
}

pub(super) fn run_historical_waves(
    model: &mut GenerationModel,
    plan: &Plan,
    inputs: Vec<Vec<usize>>,
    plan_bytes: &[u8],
    load_ns: u64,
    phase: &MeasuredPhase,
    warmed: bool,
) -> Result<Value, String> {
    let prompt = plan.prompt_tokens;
    check_width8_wave_plan(plan, prompt, warmed)?;
    let scalar_n512 = historical_scalar_prefill_mode(prompt, warmed)?;
    if prompt == N16_PROMPT_TOKENS {
        crate::decbuf::set_decode_path();
    }
    let width = historical_wave_width(plan);
    let mut runtime = HistoricalWaveRuntime::new(model, prompt, width, warmed)?;
    let mut cycles = Vec::new();
    let mut warmup = None;
    let mut all_exact = true;
    if !warmed {
        phase.boundary("ready", "go")?;
    }
    for index in 0..=if warmed { CYCLES } else { 0 } {
        let clock = ClockAnchor::sample()?;
        let start_ns = clock.at(clock.origin())?;
        let mut dispatches = Vec::new();
        let schedule = if warmed { placeholder_schedule(index == 0) } else { [0; 3] };
        runtime.placeholders(schedule[0], model, plan.rank, &clock, &mut dispatches)?;
        let starts = [start_ns; N512_WIDE_WIDTH];
        let (mut requests, exact) = runtime.wave(model, plan, &inputs[..width], 0,
            &starts[..width], &clock, &mut dispatches, warmed, scalar_n512)?;
        all_exact &= exact;
        runtime.placeholders(schedule[1], model, plan.rank, &clock, &mut dispatches)?;
        if warmed {
            let mut starts = [0; N512_WIDE_WIDTH];
            for (start, request) in starts.iter_mut().zip(&requests) {
                *start = request["ready_ns"][OUTPUT_TOKENS - 1].as_u64()
                    .ok_or("Historical wave omitted a last token timestamp")?;
            }
            let (replacement, second_exact) = runtime.wave(model, plan, &inputs[width..], width,
                &starts[..width], &clock, &mut dispatches, true, scalar_n512)?;
            requests.extend(replacement);
            all_exact &= second_exact;
        }
        runtime.placeholders(schedule[2], model, plan.rank, &clock, &mut dispatches)?;
        let end_ns = clock.at(Instant::now())?;
        let cycle = json!({"cycle": index.saturating_sub(1), "start_ns": start_ns, "end_ns": end_ns,
            "requests": requests, "dispatches": dispatches, "preemptions": 0,
            "placeholder_dispatches": schedule.iter().sum::<usize>()});
        if warmed && index == 0 {
            warmup = Some(cycle);
            phase.boundary("ready", "go")?;
        } else {
            cycles.push(cycle);
        }
    }
    phase.boundary("done", "closed")?;
    let closed_idle = runtime.idle.take().map(|mut idle| {
        if idle.kv_storage_identity() != runtime.idle_storage_identity.as_deref().unwrap_or("") {
            return Err("Historical N16 idle cache address changed".to_string());
        }
        idle.finish_graph()?.ok_or_else(|| "Historical N16 idle graph did not close".to_string())
    }).transpose()?;
    let closed = runtime.real.finish_graph()?.ok_or("Historical N16 real graph did not close")?;
    let real_replays = (if warmed { 2 * (CYCLES + 1) } else { 1 }) * (OUTPUT_TOKENS - 1) - 1;
    let idle_replays = placeholder_schedule(true).iter().sum::<usize>() - 1
        + CYCLES * placeholder_schedule(false).iter().sum::<usize>();
    if closed["width"] != width || closed["warm_eager_steps"] != 1
        || closed["placeholder"] != false || closed["real_replays"] != real_replays
        || closed["graph_nodes"].as_u64().unwrap_or(0) == 0 || runtime.real_replays != real_replays
        || closed["owner"]["owner_id"].as_u64() != runtime.owner
        || runtime.real.kv_storage_identity() != runtime.storage_identity
    {
        return Err("Historical N16 real graph close receipt differs from live launches".into());
    }
    if let Some(idle) = &closed_idle {
        if idle["width"] != 1 || idle["warm_eager_steps"] != 1 || idle["placeholder"] != true
            || idle["real_replays"] != idle_replays || runtime.idle_replays != idle_replays
            || idle["owner"]["owner_id"].as_u64() != runtime.idle_owner
            || runtime.idle_owner == runtime.owner || idle["graph_nodes"].as_u64().unwrap_or(0) == 0
        {
            return Err("Historical N16 idle graph close receipt differs from live launches".into());
        }
    } else if warmed {
        return Err("Warmed historical N16 run omitted the private idle graph".into());
    }
    runtime.check_session(model, plan.rank)?;
    require_no_compiler_requests()?;
    let mode = if warmed { "WARMED" } else { "WAVE" };
    let status = if all_exact { "PASS" } else { "MISMATCH" };
    let state = format!("R10_HISTORICAL_N{prompt}_WIDTH{width}_{mode}_DIAGNOSTIC_{status}");
    let mut result = json!({
        "state": state, "purpose": plan.purpose, "rank": plan.rank, "pid": std::process::id(),
        "plan_sha256": crate::tapio::sha256_hex(plan_bytes), "load_ns": load_ns,
        "width": width, "prompt_tokens": prompt, "measured_phase_guarded": true,
        "decode_logits_d2h_bytes": 0,
        "decode_top2_d2h_bytes": (real_replays + 1) * width * ds41f_shim::top2::SCALAR_BYTES,
        "ep_session_identity": crate::tapio::sha256_hex(
            &serde_json::to_vec(&runtime.session.ok_or("Missing historical EP session")?)
                .map_err(|error| error.to_string())?),
        "kv_storage_identity": runtime.storage_identity, "compiler_requests": 0,
        "prefill_mode": if prompt == N16_PROMPT_TOKENS || scalar_n512 { "eight_independent_historical_a132_forwards" }
                        else if width == N512_WIDE_WIDTH { "sixteen_paired_n512_original_attention_forwards" }
                        else if runtime.original_work.is_some() { "four_paired_n512_original_attention_forwards" }
                        else { "four_paired_historical_n512_forwards" },
        "teacher_forced": false, "formal_performance_qualification": false,
        "formal_paired_blocks": 0, "graph_owner_closed": closed,
    });
    if let Some(proof) = runtime.original_work {
        result["historical_original_work"] = json!({
            "oracle_sha256": proof.oracle_sha256, "tap_census_sha256": proof.tap_census_sha256,
        });
    }
    if let Some(warmup) = warmup {
        result["warmup"] = warmup;
        result["cycles"] = json!(cycles);
        result["placeholder_graph_owner_closed"] = closed_idle.ok_or("Missing idle graph receipt")?;
        result["placeholder_kv_storage_identity"] = json!(runtime.idle_storage_identity);
        result["warmups_excluded"] = json!(true);
    } else {
        let cycle = cycles.pop().ok_or("Missing one-wave diagnostic receipt")?;
        for key in ["start_ns", "end_ns", "requests", "dispatches"] {
            result[key] = cycle[key].clone();
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn historical_n512_scalar_attention_census_requires_every_original_call_in_order() {
        let topo = crate::model40::Topology::from_json(
            include_str!("../../ds41f-model/tests/fixtures/config.json"),
        ).unwrap();
        let indexes = [2, 8, 14, 20, 24, 28, 32, 36];
        let sources = [2, 8, 14, 20];
        let mut steps = vec!["m0_embed".into()];
        for layer in 0..40 {
            steps.push(format!("L{layer:02}:s11_attention"));
            if indexes.contains(&layer) {
                steps.push(format!("L{layer:02}:i3_indexer_sparse_attn"));
            }
            if layer >= 2 && !sources.contains(&layer) {
                steps.push(format!("L{layer:02}:c2_shared_kv_attn"));
            }
            steps.push(format!("L{layer:02}:s12_context"));
        }
        assert_eq!(historical_attention_census(&topo, &steps).unwrap().len(), 82);

        let i3 = steps.iter().position(|step| step == "L24:i3_indexer_sparse_attn").unwrap();
        let mut omission = steps.clone();
        omission.remove(i3);
        assert!(historical_attention_census(&topo, &omission).is_err());
        steps.swap(i3, i3 + 1);
        assert!(historical_attention_census(&topo, &steps).is_err());
    }

    #[test]
    fn historical_n512_warmed_original_work_rejects_different_lane_census() {
        let topo = crate::model40::Topology::from_json(
            include_str!("../../ds41f-model/tests/fixtures/config.json"),
        ).unwrap();
        let scopes = topo.scopes();
        let ordered: Vec<_> = (0..topo.layers).flat_map(|layer| {
            crate::model40::layer_steps(layer, &scopes).into_iter()
                .filter(|step| matches!(step.id, "s11_attention" | "i3_indexer_sparse_attn" | "c2_shared_kv_attn"))
                .map(move |step| format!("L{layer:02}:{}", step.id))
        }).collect();
        let taps = std::collections::BTreeMap::from([("t08_q_b", [40, 2_684_354_560usize])]);
        let proof = HistoricalN512OriginalWork {
            oracle_sha256: "0".repeat(64),
            tap_census_sha256: crate::tapio::sha256_hex(&serde_json::to_vec(&taps).unwrap()),
        };
        let mut captures = std::array::from_fn(|_| crate::model40::PrefillCapture {
            historical_taps: Some(taps.clone()), ..Default::default()
        });
        let mut work = json!({"legacy_attention_steps": [ordered.clone(), ordered.clone()]});
        proof.verify_pair(&topo, &mut work, &captures).unwrap();
        assert_eq!(work["legacy_tap_census"], json!([taps, taps]));
        captures[1].historical_taps.as_mut().unwrap().insert("t08_q_b", [40, 1]);
        assert!(proof.verify_pair(&topo, &mut work, &captures).is_err());
        let mut missing = json!({"legacy_attention_steps": [ordered]});
        assert!(proof.verify_pair(&topo, &mut missing, &captures).is_err());
    }

    #[test]
    fn historical_c8_uses_the_frozen_placeholder_schedule() {
        assert_eq!(placeholder_schedule(true), [0, 55, 1]);
        assert_eq!(placeholder_schedule(false), [54, 55, 1]);
        assert_eq!(placeholder_schedule(true).iter().sum::<usize>() - 1
            + CYCLES * placeholder_schedule(false).iter().sum::<usize>(), 605);
    }
}
