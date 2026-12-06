//! Runs warm-up and independent requests on one resident engine.

use super::{first_output_since_begin_ns, prepare_generation_model, run_generate_inner, GraphArm};
use super::{
    batch_decode::{BatchDecodeRequest, NativeDecodeBatch, PackedPrefillProgress, PackedPrefillRequest},
    top2_row, GenerationModel,
};
use serde_json::{json, Value};
use std::{path::{Path, PathBuf}, process::ExitCode, time::Instant};

#[cfg(target_os = "linux")]
#[path = "closed_loop_batch_probe.rs"]
pub(in crate::decode40) mod closed_loop_batch_probe;
#[path = "batch_long_sequence_probe.rs"]
mod batch_long_sequence_probe;
#[cfg(target_os = "linux")]
#[path = "historical_c8_probe.rs"]
mod historical_c8_probe;

const HISTORICAL_C8_PURPOSE: &str = "historical-c8-closed-loop";
const HISTORICAL_N16_WAVE_PURPOSE: &str = "historical-n16-width8-wave";
const HISTORICAL_N16_WARMED_PURPOSE: &str = "historical-n16-width8-warmed";
const HISTORICAL_N512_PACKED_PURPOSE: &str = "historical-n512-paired-prefill";
const HISTORICAL_N512_WAVE_PURPOSE: &str = "historical-n512-width8-wave";
const HISTORICAL_N512_WARMED_PURPOSE: &str = "historical-n512-width8-warmed";
const HISTORICAL_N512_WIDE_WARMED_PURPOSE: &str = "historical-n512-width32-warmed";

fn is_batch(purpose: &str) -> bool {
    matches!(purpose, "batch-decode" | BATCH_LONG_PURPOSE) || is_closed_loop(purpose)
}

fn is_closed_loop(purpose: &str) -> bool {
    matches!(purpose, "batch-decode-closed-loop" | BATCH_TIMING_PURPOSE | BATCH_G1024_TIMING_PURPOSE | BATCH_R11_TIMING_PURPOSE)
}

/// G1024 timing and the corpus timing share every runtime rule; the corpus timing only relaxes
/// the plan: any 8192-token prompts (no frozen four-case cycle) and no teacher prefix.
fn is_g1024_like(purpose: &str) -> bool {
    matches!(purpose, BATCH_G1024_TIMING_PURPOSE | BATCH_R11_TIMING_PURPOSE)
}

const BATCH_TIMING_PURPOSE: &str = "batch-decode-closed-loop-timing";
const BATCH_G1024_TIMING_PURPOSE: &str = "batch-decode-closed-loop-g1024-timing";
pub(super) const BATCH_R11_TIMING_PURPOSE: &str = "batch-decode-closed-loop-r11-timing";
const BATCH_LONG_PURPOSE: &str = "batch-decode-long-run";

fn request_limit(purpose: &str) -> usize {
    if purpose == BATCH_LONG_PURPOSE {
        96
    } else if purpose == BATCH_R11_TIMING_PURPOSE {
        // Wide-decode measurement: two waves of 192 per rank.
        384
    } else if is_batch(purpose) || purpose == HISTORICAL_N512_WIDE_WARMED_PURPOSE {
        64
    } else {
        32
    }
}

fn valid_teacher_length(purpose: &str, count: usize) -> bool {
    count == BATCH_OUTPUT_TOKENS
        || (purpose == BATCH_LONG_PURPOSE && count == batch_long_sequence_probe::OUTPUT_TOKENS)
        || (purpose == BATCH_R11_TIMING_PURPOSE && count == 0)
}

struct Request {
    role: String,
    prompt: PathBuf,
    prompt_sha256: String,
    expected_ids: Vec<usize>,
    sample_seed: Option<u64>,
    /// Diagnostic only: this request's output length (default: the purpose's length).
    output_tokens: Option<usize>,
    /// Variable length: this request's prompt length (default: the plan's
    /// `prompt_tokens`). Corpus timing plans only; the file must hold exactly this many IDs.
    prompt_tokens: Option<usize>,
    /// Verification only: a file of reference generated tokens (u32 LE) used as
    /// oracle drafts for DSpark verify.
    oracle: Option<PathBuf>,
    /// This request's image (corpus timing plans with `DS41F_P4_IMAGES=1`).
    image: Option<PlanImage>,
}

/// One image of a plan request: its span in the (expanded) prompt and the decoded RGB
/// bytes at the delivered size.
#[derive(Clone, Debug)]
pub(super) struct PlanImage {
    pub(super) start: usize,
    pub(super) span: usize,
    pub(super) rgb: PathBuf,
    pub(super) width: usize,
    pub(super) height: usize,
    /// The source image's size, which the layout is planned from.
    pub(super) source: (usize, usize),
}

struct Plan { rank: usize, prompt_tokens: usize, purpose: String, requests: Vec<Request> }

fn parse_plan(bytes: &[u8]) -> Result<Plan, String> {
    fn keys(value: &Value, required: &[&str]) -> Result<(), String> {
        let object = value.as_object().ok_or("Sequence plan entry must be an object")?;
        if object.len() != required.len() || !required.iter().all(|key| object.contains_key(*key)) {
            return Err("Sequence plan entry has missing or extra keys".into());
        }
        Ok(())
    }
    fn integer(value: &Value) -> Result<usize, String> {
        value.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or_else(|| "Expected a bounded unsigned integer".into())
    }
    fn text(value: &Value) -> Result<String, String> {
        value.as_str().map(str::to_owned).ok_or_else(|| "Expected a sequence plan string".into())
    }
    let data: Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    keys(&data, &["rank","prompt_tokens","purpose","requests"])?;
    let requests = data["requests"].as_array().ok_or("Missing sequence request array")?;
    let purpose = text(&data["purpose"])?;
    let plan_prompt = integer(&data["prompt_tokens"])?;
    if requests.len() > request_limit(&purpose) { return Err("Sequence request array is too large".into()); }
    let mut parsed = Vec::with_capacity(requests.len());
    for req in requests {
        // A corpus timing request may carry its own prompt length; with
        // `DS41F_OSS_MAX_MODEL_LEN` its prompt plus output must fit the model length.
        let prompt_tokens = if purpose == BATCH_R11_TIMING_PURPOSE && req.get("prompt_tokens").is_some() {
            let count = integer(&req["prompt_tokens"])?;
            let limit = crate::decode40::decode_scheduler::r11_max_model_len().unwrap_or(8193);
            if count == 0 || count >= limit {
                return Err(format!("prompt_tokens must be in 1..{limit}"));
            }
            Some(count)
        } else {
            None
        };
        // A corpus timing request may carry its own output length (16..=1024; with
        // `DS41F_OSS_MAX_MODEL_LEN`: 1..=max_model_len - prompt).
        let output_tokens = if purpose == BATCH_R11_TIMING_PURPOSE && req.get("output_tokens").is_some() {
            let count = integer(&req["output_tokens"])?;
            let in_range = match crate::decode40::decode_scheduler::r11_max_model_len() {
                Some(max_len) => count >= 1 && count + prompt_tokens.unwrap_or(plan_prompt) <= max_len,
                None => (16..=1024).contains(&count),
            };
            if !in_range {
                return Err("output_tokens must be in 16..=1024 (or fit DS41F_OSS_MAX_MODEL_LEN)".into());
            }
            Some(count)
        } else {
            None
        };
        let oracle = (purpose == BATCH_R11_TIMING_PURPOSE && req.get("oracle").is_some())
            .then(|| text(&req["oracle"]).map(PathBuf::from)).transpose()?;
        let image = (purpose == BATCH_R11_TIMING_PURPOSE && req.get("image").is_some()).then(|| -> Result<PlanImage, String> {
            if !crate::layer0::images_enabled() {
                return Err("An image request needs DS41F_P4_IMAGES=1".into());
            }
            let image = &req["image"];
            keys(image, &["start", "span", "rgb", "width", "height", "source_width", "source_height"])?;
            Ok(PlanImage { start: integer(&image["start"])?, span: integer(&image["span"])?,
                           rgb: PathBuf::from(text(&image["rgb"])?), width: integer(&image["width"])?,
                           height: integer(&image["height"])?,
                           source: (integer(&image["source_width"])?, integer(&image["source_height"])?) })
        }).transpose()?;
        let sample_seed = if output_tokens.is_some() || oracle.is_some() || prompt_tokens.is_some() {
            let mut allowed = vec!["role","prompt","prompt_sha256","expected_ids","sample_seed"];
            if output_tokens.is_some() { allowed.push("output_tokens"); }
            if prompt_tokens.is_some() { allowed.push("prompt_tokens"); }
            if oracle.is_some() { allowed.push("oracle"); }
            if image.is_some() { allowed.push("image"); }
            keys(req, &allowed)?;
            Some(req["sample_seed"].as_u64().ok_or("Expected a uint64 native sampler seed")?)
        } else if matches!(purpose.as_str(), BATCH_TIMING_PURPOSE | BATCH_G1024_TIMING_PURPOSE | BATCH_R11_TIMING_PURPOSE | BATCH_LONG_PURPOSE | HISTORICAL_C8_PURPOSE | HISTORICAL_N16_WAVE_PURPOSE | HISTORICAL_N16_WARMED_PURPOSE | HISTORICAL_N512_PACKED_PURPOSE | HISTORICAL_N512_WAVE_PURPOSE | HISTORICAL_N512_WARMED_PURPOSE | HISTORICAL_N512_WIDE_WARMED_PURPOSE) {
            keys(req, &["role","prompt","prompt_sha256","expected_ids","sample_seed"])?;
            Some(req["sample_seed"].as_u64().ok_or("Expected a uint64 native sampler seed")?)
        } else {
            keys(req, &["role","prompt","prompt_sha256","expected_ids"])?;
            None
        };
        let ids = req["expected_ids"].as_array().ok_or("Expected an output token array")?;
        if !valid_teacher_length(&purpose, ids.len()) {
            return Err("Expected a 16-token frozen prefix or a complete long-run teacher history".into());
        }
        parsed.push(Request { role: text(&req["role"])?, prompt: text(&req["prompt"])?.into(),
            prompt_sha256: text(&req["prompt_sha256"])?, expected_ids: ids.iter().map(integer).collect::<Result<_,_>>()?, sample_seed,
            output_tokens, prompt_tokens, oracle, image });
    }
    Ok(Plan { rank: integer(&data["rank"])?, prompt_tokens: integer(&data["prompt_tokens"])?, purpose, requests: parsed })
}

fn check_plan(plan: &Plan) -> Result<(), String> {
    let g1024 = is_g1024_like(&plan.purpose);
    let supported_prompt = if g1024 {
        plan.prompt_tokens == 8192
    } else {
        [16,512,1024].contains(&plan.prompt_tokens) || super::chunked_prefill_admitted(plan.prompt_tokens)
    };
    if plan.rank >= 8 || !supported_prompt || plan.requests.len() > request_limit(&plan.purpose) {
        return Err("Sequence probe requires a fixed prompt cell and a bounded EP8 plan".into());
    }
    for req in &plan.requests {
        if !valid_teacher_length(&plan.purpose, req.expected_ids.len())
            || req.expected_ids.iter().any(|&id| id >= 129280) ||
            req.prompt_sha256.len() != 64 || !req.prompt_sha256.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
            return Err("Sequence probe requires valid teacher IDs and a lowercase SHA256 per request".into());
        }
    }
    let reqs = &plan.requests;
    match plan.purpose.as_str() {
        BATCH_LONG_PURPOSE => batch_long_sequence_probe::check_plan(plan)?,
        "batch-decode" | "batch-decode-closed-loop" | BATCH_TIMING_PURPOSE | BATCH_G1024_TIMING_PURPOSE | BATCH_R11_TIMING_PURPOSE => {
            let width = batch_width(plan)?;
            if is_closed_loop(&plan.purpose) {
                if g1024 {
                    // The corpus timing also admits 16 requests per rank (width 8): the
                    // batch-invariance check compares each request's tokens with the
                    // width-32 run.
                    let r11_width8 = plan.purpose == BATCH_R11_TIMING_PURPOSE && matches!(width, 8 | 192);
                    if (width != 32 && !r11_width8) || reqs.iter().any(|r| r.sample_seed.is_none()) {
                        return Err("G1024 timing requires N8192 and 64 seeded requests per rank".into());
                    }
                } else if plan.prompt_tokens != 16
                    && std::env::var("DS41F_R10_BATCH_PACKED_PREFILL").as_deref() != Ok("1") {
                    return Err("Long closed-loop prompts require packed prefill scheduling".into());
                }
                // A long-context plan may hold fewer requests than four.
                let case_count = (2 * width).min(4).min(reqs.len());
                let cases = &reqs[..case_count];
                if plan.purpose != BATCH_R11_TIMING_PURPOSE
                    && (cases.iter().map(|r| &r.prompt_sha256).collect::<std::collections::BTreeSet<_>>().len() != case_count
                        || reqs.iter().enumerate().any(|(i, req)| req.prompt_sha256 != cases[i % case_count].prompt_sha256
                            || req.sample_seed != cases[i % case_count].sample_seed))
                {
                    return Err(format!("Closed-loop batch requires {case_count} distinct frozen cases in issue order"));
                }
            }
            if reqs.iter().any(|req| req.role != "request")
                || (width > 1 && reqs.chunks_exact(width).any(|wave| {
                    !wave.iter().any(|req| req.prompt_sha256 != wave[0].prompt_sha256)
                }))
            {
                return Err("Each decode wave requires independent requests with at least two frozen inputs".into());
            }
            let mut teacher_by_input = std::collections::BTreeMap::new();
            for request in reqs {
                if teacher_by_input.insert(&request.prompt_sha256, &request.expected_ids)
                    .is_some_and(|previous| previous != &request.expected_ids)
                {
                    return Err("Repeated frozen inputs need identical teacher tokens".into());
                }
            }
        }
        HISTORICAL_N16_WAVE_PURPOSE | HISTORICAL_N16_WARMED_PURPOSE => {
            #[cfg(target_os = "linux")]
            historical_c8_probe::check_n16_wave_plan(plan, plan.purpose == HISTORICAL_N16_WARMED_PURPOSE)?;
            #[cfg(not(target_os = "linux"))]
            return Err("Historical N16 width-eight diagnostic requires Linux".into());
        }
        HISTORICAL_N512_WAVE_PURPOSE | HISTORICAL_N512_WARMED_PURPOSE | HISTORICAL_N512_WIDE_WARMED_PURPOSE => {
            #[cfg(target_os = "linux")]
            historical_c8_probe::check_n512_wave_plan(plan, plan.purpose != HISTORICAL_N512_WAVE_PURPOSE)?;
            #[cfg(not(target_os = "linux"))]
            return Err("Historical N512 width-eight diagnostic requires Linux".into());
        }
        HISTORICAL_N512_PACKED_PURPOSE => {
            #[cfg(target_os = "linux")]
            historical_c8_probe::check_n512_packed_plan(plan)?;
            #[cfg(not(target_os = "linux"))]
            return Err("Historical N512 paired prefill diagnostic requires Linux".into());
        }
        HISTORICAL_C8_PURPOSE => {
            #[cfg(target_os = "linux")]
            historical_c8_probe::check_plan(plan)?;
            #[cfg(not(target_os = "linux"))]
            return Err("Historical C8 dispatch observations require Linux".into());
        }
        "prefill-only" => {
            if reqs.len() != 1 || reqs[0].role != "A" || !super::chunked_prefill_admitted(plan.prompt_tokens) {
                return Err("Prefill-only probe requires one chunked prompt request".into());
            }
        }
        "reset" | "graph-reset" | "long-run" | "graph-long-run" => {
            if reqs.len() != 3 || reqs.iter().map(|r| r.role.as_str()).ne(["A","B","A"]) ||
                reqs[0].prompt_sha256 != reqs[2].prompt_sha256 || reqs[0].prompt_sha256 == reqs[1].prompt_sha256 ||
                reqs[0].expected_ids != reqs[2].expected_ids || reqs[0].expected_ids == reqs[1].expected_ids {
                return Err("Sequence reset probe requires a distinct B request between identical A requests".into());
            }
        }
        "graph-diff" => {
            if reqs.len()!=2 || reqs.iter().map(|r|r.role.as_str()).ne(["A","B"]) || reqs[0].prompt_sha256==reqs[1].prompt_sha256 ||
                reqs[0].expected_ids==reqs[1].expected_ids {return Err("Graph difference probe needs distinct A and B requests".into());}
        }
        "timing" | "graph-timing" => {
            let warm = reqs.iter().take_while(|r| r.role == "warmup").count();
            if warm == 0 || reqs.len() - warm < 5 || reqs[warm..].iter().any(|r| r.role != "measure") ||
                reqs.iter().any(|r| r.prompt_sha256 != reqs[0].prompt_sha256 || r.expected_ids != reqs[0].expected_ids) {
                return Err("Timing probe needs warm-up then at least five identical measured requests".into());
            }
        }
        _ => return Err("Unknown sequence probe purpose".into()),
    }
    Ok(())
}

fn read_prompt(request: &Request, n: usize) -> Result<Vec<usize>, String> {
    let meta = std::fs::symlink_metadata(&request.prompt).map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.file_type().is_symlink() || meta.len() != (4*n) as u64 {
        return Err("Sequence prompt must be a regular exact-width u32 file".into());
    }
    let bytes = std::fs::read(&request.prompt).map_err(|e| e.to_string())?;
    if crate::tapio::sha256_hex(&bytes) != request.prompt_sha256 { return Err("Sequence prompt hash mismatch".into()); }
    let ids: Vec<_> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize).collect();
    // An image request's span holds DeepInfer's expanded image ids (129282 first, then
    // 129281), and nothing else outside the vocabulary may appear.
    let in_image = |at: usize| request.image.as_ref()
        .is_some_and(|image| (image.start..image.start + image.span).contains(&at));
    let valid = |(at, &id): (usize, &usize)| if in_image(at) {
        id == if Some(at) == request.image.as_ref().map(|image| image.start) {
            crate::layer0::IMAGE_START_ID
        } else {
            crate::layer0::IMAGE_PAD_ID
        }
    } else {
        id < 129280
    };
    if ids.len() != n || !ids.iter().enumerate().all(valid) { return Err("Sequence prompt IDs are invalid".into()); }
    Ok(ids)
}

fn resident_session(value: &Value, rank: usize) -> Result<Value, String> {
    let ptrs = value["ptrs"].as_array().ok_or("Missing EP transport pointers")?;
    if value["rank"].as_u64() != Some(rank as u64) || value["world"] != 8 || value["body"] != "transport" ||
        value["lifetime"] != "engine" || value["engine_output"] != "engine" || value["changes"] != 0 ||
        ptrs.len() != 8 || ptrs.iter().any(|p| p.as_i64().is_none_or(|addr| addr == 0)) ||
        value["observations"].as_u64().is_none_or(|n| n == 0) {
        return Err(format!("Sequence probe requires one observed stable resident EP8 session: {}",
            serde_json::to_string(value).unwrap_or_default().chars().take(600).collect::<String>()));
    }
    Ok(json!([value["base"],value["ptrs"],value["capacity"],value["dispatch_capacity"],value["sym_bytes"]]))
}

fn finish_sample(sampler: Option<crate::cudamem::MemSampler>) -> Result<Value,String> {
    let Some(sampler)=sampler else {return Ok(Value::Null);};
    let s=sampler.finish().ok_or("No measured device memory samples for the long-run phase")?;
    if !s.measured() || s.peak_used_bytes<s.first_used_bytes || s.peak_used_bytes<s.last_used_bytes || s.peak_used_bytes>s.total_bytes {
        return Err("Invalid sampled device memory peak".into());
    }
    Ok(json!({"peak_used_bytes":s.peak_used_bytes,"total_bytes":s.total_bytes,"first_used_bytes":s.first_used_bytes,
        "last_used_bytes":s.last_used_bytes,"samples":s.samples,"peak_kind":"Sampled CUDA device lower bound"}))
}

struct MeasuredPhase { folder: PathBuf, rank: usize, job: String }

impl MeasuredPhase {
    fn selected(plan: &Plan) -> Result<Option<Self>, String> {
        let Some(folder) = std::env::var_os("DS41F_MEASURE_PHASE_DIR") else { return Ok(None); };
        let folder = PathBuf::from(folder);
        let m = std::fs::symlink_metadata(&folder).map_err(|e| e.to_string())?;
        let job = std::env::var("DS41F_RUN_ID").map_err(|_| "Measured phase requires DS41F_RUN_ID")?;
        let valid_job = job.len() == 20 && job.bytes().enumerate().all(|(i, c)| {
            if i == 8 || i == 15 { c == b'-' } else { c.is_ascii_digit() }
        });
        if !matches!(plan.purpose.as_str(), "graph-timing" | BATCH_TIMING_PURPOSE | BATCH_G1024_TIMING_PURPOSE | BATCH_R11_TIMING_PURPOSE | HISTORICAL_C8_PURPOSE | HISTORICAL_N16_WAVE_PURPOSE | HISTORICAL_N16_WARMED_PURPOSE | HISTORICAL_N512_PACKED_PURPOSE | HISTORICAL_N512_WAVE_PURPOSE | HISTORICAL_N512_WARMED_PURPOSE | HISTORICAL_N512_WIDE_WARMED_PURPOSE) || !valid_job || !folder.is_absolute() || !m.is_dir() || m.file_type().is_symlink() {
            return Err("Invalid measured phase admission".into());
        }
        Ok(Some(Self { folder, rank: plan.rank, job }))
    }

    fn boundary(&self, kind: &str, ack: &str) -> Result<(), String> {
        use std::io::Write;
        let pid = std::process::id();
        let marker = self.folder.join(format!("rank{}.{kind}", self.rank));
        let temp = self.folder.join(format!(".rank{}.{kind}.{pid}.tmp", self.rank));
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&temp).map_err(|e| e.to_string())?;
        write!(f, "{pid}").map_err(|e| e.to_string())?;
        drop(f);
        std::fs::hard_link(&temp, &marker).map_err(|e| e.to_string())?;
        std::fs::remove_file(&temp).map_err(|e| e.to_string())?;
        let ack = self.folder.join(ack);
        let deadline = Instant::now() + std::time::Duration::from_secs(45);
        loop {
            match std::fs::read_to_string(&ack) {
                Ok(s) if s == self.job => return Ok(()),
                Ok(s) if !s.is_empty() => return Err("Measured phase acknowledgement belongs to another job".into()),
                Ok(_) => (),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                Err(e) => return Err(e.to_string()),
            }
            if Instant::now() >= deadline { return Err("Measured phase acknowledgement expired".into()); }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    }
}

const BATCH_OUTPUT_TOKENS: usize = 16;

fn batch_width(plan: &Plan) -> Result<usize, String> {
    // A long-context plan (every request carries its prompt length) runs 1 to 64
    // requests per rank at width 32, the width the DSpark verify graphs are built for; the
    // frozen shapes below keep their widths.
    let long = plan.purpose == BATCH_R11_TIMING_PURPOSE
        && !plan.requests.is_empty() && plan.requests.iter().all(|request| request.prompt_tokens.is_some());
    // Diagnostics: with `DS41F_DIAG_RANK_INFLIGHT` a rank may queue more requests than one wave
    // and run them a few at a time (single-request references), still at width 32.
    if long && (plan.requests.len() <= 64 || std::env::var_os("DS41F_DIAG_RANK_INFLIGHT").is_some()) {
        return Ok(32);
    }
    match plan.requests.len() {
        2 => Ok(1),
        16 => Ok(8),
        64 => Ok(32),
        // Wide-decode measurement: 192 requests per wave per rank.
        384 if plan.purpose == BATCH_R11_TIMING_PURPOSE => Ok(192),
        _ => Err("Batch decode requires two complete supported request waves".into()),
    }
}

struct BatchProbeRequest {
    index: usize,
    ids: Vec<usize>,
    logits: Vec<u8>,
    token_ready_ns: Vec<u64>,
    nonfinite_rows: usize,
    submitted_ns: u64,
    prefill_ns: u64,
}

impl BatchProbeRequest {
    fn push(&mut self, row: &[u8], started: Instant) -> Result<(), String> {
        let token = top2_row(row)?;
        self.nonfinite_rows += usize::from(token.nonfinite != 0);
        self.push_token(token.top1, started)?;
        self.logits.extend_from_slice(row);
        Ok(())
    }

    fn push_token(&mut self, token: usize, started: Instant) -> Result<(), String> {
        self.ids.push(token);
        self.token_ready_ns.push(first_output_since_begin_ns(started, Instant::now())?);
        Ok(())
    }

    fn finish_sampled(self, slot: usize, plan: &Plan, output_tokens: usize) -> Result<Value, String> {
        let req = &plan.requests[self.index];
        let generated = &self.ids[plan.requests[self.index].prompt_tokens.unwrap_or(plan.prompt_tokens)..];
        if generated.len() != output_tokens || self.token_ready_ns.len() != output_tokens
            || !self.logits.is_empty()
        {
            return Err("Native sampling batch did not produce a token-only history".into());
        }
        let seed = req.sample_seed.ok_or("Missing native sampler seed")?;
        Ok(json!({
            "index": self.index, "slot": slot, "input_sha256": req.prompt_sha256,
            "sample_seed_sha256": crate::tapio::sha256_hex(&seed.to_le_bytes()),
            "generated_token_ids": generated,
            "first_difference": generated.iter().zip(&req.expected_ids).position(|(got, want)| got != want),
            "prefill_nonfinite_logits_rows": Value::Null,
            "submitted_ns": self.submitted_ns, "prefill_ns": self.prefill_ns,
            "token_ready_ns": self.token_ready_ns,
        }))
    }

    fn finish(self, slot: usize, plan: &Plan, out: &Path) -> Result<Value, String> {
        let req = &plan.requests[self.index];
        let generated = &self.ids[plan.requests[self.index].prompt_tokens.unwrap_or(plan.prompt_tokens)..];
        if generated.len() != BATCH_OUTPUT_TOKENS || self.token_ready_ns.len() != BATCH_OUTPUT_TOKENS {
            return Err("Native batch did not deliver every output position".into());
        }
        let digest = crate::tapio::sha256_hex(&self.logits);
        let file = out.join(format!("logits-{digest}.f32"));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&file) {
            Ok(mut f) => {
                use std::io::Write;
                f.write_all(&self.logits).map_err(|error| error.to_string())?;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.to_string()),
        }
        Ok(json!({
            "index": self.index, "slot": slot, "input_sha256": req.prompt_sha256,
            "generated_token_ids": generated,
            "first_difference": generated.iter().zip(&req.expected_ids).position(|(got, want)| got != want),
            "nonfinite_logits_rows": self.nonfinite_rows,
            "logits_path": file, "logits_sha256": digest, "logits_bytes": self.logits.len(),
            "submitted_ns": self.submitted_ns, "prefill_ns": self.prefill_ns,
            "token_ready_ns": self.token_ready_ns,
        }))
    }
}

/// Divide a frozen rank-local wave into the same 1024-new-token work units
/// used by DeepInfer's NORMAL scheduler with CP=1.
fn packed_wave_geometry(width: usize, prompt: usize) -> Result<(usize, usize), String> {
    const BUDGET: usize = crate::layer0::ENGINE_MAX_TOKENS;
    if width == 0 || !matches!(prompt, 16 | 512 | 1024 | 8192) {
        return Err("Packed batch prefill requires a frozen nonempty prompt wave".into());
    }
    let requests_per_dispatch = (BUDGET / prompt).max(1).min(width);
    Ok((requests_per_dispatch, prompt.min(BUDGET)))
}

fn prefill_packed_wave(
    engine: &mut NativeDecodeBatch,
    model: &mut GenerationModel,
    requests: &mut [BatchProbeRequest],
    prompt: usize,
    wave: usize,
    started: Instant,
    dispatches: &mut Vec<Value>,
) -> Result<(), String> {
    let (width, chunk) = packed_wave_geometry(requests.len(), prompt)?;
    let mut progress = PackedPrefillProgress::default();
    let row_bytes = model.geo.vocab * size_of::<f32>();
    for (group, requests) in requests.chunks_mut(width).enumerate() {
        let first_slot = group * width;
        for begin in (0..prompt).step_by(chunk) {
            let end = (begin + chunk).min(prompt);
            let scheduled: Vec<_> = requests.iter().enumerate().map(|(slot, request)| PackedPrefillRequest {
                request: request.index,
                slot: first_slot + slot,
                prompt: &request.ids,
                tokens: begin..end,
            }).collect();
            let request_order: Vec<_> = scheduled.iter().map(|request| request.request).collect();
            let token_ranges: Vec<_> = scheduled.iter()
                .map(|request| [request.tokens.start, request.tokens.end]).collect();
            let finished_request_order = if end == prompt { &request_order[..] } else { &[] };

            let prefill_start = Instant::now();
            let (logits, prefill_finished, work) = engine.prefill_packed(model, &scheduled, &mut progress)?;
            if logits.len() != finished_request_order.len() * row_bytes {
                return Err("Native packed prefill did not return the scheduled final logits rows".into());
            }
            let elapsed = first_output_since_begin_ns(prefill_start, prefill_finished)?;
            dispatches.push(json!({
                "wave": wave, "forward_ns": elapsed, "work": work,
                "request_order": request_order, "token_ranges": token_ranges,
                "finished_request_order": finished_request_order,
            }));
            for request in requests.iter_mut() {
                request.prefill_ns += elapsed;
            }
            for (request, row) in requests.iter_mut().zip(logits.chunks_exact(row_bytes)) {
                request.push(row, started)?;
            }
        }
    }
    Ok(())
}

fn run_batch_decode(
    model: &mut GenerationModel,
    plan: &Plan,
    inputs: Vec<Vec<usize>>,
    plan_bytes: &[u8],
    out: &Path,
    load_ns: u64,
) -> Result<Value, String> {
    let width = batch_width(plan)?;
    let started = Instant::now();
    let context = plan.prompt_tokens + BATCH_OUTPUT_TOKENS;
    let row_bytes = model.geo.vocab * size_of::<f32>();
    let mut engine = NativeDecodeBatch::new(&model.geo, &model.topo, width, context)?;
    let direct_index_k = std::env::var("DS41F_R10_BATCH_DIRECT_K").as_deref() == Ok("1");
    let packed_prefill = std::env::var("DS41F_R10_BATCH_PACKED_PREFILL").as_deref() == Ok("1");
    let graph = std::env::var("DS41F_R10_BATCH_GRAPH").as_deref() == Ok("1");
    let prefill_baseline = super::batch_decode::packed_prefill_baseline_enabled();
    if prefill_baseline && !packed_prefill {
        return Err("Packed baseline diagnostic requires packed prefill".into());
    }
    if graph {
        if !direct_index_k || (!packed_prefill && plan.prompt_tokens != 16) {
            return Err("Batched graph probe requires direct index K and packed prefill for long prompts".into());
        }
        engine.enable_graph(plan.rank as i32)?;
    }
    let mut session = None;
    let mut finished = Vec::with_capacity(inputs.len());
    let mut dispatches = Vec::with_capacity(2 * (BATCH_OUTPUT_TOKENS - 1));
    let mut prefill_dispatches = Vec::new();
    let mut wave_submitted_ns = 0;
    let mut max_decode_batch = 0;
    let mut input = inputs.into_iter().enumerate();
    for wave in 0..2 {
        let mut requests: Vec<_> = input.by_ref().take(width).map(|(index, ids)| BatchProbeRequest {
            index,
            ids,
            logits: Vec::with_capacity(BATCH_OUTPUT_TOKENS * row_bytes),
            token_ready_ns: Vec::with_capacity(BATCH_OUTPUT_TOKENS),
            nonfinite_rows: 0,
            submitted_ns: wave_submitted_ns,
            prefill_ns: 0,
        }).collect();
        if requests.len() != width {
            return Err("Native batch could not refill every request slot".into());
        }
        if packed_prefill {
            prefill_packed_wave(
                &mut engine, model, &mut requests, plan.prompt_tokens, wave, started,
                &mut prefill_dispatches,
            )?;
        } else {
            for (slot, request) in requests.iter_mut().enumerate() {
                let prefill_start = Instant::now();
                let (row, prefill_finished) = engine.prefill_and_install(
                    slot, model, &request.ids, BATCH_OUTPUT_TOKENS, direct_index_k,
                )?;
                request.prefill_ns = first_output_since_begin_ns(prefill_start, prefill_finished)?;
                request.push(&row, started)?;
            }
        }
        println!("DS41F-BATCH-DECODE phase=prefill-complete rank={} wave={wave} requests={}", plan.rank, requests.len());
        for prediction in 1..BATCH_OUTPUT_TOKENS {
            let scheduled: Vec<_> = requests.iter().enumerate()
                .map(|(slot, request)| BatchDecodeRequest { slot, ids: &request.ids }).collect();
            let batch = scheduled.len();
            let step_started = Instant::now();
            let rows = engine.step(&model.geo, &model.topo, &mut model.weights, &scheduled)?;
            if rows.len() != batch * row_bytes {
                return Err("Native batch decode logits do not cover every scheduled request".into());
            }
            let step_ns = first_output_since_begin_ns(step_started, Instant::now())?;
            for (request, row) in requests.iter_mut().zip(rows.chunks_exact(row_bytes)) {
                request.push(row, started)?;
            }
            max_decode_batch = max_decode_batch.max(batch);
            dispatches.push(json!({
                "wave": wave, "prediction": prediction, "requests": batch,
                "logits_rows": rows.len() / row_bytes, "forward_ns": step_ns,
            }));
        }
        wave_submitted_ns = first_output_since_begin_ns(started, Instant::now())?;
        println!("DS41F-BATCH-DECODE phase=decode-complete rank={} wave={wave} width={max_decode_batch}", plan.rank);
        let current = resident_session(
            &model.weights.ep_session_json().ok_or("Native batch did not run EP")?, plan.rank,
        )?;
        if session.as_ref().is_some_and(|previous| *previous != current) {
            return Err("EP transport pointers changed between decode waves".into());
        }
        session = Some(current);
        for (slot, request) in requests.into_iter().enumerate() {
            finished.push(request.finish(slot, plan, out)?);
        }
    }
    let all_exact = finished.iter().all(|r| r["first_difference"].is_null() && r["nonfinite_logits_rows"] == 0);
    Ok(json!({
        "state": match (graph, all_exact) {
            (true, true) => "GRAPH_NATIVE_BATCH_DECODE_PROBE_PASS",
            (true, false) => "GRAPH_NATIVE_BATCH_DECODE_PROBE_MISMATCH",
            (false, true) => "EAGER_NATIVE_BATCH_DECODE_PROBE_PASS",
            (false, false) => "EAGER_NATIVE_BATCH_DECODE_PROBE_MISMATCH",
        },
        "purpose": plan.purpose, "rank": plan.rank, "prompt_tokens": plan.prompt_tokens,
        "plan_sha256": crate::tapio::sha256_hex(plan_bytes), "load_ns": load_ns,
        "duration_ns": wave_submitted_ns, "completed": finished.len(),
        "peak_inflight": width, "max_decode_batch": max_decode_batch, "decode_dispatches": dispatches,
        "prefill_mode": match (packed_prefill, plan.prompt_tokens) {
            (true, 16) => "packed_n16_eager", (true, _) => "packed_eager", (false, _) => "independent_eager",
        }, "prefill_dispatches": prefill_dispatches,
        "decode_mode": if graph { "native_batch_graph" } else { "native_batch_eager" },
        "batch_graph": engine.finish_graph()?,
        "index_k_handoff": if prefill_baseline {
            "independent_checked_copy"
        } else if packed_prefill || direct_index_k {
            "shared_pool"
        } else {
            "copied"
        },
        "ep_session_stable": true, "requests": finished,
        "first_decode_trace": engine.first_decode_trace(),
        "formal_performance_qualification": false,
    }))
}


fn record_native_engram_close(model: &mut GenerationModel, result: &mut Value) -> Result<(), String> {
    if let Some(gate) = model.weights.native_engram_gate() {
        result["native_engram_gate"] = gate.report();
    }
    if let Some(report) = model.weights.native_token_embedding_report() {
        result["native_token_embedding"] = report;
    }
    if let Some(owner) = model.weights.native_engram() {
        if let Some(report) = owner.borrow().hash_report() {
            result["native_engram_hash"] = report;
        }
        if let Some(profile) = owner.borrow().startup_profile() {
            result["native_engram_startup_profile"] = json!({
                "scope": "native_engram_initialization",
                "clock": "host_wall",
                "phases": profile,
            });
        }
        drop(owner);
        model.weights.close_native_engram()?;
        result["native_engram"] =
            json!({"capacity": crate::layer0::ENGINE_MAX_TOKENS, "closed": true});
    }
    Ok(())
}

fn run_plan(dir: &Path, file: &Path, out: &Path) -> Result<Value, String> {
    let meta = std::fs::symlink_metadata(file).map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.file_type().is_symlink() || meta.len() > 256 * 1024 { return Err("Invalid sequence plan file".into()); }
    let bytes = std::fs::read(file).map_err(|e| e.to_string())?;
    let plan = parse_plan(&bytes)?;
    let batch_long = plan.purpose == BATCH_LONG_PURPOSE;
    // Wide plans (384 requests per rank) need the batch-long file bound.
    if !batch_long && plan.purpose != BATCH_R11_TIMING_PURPOSE && bytes.len() > 64 * 1024 {
        return Err("Sequence plan exceeds 64 KiB".into());
    }
    check_plan(&plan)?;
    let measured_phase=MeasuredPhase::selected(&plan)?;
    #[cfg(not(target_os = "linux"))]
    if is_closed_loop(&plan.purpose) {
        return Err("Closed-loop DP8 scheduler votes require Linux".into());
    }
    #[cfg(target_os = "linux")]
    if is_g1024_like(&plan.purpose) {
        closed_loop_batch_probe::check_g1024_profile(measured_phase.is_some(), |name| std::env::var_os(name))?;
    }
    #[cfg(target_os = "linux")]
    let closed_loop_votes = is_closed_loop(&plan.purpose)
        .then(|| closed_loop_batch_probe::vote_group(&plan)).transpose()?;
    #[cfg(target_os = "linux")]
    if matches!(plan.purpose.as_str(), HISTORICAL_N16_WAVE_PURPOSE | HISTORICAL_N16_WARMED_PURPOSE) {
        if measured_phase.is_none() {
            return Err("Historical N16 width-eight diagnostic requires the broker measured guard".into());
        }
        historical_c8_probe::admit_n16_wave_environment(plan.purpose == HISTORICAL_N16_WARMED_PURPOSE)?;
    }
    #[cfg(target_os = "linux")]
    if plan.purpose == HISTORICAL_N512_PACKED_PURPOSE {
        if measured_phase.is_none() {
            return Err("Historical N512 paired prefill requires the broker measured guard".into());
        }
        historical_c8_probe::admit_n512_packed_environment()?;
    }
    #[cfg(target_os = "linux")]
    if matches!(plan.purpose.as_str(), HISTORICAL_N512_WAVE_PURPOSE | HISTORICAL_N512_WARMED_PURPOSE | HISTORICAL_N512_WIDE_WARMED_PURPOSE) {
        if measured_phase.is_none() {
            return Err("Historical N512 wave requires the broker measured guard".into());
        }
        historical_c8_probe::admit_n512_wave_environment(
            plan.purpose != HISTORICAL_N512_WAVE_PURPOSE,
            plan.purpose == HISTORICAL_N512_WIDE_WARMED_PURPOSE,
        )?;
    }
    let ep = crate::model40::ep_config_env("8")?;
    if ep.rank != plan.rank || !crate::layer0::session_lifetime_enabled() {
        return Err("Sequence probe requires the matching rank and DS41F_EP_SESSION_LIFETIME=1".into());
    }
    let inputs = plan.requests.iter().map(|r| read_prompt(r, r.prompt_tokens.unwrap_or(plan.prompt_tokens))).collect::<Result<Vec<_>,_>>()?;
    std::fs::create_dir(out).map_err(|e| e.to_string())?;
    let graph_long_run = plan.purpose == "graph-long-run";
    let long_run = plan.purpose == "long-run" || graph_long_run;
    let generated_count = if long_run {128} else {16};
    let decode_count = generated_count - 1;
    let sample=||crate::cudamem::MemSampler::start_on(Some(ep.rank as i32));
    let load_sampler=(long_run || batch_long).then(sample);
    let loaded_at = Instant::now();
    let mut startup = (is_closed_loop(&plan.purpose)
        && std::env::var("DS41F_R10_RANK_STARTUP_PROFILE").as_deref() == Ok("1"))
        .then(super::RankStartupProfile::new);
    let native_engram = crate::native_engram::ModelEngramPaths::from_env()?;
    if is_g1024_like(&plan.purpose) && native_engram.is_none() {
        return Err("G1024 timing requires the original Engram runtime".into());
    }
    if native_engram.is_none()
        && (std::env::var_os("DS41F_R10_NATIVE_ENGRAM_HASH_DIR").is_some()
            || std::env::var("DS41F_R10_NATIVE_ENGRAM_HASH_COMPARE").as_deref() == Ok("1"))
    {
        return Err("Native Engram hash requires the original DeepEP fetch path".into());
    }
    if native_engram.is_some()
        && (!is_batch(&plan.purpose)
            || !matches!(plan.prompt_tokens, 16 | 512 | 1024 | 8192)
            || std::env::var("DS41F_R10_BATCH_PACKED_PREFILL").as_deref() != Ok("1")
            || std::env::var("DS41F_R10_BATCH_DIRECT_K").as_deref() != Ok("1")
            || std::env::var("DS41F_R10_NATIVE_DECODE_KV").as_deref() != Ok("1")
            || std::env::var("DS41F_ENGRAM_RESIDENT").as_deref() != Ok("0")
            || std::env::var("DS41F_R10_BATCH_GRAPH_COMPARE").as_deref() == Ok("1")
            || std::env::var("DS41F_R10_BATCH_FIRST_DIFF").as_deref() == Ok("1")
            || super::batch_decode::packed_prefill_baseline_enabled())
    {
        return Err("Native Engram requires an opt-in N16, N512, N1024 or N8192 packed direct-K batch without synchronized diagnostics".into());
    }
    if let Some(profile) = &mut startup {
        profile.mark("native_engram_configuration");
    }
    let mut model = prepare_generation_model(
        dir, Some(40), Some(ep.clone()), native_engram.as_ref(), startup.as_mut(),
    )?;
    let load_ns = first_output_since_begin_ns(loaded_at, Instant::now())?;
    let load_memory=finish_sample(load_sampler)?;
    if batch_long {
        let mut result = batch_long_sequence_probe::run(&mut model, &plan, inputs, &bytes, load_ns, load_memory)?;
        result["original_dg_runtime"] = crate::native_prefill_projection::runtime_profile_report();
        result["native_current_hidden_projection"] = crate::native_prefill_projection::current_hidden_report();
        if let Some(head) = model.weights.native_head_report() {
            result["native_head"] = head;
        }
        for (key, value) in model.weights.native_mhc_reports() {
            if let Some(value) = value {
                result[key] = value;
            }
        }
        record_native_engram_close(&mut model, &mut result)?;
        return Ok(result);
    }
    if plan.purpose == "batch-decode" {
        let mut result = run_batch_decode(&mut model, &plan, inputs, &bytes, out, load_ns)?;
        result["original_dg_runtime"] = crate::native_prefill_projection::runtime_profile_report();
        result["native_current_hidden_projection"] = crate::native_prefill_projection::current_hidden_report();
        if let Some(head) = model.weights.native_head_report() {
            result["native_head"] = head;
        }
        for (key, value) in model.weights.native_mhc_reports() {
            if let Some(value) = value {
                result[key] = value;
            }
        }
        record_native_engram_close(&mut model, &mut result)?;
        return Ok(result);
    }
    #[cfg(target_os = "linux")]
    if let Some(votes) = closed_loop_votes {
        let mut result = closed_loop_batch_probe::run(
            &mut model, &plan, inputs, &bytes, out, load_ns, votes, measured_phase.as_ref(),
        )?;
        let close_started = startup.as_ref().map(|_| Instant::now());
        record_native_engram_close(&mut model, &mut result)?;
        if let Some((profile, close_started)) = startup.zip(close_started) {
            let mut receipt = profile.receipt();
            receipt["post_run_receipt_and_engram_close_wall_ns"] =
                json!(first_output_since_begin_ns(close_started, Instant::now())?);
            result["startup_profile"] = receipt;
        }
        return Ok(result);
    }
    #[cfg(target_os = "linux")]
    if matches!(plan.purpose.as_str(), HISTORICAL_N16_WAVE_PURPOSE | HISTORICAL_N16_WARMED_PURPOSE) {
        return historical_c8_probe::run_historical_waves(
            &mut model, &plan, inputs, &bytes, load_ns,
            measured_phase.as_ref().ok_or("Historical N16 requires the broker measured guard")?,
            plan.purpose == HISTORICAL_N16_WARMED_PURPOSE,
        );
    }
    #[cfg(target_os = "linux")]
    if plan.purpose == HISTORICAL_C8_PURPOSE {
        let phase = measured_phase.as_ref().ok_or("Historical C8 requires the broker measured guard")?;
        return historical_c8_probe::run(dir, out, &mut model, &plan, ep, &inputs, load_ns, phase);
    }
    #[cfg(target_os = "linux")]
    if plan.purpose == HISTORICAL_N512_PACKED_PURPOSE {
        let phase = measured_phase.as_ref().ok_or("Historical N512 requires the broker measured guard")?;
        return historical_c8_probe::run_n512_packed(&mut model, &plan, inputs, &bytes, load_ns, phase);
    }
    #[cfg(target_os = "linux")]
    if matches!(plan.purpose.as_str(), HISTORICAL_N512_WAVE_PURPOSE | HISTORICAL_N512_WARMED_PURPOSE | HISTORICAL_N512_WIDE_WARMED_PURPOSE) {
        let phase = measured_phase.as_ref().ok_or("Historical N512 requires the broker measured guard")?;
        return historical_c8_probe::run_historical_waves(
            &mut model, &plan, inputs, &bytes, load_ns, phase,
            plan.purpose != HISTORICAL_N512_WAVE_PURPOSE,
        );
    }
    if plan.purpose == "prefill-only" {
        return run_generate_inner(dir, out, &inputs[0], 16, None, Some(40), false, GraphArm::Replay,
            Some(ep), Some(&mut model), false, true, None);
    }
    let request_sampler=long_run.then(sample);
    let graph_diff=plan.purpose=="graph-diff";
    if graph_diff && !super::graph_first_diff::enabled() {return Err("Graph difference probe must record actual device boundaries".into());}
    let graph_timing=plan.purpose=="graph-timing";
    let graph_reset = plan.purpose == "graph-reset" || graph_diff || graph_timing || graph_long_run;
    let require_logits_row = graph_reset && !graph_timing && !graph_long_run;
    if graph_diff && plan.prompt_tokens!=16 { return Err("Graph difference trace requires N16".into()); }
    let graph_arm=if graph_reset {GraphArm::Replay} else {GraphArm::Off};
    let mut stable_session = None;
    let mut graph_owner=None;
    let mut rows = Vec::new();
    for (i, (req, ids)) in plan.requests.iter().zip(inputs.iter()).enumerate() {
        if i>0 && req.role=="measure" && plan.requests[i-1].role=="warmup" {
            if let Some(phase)=&measured_phase { phase.boundary("ready","go")?; }
        }
        let dest = out.join(format!("request-{i:02}"));
        std::fs::create_dir(&dest).map_err(|e| e.to_string())?;
        let report = run_generate_inner(dir, &dest, ids, generated_count, None, Some(40), false, graph_arm,
            Some(ep.clone()), Some(&mut model), graph_long_run, false, None)?;
        let generated=report["generated_token_ids"].as_array().ok_or("Missing generated tokens")?;
        let expected=req.expected_ids.iter().map(|&id|json!(id)).collect::<Vec<_>>();
        if report["mode"] != "decode40-generate" || report["input_sha256"] != req.prompt_sha256 ||
            generated.len()!=generated_count || (!(graph_diff && i==1) && generated[..16]!=expected) || report["decode_steps"].as_u64()!=Some((generated_count-1) as u64) ||
            report["logits_evidence"]["read_logits_row"] != require_logits_row || report["logits_evidence"]["top2_entry"] != "compiled_kernel" ||
            report["logits_evidence"]["decode_step_rows_read"] != if require_logits_row {decode_count} else {0} || report["token_ready"]["interval_count"].as_u64()!=Some((generated_count-1) as u64) {
            return Err(format!("Sequence probe request {i} failed the real generation or token timing gate"));
        }
        let memory=if long_run {
            let tokens=report["per_token"].as_array().ok_or("Missing long-run token ledger")?;
            if tokens.len()!=generated_count || tokens.iter().zip(generated).enumerate().any(|(i,(row,token))|
                row["index"].as_u64()!=Some(i as u64) || row["token"]!=*token || row["top1"]!=*token ||
                token.as_u64().is_none_or(|id|id>=129280) ||
                ["top1_value","top2_value"].iter().any(|key|row[*key].as_f64().is_none_or(|v|!v.is_finite()))) {
                return Err("Long-run token ledger is incomplete or nonfinite".into());
            }
            let (total,free)=crate::cudamem::mem_info()?;
            let used=total.checked_sub(free).ok_or("CUDA memory free exceeds total")?;
            Some(json!({"after_request_used_bytes":used,"total_bytes":total,"alloc_pool":report["alloc_pool"],
                "device_weights":report["device_weights"],"device_stage":report["device_stage"]}))
        } else {None};
        let graph_evidence=if graph_reset {
            let g=&report["graph_replay_all"];
            let owner=&g["torch_model_owner"];
            let req=&g["resident_request"];
            let signature=json!([owner["owner_id"],owner["pool"],owner["nodes"],req["dependencies"]]);
            if g["steps_replayed"]!=decode_count || g["eager_prefix_steps"]!=0 || owner["owner_id"].as_u64().is_none_or(|id|id==0) ||
                owner["real_replays"]!=decode_count || owner["cumulative_replays"].as_u64()!=Some((decode_count * (i+1)) as u64) ||
                req["index"].as_u64()!=Some(i as u64) || req["captures_in_request"].as_u64()!=Some(u64::from(i==0)) ||
                req["reused"]!=(i!=0) || (i==0 && !req["reset"].is_null()) ||
                (i>0 && (req["reset"]["all_seed_bytes_exact"]!=true || req["reset"]["all_seed_addresses_retained"]!=true)) ||
                graph_owner.as_ref().is_some_and(|prior| *prior!=signature) {
                return Err(format!("Resident graph request {i} did not prove one unchanged native owner"));
            }
            if graph_owner.is_none() {graph_owner=Some(signature);}
            json!({"resident":req,"owner":owner,"steps_replayed":g["steps_replayed"]})
        } else {Value::Null};
        let session = resident_session(&report["engine_session"], plan.rank)?;
        if stable_session.as_ref().is_some_and(|original| *original != session) {
            return Err("EP transport pointers changed between requests".into());
        }
        if stable_session.is_none() { stable_session = Some(session); }
        rows.push(json!({"index":i,"role":req.role,"input_sha256":req.prompt_sha256,
            "sequence_sha256":report["sequence_sha256"],"generated_token_ids":report["generated_token_ids"],"graph":graph_evidence,"after_request_memory":memory,
            "prefill_logits_sha256":report["per_token"][0]["logits_sha256"],"token_ready":report["token_ready"],
            "prefill_wall_ns":report["token_ready"]["prefill_wall_ns"],"engine_observations":report["engine_session"]["observations"],
            "report_sha256":crate::tapio::sha256_hex(&std::fs::read(dest.join("decode40.json")).map_err(|e|e.to_string())?)}));
    }
    if let Some(phase)=&measured_phase { phase.boundary("done","closed")?; }
    let request_memory=finish_sample(request_sampler)?;
    if matches!(plan.purpose.as_str(),"reset"|"graph-reset"|"long-run"|"graph-long-run") && (rows[0]["sequence_sha256"] != rows[2]["sequence_sha256"] ||
        rows[0]["generated_token_ids"]!=rows[2]["generated_token_ids"] || rows[0]["prefill_logits_sha256"] != rows[2]["prefill_logits_sha256"]) {
        return Err("A/B/A reset did not reproduce the original prompt/sequence bytes".into());
    }
    let graph_closed=if graph_reset {
        let mut retained=model.retained_graph.take().ok_or("Missing retained graph at sequence teardown")?;
        let closed=retained.graph.finish_torch_model()?.ok_or("Missing native owner at teardown")?;
        if closed["real_replays"].as_u64()!=Some((decode_count * rows.len()) as u64) {return Err("Native teardown lost real replays".into());}
        Some(closed)
    } else {None};
    Ok(json!({"state":if graph_diff {"GRAPH_RESIDENT_FIRST_DIFFERENCE_OBSERVED"} else if graph_timing {"GRAPH_RESIDENT_TIMING_PROBE_PASS"} else if graph_long_run {"GRAPH_RESIDENT_LONG_RUN_PROBE_PASS"} else if long_run {"EAGER_RESIDENT_LONG_RUN_PROBE_PASS"} else if graph_reset {"GRAPH_RESIDENT_SEQUENCE_PROBE_PASS"} else {"EAGER_RESIDENT_SEQUENCE_PROBE_PASS"},"purpose":plan.purpose,"rank":plan.rank,
        "prompt_tokens":plan.prompt_tokens,"pid":std::process::id(),"measured_phase_guarded":measured_phase.is_some(),"loaded_once":true,"load_ns":load_ns,
        "plan_sha256":crate::tapio::sha256_hex(&bytes),"ep_session_stable":true,"requests":rows,
        "resident_graph_closed":graph_closed,"load_memory":load_memory,"request_memory":request_memory,"full_state_and_graph_reset_qualified":false,"formal_performance_qualification":false}))
}

pub(super) fn run(args: &[String]) -> ExitCode {
    let result = match args {
        [dir_flag, dir, plan_flag, plan, out_flag, out] if dir_flag == "--dir" && plan_flag == "--plan-file" && out_flag == "--out" =>
            run_plan(Path::new(dir),Path::new(plan),Path::new(out)).and_then(|value| {
                std::fs::write(Path::new(out).join("probe.json"),serde_json::to_vec_pretty(&value).map_err(|e| e.to_string())?).map_err(|e|e.to_string())
            }),
        _ => Err("usage: generation-sequence-probe --dir DIR --plan-file FILE --out NEW_DIR".into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => { eprintln!("GENERATION SEQUENCE PROBE FAILED: {error}"); ExitCode::FAILURE }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn r(role: &str, byte: &str, token: usize) -> Request {
        Request {role:role.into(),prompt:PathBuf::from("fake"),prompt_sha256:byte.repeat(64),expected_ids:vec![token;16], sample_seed: None, output_tokens: None, prompt_tokens: None, oracle: None, image: None}
    }
    #[test]
    fn reset_needs_a_distinct_b_and_equal_a_outputs() {
        let mut p=Plan {rank:1,prompt_tokens:512,purpose:"reset".into(),requests:vec![r("A","a",2),r("B","b",3),r("A","a",2)]};
        assert!(check_plan(&p).is_ok());p.requests[2].expected_ids[15]=3;assert!(check_plan(&p).is_err());
        p.requests[2]=r("A","a",2);p.requests[1]=r("B","a",2);assert!(check_plan(&p).is_err());
    }
    #[test]
    fn graph_long_run_uses_the_frozen_prefix_and_requires_a_distinct_b() {
        let mut p = Plan {rank:7,prompt_tokens:1024,purpose:"graph-long-run".into(),
            requests:vec![r("A","a",2),r("B","b",3),r("A","a",2)]};
        assert!(check_plan(&p).is_ok());
        p.requests[1].expected_ids = p.requests[0].expected_ids.clone();
        assert!(check_plan(&p).is_err());
    }

    #[test]
    fn width_one_closed_loop_requires_two_distinct_requests() {
        let mut plan = Plan {
            rank: 0,
            prompt_tokens: 16,
            purpose: BATCH_TIMING_PURPOSE.into(),
            requests: vec![r("request", "a", 7), r("request", "b", 8)],
        };
        plan.requests[0].sample_seed = Some(11);
        plan.requests[1].sample_seed = Some(12);
        assert_eq!(batch_width(&plan).unwrap(), 1);
        assert!(check_plan(&plan).is_ok());
        plan.requests[1].prompt_sha256 = plan.requests[0].prompt_sha256.clone();
        assert!(check_plan(&plan).is_err());
    }

    fn g1024_plan(prompt: usize, requests: usize) -> Value {
        let rows: Vec<_> = (0..requests).map(|i| {
            let case = i % 4;
            json!({
                "role": "request", "prompt": format!("/fixture/prompt-{case}.u32"),
                "prompt_sha256": format!("{case:064x}"), "expected_ids": vec![case; 16],
                "sample_seed": 41 + case,
            })
        }).collect();
        json!({"rank": 7, "prompt_tokens": prompt, "purpose": BATCH_G1024_TIMING_PURPOSE, "requests": rows})
    }

    #[test]
    fn g1024_plan_requires_n8192_and_the_complete_seeded_prefix_rotation() {
        let validate = |value: &Value| parse_plan(&serde_json::to_vec(value).unwrap()).and_then(|plan| check_plan(&plan));
        let good = g1024_plan(8192, 64);
        assert!(validate(&good).is_ok());
        for (prompt, requests) in [(1024, 64), (8192, 16), (8192, 63), (8192, 65)] {
            assert!(validate(&g1024_plan(prompt, requests)).is_err());
        }
        let mut wrong = good.clone();
        wrong["requests"][4]["sample_seed"] = json!(42);
        assert!(validate(&wrong).is_err());
        wrong = good.clone();
        wrong["requests"].as_array_mut().unwrap().swap(4, 5);
        assert!(validate(&wrong).is_err());
        for count in [15, 128, 1024] {
            let mut wrong = good.clone();
            wrong["requests"][0]["expected_ids"] = json!(vec![0; count]);
            assert!(validate(&wrong).is_err());
        }
        let mut wrong = good;
        wrong["requests"][0].as_object_mut().unwrap().remove("sample_seed");
        assert!(validate(&wrong).is_err());
    }

    #[test]
    fn r11_plan_accepts_distinct_prompts_without_a_teacher_and_keeps_g1024_rules() {
        let validate = |value: &Value| parse_plan(&serde_json::to_vec(value).unwrap()).and_then(|plan| check_plan(&plan));
        let r11 = |prompt: usize, requests: usize| {
            let rows: Vec<_> = (0..requests).map(|i| json!({
                "role": "request", "prompt": format!("/fixture/sharegpt-{i}.u32"),
                "prompt_sha256": format!("{i:064x}"), "expected_ids": Vec::<usize>::new(),
                "sample_seed": 1000 + i,
            })).collect();
            json!({"rank": 3, "prompt_tokens": prompt, "purpose": BATCH_R11_TIMING_PURPOSE, "requests": rows})
        };
        let good = r11(8192, 64);
        assert!(validate(&good).is_ok());
        assert!(is_closed_loop(BATCH_R11_TIMING_PURPOSE) && is_g1024_like(BATCH_R11_TIMING_PURPOSE));
        // 16 requests per rank (width 8) is the batch-invariance check.
        assert!(validate(&r11(8192, 16)).is_ok());
        // Diagnostic plans may give each request its own output length.
        let mut variable = good.clone();
        variable["requests"][1]["output_tokens"] = json!(300);
        let parsed = parse_plan(&serde_json::to_vec(&variable).unwrap()).unwrap();
        assert_eq!((parsed.requests[0].output_tokens, parsed.requests[1].output_tokens), (None, Some(300)));
        assert!(check_plan(&parsed).is_ok());
        variable["requests"][1]["output_tokens"] = json!(1025);
        assert!(validate(&variable).is_err());
        assert!(validate(&r11(8192, 384)).is_ok());
        for (prompt, requests) in [(1024, 64), (1024, 16), (8192, 8), (8192, 63), (8192, 65), (8192, 385)] {
            assert!(validate(&r11(prompt, requests)).is_err());
        }
        // A 16-token teacher is still accepted; any other non-empty length is not.
        let mut with_teacher = good.clone();
        with_teacher["requests"][0]["expected_ids"] = json!(vec![5; 16]);
        assert!(validate(&with_teacher).is_ok());
        with_teacher["requests"][0]["expected_ids"] = json!(vec![5; 3]);
        assert!(validate(&with_teacher).is_err());
        let mut unseeded = good;
        unseeded["requests"][0].as_object_mut().unwrap().remove("sample_seed");
        assert!(validate(&unseeded).is_err());
        // G1024 itself keeps its teacher and frozen four-case rotation.
        let mut g1024 = g1024_plan(8192, 64);
        g1024["requests"][0]["expected_ids"] = json!(Vec::<usize>::new());
        assert!(validate(&g1024).is_err());
    }

    #[test]
    fn g1024_retains_every_sample_and_uses_the_teacher_only_for_the_prefix() {
        let plan = parse_plan(&serde_json::to_vec(&g1024_plan(8192, 64)).unwrap()).unwrap();
        let request = |generated: Vec<usize>, publications: usize| {
            let mut ids = vec![99; plan.prompt_tokens];
            ids.extend(generated);
            BatchProbeRequest {
                index: 0, ids, logits: Vec::new(),
                token_ready_ns: (1..=publications as u64).collect(),
                nonfinite_rows: 0, submitted_ns: 0, prefill_ns: 1,
            }
        };
        let mut outputs = vec![0; 1024];
        outputs[16..].fill(22);
        let result = request(outputs.clone(), 1024).finish_sampled(0, &plan, 1024).unwrap();
        assert_eq!(result["generated_token_ids"], json!(outputs));
        assert_eq!(result["token_ready_ns"].as_array().unwrap().len(), 1024);
        assert!(result["first_difference"].is_null());
        outputs[15] = 17;
        let result = request(outputs.clone(), 1024).finish_sampled(0, &plan, 1024).unwrap();
        assert_eq!(result["first_difference"], 15);
        assert!(request(outputs.clone(), 1023).finish_sampled(0, &plan, 1024).is_err());
        assert!(request(outputs[..1023].to_vec(), 1024).finish_sampled(0, &plan, 1024).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn historical_n512_packed_plan_requires_two_distinct_seeded_complete_requests() {
        let row = |input: usize| json!({
            "role": "request", "prompt": format!("/fixture/request-{input}.u32"),
            "prompt_sha256": format!("{input:064x}"), "expected_ids": vec![17; 16],
            "sample_seed": input,
        });
        let plan = |prompt, rows| parse_plan(&serde_json::to_vec(&json!({
            "rank": 0, "prompt_tokens": prompt, "purpose": HISTORICAL_N512_PACKED_PURPOSE,
            "requests": rows,
        })).unwrap()).unwrap();
        assert!(check_plan(&plan(512, vec![row(1), row(2)])).is_ok());
        assert!(check_plan(&plan(512, vec![row(1), row(1)])).is_err());
        assert!(check_plan(&plan(512, vec![row(1)])).is_err());
        assert!(check_plan(&plan(1024, vec![row(1), row(2)])).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn historical_n512_width_eight_wave_admits_exactly_four_frozen_pairs() {
        let rows: Vec<_> = (0..8).map(|i| json!({
            "role": "request", "prompt": "unused", "prompt_sha256": format!("{:064x}", i % 4),
            "expected_ids": vec![i % 4; 16], "sample_seed": i % 4 + 10,
        })).collect();
        let bytes = serde_json::to_vec(&json!({
            "rank": 7, "prompt_tokens": 512, "purpose": HISTORICAL_N512_WAVE_PURPOSE,
            "requests": rows,
        })).unwrap();
        let mut plan = parse_plan(&bytes).unwrap();
        assert!(check_plan(&plan).is_ok());
        plan.requests.swap(4, 5);
        assert!(check_plan(&plan).is_err());
        plan.requests.swap(4, 5);
        plan.requests[7].sample_seed = None;
        assert!(check_plan(&plan).is_err());
        plan.requests[7].sample_seed = Some(13);
        plan.prompt_tokens = 16;
        assert!(check_plan(&plan).is_err());
        plan.prompt_tokens = 512;
        plan.requests.pop();
        assert!(check_plan(&plan).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn historical_n512_width32_warmed_requires_all_fixed_rows_in_both_waves() {
        let rows: Vec<_> = (0..64).map(|i| json!({
            "role": "request", "prompt": "unused", "prompt_sha256": format!("{:064x}", i % 4),
            "expected_ids": vec![i % 4; 16], "sample_seed": i % 4 + 10,
        })).collect();
        let bytes = serde_json::to_vec(&json!({
            "rank": 7, "prompt_tokens": 512, "purpose": HISTORICAL_N512_WIDE_WARMED_PURPOSE,
            "requests": rows,
        })).unwrap();
        let mut plan = parse_plan(&bytes).unwrap();
        assert!(check_plan(&plan).is_ok());
        plan.requests.swap(30, 32);
        assert!(check_plan(&plan).is_err());
        plan.requests.swap(30, 32);
        plan.requests[63].sample_seed = None;
        assert!(check_plan(&plan).is_err());
        plan.requests[63].sample_seed = Some(13);
        plan.purpose = HISTORICAL_N512_WARMED_PURPOSE.into();
        assert!(check_plan(&plan).is_err());
        plan.purpose = HISTORICAL_N512_WIDE_WARMED_PURPOSE.into();
        plan.requests.truncate(16);
        assert!(check_plan(&plan).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn historical_n512_warmed_needs_both_frozen_waves() {
        let rows: Vec<_> = (0..16).map(|i| json!({
            "role": "request", "prompt": "unused", "prompt_sha256": format!("{:064x}", i % 4),
            "expected_ids": vec![i % 4; 16], "sample_seed": i % 4 + 10,
        })).collect();
        let bytes = serde_json::to_vec(&json!({
            "rank": 7, "prompt_tokens": 512, "purpose": HISTORICAL_N512_WARMED_PURPOSE,
            "requests": rows,
        })).unwrap();
        let mut plan = parse_plan(&bytes).unwrap();
        assert!(check_plan(&plan).is_ok());
        plan.requests.swap(8, 9);
        assert!(check_plan(&plan).is_err());
        plan.requests.swap(8, 9);
        plan.requests[15].expected_ids[5] = 0;
        assert!(check_plan(&plan).is_err());
        plan.requests[15].expected_ids[5] = 3;
        plan.purpose = HISTORICAL_N512_WAVE_PURPOSE.into();
        assert!(check_plan(&plan).is_err());
        plan.requests.truncate(8);
        assert!(check_plan(&plan).is_ok());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn historical_n16_width_eight_wave_admits_only_the_single_frozen_issue_order() {
        let rows: Vec<_> = ["a", "b", "c", "d"].into_iter().cycle().take(8)
            .enumerate().map(|(i, case)| json!({
                "role": "request", "prompt": "unused", "prompt_sha256": case.repeat(64),
                "expected_ids": vec![i % 4; 16], "sample_seed": i % 4 + 10,
            })).collect();
        let bytes = serde_json::to_vec(&json!({
            "rank": 7, "prompt_tokens": 16, "purpose": HISTORICAL_N16_WAVE_PURPOSE,
            "requests": rows,
        })).unwrap();
        let mut plan = parse_plan(&bytes).unwrap();
        assert!(check_plan(&plan).is_ok());
        plan.requests.swap(4, 5);
        assert!(check_plan(&plan).is_err());
        plan.requests.swap(4, 5);
        plan.requests[7].expected_ids[5] = 99;
        assert!(check_plan(&plan).is_err());
        plan.requests[7].expected_ids[5] = 3;
        plan.prompt_tokens = 512;
        assert!(check_plan(&plan).is_err());
        plan.prompt_tokens = 16;
        plan.requests.pop();
        assert!(check_plan(&plan).is_err());

        let mut warmed = parse_plan(&bytes).unwrap();
        let mut duplicate = parse_plan(&bytes).unwrap().requests;
        warmed.purpose = HISTORICAL_N16_WARMED_PURPOSE.into();
        assert!(check_plan(&warmed).is_err());
        warmed.requests.append(&mut duplicate);
        assert!(check_plan(&warmed).is_ok());
        warmed.requests[8].sample_seed = Some(1337);
        assert!(check_plan(&warmed).is_err());
    }

    #[test]
    fn width_one_numeric_probe_admits_two_distinct_requests() {
        let mut plan = Plan {
            rank: 0,
            prompt_tokens: 16,
            purpose: "batch-decode".into(),
            requests: vec![r("request", "a", 7), r("request", "b", 8)],
        };
        assert_eq!(batch_width(&plan).unwrap(), 1);
        assert!(check_plan(&plan).is_ok());
        plan.requests.pop();
        assert!(check_plan(&plan).is_err());
    }

    #[test]
    fn timing_needs_warmup_and_five_measured_requests() {
        let mut p=Plan {rank:0,prompt_tokens:16,purpose:"timing".into(),requests:vec![r("warmup","a",7)]};
        p.requests.extend((0..5).map(|_|r("measure","a",7)));assert!(check_plan(&p).is_ok());
        p.requests.pop();assert!(check_plan(&p).is_err());
    }
}
