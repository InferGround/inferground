//! Tencent Hy4f backend of the inferground serving seam (the backend contract and the artifact layout).
//!
//! The backend wraps the capacity service of `hy4f-engine`: a front end that routes
//! requests to eight rank workers (one per B200, DP8 attention + EP8 MoE), each running
//! its own `RankScheduler` and forward loop and talking line-delimited JSON on its
//! stdin/stdout. `submit` / `cancel` / `load` map onto `serve_front::Front`; the workers
//! are this binary re-executed as `inferground worker`. The crate is the GLM-5.3 line's backend,
//! copied with the line's rename, then wired to Hy4f.
//!
//! Status: `launch` starts the eight workers from the compiled-in defaults of hy4f-engine
//! (`serve_launch::B200X8`) on the calling (main) thread, with the rank configurations,
//! environment and front-end spec `ig-hy4f-serve --stage-manifest` builds; `worker_main` runs one
//! rank (`capacity_worker::run_embedded`). Greedy and device-sampled requests, logprobs and
//! grammars; a request goes to the DP rank the front end routed it to. No speculative decoding:
//! Hy4f has no MTP layer, so the MTP, verify-graph and history-lookup
//! options are refused rather than ignored. Batch-invariant logits are on by default
//! (`[scheduler] batch_invariant`). `Prepare` has no W artifact.
//!
//! Images (P6): a request carries at most one, as the image hook made it (`MmInput`, the
//! resized RGB bytes and the expanded placeholder span); `submit` checks it and hands it to the
//! rank in its submit frame. `[scheduler] vision` (on by default) turns image input off: then no
//! rank loads the vision tower, nothing of it is required at startup, and a request with an image
//! is refused (400). The profile declares hy4f's image input (`hy4f_image::vision_spec()`), and the
//! backend's `ModelBackend::image_preprocessor` is [`image_preprocessor`], so the shared front
//! expands images only through hy4f's hook and never builds its built-in pipeline.
//!
//! Runtime artifacts: the build installs the kernel groups and the pinned runtime under
//! `<exe_dir>/inferground-kernels/` (artifact class K) and the layout follows from that directory
//! (`Layout::from_installed`, the P3 stage-a group included). The internal scheduler key
//! `hy4f.stage_manifest` names a measured stage manifest instead (development override).

#[cfg(not(feature = "hw-b200x8"))]
compile_error!("hy4f-serve needs a hardware profile: enable feature `hw-b200x8`");

/// The Hy4f checkpoint this build serves: its geometry, read from `config.json` and checked (P1).
pub mod profile;

use inferground_backend::profile::{hf_profile, StaticProfile};
use inferground_backend::{
    ArtifactKey, CacheTier, ArtifactRecord, ArtifactSpec, BackendMetrics, BuildInfo, Capabilities, Event, EventSink,
    Finish, GenRequest, GpuSet, Health, HwId, LaunchSpec, LoadSnapshot, MmDtype, ModelBackend, ModelProfile,
    Prepare, RankCacheStats, RankLoad, ReqHandle, Reject, TokenLogprob, Usage, WeightsInfo, WorkerArgs,
};
use hy4f_engine::serve_front::{self, Front, Refusal, Submission, SubmitImage};
use hy4f_engine::serve_launch::{self, Defaults, Layout, B200X8};
use hy4f_engine::serve_scheduler::SamplingExtras;
use hy4f_engine::serve_vision;
use hy4f_engine::serve_wire::{Sample, SAMPLING_EPS};
use serde_json::Value;
use smallvec::SmallVec;
use inferground_backend::GrammarHandle;
use inferground_grammar::{MaskSlot, MaskWorkerPool, StepRow};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// Internal scheduler key naming a measured stage manifest as the artifact layout; empty
/// (the default) means the installed build next to the binary.
pub const STAGE_MANIFEST_KEY: &str = "hy4f.stage_manifest";
/// Reserved scheduler key `--disable-speculative-decoding` sets to false (the seam's
/// `SPECULATIVE_DECODING_KEY`; read here until `LaunchSpec::speculative_enabled` lands in
/// the integration branch).
pub const SPECULATIVE_DECODING_KEY: &str = "speculative_decoding";
/// The workers' compiler-refusal guard, built from `native/guard/no_compile.c` (build.rs).
pub const GUARD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/no-compile.so"));
/// Kernel directory next to the binary, written by the build (artifact class K; groups under
/// `hy4f/`, the pinned runtime under `runtime/`).
pub const KERNELS_DIR: &str = "inferground-kernels";

/// Model id (the `model-*` feature suffix).
pub const MODEL: &str = "hy4f";
pub const SERVED_NAME: &str = concat!("hy", "4-flash");
/// Hardware id (the `hw-*` feature suffix).
pub const HW: &str = "b200x8";
/// CUDA arch of the pinned trtllm-gen FMHA cubins and of this line's device code.
pub const CUDA_ARCH: &str = "sm_100a";
/// Layout version of the W artifacts (the layout key).
pub const LAYOUT_VERSION: u32 = 1;
/// The pinned build and runtime artifacts; its stamp is checked against the
/// `inferground-kernels/STAMP` the build wrote.
pub const KERNELS_TOML: &[u8] = include_bytes!("../kernels.toml");
/// KV page size in tokens (the prefix cache's page).
pub const PAGE_TOKENS: u32 = 128;
/// Data-parallel attention ranks.
pub const RANKS: u16 = 8;

/// Scheduler key: KV cache element type.
pub const KV_CACHE_DTYPE_KEY: &str = "kv_cache_dtype";
/// FP8 E4M3 raw576 rows (512 latent + 64 rope) are the only KV layout of this line: the
/// 1M-per-card memory plan needs them, and the attention kernel reads them.
pub const KV_CACHE_DTYPE: &str = "fp8_e4m3";
pub const KV_CACHE_DTYPE_BF16: &str = "bf16";
/// Scheduler key: batch-invariant logits. On (the default), the same
/// request gives bit-identical logits whether its prefix is a cache hit or a miss, whoever it
/// is batched with, however it is chunked, graph or eager: the
/// attention keeps each sequence's KV on one CTA. Off, the attention splits KV by FlashInfer's
/// own rule (faster) and only parity with the reference's behaviour is promised.
pub const BATCH_INVARIANT_KEY: &str = "batch_invariant";
/// Scheduler key: image input (P6). On (the default,
/// `serve_launch::Defaults::vision`): every rank opens the vision tower and requests may carry an
/// image. Off: no rank loads the tower, the vit kernel group and the checkpoint's image path are
/// neither required nor read at startup, and a request with an image is refused with
/// [`VISION_OFF`] (HTTP 400).
pub const VISION_KEY: &str = "vision";
/// Scheduler key: the attention output gate's projection reuses q_a's quantization of the same
/// normed rows (one quantization fewer per layer, the same bits). On by default
/// (`serve_launch::Defaults::share_qkv_gate_quant`).
pub const SHARE_QKV_GATE_QUANT_KEY: &str = "share_qkv_gate_quant";
/// Scheduler key: every row of a sparse MLA decode in one launch, oversubscribed launches on the
/// static tile scheduler of the patched FMHA module, instead of at most one row per SM per launch.
/// The same bits. On by default (`serve_launch::Defaults::static_sparse_decode`).
pub const STATIC_SPARSE_DECODE_KEY: &str = "static_sparse_decode";
/// Scheduler key: the iHC on hpc-ops' kernels (its pre, its fused post_pre between sublayers, its
/// head; the installed `ihc` kernel group) instead of the stage A pre and post. Another reduction
/// order: the outputs change (at rounding level). Off by default (`serve_launch::Defaults::ihc_hpc`);
/// on, a missing group refuses the start (`serve_launch::launch_ihc`).
pub const IHC_HPC_KEY: &str = "ihc_hpc";
/// Scheduler key: pooled prefill, the ranks computing slices of each other's prompts in one step
/// (context parallel). On by default (`serve_launch::POOLED_PREFILL_BY_DEFAULT`). On, every layer's
/// KV allocation keeps its size and gives its last 16,384 slots to a pooled step's foreign rows, so
/// the KV pool per rank, and the context it holds, is that much smaller
/// (`serve_launch::with_pooled_prefill`). The exchange's communicator takes room the pool's rounding
/// leaves under the startup bound; a start without that room on some rank serves with pooled steps
/// off (the same pool), and every rank logs `HY4F_POOLED_PREFILL_FALLBACK` with the bytes short.
pub const POOLED_PREFILL_KEY: &str = "pooled_prefill";
/// Scheduler key: Mega MoE, the routed experts of every MoE layer on DeepGEMM's fused kernel
/// (dispatch, expert GEMMs and combine in one kernel; the shared expert runs before it). Off by
/// default (`serve_launch::MEGA_MOE_BY_DEFAULT`). On, it runs where it can serve: with `batch_invariant =
/// false` or a named `chunk_rows` above 3,840 the launch runs without it, and while it is on
/// speculation off's default chunk rows are capped at 3,840. On, the symmetric buffer and the
/// kernel's scales come out of the KV pool per rank (94,720 tokens, `serve_launch::with_mega_moe`),
/// so the served context is that much shorter: 805,366 with the key `true`, 900,086 by default
/// (below `serve_launch::MIN_SERVED_CONTEXT`, which bounds the step rows' reserve on the pool before
/// this cut). Outputs are not bitwise equal to off (the kernel quantizes activations per 32
/// columns). A start without the kernels in the deepgemm group is refused.
pub const MEGA_MOE_KEY: &str = "mega_moe";
/// The refusal of a request with an image while [`VISION_KEY`] is off.
pub const VISION_OFF: &str = "image input is turned off on this server ([scheduler] vision = false)";
/// The copied line's speculative-decoding options: MTP drafts, the verify graph (it needs two
/// or more drafts) and the history-lookup drafts (they ride MTP verify steps). Hy4f has no MTP
/// layer, so each may only be off; any other value is refused with [`NO_SPECULATIVE_DECODING`].
/// Hy4f's own speculative decoding is DFly2, switched by [`SPECULATIVE_KEY`].
pub const SPECULATIVE_KEYS: [&str; 3] = ["mtp_drafts", "verify_graph", "lookup_drafts"];
/// Scheduler key: Hy4f's speculative decoding, `"dfly"` (the default, `serve_launch::DFLY_BY_DEFAULT`)
/// or `"off"`. `"dfly"` turns DFly2 on: every rank loads the five draft layers and each step verifies
/// K drafts per request ([`SPECULATIVE_DRAFTS_KEY`]; `serve_launch::with_dfly`); the KV pool per rank
/// is `serve_launch::B200X8_DFLY_RESIDENT_TOKENS` (never below 1,000,064, else the configuration is
/// refused; the same for every K) unless `resident_tokens` names another, and the profile's served
/// length is its context limit. `"off"`, or `--disable-speculative-decoding` (which wins over this
/// key), serves without drafts on the full pool `serve_launch::B200X8_RESIDENT_TOKENS`, at the
/// profile's served length unless `--max-model-len` lowers it.
pub const SPECULATIVE_KEY: &str = "speculative";
/// Scheduler key: DFly2's draft depth K, the drafts each step verifies per request, 1 to
/// `serve_launch::DFLY_DRAFTS` (5); the default is `serve_launch::DFLY_DEFAULT_DRAFTS`. Only with
/// [`SPECULATIVE_KEY`] = `"dfly"`: with speculative decoding off any other value than the default
/// is refused (the merged table always carries the default, which then means nothing).
pub const SPECULATIVE_DRAFTS_KEY: &str = "speculative_drafts";
/// Scheduler key: with DFly2, the drafts a decoding request verifies at most in a step planned
/// while its rank's queued prompt tokens (what its admitted requests have left to prefill) exceed
/// [`SPECULATIVE_BACKLOG_TOKENS_KEY`]: 0 to K, default
/// `serve_launch::DFLY_DEFAULT_PREFILL_DRAFTS` (its last token alone, so the prompts get the rows).
/// At or below the backlog every step verifies all K, and every draft pass still drafts K. Only
/// with [`SPECULATIVE_KEY`] = `"dfly"` (off, any other value than the default is refused).
pub const SPECULATIVE_PREFILL_DRAFTS_KEY: &str = "speculative_prefill_drafts";
/// Scheduler key: with DFly2, the queued prompt tokens per rank above which a step verifies the
/// prefill drafts only ([`SPECULATIVE_PREFILL_DRAFTS_KEY`]); default
/// `serve_launch::DFLY_DEFAULT_BACKLOG_TOKENS` (4,096); 0 caps whenever any prompt token waits.
/// Only with [`SPECULATIVE_KEY`] = `"dfly"` (off, any other value than the default is refused).
pub const SPECULATIVE_BACKLOG_TOKENS_KEY: &str = "speculative_backlog_tokens";
/// Scheduler key: the most rows all ranks put into one step: 17,920 by default with DFly2 on,
/// 8,192 off (`serve_launch::default_step_rows`); an explicit value wins. Above 8,192 the startup
/// bound reserves the prefill layer's overflow block for the worst routing of that many rows
/// (`serve_scheduler::overflow_reserve_bytes`), and the default KV pool shrinks by it; a value
/// whose served context would fall below `serve_launch::MIN_SERVED_CONTEXT` is refused.
pub const STEP_ROWS_KEY: &str = "step_rows";
/// [`SPECULATIVE_KEY`]'s values.
pub const SPECULATIVE_OFF: &str = "off";
pub const SPECULATIVE_DFLY: &str = "dfly";
/// Longest `cache_salt` a rank worker takes in a submit frame (hy4f-engine capacity_service.rs,
/// `MAX_CACHE_SALT_BYTES`). The worker treats a longer one as a protocol error and stops, which
/// fails the whole service, so `submit` refuses such a request instead.
pub const MAX_CACHE_SALT_BYTES: usize = 4096;
/// Why [`SPECULATIVE_KEYS`] can only be off.
pub const NO_SPECULATIVE_DECODING: &str = "hy4f has no MTP layer, so MTP drafts, the verify graph and \
     history-lookup drafts stay off (hy4f's speculative decoding is DFly2: speculative = \"dfly\")";

/// Default of `grammar_mask_threads`, the threads that compute the masks of one rank's step (all
/// eight ranks: 32). With four, the masks of 32 requests whose calls are forced take about one decode step.
const MASK_THREADS_PER_RANK: u32 = 4;

/// The defaults of this build's hardware profile.
pub fn defaults() -> &'static Defaults {
    &B200X8
}

/// Images the image hook decodes and resizes at once ([`image_preprocessor`]): fixed, whatever
/// the cores of the host. The front runs the hook on its blocking pool; more requests wait in
/// the hook's first-come, first-served queue.
pub const IMAGE_PREPROCESS_LIMIT: usize = 16;

/// The longest request (prompt plus new tokens) a launch with `defaults` holds
/// (`serve_launch::context_limit`): the model's context, capped by the rank's KV pool
/// (`resident_tokens`) less the positions a request reserves past it (DFly2's 2K). The default
/// pool, `serve_launch::B200X8_DFLY_RESIDENT_TOKENS` with DFly2 on (the default) and
/// `serve_launch::B200X8_RESIDENT_TOKENS` off, is set in one place: its formula over the revert
/// table's BF16 banks, DFly2's bytes and the freed bytes, rounded down to
/// `serve_launch::KV_POOL_TIER`; the profile's length is this function of the defaults (the pool
/// before pooled prefill's cut), so a new tier moves both. The front end reports the served length
/// (`served_max_model_len`, [`served_length`]: on the default launch, with pooled prefill on, the
/// pool less its scratch region) in `/v1/models`' `max_model_len`, and the launch admits against
/// it, which [`check_served_length`] holds to the pool, so a request the pool cannot hold is
/// refused at the front, never by a rank.
pub fn context_limit(defaults: &Defaults) -> u32 {
    serve_launch::context_limit(defaults)
}

/// Refuses a launch whose served length is above what its KV pool holds for `defaults`
/// ([`context_limit`]). The served length is `--max-model-len`, or the profile's length (the
/// defaults' [`context_limit`], [`served_length`]) when it is not given, and the front end reports
/// it (`/v1/models`, `/tokenize`, `/get_model_info`). So a `[scheduler] resident_tokens` below the
/// build's default needs `--max-model-len` lowered with it, to its `context_limit` or less; without
/// it the start is refused, rather than advertising lengths the ranks cannot hold.
pub fn check_served_length(max_model_len: u32, defaults: &Defaults) -> anyhow::Result<()> {
    let limit = context_limit(defaults);
    if max_model_len > limit {
        anyhow::bail!(
            "hy4f: [scheduler] resident_tokens = {} holds requests of up to {limit} tokens, \
             below the served max_model_len {max_model_len}; pass --max-model-len {limit} or less with it",
            defaults.resident_tokens
        );
    }
    Ok(())
}

fn static_profile() -> StaticProfile {
    let d = defaults();
    let mut sched = serde_json::Map::new();
    sched.insert("active_per_rank".into(), d.active_per_rank.into());
    sched.insert("chunk_rows".into(), d.chunk_rows.into());
    sched.insert(STEP_ROWS_KEY.into(), d.step_rows.into());
    sched.insert("resident_tokens".into(), d.resident_tokens.into());
    // MTP's drafts: always 0 on Hy4f (DFly2's depth is `speculative_drafts`).
    sched.insert("mtp_drafts".into(), 0.into());
    sched.insert(SPECULATIVE_KEY.into(), (if d.dfly { SPECULATIVE_DFLY } else { SPECULATIVE_OFF }).into());
    sched.insert(SPECULATIVE_DRAFTS_KEY.into(), serve_launch::DFLY_DEFAULT_DRAFTS.into());
    sched.insert(SPECULATIVE_PREFILL_DRAFTS_KEY.into(), serve_launch::DFLY_DEFAULT_PREFILL_DRAFTS.into());
    sched.insert(SPECULATIVE_BACKLOG_TOKENS_KEY.into(), serve_launch::DFLY_DEFAULT_BACKLOG_TOKENS.into());
    sched.insert("policy".into(), d.policy.into());
    sched.insert("prefill_delay".into(), d.prefill_delay.into());
    sched.insert("mixed_steps".into(), d.mixed_steps.into());
    sched.insert("lookup_drafts".into(), d.lookup_drafts.into());
    sched.insert("verify_graph".into(), d.verify_graph.into());
    sched.insert("prefix_cache".into(), d.prefix_cache.into());
    sched.insert(inferground_backend::GRAMMAR_MASK_THREADS_KEY.into(), MASK_THREADS_PER_RANK.into());
    sched.insert(STAGE_MANIFEST_KEY.into(), "".into());
    sched.insert(KV_CACHE_DTYPE_KEY.into(), KV_CACHE_DTYPE.into());
    sched.insert(BATCH_INVARIANT_KEY.into(), d.batch_invariant.into());
    sched.insert(VISION_KEY.into(), d.vision.into());
    sched.insert(SHARE_QKV_GATE_QUANT_KEY.into(), d.share_qkv_gate_quant.into());
    sched.insert(STATIC_SPARSE_DECODE_KEY.into(), d.static_sparse_decode.into());
    sched.insert(IHC_HPC_KEY.into(), d.ihc_hpc.into());
    sched.insert(POOLED_PREFILL_KEY.into(), serve_launch::POOLED_PREFILL_BY_DEFAULT.into());
    sched.insert(MEGA_MOE_KEY.into(), serve_launch::MEGA_MOE_BY_DEFAULT.into());
    StaticProfile {
        served_name: "hy4f",
        architectures: &[profile::ARCHITECTURE],
        // The official recipes' `hy_v4` family (profile::PARSER_FAMILY); the shared frontend's
        // detectors for it are named `hunyuan` (crates/ carry no model names).
        tool_parser: Some(profile::FRONTEND_PARSER),
        reasoning_parser: Some(profile::FRONTEND_PARSER),
        max_model_len: context_limit(d),
        sched_defaults: sched,
        default_max_queued_requests: d.queue_capacity as u32,
        default_kv_host_cache_bytes: 512 << 30,
    }
}

/// The Hy4f backend.
pub struct Backend {
    front: Arc<Front>,
    capabilities: Capabilities,
    /// The launched KV pool per rank (`[scheduler] resident_tokens`, or the default of the
    /// speculative mode), which `load` reports in pages.
    pool_tokens: u32,
    tiers: CacheTiers,
}

/// Adapts the front end's per-request output to the seam's event channel.
struct Publisher {
    sink: EventSink,
    first: bool,
    /// Prompt tokens served from the prefix cache.
    cached: u32,
}
impl serve_front::EventSink for Publisher {
    fn tokens(&mut self, ids: &[u32], logprobs: Option<&[serve_front::TokenLogprob]>) {
        let cached_tokens = if self.first { Some(self.cached) } else { None };
        self.first = false;
        let logprobs = logprobs.map(|values| {
            ids.iter()
                .zip(values)
                .map(|(&token, v)| TokenLogprob { token, logprob: v.logprob, top: v.top.clone() })
                .collect()
        });
        self.sink.push(Event::Tokens { ids: SmallVec::from_slice(ids), logprobs, cached_tokens });
    }
    fn end(&mut self, finish: serve_front::Finish, prompt_tokens: u32, completion_tokens: u32) {
        let finish = match finish {
            serve_front::Finish::Length => Finish::Length,
            serve_front::Finish::Stop(id) => Finish::Stop(id),
            serve_front::Finish::Abort => Finish::Abort,
            serve_front::Finish::Error(e) => Finish::Error(e),
        };
        let usage = Usage { prompt_tokens, completion_tokens, cached_tokens: self.cached, ..Usage::default() };
        self.sink.push(Event::End { finish, usage });
    }
    fn cached(&mut self, tokens: u32) {
        self.cached = tokens;
    }
    /// The stop token's logprob entry, for the frontend to count it ([`Backend::counts_stop_token`]).
    fn stop_token(&mut self, token: u32, logprob: Option<&serve_front::TokenLogprob>) {
        if let Some(v) = logprob {
            self.sink.set_stop_logprob(TokenLogprob { token, logprob: v.logprob, top: v.top.clone() });
        }
    }
}

/// Pre-capture primary Mega MoE + DFly2 CUDA graph shapes across all 8 ranks before reporting
/// ready so timed single-request and multi-request runs never hit `cudaGraphInstantiate` stalls.
fn prewarm_mega_graphs(front: &Front) {
    struct DoneSink(Option<std::sync::mpsc::SyncSender<()>>);
    impl serve_front::EventSink for DoneSink {
        fn tokens(&mut self, _: &[u32], _: Option<&[serve_front::TokenLogprob]>) {}
        fn end(&mut self, _: serve_front::Finish, _: u32, _: u32) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(());
            }
        }
        fn cached(&mut self, _: u32) {}
        fn stop_token(&mut self, _: u32, _: Option<&serve_front::TokenLogprob>) {}
    }
    let run_wave = |ranks: &[u8]| {
        let mut rxs = Vec::with_capacity(ranks.len());
        for (i, &r) in ranks.iter().enumerate() {
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            let sub = Submission {
                rid: Some(format!("prewarm-{r}-{i}")),
                input_ids: vec![1, 2, 3, 4],
                max_new_tokens: 20,
                min_new_tokens: 20,
                stop_token_ids: Vec::new(),
                routed_rank: Some(r),
                sampling: None,
                extras: None,
                cache_salt: None,
                image: None,
            };
            if front.submit(sub, Box::new(DoneSink(Some(tx)))).is_ok() {
                rxs.push(rx);
            }
        }
        for rx in rxs {
            let _ = rx.recv_timeout(std::time::Duration::from_secs(30));
        }
    };
    let t0 = std::time::Instant::now();
    // 1 req/rank: captures target(rows=6, bucket=1) + dfly(reqs=1) on all 8 ranks.
    run_wave(&[0, 1, 2, 3, 4, 5, 6, 7]);
    // 1 req on rank 0, then rank 1: captures idle target(rows=0, bucket=0) on all 8 ranks.
    run_wave(&[0]);
    run_wave(&[1]);
    // 2 reqs/rank: captures target(rows=12, bucket=1) + dfly(reqs=2) on all 8 ranks.
    let mut wave16 = Vec::with_capacity(16);
    for _ in 0..2 {
        wave16.extend(0..8u8);
    }
    run_wave(&wave16);
    // 8 reqs/rank: captures target(rows=48, bucket=1) + dfly(reqs=8) on all 8 ranks.
    let mut wave64 = Vec::with_capacity(64);
    for _ in 0..8 {
        wave64.extend(0..8u8);
    }
    run_wave(&wave64);
    eprintln!("hy4f: pre-captured Mega MoE + DFly2 CUDA graphs across 8 ranks in {} ms", t0.elapsed().as_millis());
}

/// The front end's device-sampling request; `None` below SGLang's epsilon (greedy).
fn sample_of(s: &inferground_backend::Sampling) -> Option<Sample> {
    if f64::from(s.temperature) < SAMPLING_EPS {
        return None;
    }
    Some(Sample { temperature: s.temperature, top_p: s.top_p, top_k: if s.top_k <= 0 { -1 } else { s.top_k }, min_p: s.min_p, seed: s.seed })
}

/// Penalties, bias and logprobs for the device path; `None` when all are neutral.
fn extras_of(s: &inferground_backend::Sampling, logprobs: Option<u8>) -> Option<SamplingExtras> {
    let x = SamplingExtras {
        frequency_penalty: s.frequency_penalty,
        presence_penalty: s.presence_penalty,
        repetition_penalty: s.repetition_penalty,
        logit_bias: s.logit_bias.clone(),
        logprobs,
    };
    (x != SamplingExtras::default()).then_some(x)
}

/// The eight Hy4 structural tool-call token ids in the official Hy4-flash-FP8 tokenizer
/// (`<tool_call:opensource>`, `</tool_call:opensource>`, `<tool_calls:opensource>`,
/// `</tool_calls:opensource>`, `<arg_key:opensource>`, `</arg_key:opensource>`,
/// `<arg_value:opensource>`, `</arg_value:opensource>`). All eight fall in bitmap word 3751.
const HY4_TOOL_STRUCTURAL_WORD: usize = 120_033 / 32;
const HY4_TOOL_STRUCTURAL_MASK: u32 = (1 << (120_033 % 32))
    | (1 << (120_034 % 32))
    | (1 << (120_035 % 32))
    | (1 << (120_036 % 32))
    | (1 << (120_040 % 32))
    | (1 << (120_041 % 32))
    | (1 << (120_042 % 32))
    | (1 << (120_043 % 32));

/// Every non-special vocabulary token that is a proper byte prefix of one of the eight
/// Hy4 structural tool-call markers (`<`, `</`, `<a`, `<t`).
const HY4_TOOL_PREFIX_TOKENS: [u32; 4] = [27, 358, 24_011, 93_936];

/// At a mandatory Hy4 tool-tag boundary, the shared `hy4_tool_lark` grammar allows both
/// the single added structural token (e.g. `<tool_calls:opensource>`, id 120035) and its
/// plain-BPE spelling starting with `<` / `<t` / `<a` / `</`. Under forced named
/// `tool_choice` on a non-tool prompt, `<` can outrank `<tool_calls:opensource>`, driving
/// generation into multi-token BPE-spelled XML tags that the model was never trained on
/// and that later fail to close `</arg_value:opensource>`.
///
/// Whenever a mask row allows only Hy4 structural tool tokens and their strict BPE
/// prefixes (with at least one structural token allowed), clear the BPE prefix bits so
/// the sampler emits the native structural token directly. Every other grammar position
/// (free text, argument values, JSON schema, regex, EOS-only) is left untouched.
fn prefer_hy4_structural_tokens(row: &mut [u32]) {
    let Some(&word) = row.get(HY4_TOOL_STRUCTURAL_WORD) else {
        return;
    };
    let structural_count = (word & HY4_TOOL_STRUCTURAL_MASK).count_ones();
    if structural_count == 0 {
        return;
    }
    let mut prefix_count = 0u32;
    for &id in &HY4_TOOL_PREFIX_TOKENS {
        let idx = (id / 32) as usize;
        if (row[idx] & (1u32 << (id % 32))) != 0 {
            prefix_count += 1;
        }
    }
    if prefix_count == 0 {
        return;
    }
    let allowed_limit = structural_count + prefix_count;
    let mut total_allowed = 0u32;
    for &w in row.iter() {
        total_allowed += w.count_ones();
        if total_allowed > allowed_limit {
            return;
        }
    }
    if total_allowed == allowed_limit {
        for &id in &HY4_TOOL_PREFIX_TOKENS {
            let idx = (id / 32) as usize;
            row[idx] &= !(1u32 << (id % 32));
        }
    }
}

/// The front end's constrained decoding: a resident mask-worker pool of `threads` for each rank
/// (`grammar_mask_threads` is the threads of one step's masks, and a step is a rank's). The ranks
/// end a step together; with one pool for all of them, their masks came one rank after the other.
struct PoolSource {
    threads: usize,
    /// Words of every matcher's bitmap (one tokenizer per service).
    words: OnceLock<usize>,
}
impl PoolSource {
    fn new(threads: usize) -> Self {
        Self { threads, words: OnceLock::new() }
    }
}
impl serve_front::ConstraintSource for PoolSource {
    fn rank(&self) -> Box<dyn serve_front::Constraints> {
        Box::new(PoolConstraints::new(self.threads))
    }
    fn first_mask(&self, matcher: &mut (dyn std::any::Any + Send), bitmap: &mut [u32]) -> Result<(), String> {
        let handle = matcher.downcast_mut::<GrammarHandle>().ok_or("not a grammar handle")?;
        let words = handle.vocab_words();
        if words > serve_front::MASK_WORDS || *self.words.get_or_init(|| words) != words {
            return Err(format!("grammar vocabulary of {words} words differs from the service's"));
        }
        // As a pool worker does: a matcher that panics costs only its own request.
        let (row, past) = bitmap.split_at_mut(words);
        past.fill(0);
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handle.fill_draft_masks(&[], row)))
            .map_err(|_| "grammar start refused: the matcher panicked".to_string())?;
        prefer_hy4_structural_tokens(bitmap);
        Ok(())
    }
}

/// One rank's constrained requests over its pool: each matcher stays on one worker from
/// admission to release (accept, draft-chain masks and rollback). The matchers' bitmaps
/// (`vocab_words()` words, the tokenizer's vocabulary) are widened to the model vocabulary,
/// tokens past the tokenizer's disallowed.
struct PoolConstraints {
    pool: MaskWorkerPool,
    slots: HashMap<u64, MaskSlot>,
    /// Words of every admitted matcher's bitmap (one tokenizer per service).
    words: Option<usize>,
    scratch: Vec<u32>,
}
impl PoolConstraints {
    fn new(threads: usize) -> Self {
        Self { pool: MaskWorkerPool::new(threads), slots: HashMap::new(), words: None, scratch: Vec::new() }
    }
}
impl serve_front::Constraints for PoolConstraints {
    fn admit(&mut self, key: u64, matcher: Box<dyn std::any::Any + Send>) -> Result<(), String> {
        let handle = matcher.downcast::<GrammarHandle>().map_err(|_| "not a grammar handle".to_string())?;
        let words = handle.vocab_words();
        if words > serve_front::MASK_WORDS || self.words.is_some_and(|w| w != words) {
            return Err(format!("grammar vocabulary of {words} words differs from the service's"));
        }
        self.words = Some(words);
        if self.slots.contains_key(&key) {
            return Err("constrained key admitted twice".into());
        }
        self.slots.insert(key, self.pool.admit(*handle));
        Ok(())
    }
    fn step(&mut self, rows: &[serve_front::ConstraintRow<'_>], bitmap: &mut [u32]) -> Result<Vec<bool>, String> {
        let words = self.words.ok_or("no constrained request admitted")?;
        let total: usize = rows.iter().map(|r| 1 + r.draft.len()).sum();
        if bitmap.len() != total * serve_front::MASK_WORDS {
            return Err("constraint bitmap size".into());
        }
        // Rows past a request's first illegal draft keep this all-allow value (unused).
        self.scratch.clear();
        self.scratch.resize(total * words, u32::MAX);
        let mut at = 0;
        let mut step_rows = Vec::with_capacity(rows.len());
        for r in rows {
            let slot = self.slots.get(&r.key).ok_or("constrained key not admitted")?;
            step_rows.push(StepRow { slot, accept: r.accept, draft: r.draft, row: at });
            at += 1 + r.draft.len();
        }
        let outcomes = self.pool.step(&step_rows, &mut self.scratch, words).map_err(|e| e.to_string())?;
        for (row, out) in self.scratch.chunks_exact(words).zip(bitmap.as_chunks_mut::<{ serve_front::MASK_WORDS }>().0) {
            out[..words].copy_from_slice(row);
            out[words..].iter_mut().for_each(|w| *w = 0);
            prefer_hy4_structural_tokens(out);
        }
        Ok(outcomes.iter().map(|o| o.accepted && !o.poisoned).collect())
    }
    fn release(&mut self, key: u64) {
        if let Some(slot) = self.slots.remove(&key) {
            self.pool.release(slot);
        }
    }
}

/// What hy4f serves: greedy or device-sampled requests (temperature, top-p, top-k,
/// min-p, seed, penalties, logit bias, logprobs, grammars), text or text with one image
/// ([`image_of`]), on the DP rank the front end routed them to (checked here, kept by
/// `serve_front`). Returns the request's image as the rank gets it.
fn admissible(req: &GenRequest, caps: &Capabilities) -> Result<Option<SubmitImage>, Reject> {
    if req.input_ids.is_empty() || req.max_new_tokens == 0 {
        return Err(Reject::Invalid("empty prompt or max_new_tokens 0".into()));
    }
    if req.input_ids.len() as u64 + u64::from(req.max_new_tokens) > u64::from(caps.max_model_len) {
        return Err(Reject::TooLong { max: caps.max_model_len.saturating_sub(req.max_new_tokens) });
    }
    let s = &req.sampling;
    if req.grammar.as_ref().is_some_and(|g| g.vocab_words() > serve_front::MASK_WORDS) {
        return Err(Reject::Invalid("the grammar's vocabulary exceeds the model's".into()));
    }
    if req.logprobs.is_some_and(|k| k > serve_front::MAX_TOP_LOGPROBS) {
        return Err(Reject::Invalid("top_logprobs above the backend's maximum".into()));
    }
    if !(-2.0..=2.0).contains(&s.frequency_penalty)
        || !(-2.0..=2.0).contains(&s.presence_penalty)
        || !(s.repetition_penalty > 0.0 && s.repetition_penalty <= 2.0)
        || s.logit_bias.iter().any(|&(t, b)| t >= hy4f_engine::serve_wire::VOCAB || !b.is_finite())
    {
        return Err(Reject::Invalid("penalties or logit_bias out of range".into()));
    }
    if s.temperature.is_nan() || s.temperature < 0.0 || !(s.top_p > 0.0 && s.top_p <= 1.0) || !(0.0..=1.0).contains(&s.min_p) {
        return Err(Reject::Invalid("temperature, top_p or min_p out of range".into()));
    }
    let image = image_of(req, caps)?;
    if req.routed_rank.is_some_and(|r| r >= RANKS) {
        return Err(Reject::Invalid("routed_rank out of range".into()));
    }
    if req.cache_salt.as_ref().is_some_and(|s| s.len() > MAX_CACHE_SALT_BYTES) {
        return Err(Reject::Invalid(format!("cache_salt longer than {MAX_CACHE_SALT_BYTES} bytes")));
    }
    Ok(image)
}

/// The request's image (P6), `None` for a text request. Refused with HTTP 400 (each message
/// short, without paths or image bytes, as it reaches the client):
/// - any image while image input is off ([`VISION_OFF`]);
/// - more than `serve_vision::MAX_IMAGES_PER_REQUEST` images (vLLM's wording);
/// - an input that is not hy4f's `MmInput` layout (`hy4f_image` crate docs):
///   `U8`, shape `[H, W, 3]` with `H * W * 3` bytes, `hash` 64 lowercase hex digits,
///   and `token_range` the start token, the `H/32 * (W/32 + 1)` pads and the end token of
///   `input_ids` (`serve_vision::check_image_layout`, the worker's own check).
///
/// The bytes are shared with the request (`Arc`), not copied.
fn image_of(req: &GenRequest, caps: &Capabilities) -> Result<Option<SubmitImage>, Reject> {
    let Some(m) = req.mm.first() else { return Ok(None) };
    let invalid = |m: &str| Err(Reject::Invalid(m.into()));
    if !caps.vision {
        return invalid(VISION_OFF);
    }
    if req.mm.len() > serve_vision::MAX_IMAGES_PER_REQUEST {
        return Err(Reject::Invalid(format!(
            "At most {} image(s) may be provided in one prompt.",
            serve_vision::MAX_IMAGES_PER_REQUEST
        )));
    }
    if m.dtype != MmDtype::U8 {
        return invalid("the image must be uint8 RGB");
    }
    let &[height, width, 3] = m.shape.as_slice() else {
        return invalid("the image shape must be [height, width, 3]");
    };
    let bytes = u64::from(height) * u64::from(width) * 3;
    if m.data.len() as u64 != bytes {
        return Err(Reject::Invalid(format!("the image has {} bytes, a {width}x{height} RGB image has {bytes}", m.data.len())));
    }
    if m.hash.len() != 64 || !m.hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return invalid("the image hash must be 64 lowercase hex digits");
    }
    let (begin, end) = (m.token_range.start, m.token_range.end);
    let layout = serve_vision::check_image_layout(&req.input_ids, height, width, begin, end).map_err(Reject::Invalid)?;
    Ok(Some(SubmitImage { layout, hash: m.hash.clone(), rgb: Arc::clone(&m.data) }))
}

impl ModelBackend for Backend {
    fn build_info() -> BuildInfo {
        BuildInfo {
            model: MODEL.into(),
            hw: HW.into(),
            cuda_arch: CUDA_ARCH.into(),
            kernel_stamp: inferground_backend::prepare::kernel_stamp(KERNELS_TOML),
            deps: vec![
                ("flashinfer-cubin".into(), "0.7.4".into()),
                ("source_commit".into(), hy4f_engine::serve_launch::SOURCE_COMMIT.into()),
            ],
        }
    }

    /// What this binary compiled in: the kernels' CUDA architectures (`IG_CUDA_ARCH`,
    /// `none` without CUDA). build-check.toml holds the official build's value.
    fn host_memory_reserve() -> Option<u64> {
        // Names or values that are not UTF-8 cannot be the switch or a list that names it.
        let vars = std::env::vars_os().filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)));
        Some(serve_launch::host_memory_reserve(&vars.collect::<Vec<_>>()))
    }

    fn cache_tiers(
        sched: &inferground_backend::ConfigTable,
        _max_model_len: u32,
        cache: &inferground_backend::CacheSpec,
    ) -> inferground_backend::ConfigTable {
        cache_tiers_table(sched, cache)
    }

    fn build_caps() -> Vec<(String, String)> {
        vec![("cuda_arch".into(), hy4f_engine::KERNEL_CUDA_ARCHS.into())]
    }

    /// The merged `[scheduler]` table, checked before anything starts as `launch` reads it.
    fn validate_config(sched: &inferground_backend::ConfigTable) -> Result<(), String> {
        defaults_with(sched).map(|_| ()).map_err(|e| e.to_string())
    }

    /// The length the launch of this table serves ([`served_length`] of its defaults), which the
    /// front end then reports (`serve --print-config`, `/v1/models`, `/tokenize`,
    /// `/get_model_info`): with pooled prefill on, the profile's length on the default pool is
    /// lowered to what the pool less its scratch region holds; any other length is kept, and the
    /// launch holds it to the pool ([`check_served_length`]). A table [`defaults_with`] refuses keeps
    /// the length as resolved (`validate_config` refuses that table first).
    fn served_max_model_len(sched: &inferground_backend::ConfigTable, max_model_len: u32) -> u32 {
        defaults_with(sched).map_or(max_model_len, |d| served_length(max_model_len, &d))
    }

    /// The values in effect that follow the speculative mode ([`derived`]).
    fn derived_config(sched: &inferground_backend::ConfigTable, max_model_len: u32) -> inferground_backend::ConfigTable {
        derived(sched, max_model_len)
    }

    fn profile(weights: &WeightsInfo) -> anyhow::Result<ModelProfile> {
        profile_with(weights, true)
    }

    /// hy4f's own image path ([`image_preprocessor`], hy4f-image's hook). Always `Some`: a hook
    /// that cannot be built is `Some(Err)` naming the file or value, and the service does not
    /// start; `None` would let the shared front build its built-in pipeline, which is not hy4f's.
    fn image_preprocessor(
        profile: &ModelProfile,
        weights: &WeightsInfo,
    ) -> Option<anyhow::Result<Arc<dyn inferground_backend::ImagePreprocessor>>> {
        crate::image_preprocessor(profile, weights)
    }

    fn launch(spec: LaunchSpec) -> anyhow::Result<Self> {
        let session = serve_launch::new_session().map_err(anyhow::Error::msg)?;
        let run_dir = std::env::temp_dir().join(format!("inferground-hy4f-{session}"));
        let sync = PathBuf::from(format!("/dev/shm/inferground-hy4f-{session}"));
        let inherited: Vec<(String, String)> = std::env::vars().collect();
        let Plan { defaults, prepared, capabilities, .. } = plan_launch(&spec, &session, &run_dir, &sync, &inherited)?;
        // Logged at every start, so a run's log says which logits contract it served under, which
        // speculative mode, KV pool per rank and served length.
        eprintln!(
            "hy4f: {BATCH_INVARIANT_KEY}={} prefix_cache={} speculative_decoding={} {VISION_KEY}={}",
            defaults.batch_invariant,
            defaults.prefix_cache,
            if defaults.dfly { SPECULATIVE_DFLY } else { SPECULATIVE_OFF },
            defaults.vision
        );
        eprintln!("{}", serve_launch::pool_line(&defaults, capabilities.max_model_len));
        std::fs::create_dir_all(run_dir.join("configs"))?;
        let mut worker_args = Vec::with_capacity(prepared.configs.len());
        for (rank, (path, bytes)) in prepared.configs.iter().enumerate() {
            std::fs::write(path, bytes)?;
            worker_args.push(WorkerArgs {
                rank: rank as u16,
                world: RANKS,
                ipc: sync.display().to_string(),
                payload: path.display().to_string(),
            });
        }
        let front_spec = prepared.spec;
        let control = front_spec.control.clone();
        let exe = spec.worker_exe.clone();
        // The front end prepared each rank's environment, directory and pipes on `command`;
        // the seam's spawner adds the death signal and the worker subcommand line.
        let (front, _ready, _pids) = Front::launch_with(front_spec, |rank, command| {
            let stderr = std::fs::OpenOptions::new()
                .append(true)
                .open(control.join(format!("actor-{rank}.stderr")))?;
            let envs: Vec<(std::ffi::OsString, Option<std::ffi::OsString>)> =
                command.get_envs().map(|(k, v)| (k.to_owned(), v.map(|v| v.to_owned()))).collect();
            let cwd = command.get_current_dir().map(Path::to_path_buf);
            inferground_backend::worker::spawn_worker(&exe, &worker_args[rank], |cmd| {
                cmd.env_clear();
                for (k, v) in &envs {
                    if let Some(v) = v {
                        cmd.env(k, v);
                    }
                }
                cmd.env(inferground_backend::worker::PARENT_PID_ENV, std::process::id().to_string());
                if let Some(cwd) = &cwd {
                    cmd.current_dir(cwd);
                }
                cmd.stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::piped())
                    .stderr(stderr);
            })
            .map_err(std::io::Error::other)
        })
        .map_err(anyhow::Error::msg)?;
        // One resident mask-worker pool for each rank.
        front.set_constraints(Box::new(PoolSource::new(spec.grammar_mask_threads())));
        if defaults.mega_moe && defaults.dfly && std::env::var("HY4F_MEGA_GRAPH").as_deref() != Ok("0") {
            prewarm_mega_graphs(&front);
        }
        let tiers = CacheTiers {
            host: defaults.host_cache_bytes > 0,
            disk: defaults.disk_cache.as_ref().map(|(dir, _)| dir.clone()),
            host_off_reason: None,
            disk_off_reason: None,
        };
        Ok(Backend { front, capabilities, pool_tokens: defaults.resident_tokens, tiers })
    }

    fn worker_main(args: WorkerArgs) -> ! {
        let run = || -> anyhow::Result<()> {
            let _ = hy4f_engine::forward_device::capacity_worker::configure_worker_allocator();
            inferground_backend::worker::worker_init()?;
            inferground_backend::worker::log_debug_env(&["HY4F_DEBUG_"]);
            let config = PathBuf::from(&args.payload);
            // `<run_dir>/configs/rank-R.json`: this rank's files go to `<run_dir>/workers`.
            let out = config
                .parent()
                .and_then(Path::parent)
                .map(|run_dir| run_dir.join("workers"))
                .ok_or_else(|| anyhow::anyhow!("worker payload is not a run-directory config"))?;
            hy4f_engine::forward_device::capacity_worker::run_embedded(&config, &out)
                .map_err(|e| anyhow::anyhow!("{e}"))
        };
        match run() {
            Ok(()) => std::process::exit(0),
            Err(e) => {
                eprintln!("CAPACITY_WORKER_FATAL {e}");
                std::process::exit(1)
            }
        }
    }

    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    /// The stop token that ends a request counts as output, as in SGLang and vLLM: the
    /// frontend adds it to `completion_tokens` and, with logprobs, adds the entry the
    /// publisher records ([`Publisher::stop_token`]).
    fn counts_stop_token(&self) -> bool {
        true
    }

    fn submit(&self, req: GenRequest, sink: EventSink) -> Result<ReqHandle, Reject> {
        let image = admissible(&req, &self.capabilities)?;
        let rid = req.rid;
        let submission = Submission {
            rid: Some(format!("r{}", rid.0)),
            input_ids: req.input_ids,
            max_new_tokens: req.max_new_tokens,
            min_new_tokens: req.min_new_tokens,
            stop_token_ids: req.stop_token_ids,
            routed_rank: req.routed_rank.map(|r| r as u8),
            sampling: sample_of(&req.sampling),
            extras: extras_of(&req.sampling, req.logprobs),
            cache_salt: req.cache_salt,
            image,
        };
        let publisher = Box::new(Publisher { sink, first: true, cached: 0 });
        let submitted = match req.grammar {
            Some(handle) => {
                self.front.submit_constrained(submission, Box::new(handle), publisher)
            }
            None => self.front.submit(submission, publisher),
        };
        match submitted {
            Ok(key) => Ok(ReqHandle { rid, token: key }),
            Err(Refusal::Busy(_)) => Err(Reject::Busy),
            Err(Refusal::Invalid(m)) => Err(Reject::Invalid(m)),
            Err(Refusal::TooLong { max }) => Err(Reject::TooLong { max: max.min(u64::from(u32::MAX)) as u32 }),
        }
    }

    fn cancel(&self, h: ReqHandle) {
        self.front.cancel_request(h.token);
    }

    fn load(&self) -> LoadSnapshot {
        let load = self.front.load();
        let total_pages = u64::from(self.pool_tokens / PAGE_TOKENS);
        LoadSnapshot {
            ranks: (0..serve_front::RANKS)
                // As vLLM's num_requests_running / num_requests_waiting: a request the rank's
                // worker has not admitted yet waits, it does not run.
                .map(|r| RankLoad {
                    running: load.running[r] as u32,
                    queued: (load.requests[r] - load.running[r]) as u32,
                    reserved_tokens: load.reserved[r],
                    kv_used_pages: load.kv_used[r],
                    kv_total_pages: total_pages,
                })
                .collect(),
        }
    }

    /// Each rank's prefix-cache lookups and page size, for `/metrics`; the counters stay 0 with
    /// the prefix cache off, as vLLM's do.
    fn cache_stats(&self) -> Option<Vec<RankCacheStats>> {
        Some(self.front.load().lookups.iter().map(|lookups| RankCacheStats {
            page_tokens: PAGE_TOKENS,
            prefix_queried_tokens: lookups.queried_tokens,
            prefix_hit_tokens: lookups.hit_tokens,
        }).collect())
    }

    /// SGLang `/flush_cache`: `device` empties the GPU prefix cache (host copies stay),
    /// `host` the host tier, `all` both. Refused with `busy: ..` while any request is in
    /// flight or cache copies do not land in time. The disk tier is not flushed here: its
    /// files are removed by deleting them.
    fn flush_cache(&self, tier: CacheTier) -> Result<(), String> {
        let wait = Duration::from_secs(30);
        match tier {
            CacheTier::Device => self.front.flush_cache(serve_front::FlushTier::Device, wait).map(|_| ()),
            CacheTier::All => self.front.flush_cache(serve_front::FlushTier::All, wait).map(|_| ()),
            CacheTier::Host if self.tiers.host => {
                self.front.flush_cache(serve_front::FlushTier::Host, wait)?;
                // A rank whose pin failed runs without the host tier: nothing of it to flush.
                let without = self.ranks_without(|t| t.host);
                if without.is_empty() {
                    Ok(())
                } else {
                    Err(format!("flushed the host tier; ranks {without:?} run without one (pinning host memory failed)"))
                }
            }
            CacheTier::Host => Err("the host tier is off (off by default: --kv-host-cache-size <size>|auto with [scheduler] prefix_cache = true turns it on)".into()),
            CacheTier::Storage => Err(match &self.tiers.disk {
                Some(dir) if self.ranks_without(|t| t.disk).len() < usize::from(RANKS) => {
                    format!("the disk tier is not flushed by the server: stop it and delete the files in {}", dir.display())
                }
                Some(dir) => format!("the disk tier is off: {} could not be opened", dir.display()),
                None => "the disk tier is off (no --kv-disk-cache-dir)".into(),
            }),
        }
    }

    fn health(&self) -> Health {
        match self.front.failure() {
            Some(reason) => Health::Failed(reason),
            None if self.front.healthy() => Health::Ready,
            None => Health::Failed("stopping".into()),
        }
    }

    /// The cache tiers' counters, per rank.
    fn metrics(&self) -> BackendMetrics {
        use inferground_backend::{MetricKind, MetricSample};
        let mut samples = Vec::new();
        for (rank, c) in self.front.tier_counters().iter().enumerate() {
            for (name, help, value) in [
                ("hy4f_prefix_host_hit_tokens_total", "Prompt tokens hit on the host tier and loaded back", c.host_hit_tokens),
                ("hy4f_prefix_host_backup_tokens_total", "Tokens backed up to the host tier", c.host_backup_tokens),
                ("hy4f_prefix_disk_prefetched_tokens_total", "Tokens prefetched from the disk tier into the host tier", c.disk_prefetched_tokens),
                ("hy4f_prefix_disk_prefetch_unfulfilled_tokens_total", "Tokens found on the disk tier that a prefetch could not load", c.disk_prefetch_unfulfilled_tokens),
                ("hy4f_prefix_disk_backup_pages_total", "Pages written to the disk tier", c.disk_backup_pages),
                (
                    "hy4f_prefix_host_load_slot_full_total",
                    "Admissions that found every load-back slot busy (a host hit there was a device miss)",
                    c.host_load_slot_full,
                ),
            ] {
                samples.push(MetricSample { name, help, kind: MetricKind::Counter, labels: vec![("rank", rank.to_string())], value: value as f64 });
            }
        }
        BackendMetrics { samples }
    }

    fn shutdown(&self, drain: Duration) {
        let _ = self.front.stop(drain);
    }
}

/// The build's defaults with the merged scheduler table applied: every default key may be
/// overridden, except that the speculative-decoding options ([`SPECULATIVE_KEYS`]) may only be
/// off; an unknown key is refused.
pub fn defaults_with(sched: &inferground_backend::ConfigTable) -> anyhow::Result<Defaults> {
    let mut d = defaults().clone();
    let u32_of = |k: &str, v: &Value| {
        v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| anyhow::anyhow!("{k} must be an unsigned integer"))
    };
    let bool_of = |k: &str, v: &Value| v.as_bool().ok_or_else(|| anyhow::anyhow!("{k} must be a boolean"));
    // Applied after the loop, whatever the table's order: the speculative mode picks the pool and
    // the rows per step unless `resident_tokens` and `chunk_rows` name them, and its depths.
    let (mut dfly, mut drafts, mut prefill_drafts, mut backlog, mut pool, mut chunk, mut step, mut disabled) =
        (d.dfly, None, None, None, None, None, None, false);
    // Applied last: the scratch region comes out of the pool the other keys chose.
    let mut pooled = serve_launch::POOLED_PREFILL_BY_DEFAULT;
    // Then Mega MoE: its buffer and scales come out of the pool too.
    let mut mega = serve_launch::MEGA_MOE_BY_DEFAULT;
    for (k, v) in sched {
        match k.as_str() {
            "active_per_rank" => d.active_per_rank = u32_of(k, v)?,
            "chunk_rows" => chunk = Some(u32_of(k, v)?),
            STEP_ROWS_KEY => step = Some(u32_of(k, v)?),
            "resident_tokens" => pool = Some(u32_of(k, v)?),
            SPECULATIVE_KEY => {
                dfly = match v.as_str() {
                    Some(SPECULATIVE_OFF) => false,
                    Some(SPECULATIVE_DFLY) => true,
                    _ => anyhow::bail!("{k} must be \"{SPECULATIVE_OFF}\" or \"{SPECULATIVE_DFLY}\""),
                }
            }
            SPECULATIVE_DRAFTS_KEY => {
                let (n, most) = (u32_of(k, v)?, serve_launch::DFLY_DRAFTS);
                if !(1..=most).contains(&(n as usize)) {
                    anyhow::bail!("{k} must be 1 to {most} (DFly2's drafts per request), not {n}");
                }
                drafts = Some(n as u8);
            }
            SPECULATIVE_PREFILL_DRAFTS_KEY => {
                let (n, most) = (u32_of(k, v)?, serve_launch::DFLY_DRAFTS);
                if n as usize > most {
                    anyhow::bail!("{k} must be 0 to {SPECULATIVE_DRAFTS_KEY} (at most {most}), not {n}");
                }
                prefill_drafts = Some(n as u8);
            }
            SPECULATIVE_BACKLOG_TOKENS_KEY => backlog = Some(u32_of(k, v)?),
            "mtp_drafts" => {
                if u32_of(k, v)? != 0 {
                    anyhow::bail!("mtp_drafts must be 0: {NO_SPECULATIVE_DECODING}");
                }
            }
            "verify_graph" | "lookup_drafts" => {
                if bool_of(k, v)? {
                    anyhow::bail!("{k} must be false: {NO_SPECULATIVE_DECODING}");
                }
            }
            "mixed_steps" => d.mixed_steps = bool_of(k, v)?,
            "prefix_cache" => d.prefix_cache = bool_of(k, v)?,
            "prefill_delay" => d.prefill_delay = if v.is_null() { None } else { Some(u32_of(k, v)?) },
            "policy" => {
                d.policy = match v.as_str() {
                    Some("prefill_first") => "prefill_first",
                    Some("compatible") => "compatible",
                    _ => anyhow::bail!("policy must be prefill_first or compatible"),
                }
            }
            STAGE_MANIFEST_KEY => {
                if !v.is_string() {
                    anyhow::bail!("{STAGE_MANIFEST_KEY} must be a path or empty");
                }
            }
            SPECULATIVE_DECODING_KEY => {
                // `--disable-speculative-decoding` (false): one token per step; refused below
                // together with DFly2.
                disabled = !bool_of(k, v)?;
            }
            KV_CACHE_DTYPE_KEY => {
                if v.as_str() != Some(KV_CACHE_DTYPE) && v.as_str() != Some(KV_CACHE_DTYPE_BF16) {
                    anyhow::bail!(
                        "{k} must be \"{KV_CACHE_DTYPE}\" or \"{KV_CACHE_DTYPE_BF16}\" (Oracle accuracy toggle)"
                    );
                }
            }
            BATCH_INVARIANT_KEY => d.batch_invariant = bool_of(k, v)?,
            VISION_KEY => d.vision = bool_of(k, v)?,
            SHARE_QKV_GATE_QUANT_KEY => d.share_qkv_gate_quant = bool_of(k, v)?,
            STATIC_SPARSE_DECODE_KEY => d.static_sparse_decode = bool_of(k, v)?,
            IHC_HPC_KEY => d.ihc_hpc = bool_of(k, v)?,
            POOLED_PREFILL_KEY => pooled = bool_of(k, v)?,
            MEGA_MOE_KEY => mega = bool_of(k, v)?,
            inferground_backend::GRAMMAR_MASK_THREADS_KEY => {
                // Reserved backend key, here the threads of each rank's masks; read through
                // LaunchSpec::grammar_mask_threads.
                u32_of(k, v)?;
            }
            // Reserved keys the front end adds after validation: where the host tier's size came
            // from (LaunchSpec::host_tier_origin), not hy4f tunables.
            inferground_backend::HOST_TIER_SOURCE_KEY
            | inferground_backend::HOST_TIER_AVAILABLE_KEY
            | inferground_backend::HOST_TIER_RESERVE_KEY => {}
            other => anyhow::bail!("unknown hy4f scheduler option {other}"),
        }
    }
    // `--disable-speculative-decoding` wins over `speculative` (the merged table always carries
    // the profile's `speculative`, so an explicit "dfly" cannot be told from the default).
    if disabled {
        dfly = false;
    }
    // The merged table always carries the profile's `speculative_drafts` (the default depth): off,
    // that value means nothing; any other is refused.
    let drafts = match drafts {
        Some(k) if !dfly && k != serve_launch::DFLY_DEFAULT_DRAFTS => anyhow::bail!(
            "{SPECULATIVE_DRAFTS_KEY} = {k} needs {SPECULATIVE_KEY} = \"{SPECULATIVE_DFLY}\" \
             (speculative decoding is off)"
        ),
        Some(_) if !dfly => None,
        drafts => drafts,
    };
    // Likewise `speculative_prefill_drafts`.
    let prefill_drafts = match prefill_drafts {
        Some(n) if !dfly && n != serve_launch::DFLY_DEFAULT_PREFILL_DRAFTS => anyhow::bail!(
            "{SPECULATIVE_PREFILL_DRAFTS_KEY} = {n} needs {SPECULATIVE_KEY} = \"{SPECULATIVE_DFLY}\" \
             (speculative decoding is off)"
        ),
        Some(n) if n == serve_launch::DFLY_DEFAULT_PREFILL_DRAFTS => None,
        prefill_drafts => prefill_drafts,
    };
    // Likewise `speculative_backlog_tokens`.
    let backlog = match backlog {
        Some(t) if !dfly && t != serve_launch::DFLY_DEFAULT_BACKLOG_TOKENS => anyhow::bail!(
            "{SPECULATIVE_BACKLOG_TOKENS_KEY} = {t} needs {SPECULATIVE_KEY} = \"{SPECULATIVE_DFLY}\" \
             (speculative decoding is off)"
        ),
        Some(t) if t == serve_launch::DFLY_DEFAULT_BACKLOG_TOKENS => None,
        backlog => backlog,
    };
    // The merged table always carries the profile's `resident_tokens`, `chunk_rows` and `step_rows`
    // (the build's defaults): those values mean the defaults of the chosen mode (DFly2's pool, 2,240
    // rows per rank and 17,920 per step on; the full pool, 4,096 and 8,192 off); any other value is
    // the configuration's own.
    let pool = pool.filter(|&tokens| tokens != defaults().resident_tokens);
    let chunk = chunk.filter(|&rows| rows != defaults().chunk_rows);
    let step = step.filter(|&rows| rows != defaults().step_rows);
    d = serve_launch::with_dfly(d, dfly, drafts, pool).map_err(anyhow::Error::msg)?;
    d = serve_launch::with_step_rows(d, step).map_err(anyhow::Error::msg)?;
    d = serve_launch::with_backlog_drafts(d, prefill_drafts, backlog)
        .map_err(|e| anyhow::anyhow!("{SPECULATIVE_PREFILL_DRAFTS_KEY}: {e}"))?;
    if let Some(rows) = chunk {
        d.chunk_rows = rows;
    }
    // Mega MoE where it can serve: the key on (the profile's value, always merged in, is its
    // default) with batch invariant steps and no named chunk rows above its rows; speculation off's
    // larger default chunk is capped at its rows.
    let mega = mega
        && d.batch_invariant
        && !d.verify_graph
        && chunk.is_none_or(|rows| rows <= serve_launch::MEGA_MOE_ROWS);
    if mega && chunk.is_none() {
        d.chunk_rows = d.chunk_rows.min(serve_launch::MEGA_MOE_ROWS);
    }
    d = serve_launch::with_pooled_prefill(d, pooled).map_err(anyhow::Error::msg)?;
    d = serve_launch::with_mega_moe(d, mega).map_err(anyhow::Error::msg)?;
    // MTP, the verify graph and lookup drafts are off in hy4f-engine's B200X8 and never turned on
    // above; DFly2's drafts are the only ones.
    debug_assert!(
        (if d.dfly { (1..=serve_launch::DFLY_DRAFTS).contains(&usize::from(d.mtp_drafts)) } else { d.mtp_drafts == 0 })
            && !d.verify_graph
            && !d.lookup_drafts
    );
    // The rows of one step stay within what no routing can push past a GPU's MoE workspace; a
    // configuration that could is refused here, before any worker starts (each worker checks again).
    let rows = hy4f_engine::serve_scheduler::RowConfig {
        chunk_rows: d.chunk_rows as usize,
        active_per_rank: d.active_per_rank as usize,
        mtp_drafts: usize::from(d.mtp_drafts),
    };
    // Above 8,192 machine step rows the startup bound holds the prefill layer's overflow block for
    // the worst routing, so a round may outgrow the workspace up to that block.
    let step_rows = d.step_rows as usize;
    hy4f_engine::serve_scheduler::prefill_bound_reserved(
        rows,
        hy4f_engine::serve_scheduler::EP_RANKS,
        Some(step_rows),
        hy4f_engine::serve_scheduler::overflow_rows(step_rows),
    )
    .map_err(anyhow::Error::msg)?;
    Ok(d)
}

/// `serve --print-config`'s `"derived"` for hy4f: the values `launch` takes from the merged table
/// (`sched`, already validated) that follow the speculative mode rather than read as set: the mode,
/// K, the prefill drafts and the backlog (0 off), `step_rows` and the overflow reserve they take,
/// `chunk_rows` (`chunk_rows_source`: `"set"` when the table names
/// another value than the profile's, else `"default"`, the mode's), the KV pool per rank, the
/// scratch region pooled prefill takes from it (0 off), the tokens Mega MoE takes from it (0 off),
/// the context it holds ([`context_limit`])
/// and the served length ([`served_length`] of `max_model_len`). Empty for a table `launch` would
/// refuse.
pub fn derived(sched: &inferground_backend::ConfigTable, max_model_len: u32) -> inferground_backend::ConfigTable {
    let Ok(d) = defaults_with(sched) else { return inferground_backend::ConfigTable::new() };
    let set = sched.get("chunk_rows").and_then(Value::as_u64).is_some_and(|rows| rows != u64::from(defaults().chunk_rows));
    let value = serde_json::json!({
        SPECULATIVE_KEY: if d.dfly { SPECULATIVE_DFLY } else { SPECULATIVE_OFF },
        SPECULATIVE_DRAFTS_KEY: if d.dfly { d.mtp_drafts } else { 0 },
        SPECULATIVE_PREFILL_DRAFTS_KEY: if d.dfly { d.prefill_drafts } else { 0 },
        SPECULATIVE_BACKLOG_TOKENS_KEY: if d.dfly { d.backlog_tokens } else { 0 },
        "chunk_rows": d.chunk_rows,
        "chunk_rows_source": if set { "set" } else { "default" },
        STEP_ROWS_KEY: d.step_rows,
        "overflow_reserve": hy4f_engine::serve_scheduler::overflow_reserve_bytes(d.step_rows as usize),
        "resident_tokens": d.resident_tokens,
        "scratch_tokens": serve_launch::scratch_tokens(&d),
        "exchange_tokens": if d.pooled_prefill { hy4f_engine::cp_plan::CP_EXCHANGE_TOKENS } else { 0 },
        "mega_moe_tokens": serve_launch::mega_cut_tokens(&d),
        "context_limit": context_limit(&d),
        "served_length": served_length(max_model_len, &d),
    });
    value.as_object().cloned().unwrap_or_default()
}

/// What `launch` starts the workers with, before any process exists.
pub struct Plan {
    /// The build's defaults with the `[scheduler]` table applied.
    pub defaults: Defaults,
    /// The artifacts every rank opens: the installed build (staged into the run directory) or a
    /// measured stage manifest, with the served checkpoint.
    pub layout: Layout,
    /// The front end's spec and every rank's configuration file (path, bytes).
    pub prepared: serve_launch::Prepared,
    /// What the launched backend advertises: image input as the merged `[scheduler] vision`.
    pub capabilities: Capabilities,
}

/// The launch of `spec` as session `session` in `run_dir` with the step-sync region `sync`,
/// the workers inheriting from `inherited`: what `ig-hy4f-serve --stage-manifest` builds from the
/// same stage manifest (the defaults of hy4f-engine's B200X8, the same rank configurations,
/// environments and front-end spec), with the deployment's queue size, the checkpoint served by
/// this process and its EOS ids. A served length above what the configured KV pool holds is
/// refused first ([`check_served_length`]). With image input on (`[scheduler] vision`), the vit kernel group
/// and the checkpoint's image path are checked first (`serve_launch::check_vision`); with it off,
/// neither is read. With the hpc iHC on (`[scheduler] ihc_hpc`), its kernel group is checked too
/// (`serve_launch::launch_ihc`). Writes only the staged guard and DeepEP keys of an installed build
/// into `run_dir`, after every check.
pub fn plan_launch(
    spec: &LaunchSpec,
    session: &str,
    run_dir: &Path,
    sync: &Path,
    inherited: &[(String, String)],
) -> anyhow::Result<Plan> {
    let mut defaults = defaults_with(&spec.sched)?;
    let tiers = cache_tiers(&spec.cache, defaults.prefix_cache)?;
    if let (Some(why), true) = (tiers.host_off_reason, spec.cache.host_bytes > 0) {
        eprintln!("hy4f: the host KV tier is off: {why}");
    }
    if let (Some(why), Some(_)) = (tiers.disk_off_reason, &spec.cache.disk_dir) {
        eprintln!("hy4f: the disk KV tier is off: {why}");
    }
    defaults.host_cache_bytes = if tiers.host { spec.cache.host_bytes } else { 0 };
    defaults.disk_cache = tiers.disk.clone().map(|dir| (dir, spec.cache.disk_bytes));
    if tiers.host {
        // Where the size came from, for the ranks' HOST_TIER lines.
        let origin = spec.host_tier_origin();
        defaults.host_cache_origin = Some((origin.source, origin.available, origin.reserve));
    }
    let max_model_len = served_length(spec.max_model_len, &defaults);
    check_served_length(max_model_len, &defaults)?;
    let mut layout = layout_for(spec)?;
    layout.checkpoint = spec.weights.path.clone();
    // The EOS ids as hy4f-engine reads them from the checkpoint (at least one, each inside the
    // vocabulary). The front end stops requests on the profile's ids, so both must agree.
    let eos = serve_launch::eos_token_ids(&layout.checkpoint)
        .map_err(|e| anyhow::anyhow!("hy4f checkpoint {}: {e}", layout.checkpoint.display()))?;
    if eos != spec.profile.eos_token_ids {
        anyhow::bail!(
            "hy4f checkpoint {}: EOS ids {eos:?}, but the profile has {:?}",
            layout.checkpoint.display(),
            spec.profile.eos_token_ids
        );
    }
    // Image input on: the vit kernel group and the checkpoint's image path, for the installed
    // build and a stage manifest alike; a missing part refuses the start (no text-only fallback,
    // refused).
    serve_launch::launch_vision(&defaults, &layout).map_err(anyhow::Error::msg)?;
    // The hpc iHC on: its kernel group, for the installed build and a stage manifest alike.
    serve_launch::launch_ihc(&defaults, &layout).map_err(anyhow::Error::msg)?;
    if layout.roots.is_some() {
        // An installed build: the guard and the DeepEP cache keys of this install.
        layout = serve_launch::stage_installed(&layout, run_dir, GUARD).map_err(anyhow::Error::msg)?;
    }
    let mut prepared = serve_launch::prepare_launch(
        &layout,
        &defaults,
        &spec.worker_exe,
        &[],
        run_dir,
        sync,
        session,
        serve_launch::SOURCE_COMMIT,
        inherited,
    );
    prepared.spec.queue_capacity = spec.max_queued_requests as usize;
    prepared.spec.eos_token_ids = Some(eos);
    // Admission at the served length, which check_served_length held to the configured pool.
    let capabilities = Backend::capabilities_for(max_model_len, &defaults);
    Ok(Plan { defaults, layout, prepared, capabilities })
}

/// The cache tiers a launch builds behind the GPU prefix cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheTiers {
    /// The host tier (`--kv-host-cache-size` above 0, with the prefix cache on).
    pub host: bool,
    /// The disk tier's directory (`--kv-disk-cache-dir`, with the host tier on).
    pub disk: Option<PathBuf>,
    /// Why the host tier is off, when it is.
    pub host_off_reason: Option<&'static str>,
    /// Why the disk tier is off, when it is.
    pub disk_off_reason: Option<&'static str>,
}

/// The tiers `cache` asks for, given the prefix cache setting (as GLM-5.3's). The host tier
/// needs the prefix cache, and the disk tier the host tier: without them the option has no
/// effect (the reasons say why). A relative disk directory is refused: every rank must name
/// the same directory. Pure: `launch` logs the reasons, `serve --print-config` shows them.
pub fn cache_tiers(cache: &inferground_backend::CacheSpec, prefix_cache: bool) -> anyhow::Result<CacheTiers> {
    let host = prefix_cache && cache.host_bytes > 0;
    let host_off_reason = match (prefix_cache, cache.host_bytes > 0) {
        (_, false) => Some("host tier size is 0 (off by default; --kv-host-cache-size <size>|auto turns it on)"),
        (false, true) => Some("the prefix cache is off (off by default; [scheduler] prefix_cache = true turns it on)"),
        (true, true) => None,
    };
    let (disk, disk_off_reason) = match &cache.disk_dir {
        Some(dir) if !dir.is_absolute() => {
            anyhow::bail!("--kv-disk-cache-dir must be an absolute path (got {})", dir.display())
        }
        Some(_) if !host => (None, Some("the disk tier needs the host tier")),
        Some(_) if cache.disk_bytes == 0 => (None, Some("disk tier size is 0")),
        Some(dir) => (Some(dir.clone()), None),
        None => (None, Some("no --kv-disk-cache-dir")),
    };
    Ok(CacheTiers { host, disk, host_off_reason, disk_off_reason })
}

/// The `cache_tiers` table of `serve --print-config`: what `launch` builds for `sched` and
/// `cache` (the host size per rank; 0 or null for a tier not built). A rank whose pin fails
/// runs without the host tier: its `HOST_TIER` line says so.
pub fn cache_tiers_table(sched: &inferground_backend::ConfigTable, cache: &inferground_backend::CacheSpec) -> inferground_backend::ConfigTable {
    let prefix_cache = sched.get("prefix_cache").and_then(Value::as_bool).unwrap_or(defaults().prefix_cache);
    let mut t = inferground_backend::ConfigTable::new();
    t.insert("prefix_cache".into(), prefix_cache.into());
    match cache_tiers(cache, prefix_cache) {
        Ok(tiers) => {
            let per_rank = if tiers.host { cache.host_bytes / u64::from(RANKS) } else { 0 };
            t.insert("host_bytes_per_rank".into(), per_rank.into());
            t.insert("host_off_reason".into(), tiers.host_off_reason.into());
            t.insert("disk_dir".into(), tiers.disk.as_ref().map(|d| d.display().to_string()).into());
            t.insert("disk_bytes".into(), tiers.disk.as_ref().map(|_| cache.disk_bytes).into());
            t.insert("disk_off_reason".into(), tiers.disk_off_reason.into());
        }
        Err(e) => {
            t.insert("host_bytes_per_rank".into(), 0u64.into());
            t.insert("host_off_reason".into(), Value::Null);
            t.insert("disk_dir".into(), Value::Null);
            t.insert("disk_bytes".into(), Value::Null);
            t.insert("disk_off_reason".into(), e.to_string().into());
        }
    }
    t
}

impl Backend {
    /// Ranks whose `tiers` report lacks what `has` asks for.
    fn ranks_without(&self, has: impl Fn(&serve_front::TierCounters) -> bool) -> Vec<usize> {
        self.front.tier_counters().iter().enumerate().filter(|(_, t)| !has(t)).map(|(rank, _)| rank).collect()
    }
}

/// The served length of a launch: `max_model_len` (`--max-model-len`, or the profile's length, the
/// defaults' [`context_limit`]), except that the profile's length on the default pool of the
/// launched mode is lowered to what that launch holds ([`context_limit`] of `defaults`), so
/// switching the mode or K alone starts: DFly2 on with the off pool's profile, a K whose 2K is
/// larger than the default K's, or pooled prefill on (the default pool less its scratch region). It is never raised: the front end serves at most the profile's
/// length (`/v1/models`), so a smaller K, or DFly2 off, serves the default's (at K = 5, 1,005,686;
/// a K = 3 launch holds 1,005,690). Any other length is served as given, and
/// [`check_served_length`] holds it to the pool. The backend's `served_max_model_len` gives the
/// front end this length before it reports any, so every report names the length served.
pub fn served_length(max_model_len: u32, defaults: &Defaults) -> u32 {
    if max_model_len == context_limit(self::defaults()) && serve_launch::is_default_pool(defaults) {
        max_model_len.min(context_limit(defaults))
    } else {
        max_model_len
    }
}

/// What a launch that sets `hy4f.stage_manifest` logs, once, before it reads the manifest.
pub const STAGE_MANIFEST_WARNING: &str = "hy4f.stage_manifest is an internal development option, not supported";

/// The warning line of a scheduler table whose `hy4f.stage_manifest` is set (not empty); `None`
/// for the default (empty or absent). Only logged: the key still selects the stage manifest.
fn stage_manifest_warning(sched: &inferground_backend::ConfigTable) -> Option<String> {
    sched
        .get(STAGE_MANIFEST_KEY)
        .and_then(Value::as_str)
        .filter(|p| !p.is_empty())
        .map(|_| format!("hy4f: warning: {STAGE_MANIFEST_WARNING}"))
}

/// Where this run's artifacts live (see the crate documentation): the installed build
/// next to the binary, or a measured stage manifest named by `hy4f.stage_manifest`
/// (a development override, kept until the installed layout has passed its GPU run).
fn layout_for(spec: &LaunchSpec) -> anyhow::Result<Layout> {
    if let Some(warning) = stage_manifest_warning(&spec.sched) {
        eprintln!("{warning}");
    }
    if let Some(p) = spec.sched.get(STAGE_MANIFEST_KEY).and_then(Value::as_str).filter(|p| !p.is_empty()) {
        let bytes = std::fs::read(p).map_err(|e| anyhow::anyhow!("hy4f stage manifest {p}: {e}"))?;
        let value: Value = serde_json::from_slice(&bytes)?;
        return Layout::from_stage_manifest(&value).map_err(anyhow::Error::msg);
    }
    let exe = std::env::current_exe()?;
    let dir = exe.parent().ok_or_else(|| anyhow::anyhow!("the executable has no directory"))?;
    // No host CUDA toolkit: `stage_installed` gives the workers a placeholder.
    Layout::from_installed(&dir.join(KERNELS_DIR), &spec.weights.path).map_err(anyhow::Error::msg)
}

impl Backend {
    /// Capabilities of a launched hy4f backend with the build's defaults: DFly2's speculative
    /// decoding as `serve_launch::DFLY_BY_DEFAULT` says (no MTP layer), image input on.
    pub fn default_capabilities(max_model_len: u32) -> Capabilities {
        Self::capabilities_with(max_model_len, defaults().vision)
    }

    /// [`Self::default_capabilities`] with image input as the merged `[scheduler] vision` says
    /// (`launch` passes it): the front refuses image parts up front when it is off. On, the front
    /// takes them only through the image hook ([`image_preprocessor`]).
    pub fn capabilities_with(max_model_len: u32, vision: bool) -> Capabilities {
        Self::capabilities_for(max_model_len, &Defaults { vision, ..defaults().clone() })
    }

    /// The capabilities of a launch with `defaults` (the merged `[scheduler]` table): image input as
    /// `vision` says, and with DFly2 on its speculative decoding (`dfly`, depth K).
    pub fn capabilities_for(max_model_len: u32, launched: &Defaults) -> Capabilities {
        let d = defaults();
        let vision = launched.vision;
        Capabilities {
            max_model_len,
            max_new_tokens_cap: max_model_len.saturating_sub(1),
            dp_ranks: RANKS,
            max_running_per_rank: d.active_per_rank,
            max_top_logprobs: serve_front::MAX_TOP_LOGPROBS,
            vision,
            spec_decode: launched
                .dfly
                .then(|| inferground_backend::SpecDecode { kind: SPECULATIVE_DFLY.into(), depth: launched.mtp_drafts }),
            kv_page_tokens: PAGE_TOKENS,
        }
    }
}

/// The checkpoint's profile, with hy4f's image input declared (`hy4f_image::vision_spec()`) when
/// `vision` is set: `Backend::profile` sets it; the shared front refuses to start a backend whose
/// image preprocessor comes with a profile that declares no vision.
fn profile_with(weights: &WeightsInfo, vision: bool) -> anyhow::Result<ModelProfile> {
    let mut p = hf_profile(weights, &static_profile())?;
    profile::check_geometry(&profile::read_geometry(&weights.config)?)?;
    p.vision = vision.then(hy4f_image::vision_spec);
    Ok(p)
}

/// hy4f's image hook, what `ModelBackend::image_preprocessor` of [`Backend`] returns. Always
/// `Some`: a hook that cannot be built (a missing or disagreeing
/// `processor_config.json`, `config.json` value or vision tower tensor, or a profile without
/// hy4f's vision section) is `Some(Err(..))`, so the service does not start; `None` would make the
/// shared front build its built-in pipeline from `profile.vision`, which is not hy4f's. The hook's
/// signature carries no merged `[scheduler]` table, so with `[scheduler] vision = false` the hook
/// is built all the same, checking the checkpoint's image files (an official Hy4f checkpoint has
/// them): the front refuses image parts before calling it (`Capabilities::vision`), and a request
/// with an image never reaches a rank ([`VISION_OFF`]). The hook is [`image_hook`]'s.
pub fn image_preprocessor(
    profile: &ModelProfile,
    weights: &WeightsInfo,
) -> Option<anyhow::Result<Arc<dyn inferground_backend::ImagePreprocessor>>> {
    Some(image_hook(profile, weights).map(|h| Arc::new(h) as Arc<dyn inferground_backend::ImagePreprocessor>))
}

/// hy4f-image's hook with [`IMAGE_PREPROCESS_LIMIT`] images resized at once.
pub fn image_hook(profile: &ModelProfile, weights: &WeightsInfo) -> anyhow::Result<hy4f_image::Hy4fImagePreprocessor> {
    Ok(hy4f_image::Hy4fImagePreprocessor::from_weights(profile, weights)?.with_limit(IMAGE_PREPROCESS_LIMIT))
}

impl Prepare for Backend {
    fn artifact_key(weights: &WeightsInfo, hw: HwId) -> ArtifactKey {
        ArtifactKey::new(MODEL, hw, weights, LAYOUT_VERSION)
    }

    /// No W artifact: the rope cache depends only on the
    /// checkpoint's fixed rope configuration and is installed with the kernel groups.
    fn plan(weights: &WeightsInfo) -> anyhow::Result<Vec<ArtifactSpec>> {
        let arch = weights.architecture().unwrap_or("<none>");
        if arch != profile::ARCHITECTURE {
            anyhow::bail!("{}: architecture {arch}, hy4f expects {}", weights.path.display(), profile::ARCHITECTURE);
        }
        Ok(Vec::new())
    }

    fn build(spec: &ArtifactSpec, _weights: &WeightsInfo, _out_dir: &Path, _gpus: &GpuSet) -> anyhow::Result<ArtifactRecord> {
        anyhow::bail!("hy4f prepares no artifact named {} (this build plans none)", spec.name)
    }
}

/// The defaults of a launch whose `[scheduler]` table sets nothing: [`defaults`] with pooled
/// prefill as [`serve_launch::POOLED_PREFILL_BY_DEFAULT`] says, then Mega MoE as
/// [`serve_launch::MEGA_MOE_BY_DEFAULT`] says (the default chunk rows are within its rows).
#[cfg(test)]
fn default_launch() -> Defaults {
    let d = serve_launch::with_pooled_prefill(defaults().clone(), serve_launch::POOLED_PREFILL_BY_DEFAULT).unwrap();
    serve_launch::with_mega_moe(d, serve_launch::MEGA_MOE_BY_DEFAULT).unwrap()
}

/// `d` (a launch whose table names neither key) with pooled prefill and Mega MoE as their defaults
/// say: Mega MoE caps the chunk rows at its rows.
#[cfg(test)]
fn with_default_pooling(d: Defaults) -> Defaults {
    let mut d = serve_launch::with_pooled_prefill(d, serve_launch::POOLED_PREFILL_BY_DEFAULT).unwrap();
    if serve_launch::MEGA_MOE_BY_DEFAULT {
        d.chunk_rows = d.chunk_rows.min(serve_launch::MEGA_MOE_ROWS);
    }
    serve_launch::with_mega_moe(d, serve_launch::MEGA_MOE_BY_DEFAULT).unwrap()
}
/// A `[scheduler]` table with pooled prefill and Mega MoE off unless it names the keys: for the
/// tests of other keys' pools and lengths, which their cuts would move.
#[cfg(test)]
fn pooled_off(v: Value) -> inferground_backend::ConfigTable {
    let mut t = v.as_object().unwrap().clone();
    t.entry(POOLED_PREFILL_KEY).or_insert(Value::Bool(false));
    t.entry(MEGA_MOE_KEY).or_insert(Value::Bool(false));
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cache_tiers_table_shows_what_launch_builds() {
        let spec = |host: u64, disk: Option<&str>| inferground_backend::CacheSpec {
            host_bytes: host,
            disk_dir: disk.map(PathBuf::from),
            disk_bytes: 1 << 40,
        };
        let sched = |on: Option<bool>| {
            let mut t = inferground_backend::ConfigTable::new();
            if let Some(on) = on {
                t.insert("prefix_cache".into(), on.into());
            }
            t
        };
        // The default: the prefix cache off, so no host or disk tier whatever their options say.
        let t = cache_tiers_table(&sched(None), &spec(512 << 30, Some("/kv")));
        assert_eq!(t["prefix_cache"], false);
        assert_eq!(t["host_bytes_per_rank"], 0);
        assert_eq!(t["host_off_reason"], "the prefix cache is off (off by default; [scheduler] prefix_cache = true turns it on)");
        // The prefix cache on: the host tier split over the 8 ranks.
        let t = cache_tiers_table(&sched(Some(true)), &spec(512 << 30, Some("/kv")));
        assert_eq!(t["prefix_cache"], true);
        assert_eq!(t["host_bytes_per_rank"], (64u64 << 30));
        assert_eq!(t["host_off_reason"], Value::Null);
        assert_eq!(t["disk_dir"], "/kv");
        assert_eq!(t["disk_bytes"], (1u64 << 40));
        assert_eq!(t["disk_off_reason"], Value::Null);
        let t = cache_tiers_table(&sched(Some(false)), &spec(512 << 30, Some("/kv")));
        assert_eq!(t["host_bytes_per_rank"], 0);
        assert_eq!(t["host_off_reason"], "the prefix cache is off (off by default; [scheduler] prefix_cache = true turns it on)");
        assert_eq!(t["disk_dir"], Value::Null);
        assert_eq!(t["disk_off_reason"], "the disk tier needs the host tier");
        let t = cache_tiers_table(&sched(Some(true)), &spec(0, None));
        assert_eq!(t["host_off_reason"], "host tier size is 0 (off by default; --kv-host-cache-size <size>|auto turns it on)");
        assert_eq!(t["disk_bytes"], Value::Null);
        assert_eq!(t["disk_off_reason"], "no --kv-disk-cache-dir");
        // The same decision as launch.
        let tiers = cache_tiers(&spec(512 << 30, Some("/kv")), false).unwrap();
        assert!(!tiers.host && tiers.disk.is_none());
        assert!(cache_tiers(&spec(512 << 30, Some("kv")), true).is_err());
        assert_eq!(<Backend as ModelBackend>::host_memory_reserve(), Some(176 << 30));
    }

    /// The front end's reserved host-tier keys reach `launch` in the scheduler table; they are
    /// not hy4f options and change nothing.
    #[test]
    fn the_host_tier_origin_keys_pass_the_scheduler_table() {
        let mut t = inferground_backend::ConfigTable::new();
        t.insert(inferground_backend::HOST_TIER_SOURCE_KEY.into(), "auto".into());
        t.insert(inferground_backend::HOST_TIER_AVAILABLE_KEY.into(), (1u64 << 40).into());
        t.insert(inferground_backend::HOST_TIER_RESERVE_KEY.into(), (64u64 << 30).into());
        assert_eq!(defaults_with(&t).unwrap(), default_launch());
    }

    #[test]
    fn a_busy_flush_uses_the_seam_s_busy_prefix() {
        assert_eq!(serve_front::BUSY_PREFIX, inferground_backend::FLUSH_BUSY_PREFIX);
    }

    #[test]
    fn build_info_names_the_selected_model_and_hardware() {
        let info = Backend::build_info();
        assert_eq!((info.model.as_str(), info.hw.as_str(), info.cuda_arch.as_str()), ("hy4f", "b200x8", "sm_100a"));
        assert_eq!(info.kernel_stamp.len(), 16);
    }

    #[test]
    fn scheduler_overrides_apply_and_unknown_keys_are_refused() {
        let table = |v: Value| v.as_object().unwrap().clone();
        let d = defaults_with(&table(serde_json::json!({"chunk_rows": 1024, "mixed_steps": false, "prefill_delay": null}))).unwrap();
        assert_eq!((d.chunk_rows, d.mixed_steps, d.prefill_delay), (1024, false, None));
        assert_eq!(defaults_with(&table(serde_json::json!({}))).unwrap(), default_launch());
        assert!(defaults_with(&table(serde_json::json!({"chunk_row": 1}))).is_err());
        assert!(defaults_with(&table(serde_json::json!({"policy": "fifo"}))).is_err());
        assert!(defaults_with(&table(serde_json::json!({"mtp_drafts": 300}))).is_err());
        assert!(defaults_with(&table(serde_json::json!({STAGE_MANIFEST_KEY: 3}))).is_err());
        let off = defaults_with(&table(serde_json::json!({SPECULATIVE_DECODING_KEY: false}))).unwrap();
        assert_eq!((off.dfly, off.mtp_drafts, off.lookup_drafts, off.verify_graph), (false, 0, false, false));
        assert_eq!(defaults_with(&table(serde_json::json!({SPECULATIVE_DECODING_KEY: true}))).unwrap(), default_launch());
        let threads = inferground_backend::GRAMMAR_MASK_THREADS_KEY;
        assert_eq!(defaults_with(&table(serde_json::json!({threads: 8}))).unwrap(), default_launch());
        assert!(defaults_with(&table(serde_json::json!({threads: "8"}))).is_err());
        assert_eq!(static_profile().sched_defaults[threads], serde_json::json!(4));
        // The profile's own defaults table round-trips to the defaults.
        assert_eq!(defaults_with(&static_profile().sched_defaults).unwrap(), default_launch());
        // The prefix cache is off by default (the user's rule of 12-04) and `--config` with
        // prefix_cache = true turns it on; the profile shows the default as `serve
        // --print-config` prints it.
        assert!(!defaults().prefix_cache);
        assert_eq!(static_profile().sched_defaults["prefix_cache"], serde_json::json!(false));
        assert!(defaults_with(&table(serde_json::json!({"prefix_cache": true}))).unwrap().prefix_cache);
        assert!(defaults_with(&table(serde_json::json!({"prefix_cache": "no"}))).is_err());
        // share_qkv_gate_quant and static_sparse_decode are on by default (2026-12-07), ihc_hpc off;
        // `--config` turns each the other way.
        assert_eq!(static_profile().sched_defaults[SHARE_QKV_GATE_QUANT_KEY], serde_json::json!(true));
        assert!(!defaults_with(&table(serde_json::json!({"share_qkv_gate_quant": false}))).unwrap().share_qkv_gate_quant);
        assert!(defaults_with(&table(serde_json::json!({"share_qkv_gate_quant": 1}))).is_err());
        assert_eq!(static_profile().sched_defaults[STATIC_SPARSE_DECODE_KEY], serde_json::json!(true));
        assert!(!defaults_with(&table(serde_json::json!({"static_sparse_decode": false}))).unwrap().static_sparse_decode);
        assert!(defaults_with(&table(serde_json::json!({"static_sparse_decode": "yes"}))).is_err());
        assert_eq!(static_profile().sched_defaults[IHC_HPC_KEY], serde_json::json!(false));
        assert!(!defaults().ihc_hpc);
        assert!(defaults_with(&table(serde_json::json!({"ihc_hpc": true}))).unwrap().ihc_hpc);
        assert!(!defaults_with(&table(serde_json::json!({"ihc_hpc": false}))).unwrap().ihc_hpc);
        assert!(defaults_with(&table(serde_json::json!({"ihc_hpc": "on"}))).is_err());
    }

    #[test]
    fn the_scheduler_table_is_checked_against_the_prefill_row_bound() {
        let table = |v: Value| v.as_object().unwrap().clone();
        // Within the 8,192-row step budget every chunk_rows and request count hy4f takes fits: the
        // budget lowers a step's rows per GPU while several GPUs prefill.
        for chunk_rows in [32, 1024, 4096] {
            assert!(defaults_with(&table(serde_json::json!({"chunk_rows": chunk_rows}))).is_ok(), "{chunk_rows}");
        }
        assert!(defaults_with(&table(serde_json::json!({"active_per_rank": 1}))).is_ok());
        // A table the bound refuses names the key.
        let e = defaults_with(&table(serde_json::json!({"chunk_rows": 0}))).unwrap_err().to_string();
        assert!(e.starts_with("[scheduler] chunk_rows = 0 and active_per_rank = 32"), "{e}");
    }

    #[test]
    fn capabilities_follow_the_official_defaults() {
        let caps = Backend::default_capabilities(1 << 20);
        assert_eq!((caps.dp_ranks, caps.max_running_per_rank, caps.kv_page_tokens), (8, 32, 128));
        // DFly2 is on by default: its speculative decoding, K = 5.
        assert_eq!(caps.spec_decode, Some(inferground_backend::SpecDecode { kind: SPECULATIVE_DFLY.into(), depth: 5 }));
    }
}

#[cfg(test)]
mod prepare_tests {
    use super::*;

    #[test]
    fn the_interim_plan_is_empty_and_build_refuses() {
        let dir = std::env::temp_dir().join(format!("hy4f-serve-plan-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), br#"{"architectures":["HYV4FlashForConditionalGeneration"]}"#).unwrap();
        let weights = WeightsInfo::open(&dir).unwrap();
        assert!(Backend::plan(&weights).unwrap().is_empty());
        let spec = ArtifactSpec {
            name: "rope-cache".into(),
            class: inferground_backend::ArtifactClass::W,
            est_seconds: 0,
            est_bytes: 0,
            needs_gpu: false,
        };
        let err = Backend::build(&spec, &weights, &dir, &GpuSet::default()).unwrap_err();
        assert!(err.to_string().contains("rope-cache"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[cfg(test)]
mod constraint_tests {
    use super::*;
    use serve_front::{ConstraintRow, Constraints, MASK_WORDS};

    /// Accepts 1, 2, 3, .. in order and allows only the next one, over a 64-token vocabulary.
    struct Counting {
        next: u32,
    }
    impl inferground_backend::GrammarMatcher for Counting {
        fn fill_mask(&mut self, bitmap: &mut [u32]) {
            bitmap.iter_mut().for_each(|w| *w = 0);
            bitmap[(self.next / 32) as usize] |= 1 << (self.next % 32);
        }
        fn accept(&mut self, tokens: &[u32]) -> bool {
            for &t in tokens {
                if t != self.next {
                    return false;
                }
                self.next += 1;
            }
            true
        }
        fn valid_prefix(&mut self, draft: &[u32]) -> usize {
            draft.iter().enumerate().take_while(|&(i, &t)| t == self.next + i as u32).count()
        }
        fn rollback(&mut self, n: usize) {
            self.next -= n as u32;
        }
        fn is_terminated(&self) -> bool {
            false
        }
        fn vocab_words(&self) -> usize {
            2
        }
    }
    fn allowed(row: &[u32]) -> Vec<u32> {
        (0..(MASK_WORDS * 32) as u32).filter(|&t| row[(t / 32) as usize] >> (t % 32) & 1 == 1).collect()
    }

    #[test]
    fn pooled_matchers_walk_drafts_roll_back_and_widen_to_the_model_vocabulary() {
        let mut c = PoolConstraints::new(2);
        c.admit(7, Box::new(GrammarHandle::new(Counting { next: 1 }))).unwrap();
        c.admit(8, Box::new(GrammarHandle::new(Counting { next: 40 }))).unwrap();
        assert!(c.admit(7, Box::new(GrammarHandle::new(Counting { next: 1 }))).is_err());
        assert!(c.admit(9, Box::new(5u32)).is_err());
        // First positions.
        let mut first = vec![0u32; 2 * MASK_WORDS];
        let rows = [ConstraintRow { key: 7, accept: &[], draft: &[] }, ConstraintRow { key: 8, accept: &[], draft: &[] }];
        assert_eq!(c.step(&rows, &mut first).unwrap(), vec![true, true]);
        assert_eq!(allowed(&first[..MASK_WORDS]), vec![1]);
        assert_eq!(allowed(&first[MASK_WORDS..]), vec![40]);
        // Key 7 emitted 1, 2 and verifies drafts 3, 9, 4: masks after 2 and after 3; the row
        // after the illegal 9 stays all-allow over the tokenizer's 64 tokens, zero above.
        let mut bitmap = vec![0u32; 5 * MASK_WORDS];
        let rows = [
            ConstraintRow { key: 7, accept: &[1, 2], draft: &[3, 9, 4] },
            ConstraintRow { key: 8, accept: &[41], draft: &[] },
        ];
        assert_eq!(c.step(&rows, &mut bitmap).unwrap(), vec![true, false]);
        let row = |i: usize| allowed(&bitmap[i * MASK_WORDS..(i + 1) * MASK_WORDS]);
        assert_eq!((row(0), row(1)), (vec![3], vec![4]));
        assert_eq!(row(2), (0..64).collect::<Vec<_>>());
        // The drafts were rolled back: the matcher continues after 2.
        let mut again = vec![0u32; MASK_WORDS];
        assert_eq!(c.step(&[ConstraintRow { key: 7, accept: &[3], draft: &[] }], &mut again).unwrap(), vec![true]);
        assert_eq!(allowed(&again), vec![4]);
        c.release(7);
        assert!(c.step(&[ConstraintRow { key: 7, accept: &[], draft: &[] }], &mut again).is_err());
    }

    #[test]
    fn prefer_hy4_structural_tokens_clears_bpe_prefixes_only_at_tag_boundaries() {
        let make_row = |ids: &[u32]| {
            let mut row = vec![0u32; MASK_WORDS];
            for &id in ids {
                row[(id / 32) as usize] |= 1u32 << (id % 32);
            }
            row
        };
        // Mandatory single structural tag boundary (`<tool_calls:opensource>`): drops `<` and `<t`.
        let mut r = make_row(&[27, 93_936, 120_035]);
        prefer_hy4_structural_tokens(&mut r);
        assert_eq!(allowed(&r), vec![120_035]);

        // Multi-way structural boundary (optional `<arg_key:opensource>` or `</tool_call:opensource>`):
        // preserves both native tags and drops `<`, `</`, `<a`.
        let mut r = make_row(&[27, 358, 24_011, 120_034, 120_040]);
        prefer_hy4_structural_tokens(&mut r);
        assert_eq!(allowed(&r), vec![120_034, 120_040]);

        // Free-text value position (e.g. `value_closed` allows ordinary tokens alongside `</arg_value:opensource>`):
        // must stay untouched.
        let mut r = make_row(&[27, 358, 35_587, 120_043]);
        prefer_hy4_structural_tokens(&mut r);
        assert_eq!(allowed(&r), vec![27, 358, 35_587, 120_043]);

        // Non-structural positions (prefix-only or EOS-only): must stay untouched.
        let mut r = make_row(&[27, 93_936]);
        prefer_hy4_structural_tokens(&mut r);
        assert_eq!(allowed(&r), vec![27, 93_936]);

        let mut r = make_row(&[120_025]);
        prefer_hy4_structural_tokens(&mut r);
        assert_eq!(allowed(&r), vec![120_025]);
    }

    /// Walks requests of all eight ranks through the per-rank pools and, step for step, through one
    /// pool for all of them that also makes the first masks: every bit of every mask and every
    /// answer is the same. Each request goes on with tokens its mask allows; its drafts are such
    /// tokens or any others, so that chains break at every place. Returns the masks compared.
    fn same_masks_as_one_pool(compiler: &inferground_grammar::GrammarCompiler, specs: &[inferground_grammar::GrammarSpec], steps: usize) -> usize {
        use serve_front::ConstraintSource;
        struct Walk {
            key: u64,
            rank: usize,
            accept: Vec<u32>,
            draft: Vec<u32>,
            random: u64,
            done: bool,
        }
        impl Walk {
            fn random(&mut self, below: usize) -> usize {
                self.random = self.random.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (self.random >> 33) as usize % below
            }
        }
        let vocab = compiler.vocab_size();
        let pick = |w: &mut Walk, row: &[u32]| -> Option<u32> {
            let allowed: Vec<u32> = (0..vocab as u32).filter(|&t| row[(t / 32) as usize] >> (t % 32) & 1 == 1).collect();
            let go_on: Vec<u32> = allowed.into_iter().filter(|t| !compiler.eos_tokens().contains(t)).collect();
            (!go_on.is_empty()).then(|| go_on[w.random(go_on.len())])
        };
        let matcher = |spec| GrammarHandle::new(compiler.compile(spec).unwrap());
        let source = PoolSource::new(4);
        let mut ranks: Vec<_> = (0..usize::from(RANKS)).map(|_| source.rank()).collect();
        let mut one = PoolConstraints::new(8);
        let mut walks = Vec::new();
        let mut compared = 0;
        for n in 0..specs.len() * 2 * usize::from(RANKS) {
            let (key, spec) = (n as u64, &specs[n % specs.len()]);
            let mut w = Walk { key, rank: n / 2 % usize::from(RANKS), accept: vec![], draft: vec![], random: key + 1, done: false };
            let (mut new, mut old) = (vec![7u32; MASK_WORDS], vec![0u32; MASK_WORDS]);
            let mut boxed: Box<dyn std::any::Any + Send> = Box::new(matcher(spec));
            source.first_mask(&mut *boxed, &mut new).unwrap();
            ranks[w.rank].admit(key, boxed).unwrap();
            one.admit(key, Box::new(matcher(spec))).unwrap();
            assert_eq!(one.step(&[ConstraintRow { key, accept: &[], draft: &[] }], &mut old).unwrap(), vec![true]);
            assert!(new == old, "first mask of request {key}");
            compared += 1;
            match pick(&mut w, &new) {
                Some(t) => w.accept = vec![t],
                None => w.done = true,
            }
            walks.push(w);
        }
        for step in 0..steps {
            for w in walks.iter_mut().filter(|w| !w.done) {
                w.draft = (0..w.random(4)).map(|_| w.random(vocab) as u32).collect();
            }
            // What the drafts would be: the first one from the mask after `accept`.
            let run = |c: &mut dyn Constraints, of: &[&Walk]| {
                let rows: Vec<ConstraintRow<'_>> = of.iter().map(|w| ConstraintRow { key: w.key, accept: &w.accept, draft: &w.draft }).collect();
                let total: usize = of.iter().map(|w| 1 + w.draft.len()).sum();
                let mut bitmap = vec![0u32; total * MASK_WORDS];
                let ok = c.step(&rows, &mut bitmap).unwrap();
                (ok, bitmap)
            };
            let of_rank = |r: usize| -> Vec<&Walk> { walks.iter().filter(|w| !w.done && w.rank == r).collect() };
            // The ranks at the same time, as the front end's event threads call them.
            let new: Vec<(Vec<bool>, Vec<u32>)> = std::thread::scope(|s| {
                let threads: Vec<_> =
                    ranks.iter_mut().enumerate().map(|(r, c)| (of_rank(r), c)).map(|(of, c)| s.spawn(move || run(&mut **c, &of))).collect();
                threads.into_iter().map(|t| t.join().unwrap()).collect()
            });
            let mut next = Vec::new();
            for (r, (ok, bitmap)) in new.iter().enumerate() {
                let of = of_rank(r);
                if of.is_empty() {
                    continue;
                }
                let (ok_one, bitmap_one) = run(&mut one, &of);
                assert_eq!(ok, &ok_one, "rank {r}, step {step}");
                assert!(bitmap == &bitmap_one, "rank {r}, step {step}: the masks differ");
                let mut at = 0;
                for (w, &ok) in of.iter().zip(ok) {
                    assert!(ok, "request {} step {step}: an allowed token was refused", w.key);
                    next.push((w.key, bitmap[at * MASK_WORDS..(at + 1) * MASK_WORDS].to_vec()));
                    at += 1 + w.draft.len();
                    compared += 1 + w.draft.len();
                }
            }
            for (key, row) in next {
                let w = &mut walks[key as usize];
                match pick(w, &row) {
                    Some(t) => w.accept = vec![t],
                    None => w.done = true,
                }
            }
        }
        compared
    }

    #[test]
    fn per_rank_pools_give_the_masks_of_one_pool_bit_for_bit() {
        use inferground_grammar::{GrammarCompiler, GrammarSpec, VocabTokenEnv};
        let mut vocab: Vec<Vec<u8>> = (0u8..=127).map(|b| vec![b]).collect();
        vocab.extend(["{\"", "\": ", "\", \"", "true", "name", "age", "12", "ab", "abc", "  "].iter().map(|t| t.as_bytes().to_vec()));
        let eos = vocab.len() as u32;
        vocab.push(b"\0eos".to_vec());
        let compiler = GrammarCompiler::from_tok_env(VocabTokenEnv::from_vocab(vocab, eos).unwrap(), vec![eos]).unwrap();
        let schema = serde_json::json!({"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"]});
        let specs = [
            GrammarSpec::JsonSchema(schema.to_string()),
            GrammarSpec::JsonObject,
            GrammarSpec::Regex("(ab|c[0-9]{2})+x".into()),
        ];
        assert!(same_masks_as_one_pool(&compiler, &specs, 40) > 1000);
    }

    /// The same over the model's tokenizer and the grammars of requests with tools
    /// (`IG_PARITY_HY4F_DIR`: the checkpoint directory).
    #[test]
    #[ignore = "needs IG_PARITY_HY4F_DIR"]
    fn per_rank_pools_give_the_masks_of_one_pool_on_the_model_tokenizer() {
        use inferground_grammar::hy4_tool_grammar::{hy4_tool_lark, Hy4Choice, Hy4Tool};
        use inferground_grammar::{GrammarCompiler, GrammarSpec};
        let dir = PathBuf::from(std::env::var_os("IG_PARITY_HY4F_DIR").expect("IG_PARITY_HY4F_DIR"));
        let tokenizer = std::fs::read_to_string(dir.join("tokenizer.json")).unwrap();
        let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("generation_config.json")).unwrap()).unwrap();
        let eos = [u32::try_from(config["eos_token_id"].as_u64().unwrap()).unwrap()];
        let compiler = GrammarCompiler::from_tokenizer_json(&tokenizer, Some(MASK_WORDS * 32), &eos).unwrap();
        let schema = serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"]});
        let tools = [Hy4Tool { name: "get_current_weather".into(), parameters: schema.clone() }];
        let tag = |choice: Hy4Choice| {
            GrammarSpec::Lark(hy4_tool_lark(":opensource", &tools, &choice, true, |m| compiler.special_token(m).is_some()).unwrap())
        };
        let specs = [
            tag(Hy4Choice::Required),
            tag(Hy4Choice::Named("get_current_weather".into())),
            tag(Hy4Choice::Auto),
            GrammarSpec::JsonSchema(schema.to_string()),
        ];
        println!("masks compared: {}", same_masks_as_one_pool(&compiler, &specs, 40));
    }

    /// A grammar that starts at a tool tag: the first mask has the tag's own token alone, as every
    /// mask of a pool does.
    #[test]
    fn the_first_mask_prefers_the_structural_token_as_the_pool_does() {
        use serve_front::ConstraintSource;
        struct TagStart;
        impl inferground_backend::GrammarMatcher for TagStart {
            fn fill_mask(&mut self, row: &mut [u32]) {
                row.fill(0);
                for id in [27usize, 93_936, 120_035] {
                    row[id / 32] |= 1 << (id % 32);
                }
            }
            fn accept(&mut self, _: &[u32]) -> bool {
                true
            }
            fn valid_prefix(&mut self, _: &[u32]) -> usize {
                0
            }
            fn rollback(&mut self, _: usize) {}
            fn is_terminated(&self) -> bool {
                false
            }
            fn vocab_words(&self) -> usize {
                MASK_WORDS
            }
        }
        let source = PoolSource::new(1);
        let mut matcher: Box<dyn std::any::Any + Send> = Box::new(GrammarHandle::new(TagStart));
        let mut first = vec![u32::MAX; MASK_WORDS];
        source.first_mask(&mut *matcher, &mut first).unwrap();
        assert_eq!(allowed(&first), vec![120_035]);
        let mut rank = source.rank();
        rank.admit(1, matcher).unwrap();
        let mut pooled = vec![0u32; MASK_WORDS];
        assert_eq!(rank.step(&[ConstraintRow { key: 1, accept: &[], draft: &[] }], &mut pooled).unwrap(), vec![true]);
        assert_eq!(pooled, first);
    }

    /// The first mask of a request comes from its matcher before a pool has it, the same as the
    /// pool's; what is no matcher of this service, or panics, is refused there.
    #[test]
    fn first_masks_come_from_the_matcher_before_a_pool_has_it() {
        use serve_front::ConstraintSource;
        struct Panics;
        impl inferground_backend::GrammarMatcher for Panics {
            fn fill_mask(&mut self, _: &mut [u32]) {
                panic!("no mask")
            }
            fn accept(&mut self, _: &[u32]) -> bool {
                true
            }
            fn valid_prefix(&mut self, _: &[u32]) -> usize {
                0
            }
            fn rollback(&mut self, _: usize) {}
            fn is_terminated(&self) -> bool {
                false
            }
            fn vocab_words(&self) -> usize {
                2
            }
        }
        struct Wider;
        impl inferground_backend::GrammarMatcher for Wider {
            fn fill_mask(&mut self, _: &mut [u32]) {}
            fn accept(&mut self, _: &[u32]) -> bool {
                true
            }
            fn valid_prefix(&mut self, _: &[u32]) -> usize {
                0
            }
            fn rollback(&mut self, _: usize) {}
            fn is_terminated(&self) -> bool {
                false
            }
            fn vocab_words(&self) -> usize {
                3
            }
        }
        let source = PoolSource::new(2);
        let mut early = vec![u32::MAX; MASK_WORDS];
        let mut matcher: Box<dyn std::any::Any + Send> = Box::new(GrammarHandle::new(Counting { next: 40 }));
        source.first_mask(&mut *matcher, &mut early).unwrap();
        assert_eq!(allowed(&early), vec![40]);
        // The matcher did not move: a rank's pool goes on from the first position.
        let (mut a, mut b) = (source.rank(), source.rank());
        a.admit(1, matcher).unwrap();
        let mut pooled = vec![0u32; MASK_WORDS];
        assert_eq!(a.step(&[ConstraintRow { key: 1, accept: &[], draft: &[] }], &mut pooled).unwrap(), vec![true]);
        assert_eq!(pooled, early);
        // Each rank has its own matchers.
        assert!(b.step(&[ConstraintRow { key: 1, accept: &[], draft: &[] }], &mut pooled).is_err());
        let refused = |m: Box<dyn std::any::Any + Send>| {
            let mut m = m;
            source.first_mask(&mut *m, &mut vec![0u32; MASK_WORDS]).unwrap_err()
        };
        assert_eq!(refused(Box::new(5u32)), "not a grammar handle");
        assert_eq!(refused(Box::new(GrammarHandle::new(Panics))), "grammar start refused: the matcher panicked");
        assert_eq!(refused(Box::new(GrammarHandle::new(Wider))), "grammar vocabulary of 3 words differs from the service's");
    }
}

/// The P6 test fixtures (`tests/vision_fixtures.rs`, shared with the integration tests).
#[cfg(test)]
#[path = "../tests/vision_fixtures.rs"]
mod vision_fixtures;

/// P1's tests of the Hy4f parts: the checkpoint profile, the architecture check and the
/// scheduler keys of this line.
#[cfg(test)]
mod hy4f_tests {
    use super::*;

    fn fixture() -> WeightsInfo {
        WeightsInfo::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/profile-min")).unwrap()
    }

    fn table(v: Value) -> inferground_backend::ConfigTable {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn a_pool_below_the_default_needs_the_served_length_lowered_with_it() {
        let served = context_limit(&B200X8);
        assert!(check_served_length(served, &B200X8).is_ok());
        // DFly2 on (K = 5): a pool of 786,432 holds requests of up to 786,422 tokens.
        let tier = Defaults { resident_tokens: 786_432, ..B200X8.clone() };
        let refused = check_served_length(served, &tier).unwrap_err().to_string();
        assert!(refused.contains("resident_tokens = 786432") && refused.contains("--max-model-len 786422"), "{refused}");
        assert!(check_served_length(786_422, &tier).is_ok());
        assert!(check_served_length(786_423, &tier).is_err());
        assert!(check_served_length(4096, &tier).is_ok());
        // Off: the whole pool.
        let off = serve_launch::with_dfly(tier, false, None, None).unwrap();
        assert!(check_served_length(786_432, &off).is_ok());
        assert!(check_served_length(786_433, &off).is_err());
    }

    #[test]
    fn the_profile_reads_the_fixture() {
        let p = Backend::profile(&fixture()).unwrap();
        assert_eq!(p.served_name, "hy4f");
        assert_eq!(p.eos_token_ids, vec![120_025]);
        // `/v1/models`' max_model_len: the model's context capped by the default KV pool, DFly2's
        // (DFly2 is on by default).
        assert_eq!(p.max_model_len, context_limit(&B200X8));
        // Model context (1M) less the 2K = 10 positions a request reserves past its length.
        assert_eq!(p.max_model_len, 1_048_566, "DFly2's served context at 17,920 step rows, K = 5");
        assert!(p.max_model_len <= 1 << 20);
        assert_eq!(p.tool_parser.as_deref(), Some("hunyuan"));
        assert_eq!(p.reasoning_parser.as_deref(), Some("hunyuan"));
        assert_eq!(p.vision, Some(hy4f_image::vision_spec()));
        assert_eq!(p.sched_defaults, static_profile().sched_defaults);
        assert_eq!(p.default_sampling.temperature, Some(0.9));
    }

    #[test]
    fn the_hy4f_scheduler_keys_are_checked() {
        let defaults = static_profile().sched_defaults;
        assert_eq!(defaults[KV_CACHE_DTYPE_KEY], Value::from(KV_CACHE_DTYPE));
        assert_eq!(Backend::validate_config(&defaults), Ok(()));
        for bad in [
            serde_json::json!({KV_CACHE_DTYPE_KEY: "int4"}),
            serde_json::json!({BATCH_INVARIANT_KEY: "true"}),
            serde_json::json!({BATCH_INVARIANT_KEY: 1}),
            serde_json::json!({"chunk_row": 1}),
        ] {
            assert!(Backend::validate_config(&table(bad.clone())).is_err(), "{bad}");
        }
    }

    #[test]
    fn batch_invariant_is_on_by_default_and_reaches_the_defaults() {
        assert_eq!(static_profile().sched_defaults[BATCH_INVARIANT_KEY], Value::from(true));
        assert!(defaults().batch_invariant);
        assert!(!defaults_with(&table(serde_json::json!({BATCH_INVARIANT_KEY: false}))).unwrap().batch_invariant);
    }

    #[test]
    fn a_different_architecture_is_refused() {
        let dir = std::env::temp_dir().join(format!("hy4f-serve-arch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), br#"{"architectures":["OtherModelForCausalLM"]}"#).unwrap();
        std::fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        let weights = WeightsInfo::open(&dir).unwrap();
        assert!(Backend::plan(&weights).unwrap_err().to_string().contains(profile::ARCHITECTURE));
        assert!(Backend::profile(&weights).unwrap_err().to_string().contains(profile::ARCHITECTURE));
        std::fs::remove_dir_all(&dir).unwrap();
        let key = Backend::artifact_key(&fixture(), HwId(HW));
        assert!(key.lock_name().starts_with("hy4f-b200x8-"), "{}", key.lock_name());
    }
}

/// The Hy4f wiring: the launch against what `ig-hy4f-serve` builds, the switches that reach every
/// rank, the refused speculative-decoding options and the checkpoint's EOS ids.
#[cfg(test)]
mod wiring_tests {
    use super::*;
    use inferground_backend::CacheSpec;
    use serde_json::json;

    fn fixture_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/profile-min")
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("hy4f-serve-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A measured stage manifest (the `derive_inferground_stage.py` form) for `checkpoint`.
    fn stage_manifest(checkpoint: &Path) -> Value {
        let b = |n: &str| json!({"directory": format!("/x/{n}"), "manifest_sha256": "ab".repeat(32)});
        json!({
            "checkpoint": checkpoint,
            "artifacts": {"nn": {"dense": b("dense"), "norm": b("norm"), "head": b("head"),
                "router": b("router"), "moe": b("moe"), "prefill": b("prefill"), "stage_a": b("stage-a")},
                "leaves": "/x/leaves", "fp8": "/x/fp8", "sdk": "/x/sdk", "rope": "/x/rope",
                "projection": "/x/projection", "ihc": "/x/ihc"},
            "deepgemm": {"path": "/x/dg"}, "deepep": {"path": "/x/ep"},
            "preloads": [{"path": "/x/guard/no-compile.so"}, {"path": "/lib/libcuda.so.1"}],
            "library_directories": ["/l/a", "/l/b"],
            "nccl_library": "/l/a/libnccl.so.2",
        })
    }

    /// Writes `stage_manifest(checkpoint)` into `dir` and returns its path.
    fn write_manifest(dir: &Path, checkpoint: &Path) -> PathBuf {
        let path = dir.join("stage.json");
        std::fs::write(&path, serde_json::to_vec(&stage_manifest(checkpoint)).unwrap()).unwrap();
        path
    }

    /// What the binary hands `launch` for the checkpoint `weights`: the profile's scheduler
    /// defaults, the reserved key it always sets, then `sched`.
    fn launch_spec(weights: &Path, sched: Value) -> LaunchSpec {
        let weights = WeightsInfo::open(weights).unwrap();
        let profile = Backend::profile(&weights).unwrap();
        let mut table = profile.sched_defaults.clone();
        table.insert(inferground_backend::GRAMMAR_MASK_THREADS_KEY.into(), 8.into());
        table.extend(sched.as_object().unwrap().clone());
        let (max_queued_requests, max_model_len) = (profile.default_max_queued_requests, profile.max_model_len);
        LaunchSpec {
            weights,
            profile,
            artifacts_dir: PathBuf::new(),
            sched: table,
            max_model_len,
            max_queued_requests,
            cache: CacheSpec::default(),
            worker_exe: PathBuf::from("/opt/inferground/inferground"),
        }
    }

    /// A set `hy4f.stage_manifest` is warned about in one line; the default (empty, as the static
    /// profile has it, or absent) is not. The warning changes nothing else: the plan of a stage
    /// manifest launch is checked in `a_stage_manifest_launch_is_what_ds_hy4_serve_builds`.
    #[test]
    fn a_set_stage_manifest_is_warned_about_and_the_default_is_not() {
        let table = |v: Value| v.as_object().unwrap().clone();
        assert_eq!(
            stage_manifest_warning(&table(json!({STAGE_MANIFEST_KEY: "/w/stage/manifest.json"}))).as_deref(),
            Some("hy4f: warning: hy4f.stage_manifest is an internal development option, not supported")
        );
        assert!(STAGE_MANIFEST_WARNING.starts_with(STAGE_MANIFEST_KEY));
        assert_eq!(stage_manifest_warning(&table(json!({STAGE_MANIFEST_KEY: ""}))), None);
        assert_eq!(stage_manifest_warning(&table(json!({}))), None);
        assert_eq!(stage_manifest_warning(&static_profile().sched_defaults), None);
        let warning = stage_manifest_warning(&table(json!({STAGE_MANIFEST_KEY: "m.json"}))).unwrap();
        assert_eq!(warning.lines().count(), 1, "{warning}");
    }

    /// The default launch, image input on: a checkpoint with the image path and a stage manifest
    /// that names a vit kernel group (both stand-ins, `tests/vision_fixtures.rs`).
    #[test]
    fn a_stage_manifest_launch_is_what_ig_hy4f_serve_builds() {
        let dir = scratch("plan");
        let checkpoint = vision_fixtures::vision_checkpoint(&dir.join("checkpoint"));
        let vit = vision_fixtures::vit_group(&dir.join("vit"));
        let manifest = vision_fixtures::stage_manifest(&checkpoint, Some(&vit));
        let path = dir.join("stage.json");
        std::fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        // ig-hy4f-serve has no pooled prefill: the comparison turns it off.
        let spec = launch_spec(&checkpoint, json!({STAGE_MANIFEST_KEY: path, POOLED_PREFILL_KEY: false, MEGA_MOE_KEY: false}));
        let (session, run, sync) = ("0".repeat(32), dir.join("run"), PathBuf::from("/dev/shm/hy4f-serve-test"));
        let inherited: Vec<(String, String)> =
            [("PATH", "/bin"), ("HY4F_DEBUG_FIRST_CHUNK", "1024"), ("SECRET", "x")].map(|(k, v)| (k.into(), v.into())).into();
        let plan = plan_launch(&spec, &session, &run, &sync, &inherited).unwrap();

        // `ig-hy4f-serve --stage-manifest <path> --run-dir <run>` (bin/ig_hy4_serve.rs,
        // launch_from_defaults), step by step: the manifest's layout, its checkpoint's EOS ids,
        // B200X8 with the prefix cache at its default, the binary re-executed as `worker`.
        let layout = Layout::from_stage_manifest(&manifest).unwrap();
        let eos = serve_launch::eos_token_ids(&layout.checkpoint).unwrap();
        let mut reference = serve_launch::prepare_launch(
            &layout, &B200X8, &spec.worker_exe, &["worker"], &run, &sync, &session, serve_launch::SOURCE_COMMIT,
            &inherited,
        );
        reference.spec.eos_token_ids = Some(eos);

        assert_eq!(plan.defaults, B200X8);
        assert_eq!(plan.layout, layout);
        // Every rank's configuration file, path and bytes.
        assert_eq!(plan.prepared.configs, reference.configs);
        let (got, want) = (&plan.prepared.spec, &reference.spec);
        assert_eq!(got.workers.len(), 8);
        for (g, w) in got.workers.iter().zip(&want.workers) {
            assert_eq!((&g.env, &g.cwd), (&w.env, &w.cwd));
            // The one intended difference: ig-hy4f-serve runs `<exe> worker --config C --out O`,
            // the seam re-executes the binary as `inferground worker --rank ..` (spawn_worker) and
            // takes only the prepared environment and directory, so no subcommand is prepared.
            let mut command = w.command.clone();
            command.remove(1);
            assert_eq!(g.command, command);
        }
        assert_eq!((&got.sync, &got.control, got.port), (&want.sync, &want.control, want.port));
        assert_eq!((got.active_per_rank, got.resident_tokens, got.queue_capacity), (want.active_per_rank, want.resident_tokens, want.queue_capacity));
        assert_eq!((got.request_timeout, got.ready_timeout, got.hold_submissions), (want.request_timeout, want.ready_timeout, want.hold_submissions));
        assert_eq!((&got.nccl_library, &got.eos_token_ids), (&want.nccl_library, &want.eos_token_ids));
        assert_eq!(got.eos_token_ids, Some(vec![120_025]));
        // A table without the batch_invariant key (written before the switch) launches the same
        // ranks: the default is the launch defaults' (on), and capacity_worker's
        // `the_served_batch_invariant_default_reaches_the_runtime_options` drives these very
        // configurations (`worker_config` of B200X8) to the runtime's `Options`.
        let mut without = spec.clone();
        assert!(without.sched.remove(BATCH_INVARIANT_KEY).is_some());
        let plan_without = plan_launch(&without, &session, &run, &sync, &inherited).unwrap();
        assert_eq!(plan_without.prepared.configs, reference.configs);
        // What every rank runs: the stage-a bundle, batch-invariant logits, no prefix cache (off by
        // default: no key), no MTP, and the vision tower from the manifest's vit group.
        for (_, bytes) in &plan.prepared.configs {
            let config: Value = serde_json::from_slice(bytes).unwrap();
            assert_eq!(config["artifacts"]["nn"]["stage_a"], manifest["artifacts"]["nn"]["stage_a"]);
            assert_eq!(config["service"]["batch_invariant"], json!(true));
            assert!(config["service"].get("prefix_cache").is_none());
            assert_eq!((config["mtp"].clone(), config["verify_graph"].clone()), (json!(false), json!(false)));
            assert!(config["service"].get("lookup_drafts").is_none());
            assert_eq!((config["service"]["vision"].clone(), config["service"]["vision_kernels"].clone()), (json!(true), json!(vit)));
        }
        assert!(plan.capabilities.vision);
        // Admission at the served length, which the default pool holds.
        assert!(spec.max_model_len <= context_limit(&B200X8));
        assert_eq!(plan.capabilities, Backend::default_capabilities(spec.max_model_len));
        // A configured round tier below the default pool: refused at the length the CLI serves
        // without --max-model-len (the profile's, the default pool's context_limit), and nothing is
        // written; started once --max-model-len is lowered with it.
        let mut tier = spec.clone();
        tier.sched.insert("resident_tokens".into(), json!(786_432));
        tier.max_model_len = context_limit(&B200X8);
        let tier_run = dir.join("run-tier");
        let refused = plan_launch(&tier, &session, &tier_run, &sync, &inherited).err().unwrap().to_string();
        assert!(refused.contains("resident_tokens = 786432") && refused.contains("--max-model-len 786422"), "{refused}");
        assert!(!tier_run.exists());
        // DFly2 on (the default, K = 5): the pool less the 2K = 10 reserved positions.
        tier.max_model_len = 786_422;
        let plan_tier = plan_launch(&tier, &session, &run, &sync, &inherited).unwrap();
        assert_eq!(plan_tier.capabilities.max_model_len, 786_422);
        assert_eq!(plan_tier.prepared.spec.resident_tokens, 786_432);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_scheduler_switches_reach_every_rank() {
        let dir = scratch("switches");
        let path = write_manifest(&dir, &fixture_dir());
        // Image input off as well: the text-only checkpoint view and a stage without a vit group
        // start, as nothing of the vision tower is required.
        let spec = launch_spec(
            &fixture_dir(),
            json!({STAGE_MANIFEST_KEY: path, BATCH_INVARIANT_KEY: false, "prefix_cache": false, VISION_KEY: false}),
        );
        let plan = plan_launch(&spec, &"0".repeat(32), &dir.join("run"), Path::new("/dev/shm/x"), &[]).unwrap();
        assert!(!plan.defaults.batch_invariant && !plan.defaults.prefix_cache && !plan.defaults.vision);
        for (_, bytes) in &plan.prepared.configs {
            let config: Value = serde_json::from_slice(bytes).unwrap();
            // Written explicitly off; the prefix cache off writes no key (ig-hy4f-serve --prefix-cache off).
            assert_eq!(config["service"]["batch_invariant"], json!(false));
            assert!(config["service"].get("prefix_cache").is_none());
            assert_eq!(config["service"]["vision"], json!(false));
            assert!(config["service"].get("vision_kernels").is_none());
        }
        assert!(!plan.capabilities.vision);
        assert_eq!(plan.prepared.spec.queue_capacity, spec.max_queued_requests as usize);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn speculative_decoding_options_are_refused_by_name() {
        let table = |v: Value| v.as_object().unwrap().clone();
        for (key, on) in [("mtp_drafts", json!(3)), ("verify_graph", json!(true)), ("lookup_drafts", json!(true))] {
            let e = Backend::validate_config(&table(json!({key: on}))).unwrap_err();
            assert!(e.starts_with(key) && e.contains(NO_SPECULATIVE_DECODING), "{e}");
        }
        // Off is what they are: saying so is accepted; with --disable-speculative-decoding DFly2 is
        // off as well.
        let off = json!({"mtp_drafts": 0, "verify_graph": false, "lookup_drafts": false});
        assert_eq!(defaults_with(&table(off.clone())).unwrap(), default_launch());
        let mut disabled = off.clone();
        disabled[SPECULATIVE_DECODING_KEY] = json!(false);
        assert_eq!(defaults_with(&table(disabled)).unwrap(), with_default_pooling(serve_launch::with_dfly(B200X8.clone(), false, None, None).unwrap()));
        assert_eq!(SPECULATIVE_DECODING_KEY, inferground_backend::SPECULATIVE_DECODING_KEY);
        for key in SPECULATIVE_KEYS {
            assert!(static_profile().sched_defaults.contains_key(key), "{key} is shown, as off");
        }
        assert_eq!(static_profile().sched_defaults["mtp_drafts"], json!(0));
        assert_eq!((B200X8.verify_graph, B200X8.lookup_drafts), (false, false));
        // The default's speculative decoding is DFly2's (K = 5), never MTP.
        assert_eq!(
            Backend::default_capabilities(1 << 20).spec_decode,
            Some(inferground_backend::SpecDecode { kind: SPECULATIVE_DFLY.into(), depth: 5 })
        );
        // A launch with one of them on starts nothing.
        let spec = launch_spec(&fixture_dir(), json!({"mtp_drafts": 3}));
        let e = Backend::launch(spec).err().unwrap().to_string();
        assert!(e.contains(NO_SPECULATIVE_DECODING), "{e}");
    }

    /// `[scheduler] speculative` is "dfly" by default (shown in the profile): DFly2 on, K = 5 drafts,
    /// no MTP, the DFly2 pool unless `resident_tokens` names one (in any key order). "off" and
    /// `--disable-speculative-decoding` (which wins over "dfly") serve without drafts on the full
    /// pool; any other value is refused. `speculative_drafts` sets K (1 to 5), the same pool for
    /// every K, and only with DFly2 on (the default value means nothing off; any other is refused).
    #[test]
    fn the_speculative_key_turns_dfly_on_with_its_pool() {
        // The pools before pooled prefill's cut: the cut is the pooled prefill test's.
        let table = pooled_off;
        assert_eq!(static_profile().sched_defaults[SPECULATIVE_KEY], json!(SPECULATIVE_DFLY));
        assert_eq!(static_profile().sched_defaults[SPECULATIVE_DRAFTS_KEY], json!(5));
        let on = defaults_with(&table(json!({SPECULATIVE_KEY: "dfly"}))).unwrap();
        assert_eq!(with_default_pooling(on.clone()), default_launch(), "DFly2 is the default");
        assert!(on.dfly && !on.verify_graph && !on.lookup_drafts);
        assert_eq!((on.mtp_drafts, on.resident_tokens), (5, serve_launch::B200X8_DFLY_RESIDENT_TOKENS));
        assert_eq!(on.resident_tokens, serve_launch::MAX_RESIDENT_TOKENS);
        assert_eq!(on, serve_launch::with_dfly(B200X8.clone(), true, None, None).unwrap());
        let off = defaults_with(&table(json!({SPECULATIVE_KEY: "off"}))).unwrap();
        assert_eq!((off.dfly, off.mtp_drafts, off.resident_tokens), (false, 0, serve_launch::B200X8_RESIDENT_TOKENS));
        assert_eq!(off, serve_launch::with_dfly(B200X8.clone(), false, None, None).unwrap());
        for order in [json!({"resident_tokens": 786_432, SPECULATIVE_KEY: "dfly"}), json!({SPECULATIVE_KEY: "dfly", "resident_tokens": 786_432})] {
            let d = defaults_with(&table(order)).unwrap();
            assert!(d.dfly && d.resident_tokens == 786_432);
        }
        assert_eq!(defaults_with(&table(json!({"resident_tokens": 786_432}))).unwrap().resident_tokens, 786_432);
        let off_tier = defaults_with(&table(json!({SPECULATIVE_KEY: "off", "resident_tokens": 786_432}))).unwrap();
        assert!(!off_tier.dfly && off_tier.resident_tokens == 786_432);
        // The profile's table (always merged in) names the build's default pool: the default pool of
        // the chosen mode, DFly2's on, the full one off.
        let mut merged = static_profile().sched_defaults;
        merged.insert(POOLED_PREFILL_KEY.into(), json!(false));
        merged.insert(MEGA_MOE_KEY.into(), json!(false));
        assert_eq!(defaults_with(&merged).unwrap(), on);
        merged.insert(SPECULATIVE_KEY.into(), json!(SPECULATIVE_OFF));
        assert_eq!(defaults_with(&merged).unwrap(), off);
        merged.insert(SPECULATIVE_KEY.into(), json!(SPECULATIVE_DFLY));
        merged.insert(SPECULATIVE_DECODING_KEY.into(), json!(false));
        assert_eq!(defaults_with(&merged).unwrap(), off, "--disable-speculative-decoding turns the default off");
        for bad in [json!("mtp"), json!(true), json!("DFLY")] {
            let e = defaults_with(&table(json!({SPECULATIVE_KEY: bad}))).unwrap_err().to_string();
            assert!(e.contains("must be \"off\" or \"dfly\""), "{e}");
        }
        // --disable-speculative-decoding wins over an explicit "dfly" as well.
        assert_eq!(defaults_with(&table(json!({SPECULATIVE_KEY: "dfly", SPECULATIVE_DECODING_KEY: false}))).unwrap(), off);
        assert_eq!(defaults_with(&table(json!({SPECULATIVE_KEY: "dfly", SPECULATIVE_DECODING_KEY: true}))).unwrap(), on);
        // The MTP keys stay refused with DFly2 on.
        assert!(defaults_with(&table(json!({SPECULATIVE_KEY: "dfly", "mtp_drafts": 5}))).is_err());
        assert!(defaults_with(&table(json!({SPECULATIVE_KEY: "dfly", "verify_graph": true}))).is_err());
        // The served length is the profile's: DFly2's pool's context limit, which every K serves.
        let profile_len = context_limit(&B200X8);
        assert_eq!(profile_len, 1_048_566);
        assert_eq!(served_length(profile_len, &on), 1_048_566);
        assert_eq!(served_length(4096, &on), 4096);
        assert_eq!(served_length(profile_len, &off), profile_len);
        assert!(check_served_length(served_length(profile_len, &off), &off).is_ok());
        let tier = defaults_with(&table(json!({SPECULATIVE_KEY: "dfly", "resident_tokens": 786_432}))).unwrap();
        assert_eq!(served_length(profile_len, &tier), profile_len, "an explicit pool needs --max-model-len");
        // Capabilities: DFly2's speculative decoding, with its depth, is advertised only when on.
        let caps = Backend::capabilities_for(1_048_566, &on);
        assert_eq!(caps.spec_decode, Some(inferground_backend::SpecDecode { kind: "dfly".into(), depth: 5 }));
        assert_eq!(Backend::capabilities_for(1 << 20, defaults()), Backend::default_capabilities(1 << 20));
        assert_eq!(Backend::capabilities_for(1 << 20, &off).spec_decode, None);
    }

    /// Speculative decoding off serves the same longest request as on: the profile's length
    /// (917,110), the bound the front end's configuration check holds `--max-model-len` to (it
    /// refuses a value above the profile's) and the length it serves by default. Off, the pool is
    /// the full 1,048,576 and a request reserves no draft positions, so a request of exactly the
    /// advertised length fits, and one token more is past the length the front end serves: the
    /// advertised length is the accepted one.
    #[test]
    fn speculation_off_serves_the_advertised_length_and_not_one_token_more() {
        let table = |v: Value| v.as_object().unwrap().clone();
        let off = defaults_with(&table(json!({SPECULATIVE_KEY: "off", POOLED_PREFILL_KEY: false, MEGA_MOE_KEY: false}))).unwrap();
        let profile_len = static_profile().max_model_len;
        assert_eq!((profile_len, off.dfly, off.resident_tokens), (1_048_566, false, serve_launch::B200X8_RESIDENT_TOKENS));
        // The front end serves the profile's length and refuses any --max-model-len above it.
        let front_accepts = |max_model_len: u32| max_model_len <= profile_len;
        assert!(front_accepts(1_048_566) && !front_accepts(1_048_567));
        assert_eq!(served_length(1_048_566, &off), 1_048_566);
        assert!(check_served_length(served_length(1_048_566, &off), &off).is_ok());
        // The ranks admit a request of exactly the advertised length: no draft positions off.
        let extra = hy4f_engine::serve_scheduler::reservation_extra(0, 0);
        assert_eq!(extra, 0);
        let reserve = hy4f_engine::serve_scheduler::reservation(1_048_000, 566 + extra);
        assert!(reserve <= u64::from(off.resident_tokens), "{reserve}");
        // The capabilities report what the pool holds; the served length stays the front end's.
        assert_eq!(Backend::capabilities_for(served_length(1_048_566, &off), &off).max_model_len, 1_048_566);
    }

    /// `[scheduler] speculative_drafts`: DFly2's K, 1 to 5 (default 5), the pool the same for every
    /// K; out of range or not an integer, refused; with speculative decoding off only the default
    /// (the merged table's) is accepted, and means nothing.
    #[test]
    fn the_speculative_drafts_key_sets_k_from_one_to_five_with_dfly_only() {
        let table = pooled_off;
        assert_eq!(defaults().mtp_drafts, serve_launch::DFLY_DEFAULT_DRAFTS);
        for k in 1..=5u8 {
            let d = defaults_with(&table(json!({SPECULATIVE_DRAFTS_KEY: k}))).unwrap();
            assert_eq!((d.dfly, d.mtp_drafts, d.resident_tokens), (true, k, serve_launch::B200X8_DFLY_RESIDENT_TOKENS), "K = {k}");
            assert_eq!(d, Defaults { mtp_drafts: k, ..defaults().clone() });
            let explicit = defaults_with(&table(json!({SPECULATIVE_KEY: "dfly", SPECULATIVE_DRAFTS_KEY: k}))).unwrap();
            assert_eq!(explicit, d);
            assert_eq!(
                Backend::capabilities_for(917_110, &d).spec_decode,
                Some(inferground_backend::SpecDecode { kind: "dfly".into(), depth: k })
            );
            // The merged table with K: the profile's pool means DFly2's.
            let mut merged = static_profile().sched_defaults;
            merged.insert(POOLED_PREFILL_KEY.into(), json!(false));
            merged.insert(MEGA_MOE_KEY.into(), json!(false));
            merged.insert(SPECULATIVE_DRAFTS_KEY.into(), json!(k));
            assert_eq!(defaults_with(&merged).unwrap(), d);
        }
        for bad in [json!(0), json!(6), json!(-1), json!(3.5), json!("3"), json!(true)] {
            let e = defaults_with(&table(json!({SPECULATIVE_DRAFTS_KEY: bad.clone()}))).unwrap_err().to_string();
            assert!(e.starts_with(SPECULATIVE_DRAFTS_KEY), "{bad}: {e}");
        }
        // Off: another depth is refused, the default one accepted (it is always merged in).
        for off in [json!({SPECULATIVE_KEY: "off"}), json!({SPECULATIVE_DECODING_KEY: false})] {
            let mut three = off.clone();
            three[SPECULATIVE_DRAFTS_KEY] = json!(3);
            let e = defaults_with(&table(three)).unwrap_err().to_string();
            assert!(e.contains("speculative_drafts = 3 needs speculative = \"dfly\""), "{e}");
            let mut five = off.clone();
            five[SPECULATIVE_DRAFTS_KEY] = json!(5);
            let d = defaults_with(&table(five)).unwrap();
            assert_eq!((d.dfly, d.mtp_drafts, d.resident_tokens), (false, 0, serve_launch::B200X8_RESIDENT_TOKENS));
        }
        let mut merged_off = static_profile().sched_defaults;
        merged_off.insert(SPECULATIVE_KEY.into(), json!(SPECULATIVE_OFF));
        assert!(Backend::validate_config(&merged_off).is_ok());
        merged_off.insert(SPECULATIVE_DRAFTS_KEY.into(), json!(2));
        assert!(Backend::validate_config(&merged_off).is_err());
        // The pool line names K.
        let d = defaults_with(&table(json!({SPECULATIVE_DRAFTS_KEY: 3}))).unwrap();
        let line = serve_launch::pool_line(&d, context_limit(&d));
        assert!(line.contains("\"speculative\":\"dfly\"") && line.contains("\"drafts\":3"), "{line}");
    }

    /// A launch with DFly2 on (the default, or a K of its own): every rank's configuration carries
    /// `dfly`, K and the DFly2 pool, the served length is the pool's, and the capabilities say so;
    /// the same launch off writes no `dfly` key and runs the full pool at the profile's length.
    #[test]
    fn a_dfly_launch_serves_the_dfly_pool_and_writes_dfly_into_every_rank() {
        let dir = scratch("plan-dfly");
        let checkpoint = vision_fixtures::vision_checkpoint(&dir.join("checkpoint"));
        let vit = vision_fixtures::vit_group(&dir.join("vit"));
        let manifest = vision_fixtures::stage_manifest(&checkpoint, Some(&vit));
        let path = dir.join("stage.json");
        std::fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        let (session, run, sync) = ("0".repeat(32), dir.join("run"), PathBuf::from("/dev/shm/hy4f-serve-test"));
        let spec = launch_spec(&checkpoint, json!({STAGE_MANIFEST_KEY: path, SPECULATIVE_KEY: "dfly", POOLED_PREFILL_KEY: false, MEGA_MOE_KEY: false}));
        assert_eq!(spec.max_model_len, context_limit(&B200X8));
        let plan = plan_launch(&spec, &session, &run, &sync, &[]).unwrap();
        assert!(plan.defaults.dfly);
        assert_eq!(plan.capabilities.max_model_len, 1_048_566);
        assert_eq!(plan.capabilities.spec_decode.as_ref().map(|s| s.depth), Some(5));
        assert_eq!(plan.prepared.spec.resident_tokens, u64::from(serve_launch::B200X8_DFLY_RESIDENT_TOKENS));
        for (_, bytes) in &plan.prepared.configs {
            let config: Value = serde_json::from_slice(bytes).unwrap();
            assert_eq!((config["dfly"].clone(), config["mtp"].clone(), config["mtp_drafts"].clone()), (json!(true), json!(false), json!(5)));
            assert_eq!(config["resident_tokens"], json!(serve_launch::B200X8_DFLY_RESIDENT_TOKENS));
        }
        let default = plan_launch(&launch_spec(&checkpoint, json!({STAGE_MANIFEST_KEY: path, POOLED_PREFILL_KEY: false, MEGA_MOE_KEY: false})), &session, &run, &sync, &[]).unwrap();
        assert_eq!(plan.prepared.configs, default.prepared.configs, "DFly2 is the default launch");
        // K = 3: the same pool and served length, three drafts in every rank's configuration.
        let three = launch_spec(&checkpoint, json!({STAGE_MANIFEST_KEY: path, SPECULATIVE_DRAFTS_KEY: 3, POOLED_PREFILL_KEY: false, MEGA_MOE_KEY: false}));
        let plan_three = plan_launch(&three, &session, &run, &sync, &[]).unwrap();
        assert_eq!(plan_three.capabilities.max_model_len, plan.capabilities.max_model_len);
        assert_eq!(plan_three.capabilities.spec_decode.as_ref().map(|s| s.depth), Some(3));
        assert_eq!(plan_three.prepared.spec.resident_tokens, plan.prepared.spec.resident_tokens);
        for ((_, a), (_, b)) in plan_three.prepared.configs.iter().zip(&plan.prepared.configs) {
            let (mut a, b): (Value, Value) = (serde_json::from_slice(a).unwrap(), serde_json::from_slice(b).unwrap());
            assert_eq!(a["mtp_drafts"], json!(3));
            a["mtp_drafts"] = json!(5);
            assert_eq!(a, b, "only K differs");
        }
        // An explicit length above the model context limit is refused, one within it is served.
        let mut long = spec.clone();
        long.max_model_len = 1_048_577;
        assert!(plan_launch(&long, &session, &run, &sync, &[]).is_err());
        long.max_model_len = 1_048_567;
        assert!(plan_launch(&long, &session, &run, &sync, &[]).is_err(), "model context less 2K holds 1,048,566");
        long.max_model_len = 32_768;
        assert_eq!(plan_launch(&long, &session, &run, &sync, &[]).unwrap().capabilities.max_model_len, 32_768);
        // Off: no `dfly` key, the full pool, the profile's served length, no speculative decoding.
        let off = launch_spec(&checkpoint, json!({STAGE_MANIFEST_KEY: path, SPECULATIVE_KEY: "off", POOLED_PREFILL_KEY: false, MEGA_MOE_KEY: false}));
        let plan_off = plan_launch(&off, &session, &run, &sync, &[]).unwrap();
        assert!(plan_off.prepared.configs.iter().all(|(_, bytes)| serde_json::from_slice::<Value>(bytes).unwrap().get("dfly").is_none()));
        for (_, bytes) in &plan_off.prepared.configs {
            let config: Value = serde_json::from_slice(bytes).unwrap();
            assert_eq!((config["mtp"].clone(), config["mtp_drafts"].clone()), (json!(false), json!(1)));
            assert_eq!(config["resident_tokens"], json!(serve_launch::B200X8_RESIDENT_TOKENS));
            assert_eq!(config["chunk_rows"], json!(4096));
            assert!(config["service"].get("prefill_drafts").is_none() && config["service"].get("backlog_tokens").is_none());
        }
        for (_, bytes) in &plan.prepared.configs {
            let config: Value = serde_json::from_slice(bytes).unwrap();
            assert_eq!((config["chunk_rows"].clone(), config["service"]["prefill_drafts"].clone()), (json!(2240), json!(0)));
            assert_eq!(config["service"]["backlog_tokens"], json!(4096));
        }
        assert_eq!(plan_off.prepared.spec.resident_tokens, u64::from(serve_launch::B200X8_RESIDENT_TOKENS));
        assert_eq!(plan_off.capabilities.max_model_len, spec.max_model_len);
        assert_eq!(plan_off.capabilities.spec_decode, None);
        // Prefill drafts reach every rank's service.
        let two = launch_spec(&checkpoint, json!({STAGE_MANIFEST_KEY: path, SPECULATIVE_PREFILL_DRAFTS_KEY: 2, POOLED_PREFILL_KEY: false, MEGA_MOE_KEY: false}));
        let plan_two = plan_launch(&two, &session, &run, &sync, &[]).unwrap();
        for (_, bytes) in &plan_two.prepared.configs {
            assert_eq!(serde_json::from_slice::<Value>(bytes).unwrap()["service"]["prefill_drafts"], json!(2));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `chunk_rows` is 2,240 by default with DFly2 on and 4,096 off; an explicit value wins in either
    /// mode (the profile's value, always merged in, means the mode's default); `--print-config`'s
    /// derived block shows the value in effect.
    #[test]
    fn chunk_rows_follow_the_speculative_mode_unless_set() {
        let table = |v: Value| v.as_object().unwrap().clone();
        assert_eq!(static_profile().sched_defaults["chunk_rows"], json!(2240));
        assert_eq!(defaults().chunk_rows, 2240);
        let rows = |v: Value| defaults_with(&table(v)).unwrap().chunk_rows;
        assert_eq!(rows(json!({SPECULATIVE_KEY: "off"})), 3840, "Mega MoE is on by default");
        assert_eq!(rows(json!({SPECULATIVE_DECODING_KEY: false})), 3840);
        assert_eq!(rows(json!({SPECULATIVE_KEY: "off", MEGA_MOE_KEY: true})), 3840, "capped at Mega MoE's rows");
        assert_eq!(rows(json!({SPECULATIVE_KEY: "off", MEGA_MOE_KEY: false})), 4096);
        assert_eq!(rows(json!({"chunk_rows": 4096})), 4096, "explicit with DFly2 on");
        assert_eq!(rows(json!({"chunk_rows": 1024, SPECULATIVE_KEY: "off"})), 1024, "explicit with DFly2 off");
        assert_eq!(rows(json!({SPECULATIVE_KEY: "off", "chunk_rows": 1024})), 1024, "in any key order");
        let mut merged = static_profile().sched_defaults;
        merged.insert(SPECULATIVE_KEY.into(), json!(SPECULATIVE_OFF));
        assert_eq!(defaults_with(&merged).unwrap().chunk_rows, 3840, "capped at Mega MoE's rows by default");
        let mut uncapped = merged.clone();
        uncapped.insert(MEGA_MOE_KEY.into(), json!(false));
        assert_eq!(defaults_with(&uncapped).unwrap().chunk_rows, 4096, "4096 with Mega MoE off");
        let derived_of = |sched: &inferground_backend::ConfigTable| derived(sched, context_limit(&B200X8));
        let on = derived_of(&static_profile().sched_defaults);
        assert_eq!((on["chunk_rows"].clone(), on["chunk_rows_source"].clone()), (json!(2240), json!("default")));
        let off = derived_of(&uncapped);
        assert_eq!((off["chunk_rows"].clone(), off["chunk_rows_source"].clone()), (json!(4096), json!("default")));
        let off_capped = derived_of(&merged);
        assert_eq!((off_capped["chunk_rows"].clone(), off_capped["chunk_rows_source"].clone()), (json!(3840), json!("default")));
        merged.insert("chunk_rows".into(), json!(1024));
        let set = derived_of(&merged);
        assert_eq!((set["chunk_rows"].clone(), set["chunk_rows_source"].clone()), (json!(1024), json!("set")));
        assert_eq!(Backend::derived_config(&merged, 4096), derived(&merged, 4096));
    }

    /// `[scheduler] step_rows`: 17,920 by default with DFly2 on (its overflow reserve out of the
    /// pool: 917,120 tokens, 917,110 served at K = 5), 8,192 off (the full pool); an explicit value
    /// wins and moves the default pool; past the served-context floor or out of range, refused; the
    /// prefill bound takes it with its reserve; `--print-config`'s derived block shows it.
    #[test]
    fn step_rows_follow_the_speculative_mode_and_move_the_pool() {
        let table = pooled_off;
        assert_eq!(static_profile().sched_defaults[STEP_ROWS_KEY], json!(17_920));
        let d = defaults_with(&table(json!({}))).unwrap();
        assert_eq!((d.step_rows, d.resident_tokens, context_limit(&d)), (17_920, serve_launch::B200X8_DFLY_RESIDENT_TOKENS, 1_048_566));
        let off = defaults_with(&table(json!({SPECULATIVE_KEY: "off"}))).unwrap();
        assert_eq!((off.step_rows, off.resident_tokens, context_limit(&off)), (8192, serve_launch::B200X8_RESIDENT_TOKENS, 1_048_576));
        let narrow = defaults_with(&table(json!({STEP_ROWS_KEY: 8192}))).unwrap();
        assert_eq!((narrow.step_rows, narrow.resident_tokens, context_limit(&narrow)), (8192, serve_launch::default_pool(true, 8192), 1_048_566));
        let off_wide = defaults_with(&table(json!({SPECULATIVE_KEY: "off", STEP_ROWS_KEY: 12_288}))).unwrap();
        assert_eq!((off_wide.step_rows, off_wide.resident_tokens), (12_288, serve_launch::default_pool(false, 12_288)));
        for bad in [json!(0), json!(40_000), json!("16384")] {
            let e = defaults_with(&table(json!({STEP_ROWS_KEY: bad.clone()}))).unwrap_err().to_string();
            assert!(e.contains("step_rows"), "{bad}: {e}");
        }
        let mut merged = static_profile().sched_defaults;
        merged.insert(POOLED_PREFILL_KEY.into(), json!(false));
        merged.insert(MEGA_MOE_KEY.into(), json!(false));
        let derived_of = |sched: &inferground_backend::ConfigTable| derived(sched, context_limit(&B200X8));
        let shown = derived_of(&merged);
        assert_eq!((shown[STEP_ROWS_KEY].clone(), shown["overflow_reserve"].clone()), (json!(17_920), json!(hy4f_engine::serve_scheduler::overflow_reserve_bytes(17_920))));
        assert_eq!((shown["resident_tokens"].clone(), shown["context_limit"].clone()), (json!(serve_launch::B200X8_DFLY_RESIDENT_TOKENS), json!(1_048_566)));
        merged.insert(SPECULATIVE_KEY.into(), json!(SPECULATIVE_OFF));
        let shown = derived_of(&merged);
        assert_eq!((shown[STEP_ROWS_KEY].clone(), shown["overflow_reserve"].clone()), (json!(8192), json!(0)));
        // The pool line names the step rows and the reserve.
        let line = serve_launch::pool_line(&d, context_limit(&d));
        let reserve = hy4f_engine::serve_scheduler::overflow_reserve_bytes(17_920);
        assert!(line.contains("\"step_rows\":17920") && line.contains(&format!("\"overflow_reserve\":{reserve}")), "{line}");
    }

    /// `[scheduler] pooled_prefill`: on by default; on, the scratch region and the exchange buffers'
    /// share come out of the pool the other keys chose, the profile's length is lowered with them, and
    /// print-config shows both; `false` serves the whole pool.
    #[test]
    fn pooled_prefill_is_on_by_default_and_takes_its_scratch_from_the_pool() {
        // Mega MoE off unless named: its cut is its own test's.
        let table = |v: Value| {
            let mut t = v.as_object().unwrap().clone();
            t.entry(MEGA_MOE_KEY).or_insert(Value::Bool(false));
            t
        };
        assert_eq!(static_profile().sched_defaults[POOLED_PREFILL_KEY], json!(true));
        let off = defaults_with(&table(json!({POOLED_PREFILL_KEY: false, MEGA_MOE_KEY: false}))).unwrap();
        assert!(!off.pooled_prefill);
        let full_pool = serve_launch::B200X8_DFLY_RESIDENT_TOKENS;
        assert_eq!((off.resident_tokens, context_limit(&off)), (full_pool, 1_048_566));
        let on = defaults_with(&table(json!({}))).unwrap();
        assert!(on.pooled_prefill);
        assert_eq!((on.resident_tokens, context_limit(&on)), (full_pool - 16_384 - 1280, 1_048_566));
        let named_on = defaults_with(&table(json!({POOLED_PREFILL_KEY: true}))).unwrap();
        assert_eq!((named_on.pooled_prefill, named_on.resident_tokens), (true, on.resident_tokens));
        // The profile's length fits in the larger 3.5M pool even after pooled prefill's scratch cut.
        let served = served_length(context_limit(&B200X8), &on);
        assert_eq!(served, context_limit(&on));
        check_served_length(served, &on).unwrap();
        assert_eq!(served_length(context_limit(&B200X8), &off), 1_048_566);
        // With DFly2 off, from the full pool.
        let off_on = defaults_with(&table(json!({SPECULATIVE_KEY: "off"}))).unwrap();
        assert_eq!(off_on.resident_tokens, serve_launch::B200X8_RESIDENT_TOKENS - 16_384 - 1280);
        // A named pool gives the region up too.
        let named = defaults_with(&table(json!({"resident_tokens": 1_048_576 - 128}))).unwrap();
        assert_eq!(named.resident_tokens, 1_048_576 - 128 - 16_384 - 1280);
        assert!(defaults_with(&table(json!({POOLED_PREFILL_KEY: "on"}))).is_err());
        let mut merged = static_profile().sched_defaults;
        merged.insert(MEGA_MOE_KEY.into(), json!(false));
        let shown = derived(&merged, context_limit(&B200X8));
        assert_eq!(
            (shown["resident_tokens"].clone(), shown["scratch_tokens"].clone(), shown["exchange_tokens"].clone()),
            (json!(full_pool - 16_384 - 1280), json!(16_384), json!(1280))
        );
        assert_eq!(shown["served_length"], json!(1_048_566));
        merged.insert(POOLED_PREFILL_KEY.into(), json!(false));
        merged.insert(MEGA_MOE_KEY.into(), json!(false));
        let shown = derived(&merged, context_limit(&B200X8));
        assert_eq!((shown["scratch_tokens"].clone(), shown["served_length"].clone()), (json!(0), json!(1_048_566)));
    }

    /// `[scheduler] mega_moe`: off by default; on, it runs where it can serve, the fused kernel's buffer and
    /// scales come out of the pool the other keys chose, the profile's length is lowered with them,
    /// print-config shows the tokens taken, and speculation off's default chunk is capped at its
    /// rows; `false` serves the whole pool; with steps outside the extend mode or named chunk rows
    /// above its rows the launch runs without it.
    #[test]
    fn mega_moe_is_on_by_default_and_takes_its_bytes_from_the_pool_when_on() {
        let table = |v: Value| v.as_object().unwrap().clone();
        assert_eq!(static_profile().sched_defaults[MEGA_MOE_KEY], json!(true));
        let on = defaults_with(&table(json!({}))).unwrap();
        assert!(on.mega_moe && on.pooled_prefill);
        assert_eq!(defaults_with(&table(json!({MEGA_MOE_KEY: true}))).unwrap(), on);
        let off = defaults_with(&table(json!({MEGA_MOE_KEY: false}))).unwrap();
        assert!(!off.mega_moe && off.pooled_prefill);
        let full_pool = serve_launch::B200X8_DFLY_RESIDENT_TOKENS;
        let mega_cut = serve_launch::mega_cut_tokens(&on);
        assert_eq!((off.resident_tokens - on.resident_tokens, context_limit(&on)), (mega_cut, 1_048_566));
        assert_eq!(context_limit(&off), 1_048_566);
        // The profile's length stays 1,048,566 on the 3.5M pool even with Mega MoE on.
        let served = served_length(context_limit(&B200X8), &on);
        assert_eq!(served, 1_048_566);
        check_served_length(served, &on).unwrap();
        // Without pooled prefill; and with DFly2 off, whose default chunk is capped at its rows.
        let plain = defaults_with(&table(json!({POOLED_PREFILL_KEY: false, MEGA_MOE_KEY: true}))).unwrap();
        assert_eq!((plain.mega_moe, plain.resident_tokens), (true, full_pool - mega_cut));
        let no_dfly = table(json!({SPECULATIVE_KEY: "off", POOLED_PREFILL_KEY: false, MEGA_MOE_KEY: true}));
        let capped = defaults_with(&no_dfly).unwrap();
        assert_eq!((capped.mega_moe, capped.chunk_rows, capped.resident_tokens), (true, 3840, serve_launch::B200X8_RESIDENT_TOKENS - mega_cut));
        let mut no_dfly_off = no_dfly.clone();
        no_dfly_off.insert(MEGA_MOE_KEY.into(), json!(false));
        assert_eq!(defaults_with(&no_dfly_off).unwrap().chunk_rows, 4096);
        // Named chunk rows above its rows, or steps outside the extend mode: the launch runs without it.
        let mut wide = no_dfly.clone();
        wide.insert("chunk_rows".into(), json!(4096));
        let wide = defaults_with(&wide).unwrap();
        assert_eq!((wide.mega_moe, wide.chunk_rows, wide.resident_tokens), (false, 4096, serve_launch::B200X8_RESIDENT_TOKENS));
        let loose = defaults_with(&table(json!({BATCH_INVARIANT_KEY: false, MEGA_MOE_KEY: true}))).unwrap();
        assert_eq!((loose.mega_moe, loose.resident_tokens), (false, off.resident_tokens));
        // A value that is not a boolean is refused.
        assert!(defaults_with(&table(json!({MEGA_MOE_KEY: "on"}))).is_err());
        let mut merged = static_profile().sched_defaults;
        let shown = derived(&merged, context_limit(&B200X8));
        assert_eq!((shown["mega_moe_tokens"].clone(), shown["served_length"].clone()), (json!(mega_cut), json!(1_048_566)));
        merged.insert(MEGA_MOE_KEY.into(), json!(false));
        let shown = derived(&merged, context_limit(&B200X8));
        assert_eq!((shown["mega_moe_tokens"].clone(), shown["served_length"].clone()), (json!(0), json!(1_048_566)));
    }

    /// The front end is told the length the launch serves (`served_max_model_len`), so its four
    /// reports (`serve --print-config`, `/v1/models`, `/tokenize`, `/get_model_info`, all the lowered
    /// length) name it: with pooled prefill on (the default), the profile's 917,110 on the default
    /// pool becomes 900,086; off (`pooled_prefill = false`), 917,110. It agrees with the launch: a plan at the reported length starts and
    /// advertises that length, the same as the derived block's `served_length`. A shorter length is
    /// kept; with DFly2 off the pool less the region still holds the profile's length; a named pool
    /// keeps the length as given (the launch holds it to the pool); a refused table keeps it as
    /// resolved.
    #[test]
    fn the_front_end_is_told_the_length_the_launch_serves() {
        let profile_len = static_profile().max_model_len;
        assert_eq!(profile_len, 1_048_566);
        // The profile's table is the default launch: pooled prefill on, Mega MoE on.
        let mut on = static_profile().sched_defaults;
        assert_eq!((on[POOLED_PREFILL_KEY].clone(), on[MEGA_MOE_KEY].clone()), (json!(true), json!(true)));
        assert_eq!(Backend::served_max_model_len(&on, profile_len), 1_048_566);
        let mut mega = on.clone();
        mega.insert(MEGA_MOE_KEY.into(), json!(true));
        assert_eq!(Backend::served_max_model_len(&mega, profile_len), 1_048_566);
        // The lengths below are pooled prefill's: on the 3.5M pool both on and off hold the full 1M context.
        on.insert(MEGA_MOE_KEY.into(), json!(false));
        let mut off = on.clone();
        off.insert(POOLED_PREFILL_KEY.into(), json!(false));
        assert_eq!(Backend::served_max_model_len(&off, profile_len), 1_048_566);
        assert_eq!(Backend::served_max_model_len(&on, profile_len), 1_048_566);
        assert_eq!(derived(&off, 1_048_566)["served_length"], json!(1_048_566));
        assert_eq!(derived(&on, 1_048_566)["served_length"], json!(1_048_566));
        assert_eq!(Backend::served_max_model_len(&on, 4096), 4096);
        let mut spec_off = on.clone();
        spec_off.insert(SPECULATIVE_KEY.into(), json!(SPECULATIVE_OFF));
        assert_eq!(Backend::served_max_model_len(&spec_off, profile_len), 1_048_566);
        let mut named = on.clone();
        named.insert("resident_tokens".into(), json!(786_432));
        assert_eq!(Backend::served_max_model_len(&named, profile_len), profile_len);
        let mut refused = on.clone();
        refused.insert(POOLED_PREFILL_KEY.into(), json!("on"));
        assert!(Backend::validate_config(&refused).is_err());
        assert_eq!(Backend::served_max_model_len(&refused, profile_len), profile_len);
        // The launch at the reported length, as the front end hands it over.
        let dir = scratch("plan-served-len");
        let checkpoint = vision_fixtures::vision_checkpoint(&dir.join("checkpoint"));
        let vit = vision_fixtures::vit_group(&dir.join("vit"));
        let manifest = vision_fixtures::stage_manifest(&checkpoint, Some(&vit));
        let path = dir.join("stage.json");
        std::fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        let (session, run, sync) = ("0".repeat(32), dir.join("run"), PathBuf::from("/dev/shm/hy4f-serve-test"));
        for (pooled, want) in [(false, 1_048_566), (true, 1_048_566)] {
            let mut spec =
                launch_spec(&checkpoint, json!({STAGE_MANIFEST_KEY: path, POOLED_PREFILL_KEY: pooled, MEGA_MOE_KEY: false}));
            assert_eq!(spec.max_model_len, profile_len);
            spec.max_model_len = Backend::served_max_model_len(&spec.sched, spec.max_model_len);
            assert_eq!(spec.max_model_len, want, "pooled_prefill = {pooled}");
            let plan = plan_launch(&spec, &session, &run, &sync, &[]).unwrap();
            assert_eq!(plan.capabilities.max_model_len, want, "pooled_prefill = {pooled}");
            assert_eq!(plan.defaults.pooled_prefill, pooled);
            assert_eq!(derived(&spec.sched, spec.max_model_len)["served_length"], json!(want));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// `[scheduler] speculative_prefill_drafts`: 0 to K (default 0), and `speculative_backlog_tokens`
    /// (default 8,192), only with DFly2 on; the derived block and the pool line show them.
    #[test]
    fn the_prefill_drafts_key_takes_zero_to_k_with_dfly_only() {
        let table = |v: Value| v.as_object().unwrap().clone();
        assert_eq!(static_profile().sched_defaults[SPECULATIVE_PREFILL_DRAFTS_KEY], json!(0));
        assert_eq!(defaults().prefill_drafts, 0);
        for k in 1..=5u8 {
            for n in 0..=k {
                let d = defaults_with(&table(json!({SPECULATIVE_DRAFTS_KEY: k, SPECULATIVE_PREFILL_DRAFTS_KEY: n}))).unwrap();
                assert_eq!((d.mtp_drafts, d.prefill_drafts), (k, n));
            }
            let e = defaults_with(&table(json!({SPECULATIVE_DRAFTS_KEY: k, SPECULATIVE_PREFILL_DRAFTS_KEY: k + 1})))
                .unwrap_err()
                .to_string();
            assert!(e.starts_with(SPECULATIVE_PREFILL_DRAFTS_KEY), "{e}");
        }
        for bad in [json!(6), json!(-1), json!("1"), json!(1.5)] {
            assert!(defaults_with(&table(json!({SPECULATIVE_PREFILL_DRAFTS_KEY: bad.clone()}))).is_err(), "{bad}");
        }
        // Off: the default (always merged in) means nothing; any other value is refused.
        assert!(defaults_with(&table(json!({SPECULATIVE_KEY: "off", SPECULATIVE_PREFILL_DRAFTS_KEY: 0}))).is_ok());
        let e = defaults_with(&table(json!({SPECULATIVE_KEY: "off", SPECULATIVE_PREFILL_DRAFTS_KEY: 1}))).unwrap_err().to_string();
        assert!(e.contains("speculative_prefill_drafts = 1 needs speculative = \"dfly\""), "{e}");
        let mut merged = static_profile().sched_defaults;
        merged.insert(SPECULATIVE_PREFILL_DRAFTS_KEY.into(), json!(2));
        let derived = derived(&merged, context_limit(&B200X8));
        assert_eq!(
            (derived[SPECULATIVE_KEY].clone(), derived[SPECULATIVE_DRAFTS_KEY].clone(), derived[SPECULATIVE_PREFILL_DRAFTS_KEY].clone()),
            (json!("dfly"), json!(5), json!(2))
        );
        let d = defaults_with(&merged).unwrap();
        assert!(serve_launch::pool_line(&d, context_limit(&d)).contains("\"prefill_drafts\":2"));
        // The backlog: default 4,096, any token count with DFly2 on, the default only off.
        assert_eq!(static_profile().sched_defaults[SPECULATIVE_BACKLOG_TOKENS_KEY], json!(4096));
        assert_eq!(defaults().backlog_tokens, 4096);
        assert_eq!(derived[SPECULATIVE_BACKLOG_TOKENS_KEY], json!(4096));
        for t in [0u32, 1, 100_000] {
            assert_eq!(defaults_with(&table(json!({SPECULATIVE_BACKLOG_TOKENS_KEY: t}))).unwrap().backlog_tokens, t);
        }
        assert!(defaults_with(&table(json!({SPECULATIVE_BACKLOG_TOKENS_KEY: -1}))).is_err());
        assert!(defaults_with(&table(json!({SPECULATIVE_KEY: "off", SPECULATIVE_BACKLOG_TOKENS_KEY: 4096}))).is_ok());
        let e = defaults_with(&table(json!({SPECULATIVE_KEY: "off", SPECULATIVE_BACKLOG_TOKENS_KEY: 0}))).unwrap_err().to_string();
        assert!(e.contains("speculative_backlog_tokens = 0 needs speculative = \"dfly\""), "{e}");
        merged.insert(SPECULATIVE_BACKLOG_TOKENS_KEY.into(), json!(0));
        let d = defaults_with(&merged).unwrap();
        assert!(serve_launch::pool_line(&d, context_limit(&d)).contains("\"backlog_tokens\":0"));
    }

    /// The served length at the boundary, for every K: a request of exactly the advertised length
    /// (`/v1/models`' max_model_len, the capabilities' and the profile's: the default K's pool less
    /// its 2K) is admitted by the length check and by the front end's reservation; one token more
    /// is over the served length (HTTP 400) and, at the default K, over the reservation as well.
    /// At its own limit (the pool less its 2K), every K's reservation fits and one token more does
    /// not. Off, the profile's length on the full pool.
    #[test]
    fn the_advertised_length_is_admitted_and_one_more_is_refused_for_every_k() {
        let table = pooled_off;
        let advertised = static_profile().max_model_len;
        assert_eq!(advertised, 1_048_566);
        let fits = |d: &Defaults, length: u32| {
            let prompt = 4096usize;
            let extra = serve_launch::reservation_extra(d);
            hy4f_engine::serve_scheduler::reservation(prompt, length - prompt as u32 + extra) <= u64::from(d.resident_tokens)
        };
        for k in 1..=5u8 {
            let d = defaults_with(&table(json!({SPECULATIVE_DRAFTS_KEY: k}))).unwrap();
            let served = served_length(advertised, &d);
            assert_eq!(served, advertised, "K = {k}: the served length is the profile's");
            check_served_length(served, &d).unwrap();
            let caps = Backend::capabilities_for(served, &d);
            assert_eq!(caps.max_model_len, advertised);
            assert!(fits(&d, served), "K = {k}: the advertised length fits the reservation");
            assert!(served + 1 > caps.max_model_len, "K = {k}: one more is over the served length");
            let own = context_limit(&d);
            assert_eq!(own, 1_048_576 - 2 * u32::from(k));
            assert!(fits(&d, own), "K = {k}: its own limit fits the 3.5M pool");
            let tight = Defaults { resident_tokens: 1_048_576, ..d.clone() };
            assert!(fits(&tight, own) && !fits(&tight, own + 1), "K = {k}: 1M pool boundary is exact");
            if k == 5 {
                assert!(!fits(&tight, served + 1), "the default K: one more is over the 1M reservation too");
            }
            // The request check of the backend (`admissible`) refuses one more.
            let request = |prompt: usize, new: u32| GenRequest {
                rid: inferground_backend::RequestId(1),
                input_ids: vec![1; prompt],
                mm: Vec::new(),
                max_new_tokens: new,
                min_new_tokens: 0,
                stop_token_ids: Vec::new(),
                sampling: inferground_backend::Sampling::GREEDY,
                logprobs: None,
                grammar: None,
                routed_rank: None,
                cache_salt: None,
            };
            assert!(admissible(&request(4096, served - 4096), &caps).is_ok(), "K = {k}");
            assert!(matches!(admissible(&request(4096, served - 4095), &caps), Err(Reject::TooLong { .. })), "K = {k}");
        }
        let off = defaults_with(&table(json!({SPECULATIVE_KEY: "off"}))).unwrap();
        assert_eq!((served_length(advertised, &off), context_limit(&off)), (advertised, 1_048_576));
        assert!(fits(&off, 1_048_576));
        let tight_off = Defaults { resident_tokens: 1_048_576, ..off.clone() };
        assert!(fits(&tight_off, 1_048_576) && !fits(&tight_off, 1_048_577));
    }

    #[test]
    fn launch_reads_its_artifacts_instead_of_refusing() {
        // P1's launch failed with "hy4f forward path is not built yet (P3)" after checking the
        // table; now it goes on to the layout (here a stage manifest that does not exist).
        let spec = launch_spec(&fixture_dir(), json!({STAGE_MANIFEST_KEY: "/nonexistent/hy4f-stage.json"}));
        let e = Backend::launch(spec).err().unwrap().to_string();
        assert!(e.starts_with("hy4f stage manifest /nonexistent/hy4f-stage.json"), "{e}");
    }

    #[test]
    fn the_eos_ids_come_from_the_checkpoint() {
        let dir = scratch("eos");
        // The fixture checkpoint without any EOS id.
        let bare = dir.join("checkpoint");
        std::fs::create_dir_all(&bare).unwrap();
        let mut config: Value = serde_json::from_slice(&std::fs::read(fixture_dir().join("config.json")).unwrap()).unwrap();
        config.as_object_mut().unwrap().remove("eos_token_id");
        std::fs::write(bare.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
        std::fs::write(bare.join("tokenizer.json"), b"{}").unwrap();
        let path = write_manifest(&dir, &bare);
        let spec = launch_spec(&bare, json!({STAGE_MANIFEST_KEY: path}));
        assert!(spec.profile.eos_token_ids.is_empty());
        let e = plan_launch(&spec, &"0".repeat(32), &dir.join("run"), Path::new("/dev/shm/x"), &[]).err().unwrap();
        assert!(e.to_string().contains("names no EOS token"), "{e}");
        // A profile that disagrees with the served checkpoint is refused too.
        let mut spec = launch_spec(&fixture_dir(), json!({STAGE_MANIFEST_KEY: path}));
        spec.profile.eos_token_ids = vec![7];
        let e = plan_launch(&spec, &"0".repeat(32), &dir.join("run"), Path::new("/dev/shm/x"), &[]).err().unwrap();
        assert!(e.to_string().contains("EOS ids [120025], but the profile has [7]"), "{e}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// The backend over a front end whose rank workers are stand-ins (shell scripts speaking the
/// worker's line protocol, as hy4f-engine's own front-end tests use): what a request carries to
/// its rank and what the seam gets back, for the OpenAI front's `cache_salt`, routed DP rank and
/// `usage.prompt_tokens_details.cached_tokens`.
#[cfg(test)]
mod front_tests {
    use super::*;
    use inferground_backend::{event_channel, RequestId, Sampling};
    use hy4f_engine::serve_front::{Spec, WorkerSpec};
    use serde_json::json;

    /// Every rank logs its input; a submit is admitted with 128 prompt tokens from the prefix
    /// cache (the worker's `admitted` event with `cached`), gets token 42 as its last and retires.
    const WORKER: &str = r#"printf '{"event":"ready","rank":%s,"reservation_extra":0}\n' "$RANK"
while IFS= read -r line; do
  printf '%s\n' "$line" >> "$LOG"
  case "$line" in
    *'"op":"submit"'*)
      key=$(printf '%s' "$line" | sed 's/.*"key":\([0-9]*\).*/\1/')
      printf '{"event":"admitted","keys":[%s],"cached":[[%s,128]]}\n' "$key" "$key"
      printf '{"event":"step","items":[[%s,42,true]]}\n' "$key"
      printf '{"event":"retired","keys":[%s]}\n' "$key"
      ;;
  esac
done"#;

    fn request(rid: u64, routed_rank: Option<u16>, cache_salt: Option<String>) -> GenRequest {
        GenRequest {
            rid: RequestId(rid),
            input_ids: vec![1; 200],
            mm: Vec::new(),
            max_new_tokens: 4,
            min_new_tokens: 0,
            stop_token_ids: vec![120_025],
            sampling: Sampling::GREEDY,
            logprobs: None,
            grammar: None,
            routed_rank,
            cache_salt,
        }
    }

    /// The events of one submitted request, up to its `End`.
    fn events(backend: &Backend, req: GenRequest) -> Vec<Event> {
        let (sink, stream) = event_channel(0);
        backend.submit(req, sink).unwrap();
        let mut out = Vec::new();
        while let Some(event) = stream.recv_timeout(Duration::from_secs(20)) {
            let end = matches!(event, Event::End { .. });
            out.push(event);
            if end {
                break;
            }
        }
        out
    }

    #[test]
    fn a_request_reaches_its_routed_rank_with_its_salt_and_reports_its_cached_prompt() {
        let dir = std::env::temp_dir().join(format!("hy4f-serve-front-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let workers = (0..serve_front::RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), WORKER.into()],
                env: vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    // Explicitly no GPU: a launch with the GPUs hidden requires it (refuse_hidden_gpus).
                    ("CUDA_VISIBLE_DEVICES".into(), String::new()),
                    ("RANK".into(), rank.to_string()),
                    ("LOG".into(), dir.join(format!("input-{rank}")).display().to_string()),
                ],
                cwd: dir.clone(),
            })
            .collect();
        let spec = Spec {
            workers,
            sync: dir.join("sync"),
            control: dir.join("control"),
            port: 0,
            active_per_rank: 4,
            resident_tokens: 1 << 20,
            queue_capacity: 8,
            request_timeout: Duration::from_secs(60),
            ready_timeout: Duration::from_secs(30),
            hold_submissions: 0,
            nccl_library: None,
            eos_token_ids: None,
            pooled_prefill: false,
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        let backend = Backend { front, capabilities: Backend::default_capabilities(1 << 20), pool_tokens: 1 << 20, tiers: CacheTiers { host: false, disk: None, host_off_reason: None, disk_off_reason: None } };
        let submits = |rank: usize| -> Vec<Value> {
            std::fs::read_to_string(dir.join(format!("input-{rank}")))
                .unwrap_or_default()
                .lines()
                .filter_map(|l| serde_json::from_str::<Value>(l).ok())
                .filter(|v| v["op"] == "submit")
                .collect()
        };

        // The front end's rank (the router's lease, GenRequest::routed_rank) and the client's
        // cache_salt reach that rank's worker; the hit comes back on the first tokens and in the
        // usage the OpenAI front reports as prompt_tokens_details.cached_tokens.
        match &events(&backend, request(1, Some(5), Some("tenant-a".into())))[..] {
            [Event::Tokens { ids, cached_tokens: Some(128), .. }, Event::End { finish: Finish::Length, usage }] => {
                assert_eq!(ids.as_slice(), &[42]);
                assert_eq!((usage.prompt_tokens, usage.completion_tokens, usage.cached_tokens), (200, 1, 128));
            }
            other => panic!("events {other:?}"),
        }
        let frames = submits(5);
        assert_eq!(frames.len(), 1);
        assert_eq!((frames[0]["cache_salt"].clone(), frames[0]["input_ids"].as_array().unwrap().len()), (json!("tenant-a"), 200));
        assert!((0..serve_front::RANKS).filter(|&r| r != 5).all(|r| submits(r).is_empty()), "only the routed rank");

        // Another rank, no salt (the default namespace: no key in the frame), and a salt of the
        // worker's longest length.
        assert_eq!(events(&backend, request(2, Some(2), None)).len(), 2);
        assert_eq!(events(&backend, request(3, Some(2), Some("s".repeat(MAX_CACHE_SALT_BYTES)))).len(), 2);
        let frames = submits(2);
        assert_eq!(frames.len(), 2);
        assert!(frames[0].get("cache_salt").is_none());
        assert_eq!(frames[1]["cache_salt"].as_str().map(str::len), Some(MAX_CACHE_SALT_BYTES));

        // Refused before any frame: a salt the worker would stop on, a rank that does not exist.
        let (sink, _stream) = event_channel(0);
        let long = backend.submit(request(4, None, Some("s".repeat(MAX_CACHE_SALT_BYTES + 1))), sink);
        assert!(matches!(&long, Err(Reject::Invalid(m)) if m.contains("cache_salt")), "{long:?}");
        let (sink, _stream) = event_channel(0);
        let rank = backend.submit(request(5, Some(RANKS), None), sink);
        assert!(matches!(&rank, Err(Reject::Invalid(m)) if m.contains("routed_rank")), "{rank:?}");
        assert_eq!((0..serve_front::RANKS).map(|r| submits(r).len()).sum::<usize>(), 3);
        assert_eq!(backend.health(), Health::Ready);
        backend.shutdown(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The stop token counts as output (`counts_stop_token`): a request with logprobs that
    /// emits one token and then the stop token in the same step gets that token in `Tokens`, the
    /// stop token's entry (its top included) through `set_stop_logprob`, and a usage without
    /// it, which the frontend completes: entries = completion tokens once it adds the stop token.
    #[test]
    fn the_stop_token_entry_reaches_the_frontend() {
        const STOPPING: &str = r#"printf '{"event":"ready","rank":%s,"reservation_extra":0}\n' "$RANK"
while IFS= read -r line; do
  case "$line" in
    *'"op":"submit"'*)
      key=$(printf '%s' "$line" | sed 's/.*"key":\([0-9]*\).*/\1/')
      printf '{"event":"admitted","keys":[%s]}\n' "$key"
      printf '{"event":"step","items":[[%s,42,false,[-0.25,[[42,-0.25],[7,-2.0]]]],[%s,120025,true,"stop",[-0.5,[[120025,-0.5],[42,-1.5]]]]]}\n' "$key" "$key"
      printf '{"event":"retired","keys":[%s]}\n' "$key"
      ;;
  esac
done"#;
        let dir = std::env::temp_dir().join(format!("hy4f-serve-stop-token-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let workers = (0..serve_front::RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), STOPPING.into()],
                env: vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    // Explicitly no GPU: a launch with the GPUs hidden requires it (refuse_hidden_gpus).
                    ("CUDA_VISIBLE_DEVICES".into(), String::new()),
                    ("RANK".into(), rank.to_string()),
                ],
                cwd: dir.clone(),
            })
            .collect();
        let spec = Spec {
            workers,
            sync: dir.join("sync"),
            control: dir.join("control"),
            port: 0,
            active_per_rank: 4,
            resident_tokens: 1 << 20,
            queue_capacity: 8,
            request_timeout: Duration::from_secs(60),
            ready_timeout: Duration::from_secs(30),
            hold_submissions: 0,
            nccl_library: None,
            eos_token_ids: None,
            pooled_prefill: false,
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        let backend = Backend { front, capabilities: Backend::default_capabilities(1 << 20), pool_tokens: 1 << 20, tiers: CacheTiers { host: false, disk: None, host_off_reason: None, disk_off_reason: None } };
        assert!(backend.counts_stop_token());
        let mut req = request(1, Some(3), None);
        req.logprobs = Some(2);
        let (sink, stream) = event_channel(0);
        backend.submit(req, sink).unwrap();
        let mut seen = Vec::new();
        while let Some(event) = stream.recv_timeout(Duration::from_secs(20)) {
            let end = matches!(event, Event::End { .. });
            seen.push(event);
            if end {
                break;
            }
        }
        match &seen[..] {
            [Event::Tokens { ids, logprobs: Some(lps), .. }, Event::End { finish: Finish::Stop(120_025), usage }] => {
                assert_eq!((ids.as_slice(), lps.len()), (&[42][..], 1));
                assert_eq!(usage.completion_tokens, 1, "the backend's usage leaves the stop token out");
                let stop = stream.take_stop_logprob().expect("the stop token's entry");
                assert_eq!((stop.token, stop.logprob, stop.top), (120_025, -0.5, vec![(120_025, -0.5), (42, -1.5)]));
                // The frontend adds the stop token: two output tokens, two entries.
                assert_eq!(lps.len() + 1, usage.completion_tokens as usize + 1);
            }
            other => panic!("events {other:?}"),
        }
        backend.shutdown(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// P6: an image request as hy4f-image's hook steps make it (a synthetic PNG of 120 x 70,
    /// resized to 128 x 64, 32 patches) reaches its routed rank with the image in its submit
    /// frame, which the worker's reading (`serve_vision::parse_image_frame`) takes against the
    /// frame's own prompt; the text request after it has the frame it had before images. The
    /// directory has a fixed name; the logs are emptied first, nothing is removed.
    #[test]
    fn an_image_request_reaches_its_rank_with_the_image_in_its_submit_frame() {
        let dir = vision_fixtures::scratch("front");
        for rank in 0..serve_front::RANKS {
            std::fs::write(dir.join(format!("input-{rank}")), b"").unwrap();
        }
        let workers = (0..serve_front::RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), WORKER.into()],
                env: vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    // Explicitly no GPU: a launch with the GPUs hidden requires it (refuse_hidden_gpus).
                    ("CUDA_VISIBLE_DEVICES".into(), String::new()),
                    ("RANK".into(), rank.to_string()),
                    ("LOG".into(), dir.join(format!("input-{rank}")).display().to_string()),
                ],
                cwd: dir.clone(),
            })
            .collect();
        let spec = Spec {
            workers,
            // Created anew by the front end, which removes it when it stops.
            sync: dir.join(format!("sync-{}", std::process::id())),
            control: dir.join("control"),
            port: 0,
            active_per_rank: 4,
            resident_tokens: 1 << 20,
            queue_capacity: 8,
            request_timeout: Duration::from_secs(60),
            ready_timeout: Duration::from_secs(30),
            hold_submissions: 0,
            nccl_library: None,
            eos_token_ids: None,
            pooled_prefill: false,
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        let backend = Backend { front, capabilities: Backend::default_capabilities(1 << 20), pool_tokens: 1 << 20, tiers: CacheTiers { host: false, disk: None, host_off_reason: None, disk_off_reason: None } };
        let (ids, mm) = vision_fixtures::image_request(120, 70);
        assert_eq!((mm.shape.clone(), ids.len()), (vec![64, 128, 3], 15));
        let mut with_image = request(1, Some(6), None);
        with_image.input_ids = ids.clone();
        with_image.mm = vec![mm.clone()];
        assert_eq!(events(&backend, with_image).len(), 2);
        assert_eq!(events(&backend, request(2, Some(6), None)).len(), 2);
        let frames: Vec<Value> = std::fs::read_to_string(dir.join("input-6"))
            .unwrap()
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|v| v["op"] == "submit")
            .collect();
        assert_eq!(frames.len(), 2);
        let prompt: Vec<u32> = frames[0]["input_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
        assert_eq!(prompt, ids);
        let wire = serve_vision::parse_image_frame(&frames[0]["image"], &prompt).unwrap();
        assert_eq!((wire.layout.height, wire.layout.width), (64, 128));
        assert_eq!((wire.layout.begin, wire.layout.end), (mm.token_range.start, mm.token_range.end));
        assert_eq!((wire.hash.as_str(), wire.rgb.as_slice()), (mm.hash.as_str(), mm.data.as_slice()));
        // The text frame: no image key, and otherwise the image frame's keys.
        let keys = |f: &Value| {
            let mut k: Vec<String> = f.as_object().unwrap().keys().cloned().collect();
            k.sort();
            k
        };
        assert!(frames[1].get("image").is_none());
        assert_eq!(keys(&frames[1]), ["input_ids", "key", "max_new_tokens", "op", "stop_token_ids"]);
        let mut image_keys = keys(&frames[0]);
        image_keys.retain(|k| k != "image");
        assert_eq!(image_keys, keys(&frames[1]));
        let submits = |rank: usize| std::fs::read_to_string(dir.join(format!("input-{rank}"))).unwrap().matches(r#""op":"submit""#).count();
        assert!((0..serve_front::RANKS).filter(|&r| r != 6).all(|r| submits(r) == 0), "only the routed rank");
        assert_eq!(backend.health(), Health::Ready);
        backend.shutdown(Duration::from_millis(500));
    }
}

/// P6 in the backend: the `[scheduler] vision` switch, what `submit` accepts and refuses of an
/// image, the profile's vision and the image hook, the advertised capability.
#[cfg(test)]
mod vision_tests {
    use super::*;
    use inferground_backend::{MmInput, RequestId, Sampling};
    use serde_json::json;

    fn table(v: Value) -> inferground_backend::ConfigTable {
        v.as_object().unwrap().clone()
    }

    fn fixture() -> WeightsInfo {
        WeightsInfo::open(&vision_fixtures::text_checkpoint()).unwrap()
    }

    fn request(input_ids: Vec<u32>, mm: Vec<MmInput>) -> GenRequest {
        GenRequest {
            rid: RequestId(1),
            input_ids,
            mm,
            max_new_tokens: 4,
            min_new_tokens: 0,
            stop_token_ids: vec![120_025],
            sampling: Sampling::GREEDY,
            logprobs: None,
            grammar: None,
            routed_rank: None,
            cache_salt: None,
        }
    }

    fn caps(vision: bool) -> Capabilities {
        Backend::capabilities_with(1 << 20, vision)
    }

    fn refusal(req: &GenRequest, vision: bool) -> String {
        match admissible(req, &caps(vision)) {
            Err(Reject::Invalid(m)) => m,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_vision_switch_is_on_by_default_and_takes_only_a_boolean() {
        assert!(defaults().vision && B200X8.vision);
        assert_eq!(static_profile().sched_defaults[VISION_KEY], json!(true));
        assert_eq!(Backend::profile(&fixture()).unwrap().sched_defaults[VISION_KEY], json!(true));
        assert!(!defaults_with(&table(json!({VISION_KEY: false}))).unwrap().vision);
        assert!(defaults_with(&table(json!({VISION_KEY: true}))).unwrap().vision);
        for bad in [json!("false"), json!(0), json!(null), json!([])] {
            let e = Backend::validate_config(&table(json!({VISION_KEY: bad.clone()}))).unwrap_err();
            assert_eq!(e, "vision must be a boolean", "{bad}");
        }
        // Only the vision field moves.
        let mut want = default_launch();
        want.vision = false;
        assert_eq!(defaults_with(&table(json!({VISION_KEY: false}))).unwrap(), want);
    }

    #[test]
    fn the_capability_follows_the_switch() {
        assert!(Backend::default_capabilities(1 << 20).vision);
        let off = Backend::capabilities_with(1 << 20, false);
        assert!(!off.vision);
        // Nothing else of it depends on the switch.
        assert_eq!(Capabilities { vision: true, ..off }, Backend::default_capabilities(1 << 20));
    }

    /// The profile declares hy4f's own vision section (image_token_id 120120, start and end ids,
    /// one image per prompt); the shared front requires it next to the image hook.
    #[test]
    fn the_profile_declares_hy4f_s_vision() {
        let weights = fixture();
        assert_eq!(profile_with(&weights, false).unwrap().vision, None);
        let with = profile_with(&weights, true).unwrap();
        assert_eq!(Backend::profile(&weights).unwrap(), with);
        let vision = with.vision.clone().unwrap();
        assert_eq!(vision, hy4f_image::vision_spec());
        assert_eq!((vision.processor.as_str(), vision.image_token_id), ("HYV4VLImageProcessor", 120_120));
        assert_eq!(vision.params["max_images_per_prompt"], json!(1));
        assert_eq!((vision.params["image_start_token_id"].clone(), vision.params["image_end_token_id"].clone()), (json!(120_118), json!(120_119)));
        // Everything else is the same profile.
        let mut without = with;
        without.vision = None;
        assert_eq!(without, profile_with(&weights, false).unwrap());
    }

    /// The image hook resizes 16 images at once whatever the cores this process may run on (the
    /// default of hy4f-image's hook would follow them), with its own pool of buffers. The check runs
    /// under more than one core set (taskset): the line it prints names the cores it saw.
    #[test]
    fn the_image_hook_limit_is_16_whatever_the_cores() {
        let dir = vision_fixtures::vision_checkpoint(&vision_fixtures::scratch("hook-limit"));
        let weights = WeightsInfo::open(&dir).unwrap();
        let hook = image_hook(&Backend::profile(&weights).unwrap(), &weights).unwrap();
        let cores = std::thread::available_parallelism().map_or(0, std::num::NonZeroUsize::get);
        eprintln!(
            "IMAGE_HOOK_LIMIT limit={} cores={cores} default_would_be={} pool_cap={}",
            hook.limit().limit(),
            hy4f_image::limit::FifoSemaphore::default_limit(),
            hook.buffers().cap()
        );
        assert_eq!(IMAGE_PREPROCESS_LIMIT, 16);
        assert_eq!(hook.limit().limit(), 16);
        assert_eq!(hook.buffers().cap(), hy4f_image::POOL_BUFFERS);
    }

    /// The backend's image hook (`ModelBackend::image_preprocessor`) is hy4f-image's hook: built from
    /// a checkpoint with the image path and the profile's vision; `Some(Err)` naming what is
    /// missing otherwise, never `None`.
    #[test]
    fn the_image_hook_is_built_or_refused_by_name_and_never_none() {
        let dir = vision_fixtures::vision_checkpoint(&vision_fixtures::scratch("hook-checkpoint"));
        let weights = WeightsInfo::open(&dir).unwrap();
        let with = Backend::profile(&weights).unwrap();
        let hook = match <Backend as ModelBackend>::image_preprocessor(&with, &weights) {
            Some(Ok(hook)) => hook,
            Some(Err(e)) => panic!("refused: {e:#}"),
            None => panic!("no hook"),
        };
        let png = vision_fixtures::png_rgb(96, 64);
        let prompt = vec![5, hy4f_image::IMAGE_START_TOKEN_ID, hy4f_image::IMAGE_TOKEN_ID, hy4f_image::IMAGE_END_TOKEN_ID, 6];
        let images = vec![hy4f_image::ImageBytes { bytes: png, media_type: Some("image/png".into()) }];
        let (ids, mm) = hook.expand(prompt, images).unwrap();
        // What the hook makes is what submit takes.
        let image = admissible(&request(ids, mm), &caps(true)).unwrap().unwrap();
        assert_eq!((image.layout.height, image.layout.width, image.layout.pads()), (64, 96, 8));
        // A profile without the vision section, and a checkpoint without the image path.
        match <Backend as ModelBackend>::image_preprocessor(&profile_with(&weights, false).unwrap(), &weights) {
            Some(Err(e)) => assert!(format!("{e:#}").contains("no vision section"), "{e:#}"),
            Some(Ok(_)) => panic!("built without the profile's vision"),
            None => panic!("None would make the front build its built-in pipeline"),
        }
        match <Backend as ModelBackend>::image_preprocessor(&Backend::profile(&fixture()).unwrap(), &fixture()) {
            Some(Err(e)) => assert!(format!("{e:#}").contains("processor_config.json"), "{e:#}"),
            Some(Ok(_)) => panic!("built from a text-only checkpoint"),
            None => panic!("None would make the front build its built-in pipeline"),
        }
    }

    /// A request as hy4f-image's hook steps make it (a synthetic 120 x 70 PNG, resized to 128 x 64:
    /// 32 patches, 2 rows of 5 pads) is admitted; its bytes reach the submission without a copy.
    #[test]
    fn an_image_request_from_the_hook_is_admitted_without_a_copy() {
        let (ids, mm) = vision_fixtures::image_request(120, 70);
        assert_eq!(mm.shape, vec![64, 128, 3]);
        let req = request(ids.clone(), vec![mm.clone()]);
        let image = admissible(&req, &caps(true)).unwrap().expect("the image");
        assert!(Arc::ptr_eq(&image.rgb, &req.mm[0].data), "the bytes are shared, not copied");
        assert_eq!(image.layout, serve_vision::ImageLayout { height: 64, width: 128, begin: 2, end: 2 + 10 + 2 });
        assert_eq!((image.layout.patches(), image.hash.as_str()), (32, mm.hash.as_str()));
        assert_eq!(ids.len(), 6 - 1 + 10);
        // A text request has none.
        assert!(admissible(&request(vec![1; 8], Vec::new()), &caps(true)).unwrap().is_none());
        assert!(admissible(&request(vec![1; 8], Vec::new()), &caps(false)).unwrap().is_none());
    }

    /// Every refusal of an image is `Reject::Invalid` (HTTP 400) with a short message.
    #[test]
    fn malformed_or_unwanted_images_are_refused_with_400() {
        let (ids, mm) = vision_fixtures::image_request(96, 64);
        let with = |m: MmInput| request(ids.clone(), vec![m]);
        // Image input off: refused whatever the image, before the count.
        assert_eq!(refusal(&with(mm.clone()), false), VISION_OFF);
        assert_eq!(VISION_OFF, "image input is turned off on this server ([scheduler] vision = false)");
        assert_eq!(refusal(&request(ids.clone(), vec![mm.clone(), mm.clone()]), false), VISION_OFF);
        // More than one image (vLLM's message).
        assert_eq!(
            refusal(&request(ids.clone(), vec![mm.clone(), mm.clone()]), true),
            "At most 1 image(s) may be provided in one prompt."
        );
        // Not hy4f's MmInput layout.
        let mut m = mm.clone();
        m.dtype = MmDtype::F32;
        assert_eq!(refusal(&with(m), true), "the image must be uint8 RGB");
        for shape in [vec![64, 96], vec![64, 96, 4], vec![1, 64, 96, 3]] {
            let mut m = mm.clone();
            m.shape = shape;
            assert_eq!(refusal(&with(m), true), "the image shape must be [height, width, 3]");
        }
        let mut m = mm.clone();
        m.data = Arc::new(m.data[1..].to_vec());
        assert_eq!(refusal(&with(m), true), format!("the image has {} bytes, a 96x64 RGB image has {}", 64 * 96 * 3 - 1, 64 * 96 * 3));
        for hash in ["AB".repeat(32), "ab".repeat(31), "zz".repeat(32)] {
            let mut m = mm.clone();
            m.hash = hash;
            assert_eq!(refusal(&with(m), true), "the image hash must be 64 lowercase hex digits");
        }
        // A layout the prompt does not have: the range moved, a size whose pads differ, the
        // image without its span (a text prompt), pads outside the span.
        let mut m = mm.clone();
        m.token_range = m.token_range.start + 1..m.token_range.end;
        assert!(refusal(&with(m), true).contains("is not the image start token"));
        let mut m = mm.clone();
        m.shape = vec![96, 96, 3];
        m.data = Arc::new(vec![0; 96 * 96 * 3]);
        assert!(refusal(&with(m), true).contains("is not the image start token"));
        assert!(refusal(&request(vec![1; 16], vec![mm.clone()]), true).contains("is not the image start token"));
        let mut extra = ids.clone();
        extra[0] = hy4f_image::IMAGE_TOKEN_ID;
        assert!(refusal(&request(extra, vec![mm.clone()]), true).contains("outside the image's token range"));
        let mut m = mm.clone();
        m.shape = vec![60, 96, 3];
        m.data = Arc::new(vec![0; 60 * 96 * 3]);
        assert!(refusal(&with(m), true).contains("multiple of 32"));
        // The accepted one, for contrast.
        assert!(admissible(&with(mm), &caps(true)).unwrap().is_some());
    }
}

#[cfg(test)]
mod rank_cache_tests;
