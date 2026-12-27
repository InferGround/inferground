//! Serving adapter of one DSV41F rank: one `inferground worker` process per GPU.
//!
//! `ServeRank` owns the model, the batched engine, the native sampler, the
//! DP8 group votes and the rank-local `DecodeScheduler`, and runs one
//! lockstep scheduling point per `step()`: the body of the closed-loop driver
//! (`closed_loop_batch_probe.rs` `CycleRuntime::run_cycle`) for the official
//! configuration only (packed prefill with YOCO truncation, continuous
//! batching, verify and placeholder graphs, and DSpark nextn 5 with model
//! drafts; with `DS41F_R11_NEXTN=0` the decode step is the plain sampled
//! graph of the frozen engine, which is how speculative decoding is switched off).
//! Requests arrive through `submit` instead of a plan file; there is no
//! ledger, oracle or report.
//!
//! The `dsv41f-serve` crate wraps this type in its `RankEngine` trait.
//!
//! Pending on the engine's variable-length work: the scheduler accepts the
//! frozen engine's prompt lengths and outputs up to 1024 only, and has no abort, so a
//! cancelled or stopped request keeps its slot until its own length is
//! reached (its tokens are dropped by the serve loop).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::time::Duration;

use super::batch_decode::{
    reserve_prefix_cache, set_r11_yoco_election, yoco_producer_only, BatchDecodeRequest, DraftRequest, NativeDecodeBatch,
    PackedPrefillProgress, PackedPrefillRequest, DSPARK_BLOCK, DSPARK_PLACEHOLDER_DRAFT, R11_PLACEHOLDER_REQUEST,
};
use super::decode_group_votes::{GroupVotes, Vote};
use super::batch_decode::decode_batch_graph_profile::ReplayDurations;
use super::decode_native_sampler::{NativeSampler, SamplingRow, BITMASK_WORDS, VOCAB};
use super::dspark_reject::{
    accepted as accepted_drafts, acceptance, draft_params, Acceptance, DraftSource, RejectPlan, RequestRows,
};
pub use super::decode_native_sampler::LaunchStage;
/// Per-request sampling parameters of [`ServeRank::submit`].
pub use super::decode_native_sampler::RowParams;
use super::decode_scheduler::{
    r11_continuous, r11_nextn, r11_yoco_keep, Aborted, DecodeScheduler, PrefillShortfall, Work,
};
use super::generation_sequence_probe::closed_loop_batch_probe::{decode_vote, expert_replace_round, next_phase};
use super::{prepare_generation_model, GenerationModel};

/// A rank's prefill dispatches by shortfall class (`DecodeScheduler::prefill_shortfall`): rows at
/// the cap, then classes a (no prefill left), b (a long prompt held back), c (a row cap) and d
/// (anything else). Host-side step log diagnostics.
#[derive(Debug, Default, PartialEq, Eq)]
struct ShortfallTally([u64; 5]);

impl ShortfallTally {
    /// Count `shortfall` and return its step log fields: the dispatch's rows cap, reason and class,
    /// and the rank's counts so far.
    fn fields(&mut self, shortfall: PrefillShortfall) -> String {
        let class = shortfall.why.class();
        let index = ["full", "a", "b", "c", "d"].iter().position(|c| *c == class).expect("a known class");
        self.0[index] += 1;
        let [full, a, b, c, d] = self.0;
        format!(
            " pf_cap={} pf_why={} pf_class={class} pf_seen=full:{full},a:{a},b:{b},c:{c},d:{d}",
            shortfall.cap,
            shortfall.why.label()
        )
    }
}

/// Ranks of the DP8 group.
const RANKS: usize = 8;
/// The warm-up's requests as (count, output tokens): longer outputs last longer, so the running
/// count falls 32, 24, 16, 8, 4, 2, 1, each count lasting 16 tokens (at least three verify steps);
/// the last request runs 8 tokens longer per rank number, so the ranks finish one after another.
const WARMUP_LADDER: [(usize, u32); 7] = [(8, 16), (8, 32), (8, 48), (4, 64), (2, 80), (1, 96), (1, 112)];
/// Request ids of the start-up warm-up (`ServeRank::warm_up`), above any id the frontend hands out.
const WARMUP_RID_BASE: u64 = u64::MAX - (1 << 20);
/// Group-vote timeout (same as the closed-loop driver).
const GROUP_TIMEOUT: Duration = Duration::from_secs(120);
/// Physical KV block capacity the closed-loop driver uses as its watermark
/// reference (`FROZEN_REFERENCE_MIN_BLOCKS`); replaced by the real pool size
/// with the global page pool.
const KV_WATERMARK_BLOCKS: usize = 968_380;
/// The index chunk probe (`DS41F_INDEX_CHUNK_PROBE`, diagnostics) can run in this build: the
/// CUDA memory backend and the vendor entries are compiled in. The engine build asserts it.
pub const INDEX_CHUNK_PROBE_DEVICE_BUILD: bool = crate::model40::index_chunk_probe::DEVICE_BUILD;

/// What a rank needs to open the engine.
#[derive(Debug, Clone)]
pub struct ServeRankConfig {
    /// Official weights directory.
    pub weights: PathBuf,
    /// This rank (also `DS41F_RANK`).
    pub rank: u16,
    /// Slots of the rank (32 in the official configuration).
    pub width: usize,
    /// Per-slot context capacity (prompt plus output).
    pub max_context: usize,
    /// Job-unique name of the DP8 vote group (all ranks pass the same).
    pub vote_group: String,
    /// Prefix cache: the cache pages and snapshot slots the engine reserves
    /// before it sizes its KV arena (`None`: no prefix cache).
    pub prefix_cache: Option<PrefixCacheSize>,
}

/// Prefix cache: cache pages of 128 tokens and snapshot slots of one rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixCacheSize {
    pub pages: usize,
    pub state_slots: usize,
}

/// Prefix cache: what the engine allocated, with the device bytes of one page (every KV
/// source layer's main-KV and index-K block) and of one snapshot slot (the producer rings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixCacheLayout {
    pub pages: usize,
    pub state_slots: usize,
    pub page_bytes: usize,
    pub state_slot_bytes: usize,
}

/// Prefix cache: what the rank's cache index gives a new request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CacheAdmission {
    /// Leading prompt tokens served from the cache (a multiple of 128; 0 on a miss).
    pub hit: usize,
    /// The cache pages holding `[0, hit)` and the snapshot slot taken at `hit`.
    pub pages: Vec<u32>,
    pub state_slot: Option<u32>,
    /// Where the request's prefill ends a chunk so that it can be captured (a multiple of
    /// 128 past the hit and before the tail), or `None`.
    pub snapshot_point: Option<usize>,
    /// Where the cache's full KV match ends without a snapshot to resume from (a multiple of
    /// 128 past the hit and before `snapshot_point`), or `None`: with
    /// `DS41F_CACHE_BRANCH_SNAPSHOT` the request is captured there as well (see
    /// [`branch_point_of`]).
    pub branch_point: Option<usize>,
}

/// `DS41F_CACHE_BRANCH_SNAPSHOT` (`[scheduler] cache_branch_snapshot`): capture a request's
/// prompt at the cache's branch point as well as at its last page boundary before the tail, as
/// upstream tracks a hybrid model's state at `mamba_branching_seqlen` besides the prompt's own
/// end: the next prompt that shares that prefix (another conversation's turn with the same
/// system and tool prefix) hits it instead of none, and the conversation's own next turn still
/// hits the whole prompt. Off by default.
fn branch_snapshot() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| branch_snapshot_from(std::env::var("DS41F_CACHE_BRANCH_SNAPSHOT").ok().as_deref()))
}

fn branch_snapshot_from(value: Option<&str>) -> bool {
    match value {
        None | Some("") | Some("0") | Some("false") => false,
        Some("1") | Some("true") => true,
        Some(other) => panic!("DS41F_CACHE_BRANCH_SNAPSHOT must be 0 or 1, got {other:?}"),
    }
}

/// The extra capture point of an admitted text request: the branch point when `branch` is on
/// (the index reports one only before the request's own snapshot point).
fn branch_point_of(admission: &CacheAdmission, branch: bool) -> Option<usize> {
    admission.branch_point.filter(|&point| branch && admission.snapshot_point.is_some_and(|end| point < end))
}

/// Prefix cache: where a capture at `point` writes (`point / 128` cache pages, the hit's
/// pages first, and a snapshot slot).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheCapture {
    pub point: usize,
    pub pages: Vec<u32>,
    /// The pages before `hit / 128` are the tree's, which holds those tokens already (they came
    /// from them, or they are another request's of the same tokens): the engine copies only the
    /// slot's pages `[hit, point)`.
    pub hit: usize,
    pub state_slot: u32,
}

/// Prefix cache: the rank's cache index (the radix tree and the free lists of the cache
/// pages and snapshot slots), kept by the serving crate; the device copies are the engine's.
/// Every call comes from the worker's step thread.
pub trait PrefixIndex {
    /// Match a new request's prompt within its namespace; a hit stays locked until `finish`.
    fn admit(&mut self, rid: u64, prompt: &[u32], salt: Option<&str>) -> Result<CacheAdmission, String>;
    /// The request reached its snapshot point: where to copy it (`None`: not cached).
    fn reserve_capture(&mut self, rid: u64, point: usize) -> Result<Option<CacheCapture>, String>;
    /// The engine could not run the reserved capture: give its pages and slot back.
    fn abandon_capture(&mut self, rid: u64) -> Result<(), String>;
    /// The engine queued the reserved capture: it enters the tree now, while the request still
    /// decodes (a request with the same prefix hits from here on), and the request's locks go.
    fn commit_capture(&mut self, rid: u64) -> Result<(), String>;
    /// Branch point: the request's capture at `branch` was committed; reserve its next capture
    /// at `point` (its own snapshot point) on top of the tree's prefix there, matched again (it
    /// may hold another request's pages of that prefix). The engine copies only `[branch,
    /// point)` into it ([`CacheCapture::pages`] past `branch / 128`). `None`: not cached past
    /// the branch point. Committed or abandoned as a capture from `reserve_capture`.
    fn reserve_continued(&mut self, rid: u64, prompt: &[u32], branch: usize, point: usize)
        -> Result<Option<CacheCapture>, String> {
        let _ = (rid, prompt, branch, point);
        Ok(None)
    }
    /// The request left the rank (finished, stopped or failed): what it still holds is released
    /// (a capture is committed when it is queued). Idempotent.
    fn finish(&mut self, rid: u64) -> Result<(), String>;
    /// Drop every cached prefix no request holds (`/flush_cache`, on an idle rank).
    fn flush(&mut self) -> Result<(), String>;
    /// Generated tokens: the request is ending with `tokens` (its prompt and committed output
    /// up to a 128-aligned point the engine staged) to cache; where the engine copies them
    /// (`tokens.len() / 128` cache pages and a snapshot slot), `None`: not cached. Called before
    /// [`finish`](Self::finish).
    fn reserve_generated(&mut self, rid: u64, tokens: &[u32]) -> Result<Option<CacheCapture>, String> {
        let _ = (rid, tokens);
        Ok(None)
    }
    /// The engine queued the reserved generated-token capture: it enters the tree.
    fn commit_generated(&mut self, rid: u64) -> Result<(), String> {
        let _ = rid;
        Ok(())
    }
    /// The engine could not run it: its pages and slot go back.
    fn abandon_generated(&mut self, rid: u64) -> Result<(), String> {
        let _ = rid;
        Ok(())
    }
    /// Retire finished host-tier copies; called at every scheduling point, and on an idle rank
    /// while [`copies_in_flight`](Self::copies_in_flight) is not 0. A device-only index has
    /// nothing to retire.
    fn tick(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// Host-tier and disk copies not yet retired.
    fn copies_in_flight(&self) -> usize {
        0
    }
    /// `flush` per tier: the device tier, the host tier, or both. An error starting with `busy`
    /// means copies were still in flight (the front end asks again).
    fn flush_tiers(&mut self, device: bool, host: bool) -> Result<(), String> {
        if host {
            return Err("this prefix cache has no host tier".into());
        }
        if device { self.flush() } else { Ok(()) }
    }
    /// Cumulative counters for `/metrics`.
    fn counters(&self) -> PrefixCacheCounters {
        PrefixCacheCounters::default()
    }
}

/// Cumulative prefix-cache counters of one rank (`PrefixIndex::counters`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCacheCounters {
    /// Prompt tokens looked up: each request's whole prompt, once.
    pub queried_tokens: u64,
    /// Prompt tokens served from the device tier.
    pub device_hit_tokens: u64,
    /// Prompt tokens hit on the host tier and loaded back.
    pub host_hit_tokens: u64,
    /// Tokens written through to the host tier, and their bytes.
    pub host_backup_tokens: u64,
    pub host_backup_bytes: u64,
    /// Bytes loaded back from the host tier.
    pub host_load_back_bytes: u64,
    /// Tokens prefetched from the disk tier into the host tier.
    pub disk_prefetched_tokens: u64,
    /// Tokens found on the disk tier that a prefetch could not load.
    pub disk_prefetch_unfulfilled_tokens: u64,
    /// Pages written to the disk tier.
    pub disk_backup_pages: u64,
}

/// Per-dispatch counters of `DS41F_SERVE_STEP_LOG`, and the allocation pool's counters at the
/// previous line (the line reports their difference: requests, driver allocations, releases to
/// the driver past the ceiling).
#[derive(Default)]
struct StepLog {
    installs: u32,
    install_ns: u128,
    captures: u32,
    capture_ns: u128,
    /// The serving loop's wait for this step's grammar masks (`note_mask_wait`).
    mask_wait_ns: u128,
    pool: crate::allocpool::PoolStats,
    /// The verify rows of the dispatch (`ServeRank::verify`).
    verify: VerifyTally,
    /// The dispatch's wait for a draft step's readback (`ServeRank::settle_draft`), if it read one.
    draft_read_ns: Option<u128>,
    /// KV memory host work ([`crate::kv_arena::HostCost`]): the thread's totals when this step's
    /// record began, and what its hit installs, prefix captures and finished requests' captures
    /// added. [`StepLog::cost_fields`] logs those three and the step's whole.
    cost_at_start: crate::kv_arena::HostCost,
    cost_install: crate::kv_arena::HostCost,
    cost_capture: crate::kv_arena::HostCost,
    cost_retire: crate::kv_arena::HostCost,
}

impl StepLog {
    fn new(pool: crate::allocpool::PoolStats) -> Self {
        Self { pool, cost_at_start: crate::kv_arena::host_cost(), ..Self::default() }
    }

    /// ` ins_*`, ` cap_*`, ` ret_*` and ` kv_*` (the whole step, decode-time growth included) for
    /// each part that did any KV memory work: chunks mapped and the time of mapping (`map_us`,
    /// reclaims included), reclaims and their time, copy submissions, their entries and time.
    fn cost_fields(&self) -> String {
        use std::fmt::Write;
        let whole = crate::kv_arena::host_cost().since(self.cost_at_start);
        let mut out = String::new();
        for (name, cost) in [("ins", self.cost_install), ("cap", self.cost_capture), ("ret", self.cost_retire), ("kv", whole)] {
            if cost.is_zero() {
                continue;
            }
            let _ = write!(
                out,
                " {name}_map_us={} {name}_chunks={} {name}_reclaim_us={} {name}_reclaims={} {name}_copy_us={} \
                 {name}_calls={} {name}_entries={}",
                cost.map_ns / 1000, cost.chunks, cost.reclaim_ns / 1000, cost.reclaims, cost.copy_ns / 1000,
                cost.calls, cost.entries
            );
        }
        out
    }
}

/// A verify dispatch on its `DS41F_SERVE_STEP_LOG` line: the drafts its rows proposed, the
/// tokens they emitted (accepted drafts plus the bonus token, before the output-length cap and
/// stop handling), and how many rows emitted 1, 2, ... tokens; then the rows' context and the
/// host time of the launch's phases ([`VerifyTiming`]).
#[derive(Default)]
struct VerifyTally {
    drafted: usize,
    emitted: usize,
    /// `emitted_rows[n - 1]`: the rows that emitted `n` tokens.
    emitted_rows: Vec<u32>,
    timing: Option<VerifyTiming>,
}

/// One verify launch's context and host wall time, to tell a slow step's host work from its
/// device work: the longest and the summed context of its rows (committed tokens plus the input
/// token), the phases `prep` (drafts, sampling rows, masks, staging), `launch` (the target
/// forward, head and sampler up to the tokens' read-back), `accept` (acceptance and commits) and
/// `draft` (the next draft step's launch), and with `DS41F_R10_BATCH_GRAPH_PROFILE=1` the graph
/// replay's segments (`ReplayDurations::micros`).
#[derive(Clone, Copy, Default)]
struct VerifyTiming {
    ctx_max: usize,
    ctx_sum: usize,
    prep: Duration,
    launch: Duration,
    accept: Duration,
    draft: Duration,
    replay: Option<ReplayDurations>,
}

impl VerifyTally {
    /// Buckets printed at least: one to six tokens (five drafts plus the bonus token).
    const MIN_BUCKETS: usize = 6;

    /// One verify launch: the drafts per row and the emitted count per row.
    fn add(&mut self, drafts: &[usize], counts: &[usize]) {
        self.drafted += drafts.iter().sum::<usize>();
        self.emitted += counts.iter().sum::<usize>();
        for &n in counts.iter().filter(|&&n| n > 0) {
            if self.emitted_rows.len() < n {
                self.emitted_rows.resize(n, 0);
            }
            self.emitted_rows[n - 1] += 1;
        }
    }

    /// ` emitted=E drafted=D emitted_hist=r1,...,r6` (more buckets when a row emitted more),
    /// or nothing when the dispatch verified no row.
    fn fields(&self) -> String {
        if self.emitted_rows.is_empty() {
            return String::new();
        }
        let buckets = self.emitted_rows.len().max(Self::MIN_BUCKETS);
        let hist: Vec<String> =
            (0..buckets).map(|i| self.emitted_rows.get(i).copied().unwrap_or(0).to_string()).collect();
        let mut out = format!(" emitted={} drafted={} emitted_hist={}", self.emitted, self.drafted, hist.join(","));
        if let Some(t) = &self.timing {
            out += &format!(
                " ctx_max={} ctx_sum={} prep_us={} launch_us={} accept_us={} draft_us={}",
                t.ctx_max, t.ctx_sum, t.prep.as_micros(), t.launch.as_micros(), t.accept.as_micros(), t.draft.as_micros()
            );
            if let Some(replay) = &t.replay {
                out += &format!(" replay_us={}", replay.micros());
            }
        }
        out
    }
}

/// A request's prefix-cache state on this rank.
struct CachePlan {
    hit: usize,
    pages: Vec<u32>,
    state_slot: Option<u32>,
    snapshot_point: Option<usize>,
    /// The branch point still to capture (before `snapshot_point`), or `None`.
    branch_point: Option<usize>,
    /// The branch point whose capture entered the tree: the capture at `snapshot_point` then
    /// continues from it (`PrefixIndex::reserve_continued`).
    continued_from: Option<usize>,
    /// The hit was copied into the request's slot (before its first prefill row).
    installed: bool,
    /// The snapshot point was handled (captured, or refused by the index or the engine).
    captured: bool,
}

/// One scheduling point's results for this rank.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ServeStep {
    /// New tokens per request id, in order.
    pub emitted: Vec<(u64, Vec<u32>)>,
    /// Requests that reached their length in this step.
    pub retired: Vec<u64>,
    /// Logprobs of `emitted`, one per token, for requests that asked (L1).
    pub logprobs: Vec<(u64, Vec<TokenLogprobs>)>,
    /// Requests this step could not serve, with the reason (their logit processors could not
    /// be planned): nothing of this step is reported for them and they are retired after the
    /// commit, without failing the rank.
    pub failed: Vec<(u64, String)>,
}

/// The frontend's grammar masks of one constrained request for a two-phase
/// step: `rows[i]` is the vocabulary bitmap after its first `i` draft
/// tokens (bit set = allowed), for `i` in `0..=legal_draft`. `accepted` false:
/// the frontend ended the request; nothing of this step is reported for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestMask {
    pub rows: Vec<Vec<u32>>,
    pub accepted: bool,
}

/// What the planned dispatch of a two-phase step runs.
enum Planned {
    Prefill,
    Placeholder,
    Sampled,
    Verify,
}

/// A dispatch planned (votes taken) but not run yet.
struct PendingStep {
    dispatch: super::decode_scheduler::Dispatch,
    planned: Planned,
}

/// `DS41F_GRAMMAR_OVERLAP` (default on): a verify step with constrained rows enqueues its
/// forward and head before it waits for the frontend's grammar masks, which it then applies
/// before sampling ([`ServeRank::step_finish_late`]), so the wait overlaps the device. `0`: the
/// step waits for the masks first and then launches (the same tokens, bit for bit).
pub fn grammar_overlap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("DS41F_GRAMMAR_OVERLAP").as_deref() {
        Ok("0") => false,
        Err(_) | Ok("1") => true,
        Ok(other) => panic!("DS41F_GRAMMAR_OVERLAP must be 0 or 1, got {other}"),
    })
}

/// `DS41F_HOSTGAP_VERIFY_IDS_IN_PLACE` (default on): a verify step appends each row's drafts to
/// its request's ids in place for the launch and truncates them right after it, instead of
/// handing the engine a copy of the whole context per row. `0`: the per-row copy.
pub const VERIFY_IDS_IN_PLACE_ENV: &str = "DS41F_HOSTGAP_VERIFY_IDS_IN_PLACE";

/// `DS41F_HOSTGAP_DEFER_DRAFT_READ` (default on): a decode dispatch only launches its draft step
/// and the drafts are read back when the next dispatch starts ([`ServeRank::settle_draft`]), so
/// the commit, the serving loop and the next step's votes and plan run while the draft runs on
/// the device. A step whose constrained verify rows send their drafts to the frontend reads them
/// back in `step_begin`, and an idle group reads back what is left. `0`: the readback follows
/// the launch.
pub const DEFER_DRAFT_READ_ENV: &str = "DS41F_HOSTGAP_DEFER_DRAFT_READ";

/// Whether a planned dispatch reads a deferred draft step back in `step_begin` rather than when
/// it starts: a verify whose constrained rows send their drafts to the frontend there.
fn settles_in_begin(work: &Work, planned: &Planned, grammar: impl Fn(usize) -> bool) -> bool {
    match (work, planned) {
        (Work::Decode { rows, .. }, Planned::Verify) => rows.iter().any(|row| grammar(row.request)),
        _ => false,
    }
}

/// The drafts of a draft step to the requests it ran for (`owners`, in draft-request order); a
/// request that left meanwhile (finished or stopped) is skipped. `generation`: the draft
/// launch's, with sampled drafts (each request's draft logprobs are then its index's rows).
fn hand_out_drafts(
    requests: &mut BTreeMap<usize, Request>,
    owners: Vec<usize>,
    drafted: Vec<[usize; DSPARK_BLOCK]>,
    generation: Option<u64>,
) {
    for (index, (owner, draft)) in owners.into_iter().zip(drafted).enumerate() {
        if let Some(request) = requests.get_mut(&owner) {
            request.drafts = Some(draft);
            request.draft_source = generation.map(|generation| DraftSource { generation, index });
        }
    }
}

/// Verify contexts in place: `drafts[r]` appended to the ids of request `owners[r]`. Returns
/// each request's committed length for [`remove_drafts`].
fn append_drafts(requests: &mut BTreeMap<usize, Request>, owners: &[usize], drafts: &[Vec<usize>]) -> Vec<usize> {
    owners
        .iter()
        .zip(drafts)
        .map(|(owner, draft)| {
            let ids = &mut requests.get_mut(owner).expect("planned request").ids;
            let committed = ids.len();
            ids.extend_from_slice(draft);
            committed
        })
        .collect()
}

/// Undo [`append_drafts`]: each request's ids back to its committed length (requests it did not
/// extend, `committed` empty, are left as they are).
fn remove_drafts(requests: &mut BTreeMap<usize, Request>, owners: &[usize], committed: &[usize]) {
    for (owner, &len) in owners.iter().zip(committed) {
        if let Some(request) = requests.get_mut(owner) {
            request.ids.truncate(len);
        }
    }
}

/// One launch row as [`select_mask_rows`] sees it: its request's index, its mask row (draft
/// position), the request id, and whether the request is constrained.
#[derive(Debug, Clone, Copy)]
struct MaskKey {
    index: usize,
    row: usize,
    rid: u64,
    grammar: bool,
}

/// The mask of each launch row (`ServeRank::mask_rows`), and the requests whose masks cannot be
/// used, with the reason.
fn select_mask_rows<'m>(
    keys: &[MaskKey],
    masks: &'m HashMap<u64, RequestMask>,
) -> (Vec<Option<&'m [u32]>>, Vec<(usize, String)>) {
    let mut failed: Vec<(usize, String)> = Vec::new();
    let mut out = Vec::with_capacity(keys.len());
    for key in keys {
        if !key.grammar || failed.iter().any(|(f, _)| *f == key.index) {
            out.push(None);
            continue;
        }
        let row = match masks.get(&key.rid) {
            None => Err(format!("no grammar mask for request {}", key.rid)),
            Some(mask) => match mask.rows.get(key.row) {
                None => Ok(None),
                Some(row) if row.len() != BITMASK_WORDS => Err(format!("a grammar mask row must hold {BITMASK_WORDS} words")),
                Some(row) if !mask_allows_any(row) => Err("a grammar mask row allows no token".to_string()),
                Some(row) => Ok(Some(row.as_slice())),
            },
        };
        match row {
            Ok(row) => out.push(row),
            Err(reason) => {
                failed.push((key.index, format!("grammar: {reason}")));
                out.push(None);
            }
        }
    }
    // Rows of a failed request staged before its failure was seen run unmasked too.
    for (row, key) in out.iter_mut().zip(keys) {
        if failed.iter().any(|(f, _)| *f == key.index) {
            *row = None;
        }
    }
    (out, failed)
}

/// The bitmask of one launch's rows (`set_token_bitmask`): the rows that carry
/// a mask and one bitmap per launch row (unmasked rows zero, unused), `None`
/// when no row has a mask.
fn launch_bitmask(rows: &[Option<&[u32]>]) -> Option<(Vec<usize>, Vec<u32>)> {
    let words = rows.iter().flatten().map(|m| m.len()).next()?;
    let mut indices = Vec::new();
    let mut bits = vec![0u32; rows.len() * words];
    for (i, mask) in rows.iter().enumerate() {
        if let Some(mask) = mask {
            indices.push(i);
            bits[i * words..(i + 1) * words].copy_from_slice(mask);
        }
    }
    Some((indices, bits))
}

/// One emitted token's logprob and its top alternatives (the device
/// sampler's `RowLogprobs`).
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprobs {
    pub token: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

/// SGLang's logit processors of one request (SGLang 0.5.22 semantics):
/// frequency / presence / repetition penalties over the request's output tokens, OpenAI
/// `logit_bias`, and `min_p`.
#[derive(Debug, Clone, PartialEq)]
pub struct LogitProcessing {
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    /// Multiplicative; 1.0 = off.
    pub repetition_penalty: f32,
    pub logit_bias: Vec<(u32, f32)>,
    pub min_p: f32,
}

impl LogitProcessing {
    pub const NONE: Self =
        Self { frequency_penalty: 0.0, presence_penalty: 0.0, repetition_penalty: 1.0, logit_bias: Vec::new(), min_p: 0.0 };

    pub fn penalized(&self) -> bool {
        self.frequency_penalty != 0.0 || self.presence_penalty != 0.0 || self.repetition_penalty != 1.0
    }

    pub fn is_none(&self) -> bool {
        !self.penalized() && self.logit_bias.is_empty() && self.min_p <= 0.0
    }
}

/// One output token to record in a penalty slot (`Penalties::accumulate`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PenaltyRecord {
    pub slot: i32,
    pub token: i32,
    pub frequency: f32,
    pub presence: f32,
    pub repetition: f32,
}

/// A launch row sampled through the min-p path (FlashInfer: softmax at the row's temperature,
/// top-k and top-p renormalization, `min_p_sampling_from_probs`) instead of DeepInfer's kernel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MinPRow {
    pub row: usize,
    pub min_p: f32,
    pub temperature: f32,
    /// The vocabulary when the request has no top-k.
    pub top_k: i32,
    pub top_p: f32,
    pub seed: u64,
    /// Position of the token the row produces (the Philox offset).
    pub position: u64,
}

/// The processors of one target launch, in SGLang's order: penalty slots cleared and fed the
/// output tokens committed since the last launch, then applied to every row of their request
/// (one state for all verify rows, SGLang's speculative "relaxed" penalties); the grammar
/// bitmask; the logit bias of every row; min-p rows re-sampled after DeepInfer's kernel. Unlike
/// SGLang 0.5.22, whose EAGLE verify skips min-p (only its non-speculative sampler applies it),
/// min-p applies to verify rows too: V4.1F verifies every step, so
/// SGLang's rule would apply a request's min_p to its first token only; the drafts are
/// deterministic proposals and each target row is sampled on its own, so a verify row
/// takes the same min-p path as any other row, as the Pro serve does.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LaunchPlan {
    /// Penalty slot of each launch row (-1: none); empty when no row is penalized.
    pub slot_of_row: Vec<i32>,
    pub resets: Vec<i32>,
    pub records: Vec<PenaltyRecord>,
    /// `(row, token, value)`.
    pub biases: Vec<(i32, i32, f32)>,
    pub min_p: Vec<MinPRow>,
}

impl LaunchPlan {
    pub fn is_empty(&self) -> bool {
        self.slot_of_row.is_empty() && self.biases.is_empty() && self.min_p.is_empty()
    }

    /// The plan for the `rows` rows the sampler launches. The plan covers the launch's real
    /// rows (every request's k + 1 verify rows); the engine pads a verify launch to its bucket
    /// with copies of row 0 (one real row in a launch of six), and checks that the padding
    /// rows sample row 0's token, so each padding row gets row 0's penalty slot, logit bias and
    /// min-p draw (same seed and position as row 0, hence the same token). A plan longer than
    /// its launch is an error.
    pub fn padded(&self, rows: usize) -> Result<LaunchPlan, String> {
        let real = self.slot_of_row.len().max(self.rows_used());
        if real > rows {
            return Err(format!("a logit-processing plan of {real} rows for a launch of {rows}"));
        }
        let mut plan = self.clone();
        if let Some(&first) = self.slot_of_row.first() {
            plan.slot_of_row.resize(rows, first);
        }
        let real = real.max(1);
        let row0_bias: Vec<_> = self.biases.iter().filter(|b| b.0 == 0).copied().collect();
        let row0_min_p = self.min_p.iter().find(|m| m.row == 0).copied();
        for row in real..rows {
            plan.biases.extend(row0_bias.iter().map(|&(_, token, value)| (row as i32, token, value)));
            if let Some(m) = row0_min_p {
                plan.min_p.push(MinPRow { row, ..m });
            }
        }
        Ok(plan)
    }

    /// One past the highest row any part of the plan names.
    fn rows_used(&self) -> usize {
        let bias = self.biases.iter().map(|b| b.0 as usize + 1).max().unwrap_or(0);
        let min_p = self.min_p.iter().map(|m| m.row + 1).max().unwrap_or(0);
        bias.max(min_p)
    }
}

/// The device side of the processors: dsv41f-serve's implementation on the shared sampling
/// kernels (`dsv41f-sampling-cuda`). It owns `slots` penalty slots.
pub trait LogitDevice {
    fn slots(&self) -> usize;
    fn stage(&mut self, plan: LaunchPlan) -> Result<Box<dyn LaunchStage>, String>;
}

/// What a launch row produces: a prompt's first token (no penalties yet), a plain sampled
/// token, or a verify row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LaunchKind {
    Prompt,
    Sampled,
    Verify,
}

/// Rank load for DP routing.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ServeLoad {
    pub running: u32,
    pub queued: u32,
    pub kv_blocks: u64,
    /// The on-demand KV arena in chunks: `(total, free)`; `None` with the static
    /// per-slot layout (capacity is then the free slots).
    pub kv_chunks: Option<(u64, u64)>,
    /// The same arena in 128-token pages: `(total, free)`.
    pub kv_pages: Option<(u64, u64)>,
}

/// One image of a request (the backend's `MmInput`): its expanded span in the prompt and the
/// pixels the front end delivered for it. The engine's production vision tower
/// (`DS41F_P4_IMAGES=1`) encodes it during the packed prefill that covers the span.
#[derive(Debug, Clone)]
pub struct ServeImage {
    /// First prompt row of the span (`MmInput.token_range.start`).
    pub start: usize,
    /// Rows of the span, start and end markers included (`token_range` length).
    pub span: usize,
    /// HWC u8 RGB at the delivered size.
    pub rgb: std::sync::Arc<Vec<u8>>,
    /// Delivered size (`MmInput.shape[1]`, `shape[0]`).
    pub width: usize,
    pub height: usize,
    /// The source image's `(width, height)` (`MmInput.orig_size`), which the layout was planned from.
    pub source: (usize, usize),
}

/// The checks of a request's images before it is queued: the vision tower is loaded, the
/// pixel buffers match their sizes, the spans are ascending, disjoint and inside the
/// prompt, every span row carries an image id (the first `IMAGE_START_ID`, the others
/// `IMAGE_PAD_ID`) and no image id lies outside a span.
fn check_images(prompt: &[u32], images: &[ServeImage], vision_loaded: bool) -> Result<Vec<std::ops::Range<usize>>, String> {
    use crate::layer0::{IMAGE_PAD_ID, IMAGE_START_ID};
    if !vision_loaded {
        return Err("this engine was started without image input".into());
    }
    let mut spans = Vec::with_capacity(images.len());
    for image in images {
        if image.width == 0 || image.height == 0 || image.rgb.len() != image.width * image.height * 3 {
            return Err(format!("an image's pixels ({} bytes) do not match its size {}x{}x3", image.rgb.len(), image.width, image.height));
        }
        if image.span == 0 {
            return Err("an image span is empty".into());
        }
        spans.push(image.start..image.start + image.span);
    }
    if spans.iter().any(|s| s.end > prompt.len()) || spans.windows(2).any(|w| w[0].end > w[1].start) {
        return Err("image spans must be ascending, disjoint and inside the prompt".into());
    }
    let mut next = spans.iter().peekable();
    for (row, &id) in prompt.iter().enumerate() {
        let id = id as usize;
        while next.peek().is_some_and(|s| s.end <= row) {
            next.next();
        }
        let inside = next.peek().is_some_and(|s| s.start <= row);
        let want = match next.peek() {
            Some(s) if inside && row == s.start => Some(IMAGE_START_ID),
            Some(_) if inside => Some(IMAGE_PAD_ID),
            _ => None,
        };
        match want {
            Some(want) if id != want => return Err(format!("prompt row {row} of an image span carries id {id}, not {want}")),
            None if id == IMAGE_START_ID || id == IMAGE_PAD_ID => return Err(format!("prompt row {row} carries an image id outside every image span")),
            _ => {}
        }
    }
    Ok(spans)
}

struct Request {
    rid: u64,
    /// Prompt then generated tokens (the driver's `ids`).
    ids: Vec<usize>,
    prompt: usize,
    max_new: usize,
    seed: u64,
    /// Temperature / top-p / top-k of the request's target rows.
    params: RowParams,
    /// Top logprobs per token (`None`: no logprobs; `Some(0)`: the chosen
    /// token's only), L1.
    logprobs: Option<u8>,
    /// Sampled under grammar masks: its rows wait for the frontend's
    /// masks in the two-phase step.
    grammar: bool,
    /// The latest DSpark drafts (`None` before the first draft step).
    drafts: Option<[usize; DSPARK_BLOCK]>,
    /// With sampled drafts (`DS41F_DSPARK_REJECT_SAMPLING=1`): the draft launch and index of
    /// `drafts`, whose logprobs rejection sampling reads while that launch's pool holds them.
    draft_source: Option<DraftSource>,
    /// Its logit processors, its penalty slot once it decodes, and how many of its
    /// output tokens that slot has recorded.
    processing: LogitProcessing,
    penalty_slot: Option<usize>,
    penalty_counted: usize,
    /// Prefix cache: `None` without a cache index on the rank.
    cache: Option<CachePlan>,
    /// Prefix cache, generated tokens: the latest 128-aligned point its decode crossed whose
    /// rings the engine staged (`snapshot_generated`); captured when the request ends.
    generated_point: Option<usize>,
}

/// One rank of the serving engine.
pub struct ServeRank {
    rank: u16,
    width: usize,
    max_context: usize,
    model: GenerationModel,
    engine: NativeDecodeBatch,
    /// The graph placeholder, once this rank's real graph is captured.
    placeholder: Option<NativeDecodeBatch>,
    /// The eager placeholder used until then (see `placeholder_decode`).
    placeholder_eager: Option<NativeDecodeBatch>,
    /// Real decode steps this rank has run, and the count at the last graph
    /// placeholder attempt that found no captured real graph yet.
    real_decodes: u64,
    placeholder_graph_tried_at: Option<u64>,
    /// Placeholder steps run eagerly (before the graph placeholder exists); the
    /// serve smoke reads it from the enable line (under eager idle prefill the
    /// placeholder graph may never be captured).
    placeholder_eager_steps: u64,
    /// Whether the whole group had no decode rows at its last decode step.
    group_decode_idle: bool,
    /// The planned dispatch's admission diagnostics (`DS41F_DIAG_ADMISSION=1`, default off):
    /// taken between the plan and the commit, appended to the step log line.
    admit_diag: String,
    /// With the step log: why the planned prefill dispatch's rows fall short of its row cap
    /// (taken between the plan and the commit), and this rank's prefill dispatches so far by
    /// [`ShortfallTally`] class.
    prefill_shortfall: Option<PrefillShortfall>,
    shortfall_tally: ShortfallTally,
    /// Between a dispatch's plan and its commit (the two-phase step of the device mask sampler;
    /// the one-call `step` never leaves it set): cancels then wait in
    /// `pending_aborts` for the commit.
    mid_dispatch: bool,
    pending_aborts: Vec<u64>,
    /// The planned dispatch between `step_begin` and `step_finish`.
    pending: Option<PendingStep>,
    /// [`VERIFY_IDS_IN_PLACE_ENV`], read at open.
    ids_in_place: bool,
    /// [`DEFER_DRAFT_READ_ENV`], read at open, and the requests of the draft step launched at the
    /// end of the last decode dispatch while its drafts are not read back yet.
    defer_draft_read: bool,
    pending_draft: Option<Vec<usize>>,
    prefill_placeholder: Option<NativeDecodeBatch>,
    sampler: NativeSampler,
    /// The logit processors' device side (none: requests with processors are refused) and
    /// the request index holding each penalty slot.
    logit_device: Option<Box<dyn LogitDevice>>,
    penalty_owner: Vec<Option<usize>>,
    /// Requests of the running dispatch whose processors failed to plan, with the reason.
    launch_failures: Vec<(usize, String)>,
    /// Prefix cache: the rank's cache index, once set (`set_prefix_index`).
    prefix_index: Option<Box<dyn PrefixIndex>>,
    /// Diagnostics (`DS41F_SERVE_STEP_LOG=1`, default off): one stderr line per dispatch with
    /// its kind, rows, host time and the prefix cache's installs and captures in it, and on a
    /// verify dispatch the tokens its rows emitted and drafted ([`VerifyTally`]).
    step_log: Option<StepLog>,
    votes: GroupVotes,
    scheduler: DecodeScheduler,
    progress: PackedPrefillProgress,
    requests: BTreeMap<usize, Request>,
    by_rid: BTreeMap<u64, usize>,
    next_index: usize,
    /// The forward's stream, installed for this (the worker's main) thread.
    /// Last field on purpose: fields drop in declaration order, so the engine
    /// and the model release their device work before the stream goes.
    _forward_stream: crate::cudamem::ForwardStream,
}

/// Stop request `index` between dispatches (client cancel, stop string): the scheduler's
/// `abort` may only run after a commit and before the next plan. A waiting
/// request leaves the queue (and the partial prefill of the slot it held is
/// forgotten); a running one is planned no more and its slot is retired by the
/// next decode commit. `None` when the request was unknown, else the slot whose
/// arena pages the caller returns (`NativeDecodeBatch::release_slot`, on-demand KV arena):
/// a partial prefill has mapped some, and a running request is never planned
/// again, so its pages can go back at once.
fn abort_request(scheduler: &mut DecodeScheduler, progress: &mut PackedPrefillProgress, index: usize) -> Option<Option<usize>> {
    match scheduler.abort(index) {
        Aborted::Waiting(slot) => {
            if let Some(slot) = slot {
                progress.forget(slot);
            }
            Some(slot)
        }
        Aborted::Running(slot) => Some(Some(slot)),
        Aborted::Unknown => None,
    }
}

fn require(flag: &str) -> Result<(), String> {
    if std::env::var(flag).as_deref() == Ok("1") {
        Ok(())
    } else {
        Err(format!("the serving adapter runs the official configuration only: {flag}=1 is required"))
    }
}

impl ServeRank {
    /// Load the model, join the EP session and the DP8 vote group, and build
    /// the engine. Every rank of the group calls this concurrently.
    pub fn open(config: &ServeRankConfig) -> Result<Self, String> {
        Self::open_with(config, None)
    }

    /// [`Self::open`] with the device side of the logit processors, made right after
    /// the device prelude and before the model loads, so that its reservation is in use when
    /// the KV arena sizes itself from the free device memory.
    pub fn open_with(
        config: &ServeRankConfig,
        make_logit_device: Option<&dyn Fn() -> Result<Box<dyn LogitDevice>, String>>,
    ) -> Result<Self, String> {
        for flag in [
            "DS41F_R10_BATCH_PACKED_PREFILL",
            "DS41F_R10_BATCH_DIRECT_K",
            "DS41F_R10_NATIVE_DECODE_KV",
            "DS41F_R10_CLOSED_LOOP_GRAPH",
            "DS41F_R10_CLOSED_LOOP_PLACEHOLDER_GRAPH",
            "DS41F_R11_PACKED_PREFILL",
        ] {
            require(flag)?;
        }
        let dspark = r11_nextn() != 0;
        if !r11_continuous() || r11_yoco_keep()? == 0 {
            return Err("the serving adapter needs continuous batching and YOCO truncation".into());
        }
        if dspark && (r11_nextn() != DSPARK_BLOCK || crate::layer0::r11_draft_layers() == 0) {
            return Err("DSpark in the serving adapter needs nextn 5 with model drafts".into());
        }
        if !crate::layer0::head_f32_enabled()? || !crate::layer0::tail_handoff_enabled() {
            return Err("the serving adapter needs the FP32 device head and the trace-free tail handoff".into());
        }
        let ep = crate::model40::ep_config_env("8")?;
        if ep.rank != usize::from(config.rank) || !crate::layer0::session_lifetime_enabled() {
            return Err("the serving adapter needs the matching EP rank and DS41F_EP_SESSION_LIFETIME=1".into());
        }
        let native_engram = crate::native_engram::ModelEngramPaths::from_env()?
            .ok_or("the serving adapter needs the native Engram runtime")?;
        let ids_in_place = super::batch_decode::env_switch_default_on(VERIFY_IDS_IN_PLACE_ENV)?;
        let defer_draft_read = super::batch_decode::env_switch_default_on(DEFER_DRAFT_READ_ENV)?;
        // Checked here, so a bad value stops the start rather than the first draft step.
        let draft_one_upload = super::batch_decode::draft_one_upload()?;
        // The same for the Mega mHC split setting and the first forward.
        let mhc_splits = crate::layer0::mega_mhc_fixed_splits()?;
        eprintln!("{}", crate::layer0::mega_mhc_fixed_splits_line(config.rank, mhc_splits));
        // The serving worker enters through `inferground worker`, not `cli_main`:
        // the same device prelude (rank's GPU, forward stream) before the model loads,
        // without which every entry call refuses.
        let forward_stream = crate::device_prelude(i32::from(config.rank))
            .map_err(|error| format!("the forward's stream could not be installed: {error}"))?;
        // Diagnostics (`DS41F_INDEX_CHUNK_PROBE`, unset by default): rank 0's chunked index
        // selection probe, while the device is still empty.
        crate::model40::index_chunk_probe::run_in_serve(config.rank);
        let logit_device = make_logit_device.map(|make| make()).transpose()?;
        let model = prepare_generation_model(&config.weights, Some(40), Some(ep), Some(&native_engram), None)?;
        let votes = GroupVotes::open(&format!("ds41f-serve-{}", config.vote_group), usize::from(config.rank), GROUP_TIMEOUT)
            .map_err(|error| format!("could not join the DP8 scheduler votes: {error}"))?;
        let verify_rows = config.width * (r11_nextn() + 1);
        // Prefix cache (interface D): reserved for the next multi-slot engine, which allocates
        // it before sizing its KV arena; the placeholders built later have one slot.
        if let Some(size) = config.prefix_cache {
            reserve_prefix_cache(size.pages, size.state_slots);
        }
        let built = NativeDecodeBatch::new(&model.geo, &model.topo, config.width, config.max_context);
        reserve_prefix_cache(0, 0);
        let mut engine = built?;
        if let Some(size) = config.prefix_cache {
            let geometry = engine.prefix_cache_geometry().ok_or("the engine did not reserve the prefix cache")?;
            if (geometry.pages, geometry.state_slots) != (size.pages, size.state_slots) {
                return Err("the engine reserved a different prefix cache than requested".into());
            }
        }
        if dspark {
            engine.enable_verify_graph(i32::from(config.rank), verify_rows)?;
        } else {
            engine.enable_graph(i32::from(config.rank))?;
        }
        let sampler = NativeSampler::load(verify_rows)?;
        let mut scheduler = DecodeScheduler::new_g1024_width(config.width)?;
        // With the on-demand KV arena (context tiers above 16K) the scheduler
        // admits within its chunk budget; a static layout reports None, unchanged.
        scheduler.set_kv_budget(engine.kv_budget());
        let mut rank = Self {
            rank: config.rank,
            width: config.width,
            max_context: config.max_context,
            model,
            engine,
            placeholder: None,
            placeholder_eager: None,
            real_decodes: 0,
            placeholder_graph_tried_at: None,
            placeholder_eager_steps: 0,
            group_decode_idle: false,
            admit_diag: String::new(),
            prefill_shortfall: None,
            shortfall_tally: ShortfallTally::default(),
            mid_dispatch: false,
            pending_aborts: Vec::new(),
            pending: None,
            ids_in_place,
            defer_draft_read,
            pending_draft: None,
            prefill_placeholder: None,
            sampler,
            logit_device: None,
            penalty_owner: Vec::new(),
            launch_failures: Vec::new(),
            prefix_index: None,
            step_log: (std::env::var("DS41F_SERVE_STEP_LOG").as_deref() == Ok("1"))
                .then(|| StepLog::new(crate::allocpool::PoolStats::default())),
            votes,
            scheduler,
            progress: PackedPrefillProgress::default(),
            requests: BTreeMap::new(),
            by_rid: BTreeMap::new(),
            next_index: 0,
            _forward_stream: forward_stream,
        };
        if let Some(device) = logit_device {
            rank.set_logit_device(device)?;
        }
        // The decode host-gap switches this rank runs with, one line in one write.
        let line = format!(
            "DS41F-SERVE-HOSTGAP rank={} defer_draft_read={} verify_ids_in_place={} draft_one_upload={} sampler_pinned_io={}\n",
            rank.rank, u8::from(defer_draft_read), u8::from(ids_in_place), u8::from(draft_one_upload),
            u8::from(rank.sampler.pinned_io()),
        );
        use std::io::Write;
        let _ = std::io::stderr().lock().write_all(line.as_bytes());
        // The allocation pool's hot reserve this rank runs with (`DS41F_ALLOC_POOL_KEEP_HOT_MB`,
        // 0: off) and its ceiling, one line in one write.
        let line = format!(
            "DS41F-SERVE-KEEPHOT rank={} keep_hot_mb={} pool_cap_mb={}\n",
            rank.rank,
            crate::allocpool::keep_hot_bytes() >> 20,
            crate::allocpool::cap_bytes() >> 20,
        );
        let _ = std::io::stderr().lock().write_all(line.as_bytes());
        Ok(rank)
    }

    pub fn rank(&self) -> u16 {
        self.rank
    }

    pub fn world(&self) -> usize {
        RANKS
    }

    /// Group collective: the number of ranks passing `true`.
    pub fn group_count(&mut self, flag: bool) -> Result<usize, String> {
        count(&mut self.votes, Vote::Unfinished, flag)
    }

    /// Prefix cache: what the engine reserved (`ServeRankConfig::prefix_cache`).
    pub fn prefix_cache_layout(&self) -> Option<PrefixCacheLayout> {
        self.engine.prefix_cache_geometry().map(|g| PrefixCacheLayout {
            pages: g.pages,
            state_slots: g.state_slots,
            page_bytes: g.page_bytes,
            state_slot_bytes: g.state_slot_bytes,
        })
    }

    /// Prefix cache: the rank's cache index over the engine's reserved pages and slots
    /// (before the first request).
    pub fn set_prefix_index(&mut self, index: Box<dyn PrefixIndex>) -> Result<(), String> {
        if self.engine.prefix_cache_geometry().is_none() {
            return Err("this engine reserved no prefix cache".into());
        }
        if !self.requests.is_empty() {
            return Err("the prefix cache index is set before the first request".into());
        }
        self.prefix_index = Some(index);
        Ok(())
    }

    /// Start-up barrier: every rank of the group arrives here, waiting up to `timeout`, before the
    /// first lockstep vote. The group's own votes wait 120 s, while start-up work between joining
    /// the group and the first step (pinning the host tier) can differ between ranks by more than
    /// that. A rank that fails closes its transport, so its peers stop at once, not at `timeout`.
    pub fn sync_group(&mut self, timeout: Duration) -> Result<(), String> {
        if !self.requests.is_empty() || self.scheduler.has_unfinished() {
            return Err("the start-up barrier runs before the first request".into());
        }
        self.votes
            .count_within(Vote::Unfinished, false, timeout)
            .map(drop)
            .map_err(|error| format!("the start-up barrier failed: {error}"))
    }

    /// Start-up warm-up (before the rank reports ready; every rank of the group runs the same
    /// sequence, so the lockstep votes line up): synthetic greedy requests whose running count
    /// steps down 32, 24, 16, 8, 4, 2, 1, so that every verify and draft graph bucket
    /// (`r11_verify_buckets`: 1 to 32 requests) is captured here rather than at its first use
    /// under load, where the whole group waits for one rank's capture (measured: each arm's
    /// second perf.official run was about 20% faster than its first). The requests use a cache
    /// namespace of their own, which is flushed afterwards. Returns the steps it ran.
    pub fn warm_up(&mut self) -> Result<usize, String> {
        if !self.requests.is_empty() || self.scheduler.has_unfinished() {
            return Err("the warm-up runs before the first request".into());
        }
        const PROMPT: usize = 300;
        let params = RowParams::new(0.0, 1.0, 0)?;
        let mut rid = WARMUP_RID_BASE;
        let last = WARMUP_LADDER.len() - 1;
        for (step, (count, output)) in WARMUP_LADDER.into_iter().enumerate() {
            // The ranks end one after another (the last request of rank r runs 8 r tokens
            // longer), so the graph placeholder an idle rank runs while the others decode is
            // captured here too.
            let output = if step == last { output + 8 * u32::from(self.rank) } else { output };
            for _ in 0..count {
                let prompt: Vec<u32> = (0..PROMPT as u32).map(|i| 1000 + (rid as u32 * 7919 + i * 31) % 90_000).collect();
                self.submit(rid, &prompt, output, rid, params, None, false, LogitProcessing::NONE, Some("inferground-warmup"))?;
                rid += 1;
            }
        }
        let mut steps = 0;
        while self.group_count(self.has_unfinished())? != 0 {
            self.step()?;
            steps += 1;
            if steps > 100_000 {
                return Err("the warm-up did not drain".into());
            }
        }
        self.flush_prefix_cache()?;
        Ok(steps)
    }

    /// Prefix cache: drop every cached prefix (`/flush_cache`). Only on an idle rank; without
    /// a cache there is nothing to drop.
    pub fn flush_prefix_cache(&mut self) -> Result<(), String> {
        self.flush_prefix_cache_tiers(true, false)
    }

    /// `flush_prefix_cache` per tier (device, host or both).
    pub fn flush_prefix_cache_tiers(&mut self, device: bool, host: bool) -> Result<(), String> {
        if self.scheduler.has_unfinished() || !self.requests.is_empty() {
            return Err("busy: the rank holds requests".into());
        }
        // An idle rank may still have its last draft step in flight.
        self.settle_draft(false)?;
        match self.prefix_index.as_mut() {
            Some(prefix) => prefix.flush_tiers(device, host),
            None if host => Err("this rank has no host cache tier".into()),
            None => Ok(()),
        }
    }

    /// Retire the prefix cache's finished host-tier copies (every loop iteration of the
    /// worker, idle or not); returns the copies still in flight.
    pub fn prefix_cache_tick(&mut self) -> Result<usize, String> {
        match self.prefix_index.as_mut() {
            Some(prefix) => {
                prefix.tick()?;
                Ok(prefix.copies_in_flight())
            }
            None => Ok(0),
        }
    }

    /// The prefix cache's counters (`None` without a cache).
    pub fn prefix_cache_counters(&self) -> Option<PrefixCacheCounters> {
        self.prefix_index.as_ref().map(|prefix| prefix.counters())
    }

    /// The engine's prefix-cache regions and copy stream for the host tier (`None` without a
    /// prefix cache). Call on the worker thread: the stream is the one installed there.
    pub fn prefix_cache_regions(&self) -> Option<super::host_tier_io::PrefixCacheRegions> {
        self.engine.prefix_cache_regions()
    }

    /// The device side of the logit processors; it owns the rank's penalty slots
    /// (at least the rank's width, so every running request can hold one).
    pub fn set_logit_device(&mut self, device: Box<dyn LogitDevice>) -> Result<(), String> {
        if device.slots() < self.width {
            return Err(format!("{} penalty slots for a rank of width {}", device.slots(), self.width));
        }
        self.penalty_owner = vec![None; device.slots()];
        self.logit_device = Some(device);
        Ok(())
    }

    /// Queue a request. Returns the prompt tokens served from the prefix cache (0 on a miss
    /// or without a cache index); `salt` is its cache namespace.
    /// `params` sample the request's target rows (prompt tail, decode and
    /// verify); the DSpark drafts stay greedy, so the verify prefix match is
    /// exact rejection sampling for those deterministic proposals.
    #[allow(clippy::too_many_arguments)]
    pub fn submit(
        &mut self,
        rid: u64,
        prompt: &[u32],
        max_new: u32,
        seed: u64,
        params: RowParams,
        logprobs: Option<u8>,
        grammar: bool,
        processing: LogitProcessing,
        salt: Option<&str>,
    ) -> Result<u32, String> {
        self.submit_images(rid, prompt, max_new, seed, params, logprobs, grammar, processing, salt, Vec::new())
    }

    /// [`Self::submit`] with the request's images (empty: exactly `submit`). A request with
    /// images is checked ([`check_images`]), its spans go to the scheduler
    /// (`submit_with_images`: no producer chunk ends inside an image) and its pixels to the
    /// engine (`set_request_images`, forgotten by the prefill that completes the prompt). It
    /// never uses the prefix cache: the index's admission is a plain miss for prompts with
    /// image ids, and the request installs and captures nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_images(
        &mut self,
        rid: u64,
        prompt: &[u32],
        max_new: u32,
        seed: u64,
        params: RowParams,
        logprobs: Option<u8>,
        grammar: bool,
        processing: LogitProcessing,
        salt: Option<&str>,
        images: Vec<ServeImage>,
    ) -> Result<u32, String> {
        let spans = if images.is_empty() { Vec::new() } else { check_images(prompt, &images, self.model.vision.is_some())? };
        if self.by_rid.contains_key(&rid) {
            return Err(format!("request {rid} is active"));
        }
        if !processing.is_none() && self.logit_device.is_none() {
            return Err("this engine has no device logit processors (penalties, logit_bias, min_p)".into());
        }
        if processing.logit_bias.iter().any(|&(token, _)| token as usize >= VOCAB) {
            return Err("a logit_bias token is outside the vocabulary".into());
        }
        if prompt.len() + max_new as usize > self.max_context {
            return Err("prompt plus output exceeds the rank's context capacity".into());
        }
        let index = self.next_index;
        let cache = match self.prefix_index.as_mut() {
            Some(prefix) => {
                let admission = prefix.admit(rid, prompt, salt)?;
                let snapshot_point = admission.snapshot_point;
                let whole = admission.pages.len() * crate::layer0::KV_ALLOCATION_PAGE == admission.hit;
                // A request with images caches the text before its first image only: the index
                // keeps its hit and snapshot point below that image's page, the scheduler checks.
                let queued = if admission.hit != 0 && (admission.state_slot.is_none() || !whole) {
                    Err("a prefix-cache hit without its pages or snapshot slot".to_string())
                } else if !spans.is_empty() {
                    self.scheduler.submit_cached_with_images(
                        index,
                        prompt.len(),
                        max_new as usize,
                        admission.hit,
                        snapshot_point,
                        spans.clone(),
                    )
                } else {
                    self.scheduler.submit_cached(index, prompt.len(), max_new as usize, admission.hit, snapshot_point)
                };
                if let Err(error) = queued {
                    // Not queued: the index holds nothing for it any more.
                    prefix.finish(rid)?;
                    return Err(error);
                }
                // A text request also ends a producer chunk at its branch point, captured first.
                let branch_point = branch_point_of(&admission, branch_snapshot() && spans.is_empty())
                    .filter(|&point| match self.scheduler.branch_last_submitted(point) {
                        Ok(()) => true,
                        Err(error) => {
                            eprintln!("ds41f serve rank {}: request {rid} not captured at its branch point: {error}", self.rank);
                            false
                        }
                    });
                Some(CachePlan {
                    hit: admission.hit,
                    pages: admission.pages,
                    state_slot: admission.state_slot,
                    snapshot_point,
                    branch_point,
                    continued_from: None,
                    installed: admission.hit == 0,
                    captured: snapshot_point.is_none(),
                })
            }
            None if !spans.is_empty() => {
                self.scheduler.submit_with_images(index, prompt.len(), max_new as usize, spans.clone())?;
                None
            }
            None => {
                self.scheduler.submit_with_output(index, prompt.len(), max_new as usize)?;
                None
            }
        };
        if !images.is_empty() {
            self.engine.set_request_images(index, images.into_iter().map(|image| super::batch_decode::RequestImage {
                start: image.start, rgb: image.rgb, width: image.width, height: image.height, source: image.source,
            }).collect());
        }
        let hit = cache.as_ref().map_or(0, |plan| plan.hit);
        self.next_index += 1;
        self.requests.insert(index, Request {
            rid,
            ids: prompt.iter().map(|&t| t as usize).collect(),
            prompt: prompt.len(),
            max_new: max_new as usize,
            seed,
            params,
            logprobs,
            grammar,
            drafts: None,
            draft_source: None,
            processing,
            penalty_slot: None,
            penalty_counted: 0,
            cache,
            generated_point: None,
        });
        self.by_rid.insert(rid, index);
        Ok(hit as u32)
    }

    /// Retire a request before its length (a client cancel, a stop string).
    /// Between dispatches it is stopped at once and true is
    /// returned. Inside a dispatch (between a two-phase step's plan and commit,
    /// once the device mask sampler splits the step) it is queued, stopped right after the commit,
    /// and reported in that step's `retired`; false is returned then.
    pub fn finish_early(&mut self, rid: u64) -> bool {
        let Some(&index) = self.by_rid.get(&rid) else { return false };
        if self.mid_dispatch {
            self.pending_aborts.push(rid);
            return false;
        }
        self.stop_now(rid, index)
    }

    fn stop_now(&mut self, rid: u64, index: usize) -> bool {
        let Some(slot) = abort_request(&mut self.scheduler, &mut self.progress, index) else {
            return false;
        };
        // A request stopped before the prefill that completes its prompt leaves its images
        // registered: forget them (a no-op for a request without images).
        self.engine.set_request_images(index, Vec::new());
        // The cache entry first: a generated-token capture reads the slot before its release.
        if let Some(request) = self.requests.remove(&index) {
            release_penalty_slot(&mut self.penalty_owner, &request);
            self.finish_cached(&request, slot);
        }
        if let Some(slot) = slot {
            self.engine.release_slot(slot);
        }
        self.by_rid.remove(&rid);
        true
    }

    /// Prefix cache: the request left the rank. Its capture (queued on the model stream
    /// before the slot's next launch) enters the tree; its locks are released. A failure here
    /// only loses the entry, so it is reported and serving goes on.
    ///
    /// Generated tokens: with a staged point and its slot (before the slot is released), the
    /// prompt and committed output up to that point are captured from the slot first.
    fn finish_cached(&mut self, request: &Request, slot: Option<usize>) {
        if request.cache.is_some() {
            if let Some(prefix) = self.prefix_index.as_mut() {
                if let (Some(point), Some(slot)) = (request.generated_point, slot) {
                    let tokens: Vec<u32> = request.ids[..point.min(request.ids.len())].iter().map(|&t| t as u32).collect();
                    let captured = match prefix.reserve_generated(request.rid, &tokens) {
                        Ok(Some(capture)) => match self.engine.capture_generated(slot, point, capture.hit, &capture.pages,
                                                                                 capture.state_slot) {
                            Ok(()) => prefix.commit_generated(request.rid),
                            Err(error) => prefix.abandon_generated(request.rid).and(Err(error)),
                        },
                        Ok(None) => Ok(()),
                        Err(error) => Err(error),
                    };
                    if let Err(error) = captured {
                        eprintln!("ds41f serve rank {}: generated tokens of request {} not cached: {error}", self.rank, request.rid);
                    }
                }
                if let Err(error) = prefix.finish(request.rid) {
                    eprintln!("ds41f serve rank {}: prefix cache entry of request {} dropped: {error}", self.rank, request.rid);
                }
            }
        }
    }

    /// Prefix cache, generated tokens: after a decode step, before the next launch. A row whose
    /// committed tokens now reach past a 128-aligned point beyond its prompt's cached and
    /// captured part has the engine stage its rings at that point (the latest point wins; the
    /// request's end captures it). The KV is valid up to the last committed token but one (the
    /// last is the next step's input), and the row's input position was valid before. A step
    /// moves at most 6 tokens, so the 128 ring rows before the point are all still there. Not
    /// staged: `point == prompt length` at the first decode (the prompt's own capture stops
    /// short of its tail); the next boundary is staged as usual, one page less is cached.
    fn snapshot_generated(&mut self, rows: &[super::decode_scheduler::DecodeRow]) {
        if self.prefix_index.is_none() {
            return;
        }
        let page = crate::layer0::KV_ALLOCATION_PAGE;
        for row in rows {
            let Some(request) = self.requests.get_mut(&row.request) else { continue };
            let Some(plan) = request.cache.as_ref() else { continue };
            let point = request.ids.len().saturating_sub(1) / page * page;
            if point <= row.position || point <= plan.hit || plan.snapshot_point.is_some_and(|captured| point <= captured) {
                continue;
            }
            match self.engine.snapshot_generated(row.slot, point) {
                Ok(()) => request.generated_point = Some(point),
                Err(error) => {
                    request.generated_point = None;
                    eprintln!("ds41f serve rank {}: request {} not staged at {point}: {error}", self.rank, request.rid);
                }
            }
        }
    }

    /// The cancels that arrived inside the dispatch just committed.
    fn stop_pending(&mut self, out: &mut ServeStep) {
        for rid in std::mem::take(&mut self.pending_aborts) {
            if let Some(&index) = self.by_rid.get(&rid) {
                if self.stop_now(rid, index) {
                    out.retired.push(rid);
                }
            }
        }
    }

    pub fn has_unfinished(&self) -> bool {
        self.scheduler.has_unfinished()
    }

    pub fn load(&self) -> ServeLoad {
        let kv = self.scheduler.kv_capacity();
        ServeLoad {
            running: self.scheduler.running_count() as u32,
            queued: self.scheduler.waiting_count() as u32,
            kv_blocks: self.scheduler.allocated_kv_blocks() as u64,
            kv_chunks: kv.map(|c| (c.chunks as u64, c.free_chunks as u64)),
            kv_pages: kv.map(|c| (c.pages as u64, c.free_pages as u64)),
        }
    }

    /// Plan the group's next dispatch: the phase vote, the plan, and for a
    /// decode the placeholder vote. The dispatch is held until `step_finish`.
    fn plan_step(&mut self) -> Result<(), String> {
        // Retire the prefix cache's finished host-tier copies before planning (frees their
        // pages and unlocks their nodes for this step's admissions and captures).
        if let Some(prefix) = self.prefix_index.as_mut() {
            prefix.tick()?;
        }
        let below = self.scheduler.allocated_kv_blocks() * 10 <= KV_WATERMARK_BLOCKS * 9;
        let phase = next_phase(&mut self.scheduler, &mut self.votes, below, self.group_decode_idle)?;
        let dispatch = self.scheduler.plan(phase, below);
        self.prefill_shortfall = match &dispatch.work {
            Work::Prefill(rows) if self.step_log.is_some() => Some(self.scheduler.prefill_shortfall(rows, below)),
            _ => None,
        };
        self.admit_diag = if super::decode_scheduler::diag_admission() {
            self.scheduler.admission_diag(&dispatch)
        } else {
            String::new()
        };
        let planned = match &dispatch.work {
            Work::Prefill(_) => {
                // Back to the normal cadence once a prefill ran.
                self.group_decode_idle = false;
                Planned::Prefill
            }
            Work::Decode { rows, .. } => {
                let (placeholder, idle) = decode_vote(&mut self.votes, rows.len(), self.width, false)?;
                self.group_decode_idle = idle;
                self.scheduler.set_group_decode_idle(idle);
                if placeholder {
                    Planned::Placeholder
                } else if r11_nextn() == 0 {
                    Planned::Sampled
                } else {
                    Planned::Verify
                }
            }
        };
        self.pending = Some(PendingStep { dispatch, planned });
        self.mid_dispatch = true;
        Ok(())
    }

    /// The first half of a two-phase step: plan the dispatch and return
    /// the constrained requests with the draft tokens their masks must follow
    /// (none for a prompt's first token or a plain sampled row).
    pub fn step_begin(&mut self) -> Result<Vec<(u64, Vec<u32>)>, String> {
        self.plan_step()?;
        // Constrained verify rows send their drafts to the frontend now: read a deferred draft
        // step back first.
        let pending = self.pending.as_ref().expect("planned above");
        if settles_in_begin(&pending.dispatch.work, &pending.planned, |index| self.requests[&index].grammar) {
            self.settle_draft(true)?;
        }
        let pending = self.pending.as_ref().expect("planned above");
        let mut constrained = Vec::new();
        match (&pending.dispatch.work, &pending.planned) {
            (Work::Prefill(rows), _) => {
                for row in rows.iter().filter(|row| row.finishes_prompt) {
                    let request = &self.requests[&row.request];
                    if request.grammar {
                        constrained.push((request.rid, Vec::new()));
                    }
                }
            }
            (Work::Decode { rows, .. }, Planned::Sampled) => {
                for row in rows {
                    let request = &self.requests[&row.request];
                    if request.grammar {
                        constrained.push((request.rid, Vec::new()));
                    }
                }
            }
            (Work::Decode { rows, .. }, Planned::Verify) => {
                for row in rows {
                    let request = &self.requests[&row.request];
                    if request.grammar {
                        let (_, draft) = self.verify_draft(row)?;
                        constrained.push((request.rid, draft.iter().map(|&t| t as u32).collect()));
                    }
                }
            }
            _ => {}
        }
        Ok(constrained)
    }

    /// Diagnostics: how long the serving loop waited for the grammar masks of the step
    /// `step_begin` planned, reported on that step's `DS41F_SERVE_STEP_LOG` line (nothing
    /// is kept without the log).
    pub fn note_mask_wait(&mut self, waited: std::time::Duration) {
        if let Some(log) = self.step_log.as_mut() {
            log.mask_wait_ns += waited.as_nanos();
        }
    }

    /// Read back the draft step a decode dispatch launched and hand its drafts to their
    /// requests; nothing when none is pending. With `DS41F_HOSTGAP_DEFER_DRAFT_READ=0` the
    /// dispatch calls it right after the launch. `logged`: the wait goes on the current
    /// dispatch's `DS41F_SERVE_STEP_LOG` line.
    fn settle_draft(&mut self, logged: bool) -> Result<(), String> {
        let Some(owners) = self.pending_draft.take() else { return Ok(()) };
        let wait = std::time::Instant::now();
        let drafted = self.engine.finish_draft()?;
        if let Some(log) = self.step_log.as_mut().filter(|_| logged) {
            *log.draft_read_ns.get_or_insert(0) += wait.elapsed().as_nanos();
        }
        let generation = self.engine.draft_pool().map(|pool| pool.generation);
        hand_out_drafts(&mut self.requests, owners, drafted, generation);
        Ok(())
    }

    /// The group is idle (no rank holds a request): read back a draft step the last
    /// dispatch left in flight.
    pub fn idle(&mut self) -> Result<(), String> {
        self.settle_draft(false)
    }

    /// One lockstep scheduling point of the group (no grammar masks).
    pub fn step(&mut self) -> Result<ServeStep, String> {
        if self.pending.is_none() {
            self.plan_step()?;
        }
        self.step_finish(&HashMap::new())
    }

    /// The second half of a two-phase step: run the planned dispatch with the
    /// constrained requests' masks, then commit.
    pub fn step_finish(&mut self, masks: &HashMap<u64, RequestMask>) -> Result<ServeStep, String> {
        self.finish_dispatch(masks, None)
    }

    /// Whether the dispatch `step_begin` planned takes its grammar masks late
    /// ([`Self::step_finish_late`]): a verify step while `DS41F_GRAMMAR_OVERLAP` is on.
    pub fn masks_late(&self) -> bool {
        grammar_overlap()
            && self.pending.as_ref().is_some_and(|p| matches!((&p.dispatch.work, &p.planned), (Work::Decode { .. }, Planned::Verify)))
    }

    /// [`Self::step_finish`] with the masks `wait` returns. A dispatch that takes them late
    /// (`masks_late`) calls `wait` from its verify launch, once the forward and the head are
    /// enqueued, and logs that wait itself; any other dispatch calls it first.
    pub fn step_finish_late(
        &mut self,
        wait: &mut dyn FnMut() -> Result<HashMap<u64, RequestMask>, String>,
    ) -> Result<ServeStep, String> {
        if !self.masks_late() {
            let asked = std::time::Instant::now();
            let masks = wait()?;
            self.note_mask_wait(asked.elapsed());
            return self.step_finish(&masks);
        }
        self.finish_dispatch(&HashMap::new(), Some(wait))
    }

    /// The planned dispatch under `masks`, or, for a late verify, under the masks `late` returns.
    fn finish_dispatch(
        &mut self,
        masks: &HashMap<u64, RequestMask>,
        mut late: Option<&mut dyn FnMut() -> Result<HashMap<u64, RequestMask>, String>>,
    ) -> Result<ServeStep, String> {
        let PendingStep { dispatch, planned } = self.pending.take().ok_or("step_finish without a planned dispatch")?;
        if late.is_some() && !matches!((&dispatch.work, &planned), (Work::Decode { .. }, Planned::Verify)) {
            return Err("only a verify step takes its grammar masks late".into());
        }
        // The masks a late verify received (the step's masks from here on).
        let mut received = None;
        let mut out = ServeStep::default();
        let mut counts: Option<Vec<usize>> = None;
        let started = std::time::Instant::now();
        // The last decode dispatch's draft step, if its readback was deferred: before any device
        // work of this dispatch (the engine refuses a forward while a draft step is pending).
        self.settle_draft(true)?;
        let shape = self.step_log.is_some().then(|| match (&dispatch.work, &planned) {
            (Work::Prefill(rows), _) => {
                format!("prefill rows={} tokens={}", rows.len(), rows.iter().map(|r| r.tokens.len()).sum::<usize>())
            }
            (Work::Decode { rows, .. }, Planned::Placeholder) => format!("placeholder rows={}", rows.len()),
            (Work::Decode { rows, .. }, Planned::Sampled) => format!("sampled rows={}", rows.len()),
            (Work::Decode { rows, .. }, _) => format!("verify rows={}", rows.len()),
        });
        match (&dispatch.work, planned) {
            (Work::Prefill(rows), _) => self.prefill(rows, masks, &mut out)?,
            (Work::Decode { .. }, Planned::Placeholder) => self.placeholder_decode()?,
            (Work::Decode { rows, .. }, Planned::Sampled) => {
                self.sampled(rows, masks, &mut out)?;
                self.real_decodes += 1;
                self.snapshot_generated(rows);
            }
            (Work::Decode { rows, .. }, _) => {
                counts = Some(self.verify(rows, masks, late.take(), &mut received, &mut out)?);
                self.real_decodes += 1;
                self.snapshot_generated(rows);
            }
        }
        let masks = received.as_ref().unwrap_or(masks);
        // The frontend ended these (their grammar refused the committed tokens):
        // nothing of this step is reported, and they stop after the commit.
        let refused: Vec<u64> = masks.iter().filter(|(_, m)| !m.accepted).map(|(&rid, _)| rid).collect();
        out.emitted.retain(|(rid, _)| !refused.contains(rid));
        out.logprobs.retain(|(rid, _)| !refused.contains(rid));
        self.pending_aborts.extend(refused.iter().copied());
        // Requests whose processors failed to plan: the same, reported with the reason.
        for (index, reason) in std::mem::take(&mut self.launch_failures) {
            if let Some(request) = self.requests.get(&index) {
                let rid = request.rid;
                out.emitted.retain(|(r, _)| *r != rid);
                out.logprobs.retain(|(r, _)| *r != rid);
                out.failed.push((rid, reason));
                self.pending_aborts.push(rid);
            }
        }
        let retire_cost = crate::kv_arena::host_cost();
        for finished in self.scheduler.commit_with_counts(dispatch, counts.as_deref())? {
            if let Some(request) = self.requests.remove(&finished.request) {
                release_penalty_slot(&mut self.penalty_owner, &request);
                self.finish_cached(&request, Some(finished.slot));
                self.by_rid.remove(&request.rid);
                out.retired.push(request.rid);
                // Once per request, when it leaves the table.
                self.engine.release_slot(finished.slot);
            }
        }
        if let Some(log) = self.step_log.as_mut() {
            log.cost_retire = log.cost_retire.plus(crate::kv_arena::host_cost().since(retire_cost));
        }
        self.mid_dispatch = false;
        self.stop_pending(&mut out);
        if let (Some(log), Some(shape)) = (self.step_log.as_mut(), shape) {
            let pool = crate::allocpool::stats();
            // The dispatch's transient peak: the live figure below is taken after its buffers went back.
            let peak_live = crate::allocpool::take_live_high();
            let costs = log.cost_fields();
            let taken = std::mem::replace(log, StepLog::new(pool));
            let line = format!(
                "DS41F-SERVE-STEP rank={} {shape} host_us={} installs={} install_us={} captures={} capture_us={} running={} \
                 waiting={} pool_requests={} pool_fresh={} pool_evicted={} pool_retained_mib={} pool_live_mib={} \
                 grammar_rows={} grammar_wait_us={} t_us={} pool_peak_live_mib={}{}{}{}{}{}{}{}{}\n",
                self.rank, started.elapsed().as_micros(), taken.installs, taken.install_ns / 1000, taken.captures,
                taken.capture_ns / 1000, self.scheduler.running_count(), self.scheduler.waiting_count(),
                pool.requests - taken.pool.requests, pool.fresh - taken.pool.fresh, pool.evicted - taken.pool.evicted,
                pool.retained_bytes >> 20, pool.live_bytes >> 20, masks.len(), taken.mask_wait_ns / 1000,
                // Wall clock at the end of the dispatch (Unix microseconds): places the line in a measured
                // window, since the log itself carries no time.
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_micros()),
                // After t_us, so the parsers that read the fields up to it keep matching.
                peak_live >> 20,
                evict_fields(&pool, &taken.pool, crate::allocpool::take_evict_max()),
                hot_fields(&pool, &taken.pool),
                taken.verify.fields(),
                taken.draft_read_ns.map_or(String::new(), |ns| format!(" draft_read_us={}", ns / 1000)),
                self.prefill_shortfall.take().map_or(String::new(), |shortfall| self.shortfall_tally.fields(shortfall)),
                costs,
                if self.admit_diag.is_empty() { "" } else { " " },
                std::mem::take(&mut self.admit_diag)
            );
            // One write per line: the eight workers share one log, and `eprintln!` writes in
            // pieces that interleave with the other ranks' (a measurement lost most decode lines that way).
            use std::io::Write;
            let _ = std::io::stderr().lock().write_all(line.as_bytes());
        }
        Ok(out)
    }

    /// The masks of a launch's rows, `(request index, mask row)` per row, onto
    /// the device sampler; `HashMap` lookups by request id.
    /// The masks of a launch's rows, `(request index, mask row)` per row, onto the device
    /// sampler; `HashMap` lookups by request id. A request whose masks cannot be used
    /// (missing, malformed, or a row that allows no token of the vocabulary, which would turn
    /// every logit to -inf and the draw invalid) fails alone: its rows run unmasked, and
    /// `step_finish` drops what they produced and retires it with the reason.
    fn mask_rows<'m>(&mut self, masks: &'m HashMap<u64, RequestMask>, rows: &[(usize, usize)]) -> Vec<Option<&'m [u32]>> {
        let (out, failed) = select_mask_rows(&self.mask_keys(rows), masks);
        self.launch_failures.extend(failed);
        out
    }

    /// What [`select_mask_rows`] needs of a launch's rows, `(request index, mask row)` per row.
    fn mask_keys(&self, rows: &[(usize, usize)]) -> Vec<MaskKey> {
        rows.iter()
            .map(|&(index, row)| {
                let request = &self.requests[&index];
                MaskKey { index, row, rid: request.rid, grammar: request.grammar }
            })
            .collect()
    }

    fn apply_masks(&self, rows: &[Option<&[u32]>]) -> Result<(), String> {
        if rows.iter().flatten().any(|mask| mask.len() != BITMASK_WORDS) {
            return Err(format!("a grammar mask row must hold {BITMASK_WORDS} words"));
        }
        match launch_bitmask(rows) {
            // An empty row list clears anything a failed launch left staged.
            None => self.sampler.set_token_bitmask(&[], Vec::new()),
            Some((indices, bits)) => self.sampler.set_token_bitmask(&indices, bits),
        }
    }

    /// The draft count and draft tokens of a verify row (DSpark nextn, capped
    /// by the tokens the request may still produce).
    /// Stage the logit processors of the launch whose rows are `launch` (request index, draft
    /// position), or nothing when no request of it has any.
    fn stage_launch(&mut self, launch: &[(usize, usize)], kind: LaunchKind) -> Result<(), String> {
        if launch.iter().all(|(index, _)| self.requests[index].processing.is_none()) {
            self.sampler.set_launch_stage(None);
            return Ok(());
        }
        // Planning enqueues nothing on the device, so a failure here is the requests', not the
        // rank's: the launch runs without processors and those requests fail alone.
        let staged = plan_launch(&mut self.requests, &mut self.penalty_owner, launch, kind).and_then(|plan| {
            match (&mut self.logit_device, plan.is_empty()) {
                (_, true) => Ok(None),
                (Some(device), false) => device.stage(plan).map(Some),
                (None, false) => Err("logit processors without a device".into()),
            }
        });
        let stage = match staged {
            Ok(stage) => stage,
            Err(reason) => {
                let mut seen = Vec::new();
                for &(index, _) in launch {
                    if !seen.contains(&index) && !self.requests[&index].processing.is_none() {
                        seen.push(index);
                        self.launch_failures.push((index, format!("logit processing: {reason}")));
                    }
                }
                None
            }
        };
        self.sampler.set_launch_stage(stage);
        Ok(())
    }

    fn verify_draft(&self, row: &super::decode_scheduler::DecodeRow) -> Result<(usize, Vec<usize>), String> {
        if self.pending_draft.is_some() {
            return Err("a verify row read its drafts before the pending draft step was read back".into());
        }
        let request = &self.requests[&row.request];
        if request.ids.len() != row.position + 1 {
            return Err("scheduler and live decode position disagree".into());
        }
        let produced = request.ids.len() - request.prompt;
        let remaining = request.max_new.checked_sub(produced).filter(|&r| r > 0).ok_or("verify row for a finished request")?;
        let k = r11_nextn().min(remaining - 1);
        let draft = match &request.drafts {
            Some(draft) => draft[..k].to_vec(),
            None => vec![DSPARK_PLACEHOLDER_DRAFT; k],
        };
        Ok((k, draft))
    }

    fn prefill(
        &mut self,
        rows: &[super::decode_scheduler::PrefillRow],
        masks: &HashMap<u64, RequestMask>,
        out: &mut ServeStep,
    ) -> Result<(), String> {
        let ready = count(&mut self.votes, Vote::PrefillExecutable, !rows.is_empty())?;
        if ready == 0 {
            return Err("an elected prefill has no executable proposal on any rank".into());
        }
        if self.scheduler.long_pacing() {
            // Long prefill pacing: whether some rank still has a long prompt to prefill after this
            // dispatch (one round per prefill dispatch, none per decode step).
            let long = count(&mut self.votes, Vote::PrefillLong, self.scheduler.long_pending_after(rows))?;
            self.scheduler.set_group_long_active(long != 0);
        }
        if rows.is_empty() {
            // A rank without prompt work joins with an 8-row placeholder prefill.
            let agreeing = count(&mut self.votes, Vote::PrefillProducerOnly, true)?;
            set_r11_yoco_election(Some(agreeing == RANKS));
            // Expert re-placement: a producer dispatch counts toward the round; this rank has
            // no prompt rows to count but joins the round (as the closed-loop driver arms it).
            self.model.weights.expert_replace_arm(agreeing == RANKS, false);
            if self.prefill_placeholder.is_none() {
                self.prefill_placeholder = Some(NativeDecodeBatch::new(&self.model.geo, &self.model.topo, 1, 32)?);
            }
            const DUMMY_PROMPT: [usize; 16] = [0; 16];
            let dummy = [PackedPrefillRequest { request: R11_PLACEHOLDER_REQUEST, slot: 0, prompt: &DUMMY_PROMPT, tokens: 0..8 }];
            let result = self.prefill_placeholder.as_mut().expect("created above").prefill_packed_sampled(
                &mut self.model, &dummy, &mut PackedPrefillProgress::default(), &self.sampler, &[],
            );
            set_r11_yoco_election(None);
            let (tokens, _, _) = result?;
            self.expert_replace()?;
            if !tokens.is_empty() {
                return Err("placeholder prefill produced a token".into());
            }
            return Ok(());
        }
        // Prefix cache (interface A): a hit's pages and snapshot go into its slot before the
        // request's first prefill row runs, which starts at the hit.
        let install_started = std::time::Instant::now();
        let install_cost = crate::kv_arena::host_cost();
        let installs = self.install_hits(rows)?;
        if let Some(log) = self.step_log.as_mut() {
            log.installs += installs;
            log.install_ns += install_started.elapsed().as_nanos();
            log.cost_install = log.cost_install.plus(crate::kv_arena::host_cost().since(install_cost));
        }
        // The prompts this launch finishes get their first token's processors (staged
        // before `packed` borrows the requests' prompts).
        let finishing: Vec<(usize, usize)> = rows.iter().filter(|row| row.finishes_prompt).map(|row| (row.request, 0)).collect();
        self.stage_launch(&finishing, LaunchKind::Prompt)?;
        let mask_rows = self.mask_rows(masks, &finishing);
        let packed: Vec<_> = rows
            .iter()
            .map(|row| PackedPrefillRequest {
                request: row.request,
                slot: row.slot,
                prompt: &self.requests[&row.request].ids[..self.requests[&row.request].prompt],
                tokens: row.tokens.clone(),
            })
            .collect();
        let agreeing = count(&mut self.votes, Vote::PrefillProducerOnly, yoco_producer_only(&packed)?)?;
        set_r11_yoco_election(Some(agreeing == RANKS));
        // Expert re-placement: arm the round (counted on producer dispatches, routes captured
        // from this rank's rows); `expert_replace` runs it after the dispatch. Without this call
        // the round never ran in serving (measured: no receipt in any arm).
        self.model.weights.expert_replace_arm(agreeing == RANKS, true);
        let finished: Vec<_> = rows.iter().filter(|row| row.finishes_prompt).map(|row| row.request).collect();
        let sampling: Vec<_> = finished
            .iter()
            .map(|index| SamplingRow { seed: self.requests[index].seed, context_len: self.requests[index].prompt })
            .collect();
        let params: Vec<RowParams> = finished.iter().map(|index| self.requests[index].params).collect();
        self.sampler.set_rows(&params)?;
        let ks: Vec<u8> = finished.iter().map(|index| logprob_rows(self.requests[index].logprobs)).collect();
        self.sampler.set_logprob_rows(&ks);
        self.apply_masks(&mask_rows)?;
        let result = self.engine.prefill_packed_sampled(&mut self.model, &packed, &mut self.progress, &self.sampler, &sampling);
        self.sampler.set_launch_stage(None);
        set_r11_yoco_election(None);
        let (tokens, _, _) = result?;
        // Prefix cache (interface C): right after the dispatch that ended a request's chunk at
        // its snapshot point, before that slot's next launch.
        let capture_started = std::time::Instant::now();
        let capture_cost = crate::kv_arena::host_cost();
        let captures = self.capture_points(rows);
        if let Some(log) = self.step_log.as_mut() {
            log.captures += captures;
            log.capture_ns += capture_started.elapsed().as_nanos();
            log.cost_capture = log.cost_capture.plus(crate::kv_arena::host_cost().since(capture_cost));
        }
        self.expert_replace()?;
        if tokens.len() != finished.len() {
            return Err("packed prefill did not sample every finished prompt".into());
        }
        let row_logprobs = self.sampler.take_logprobs();
        for (row, (index, token)) in finished.into_iter().zip(tokens).enumerate() {
            let request = self.requests.get_mut(&index).expect("planned request");
            request.ids.push(token);
            out.emitted.push((request.rid, vec![token as u32]));
            push_logprobs(out, request.rid, request.logprobs, &row_logprobs, row, &[token]);
        }
        Ok(())
    }

    /// The expert re-placement round after every prefill dispatch, real or placeholder,
    /// before the next vote, as the closed-loop driver calls it (its vote is the round's barrier,
    /// so every rank reaches it at every prefill step). A no-op unless `DS41F_R12_EXPERT_REPLACE`
    /// armed it; the round runs once, after `DS41F_R12_EXPERT_REPLACE_AFTER` producer dispatches.
    fn expert_replace(&mut self) -> Result<(), String> {
        if let Some(receipt) = expert_replace_round(&mut self.model, &mut self.votes)? {
            // One compact line in one write: all eight ranks log the round at the same moment,
            // and a receipt written in pieces interleaves with theirs (a smoke could parse 2 of 8).
            let body = serde_json::to_string(&receipt).map_err(|e| format!("expert re-placement receipt: {e}"))?;
            let line = format!("DS41F-SERVE-EXPERT-REPLACE rank={} {body}\n", self.rank);
            use std::io::Write;
            let _ = std::io::stderr().lock().write_all(line.as_bytes());
        }
        Ok(())
    }

    /// Prefix cache (interface A) for the rows of a prefill dispatch.
    fn install_hits(&mut self, rows: &[super::decode_scheduler::PrefillRow]) -> Result<u32, String> {
        let mut installs = 0;
        for row in rows {
            let request = self.requests.get_mut(&row.request).ok_or("a prefill row of an unknown request")?;
            let Some(plan) = request.cache.as_mut().filter(|plan| !plan.installed) else { continue };
            if row.tokens.start != plan.hit {
                return Err(format!("the first prefill row of a {}-token hit starts at {}", plan.hit, row.tokens.start));
            }
            let state_slot = plan.state_slot.ok_or("a prefix-cache hit without its snapshot slot")?;
            self.engine.install_prefix(row.slot, row.request, &request.ids[..request.prompt], &plan.pages, state_slot,
                                       &mut self.progress)?;
            plan.installed = true;
            installs += 1;
        }
        Ok(installs)
    }

    /// Prefix cache (interface C) for the rows of the prefill dispatch just run. A capture the
    /// index refuses (no room) or the engine refuses leaves the request uncached, nothing else.
    fn capture_points(&mut self, rows: &[super::decode_scheduler::PrefillRow]) -> u32 {
        let Some(prefix) = self.prefix_index.as_mut() else { return 0 };
        let mut captures = 0;
        for row in rows {
            let Some(request) = self.requests.get_mut(&row.request) else { continue };
            let Some(plan) = request.cache.as_mut() else { continue };
            let point = row.tokens.end;
            if row.finishes_prompt {
                continue;
            }
            // The branch point comes first (the scheduler ends a chunk there), then the prompt's
            // own snapshot point, on top of the branch capture once that entered the tree.
            let branch = plan.branch_point == Some(point);
            if !branch && (plan.captured || plan.snapshot_point != Some(point)) {
                continue;
            }
            let from = if branch { 0 } else { plan.continued_from.unwrap_or(0) };
            let reserved = if branch {
                plan.branch_point = None;
                prefix.reserve_capture(request.rid, point)
            } else {
                plan.captured = true;
                if from == 0 {
                    prefix.reserve_capture(request.rid, point)
                } else {
                    let prompt: Vec<u32> = request.ids[..request.prompt].iter().map(|&t| t as u32).collect();
                    prefix.reserve_continued(request.rid, &prompt, from, point)
                }
            };
            let capture = match reserved {
                Ok(Some(capture)) => capture,
                Ok(None) => continue,
                Err(error) => {
                    eprintln!("ds41f serve rank {}: prefix capture of request {} refused: {error}", self.rank, request.rid);
                    continue;
                }
            };
            captures += 1;
            // Only the pages past the tree's prefix: a continued capture's branch point, or the
            // request's own hit (the slot's pages before it were installed from those pages).
            let queued = if capture.hit == 0 {
                self.engine.capture_prefix(row.slot, capture.point, &capture.pages, capture.state_slot, &self.progress)
            } else {
                self.engine.capture_prefix_past(row.slot, capture.point, capture.hit, &capture.pages, capture.state_slot,
                                                &self.progress)
            };
            if queued.is_ok() {
                // Into the tree at once (not when the request leaves): the copies are queued on
                // the model stream, and every later device access to these pages and this slot
                // (an install for a hit, a capture that reuses an evicted page) is queued on the
                // same stream after them, so it sees the capture's content.
                match prefix.commit_capture(request.rid) {
                    Ok(()) if branch => plan.continued_from = Some(point),
                    Ok(()) => {}
                    Err(error) => {
                        eprintln!("ds41f serve rank {}: prefix capture of request {} not committed: {error}", self.rank, request.rid);
                    }
                }
            }
            if let Err(error) = queued {
                eprintln!("ds41f serve rank {}: prefix capture of request {} failed: {error}", self.rank, request.rid);
                if let Err(error) = prefix.abandon_capture(request.rid) {
                    eprintln!("ds41f serve rank {}: prefix capture of request {} not returned: {error}", self.rank, request.rid);
                }
            }
        }
        captures
    }

    /// An empty rank's share of a decode step.
    ///
    /// The graph placeholder can only be captured after one of this rank's
    /// real graphs (`decode_batch_graph.rs` `protect_existing_uploads`), and a
    /// real graph is captured at a real decode (after its warm walks). Under
    /// serving a rank can be empty before it ever decoded: at decode step 0
    /// the prefill vote is `All` (`decode_scheduler.rs` `prefill_vote`), so a
    /// group in which one rank has no request yet elects a decode with no
    /// rows anywhere. A symmetric plan of the frozen engine never gets there. Until the real
    /// graph exists the placeholder runs eagerly, the closed loop's mode
    /// without the placeholder graph (`closed_loop_batch_probe.rs`, `idle`
    /// without `enable_placeholder_graph`); the graph placeholder is tried
    /// again after each further real decode.
    fn placeholder_decode(&mut self) -> Result<(), String> {
        if self.placeholder.is_none() && self.real_decodes > 0 && self.placeholder_graph_tried_at != Some(self.real_decodes) {
            let mut idle = NativeDecodeBatch::new(&self.model.geo, &self.model.topo, 1, self.max_context)?;
            match idle.enable_placeholder_graph(i32::from(self.rank), &self.engine) {
                Ok(()) => {
                    eprintln!(
                        "serve_rank {}: graph placeholder enabled after {} real decodes and {} eager placeholder steps",
                        self.rank, self.real_decodes, self.placeholder_eager_steps
                    );
                    self.placeholder = Some(idle);
                    self.placeholder_eager = None;
                }
                Err(error) if REAL_GRAPH_NOT_CAPTURED.contains(&error.as_str()) => {
                    self.placeholder_graph_tried_at = Some(self.real_decodes);
                }
                Err(error) => return Err(error),
            }
        }
        if self.placeholder.is_none() && self.placeholder_eager.is_none() {
            self.placeholder_eager = Some(NativeDecodeBatch::new(&self.model.geo, &self.model.topo, 1, self.max_context)?);
        }
        let model = &mut self.model;
        let idle = match self.placeholder.as_mut() {
            Some(graph) => graph,
            None => {
                self.placeholder_eager_steps += 1;
                self.placeholder_eager.as_mut().expect("created above")
            }
        };
        idle.step_placeholder(&model.geo, &model.topo, &mut model.weights, &self.sampler)?;
        // The draft MoE is three EP collectives per step; a rank without rows
        // runs an all-padding draft in lockstep.
        if r11_nextn() != 0 {
            self.engine.launch_draft(&model.geo, &model.topo, &mut model.weights, &self.sampler, &[])?;
            self.pending_draft = Some(Vec::new());
            if !self.defer_draft_read {
                self.settle_draft(true)?;
            }
        }
        Ok(())
    }

    /// One plain sampled decode step (no speculation): one token per row.
    fn sampled(
        &mut self,
        rows: &[super::decode_scheduler::DecodeRow],
        masks: &HashMap<u64, RequestMask>,
        out: &mut ServeStep,
    ) -> Result<(), String> {
        let launch: Vec<(usize, usize)> = rows.iter().map(|row| (row.request, 0)).collect();
        self.stage_launch(&launch, LaunchKind::Sampled)?;
        let mask_rows = self.mask_rows(masks, &launch);
        let mut scheduled = Vec::with_capacity(rows.len());
        let mut seeds = Vec::with_capacity(rows.len());
        for row in rows {
            let request = &self.requests[&row.request];
            if request.ids.len() != row.position + 1 {
                return Err("scheduler and live decode position disagree".into());
            }
            scheduled.push(BatchDecodeRequest { slot: row.slot, ids: &request.ids });
            seeds.push(request.seed);
        }
        let params: Vec<RowParams> = rows.iter().map(|row| self.requests[&row.request].params).collect();
        self.sampler.set_rows(&params)?;
        let ks: Vec<u8> = rows.iter().map(|row| logprob_rows(self.requests[&row.request].logprobs)).collect();
        self.sampler.set_logprob_rows(&ks);
        self.apply_masks(&mask_rows)?;
        let model = &mut self.model;
        let tokens = self.engine.step_sampled(&model.geo, &model.topo, &mut model.weights, &scheduled, &self.sampler, &seeds);
        self.sampler.set_launch_stage(None);
        let tokens = tokens?;
        if tokens.len() != rows.len() {
            return Err("native sampler ids do not cover the scheduled rows".into());
        }
        let row_logprobs = self.sampler.take_logprobs();
        for (i, (row, token)) in rows.iter().zip(tokens).enumerate() {
            let request = self.requests.get_mut(&row.request).expect("planned request");
            request.ids.push(token);
            out.emitted.push((request.rid, vec![token as u32]));
            push_logprobs(out, request.rid, request.logprobs, &row_logprobs, i, &[token]);
        }
        Ok(())
    }

    /// DSpark verify of the scheduled rows, then the next drafts. Returns
    /// the emitted count per row (accepted drafts plus the bonus token).
    /// One verify dispatch under `masks`, or, with `late`, under the masks `late` returns when
    /// the launch asks for them (its forward and head enqueued); those land in `received`.
    fn verify(
        &mut self,
        rows: &[super::decode_scheduler::DecodeRow],
        masks: &HashMap<u64, RequestMask>,
        late: Option<&mut dyn FnMut() -> Result<HashMap<u64, RequestMask>, String>>,
        received: &mut Option<HashMap<u64, RequestMask>>,
        out: &mut ServeStep,
    ) -> Result<Vec<usize>, String> {
        let started = std::time::Instant::now();
        let mut drafts = Vec::with_capacity(rows.len());
        let mut draft_tokens = Vec::with_capacity(rows.len());
        for row in rows {
            let (k, draft) = self.verify_draft(row)?;
            drafts.push(k);
            draft_tokens.push(draft);
        }
        let row_requests: Vec<usize> = rows.iter().map(|row| row.request).collect();
        // `DS41F_HOSTGAP_VERIFY_IDS_IN_PLACE=0`: each row's context is a copy of its request's ids
        // with the drafts appended.
        let exts: Vec<Vec<usize>> = if self.ids_in_place {
            Vec::new()
        } else {
            row_requests
                .iter()
                .zip(&draft_tokens)
                .map(|(owner, draft)| {
                    let mut ext = self.requests[owner].ids.clone();
                    ext.extend_from_slice(draft);
                    ext
                })
                .collect()
        };
        let mut seeds = Vec::new();
        let mut params = Vec::new();
        let mut ks = Vec::new();
        for (row, &k) in rows.iter().zip(&drafts) {
            for _ in 0..=k {
                seeds.push(self.requests[&row.request].seed);
                params.push(self.requests[&row.request].params);
                ks.push(logprob_rows(self.requests[&row.request].logprobs));
            }
        }
        self.sampler.set_rows(&params)?;
        self.sampler.set_logprob_rows(&ks);
        // DSpark rejection sampling (`DS41F_DSPARK_REJECT_SAMPLING=1`): each request's
        // acceptance against the last draft launch's logprobs pool. A launch with no request
        // verified by rejection stages no plan and runs as with the switch off.
        let pool = self.engine.draft_pool();
        let modes: Vec<Acceptance> = rows
            .iter()
            .map(|row| {
                let request = &self.requests[&row.request];
                acceptance(&request.params, request.processing.min_p > 0.0, request.drafts.is_some(), request.draft_source, pool)
            })
            .collect();
        let reject_plan = match pool {
            Some(pool) => {
                let request_rows: Vec<RequestRows<'_>> = rows
                    .iter()
                    .zip(&modes)
                    .zip(&draft_tokens)
                    .map(|((row, &acceptance), drafts)| RequestRows {
                        acceptance,
                        drafts,
                        greedy: self.requests[&row.request].params.is_greedy(),
                    })
                    .collect();
                RejectPlan::build(&request_rows, pool)?
            }
            None => None,
        };
        let rejecting = reject_plan.is_some();
        self.sampler.set_reject_plan(reject_plan)?;
        // Row i of a constrained request: the mask after its first i drafts, for
        // i up to its legal drafts; later rows are never emitted.
        let launch: Vec<(usize, usize)> = rows
            .iter()
            .zip(&drafts)
            .flat_map(|(row, &k)| (0..=k).map(move |i| (row.request, i)))
            .collect();
        let keys = late.is_some().then(|| self.mask_keys(&launch));
        if late.is_none() {
            let mask_rows = self.mask_rows(masks, &launch);
            self.apply_masks(&mask_rows)?;
        }
        self.stage_launch(&launch, LaunchKind::Verify)?;
        // In place: the drafts go onto the requests' ids only now, after the logit processors
        // were planned from the committed tokens, and come off right after the launch. The
        // engine sees the same slices either way.
        let committed = if self.ids_in_place { append_drafts(&mut self.requests, &row_requests, &draft_tokens) } else { Vec::new() };
        let mut verify_requests = Vec::with_capacity(seeds.len());
        for (r, (row, &k)) in rows.iter().zip(&drafts).enumerate() {
            let ids: &[usize] = if self.ids_in_place { &self.requests[&row.request].ids } else { &exts[r] };
            for i in 0..=k {
                verify_requests.push(BatchDecodeRequest { slot: row.slot, ids: &ids[..row.position + 1 + i] });
            }
        }
        let launched = std::time::Instant::now();
        let model = &mut self.model;
        let tokens = match (late, keys) {
            (Some(wait), Some(keys)) => {
                let mut failed = Vec::new();
                let mut waited = std::time::Duration::ZERO;
                let mut source = || -> Result<Option<(Vec<usize>, Vec<u32>)>, String> {
                    let asked = std::time::Instant::now();
                    let got = wait()?;
                    waited = asked.elapsed();
                    let (rows, failures) = select_mask_rows(&keys, &got);
                    failed = failures;
                    if rows.iter().flatten().any(|mask| mask.len() != BITMASK_WORDS) {
                        return Err(format!("a grammar mask row must hold {BITMASK_WORDS} words"));
                    }
                    let staged = launch_bitmask(&rows);
                    *received = Some(got);
                    Ok(staged)
                };
                let (tokens, asked) = self.sampler.with_late_bitmask(&mut source, || {
                    self.engine.step_verify(&model.geo, &model.topo, &mut model.weights, &verify_requests, &self.sampler, &seeds)
                });
                if !asked {
                    remove_drafts(&mut self.requests, &row_requests, &committed);
                    // Read the masks anyway so the loop's messages stay in step, then fail the rank.
                    source()?;
                    tokens?;
                    return Err("the verify launch did not ask for its grammar masks".into());
                }
                self.launch_failures.extend(failed);
                if let Some(log) = self.step_log.as_mut() {
                    log.mask_wait_ns += waited.as_nanos();
                }
                tokens
            }
            _ => self.engine.step_verify(&model.geo, &model.topo, &mut model.weights, &verify_requests, &self.sampler, &seeds),
        };
        remove_drafts(&mut self.requests, &row_requests, &committed);
        // A stage the target launch did not take must not reach the draft's sampling.
        self.sampler.set_launch_stage(None);
        // Nor a reject plan a later launch.
        self.sampler.set_reject_plan(None)?;
        let tokens = tokens?;
        let read_back = std::time::Instant::now();
        let row_logprobs = self.sampler.take_logprobs();
        let accept = self.sampler.take_accept_results();
        if rejecting && accept.len() < tokens.len() {
            return Err("the verify launch returned no accept result for some row".into());
        }
        // Acceptance (`dspark_reject::accepted`): by equality, the longest draft prefix equal
        // to the sampled targets, which is exact for any drafts (the targets are sampled
        // independently of them: draft j survives with probability p(draft j) and the first
        // mismatch is a draw from the residual); by rejection, the run of rows the kernel
        // accepted (their tokens are the drafts).
        let mut counts = Vec::with_capacity(rows.len());
        let mut offset = 0;
        for ((draft, &k), &mode) in draft_tokens.iter().zip(&drafts).zip(&modes) {
            let targets = &tokens[offset..offset + k + 1];
            let bits = if rejecting { &accept[offset..offset + k + 1] } else { &[][..] };
            let accepted = accepted_drafts(mode, draft, targets, bits)?;
            counts.push(accepted + 1);
            offset += k + 1;
        }
        if let Some(log) = self.step_log.as_mut() {
            log.verify.add(&drafts, &counts);
        }
        offset = 0;
        for ((row, &k), &n) in rows.iter().zip(&drafts).zip(&counts) {
            let emitted = &tokens[offset..offset + n];
            let request = self.requests.get_mut(&row.request).expect("planned request");
            request.ids.extend_from_slice(emitted);
            out.emitted.push((request.rid, emitted.iter().map(|&t| t as u32).collect()));
            // Verify row offset + j sampled emitted token j (accepted drafts equal
            // their targets), so its logprobs are that row's.
            push_logprobs(out, request.rid, request.logprobs, &row_logprobs, offset, emitted);
            offset += k + 1;
            self.engine.commit_verify(row.slot, row.position + n)?;
        }
        // The next drafts, for every request that still has tokens to produce.
        let mut draft_requests = Vec::with_capacity(rows.len());
        let mut owners = Vec::with_capacity(rows.len());
        for (row, &n) in rows.iter().zip(&counts) {
            let request = self.requests.get_mut(&row.request).expect("planned request");
            if request.ids.len() - request.prompt >= request.max_new {
                request.drafts = None;
                continue;
            }
            draft_requests.push(DraftRequest {
                slot: row.slot,
                position: row.position,
                accepted: n - 1,
                golden: *request.ids.last().expect("a verified request has a token"),
                seed: request.seed,
                params: draft_params(&request.params, request.processing.min_p > 0.0),
            });
            owners.push(row.request);
        }
        // Deferred (default): the drafts are read back when the next dispatch starts.
        let drafting = std::time::Instant::now();
        self.engine.launch_draft(&model.geo, &model.topo, &mut model.weights, &self.sampler, &draft_requests)?;
        if let Some(log) = self.step_log.as_mut() {
            let ended = std::time::Instant::now();
            log.verify.timing = Some(VerifyTiming {
                ctx_max: rows.iter().map(|row| row.position + 1).max().unwrap_or(0),
                ctx_sum: rows.iter().map(|row| row.position + 1).sum(),
                prep: launched - started,
                launch: read_back - launched,
                accept: drafting - read_back,
                draft: ended - drafting,
                replay: self.engine.take_last_replay(),
            });
        }
        self.pending_draft = Some(owners);
        if !self.defer_draft_read {
            self.settle_draft(true)?;
        }
        Ok(counts)
    }
}

/// The pool's eviction frees of one dispatch on its `DS41F_SERVE_STEP_LOG` line, from the counters at
/// this line and the previous one and the longest free since then (`allocpool::take_evict_max`): the
/// timed driver frees, their bytes and host time, and the longest one with its bytes. Nothing when the
/// dispatch evicted nothing.
fn evict_fields(now: &crate::allocpool::PoolStats, before: &crate::allocpool::PoolStats, longest: (u64, u64)) -> String {
    let calls = now.evict_calls - before.evict_calls;
    if calls == 0 {
        return String::new();
    }
    format!(
        " pool_evict_calls={calls} pool_evict_bytes={} pool_evict_us={} pool_evict_max_us={} pool_evict_max_bytes={}",
        now.evict_bytes - before.evict_bytes,
        (now.evict_ns - before.evict_ns) / 1000,
        longest.0 / 1000,
        longest.1
    )
}

/// The pool's hot reserve on a `DS41F_SERVE_STEP_LOG` line (`DS41F_ALLOC_POOL_KEEP_HOT_MB` set): the
/// reserve's MiB at the end of the dispatch, and per dispatch the releases it kept, the misses it served
/// at their own class and one or two classes larger, and the out-of-memory retries. Nothing when off.
fn hot_fields(now: &crate::allocpool::PoolStats, before: &crate::allocpool::PoolStats) -> String {
    if now.keep_hot_bytes == 0 {
        return String::new();
    }
    format!(
        " pool_hot_over_mib={} pool_hot_kept={} pool_hot_reuse={} pool_larger_reuse={} pool_oom_retries={}",
        now.hot_over_bytes >> 20,
        now.hot_kept - before.hot_kept,
        now.hot_reused - before.hot_reused,
        now.larger_reused - before.larger_reused,
        now.oom_retries - before.oom_retries
    )
}

/// Whether a grammar bitmap row allows any token of the vocabulary (bits past it are padding).
fn mask_allows_any(row: &[u32]) -> bool {
    row.iter().enumerate().any(|(word, &bits)| {
        let first = word * 32;
        let valid = if first + 32 <= VOCAB { u32::MAX } else if first >= VOCAB { 0 } else { (1u32 << (VOCAB - first)) - 1 };
        bits & valid != 0
    })
}

/// Return a retired request's penalty slot.
fn release_penalty_slot(owner: &mut [Option<usize>], request: &Request) {
    if let Some(slot) = request.penalty_slot {
        owner[slot] = None;
    }
}

/// The processors of one launch (`ServeRank::stage_launch`). A penalized request takes a free
/// slot at its first decode launch (cleared then: a prompt's first token has no output to
/// penalize, so the prefill launch needs none) and records every output token once, before
/// the launch after it was committed (SGLang `eagle_prepare_for_decode`).
fn plan_launch(
    requests: &mut BTreeMap<usize, Request>,
    owner: &mut [Option<usize>],
    launch: &[(usize, usize)],
    kind: LaunchKind,
) -> Result<LaunchPlan, String> {
    let mut plan = LaunchPlan::default();
    if kind != LaunchKind::Prompt && launch.iter().any(|(index, _)| requests[index].processing.penalized()) {
        plan.slot_of_row = vec![-1; launch.len()];
        let mut seen = Vec::new();
        for &(index, _) in launch {
            if seen.contains(&index) || !requests[&index].processing.penalized() {
                continue;
            }
            seen.push(index);
            let request = requests.get_mut(&index).expect("launched request");
            let slot = match request.penalty_slot {
                Some(slot) => slot,
                None => {
                    let slot = owner.iter().position(Option::is_none).ok_or("no free penalty slot")?;
                    owner[slot] = Some(index);
                    request.penalty_slot = Some(slot);
                    request.penalty_counted = 0;
                    plan.resets.push(slot as i32);
                    slot
                }
            };
            let p = &request.processing;
            for &token in &request.ids[request.prompt + request.penalty_counted..] {
                plan.records.push(PenaltyRecord {
                    slot: slot as i32,
                    token: token as i32,
                    frequency: p.frequency_penalty,
                    presence: p.presence_penalty,
                    repetition: p.repetition_penalty,
                });
            }
            request.penalty_counted = request.ids.len() - request.prompt;
        }
        for (row, (index, _)) in launch.iter().enumerate() {
            if let Some(slot) = requests[index].penalty_slot.filter(|_| requests[index].processing.penalized()) {
                plan.slot_of_row[row] = slot as i32;
            }
        }
    }
    for (row, (index, draft)) in launch.iter().enumerate() {
        let request = &requests[index];
        for &(token, value) in &request.processing.logit_bias {
            plan.biases.push((row as i32, token as i32, value));
        }
        if request.processing.min_p > 0.0 && !request.params.is_greedy() {
            plan.min_p.push(MinPRow {
                row,
                min_p: request.processing.min_p,
                temperature: request.params.temperature,
                top_k: if request.params.top_k > 0 { request.params.top_k } else { VOCAB as i32 },
                top_p: request.params.top_p,
                seed: request.seed,
                position: (request.ids.len() + draft) as u64,
            });
        }
    }
    Ok(plan)
}

/// The sampler's top-k count for a request's rows: the device top-k needs at
/// least one, so a request that wants the chosen token's logprob only asks for
/// one and drops it again (`push_logprobs`).
fn logprob_rows(want: Option<u8>) -> u8 {
    want.map_or(0, |k| k.max(1))
}

/// Append the logprobs of `tokens`, emitted from sampler rows `first..`, for a
/// request that asked for them.
fn push_logprobs(
    out: &mut ServeStep,
    rid: u64,
    want: Option<u8>,
    rows: &[Option<super::decode_native_sampler::RowLogprobs>],
    first: usize,
    tokens: &[usize],
) {
    let Some(k) = want else { return };
    let per_token = tokens
        .iter()
        .enumerate()
        .map(|(j, &token)| {
            let row = rows.get(first + j).and_then(Option::as_ref);
            TokenLogprobs {
                token: token as u32,
                logprob: row.map_or(f32::NAN, |r| r.token),
                top: row.map(|r| r.top.iter().copied().take(usize::from(k)).collect()).unwrap_or_default(),
            }
        })
        .collect();
    match out.logprobs.iter_mut().find(|(r, _)| *r == rid) {
        Some((_, list)) => list.extend::<Vec<_>>(per_token),
        None => out.logprobs.push((rid, per_token)),
    }
}

/// The refusals of `enable_placeholder_graph` that only mean "this rank's real
/// graph is not captured yet" (decode_batch.rs, decode_batch_graph.rs); kept
/// verbatim by `placeholder_refusals_match_the_engine`.
pub(in crate::decode40) const REAL_GRAPH_NOT_CAPTURED: [&str; 2] = [
    "Missing real batch graph",
    "Placeholder capture requires an independent, already captured real graph",
];

fn count(votes: &mut GroupVotes, vote: Vote, flag: bool) -> Result<usize, String> {
    votes.count(vote, flag).map_err(|error| format!("DP8 scheduler vote: {error}"))
}




#[cfg(test)]
mod tests {
    use super::{plan_launch, release_penalty_slot, LaunchKind, LogitProcessing, MinPRow, PenaltyRecord, Request, RowParams, VerifyTally, VOCAB};
    use std::collections::BTreeMap;

    /// A prefill line's shortfall fields: the dispatch's cap, reason and class, then the rank's
    /// prefill dispatches so far by class (this one included).
    #[test]
    fn shortfall_fields_count_the_rank_s_prefill_dispatches_by_class() {
        use super::super::decode_scheduler::{PrefillShortfall, ShortfallWhy};
        let mut tally = super::ShortfallTally::default();
        let paced = PrefillShortfall { cap: 65536, why: ShortfallWhy::LongPacing };
        assert_eq!(tally.fields(paced), " pf_cap=65536 pf_why=long_pacing pf_class=b pf_seen=full:0,a:0,b:1,c:0,d:0");
        let capped = PrefillShortfall { cap: 2048, why: ShortfallWhy::LongCap };
        assert_eq!(tally.fields(capped), " pf_cap=2048 pf_why=long_cap pf_class=c pf_seen=full:0,a:0,b:1,c:1,d:0");
        let full = PrefillShortfall { cap: 65536, why: ShortfallWhy::Full };
        tally.fields(full);
        let idle = PrefillShortfall { cap: 65536, why: ShortfallWhy::Idle };
        assert!(tally.fields(idle).ends_with(" pf_why=idle pf_class=a pf_seen=full:1,a:1,b:1,c:1,d:0"));
    }

    /// The pool's eviction fields of a step-log line: per-dispatch differences of the counters and the
    /// longest free; none when the dispatch evicted nothing.
    #[test]
    fn evict_fields_report_the_dispatch_differences_and_the_longest_free() {
        use crate::allocpool::PoolStats;
        let before = PoolStats { evict_calls: 3, evict_bytes: 6 << 30, evict_ns: 9_000_000, ..PoolStats::default() };
        assert_eq!(super::evict_fields(&before, &before, (0, 0)), "");
        let now = PoolStats { evict_calls: 5, evict_bytes: (6 << 30) + (3 << 30), evict_ns: 9_000_000 + 71_250_999, ..before };
        assert_eq!(
            super::evict_fields(&now, &before, (70_000_999, 2 << 30)),
            " pool_evict_calls=2 pool_evict_bytes=3221225472 pool_evict_us=71250 pool_evict_max_us=70000 \
             pool_evict_max_bytes=2147483648"
        );
    }

    /// The pool's hot-reserve fields of a step-log line: none with the reserve off; with it on, the
    /// reserve's MiB and the per-dispatch differences of its counters.
    #[test]
    fn hot_fields_report_the_reserve_and_its_dispatch_differences() {
        use crate::allocpool::PoolStats;
        let before = PoolStats { hot_kept: 4, hot_reused: 7, larger_reused: 1, oom_retries: 0, ..PoolStats::default() };
        assert_eq!(super::hot_fields(&before, &before), "", "off: nothing");
        let on = PoolStats { keep_hot_bytes: 20 << 30, ..before };
        let now = PoolStats { hot_over_bytes: (9 << 30) + (512 << 20), hot_kept: 6, hot_reused: 10, larger_reused: 2, oom_retries: 1, ..on };
        assert_eq!(
            super::hot_fields(&now, &on),
            " pool_hot_over_mib=9728 pool_hot_kept=2 pool_hot_reuse=3 pool_larger_reuse=1 pool_oom_retries=1"
        );
    }

    /// The verify fields of a step-log line: totals and one bucket per emitted count, six at least.
    #[test]
    fn verify_tally_fields() {
        let mut tally = VerifyTally::default();
        assert_eq!(tally.fields(), "");
        tally.add(&[5, 5, 0], &[6, 2, 1]);
        assert_eq!(tally.fields(), " emitted=9 drafted=10 emitted_hist=1,1,0,0,0,1");
        tally.add(&[5], &[3]);
        assert_eq!(tally.fields(), " emitted=12 drafted=15 emitted_hist=1,1,1,0,0,1");
        let mut wide = VerifyTally::default();
        wide.add(&[7], &[8]);
        assert_eq!(wide.fields(), " emitted=8 drafted=7 emitted_hist=0,0,0,0,0,0,0,1");
        let ms = std::time::Duration::from_micros;
        wide.timing = Some(super::VerifyTiming {
            ctx_max: 200_000, ctx_sum: 350_000, prep: ms(120), launch: ms(18_400), accept: ms(35), draft: ms(900), replay: None,
        });
        assert_eq!(
            wide.fields(),
            " emitted=8 drafted=7 emitted_hist=0,0,0,0,0,0,0,1 ctx_max=200000 ctx_sum=350000 prep_us=120 launch_us=18400 accept_us=35 draft_us=900"
        );
        let replay = super::ReplayDurations { metadata: ms(410), output_wait: ms(16_000), ..Default::default() };
        wide.timing.as_mut().unwrap().replay = Some(replay);
        assert!(wide.fields().ends_with(" draft_us=900 replay_us=410,0,0,0,0,0,0,0,0,0,16000"), "{}", wide.fields());
    }

    fn request(prompt: &[usize], outputs: &[usize], processing: LogitProcessing, params: RowParams) -> Request {
        Request {
            rid: 1,
            ids: prompt.iter().chain(outputs).copied().collect(),
            prompt: prompt.len(),
            max_new: 64,
            seed: 7,
            params,
            logprobs: None,
            grammar: false,
            drafts: None,
            draft_source: None,
            processing,
            penalty_slot: None,
            penalty_counted: 0,
            cache: None,
            generated_point: None,
        }
    }

    fn penalties() -> LogitProcessing {
        LogitProcessing { frequency_penalty: 0.5, presence_penalty: 0.25, repetition_penalty: 1.5, ..LogitProcessing::NONE }
    }

    /// SGLang's speculative penalties: a slot taken and cleared at the first decode launch,
    /// every output token recorded once before the next launch, the same slot on all verify
    /// rows of the request, nothing for other requests.
    /// SGLang's order inside the target launch (`sample_output`): penalties, grammar bitmask,
    /// logit bias, DeepInfer's two kernels, min-p rows, then the token read-back; a placeholder
    /// launch never takes the stage.
    #[test]
    fn the_launch_stage_runs_in_sglangs_order_around_the_target_kernels() {
        let source = include_str!("decode_native_sampler.rs");
        let body = &source[source.find("fn sample_output(").unwrap()..];
        let at = |needle: &str| body.find(needle).unwrap_or_else(|| panic!("{needle}"));
        let order = [
            "let mut stage = if keep_ids { self.stage.borrow_mut().take() } else { None };",
            "stage.before_mask(",
            "self.apply_token_bitmask(",
            "stage.after_mask(",
            "\"native fused sampler LSE\"",
            "\"native fused sampler token selection\"",
            // DSpark rejection sampling: the reject pass, if any, before the min-p rows' draw.
            "Some(plan) => Some(self.reject_pass(",
            "stage.after_sample(",
            "let bytes = first.download()?;",
        ];
        for pair in order.windows(2) {
            assert!(at(pair[0]) < at(pair[1]), "{} before {}", pair[0], pair[1]);
        }
    }

    /// A request's k + 1 verify rows, then the bucket's padding rows: the padding rows repeat
    /// row 0's slot, bias and min-p draw (the engine checks they sample row 0's token); a plan
    /// longer than its launch is an error.
    #[test]
    fn a_padded_verify_launch_repeats_row_zero_on_its_padding_rows() {
        let sampled = RowParams::new(0.7, 1.0, 0).unwrap();
        let processing = LogitProcessing { presence_penalty: 0.5, logit_bias: vec![(9, 2.0)], min_p: 0.1, ..LogitProcessing::NONE };
        let mut requests = BTreeMap::new();
        requests.insert(5, request(&[1, 2], &[3], processing, sampled));
        let mut owner = vec![None; 2];
        let launch = [(5, 0), (5, 1), (5, 2)];
        let plan = plan_launch(&mut requests, &mut owner, &launch, LaunchKind::Verify).unwrap();
        let padded = plan.padded(6).unwrap();
        assert_eq!(padded.slot_of_row, vec![0; 6]);
        let bias_rows: Vec<i32> = padded.biases.iter().map(|b| b.0).collect();
        assert_eq!(bias_rows, vec![0, 1, 2, 3, 4, 5]);
        let min_p: Vec<(usize, u64)> = padded.min_p.iter().map(|m| (m.row, m.position)).collect();
        assert_eq!(min_p, vec![(0, 3), (1, 4), (2, 5), (3, 3), (4, 3), (5, 3)], "padding rows draw as row 0");
        assert_eq!(plan.padded(3).unwrap(), plan, "an unpadded launch is the plan itself");
        assert!(plan.padded(2).is_err());
        let one = plan_launch(&mut requests, &mut owner, &[(5, 0)], LaunchKind::Verify).unwrap();
        assert_eq!(one.padded(6).unwrap().slot_of_row, vec![0; 6], "one real row in a launch of six");
    }

    /// Verify contexts in place: the engine gets the same slices as from the per-row copies
    /// (`ids[..position + 1 + i]` for draft rows `i` of each request), and the ids come back
    /// exactly, also for a request without drafts and one that left meanwhile.
    #[test]
    fn verify_drafts_appended_in_place_give_the_copies_slices_and_come_off_again() {
        use super::{append_drafts, remove_drafts};
        let greedy = RowParams::new(0.0, 1.0, 0).unwrap();
        let mut requests = BTreeMap::new();
        requests.insert(3, request(&[11, 12, 13], &[14, 15], LogitProcessing::NONE, greedy));
        requests.insert(8, request(&[21; 40], &[22], LogitProcessing::NONE, greedy));
        requests.insert(9, request(&[31, 32], &[], LogitProcessing::NONE, greedy));
        let before: Vec<Vec<usize>> = requests.values().map(|r| r.ids.clone()).collect();
        let owners = [8, 3, 9];
        let drafts = [vec![7, 7, 6, 5, 4], vec![1, 2], vec![]];
        let copies: Vec<Vec<usize>> = owners
            .iter()
            .zip(&drafts)
            .map(|(owner, draft)| requests[owner].ids.iter().chain(draft).copied().collect())
            .collect();
        let committed = append_drafts(&mut requests, &owners, &drafts);
        assert_eq!(committed, [41, 5, 2]);
        for ((owner, draft), copy) in owners.iter().zip(&drafts).zip(&copies) {
            let position = committed[owners.iter().position(|o| o == owner).unwrap()] - 1;
            for i in 0..=draft.len() {
                assert_eq!(&requests[owner].ids[..position + 1 + i], &copy[..position + 1 + i], "request {owner} row {i}");
            }
        }
        remove_drafts(&mut requests, &owners, &committed);
        let after: Vec<Vec<usize>> = requests.values().map(|r| r.ids.clone()).collect();
        assert_eq!(after, before);
        // The switch off: nothing was appended, nothing is removed.
        remove_drafts(&mut requests, &owners, &[]);
        assert_eq!(requests.values().map(|r| r.ids.clone()).collect::<Vec<_>>(), before);
        // A request gone between the two (it cannot be, inside one verify) is skipped.
        let committed = append_drafts(&mut requests, &owners[..2], &drafts[..2]);
        requests.remove(&8);
        remove_drafts(&mut requests, &owners[..2], &committed);
        assert_eq!(requests[&3].ids, before[0]);
    }

    /// The in-place verify contexts are appended after the launch's logit processors are
    /// planned (they read the committed tokens) and removed before the launch's result is
    /// checked, on the late-mask refusal path too.
    #[test]
    fn verify_appends_drafts_after_planning_and_removes_them_before_any_way_out() {
        let full = include_str!("serve_rank.rs");
        let this = &full[..full.find("#[cfg(test)]").expect("the tests")];
        let start = this.find("    fn verify(\n").expect("verify");
        let verify = &this[start..start + this[start..].find("\n    }\n").expect("end of fn")];
        let at = |needle: &str| verify.find(needle).unwrap_or_else(|| panic!("{needle}"));
        let order = [
            "self.stage_launch(&launch, LaunchKind::Verify)?;",
            "append_drafts(&mut self.requests, &row_requests, &draft_tokens)",
            "self.engine.step_verify(",
            "remove_drafts(&mut self.requests, &row_requests, &committed);\n                    // Read the masks anyway",
            "return Err(\"the verify launch did not ask for its grammar masks\".into());",
            "remove_drafts(&mut self.requests, &row_requests, &committed);\n        // A stage the target launch",
            "let tokens = tokens?;",
        ];
        for pair in order.windows(2) {
            assert!(at(pair[0]) < at(pair[1]), "{} before {}", pair[0], pair[1]);
        }
        assert_eq!(verify.matches("remove_drafts(").count(), 2);
        // Between the two, no `?` leaves the function (the closure's own returns stay inside it).
        let (appended, removed) = (at("append_drafts(&mut self.requests"), verify.rfind("remove_drafts(").unwrap());
        let between = &verify[appended..removed];
        let closure = between.find("let mut source = ||").expect("the late closure");
        let closure_end = closure + between[closure..].find("\n                };").expect("its end");
        for (i, _) in between.match_indices(")?;").chain(between.match_indices(")?\n")) {
            assert!((closure..closure_end).contains(&i) || between[..i].contains("// Read the masks anyway"),
                    "a `?` between the append and the removal: {}", &between[i.saturating_sub(80)..i + 3]);
        }
    }

    #[test]
    fn penalties_record_each_output_once_and_cover_the_verify_rows() {
        let sampled = RowParams::new(0.7, 1.0, 0).unwrap();
        let mut requests = BTreeMap::new();
        requests.insert(3, request(&[10, 11], &[20], penalties(), sampled));
        requests.insert(4, request(&[12], &[30], LogitProcessing::NONE, sampled));
        let mut owner = vec![None; 4];
        let launch = [(3, 0), (3, 1), (4, 0), (3, 2)];
        let prompt = plan_launch(&mut requests, &mut owner, &[(3, 0)], LaunchKind::Prompt).unwrap();
        assert!(prompt.is_empty(), "a prompt's first token has nothing to penalize");
        let first = plan_launch(&mut requests, &mut owner, &launch, LaunchKind::Verify).unwrap();
        assert_eq!(first.resets, vec![0]);
        assert_eq!(first.slot_of_row, vec![0, 0, -1, 0]);
        let record = PenaltyRecord { slot: 0, token: 20, frequency: 0.5, presence: 0.25, repetition: 1.5 };
        assert_eq!(first.records, vec![record]);
        assert_eq!(owner, vec![Some(3), None, None, None]);
        requests.get_mut(&3).unwrap().ids.extend([21, 20]);
        let second = plan_launch(&mut requests, &mut owner, &launch, LaunchKind::Verify).unwrap();
        assert!(second.resets.is_empty());
        let tokens: Vec<i32> = second.records.iter().map(|r| r.token).collect();
        assert_eq!(tokens, vec![21, 20]);
        let third = plan_launch(&mut requests, &mut owner, &launch, LaunchKind::Verify).unwrap();
        assert!(third.records.is_empty());
        release_penalty_slot(&mut owner, &requests[&3]);
        assert_eq!(owner, vec![None; 4]);
    }

    /// The bias goes on every row of its request; min-p rows are every sampled (non-greedy) row,
    /// verify rows included (unlike SGLang 0.5.22), each at the position it produces.
    #[test]
    fn logit_bias_and_min_p_cover_every_row_of_a_sampled_request() {
        let sampled = RowParams::new(0.8, 0.9, 40).unwrap();
        let bias = LogitProcessing { logit_bias: vec![(5, 2.0), (9, -100.0)], min_p: 0.1, ..LogitProcessing::NONE };
        let mut requests = BTreeMap::new();
        requests.insert(1, request(&[1, 2, 3], &[], bias.clone(), sampled));
        requests.insert(2, request(&[4], &[], LogitProcessing { min_p: 0.2, ..LogitProcessing::NONE }, RowParams::GREEDY));
        let mut owner = vec![None; 2];
        let prompt = plan_launch(&mut requests, &mut owner, &[(1, 0), (2, 0)], LaunchKind::Prompt).unwrap();
        assert_eq!(prompt.biases, vec![(0, 5, 2.0), (0, 9, -100.0)]);
        assert_eq!(prompt.min_p, vec![MinPRow { row: 0, min_p: 0.1, temperature: 0.8, top_k: 40, top_p: 0.9, seed: 7, position: 3 }]);
        assert!(prompt.slot_of_row.is_empty() && owner == vec![None, None]);
        let verify = plan_launch(&mut requests, &mut owner, &[(1, 0), (1, 1)], LaunchKind::Verify).unwrap();
        assert_eq!(verify.biases, vec![(0, 5, 2.0), (0, 9, -100.0), (1, 5, 2.0), (1, 9, -100.0)]);
        let positions: Vec<(usize, u64)> = verify.min_p.iter().map(|r| (r.row, r.position)).collect();
        assert_eq!(positions, vec![(0, 3), (1, 4)]);
        let no_top_k = RowParams::new(0.8, 1.0, 0).unwrap();
        requests.get_mut(&1).unwrap().params = no_top_k;
        let plain = plan_launch(&mut requests, &mut owner, &[(1, 0)], LaunchKind::Sampled).unwrap();
        assert_eq!(plain.min_p[0].top_k, VOCAB as i32);
        assert!(LogitProcessing::NONE.is_none() && !penalties().is_none() && !bias.is_none());
    }

    /// A row that allows nothing in the vocabulary would make every logit -inf; such a
    /// request fails alone instead of the rank.
    #[test]
    fn a_mask_row_without_an_allowed_token_is_detected() {
        use super::{mask_allows_any, BITMASK_WORDS};
        let mut row = vec![0u32; BITMASK_WORDS];
        assert!(!mask_allows_any(&row));
        // 4040 words hold exactly the 129,280-token vocabulary: the last bit is its last token.
        assert_eq!(BITMASK_WORDS * 32, super::VOCAB);
        row[BITMASK_WORDS - 1] = 1 << 31;
        assert!(mask_allows_any(&row));
        let mut eos_only = vec![0u32; BITMASK_WORDS];
        eos_only[0] = 1 << 1;
        assert!(mask_allows_any(&eos_only));
    }

    /// Prefix cache (ordering rules): the hit is installed before the
    /// prefill launch, the capture follows the launch that reached the snapshot point before
    /// the commit (so before the slot's next launch), and every way out of the rank finishes
    /// the request's cache entry.
    #[test]
    fn the_prefix_cache_installs_before_and_captures_right_after_the_prefill_launch() {
        let source = include_str!("serve_rank.rs");
        let body = |name: &str| {
            let start = source.find(name).expect(name);
            &source[start..start + source[start..].find("\n    }\n").expect("end")]
        };
        let prefill = body("    fn prefill(\n");
        let launch = prefill.find("self.engine.prefill_packed_sampled(&mut self.model, &packed").expect("launch");
        assert!(prefill.find("self.install_hits(rows)?").expect("install") < launch);
        assert!(prefill.find("self.capture_points(rows)").expect("capture") > launch);
        let finish = body("    fn finish_dispatch(");
        assert!(finish.find("self.prefill(rows, masks, &mut out)").unwrap() < finish.find("commit_with_counts").unwrap());
        assert!(finish.contains("self.finish_cached(&request, Some(finished.slot))"), "retired requests");
        assert!(
            finish.find("self.finish_cached(&request, Some(finished.slot))").unwrap()
                < finish.find("self.engine.release_slot(finished.slot)").unwrap(),
            "a generated-token capture reads the slot before its release"
        );
        let stop = body("    fn stop_now(");
        assert!(stop.find("self.finish_cached(&request, slot)").expect("stopped requests") < stop.find("self.engine.release_slot(slot)").unwrap());
        let verify = finish.find("counts = Some(self.verify(rows, masks, late.take(), &mut received, &mut out)?)").unwrap();
        assert!(verify < finish.rfind("self.snapshot_generated(rows)").unwrap(), "rings staged after the verify");
        assert!(finish.rfind("self.snapshot_generated(rows)").unwrap() < finish.find("commit_with_counts").unwrap());
        let submit = body("    pub fn submit_images(");
        assert!(submit.contains("prefix.finish(rid)?"), "a request the scheduler refuses");
        assert!(body("    pub fn submit(").contains("self.submit_images("), "submit is submit_images without images");
    }

    /// A request's images are checked before it is queued: sizes, span order and bounds, and the
    /// expanded ids (the first span row `IMAGE_START_ID`, the others `IMAGE_PAD_ID`, none outside).
    #[test]
    fn image_requests_are_checked_before_they_are_queued() {
        use super::{check_images, ServeImage};
        use crate::layer0::{IMAGE_PAD_ID, IMAGE_START_ID};
        let (s, p) = (IMAGE_START_ID as u32, IMAGE_PAD_ID as u32);
        let image = |start: usize, span: usize, w: usize, h: usize| ServeImage {
            start, span, rgb: std::sync::Arc::new(vec![0; w * h * 3]), width: w, height: h, source: (w, h),
        };
        // BOS, text, a 4-row image, text, a 3-row image, text.
        let prompt = [0, 11, s, p, p, p, 12, s, p, p, 13];
        let two = [image(2, 4, 4, 2), image(7, 3, 2, 2)];
        assert_eq!(check_images(&prompt, &two, true).unwrap(), [2..6, 7..10]);
        assert_eq!(check_images(&prompt, &two, false).unwrap_err(), "this engine was started without image input");
        let mut short = image(2, 4, 4, 2);
        short.rgb = std::sync::Arc::new(vec![0; 4 * 2 * 3 - 1]);
        assert!(check_images(&prompt, &[short, image(7, 3, 2, 2)], true).unwrap_err().contains("do not match its size"));
        assert!(check_images(&prompt, &[image(7, 3, 2, 2), image(2, 4, 4, 2)], true).unwrap_err().contains("ascending"));
        assert!(check_images(&prompt, &[image(2, 4, 4, 2), image(7, 5, 2, 2)], true).unwrap_err().contains("inside the prompt"));
        // A span that does not cover its image ids, or that covers text.
        assert!(check_images(&prompt, &[image(2, 3, 4, 2), image(7, 3, 2, 2)], true).unwrap_err().contains("outside every image span"));
        assert!(check_images(&prompt, &[image(1, 5, 4, 2), image(7, 3, 2, 2)], true).unwrap_err().contains("carries id"));
        // Only the first image registered: the second image's ids are outside every span.
        assert!(check_images(&prompt, &[image(2, 4, 4, 2)], true).unwrap_err().contains("outside every image span"));
        assert!(check_images(&prompt, &[image(2, 0, 4, 2)], true).unwrap_err().contains("empty"));
    }

    /// The warm-up's running counts are exactly the verify buckets' request counts.
    #[test]
    fn the_warm_up_ladder_passes_through_every_verify_bucket() {
        let total: usize = super::WARMUP_LADDER.iter().map(|&(n, _)| n).sum();
        let mut running = Vec::new();
        let mut left = total;
        for &(n, _) in &super::WARMUP_LADDER {
            running.push(left);
            left -= n;
        }
        assert_eq!(running, [32, 24, 16, 8, 4, 2, 1]);
        assert!(super::WARMUP_LADDER.windows(2).all(|w| w[1].1 >= w[0].1 + 16), "each step lasts 16 tokens");
    }

    #[test]
    fn a_launch_bitmask_has_one_row_per_launch_row() {
        use super::launch_bitmask;
        assert_eq!(launch_bitmask(&[None, None]), None);
        let (a, b) = ([1u32, 2, 3], [7u32, 8, 9]);
        let (indices, bits) = launch_bitmask(&[None, Some(&a[..]), None, Some(&b[..])]).unwrap();
        assert_eq!(indices, [1, 3]);
        assert_eq!(bits, [0, 0, 0, 1, 2, 3, 0, 0, 0, 7, 8, 9]);
    }

    #[test]
    fn logprobs_follow_the_emitting_rows() {
        use super::super::decode_native_sampler::RowLogprobs;
        use super::{logprob_rows, push_logprobs, ServeStep};
        assert_eq!((logprob_rows(None), logprob_rows(Some(0)), logprob_rows(Some(5))), (0, 1, 5));
        let row = |t: f32| Some(RowLogprobs { token: t, top: vec![(7, -0.1), (8, -2.0)] });
        // Two verify rows of one request (offset 1), the other request asked for none.
        let rows = vec![row(-9.0), row(-0.5), row(-0.25), None];
        let mut out = ServeStep::default();
        push_logprobs(&mut out, 3, Some(1), &rows, 1, &[7, 8]);
        push_logprobs(&mut out, 4, None, &rows, 3, &[9]);
        push_logprobs(&mut out, 3, Some(0), &rows, 0, &[5]);
        assert_eq!(out.logprobs.len(), 1);
        let (rid, list) = &out.logprobs[0];
        assert_eq!(*rid, 3);
        assert_eq!(list.iter().map(|t| (t.token, t.logprob, t.top.len())).collect::<Vec<_>>(),
                   [(7, -0.5, 1), (8, -0.25, 1), (5, -9.0, 0)]);
    }

    /// The fallback in `placeholder_decode` keys on the engine's refusal
    /// texts; a reworded refusal must fail here, not turn the fallback off.
    #[test]
    fn placeholder_refusals_match_the_engine() {
        let sources = [include_str!("decode_batch.rs"), include_str!("decode_batch_graph.rs")];
        for text in super::REAL_GRAPH_NOT_CAPTURED {
            let quoted = format!("\"{text}\"");
            assert!(sources.iter().any(|s| s.contains(&quoted)), "the engine no longer refuses with {quoted}");
        }
    }

    /// The GPU smoke of 2026-11-18 (r4) failed on its first decode: an empty
    /// rank enabled the graph placeholder before any real graph existed.
    /// `placeholder_decode` may only try the graph after a real decode, and
    /// both real decode paths of `step_finish` must count one.
    #[test]
    fn graph_placeholder_waits_for_a_real_decode() {
        let full = include_str!("serve_rank.rs");
        let this = &full[..full.find("#[cfg(test)]").expect("the tests")];
        let body = |name: &str| {
            let start = this.find(name).unwrap_or_else(|| panic!("{name}"));
            &this[start..start + this[start..].find("\n    }\n").expect("end of fn")]
        };
        let decode = body("fn placeholder_decode(");
        let guard = decode.find("self.real_decodes > 0").expect("the graph attempt is guarded");
        let enable = decode.find(".enable_placeholder_graph(").expect("the graph attempt");
        assert!(guard < enable, "the graph placeholder is tried before the guard");
        assert_eq!(this.matches(".enable_placeholder_graph(").count(), 1, "only placeholder_decode enables the graph");
        let step = body("fn finish_dispatch(");
        for call in ["self.sampled(rows, masks, &mut out)?;", "counts = Some(self.verify(rows, masks, late.take(), &mut received, &mut out)?);"] {
            let at = step.find(call).unwrap_or_else(|| panic!("{call}"));
            assert!(step[at..].trim_start_matches(call).trim_start().starts_with("self.real_decodes += 1;"),
                    "{call} is not followed by the real decode count");
        }
    }

    /// The serving worker runs `cli_main`'s device prelude (lib.rs) before it
    /// loads the model: the GPU smoke of 2026-11-18 failed on all
    /// ranks without the forward's stream, and CPU builds cannot see it at run time.
    #[test]
    fn open_runs_the_shared_device_prelude_before_the_model_loads() {
        let this = include_str!("serve_rank.rs");
        let open = &this[this.find("pub fn open(").expect("open")..];
        let prelude_at = open.find("crate::device_prelude(").expect("open calls the shared device_prelude");
        let load_at = open.find("prepare_generation_model(").expect("open loads the model");
        assert!(prelude_at < load_at, "device_prelude must run before the model loads");
        // The index chunk probe (diagnostics) needs the prelude and an empty device.
        let probe_at = open.find("index_chunk_probe::run_in_serve(").expect("open runs the probe hook");
        assert!(prelude_at < probe_at && probe_at < load_at, "the probe runs between the prelude and the load");
        assert!(!this.contains(&["fn device", "_prelude("].concat()), "no local copy of the prelude");
    }

    /// Abort: a waiting request leaves the queue (and the partial prefill of its
    /// slot is forgotten), a running one is planned no more, an unknown one is
    /// not stopped.
    #[test]
    fn abort_request_stops_waiting_and_running_requests() {
        use super::{abort_request, DecodeScheduler, PackedPrefillProgress};
        let mut scheduler = DecodeScheduler::new(8).unwrap();
        let mut progress = PackedPrefillProgress::default();
        scheduler.submit_with_output(1, 512, 16).unwrap();
        assert_eq!(abort_request(&mut scheduler, &mut progress, 1), Some(None));
        assert_eq!(abort_request(&mut scheduler, &mut progress, 1), None);
        assert_eq!(abort_request(&mut scheduler, &mut progress, 99), None);
        assert_eq!(scheduler.waiting_count(), 0);
    }

    /// Deferred draft read: a verify whose constrained rows send their drafts to the frontend
    /// reads the draft step back in `step_begin`, no other planned dispatch does; the drafts go to
    /// the requests that are still there, in draft-request order.
    #[test]
    fn deferred_drafts_are_read_back_where_they_are_needed_and_handed_out_in_order() {
        use super::super::decode_scheduler::{DecodeRow, PrefillRow, Work};
        use super::{hand_out_drafts, settles_in_begin, Planned, DSPARK_BLOCK};
        let rows = || {
            vec![DecodeRow { request: 3, slot: 0, position: 10 }, DecodeRow { request: 4, slot: 1, position: 20 }]
        };
        let decode = || Work::Decode { rows: rows(), graph_bucket: 2 };
        let grammar = |constrained: usize| move |index: usize| index == constrained;
        assert!(settles_in_begin(&decode(), &Planned::Verify, grammar(4)));
        assert!(!settles_in_begin(&decode(), &Planned::Verify, grammar(9)));
        for planned in [Planned::Sampled, Planned::Placeholder, Planned::Prefill] {
            assert!(!settles_in_begin(&decode(), &planned, grammar(3)));
        }
        let prefill = Work::Prefill(vec![PrefillRow { request: 3, slot: 0, tokens: 0..8, finishes_prompt: true }]);
        assert!(!settles_in_begin(&prefill, &Planned::Prefill, grammar(3)));

        let mut requests = BTreeMap::new();
        for index in [3, 4, 6] {
            requests.insert(index, request(&[1, 2], &[5], LogitProcessing::NONE, RowParams::GREEDY));
        }
        requests.get_mut(&6).unwrap().drafts = Some([9; DSPARK_BLOCK]);
        // Request 5 left between the launch and the readback.
        hand_out_drafts(&mut requests, vec![4, 5, 3], vec![[40; DSPARK_BLOCK], [50; DSPARK_BLOCK], [30; DSPARK_BLOCK]], None);
        assert_eq!(requests[&3].drafts, Some([30; DSPARK_BLOCK]));
        assert_eq!(requests[&4].drafts, Some([40; DSPARK_BLOCK]));
        assert_eq!(requests[&6].drafts, Some([9; DSPARK_BLOCK]), "not an owner");
        assert!(!requests.contains_key(&5));
        assert!(requests.values().all(|request| request.draft_source.is_none()), "switch off: no source");
        // Sampled drafts: each owner's index in the launch, request 5's index skipped with it.
        hand_out_drafts(&mut requests, vec![4, 5, 3], vec![[41; DSPARK_BLOCK], [51; DSPARK_BLOCK], [31; DSPARK_BLOCK]], Some(9));
        assert_eq!(requests[&4].draft_source, Some(super::DraftSource { generation: 9, index: 0 }));
        assert_eq!(requests[&3].draft_source, Some(super::DraftSource { generation: 9, index: 2 }));
        assert_eq!(requests[&6].draft_source, None);
    }

    /// Deferred draft read (ordering rules): every launched draft step is pending until
    /// `settle_draft` reads it back, which happens before any device work of the next dispatch,
    /// before a constrained verify hands drafts to the frontend, before a cache flush and on an
    /// idle group; a verify row refuses to read drafts while one is pending; off, the readback
    /// follows the launch. The engine refuses a forward while a draft step is pending, and the
    /// KV chunks of a request retired meanwhile stay mapped until a device sync.
    #[test]
    fn a_deferred_draft_step_is_read_back_before_anything_uses_it() {
        let full = include_str!("serve_rank.rs");
        let this = &full[..full.find("#[cfg(test)]").expect("the tests")];
        let body = |name: &str| {
            let start = this.find(name).unwrap_or_else(|| panic!("{name}"));
            &this[start..start + this[start..].find("\n    }\n").expect("end of fn")]
        };
        assert!(!this.contains(".step_draft("), "every draft step goes through launch_draft and settle_draft");
        assert_eq!(this.matches(".finish_draft()").count(), 1, "settle_draft is the only readback");
        let deferred = "self.pending_draft = Some(";
        let off = "if !self.defer_draft_read {";
        for (name, owners) in [("    fn verify(\n", "owners);"), ("    fn placeholder_decode(", "Vec::new());")] {
            let function = body(name);
            let launch = function.find("self.engine.launch_draft(").unwrap_or_else(|| panic!("{name} launches"));
            let pending = function.find(&format!("{deferred}{owners}")).unwrap_or_else(|| panic!("{name} keeps the owners"));
            let settle = function.find(off).unwrap_or_else(|| panic!("{name} reads back when off"));
            assert!(function[settle + off.len()..].trim_start().starts_with("self.settle_draft(true)?;"), "{name}");
            assert!(launch < pending && pending < settle, "{name}");
        }
        assert_eq!(this.matches("self.engine.launch_draft(").count(), 2);
        let finish = body("    fn finish_dispatch(");
        let settle = finish.find("self.settle_draft(true)?;").expect("finish_dispatch reads back");
        assert!(settle < finish.find("match (&dispatch.work, planned) {").expect("the dispatch"));
        let begin = body("    pub fn step_begin(");
        let planned = begin.find("self.plan_step()?;").unwrap();
        let settle = begin.find("self.settle_draft(true)?;").expect("step_begin reads back");
        assert!(planned < settle && settle < begin.find("self.verify_draft(row)?").unwrap());
        assert!(body("    fn verify_draft(").find("if self.pending_draft.is_some() {").expect("guard") < body("    fn verify_draft(").find("request.drafts").unwrap());
        let flush = body("    pub fn flush_prefix_cache_tiers(");
        assert!(flush.find("busy: the rank holds requests").unwrap() < flush.find("self.settle_draft(false)?;").expect("flush"));
        assert!(body("    pub fn idle(").contains("self.settle_draft(false)"));
        let decode = include_str!("decode_batch.rs");
        assert!(decode.contains(
            "if self.draft_pending.is_some() {\n            return Err(\"A decode dispatch cannot run before the pending draft step is read back\".into());"
        ));
        assert!(include_str!("prefill_batch_forward.rs").contains(
            "if self.draft_pending() {\n            return Err(\"A packed prefill cannot run before the pending draft step is read back\".into());"
        ));
        let arena = include_str!("kv_arena.rs");
        let take = &arena[arena.find("    fn take_chunk(").unwrap()..];
        assert!(take[..take.find("\n    }\n").unwrap()].contains("self.reclaim_idle()?;"), "the pool reclaims through reclaim_idle");
        // Every unmap in the arena is reclaim_idle's, after its device synchronisation: a new unmap
        // path elsewhere (one that could pull a chunk from under a kernel in flight) fails here.
        let reclaim = arena.find("    pub(crate) fn reclaim_idle(").expect("reclaim_idle");
        let reclaim_end = reclaim + arena[reclaim..].find("\n    }\n").expect("end of reclaim_idle");
        let sync = reclaim + arena[reclaim..reclaim_end].find("self.device.sync()?;").expect("reclaim_idle syncs");
        let unmaps: Vec<usize> = arena.match_indices("self.device.unmap(").map(|(at, _)| at).collect();
        assert!(!unmaps.is_empty() && unmaps.iter().all(|&at| sync < at && at < reclaim_end),
                "every unmap is in reclaim_idle, after its sync: {unmaps:?} (sync at {sync}, end {reclaim_end})");
        assert!(arena.contains("fn sync(&self) -> Result<(), String> {\n            crate::cudamem::device_sync()\n        }"),
                "the CUDA device's sync is a device synchronisation");
    }
}

#[cfg(test)]
mod branch_snapshot_tests {
    use super::*;

    #[test]
    fn the_branch_point_is_an_extra_capture_only_when_on_and_before_the_snapshot_point() {
        let admission = CacheAdmission { hit: 0, pages: Vec::new(), state_slot: None, snapshot_point: Some(3840), branch_point: Some(2048) };
        assert_eq!(branch_point_of(&admission, false), None);
        assert_eq!(branch_point_of(&admission, true), Some(2048));
        let plain = CacheAdmission { branch_point: None, ..admission.clone() };
        assert_eq!(branch_point_of(&plain, true), None);
        let no_end = CacheAdmission { snapshot_point: None, ..admission.clone() };
        assert_eq!(branch_point_of(&no_end, true), None);
        let past = CacheAdmission { branch_point: Some(3840), ..admission };
        assert_eq!(branch_point_of(&past, true), None);
    }

    #[test]
    fn the_switch_reads_0_or_1() {
        assert!(!branch_snapshot_from(None));
        assert!(!branch_snapshot_from(Some("0")));
        assert!(branch_snapshot_from(Some("1")));
        assert!(branch_snapshot_from(Some("true")));
        assert!(std::panic::catch_unwind(|| branch_snapshot_from(Some("2"))).is_err());
    }
}
