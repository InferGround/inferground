//! Complete native 78-layer capacity composition over actual rank-local plans, with the
//! optional MTP layer 78 (speculative drafts) after the trunk's LM head in every step.
//! This bring-up profile is independent from the frozen short-request entry.
pub use super::capacity_nn::{Bundle, Bundles};
use super::capacity_requests::Commit;
use super::capacity_torch_cache::TorchCache;
pub use super::capacity_requests::{Chunk, PlacementRows, Requests};
use super::{
    ComputeMode, EagerForwardDevice, ForwardDeviceConfig, HostBytes, ShapeIndex, capacity_nn,
    capacity_requests, sync_kernel_writes,
};
use std::sync::atomic::{AtomicU64, Ordering};
static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);
use crate::r5_native_mla::{
    packed::Decoder,
    projection::{self, Bank, PathKind},
};
use crate::rank_arena::ArenaDevice;
use crate::serving_batch::{MAX_ACTIVE_PER_RANK, PackedBatch, RequestPhase};
use crate::{Error, Model, Result, serving_dsa, serving_mla};
use glm53_kernels::glm53::r5_greedy::{Reduced, RowsWorkspace as GreedyRows};
use glm53_kernels::host::{DeviceBuf, Event, H2dRecord, Stream, current_device_index, device_memory_info};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("capacity-forward: {value}"))
}
#[derive(Clone, Copy)]
pub struct Options {
    pub rank: u8,
    pub resident_tokens: u32,
    pub chunk_rows: usize,
    pub score_bytes: u64,
    pub active_per_rank: u32,
    /// Host the MTP layer 78 and draft one token per output in every step.
    pub mtp: bool,
    /// Drafts per request with the MTP layer: 1 (EAGLE 1-1-2), or more with the layer applied
    /// again in one MTP-only step per further draft (two or three; vLLM's repeated
    /// single layer).
    pub mtp_drafts: u8,
    /// Replay a CUDA graph for verify steps of the full shape (every rank's
    /// `output_rows()` verify rows), captured after one eager step at that shape.
    pub verify_graph: bool,
    /// Verify passes compute the shared MLP on a second stream beside the router
    /// and the MoE dispatch.
    pub verify_shared_overlap: bool,
}
impl Options {
    pub(crate) fn step_requests(self) -> usize {
        (self.active_per_rank as usize).min(serving_dsa::MAX_DSA_SEQUENCES_PER_STEP)
    }
    /// Greedy rows per step: one per output request, two for a verify request.
    pub(crate) fn output_rows(self) -> usize {
        self.step_requests() * (1 + if self.mtp { usize::from(self.mtp_drafts) } else { 0 })
    }

    pub fn validate(self) -> Result<()> {
        // Each refusal names the key: the launcher shows it to the user (`check_settings`).
        if self.verify_graph && (!self.mtp || self.mtp_drafts < 2) {
            return Err(error("verify_graph = true needs mtp_drafts of 2 or more"));
        }
        if self.verify_graph && cfg!(feature = "digest") {
            return Err(error("verify_graph = true needs a build without digests"));
        }
        if self.verify_shared_overlap && cfg!(feature = "digest") {
            return Err(error("the verify shared overlap needs a build without digests"));
        }
        if self.rank >= 8 {
            return Err(error("rank must be 0 to 7"));
        }
        let most = crate::serving_batch::MAX_RESIDENT_TOKENS;
        if self.resident_tokens == 0 || !self.resident_tokens.is_multiple_of(128) || self.resident_tokens > most {
            return Err(error(format!("resident_tokens must be a multiple of 128, at most {most}")));
        }
        if !(1..=MAX_ACTIVE_PER_RANK).contains(&self.active_per_rank) {
            return Err(error(format!("active_per_rank must be 1 to {MAX_ACTIVE_PER_RANK}")));
        }
        // At least one row per active request, and more than 64 with MTP.
        let least = if self.mtp { self.active_per_rank.max(65) } else { self.active_per_rank } as usize;
        let most = crate::serving_batch::MAX_STEP_ROWS;
        if !(least..=most).contains(&self.chunk_rows) {
            return Err(error(format!("chunk_rows must be {least} to {most}")));
        }
        let most = crate::serving_batch::MAX_MTP_DRAFTS;
        if !(1..=most).contains(&usize::from(self.mtp_drafts)) || (!self.mtp && self.mtp_drafts != 1) {
            return Err(error(format!("mtp_drafts must be 0 to {most}")));
        }
        if self.score_bytes > 512 << 20 || self.score_bytes < (u64::from(self.resident_tokens) + 128) * 16 {
            return Err(error("score_bytes must be at most 512 MiB and hold 16 bytes per resident token"));
        }
        Ok(())
    }
}
pub struct Artifacts {
    pub nn: Bundles,
    pub leaves: PathBuf,
    pub fp8: PathBuf,
    pub sdk: PathBuf,
    pub rope: PathBuf,
    pub projection: PathBuf,
}
struct ModelBytes<'a>(&'a Model);
impl HostBytes for ModelBytes<'_> {
    fn bytes_for(&self, name: &str, len: usize) -> Result<Vec<u8>> {
        use super::capacity_worker::startup_detail as detail;
        let started = std::time::Instant::now();
        let body = self.0.read_entry(name)?;
        detail::add(&detail::CHECKPOINT_READ_NS, started);
        detail::CHECKPOINT_READ_BYTES
            .fetch_add(body.len() as u64, std::sync::atomic::Ordering::Relaxed);
        if body.len() != len {
            return Err(error(format!("actual tensor extent changed: {name}")));
        }
        Ok(body)
    }
    fn bytes_at(&self, name: &str, offset: u64, len: usize) -> Result<Vec<u8>> {
        self.0.read_entry_range(name, offset, len as u64)
    }
    /// Independent tensors read by `READ_THREADS` workers, returned in request order.
    /// Reading is byte-preserving, so the parallel split cannot change any byte.
    fn bytes_for_many(&self, reqs: &[(String, usize)]) -> Result<Vec<Vec<u8>>> {
        use std::sync::Mutex as Slot;
        use std::sync::atomic::AtomicUsize;
        let next = AtomicUsize::new(0);
        let slots: Vec<Slot<Option<Result<Vec<u8>>>>> = (0..reqs.len()).map(|_| Slot::new(None)).collect();
        std::thread::scope(|scope| {
            for _ in 0..READ_THREADS.min(reqs.len()) {
                scope.spawn(|| {
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some((name, len)) = reqs.get(index) else {
                            break;
                        };
                        let read = self.bytes_for(name, *len);
                        *slots[index].lock().unwrap_or_else(|e| e.into_inner()) = Some(read);
                    }
                });
            }
        });
        slots
            .into_iter()
            .map(|slot| {
                slot.into_inner()
                    .unwrap_or_else(|e| e.into_inner())
                    .unwrap_or_else(|| Err(error("parallel checkpoint read left a request unread")))
            })
            .collect()
    }
}
/// CPU time of the calling thread (CLOCK_THREAD_CPUTIME_ID) in nanoseconds; 0 on error.
fn thread_cpu_ns() -> u64 {
    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }
    unsafe extern "C" {
        fn clock_gettime(clock: i32, value: *mut Timespec) -> i32;
    }
    const CLOCK_THREAD_CPUTIME_ID: i32 = 3;
    let mut value = Timespec { tv_sec: 0, tv_nsec: 0 };
    if unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut value) } != 0 {
        return 0;
    }
    (value.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(value.tv_nsec as u64)
}
/// Checkpoint reader threads per rank (eight ranks share the host page cache).
const READ_THREADS: usize = 16;
/// Paged decode: decode steps score the paged index-K cache directly (`libmqa_paged.so`). Turning
/// this off returns every step to the gather path.
const PAGED_DECODE: bool = true;
/// The MTP layer's `eh_proj` GEMM leaf (`native/capacity/mtp.c`, `capacity-build-mtp.py`).
/// The MTP leaf: the 1,024-row build, the 4,096-row build (the same source
/// with `-DGLM53_CAPACITY_ROWS=4096`, `scripts/glm53/capacity-build-leaves-rows.py`), and
/// that build with a batched LM head of 128 rows for three drafts
/// (`--mtp-head-rows 128`).
const MTP_LEAF_SHA: [&str; 4] = [
    "34db88ec0671ae8f5db511bf79f5168ab9b3ce61ed638a8d85af2450b7851113",
    "aa35edad2000776067d87ba81316ff2b837848e2b8f3ba66183258863f04b946",
    "589dd6b1d9b1bc373830a8f3d4b755ebb8c26c030e33598a62b3ef5ea3630616",
    // A head of 256 rows for seven drafts (`--mtp-head-rows 256`).
    "5fdb7b03449ec5d7c45d7677dd79e7f00854d688037b626bd0367b018cf09762",
];
/// A leaf whose bytes are one of the qualified builds `shas`.
fn leaf(directory: &Path, name: &'static str, shas: &[&str]) -> Result<serving_dsa::Library> {
    let path = directory.join(name);
    let meta = std::fs::symlink_metadata(&path).map_err(error)?;
    if !meta.is_file() {
        return Err(error("original leaf must be an actual file"));
    }
    let body = std::fs::read(path).map_err(error)?;
    if !shas.contains(&crate::mtp_head::sha256_hex(&body).as_str()) {
        return Err(error(format!("original leaf SHA changed: {name}")));
    }
    Ok(serving_dsa::Library {
        directory: directory.to_owned(),
        bytes: body.len(),
        fnv1a64: super::fnv1a64_bytes(&body),
    })
}
#[derive(Debug)]
pub struct Prediction {
    pub request_id: u32,
    pub token_id: u32,
}
pub struct Output {
    /// The step's emitted tokens in request order; a verify request that accepted its
    /// draft appears twice, the accepted draft first.
    pub predictions: Vec<Prediction>,
    /// The greedy token of every output row (one per request, two per verify request),
    /// in the order of `complete_logits`.
    pub rows: Vec<Prediction>,
    pub epoch: u64,
    /// Present only for explicit numerical qualification, never required by sampling.
    pub complete_logits: Option<Vec<Vec<f32>>>,
    /// GPU timeline span of this step, first to last enqueued operation (ms).
    pub gpu_ms: f32,
    /// GPU timeline gap from the previous step's last operation to this step's first (ms).
    pub gpu_gap_ms: Option<f32>,
    /// Host time from the step's first enqueue to its last, before the final wait (ms).
    pub host_enqueue_ms: f32,
    /// CPU time the forward thread used over the same interval (ms): close to
    /// `host_enqueue_ms` means launch-bound, much lower means blocked in waits.
    pub host_enqueue_cpu_ms: f32,
    /// MTP drafts: with the MTP layer, one per output request in request order, the
    /// greedy token of the MTP head on the row of the request's last emitted token.
    pub drafts: Option<Vec<Prediction>>,
    /// Host time of this step per layer stage (`HOST_STAGES`), MTP-only step included (ms).
    pub host_stage_ms: Vec<f32>,
    /// How this step ran: 0 eager, 1 captured into the verify graph (and replayed
    /// once), 2 replayed from it.
    pub verify_graph: u8,
    /// The same for the step's MTP-only second draft.
    pub verify_graph_b: u8,
    /// Debug-only step profile (`GLM53_DEBUG_STEP_PROFILE`): GPU span of the second draft
    /// and the GPU gap from this step's end to its start (ms).
    pub gpu_b_ms: Option<f32>,
    pub gpu_ab_gap_ms: Option<f32>,
    /// Debug-only deeper drafts (`GLM53_DEBUG_EXTRA_DRAFTS`): per output request, in request
    /// order, the drafts of the MTP-only passes after the configured ones. Never verified.
    pub unverified_drafts: Option<Vec<Vec<u32>>>,
    /// Device sampling: per request that asked for logprobs, one per emitted token, in
    /// the order of `predictions`.
    pub logprobs: Vec<(u32, Vec<super::capacity_sampler::TokenLogprob>)>,
    /// Requests this step could not serve, with the reason (non-finite logits, a device
    /// sampling result that is not a decision, sampling that would overflow): each has one
    /// placeholder prediction (and draft) the service drops before it ends the request
    /// alone; the step and every other request are unaffected.
    pub failed: Vec<(u32, String)>,
    /// Debug-only layer digest table of this step (`digest` feature).
    #[cfg(feature = "digest")]
    pub digest: Option<Vec<u64>>,
}
/// The digest-only negative-control switch of the MTP path (`unshifted`, `swapped` or
/// `always_accept`).
#[cfg(feature = "digest")]
pub(crate) fn mtp_debug_input() -> Option<&'static str> {
    static VALUE: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| match std::env::var("GLM53_DEBUG_MTP_INPUT").as_deref() {
        Ok("unshifted") => Some("unshifted"),
        Ok("swapped") => Some("swapped"),
        Ok("always_accept") => Some("always_accept"),
        Ok("second_row0") => Some("second_row0"),
        _ => None,
    })
}
/// Debug-only step profile switch (`GLM53_DEBUG_STEP_PROFILE=1`): time the second draft on
/// the GPU and report the host stages in service step events. Off, no event is recorded.
pub(crate) fn step_profile() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("GLM53_DEBUG_STEP_PROFILE").as_deref() == Ok("1"))
}
/// Debug-only fault injection (`GLM53_DEBUG_NONFINITE_SEED=S`): the final greedy reduction of
/// every output row of a device-sampled request whose seed is `S` reads as non-finite, as it
/// does when the model's logits there hold a NaN. Tests the handling of non-finite logits on
/// a real service; off (the default), nothing changes.
pub(crate) fn nonfinite_seed() -> Option<u64> {
    static VALUE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("GLM53_DEBUG_NONFINITE_SEED").ok().and_then(|v| v.parse().ok()))
}
/// [`nonfinite_seed`] over one step: per output row (output order), whether its reduction
/// reads as non-finite. `owners` are the step's (request, span) in output order, `sampled`
/// the device-sampled ones by owner index.
fn injected_nonfinite(owners: &[(u32, usize)], sampled: &[(usize, super::capacity_sampler::StepRequest)]) -> Vec<bool> {
    nonfinite_rows(nonfinite_seed(), owners, sampled)
}
fn nonfinite_rows(
    seed: Option<u64>,
    owners: &[(u32, usize)],
    sampled: &[(usize, super::capacity_sampler::StepRequest)],
) -> Vec<bool> {
    let Some(seed) = seed else { return Vec::new() };
    owners
        .iter()
        .enumerate()
        .flat_map(|(owner, &(_, span))| {
            let hit = sampled.iter().any(|(index, r)| *index == owner && r.sampling.seed == seed);
            std::iter::repeat_n(hit, span)
        })
        .collect()
}
/// A reduction as [`injected_nonfinite`] makes it read.
fn injected(reduced: Reduced, nonfinite: bool) -> Reduced {
    match reduced {
        Reduced::Token(id) if nonfinite => Reduced::NonFinite(id),
        other => other,
    }
}
/// Debug-only measurement of deeper drafts (`GLM53_DEBUG_EXTRA_DRAFTS=n`, 1 to 8): `n` more
/// MTP-only passes per step after the configured drafts. Their drafts are reported in the
/// service step events and never verified, so the emitted tokens do not change.
pub(crate) fn extra_drafts() -> u32 {
    static VALUE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("GLM53_DEBUG_EXTRA_DRAFTS")
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|count| (1..=8).contains(count))
            .unwrap_or(0)
    })
}
/// Debug-only measurement (`GLM53_DEBUG_DRAFT_ACCEPT=n`, 1 to 999): the scheduler lets a
/// draft reach verification unchanged with probability n / 1000 (see
/// `RankScheduler::set_draft_accept`).
pub(crate) fn draft_accept() -> Option<u16> {
    static VALUE: std::sync::OnceLock<Option<u16>> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("GLM53_DEBUG_DRAFT_ACCEPT")
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|share| (1..=999).contains(share))
    })
}
/// Debug-only measurement (`GLM53_DEBUG_FIRST_CHUNK=n`, a positive multiple of 128): every
/// prompt longer than n tokens is prefilled in a first chunk of n tokens and the rest in later
/// steps, the extend a request continues from after a prefix-cache hit of n tokens.
pub(crate) fn first_chunk() -> Option<usize> {
    static VALUE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("GLM53_DEBUG_FIRST_CHUNK")
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|tokens: &usize| *tokens > 0 && tokens.is_multiple_of(128))
    })
}
/// Debug-only measurement (`GLM53_DEBUG_VERIFY_EXTEND=1`): the service runs its pure verify
/// steps in the extend collective mode, the path the verify rows of a mixed step take, with
/// no prompt rows on any rank.
pub(crate) fn verify_extend() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("GLM53_DEBUG_VERIFY_EXTEND").as_deref() == Ok("1"))
}
/// The inputs of one request's next draft: (request, its previous draft, index of the
/// row whose post-norm MTP hidden it reads among the draft rows of the pass before).
type SecondDraft = (u32, u32, u32);

/// Waits for the grammar masks that were not there when a step was planned: per request id, the
/// bitmask of each of its rows. Asked once, before the step samples.
pub type LateMasks<'a> = dyn FnMut() -> Result<Vec<(u32, Vec<Arc<[u32]>>)>> + 'a;
/// MTP input ids and greedy-key destinations of one rank's rows.
///
/// `tokens` are the local rows' input tokens, `spans` each sequence's local rows and
/// `outputs` the local rows of the greedy keys, in key order. A row's MTP id is the token
/// that follows it: an output row's own greedy token (placeholder 0 here, written on the
/// device; for a verify request both rows, `[t0, t1]`); otherwise the next row's input
/// token, and after a sequence's last row the given next prompt token, which also wins
/// over an observed output of a non-final chunk. `dest[i]` is the row that takes greedy
/// key `i`, or -1; it is empty when no row does.
fn mtp_inputs(
    tokens: &[u32],
    spans: &[(u32, std::ops::Range<usize>)],
    outputs: &[usize],
    next_tokens: &[(u32, u32)],
) -> Result<(Vec<u32>, Vec<i32>)> {
    let mut ids = tokens.to_vec();
    let mut dest = vec![-1i32; outputs.len()];
    for (request, rows) in spans {
        if rows.is_empty() || rows.end > tokens.len() {
            return Err(error("MTP sequence rows are outside the local plan"));
        }
        let tail = rows.end - 1;
        let next = next_tokens.iter().find(|(r, _)| r == request).map(|(_, t)| *t);
        for row in rows.clone() {
            let key = outputs.iter().position(|&o| o == row);
            ids[row] = match (key, row == tail, next) {
                (_, true, Some(token)) => token,
                (Some(key), _, _) => {
                    dest[key] = row as i32;
                    0
                }
                (None, false, _) => tokens[row + 1],
                (None, true, None) => {
                    return Err(error("MTP needs the next token of a chunk that has no output"));
                }
            };
        }
    }
    if dest.iter().all(|&row| row < 0) {
        dest.clear();
    }
    Ok((ids, dest))
}
/// Host time per layer stage of the current step (host profile), in `HOST_STAGES` order.
/// Stages 7..19 split `contribution` and `prepare` (the NN owner's calls). Stages 19..
/// time the step's two cold starts outside the layers: the plan and owner begins before
/// the first layer, the final wait, readback and commit, and the second draft. Stages 29..
/// split the replayed steps: restage and launch of the verify graph, and restage,
/// launch and final wait of the second draft's graph.
pub const HOST_STAGES: [&str; 34] = [
    "prepare", "absorb_q", "main_mla", "dsa", "attention", "restore_v", "contribution",
    "c.attn_out", "c.post_norm", "c.shared_mlp", "c.router", "c.moe", "c.merge_save",
    "p.input_norm", "p.qkv_a", "p.qkv_norm", "p.query_b", "p.kv_split", "p.indexer",
    "s.plan", "i.prep", "b.nn", "b.mla_dsa", "i.tail", "i.sync", "i.read", "s.commit",
    "d.prep", "d.rest", "a.restage", "a.launch", "d.restage", "d.launch", "d.sync",
];
const STAGE_COUNT: usize = HOST_STAGES.len();
thread_local! {
    static HOST_STAGE_NS: std::cell::Cell<[u64; STAGE_COUNT]> = const { std::cell::Cell::new([0; STAGE_COUNT]) };
}
pub(crate) fn host_mark(stage: usize, since: &mut std::time::Instant) {
    let now = std::time::Instant::now();
    let spent = now.duration_since(*since).as_nanos() as u64;
    HOST_STAGE_NS.with(|cell| {
        let mut all = cell.get();
        all[stage] += spent;
        cell.set(all);
    });
    *since = now;
}
fn take_host_stages() -> Vec<f32> {
    HOST_STAGE_NS.with(|cell| cell.replace([0; STAGE_COUNT])).iter().map(|&ns| ns as f32 / 1e6).collect()
}
/// One model layer over this rank's plan rows: NN projections, main MLA append and view,
/// DSA selection, sparse attention, value restoration and the NN contribution (MoE
/// included). A rank without rows still joins the layer's collectives.
///
/// # Safety
/// As the owners' `layer`, `full` and `attend`: every buffer stays alive until the stream
/// has run the launches.
#[allow(clippy::too_many_arguments)]
unsafe fn layer_pass<D: ArenaDevice>(
    nn: &mut capacity_nn::Layers,
    bank: &mut Bank,
    decoder: &mut Decoder,
    main: &mut serving_mla::Step<'_, '_, '_, D>,
    dsa: &mut serving_dsa::Step<'_, '_, '_, D>,
    stream: &Stream,
    plan: &PackedBatch<'_, D>,
    local: &std::ops::Range<usize>,
    layer: u16,
) -> Result<()> {
    let mut since = std::time::Instant::now();
    let mut inputs = nn.prepare(stream, layer)?;
    host_mark(0, &mut since);
    if local.is_empty() {
        dsa.idle(layer)?;
        let empty = DeviceBuf::from_dev_ptr(inputs.query.ptr().cast_mut(), 0);
        unsafe {
            main.layer(
                layer,
                serving_mla::Projection {
                    query: &mut inputs.query,
                    kv_projection: &mut inputs.kv,
                    normalized_latent: &inputs.latent,
                    absorbed_nope: &empty,
                },
            )?
        };
        drop(inputs);
        nn.finish_layer(stream, layer, &empty)?;
        return Ok(());
    }
    let absorbed = unsafe {
        bank
            .project(stream, layer, local.len(), &inputs.query, PathKind::Query)?
    };
    let absorbed_nope =
        unsafe { absorbed.buffer(stream, layer, local.len(), PathKind::Query)? };
    host_mark(1, &mut since);
    capacity_digest!(stream, layer, "absorbed", absorbed_nope, local.len() * 64 * 512 * 2, local.len());
    let main_view = unsafe {
        main.layer(
            layer,
            serving_mla::Projection {
                query: &mut inputs.query,
                kv_projection: &mut inputs.kv,
                normalized_latent: &inputs.latent,
                absorbed_nope,
            },
        )?
    };
    drop(absorbed);
    host_mark(2, &mut since);
    let selection = match &inputs.index {
        Some(index) => unsafe {
            dsa.full(
                layer,
                serving_dsa::Projection {
                    query: &index.query,
                    key_and_gates: &index.key_and_gates,
                    gamma: index.gamma,
                    beta: index.beta,
                },
            )?
        },
        None => dsa.shared(layer)?,
    };
    host_mark(3, &mut since);
    #[cfg(feature = "digest")]
    {
        let (raw, physical, _) = unsafe { selection.buffers(stream)? };
        let rows = selection.rows();
        capacity_digest!(stream, layer, "select_raw", raw, rows * 2048 * 4, rows);
        capacity_digest!(stream, layer, "select_physical", physical, rows * 2048 * 4, rows);
    }
    let latent = unsafe { decoder.attend(stream, plan, &main_view, &selection)? };
    host_mark(4, &mut since);
    capacity_digest!(
        stream,
        layer,
        "attention_latent",
        unsafe { latent.buffer(stream)? },
        local.len() * 64 * 512 * 2,
        local.len()
    );
    capacity_digest!(
        stream,
        layer,
        "attention_check",
        unsafe { latent.check_buffer(stream)? },
        local.len() * 64 * 512 * 2,
        local.len()
    );
    #[cfg(feature = "digest-poison")]
    {
        let bytes = local.len() * 64 * 512 * 2;
        super::capacity_digest::count_nonfinite(
            stream,
            layer,
            "attention_nonfinite",
            unsafe { latent.buffer(stream)? },
            bytes,
            local.len(),
        )?;
        super::capacity_digest::count_nonfinite(
            stream,
            layer,
            "attention_check_nonfinite",
            unsafe { latent.check_buffer(stream)? },
            bytes,
            local.len(),
        )?;
    }
    let restored = unsafe {
        bank.project(
            stream,
            layer,
            local.len(),
            latent.buffer(stream)?,
            PathKind::Value,
        )?
    };
    drop(inputs);
    let restored_value =
        unsafe { restored.buffer(stream, layer, local.len(), PathKind::Value)? };
    capacity_digest!(stream, layer, "restored", restored_value, local.len() * 64 * 256 * 2, local.len());
    host_mark(5, &mut since);
    nn.finish_layer(stream, layer, restored_value)?;
    host_mark(6, &mut since);
    Ok(())
}
/// The trunk's LM head over the output rows and their greedy reduction.
fn target_head(
    nn: &mut capacity_nn::Layers,
    greedy: &mut GreedyRows,
    stage: &DeviceBuf,
    stream: &Stream,
    last: &[usize],
    wide: bool,
) -> Result<Vec<DeviceBuf>> {
    let logits = nn.finish(stream, last, wide)?;
    reduce_rows(greedy, stage, stream, &logits)?;
    Ok(logits)
}
/// One greedy reduction over contiguous logits rows, keys queued into `stage`.
fn reduce_rows(
    greedy: &mut GreedyRows,
    stage: &DeviceBuf,
    stream: &Stream,
    logits: &[DeviceBuf],
) -> Result<()> {
    let Some(first) = logits.first() else {
        return Ok(());
    };
    // The NN writes the output rows contiguously; reduce them in one call.
    let base = first.ptr() as usize;
    if logits
        .iter()
        .enumerate()
        .any(|(index, row)| row.ptr() as usize != base + index * 154880 * 4)
    {
        return Err(error("model output rows are not contiguous"));
    }
    let block = DeviceBuf::from_dev_ptr(first.ptr().cast_mut(), logits.len() * 154880 * 4);
    greedy
        .launch_and_queue(stream, &block, logits.len() as u32, stage)
        .map_err(error)
}
/// How a step runs relative to the verify graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GraphMode {
    Eager = 0,
    Captured = 1,
    Replayed = 2,
}
/// Eager steps of one exact local shape before it is captured (its first-use loads
/// are done after the first; the rest keep rare shapes eager).
const GRAPH_WARMUP: u32 = 8;
/// The graphs per step kind and context bound. With short contexts a rank is full or in its
/// tail; with long ones the pool decides how many requests it holds, so it meets more shapes.
const fn graph_shapes(context: u32) -> usize {
    if context <= crate::serving_batch::DECODE_CONTEXTS[0] { 8 } else { 16 }
}
/// The shape of a captured step: its kind, its local rows (the full 96 / 32, and the few small
/// shapes of the tail, 0, 3, 6 / 0, 1, 2), the rows of one request, and the context bound its
/// kernels were launched with (`serving_batch::decode_context`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct GraphKey {
    mtp_only: bool,
    rows: usize,
    request_rows: usize,
    context: u32,
}
impl GraphKey {
    /// The key of a decode step whose longest local context is `longest`; none if the paged
    /// score's rows at that bound exceed its buffer (the step then bounds them by `longest`).
    fn new(mtp_only: bool, rows: usize, request_rows: usize, longest: u32, score_bytes: u64) -> Option<Self> {
        let context = crate::serving_batch::decode_context(crate::serving_batch::CollectiveMode::Decode, longest);
        (rows as u64 * u64::from(context) * 4 <= score_bytes).then_some(Self { mtp_only, rows, request_rows, context })
    }
}
/// The verify graphs, one per exact local shape, all in the first graph's private pool. Exact
/// shapes need no padding, so every replay is the eager step.
#[derive(Default)]
struct VerifyGraphs {
    slots: std::collections::BTreeMap<GraphKey, GraphSlot>,
}
#[derive(Default)]
struct GraphSlot {
    eager: u32,
    captured: Option<Captured>,
}
impl VerifyGraphs {
    /// How a step of `key`'s shape runs; counts its eager steps.
    fn mode(&mut self, key: GraphKey) -> GraphMode {
        let same = |k: &GraphKey| (k.mtp_only, k.context) == (key.mtp_only, key.context);
        let graphs = self.slots.iter().filter(|(k, s)| same(k) && s.captured.is_some()).count();
        let slot = self.slots.entry(key).or_default();
        if slot.captured.is_some() {
            GraphMode::Replayed
        } else if slot.eager >= GRAPH_WARMUP && graphs < graph_shapes(key.context) {
            GraphMode::Captured
        } else {
            slot.eager += 1;
            GraphMode::Eager
        }
    }
    /// A captured graph whose private pool the next capture shares.
    fn pool(&self) -> Option<&crate::verify_graph::Graph> {
        self.slots.values().find_map(|slot| slot.captured.as_ref().map(|c| &c.graph))
    }
    fn captured(&self, key: GraphKey) -> Option<&Captured> {
        self.slots.get(&key).and_then(|slot| slot.captured.as_ref())
    }
    fn store(&mut self, key: GraphKey, captured: Captured) {
        self.slots.entry(key).or_default().captured = Some(captured);
    }
}
struct Captured {
    graph: crate::verify_graph::Graph,
    /// The captured step's H2D copies, sorted: every replay must restage exactly these.
    layout: Vec<H2dRecord>,
    /// The NN owner's host state at the end of the captured step.
    end: capacity_nn::HostState,
}
/// The owners a step's submission borrows: the caches for the returned steps (`'r`), the
/// rest only for the submission (`'o`).
struct Owners<'o, 'r> {
    nn: &'o mut capacity_nn::Layers,
    bank: &'o mut Bank,
    decoder: &'o mut Decoder,
    greedy: &'o mut GreedyRows,
    stage: &'o DeviceBuf,
    draft_greedy: &'o mut Option<(GreedyRows, DeviceBuf)>,
    main: &'r mut serving_mla::Runtime,
    dsa: &'r mut serving_dsa::Runtime,
}
/// One step's host inputs to its submission.
struct StepInputs<'s> {
    epoch: u64,
    tokens: &'s [u32],
    extend: bool,
    layer_end: u16,
    verify_step: bool,
    mtp_ids: &'s [u32],
    mtp_dest: &'s [i32],
    last: &'s [usize],
}
/// A step's submission from the embedding through the MTP head: what an eager step runs
/// and what a verify graph captures, so the two are the same code. Returns the
/// open cache steps (finished by the caller after its waits) and the trunk logits rows.
///
/// # Safety
/// As [`layer_pass`].
#[allow(clippy::type_complexity)]
unsafe fn submit<'o, 'r, 'p, 'a, D: ArenaDevice>(
    o: Owners<'o, 'r>,
    stream: &'p Stream,
    plan: &'p PackedBatch<'a, D>,
    local: &std::ops::Range<usize>,
    input: &StepInputs<'_>,
    since: &mut std::time::Instant,
) -> Result<(serving_mla::Step<'r, 'p, 'a, D>, serving_dsa::Step<'r, 'p, 'a, D>, Vec<DeviceBuf>)> {
    o.nn.begin(stream, input.epoch, input.tokens, input.extend)?;
    #[cfg(feature = "digest")]
    super::capacity_digest::begin(stream)?;
    host_mark(21, since);
    let mut main = unsafe { o.main.begin(stream, plan)? };
    let mut dsa = unsafe { o.dsa.begin(stream, plan)? };
    host_mark(22, since);
    let mut logits = Vec::new();
    for layer in 0..input.layer_end {
        if layer == capacity_nn::MTP_LAYER {
            // The trunk is complete: its LM head and greedy run first, then the MTP
            // layer reads the final hidden and this step's greedy keys.
            logits = target_head(o.nn, o.greedy, o.stage, stream, input.last, input.verify_step)?;
            o.nn.mtp_begin(stream, input.mtp_ids, input.mtp_dest, o.greedy.results())?;
        }
        unsafe { layer_pass(o.nn, o.bank, o.decoder, &mut main, &mut dsa, stream, plan, local, layer)? };
    }
    // The layers time themselves (stages 0..19); the tail starts here.
    *since = std::time::Instant::now();
    // The MTP head is enqueued before the owners' final drains; without the MTP layer
    // the trunk head follows them as before.
    if let Some((greedy, stage)) = o.draft_greedy.as_mut() {
        let drafts = o.nn.mtp_finish(stream, input.last)?;
        reduce_rows(greedy, stage, stream, &drafts)?;
    }
    Ok((main, dsa, logits))
}
/// The MTP-only step's host inputs.
struct MtpOnlyInputs<'s> {
    ids: &'s [u32],
    hidden: &'s [u32],
    extend: bool,
    last: &'s [usize],
}
/// The MTP-only step's submission from its input stage through the draft greedy: what an
/// eager step runs and what its graph captures.
///
/// # Safety
/// As [`layer_pass`].
#[allow(clippy::type_complexity)]
unsafe fn submit_mtp_only<'o, 'r, 'p, 'a, D: ArenaDevice>(
    o: Owners<'o, 'r>,
    stream: &'p Stream,
    plan: &'p PackedBatch<'a, D>,
    local: &std::ops::Range<usize>,
    input: &MtpOnlyInputs<'_>,
    since: &mut std::time::Instant,
) -> Result<(serving_mla::Step<'r, 'p, 'a, D>, serving_dsa::Step<'r, 'p, 'a, D>)> {
    o.nn.begin_mtp_only(stream, input.ids, input.hidden, input.extend)?;
    let mut main = unsafe { o.main.begin_last(stream, plan)? };
    let mut dsa = unsafe { o.dsa.begin_last(stream, plan)? };
    host_mark(27, since);
    unsafe { layer_pass(o.nn, o.bank, o.decoder, &mut main, &mut dsa, stream, plan, local, capacity_nn::MTP_LAYER)? };
    let (greedy, stage) = o.draft_greedy.as_mut().ok_or_else(|| error("second drafts need the MTP layer"))?;
    let logits = o.nn.mtp_finish(stream, input.last)?;
    reduce_rows(greedy, stage, stream, &logits)?;
    Ok((main, dsa))
}
pub struct Runtime {
    /// Dropped first, so the graphs retire before the buffers their nodes read.
    graphs: VerifyGraphs,
    id: u64,
    nn: capacity_nn::Layers,
    bank: Bank,
    decoder: Decoder,
    main: serving_mla::Runtime,
    dsa: serving_dsa::Runtime,
    greedy: GreedyRows,
    stage: DeviceBuf,
    /// The MTP head's greedy reduction and its pinned keys.
    draft_greedy: Option<(GreedyRows, DeviceBuf)>,
    owner: Arc<Mutex<Stream>>,
    actor: ThreadId,
    rank: u8,
    poisoned: bool,
    options: Options,
    resident_free_before_cache: u64,
    cache_upper_bound: u64,
    /// Step timing events: [start, end] for two alternating steps, read after the
    /// step's final drain only, so they add no synchronization.
    timing: [Event; 4],
    parity: usize,
    previous_end: Option<usize>,
    /// Device sampling, allocated on the first sampling step.
    sampler: Option<super::capacity_sampler::Sampler>,
    /// The next step's sampling requests (`set_step_sampling`); empty: all greedy.
    step_sampling: Vec<(u32, super::capacity_sampler::StepSampling)>,
    /// Debug-only second-draft timing events [start, end] (`step_profile`), and the span
    /// and gap they measured in the current step.
    phase_b: Option<[Event; 2]>,
    phase_b_ms: Option<(f32, f32)>,
    _torch_cache: TorchCache,
}
impl Runtime {
    /// The rank's KV layers for the host tier: the MLA rows and the indexer keys, every layer
    /// indexed by arena token slot, and the forward stream that writes them.
    pub(crate) fn device_kv(&self) -> crate::forward_device::capacity_l2::cuda::DeviceKv {
        use crate::forward_device::capacity_l2::cuda::{DeviceKv, LayerGroup};
        let (mla, mla_row) = self.main.layer_bases();
        let (index, index_row) = self.dsa.layer_bases();
        let forward = self.owner.lock().unwrap_or_else(|e| e.into_inner()).as_raw() as usize;
        DeviceKv {
            groups: vec![LayerGroup { bases: mla, row_bytes: mla_row }, LayerGroup { bases: index, row_bytes: index_row }],
            pages: self.options.resident_tokens / 128,
            forward,
        }
    }
    /// All processes must cold-open the same EP8 group using the same bootstrap cookie.
    /// # Safety
    /// The caller exclusively owns the leased GPU and keeps all EP8 peers alive.
    /// Artifact dependencies and original GEMM/EP AOT caches must be CPU-built
    /// before the lease, with runtime compilation refused by the worker guard.
    pub unsafe fn open(
        checkpoint: &Path,
        artifacts: &Artifacts,
        options: Options,
        cookie: &[u8; crate::r5_native_moe::COOKIE_BYTES],
    ) -> Result<Self> {
        options.validate()?;
        if glm53_kernels::is_stub_build() {
            return Err(error("a CUDA build is required"));
        }
        if current_device_index() != i32::from(options.rank)
            || glm53_kernels::CaptureGuard::active()
            || std::env::var_os("GLM53_R5_NATIVE_MLA_DIR").is_some()
        {
            return Err(error(
                "wrong rank, capture or legacy MLA initialization requested",
            ));
        }
        type Lock = unsafe extern "C" fn() -> i32;
        let lock = unsafe {
            std::mem::transmute::<*mut std::ffi::c_void, Lock>(
                crate::r4_qualified_library::Module::process_symbol(
                    b"r5_refuse_compiler_processes\0",
                )?,
            )
        };
        if unsafe { lock() } != 0 {
            return Err(error(
                "runtime compiler-process refusal could not be activated",
            ));
        }
        #[cfg(feature = "digest")]
        super::capacity_digest::open(&artifacts.leaves)?;
        let config_path = checkpoint.join("config.json");
        let raw = std::fs::read(&config_path).map_err(error)?;
        if crate::mtp_head::sha256_hex(&raw)
            != "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69"
        {
            return Err(error("checkpoint configuration SHA changed"));
        }
        let config = crate::config::Glm53Config::from_json(&raw)?;
        config.check_w3_contract()?;
        for bundle in [
            &artifacts.nn.dense,
            &artifacts.nn.norm,
            &artifacts.nn.head,
            &artifacts.nn.router,
            &artifacts.nn.moe,
            &artifacts.nn.prefill,
        ] {
            bundle.verify()?;
        }
        super::capacity_worker::startup_mark("bundles_verified");
        let model = Model::try_load(
            checkpoint
                .to_str()
                .ok_or_else(|| error("checkpoint path is not UTF-8"))?,
        )?;
        if !model.plan().missing_shards.is_empty() {
            return Err(error("complete checkpoint required"));
        }
        let plan = crate::resident::ResidencyPlan::build(model.plan())?;
        let shapes = ShapeIndex::from_load_plan(model.plan())?;
        let resolved = config.forward_config()?;
        let mut cfg = ForwardDeviceConfig::for_plan(&plan);
        cfg.layers = 78;
        cfg.mtp_head = false;
        cfg.index_topk = config.index_topk;
        cfg.eps = resolved.rms_norm_eps;
        cfg.top_k = resolved.top_k;
        cfg.norm_topk_prob = resolved.norm_topk_prob;
        cfg.routed_scaling = resolved.routed_scaling;
        cfg.compute = ComputeMode::Device;
        cfg.prompt_ids = vec![0];
        cfg.windows = 1;
        cfg.async_copy = true;
        let owner = Arc::new(Mutex::new(Stream::new_nonblocking().map_err(error)?));
        super::capacity_worker::startup_mark("checkpoint_indexed");
        let mut f = EagerForwardDevice::new(plan, shapes, cfg)?;
        let mut source = ModelBytes(&model);
        f.cold_start(&mut source)?;
        super::capacity_worker::startup_mark("resident_uploaded");
        super::capacity_worker::startup_detail::report("resident_uploaded");
        let mtp_leaf = if options.mtp {
            Some(leaf(&artifacts.leaves, "libmtp.so", &MTP_LEAF_SHA)?)
        } else {
            None
        };
        let bank = unsafe {
            Bank::open_layers(
                &artifacts.projection,
                owner.clone(),
                i32::from(options.rank),
                options.chunk_rows,
                projection::required_bytes(options.chunk_rows)?,
                if options.mtp { 79 } else { 78 },
                |layer| {
                    Ok((
                        f.resident_view(layer, "self_attn.kv_b_proj.weight")?,
                        f.resident_view(layer, "self_attn.kv_b_proj.weight_scale_inv")?,
                    ))
                },
            )?
        };
        super::capacity_worker::startup_mark("projection_bank_open");
        let mut nn = capacity_nn::Layers::open(
            f,
            &source,
            &artifacts.nn,
            owner.clone(),
            options.rank,
            cookie,
            &config.full_layers(),
            options.chunk_rows,
            options.output_rows(),
            mtp_leaf.as_ref(),
        )?;
        super::capacity_worker::startup_mark("nn_open");
        if options.verify_shared_overlap {
            nn.enable_verify_shared_overlap(options.output_rows())?;
            eprintln!(
                "GLM53_R10K_VERIFY_SHARED_OVERLAP rank={} rows={}",
                options.rank,
                options.output_rows()
            );
        }
        // Every weight is packed and retired here, and free memory is read right after.
        let torch_cache = {
            let stream = owner.lock().map_err(error)?;
            sync_kernel_writes(&stream, "weight packing before the allocator's cache is returned")?;
            let shas = ["751c5ce1dcc13f91b90610fdf4d44f2ccc3c6364fb9af949c51ae7506e5d52bb"];
            TorchCache::open(&leaf(&artifacts.leaves, "libtorch_cache.so", &shas)?, &stream, options.rank)?
        };
        super::capacity_worker::startup_mark("torch_cache_returned");
        let main_bytes = serving_mla::required_bytes_fp8_layers(
            options.resident_tokens,
            options.chunk_rows,
            options.mtp,
        )?;
        // Conservative own-allocation bound: 21 index caches (22 with the MTP layer) plus
        // gathered keys, fixed DSA scratch <64 MiB, one full RoPE, SDK scratch, and 1 GiB
        // headroom (the decode graphs' private pool, 430 MiB, is taken from it at the first
        // capture). The MTP layer's weights and experts are already allocated here.
        let cache_upper_bound = main_bytes as u64
            + u64::from(options.resident_tokens) * 132 * (22 + u64::from(options.mtp))
            + options.score_bytes
            + (64 << 20)
            + (256 << 20)
            + (384 << 20)
            + (1 << 30);
        let (free, _) = device_memory_info().map_err(error)?;
        if free < cache_upper_bound {
            return Err(error(format!(
                "NOT_RESIDENT: free={free}, cache_upper_bound={cache_upper_bound}"
            )));
        }
        let dsa = unsafe {
            serving_dsa::Runtime::open_with_mtp(
                serving_dsa::Assets {
                    qk: leaf(
                        &artifacts.leaves,
                        "libpacked_dsa.so",
                        // The second is the 4,096-row build; its kernels' SASS
                        // is identical (capacity-build-leaves-rows.py).
                        &[
                            "41363f3f16a98d63dfbf79d5962063f5b04b6fed67fe1f60a9d50b63ed9c15d2",
                            "6b5bfc18ebf0951d6cce474b02b38ef9a0aaafb520221249ac19df527a032b16",
                        ],
                    )?,
                    score: leaf(
                        &artifacts.leaves,
                        "libmqa_score.so",
                        &["34b99721c5b7f1aed820e534f6944b94e66980b6fb67aeff3370d76d8a4c30f5"],
                    )?,
                    exact: leaf(
                        &artifacts.leaves,
                        "libdsa_exact.so",
                        &["4d235aa8b387a5d70c9755a74b177cf3b95edb6e2460a6036c95c14210254fc8"],
                    )?,
                    paged: if PAGED_DECODE {
                        Some(leaf(
                            &artifacts.leaves,
                            "libmqa_paged.so",
                            // The second is its relative-path rebuild: the same host code and
                            // SASS, function by function (glm53-serve/tools/compare-elf.py).
                            &[
                                "92860a0a3c5c3f98e2a5522e152378ba7876206ffe33325313e566882507f8e7",
                                "041763d053e08e9e21a09f49953723133c0ea30994dea47ccbd9107a1a499369",
                            ],
                        )?)
                    } else {
                        None
                    },
                },
                &artifacts.rope,
                &config_path,
                owner.clone(),
                options.rank,
                options.resident_tokens,
                options.score_bytes,
                options.mtp,
            )?
        };
        super::capacity_worker::startup_mark("dsa_open");
        let identity = leaf(
            &artifacts.leaves,
            "libmain_mla.so",
            // Adds glm53_capacity_main_store_prechecked (capacity-build-main-mla.py).
            // The second is its 4,096-row build, with identical kernel SASS.
            &[
                "7f782af6541a885e029c3a31a1d1119a07ba4fc2e27683937df3dd977178b61b",
                "7e122f652c24f7bcf96d5853e70e663a5bd8b17b9f44cd96b87496da843655c0",
            ],
        )?;
        let main = unsafe {
            serving_mla::Runtime::open_fp8_layers(
                &artifacts.leaves,
                identity.bytes,
                identity.fnv1a64,
                owner.clone(),
                Rc::clone(&dsa.full_rope()),
                options.rank,
                options.resident_tokens,
                options.chunk_rows,
                main_bytes,
                &artifacts.fp8,
                options.mtp,
            )?
        };
        super::capacity_worker::startup_mark("main_mla_open");
        let decoder = unsafe {
            Decoder::open_fp8(
                &artifacts.sdk,
                owner.clone(),
                i32::from(options.rank),
                options.chunk_rows,
                0.0625,
            )?
        };
        let id = NEXT_OWNER
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| error("runtime identity space exhausted"))?;
        if options.verify_graph && nn.verify_graph().is_none() {
            return Err(error("verify graphs need a transport library built with --verify-graph"));
        }
        Ok(Self {
            graphs: VerifyGraphs::default(),
            id,
            nn,
            bank,
            decoder,
            main,
            dsa,
            greedy: GreedyRows::new(154880, options.output_rows() as u32).map_err(error)?,
            stage: DeviceBuf::alloc_pinned(options.output_rows() * 8).map_err(error)?,
            draft_greedy: if options.mtp {
                Some((
                    GreedyRows::new(154880, options.output_rows() as u32).map_err(error)?,
                    DeviceBuf::alloc_pinned(options.output_rows() * 8).map_err(error)?,
                ))
            } else {
                None
            },
            owner,
            actor: thread::current().id(),
            rank: options.rank,
            poisoned: false,
            options,
            resident_free_before_cache: free,
            cache_upper_bound,
            timing: [
                Event::new_timing().map_err(error)?,
                Event::new_timing().map_err(error)?,
                Event::new_timing().map_err(error)?,
                Event::new_timing().map_err(error)?,
            ],
            parity: 0,
            previous_end: None,
            sampler: None,
            step_sampling: Vec::new(),
            phase_b: if step_profile() {
                Some([Event::new_timing().map_err(error)?, Event::new_timing().map_err(error)?])
            } else {
                None
            },
            phase_b_ms: None,
            _torch_cache: torch_cache,
        })
    }
    pub fn cold_retirement(&self) -> (u64, u64) {
        self.nn.cold_retirement()
    }
    pub fn compact_retirement(&self) -> (u64, u64, u64, u64) {
        self.nn.compact_retirement()
    }
    fn check(&self) -> Result<()> {
        if self.poisoned
            || self.actor != thread::current().id()
            || current_device_index() != i32::from(self.rank)
            || glm53_kernels::CaptureGuard::active()
        {
            return Err(error("foreign, captured or poisoned capacity owner"));
        }
        Ok(())
    }
    fn drain(&self) {
        let stream = self.owner.lock().unwrap_or_else(|_| {
            eprintln!("capacity-forward: poisoned actual stream owner");
            std::process::abort()
        });
        if sync_kernel_writes(&stream, "complete capacity model final reader").is_err() {
            eprintln!("capacity-forward: unknown completion; abort with all owners live");
            std::process::abort();
        }
    }
    /// Execute and commit one complete native epoch against the sole actual request pool.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        epoch: u64,
        requests: &mut Requests,
        chunks: &[Chunk<'_>],
        group_mode: crate::serving_batch::CollectiveMode,
        output_requests: &[u32],
        observe_complete_logits: bool,
        next_tokens: &[(u32, u32)],
    ) -> Result<Output> {
        let drafts = self.options.mtp_drafts;
        self.forward_drafts(
            epoch,
            requests,
            chunks,
            group_mode,
            output_requests,
            observe_complete_logits,
            next_tokens,
            drafts,
            None,
        )
    }
    /// [`Self::forward`] producing `step_drafts` drafts per output request, at most the
    /// configured count (a shallow step of the adaptive depth produces fewer). Every
    /// rank passes the same count: each further draft is one more collective MTP-only pass.
    /// `late` answers with the grammar masks the step's sampling requests still lack.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_drafts(
        &mut self,
        epoch: u64,
        requests: &mut Requests,
        chunks: &[Chunk<'_>],
        group_mode: crate::serving_batch::CollectiveMode,
        output_requests: &[u32],
        observe_complete_logits: bool,
        next_tokens: &[(u32, u32)],
        step_drafts: u8,
        late: Option<&mut LateMasks<'_>>,
    ) -> Result<Output> {
        if step_drafts == 0 || step_drafts > self.options.mtp_drafts {
            return Err(error("step drafts exceed the configured draft count"));
        }
        self.check()?;
        requests.validate_runtime(
            self.rank,
            self.options.resident_tokens,
            self.options.chunk_rows,
            self.options.active_per_rank,
        )?;
        requests.bind_runtime(self.id)?;
        let _ = take_host_stages();
        let mut since = std::time::Instant::now();
        let result = {
            let plan = requests.plan(chunks, group_mode)?;
            host_mark(19, &mut since);
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                self.forward_inner(epoch, &plan, output_requests, observe_complete_logits, next_tokens, late)
            }))
            .unwrap_or_else(|_| Err(error("native capacity epoch panicked")))
        };
        since = std::time::Instant::now();
        self.drain();
        let result = result.and_then(|(mut output, receipt, seconds)| {
            requests.commit(receipt)?;
            host_mark(26, &mut since);
            if self.options.mtp && step_drafts >= 2 {
                // One MTP-only pass per further draft: pass `n` puts each
                // request's row `n` positions after its committed prefix and reads the draft
                // and the post-norm hidden of the pass before.
                let first = output.drafts.take().unwrap_or_default();
                if first.len() != seconds.len() {
                    return Err(error("second drafts differ from the first"));
                }
                let mut drafts: Vec<Vec<Prediction>> = first.into_iter().map(|d| vec![d]).collect();
                let mut inputs = seconds;
                let mut graph_b = GraphMode::Replayed as u8;
                let verified = u32::from(step_drafts) - 1;
                let mut unverified: Vec<Vec<u32>> = vec![Vec::new(); drafts.len()];
                for offset in 0..verified + extra_drafts() {
                    let (tokens, rows, finite, mode) =
                        self.second_drafts(requests, group_mode, &inputs, offset)?;
                    for (input, _) in inputs.iter().zip(&finite).filter(|(_, &f)| !f) {
                        if !output.failed.iter().any(|(id, _)| *id == input.0) {
                            output.failed.push((input.0, "non-finite MTP logits".to_string()));
                        }
                    }
                    graph_b = graph_b.min(mode as u8);
                    if let Some((span, gap)) = self.phase_b_ms.take() {
                        output.gpu_b_ms = Some(output.gpu_b_ms.unwrap_or(0.0) + span);
                        output.gpu_ab_gap_ms.get_or_insert(gap);
                    }
                    if tokens.len() != inputs.len() || rows.len() != inputs.len() {
                        return Err(error("further drafts differ from the first"));
                    }
                    if offset < verified {
                        for ((request, &token_id), input) in drafts.iter_mut().zip(&tokens).zip(&inputs) {
                            request.push(Prediction { request_id: input.0, token_id });
                        }
                    } else {
                        for (request, &token_id) in unverified.iter_mut().zip(&tokens) {
                            request.push(token_id);
                        }
                    }
                    inputs = inputs
                        .iter()
                        .zip(tokens)
                        .zip(rows)
                        .map(|((input, token), row)| (input.0, token, row))
                        .collect();
                }
                output.verify_graph_b = graph_b;
                output.drafts = Some(drafts.into_iter().flatten().collect());
                if extra_drafts() != 0 {
                    output.unverified_drafts = Some(unverified);
                }
            }
            output.host_stage_ms = take_host_stages();
            Ok(output)
        });
        if result.is_err() {
            self.poisoned = true;
            self.nn.poison();
        }
        result
    }
    /// A further draft: a step of the MTP layer alone over one `Draft` row per
    /// request, the MTP layer's next application (vLLM's repeated single layer). The row is
    /// `offset` positions after the request's new committed prefix: 0 for the second draft,
    /// 1 for the third, which reads the MTP layer's row of the pass before. Its
    /// input id is the previous draft and its hidden that draft row's post-norm hidden.
    /// Every rank runs it in every step, with or without rows, in the step's collective
    /// mode. Nothing is committed: the rows are rewritten by the next step. Returns the
    /// drafts in `seconds` order, each one's row among this pass's draft rows (the hidden
    /// the next pass reads), whether each draft's logits were finite, and the graph mode.
    fn second_drafts(
        &mut self,
        requests: &mut Requests,
        group_mode: crate::serving_batch::CollectiveMode,
        seconds: &[SecondDraft],
        offset: u32,
    ) -> Result<(Vec<u32>, Vec<u32>, Vec<bool>, GraphMode)> {
        let tokens: Vec<[u32; 1]> = seconds.iter().map(|s| [s.1]).collect();
        let chunks: Vec<Chunk<'_>> = seconds
            .iter()
            .zip(&tokens)
            .map(|(s, token)| Chunk {
                request_id: s.0,
                tokens: token,
                phase: crate::serving_batch::RequestPhase::Draft,
            })
            .collect();
        let mut since = std::time::Instant::now();
        let result = {
            let plan = requests.plan_drafts(&chunks, group_mode, offset)?;
            host_mark(27, &mut since);
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                self.mtp_only_inner(&plan, seconds)
            }))
            .unwrap_or_else(|_| Err(error("native MTP-only step panicked")))
        };
        self.drain();
        result
    }
    unsafe fn mtp_only_inner<D: ArenaDevice>(
        &mut self,
        plan: &PackedBatch<'_, D>,
        seconds: &[SecondDraft],
    ) -> Result<(Vec<u32>, Vec<u32>, Vec<bool>, GraphMode)> {
        let mut since = std::time::Instant::now();
        let rank = usize::from(self.rank);
        let local = plan.rank_rows()[rank].clone();
        let sequences: Vec<_> = plan
            .sequences()
            .iter()
            .filter(|s| usize::from(s.rank) == rank)
            .collect();
        if sequences.len() != seconds.len() || local.len() != seconds.len() {
            return Err(error("MTP-only plan differs from the second-draft requests"));
        }
        // Inputs per local row; outputs in `seconds` order.
        let mut ids = vec![0u32; local.len()];
        let mut hidden = vec![0u32; local.len()];
        let mut last = Vec::with_capacity(seconds.len());
        for &(request_id, token, row) in seconds {
            let sequence = sequences
                .iter()
                .find(|s| s.request_id == request_id && s.rows.len() == 1)
                .ok_or_else(|| error("second-draft request is not in the MTP-only plan"))?;
            let at = sequence.rows.start - local.start;
            ids[at] = token;
            hidden[at] = row;
            last.push(at);
        }
        // The draft heads run over the rows in plan order when every local row is a
        // second-draft row (always, one row per request); `order[i]` is the head row of
        // `seconds[i]`.
        let every_row = {
            let mut sorted = last.clone();
            sorted.sort_unstable();
            sorted.iter().enumerate().all(|(index, &row)| index == row)
        };
        let (head_rows, order): (Vec<usize>, Vec<usize>) = if every_row {
            ((0..last.len()).collect(), last.clone())
        } else {
            (last.clone(), (0..last.len()).collect())
        };
        let stream = self.owner.lock().map_err(error)?;
        let extend = plan.mode() == crate::serving_batch::CollectiveMode::Extend;
        // Verify graph: an MTP-only decode step whose local rows are draft rows of one row each
        // (or none) replays the graph of its exact row count and context bound.
        let longest = plan.rows()[local.clone()].iter().map(|r| r.causal_len).max().unwrap_or(0);
        let graph_shape = self.options.verify_graph
            && !extend
            && every_row
            && sequences.iter().all(|s| s.phase == RequestPhase::Draft && s.rows.len() == 1);
        let graph_key = graph_shape
            .then(|| GraphKey::new(true, local.len(), 1, longest, self.options.score_bytes))
            .flatten();
        let graph_mode = graph_key.map_or(GraphMode::Eager, |key| self.graphs.mode(key));
        let step_owners = Owners {
            nn: &mut self.nn,
            bank: &mut self.bank,
            decoder: &mut self.decoder,
            greedy: &mut self.greedy,
            stage: &self.stage,
            draft_greedy: &mut self.draft_greedy,
            main: &mut self.main,
            dsa: &mut self.dsa,
        };
        let input = MtpOnlyInputs { ids: &ids, hidden: &hidden, extend, last: &head_rows };
        let phase_b = self.phase_b.as_ref();
        let (main, dsa) = match graph_mode {
            GraphMode::Eager => {
                if let Some(events) = phase_b {
                    events[0].record(&stream).map_err(error)?;
                }
                unsafe { submit_mtp_only(step_owners, &stream, plan, &local, &input, &mut since)? }
            }
            GraphMode::Captured => {
                let api = step_owners.nn.verify_graph().ok_or_else(|| error("no verify graph library"))?;
                let pool = self.graphs.pool();
                step_owners.main.settle_staged();
                step_owners.dsa.settle_staged();
                let (stream_ref, local_ref, input_ref, since_ref) = (&*stream, &local, &input, &mut since);
                let (graph, (mut main, mut dsa), mut layout) =
                    api.capture(i32::from(self.rank), stream_ref, pool, move || unsafe {
                        submit_mtp_only(step_owners, stream_ref, plan, local_ref, input_ref, since_ref)
                    })?;
                layout.sort_unstable_by_key(|r| (r.dst, r.stage, r.bytes));
                eprintln!(
                    "GLM53_R10B_VERIFY_GRAPH rank={} captured=1 phase=mtp_only rows={} context={} nodes={} h2d={} bytes={}",
                    self.rank,
                    local.len(),
                    graph_key.map_or(0, |key| key.context),
                    graph.nodes(),
                    layout.len(),
                    layout.iter().map(|r| r.bytes).sum::<usize>()
                );
                if let Some(events) = phase_b {
                    events[0].record(&stream).map_err(error)?;
                }
                graph.launch()?;
                main.mark_replayed()?;
                dsa.mark_replayed()?;
                self.graphs.store(graph_key.expect("a captured shape"), Captured { graph, layout, end: self.nn.host_state() });
                (main, dsa)
            }
            GraphMode::Replayed => {
                let captured = graph_key.and_then(|key| self.graphs.captured(key)).ok_or_else(|| error("no captured graph"))?;
                let end_state = captured.end;
                let Owners { nn, main: main_runtime, dsa: dsa_runtime, .. } = step_owners;
                main_runtime.settle_staged();
                dsa_runtime.settle_staged();
                let (stream_ref, input_ref) = (&*stream, &input);
                let (staged, mut layout) = glm53_kernels::host::stage_only(move || -> Result<_> {
                    nn.restage_mtp_only(stream_ref, input_ref.ids, input_ref.hidden, input_ref.last, end_state)?;
                    let main = unsafe { main_runtime.begin_last(stream_ref, plan)? };
                    let dsa = unsafe { dsa_runtime.begin_last(stream_ref, plan)? };
                    Ok((main, dsa))
                })
                .map_err(error)?;
                let (mut main, mut dsa) = staged?;
                layout.sort_unstable_by_key(|r| (r.dst, r.stage, r.bytes));
                if layout != captured.layout {
                    return Err(error("a replayed MTP-only step staged another H2D layout than its capture"));
                }
                host_mark(31, &mut since);
                if let Some(events) = phase_b {
                    events[0].record(&stream).map_err(error)?;
                }
                captured.graph.launch()?;
                host_mark(32, &mut since);
                main.mark_replayed()?;
                dsa.mark_replayed()?;
                main.settle_layer(capacity_nn::MTP_LAYER)?;
                dsa.settle_layer(capacity_nn::MTP_LAYER)?;
                (main, dsa)
            }
        };
        let (greedy, stage) = self
            .draft_greedy
            .as_ref()
            .ok_or_else(|| error("second drafts need the MTP layer"))?;
        main.finish()?;
        dsa.finish()?;
        if let Some(events) = phase_b {
            events[1].record(&stream).map_err(error)?;
        }
        if sync_kernel_writes(&stream, "capacity MTP-only step and its greedy keys").is_err() {
            eprintln!("capacity-forward: unknown MTP-only completion; abort with all owners live");
            std::process::abort();
        }
        host_mark(33, &mut since);
        if let (Some(events), Some(end)) = (phase_b, self.previous_end) {
            let span = events[1].elapsed_ms(&events[0]).map_err(error)?;
            let gap = events[0].elapsed_ms(&self.timing[end]).map_err(error)?;
            self.phase_b_ms = Some((span, gap));
        }
        self.nn.check_completed()?;
        // A non-finite row fails its request (`Output::failed`), not the step: its draft is
        // a placeholder the service never uses.
        let (tokens, finite) = order
            .iter()
            .map(|&index| match greedy.read_after_sync(stage, index).map_err(error)? {
                Reduced::Token(id) => Ok((id, true)),
                Reduced::NonFinite(id) => Ok((id, false)),
            })
            .collect::<Result<(Vec<u32>, Vec<bool>)>>()?;
        host_mark(28, &mut since);
        // `order[i]` is the head row of `seconds[i]`, so also its row among the post-norm
        // hiddens this pass kept.
        Ok((tokens, order.iter().map(|&row| row as u32).collect(), finite, graph_mode))
    }
    unsafe fn forward_inner<D: ArenaDevice>(
        &mut self,
        epoch: u64,
        plan: &PackedBatch<'_, D>,
        output_requests: &[u32],
        observe: bool,
        next_tokens: &[(u32, u32)],
        late: Option<&mut LateMasks<'_>>,
    ) -> Result<(Output, Commit, Vec<SecondDraft>)> {
        let mut since = std::time::Instant::now();
        let rank = usize::from(self.rank);
        let local = plan.rank_rows()[rank].clone();
        if local.len() > self.options.chunk_rows
            || output_requests.len() > self.options.step_requests()
        {
            return Err(error("actual packed rows exceed cold NN capacity"));
        }
        if plan.mode() == crate::serving_batch::CollectiveMode::Extend && crate::debug_route_counts::enabled() {
            crate::debug_route_counts::record_step(rank, epoch, plan.rows()[local.clone()].iter().map(|r| r.causal_len))?;
        }
        let sequences: Vec<_> = plan
            .sequences()
            .iter()
            .filter(|s| usize::from(s.rank) == rank)
            .collect();
        // Greedy rows in output order: each output request's last row, or both rows of a
        // verify request (the bonus token's row, then the draft's).
        let mut last = Vec::new();
        let mut owners = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for request in output_requests {
            let sequence = sequences
                .iter()
                .find(|s| s.request_id == *request)
                .ok_or_else(|| error("output request is not in actual local plan"))?;
            if !seen.insert(*request) || sequence.rows.is_empty() {
                return Err(error("duplicate or empty output request"));
            }
            // A verify request's rows are its bonus token and its drafts.
            let span = if sequence.phase == RequestPhase::Verify { sequence.rows.len() } else { 1 };
            // The bonus row and the drafts of the step before: with adaptive depth
            // that step may have produced fewer than the configured count.
            if span != 1 && !(2..=1 + usize::from(self.options.mtp_drafts)).contains(&span) {
                return Err(error("verify rows differ from the configured draft count"));
            }
            for row in sequence.rows.end - span..sequence.rows.end {
                last.push(row - local.start);
            }
            owners.push((*request, span));
        }
        if sequences
            .iter()
            .any(|s| s.phase == RequestPhase::Verify && (!self.options.mtp || !seen.contains(&s.request_id)))
            || last.len() > self.options.output_rows()
        {
            return Err(error("a verify request needs the MTP layer and its output rows"));
        }
        // When every local row is an output row (a verify step), the heads run over the
        // rows in plan order, one widen launch and one fixed graph shape, whatever order the
        // scheduler listed the requests in. `order[i]` is the head row of output row `i`; each
        // row's values are the same in either order.
        let every_row = last.len() == local.len() && {
            let mut sorted = last.clone();
            sorted.sort_unstable();
            sorted.iter().enumerate().all(|(index, &row)| index == row)
        };
        let (head_rows, order): (Vec<usize>, Vec<usize>) = if every_row {
            ((0..last.len()).collect(), last.clone())
        } else {
            (last.clone(), (0..last.len()).collect())
        };
        // MTP input ids: each local row's input token one position later. Within a
        // sequence that is the next row's token; after its last row it is the prompt's
        // next token (a non-final extend chunk) or this step's own output, which the
        // device copies from the greedy keys (`mtp_dest`).
        let (mtp_ids, mtp_dest) = if self.options.mtp {
            let tokens: Vec<u32> = plan.rows()[local.clone()].iter().map(|r| r.token_id).collect();
            let spans: Vec<_> = sequences
                .iter()
                .map(|s| (s.request_id, s.rows.start - local.start..s.rows.end - local.start))
                .collect();
            let (ids, dest) = mtp_inputs(&tokens, &spans, &head_rows, next_tokens)?;
            // Negative control of the G-draft gate (digest builds only): MTP ids that are
            // the rows' own tokens, not shifted by one.
            #[cfg(feature = "digest")]
            let (ids, dest) =
                if mtp_debug_input() == Some("unshifted") { (tokens, Vec::new()) } else { (ids, dest) };
            (ids, dest)
        } else {
            (Vec::new(), Vec::new())
        };
        let stream = self.owner.lock().map_err(error)?;
        host_mark(20, &mut since);
        let (start, end) = (2 * self.parity, 2 * self.parity + 1);
        let enqueue_started = std::time::Instant::now();
        let cpu_started = thread_cpu_ns();
        let tokens: Vec<u32> = plan.rows()[local.clone()].iter().map(|r| r.token_id).collect();
        let layer_end = if self.options.mtp { capacity_nn::MTP_LAYER + 1 } else { capacity_nn::MTP_LAYER };
        // A step with verify rows takes the trunk head in one GEMM (P6c1); other steps keep
        // the qualified 8-row calls, so prefill outputs stay bitwise unchanged.
        let verify_step = sequences.iter().any(|s| s.phase == RequestPhase::Verify);
        let input = StepInputs {
            epoch,
            tokens: &tokens,
            extend: plan.mode() == crate::serving_batch::CollectiveMode::Extend,
            layer_end,
            verify_step,
            mtp_ids: &mtp_ids,
            mtp_dest: &mtp_dest,
            last: &head_rows,
        };
        // Verify graph: a decode step whose local rows are all verify rows of the bonus row and
        // every draft (or none), every row an output row, replays the graph of its exact row
        // count and context bound. The key also carries the rows of one request: 32 requests of
        // four rows and 16 requests of eight are different shapes of 128 rows (adaptive depth).
        let verify_span = sequences.first().map_or(0, |s| s.rows.len());
        let longest = plan.rows()[local.clone()].iter().map(|r| r.causal_len).max().unwrap_or(0);
        let mut step_sampling = std::mem::take(&mut self.step_sampling);
        let graph_shape = self.options.verify_graph
            && step_sampling.is_empty()
            && plan.mode() == crate::serving_batch::CollectiveMode::Decode
            && (sequences.is_empty() || (2..=1 + usize::from(self.options.mtp_drafts)).contains(&verify_span))
            && sequences.iter().all(|s| s.phase == RequestPhase::Verify && s.rows.len() == verify_span)
            && every_row;
        let graph_key = graph_shape
            .then(|| GraphKey::new(false, local.len(), verify_span, longest, self.options.score_bytes))
            .flatten();
        let graph_mode = graph_key.map_or(GraphMode::Eager, |key| self.graphs.mode(key));
        let step_owners = Owners {
            nn: &mut self.nn,
            bank: &mut self.bank,
            decoder: &mut self.decoder,
            greedy: &mut self.greedy,
            stage: &self.stage,
            draft_greedy: &mut self.draft_greedy,
            main: &mut self.main,
            dsa: &mut self.dsa,
        };
        let (main, dsa, mut logits) = match graph_mode {
            GraphMode::Eager => {
                self.timing[start].record(&stream).map_err(error)?;
                unsafe { submit(step_owners, &stream, plan, &local, &input, &mut since)? }
            }
            GraphMode::Captured => {
                let api = step_owners.nn.verify_graph().ok_or_else(|| error("no verify graph library"))?;
                // The staged-upload waits must not run inside the capture.
                step_owners.main.settle_staged();
                step_owners.dsa.settle_staged();
                let (stream_ref, local_ref, input_ref, since_ref) = (&*stream, &local, &input, &mut since);
                let pool = self.graphs.pool();
                let (graph, (mut main, mut dsa, logits), mut layout) =
                    api.capture(i32::from(self.rank), stream_ref, pool, move || unsafe {
                        submit(step_owners, stream_ref, plan, local_ref, input_ref, since_ref)
                    })?;
                layout.sort_unstable_by_key(|r| (r.dst, r.stage, r.bytes));
                eprintln!(
                    "GLM53_R10B_VERIFY_GRAPH rank={} captured=1 rows={} context={} nodes={} h2d={} bytes={}",
                    self.rank,
                    local.len(),
                    graph_key.map_or(0, |key| key.context),
                    graph.nodes(),
                    layout.len(),
                    layout.iter().map(|r| r.bytes).sum::<usize>()
                );
                self.timing[start].record(&stream).map_err(error)?;
                graph.launch()?;
                main.mark_replayed()?;
                dsa.mark_replayed()?;
                self.graphs.store(graph_key.expect("a captured shape"), Captured { graph, layout, end: self.nn.host_state() });
                (main, dsa, logits)
            }
            GraphMode::Replayed => {
                let captured = graph_key.and_then(|key| self.graphs.captured(key)).ok_or_else(|| error("no captured graph"))?;
                let end_state = captured.end;
                let Owners { nn, main: main_runtime, dsa: dsa_runtime, .. } = step_owners;
                main_runtime.settle_staged();
                dsa_runtime.settle_staged();
                let (stream_ref, input_ref) = (&*stream, &input);
                let (staged, mut layout) = glm53_kernels::host::stage_only(move || -> Result<_> {
                    let (logits, _) = nn.restage_verify(
                        stream_ref,
                        input_ref.epoch,
                        input_ref.tokens,
                        input_ref.mtp_ids,
                        input_ref.mtp_dest,
                        input_ref.last,
                        end_state,
                    )?;
                    let main = unsafe { main_runtime.begin(stream_ref, plan)? };
                    let dsa = unsafe { dsa_runtime.begin(stream_ref, plan)? };
                    Ok((main, dsa, logits))
                })
                .map_err(error)?;
                let (mut main, mut dsa, logits) = staged?;
                layout.sort_unstable_by_key(|r| (r.dst, r.stage, r.bytes));
                if layout != captured.layout {
                    return Err(error("a replayed verify step staged another H2D layout than its capture"));
                }
                host_mark(29, &mut since);
                self.timing[start].record(&stream).map_err(error)?;
                captured.graph.launch()?;
                host_mark(30, &mut since);
                main.mark_replayed()?;
                dsa.mark_replayed()?;
                for layer in 0..layer_end {
                    main.settle_layer(layer)?;
                    dsa.settle_layer(layer)?;
                }
                (main, dsa, logits)
            }
        };
        main.finish()?;
        dsa.finish()?;
        if self.draft_greedy.is_none() {
            logits = target_head(&mut self.nn, &mut self.greedy, &self.stage, &stream, &head_rows, false)?;
        }
        // Masks that were not there when the step was planned: only the sampler reads them, and
        // the model, the heads and the first draft are enqueued, so the wait overlaps the GPU
        // (as SGLang, which builds the bitmask after it launched the target verify).
        if let Some(late) = late {
            for (request_id, rows) in late()? {
                step_sampling
                    .iter_mut()
                    .find(|(id, _)| *id == request_id)
                    .and_then(|(_, step)| step.extras.as_mut())
                    .ok_or_else(|| error("late grammar masks for a request that does not sample"))?
                    .grammar = rows;
            }
        }
        // Device sampling of the step's sampling requests, after the heads and the greedy
        // reductions on the same stream (the greedy keys still feed the MTP layer).
        let mut sampled: Vec<(usize, super::capacity_sampler::StepRequest)> = Vec::new();
        if !step_sampling.is_empty() {
            let mut key = 0;
            for (index, &(request_id, span)) in owners.iter().enumerate() {
                if let Some((_, step)) = step_sampling.iter().find(|(id, _)| *id == request_id) {
                    let row = order[key];
                    let position = plan.rows()[local.start + head_rows[row]].position as u64;
                    sampled.push((index, super::capacity_sampler::StepRequest {
                        row: row as u32,
                        span: span as u32,
                        sampling: step.sampling,
                        position,
                        extras: step.extras.clone(),
                    }));
                }
                key += span;
            }
            if !sampled.is_empty() {
                let first = logits.first().ok_or_else(|| error("a sampling step has no output logits"))?;
                let row_tokens: Vec<u32> = head_rows.iter().map(|&r| plan.rows()[local.start + r].token_id).collect();
                if self.sampler.is_none() {
                    self.sampler = Some(super::capacity_sampler::Sampler::new(
                        self.options.output_rows(),
                        self.options.active_per_rank,
                    )?);
                }
                let requests: Vec<_> = sampled.iter().map(|(_, r)| r.clone()).collect();
                self.sampler.as_mut().expect("sampler installed above").enqueue(
                    &stream,
                    first.ptr().cast::<f32>().cast_mut(),
                    head_rows.len(),
                    &row_tokens,
                    &requests,
                )?;
            }
        }
        self.timing[end].record(&stream).map_err(error)?;
        let host_enqueue_ms = enqueue_started.elapsed().as_secs_f32() * 1e3;
        let host_enqueue_cpu_ms = thread_cpu_ns().saturating_sub(cpu_started) as f32 / 1e6;
        host_mark(23, &mut since);
        if sync_kernel_writes(&stream, "capacity all model outputs and greedy snapshots").is_err() {
            eprintln!("capacity-forward: unknown output completion; abort with all owners live");
            std::process::abort();
        }
        host_mark(24, &mut since);
        let gpu_ms = self.timing[end].elapsed_ms(&self.timing[start]).map_err(error)?;
        self.nn.take_layer_events(graph_mode as u8, local.len(), input.extend)?;
        let gpu_gap_ms = match self.previous_end {
            Some(previous) => Some(self.timing[start].elapsed_ms(&self.timing[previous]).map_err(error)?),
            None => None,
        };
        self.previous_end = Some(end);
        self.parity ^= 1;
        self.nn.check_completed()?;
        #[cfg(feature = "digest")]
        let digest = Some(super::capacity_digest::finish()?);
        // Greedy keys in output order (`order` maps an output row to its head row), and the
        // rows whose logits were not finite: those fail their request, not the step.
        let read = |greedy: &GreedyRows, stage: &DeviceBuf, nonfinite: &[bool]| {
            order
                .iter()
                .enumerate()
                .map(|(i, &index)| {
                    let reduced = greedy.read_after_sync(stage, index).map_err(error)?;
                    match injected(reduced, nonfinite.get(i).copied().unwrap_or(false)) {
                        Reduced::Token(id) => Ok((id, true)),
                        Reduced::NonFinite(id) => Ok((id, false)),
                    }
                })
                .collect::<Result<(Vec<u32>, Vec<bool>)>>()
        };
        let (greedy, greedy_finite) = read(&self.greedy, &self.stage, &injected_nonfinite(&owners, &sampled))?;
        let decisions: std::collections::BTreeMap<usize, super::capacity_sampler::Decision> = if sampled.is_empty() {
            Default::default()
        } else {
            let sampler = self.sampler.as_mut().expect("a sampling step installed the sampler");
            let mut decided = sampler.read_after_sync(head_rows.len())?;
            // Logprobs: a second pass over the kept probabilities, now that the chosen
            // tokens are known (requests that asked for them only).
            if sampler.enqueue_logprobs(&stream, &decided)? {
                if sync_kernel_writes(&stream, "capacity logprobs").is_err() {
                    eprintln!("capacity-forward: unknown logprob completion; abort with all owners live");
                    std::process::abort();
                }
                sampler.read_logprobs(&mut decided)?;
            }
            sampled.iter().map(|(index, _)| *index).zip(decided).collect()
        };
        let (mtp, mtp_finite) = match &self.draft_greedy {
            Some((greedy, stage)) => {
                let (tokens, finite) = read(greedy, stage, &[])?;
                (Some(tokens), finite)
            }
            None => (None, Vec::new()),
        };
        // Acceptance (EAGLE 1-1-2): a verify request emits its bonus row's token t0,
        // and also t1 when its draft equals t0; its next draft is the MTP token of the
        // row of its last emitted token. It commits one row plus the accepted draft.
        let mut predictions = Vec::new();
        let mut rows = Vec::new();
        let mut drafts = Vec::new();
        let mut committed = std::collections::BTreeMap::new();
        // Each request's first draft, and the row whose post-norm hidden the second
        // draft reads, both from the row of its last emitted token.
        let mut seconds = Vec::new();
        let mut logprobs = Vec::new();
        let mut failed = Vec::new();
        let mut key = 0;
        for (owner, &(request_id, span)) in owners.iter().enumerate() {
            for offset in 0..span {
                rows.push(Prediction { request_id, token_id: greedy[key + offset] });
            }
            // A request this step cannot serve: one placeholder token (and draft), dropped by
            // the service, which ends the request alone with the reason.
            let rows_finite = |finite: &[bool]| finite.is_empty() || finite[key..key + span].iter().all(|&f| f);
            let reason = if !rows_finite(&greedy_finite) {
                Some("non-finite logits".to_string())
            } else if !rows_finite(&mtp_finite) {
                Some("non-finite MTP logits".to_string())
            } else {
                decisions.get(&owner).and_then(|d| d.failed.clone())
            };
            if let Some(reason) = reason {
                failed.push((request_id, reason));
                predictions.push(Prediction { request_id, token_id: greedy[key] });
                if let Some(mtp) = &mtp {
                    drafts.push(Prediction { request_id, token_id: mtp[key] });
                    seconds.push((request_id, mtp[key], order[key] as u32));
                }
                if span > 1 {
                    committed.insert(request_id, 1);
                }
                key += span;
                continue;
            }
            // A sampling request: the device decided its accepted drafts and emitted tokens
            // (target-only rejection sampling, or one draw for a single row).
            if let Some(decision) = decisions.get(&owner) {
                let accepted = decision.accepted as usize;
                for &token_id in &decision.tokens {
                    predictions.push(Prediction { request_id, token_id });
                }
                if let Some(values) = &decision.logprobs {
                    logprobs.push((request_id, values.clone()));
                }
                if let Some(mtp) = &mtp {
                    drafts.push(Prediction { request_id, token_id: mtp[key + accepted] });
                    seconds.push((request_id, mtp[key + accepted], order[key + accepted] as u32));
                }
                if span > 1 {
                    committed.insert(request_id, decision.tokens.len() as u32);
                }
                key += span;
                continue;
            }
            // Drafts are accepted from the first on while each equals the target token of
            // the row before it (greedy EAGLE / vLLM rejection at temperature 0).
            let mut accepted = 0;
            while accepted + 1 < span {
                let draft = plan.rows()[local.start + last[key + accepted + 1]].token_id;
                // Negative control of the G-construct gate (digest builds only).
                #[cfg(feature = "digest")]
                let draft =
                    if mtp_debug_input() == Some("always_accept") { greedy[key + accepted] } else { draft };
                if greedy[key + accepted] != draft {
                    break;
                }
                accepted += 1;
            }
            let emitted = 1 + accepted;
            for offset in 0..emitted {
                predictions.push(Prediction { request_id, token_id: greedy[key + offset] });
            }
            if let Some(mtp) = &mtp {
                drafts.push(Prediction { request_id, token_id: mtp[key + accepted] });
                // Negative control of the K=2 G-accept gate (digest builds only): the second
                // draft reads the hidden of the request's first row, not its last emitted row.
                #[cfg(feature = "digest")]
                let hidden_row = order[if mtp_debug_input() == Some("second_row0") { key } else { key + accepted }];
                #[cfg(not(feature = "digest"))]
                let hidden_row = order[key + accepted];
                seconds.push((request_id, mtp[key + accepted], hidden_row as u32));
            }
            if span > 1 {
                committed.insert(request_id, emitted as u32);
            }
            key += span;
        }
        let drafts = mtp.map(|_| drafts);
        let complete_logits = if observe {
            Some(
                order
                    .iter()
                    .map(|&index| &logits[index])
                    .map(|row| {
                        let mut bytes = vec![0; row.bytes()];
                        row.read(0, &mut bytes).map_err(error)?;
                        Ok(bytes
                            .chunks_exact(4)
                            .map(|x| f32::from_le_bytes(x.try_into().expect("complete scalar")))
                            .collect())
                    })
                    .collect::<Result<Vec<Vec<f32>>>>()?,
            )
        } else {
            None
        };
        let arena = plan.arena(rank)?;
        let prefixes = sequences
            .iter()
            .map(|s| {
                Ok(capacity_requests::PrefixCommit {
                    request_id: s.request_id,
                    slot: s.slot,
                    generation: s.epoch,
                    start: s.prefix_len,
                    end: s
                        .prefix_len
                        .checked_add(
                            committed
                                .get(&s.request_id)
                                .copied()
                                .unwrap_or(s.rows.len() as u32),
                        )
                        .ok_or_else(|| error("prefix commit overflow"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        host_mark(25, &mut since);
        Ok((
            Output {
                predictions,
                rows,
                complete_logits,
                epoch,
                gpu_ms,
                gpu_gap_ms,
                host_enqueue_ms,
                host_enqueue_cpu_ms,
                drafts,
                host_stage_ms: Vec::new(),
                verify_graph: graph_mode as u8,
                verify_graph_b: 0,
                gpu_b_ms: None,
                gpu_ab_gap_ms: None,
                unverified_drafts: None,
                logprobs,
                failed,
                #[cfg(feature = "digest")]
                digest,
            },
            Commit {
                owner: self.id,
                epoch,
                arena: std::ptr::from_ref(arena) as usize,
                ownership: std::ptr::from_ref(plan.ownership()) as usize,
                prefixes,
            },
            seconds,
        ))
    }
    /// The sampling requests of the next forward (request id, parameters); the others of
    /// that step stay greedy. A step with none is the measured greedy step.
    pub fn set_step_sampling(&mut self, sampling: Vec<(u32, super::capacity_sampler::StepSampling)>) {
        self.step_sampling = sampling;
    }
    /// Admit a request whose first pages are a prefix-cache hit: the table borrows the
    /// cache-held blocks and the main and DSA ledgers adopt the hit as the start of the
    /// new generation.
    pub fn admit_cached(
        &mut self,
        requests: &mut Requests,
        request_id: u32,
        seq: u64,
        reserved_tokens: u32,
        borrowed: &[u32],
    ) -> Result<u8> {
        self.check()?;
        let (rank, local) = requests.admit_with_prefix(request_id, seq, reserved_tokens, borrowed)?;
        if let Some((slot, epoch, table)) = local {
            let length = borrowed.len() as u32 * 128;
            self.main.adopt_prefix(slot, request_id, epoch, &table, length)?;
            self.dsa.adopt_prefix(slot, request_id, epoch, &table, length)?;
        }
        Ok(rank)
    }
    pub fn retire(&mut self, requests: &mut Requests, request_id: u32, seq: u64) -> Result<()> {
        self.check()?;
        requests.validate_runtime(
            self.rank,
            self.options.resident_tokens,
            self.options.chunk_rows,
            self.options.active_per_rank,
        )?;
        requests.bind_runtime(self.id)?;
        requests.check_retirement(request_id, seq)?;
        self.drain();
        let result = unsafe { requests.retire_quiescent(request_id, seq) };
        if requests.is_poisoned() {
            self.poisoned = true;
            self.nn.poison();
        }
        result
    }
    pub fn memory_admission(&self) -> (u64, u64) {
        (self.resident_free_before_cache, self.cache_upper_bound)
    }
}
impl Drop for Runtime {
    fn drop(&mut self) {
        self.drain();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The fault injection hits every row of the sampled requests with the seed, nothing
    /// else, and nothing at all when off; it only turns tokens into non-finite reductions.
    #[test]
    fn a_decode_graph_belongs_to_one_shape_and_one_context_bound() {
        const SCORE: u64 = 512 << 20;
        let key = |rows, longest| GraphKey::new(false, rows, 4, longest, SCORE);
        assert_eq!(key(32, 1).map(|k| k.context), Some(32_768));
        assert_eq!(key(32, 32_768), key(32, 20));
        assert_ne!(key(32, 32_768), key(32, 32_769));
        assert_eq!(key(32, 131_073).map(|k| k.context), Some(1_048_576));
        // The full decode step fits the default score buffer at every bound, not a smaller one.
        assert!(key(crate::serving_batch::MAX_DECODE_ROWS, 1_048_576).is_some());
        assert_eq!(GraphKey::new(false, 128, 4, 1_048_576, SCORE / 2), None);
        // A shape runs eagerly through its warm-up at every bound of its own.
        let mut graphs = VerifyGraphs::default();
        for longest in [100, 40_000] {
            let key = key(32, longest).unwrap();
            for _ in 0..GRAPH_WARMUP {
                assert_eq!(graphs.mode(key), GraphMode::Eager);
            }
            assert_eq!(graphs.mode(key), GraphMode::Captured);
        }
    }

    #[test]
    fn injected_nonfinite_rows_are_the_rows_of_the_seeded_requests() {
        use super::super::capacity_sampler::{RequestSampling, StepRequest};
        let sampled = |seed: u64| StepRequest {
            row: 0,
            span: 1,
            sampling: RequestSampling { temperature: 0.7, top_p: 1.0, top_k: 0, min_p: 0.0, seed },
            position: 0,
            extras: None,
        };
        // Owners: a greedy request (1 row), a verify request seeded 7 (3 rows), one seeded 8.
        let owners = [(4u32, 1usize), (5, 3), (6, 1)];
        let steps = [(1usize, sampled(7)), (2, sampled(8))];
        assert_eq!(nonfinite_rows(Some(7), &owners, &steps), vec![false, true, true, true, false]);
        assert_eq!(nonfinite_rows(Some(9), &owners, &steps), vec![false; 5]);
        assert!(nonfinite_rows(None, &owners, &steps).is_empty());
        assert_eq!(injected(Reduced::Token(3), true), Reduced::NonFinite(3));
        assert_eq!(injected(Reduced::Token(3), false), Reduced::Token(3));
        assert_eq!(injected(Reduced::NonFinite(3), false), Reduced::NonFinite(3));
    }
    #[test]
    fn mtp_inputs_shift_each_sequence_by_one_and_route_outputs_to_greedy_keys() {
        // Request 7: a non-final extend chunk (rows 0..3, next prompt token 40).
        // Request 9: a decode row (row 3), output 1. Request 5: a final chunk (rows 4..6),
        // output 0.
        let tokens = [10, 11, 12, 20, 30, 31];
        let spans = [(7, 0..3), (9, 3..4), (5, 4..6)];
        // Greedy keys: request 5's last row, then request 9's row.
        let (ids, dest) = mtp_inputs(&tokens, &spans, &[5, 3], &[(7, 40)]).unwrap();
        assert_eq!(ids, vec![11, 12, 40, 0, 31, 0]);
        assert_eq!(dest, vec![5, 3]);
        // A verify request (rows 0..2: bonus, draft) takes both greedy tokens [t0, t1].
        let (ids, dest) = mtp_inputs(&[20, 21], &[(9, 0..2)], &[0, 1], &[]).unwrap();
        assert_eq!((ids, dest), (vec![0, 0], vec![0, 1]));
        // An observed non-final chunk keeps its prompt token; its key goes unused.
        let (ids, dest) = mtp_inputs(&tokens[..3], &spans[..1], &[2], &[(7, 40)]).unwrap();
        assert_eq!((ids, dest), (vec![11, 12, 40], vec![]));
        // A chunk with neither a next token nor an output is refused, as are bad spans.
        assert!(mtp_inputs(&tokens[..3], &spans[..1], &[], &[]).is_err());
        assert!(mtp_inputs(&tokens[..3], &[(7, 0..4)], &[2], &[]).is_err());
        assert!(mtp_inputs(&tokens[..3], &[(7, 1..1)], &[2], &[]).is_err());
    }
    #[test]
    fn logical_and_physical_cold_limits_refuse_before_any_driver_query() {
        let base = Options {
            rank: 0,
            resident_tokens: 1048576,
            chunk_rows: 64,
            score_bytes: 128 << 20,
            active_per_rank: 16,
            mtp: false,
            mtp_drafts: 1,
            verify_graph: false,
            verify_shared_overlap: false,
        };
        base.validate().unwrap();
        for active_per_rank in [24, 32] {
            Options { active_per_rank, ..base }.validate().unwrap();
        }
        for invalid in [
            Options { rank: 8, ..base },
            Options { active_per_rank: 0, ..base },
            Options { active_per_rank: 33, ..base },
            Options { chunk_rows: 15, ..base },
            Options { chunk_rows: 64, mtp: true, ..base },
            Options { mtp_drafts: 2, ..base },
            Options { mtp: true, mtp_drafts: 8, ..base },
            // Verify graphs need MTP with two drafts.
            Options { verify_graph: true, ..base },
            Options { verify_graph: true, mtp: true, mtp_drafts: 1, chunk_rows: 128, ..base },
            Options {
                resident_tokens: 0,
                ..base
            },
            Options {
                resident_tokens: 129,
                ..base
            },
            Options {
                resident_tokens: crate::serving_batch::MAX_RESIDENT_TOKENS + 128,
                ..base
            },
            Options {
                chunk_rows: 0,
                ..base
            },
            Options {
                chunk_rows: crate::serving_batch::MAX_STEP_ROWS + 1,
                ..base
            },
            Options {
                score_bytes: 8 << 20,
                ..base
            },
            Options {
                score_bytes: 513 << 20,
                ..base
            },
        ] {
            assert!(invalid.validate().is_err());
        }
        Options {
            resident_tokens: 8192,
            score_bytes: 8 << 20,
            ..base
        }
        .validate()
        .unwrap();
    }
}
