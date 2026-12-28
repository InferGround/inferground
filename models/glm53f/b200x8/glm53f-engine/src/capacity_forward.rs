//! Complete native 78-layer capacity composition over actual rank-local plans, with the
//! optional MTP layer 78 (speculative drafts) after the trunk's LM head in every step.
//! This bring-up profile is independent from the frozen short-request entry.
pub use super::capacity_nn::{Bundle, Bundles};
#[cfg(test)]
pub(crate) use super::capacity_nn::available_disk_bytes;
pub(crate) use super::capacity_nn::{
    enforce_kda_disk_cap, touch_kda_file, write_kda_disk_bounded, CompletedKdaDownload, CopyDrain,
    KdaDiskPolicy,
};
use super::capacity_requests::Commit;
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
use glm53f_kernels::glm53f::r5_greedy::{Reduced, RowsWorkspace as GreedyRows};
use glm53f_kernels::host::{DeviceBuf, Event, H2dRecord, Stream, current_device_index, device_memory_info};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("capacity-forward: {value}"))
}
/// Verify graph: the context bound within which every kernel bound of a verify step is fixed
/// (`serving_batch::decode_context`).
const GRAPH_CONTEXT: u32 = 32_768;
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
        if self.verify_graph && (!self.mtp || self.mtp_drafts < 2 || cfg!(feature = "digest")) {
            return Err(error("verify graphs need MTP with two or more drafts and a build without digests"));
        }
        if self.verify_shared_overlap && cfg!(feature = "digest") {
            return Err(error("the verify shared overlap needs a build without digests"));
        }
        if self.rank >= 8
            || self.resident_tokens == 0
            || !self.resident_tokens.is_multiple_of(128)
            || self.resident_tokens > crate::serve_launch::MAX_RESIDENT_TOKENS
            || !(1..=crate::serving_batch::MAX_STEP_ROWS).contains(&self.chunk_rows)
            || !(1..=MAX_ACTIVE_PER_RANK).contains(&self.active_per_rank)
            || self.active_per_rank as usize > self.chunk_rows
            || self.score_bytes > 512 << 20
            || self.score_bytes < (u64::from(self.resident_tokens.min(1_048_576)) + 128) * 16
            || (self.mtp && self.chunk_rows <= 64)
            || !(1..=crate::serving_batch::MAX_MTP_DRAFTS).contains(&usize::from(self.mtp_drafts))
            || (!self.mtp && self.mtp_drafts != 1)
        {
            return Err(error(
                "rank, initial NN rows, resident extent or physical four-row score budget refused",
            ));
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
/// with `-DGLM53F_CAPACITY_ROWS=4096`, `scripts/glm53f/capacity-build-leaves-rows.py`), and
/// that build with a batched LM head of 128 rows for three drafts
/// (`--mtp-head-rows 128`).
const MTP_LEAF_SHA: [&str; 1] = [
    "9e0eddb195070051b01a2aa12470bdae3bc30bd48cbedde60136f2823a51a503",
];
/// A leaf whose bytes match `directory/manifest.json` (when present) or one of `shas`.
fn leaf(directory: &Path, name: &'static str, shas: &[&str]) -> Result<serving_dsa::Library> {
    let path = directory.join(name);
    let meta = std::fs::symlink_metadata(&path).map_err(error)?;
    if !meta.is_file() {
        return Err(error("original leaf must be an actual file"));
    }
    let body = std::fs::read(path).map_err(error)?;
    let actual_sha = crate::mtp_head::sha256_hex(&body);
    let actual_fnv = super::fnv1a64_bytes(&body);
    if let Ok(manifest_raw) = std::fs::read(directory.join("manifest.json")) {
        let manifest: serde_json::Value = serde_json::from_slice(&manifest_raw).map_err(error)?;
        if let Some(row) = manifest["modules"].get(name) {
            if row["bytes"].as_u64() != Some(body.len() as u64)
                || row["sha256"].as_str() != Some(actual_sha.as_str())
                || row["fnv1a64"].as_u64() != Some(actual_fnv)
            {
                return Err(error(format!("leaf manifest mismatch: {name}")));
            }
            return Ok(serving_dsa::Library {
                directory: directory.to_owned(),
                bytes: body.len(),
                fnv1a64: actual_fnv,
            });
        }
    }
    if !shas.contains(&actual_sha.as_str()) {
        return Err(error(format!("original leaf SHA changed: {name}")));
    }
    Ok(serving_dsa::Library {
        directory: directory.to_owned(),
        bytes: body.len(),
        fnv1a64: actual_fnv,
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
    /// Debug-only step profile (`GLM53F_DEBUG_STEP_PROFILE`): GPU span of the second draft
    /// and the GPU gap from this step's end to its start (ms).
    pub gpu_b_ms: Option<f32>,
    pub gpu_ab_gap_ms: Option<f32>,
    /// Debug-only deeper drafts (`GLM53F_DEBUG_EXTRA_DRAFTS`): per output request, in request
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
    *VALUE.get_or_init(|| match std::env::var("GLM53F_DEBUG_MTP_INPUT").as_deref() {
        Ok("unshifted") => Some("unshifted"),
        Ok("swapped") => Some("swapped"),
        Ok("always_accept") => Some("always_accept"),
        Ok("second_row0") => Some("second_row0"),
        _ => None,
    })
}
/// Debug-only step profile switch (`GLM53F_DEBUG_STEP_PROFILE=1`): time the second draft on
/// the GPU and report the host stages in service step events. Off, no event is recorded.
pub(crate) fn step_profile() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("GLM53F_DEBUG_STEP_PROFILE").as_deref() == Ok("1"))
}
/// Debug-only fault injection (`GLM53F_DEBUG_NONFINITE_SEED=S`): the final greedy reduction of
/// every output row of a device-sampled request whose seed is `S` reads as non-finite, as it
/// does when the model's logits there hold a NaN. Tests the handling of non-finite logits on
/// a real service; off (the default), nothing changes.
pub(crate) fn nonfinite_seed() -> Option<u64> {
    static VALUE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("GLM53F_DEBUG_NONFINITE_SEED").ok().and_then(|v| v.parse().ok()))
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
/// Debug-only measurement of deeper drafts (`GLM53F_DEBUG_EXTRA_DRAFTS=n`, 1 to 8): `n` more
/// MTP-only passes per step after the configured drafts. Their drafts are reported in the
/// service step events and never verified, so the emitted tokens do not change.
pub(crate) fn extra_drafts() -> u32 {
    static VALUE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("GLM53F_DEBUG_EXTRA_DRAFTS")
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|count| (1..=8).contains(count))
            .unwrap_or(0)
    })
}
/// Debug-only measurement (`GLM53F_DEBUG_DRAFT_ACCEPT=n`, 1 to 999): the scheduler lets a
/// draft reach verification unchanged with probability n / 1000 (see
/// `RankScheduler::set_draft_accept`).
pub(crate) fn draft_accept() -> Option<u16> {
    static VALUE: std::sync::OnceLock<Option<u16>> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("GLM53F_DEBUG_DRAFT_ACCEPT")
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|share| (1..=999).contains(share))
    })
}
/// Debug-only measurement (`GLM53F_DEBUG_FIRST_CHUNK=n`, a positive multiple of 128): every
/// prompt longer than n tokens is prefilled in a first chunk of n tokens and the rest in later
/// steps, the extend a request continues from after a prefix-cache hit of n tokens.
pub(crate) fn first_chunk() -> Option<usize> {
    static VALUE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("GLM53F_DEBUG_FIRST_CHUNK")
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|tokens: &usize| *tokens > 0 && tokens.is_multiple_of(128))
    })
}
/// Debug-only measurement (`GLM53F_DEBUG_VERIFY_EXTEND=1`): the service runs its pure verify
/// steps in the extend collective mode, the path the verify rows of a mixed step take, with
/// no prompt rows on any rank.
pub(crate) fn verify_extend() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("GLM53F_DEBUG_VERIFY_EXTEND").as_deref() == Ok("1"))
}
/// The inputs of one request's next draft: (request, its previous draft, index of the
/// row whose post-norm MTP hidden it reads among the draft rows of the pass before).
type SecondDraft = (u32, u32, u32);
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
    rank: usize,
    layer: u16,
    save_every_step: bool,
) -> Result<()> {
    let mut since = std::time::Instant::now();
    if crate::flash_contract::is_kda_layer(usize::from(layer)) {
        let batch = plan.rank_sequences()[rank].len();
        nn.run_kda_layer(stream, layer, batch, save_every_step)?;
        return Ok(());
    }
    let dsa_slot = crate::flash_contract::dsa_layer_slot(usize::from(layer))
        .ok_or_else(|| error(format!("layer {layer} is neither KDA nor DSA")))? as u16;
    let mut inputs = nn.prepare(stream, layer)?;
    host_mark(0, &mut since);
    if local.is_empty() {
        dsa.idle(dsa_slot)?;
        let empty = DeviceBuf::from_dev_ptr(inputs.query.ptr().cast_mut(), 0);
        unsafe {
            main.layer(
                dsa_slot,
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
            .project(stream, dsa_slot, local.len(), &inputs.query, PathKind::Query)?
    };
    let absorbed_nope =
        unsafe { absorbed.buffer(stream, dsa_slot, local.len(), PathKind::Query)? };
    host_mark(1, &mut since);
    capacity_digest!(stream, layer, "absorbed", absorbed_nope, local.len() * 64 * 512 * 2, local.len());
    let main_view = unsafe {
        main.layer(
            dsa_slot,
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
            dsa.full_kpool(
                dsa_slot,
                serving_dsa::KpoolProjection {
                    query: &index.query,
                    k_norm: &index.k_norm,
                    weights_f32: &index.weights_f32,
                    compress_gate: &index.compress_gate,
                    compress_ape: index.compress_ape,
                },
            )?
        },
        None => dsa.shared(dsa_slot)?,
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
            dsa_slot,
            local.len(),
            latent.buffer(stream)?,
            PathKind::Value,
        )?
    };
    drop(inputs);
    let restored_value =
        unsafe { restored.buffer(stream, dsa_slot, local.len(), PathKind::Value)? };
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
    reduce_rows_at(greedy, stage, stream, logits, 0)
}
/// One greedy reduction over contiguous logits rows, keys queued into `stage[stage_row_offset..]`.
fn reduce_rows_at(
    greedy: &mut GreedyRows,
    stage: &DeviceBuf,
    stream: &Stream,
    logits: &[DeviceBuf],
    stage_row_offset: usize,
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
        .launch_and_queue_at(stream, &block, logits.len() as u32, stage, stage_row_offset)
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
/// are done after the first; the rest keep rare shapes eager), and the graphs per step kind.
const GRAPH_WARMUP: u32 = 8;
const GRAPH_SHAPES: usize = 64;
/// The verify graphs, one per exact local shape (`(mtp_only, local rows)`: the full
/// 96 / 32 rows, and the few small shapes of the tail, 0, 3, 6 / 0, 1, 2), all in the first
/// graph's private pool. Exact shapes need no padding, so every replay is the eager step.
#[derive(Default)]
struct VerifyGraphs {
    slots: std::collections::BTreeMap<(bool, usize), GraphSlot>,
}
#[derive(Default)]
struct GraphSlot {
    eager: u32,
    captured: Option<Captured>,
}
impl VerifyGraphs {
    /// How a step of `key`'s shape runs; counts its eager steps.
    fn mode(&mut self, key: (bool, usize)) -> GraphMode {
        let graphs = self.slots.iter().filter(|(k, s)| k.0 == key.0 && s.captured.is_some()).count();
        let slot = self.slots.entry(key).or_default();
        if slot.captured.is_some() {
            GraphMode::Replayed
        } else if slot.eager >= GRAPH_WARMUP && graphs < GRAPH_SHAPES {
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
    fn captured(&self, key: (bool, usize)) -> Option<&Captured> {
        self.slots.get(&key).and_then(|slot| slot.captured.as_ref())
    }
    fn store(&mut self, key: (bool, usize), captured: Captured) {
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
    rank: usize,
    tokens: &'s [u32],
    extend: bool,
    layer_end: u16,
    verify_step: bool,
    mtp_ids: &'s [u32],
    mtp_dest: &'s [i32],
    last: &'s [usize],
    output_requests: &'s [u32],
    vision_pieces: &'s [crate::serve_vision::VisionEmbedPiece],
}

/// Coarse interior anchor positions mirrored on retirement (`select_kda_mirror_boundaries`):
/// first 4K anchor (`4,096`) plus every 16K stride (`16,384`, `32,768`, ...). The other 4K
/// strides are snapshotted as spares (`record_spare_snapshot`), so they cost no other snapshot
/// its slot.
#[inline]
fn is_coarse_kda_anchor(next_pos: u32) -> bool {
    next_pos == 4096 || (next_pos >= 16384 && next_pos.is_multiple_of(16384))
}
fn kda_lazy_verify_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GLM53F_KDA_LAZY_VERIFY").map(|v| v.trim() != "0").unwrap_or(true))
}

/// Stage per-sequence KDA state slots (`init_slots`, `out_slots`, `cu_seqlens`) once per step.
/// Brand-new sequences (`prefix_len == 0`) use `init_slot = -1` so the KDA kernel starts from
/// exact zeros in registers regardless of prior slot contents. Sequences admitted from the
/// prefix cache read their terminal block's read-only KDA snapshot slot. Pure decode MTP verify
/// steps (`<= 128` rows, `<= 4` rows/seq) use lazy 1-write verify (`save_every_step = false`),
/// writing only each sequence's final verify token slot and replaying rejected or intermediate-
/// boundary sequences in 1 launch across all 34 layers after token acceptance. Mixed verify or
/// prefix-cached prefill steps crossing a 128-token page boundary use `save_every_step = true`.
fn stage_kda_for_step<D: ArenaDevice>(
    nn: &mut capacity_nn::Layers,
    stream: &Stream,
    plan: &PackedBatch<'_, D>,
    rank: usize,
    verify_step: bool,
    output_requests: &[u32],
) -> Result<(bool, bool)> {
    let seqs = &plan.sequences()[plan.rank_sequences()[rank].clone()];
    if seqs.is_empty() {
        return Ok((verify_step, false));
    }
    let prefix_enabled = nn.kda_pool_mut().prefix_cache_enabled();
    let has_verify = seqs.iter().any(|s| s.phase == RequestPhase::Verify);
    let lazy_verify = verify_step
        && kda_lazy_verify_enabled()
        && !nn.kda_force_serial()
        && plan.mode() == crate::serving_batch::CollectiveMode::Decode
        && plan.rank_rows()[rank].len() <= crate::serving_batch::MAX_DECODE_ROWS
        && seqs.iter().all(|s| s.phase == RequestPhase::Verify && s.rows.len() <= 4);
    let has_page_boundary = !lazy_verify
        && prefix_enabled
        && seqs.iter().any(|s| {
            s.phase != RequestPhase::Verify
                && s.rows
                    .clone()
                    .any(|g_idx| (plan.rows()[g_idx].position + 1) % 128 == 0)
        });
    let save_every_step = !lazy_verify && (verify_step || has_verify || has_page_boundary);
    let mut init_slots = Vec::with_capacity(seqs.len());
    let mut out_slots = Vec::with_capacity(if save_every_step {
        plan.rank_rows()[rank].len()
    } else {
        seqs.len()
    });
    let mut cu_seqlens = Vec::with_capacity(seqs.len() + 1);
    cu_seqlens.push(0i32);
    let mut acc = 0i32;
    nn.kda_pool_mut().begin_step();
    let stage_result: Result<()> = (|| {
        for s in seqs {
            let rid = u64::from(s.request_id);
            let (is_new, active) = match nn.kda_pool_mut().active_slot(rid) {
                Ok(existing) => (false, existing),
                Err(_) => (true, nn.kda_pool_mut().allocate(rid)?),
            };
            let init = if is_new {
                if s.prefix_len > 0 {
                    nn.kda_pool_mut().take_admitted_prefix(rid).unwrap_or(-1)
                } else {
                    -1
                }
            } else if s.prefix_len == 0 {
                -1
            } else {
                active
            };
            nn.kda_pool_mut().pin_step_slot(init);
            init_slots.push(init);
            if lazy_verify {
                let final_slot = nn.kda_pool_mut().begin_mtp_verify_lazy(rid, s.rows.len(), acc)?;
                out_slots.push(final_slot);
            } else if s.phase == RequestPhase::Verify {
                let rb = nn.kda_pool_mut().begin_mtp_verify(rid, s.rows.len())?;
                out_slots.extend_from_slice(&rb);
            } else if save_every_step {
                let row_end = s.rows.end;
                let prompt_bounds = if prefix_enabled && s.phase == RequestPhase::Extend {
                    nn.kda_pool_mut().request_prompt_boundaries(rid)
                } else {
                    None
                };
                let is_final_extend = s.phase == RequestPhase::Extend && output_requests.contains(&s.request_id);
                // Sparse prefill checkpointing: snapshot and pin the request's prompt-tail boundary
                // (and straddle predecessor when within 16 tokens of a 128-token page) across any
                // chunk split so active requests' prompt boundaries cannot be evicted while
                // generating. Other prefill positions snapshot coarse anchors (4K + every 16K),
                // observed shared-prefix junctions (pinned too) and, as spares, the 4K strides.
                let (last_boundary, prev_boundary) =
                    if prefix_enabled && prompt_bounds.is_none() && is_final_extend {
                        let mut it = s
                            .rows
                            .clone()
                            .rev()
                            .filter(|&g_idx| (plan.rows()[g_idx].position + 1) % 128 == 0);
                        let last = it.next();
                        // When a chunk ends at or within 16 tokens of a 128-token boundary,
                        // bigram matching (`prompt_len % 128 in {0, 1}`) and multi-turn prompts
                        // whose thinking markers straddle the boundary align to `last - 128`,
                        // so also snapshot the immediately preceding 128-token boundary.
                        let prev = if last.is_some_and(|g| row_end.saturating_sub(g) <= 16) {
                            it.next()
                        } else {
                            None
                        };
                        (last, prev)
                    } else {
                        (None, None)
                    };
                let junction_pos = if prefix_enabled && s.phase == RequestPhase::Extend {
                    nn.kda_pool_mut().request_junction(rid)
                } else {
                    None
                };
                for g_idx in s.rows.clone() {
                    let row = &plan.rows()[g_idx];
                    let is_last = g_idx + 1 == row_end;
                    let next_pos = row.position + 1;
                    let is_128 = prefix_enabled && next_pos % 128 == 0;
                    if is_128 {
                        let block_id = row.local_token_location / 128;
                        let is_stride = is_coarse_kda_anchor(next_pos);
                        let is_prompt_boundary = match prompt_bounds {
                            Some((primary, prev)) => {
                                (primary > 0 && next_pos == primary)
                                    || (prev > 0 && next_pos == prev)
                            }
                            None => Some(g_idx) == last_boundary || Some(g_idx) == prev_boundary,
                        };
                        let is_junction = junction_pos == Some(next_pos);
                        let is_kept = is_prompt_boundary || is_junction;
                        let is_spare = s.phase == RequestPhase::Extend
                            && next_pos % 4096 == 0
                            && !is_kept
                            && !is_stride;
                        let should_snap = match s.phase {
                            RequestPhase::Extend => is_kept || is_stride || is_spare,
                            RequestPhase::Decode => true,
                            RequestPhase::Verify | RequestPhase::Draft => false,
                        };
                        if should_snap {
                            let snap = if s.phase == RequestPhase::Decode {
                                nn.kda_pool_mut()
                                    .record_decode_prefix_snapshot(rid, block_id, is_stride)
                            } else if is_spare {
                                nn.kda_pool_mut().record_spare_snapshot(block_id)
                            } else {
                                nn.kda_pool_mut().record_prefix_snapshot(block_id)
                            };
                            if let Some(snap) = snap {
                                // This step writes the slot: no other snapshot of the step may take it.
                                nn.kda_pool_mut().pin_step_slot(snap);
                                if is_kept && s.phase == RequestPhase::Extend {
                                    nn.kda_pool_mut().pin_prompt_snapshot(rid, snap);
                                }
                                out_slots.push(snap);
                                if is_last {
                                    nn.kda_pool_mut().set_active_to_snapshot(rid, snap);
                                }
                                continue;
                            }
                        } else {
                            // Clear any stale snapshot from a recycled arena block.
                            nn.kda_pool_mut().invalidate_block(block_id);
                        }
                    }
                    if is_last {
                        let writable = nn.kda_pool_mut().ensure_writable_active(rid)?;
                        out_slots.push(writable);
                    } else {
                        out_slots.push(-1);
                    }
                }
            } else {
                let writable = nn.kda_pool_mut().ensure_writable_active(rid)?;
                out_slots.push(writable);
            }
            acc += s.rows.len() as i32;
            cu_seqlens.push(acc);
        }
        Ok(())
    })();
    nn.kda_pool_mut().end_step();
    stage_result?;
    nn.stage_kda_meta(stream, &init_slots, &out_slots, &cu_seqlens, save_every_step, lazy_verify)?;
    Ok((save_every_step, lazy_verify))
}
/// A step's submission from the embedding through the MTP head: what an eager step runs
/// and what a verify graph captures, so the two are the same code. Returns the
/// open cache steps (finished by the caller after its waits), trunk logits rows, and
/// whether KDA ran in lazy 1-write verify mode.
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
) -> Result<(serving_mla::Step<'r, 'p, 'a, D>, serving_dsa::Step<'r, 'p, 'a, D>, Vec<DeviceBuf>, bool)> {
    o.nn.begin_with_vision(stream, input.epoch, input.tokens, input.extend, input.vision_pieces)?;
    let long_kpool = plan.rows()[local.clone()]
        .iter()
        .any(|r| r.causal_len > crate::flash_contract::INDEX_TOPK as u32);
    o.nn.set_long_kpool(long_kpool);
    let (kda_save_every, kda_lazy_verify) =
        stage_kda_for_step(o.nn, stream, plan, input.rank, input.verify_step, input.output_requests)?;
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
            logits = target_head(o.nn, o.greedy, o.stage, stream, input.last, input.verify_step).inspect_err(|e| {
                eprintln!("capacity-forward: rank={} epoch={} target_head failed: {e}", input.rank, input.epoch);
            })?;
            o.nn.mtp_begin(stream, input.mtp_ids, input.mtp_dest, o.greedy.results()).inspect_err(|e| {
                eprintln!("capacity-forward: rank={} epoch={} mtp_begin failed: {e}", input.rank, input.epoch);
            })?;
        }
        unsafe {
            layer_pass(
                o.nn,
                o.bank,
                o.decoder,
                &mut main,
                &mut dsa,
                stream,
                plan,
                local,
                input.rank,
                layer,
                kda_save_every,
            )
            .inspect_err(|e| {
                eprintln!(
                    "capacity-forward: rank={} epoch={} layer={layer} rows={} extend={} failed: {e}",
                    input.rank,
                    input.epoch,
                    local.len(),
                    input.extend
                );
            })?
        };
    }
    // The layers time themselves (stages 0..19); the tail starts here.
    *since = std::time::Instant::now();
    // The MTP head is enqueued before the owners' final drains; without the MTP layer
    // the trunk head follows them as before.
    if let Some((greedy, stage)) = o.draft_greedy.as_mut() {
        let drafts = o.nn.mtp_finish(stream, input.last)?;
        reduce_rows(greedy, stage, stream, &drafts)?;
    }
    Ok((main, dsa, logits, kda_lazy_verify))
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
    let long_kpool = plan.rows()[local.clone()]
        .iter()
        .any(|r| r.causal_len > crate::flash_contract::INDEX_TOPK as u32);
    o.nn.set_long_kpool(long_kpool);
    let mut main = unsafe { o.main.begin_last(stream, plan)? };
    let mut dsa = unsafe { o.dsa.begin_last(stream, plan)? };
    host_mark(27, since);
    unsafe {
        layer_pass(
            o.nn,
            o.bank,
            o.decoder,
            &mut main,
            &mut dsa,
            stream,
            plan,
            local,
            0,
            capacity_nn::MTP_LAYER,
            false,
        )?
    };
    let (greedy, stage) = o.draft_greedy.as_mut().ok_or_else(|| error("second drafts need the MTP layer"))?;
    let logits = o.nn.mtp_finish(stream, input.last)?;
    reduce_rows(greedy, stage, stream, &logits)?;
    Ok((main, dsa))
}
/// Chained Draft 2 + Draft 3 submission on one stream (and one CUDA graph when captured):
/// Draft 2 writes keys to `stage[0..n]` and leaves post-norm hidden in `contribution_bf16`;
/// Draft 3 unpacks Draft 2's greedy keys directly on device via `begin_mtp_chained` and writes
/// keys to `stage[n..2*n]` without any intermediate CPU-GPU synchronization.
///
/// # Safety
/// As [`layer_pass`].
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
unsafe fn submit_mtp_chain<'o, 'r, 'p, 'a, D: ArenaDevice>(
    o: Owners<'o, 'r>,
    stream: &'p Stream,
    plan1: &'p PackedBatch<'a, D>,
    local1: &std::ops::Range<usize>,
    plan2: &'p PackedBatch<'a, D>,
    local2: &std::ops::Range<usize>,
    ids: &[u32],
    hidden: &[u32],
    extend: bool,
    rank: usize,
    since: &mut std::time::Instant,
) -> Result<(serving_mla::Step<'r, 'p, 'a, D>, serving_dsa::Step<'r, 'p, 'a, D>)> {
    let n = local1.len();
    o.nn.begin_mtp_only(stream, ids, hidden, extend)?;
    let long_kpool1 = plan1.rows()[local1.clone()]
        .iter()
        .any(|r| r.causal_len > crate::flash_contract::INDEX_TOPK as u32);
    o.nn.set_long_kpool(long_kpool1);
    let mut main1 = unsafe { o.main.begin_last_staged(stream, plan1, 0)? };
    let mut dsa1 = unsafe { o.dsa.begin_last_staged(stream, plan1, 0)? };
    host_mark(27, since);
    unsafe {
        layer_pass(
            o.nn,
            o.bank,
            o.decoder,
            &mut main1,
            &mut dsa1,
            stream,
            plan1,
            local1,
            rank,
            capacity_nn::MTP_LAYER,
            false,
        )?
    };
    let (greedy, stage) = o.draft_greedy.as_mut().ok_or_else(|| error("chained drafts need the MTP layer"))?;
    let logits1 = o.nn.mtp_finish_chained(stream, n)?;
    reduce_rows_at(greedy, stage, stream, &logits1, 0)?;
    main1.finish_chained()?;
    dsa1.finish_chained()?;

    // Draft 3 directly on the same stream, reading Draft 2's device greedy keys and post-norm hidden.
    o.nn.begin_mtp_chained(stream, n, greedy.results(), extend)?;
    let long_kpool2 = plan2.rows()[local2.clone()]
        .iter()
        .any(|r| r.causal_len > crate::flash_contract::INDEX_TOPK as u32);
    o.nn.set_long_kpool(long_kpool2);
    let mut main2 = unsafe { o.main.begin_last_staged(stream, plan2, 1)? };
    let mut dsa2 = unsafe { o.dsa.begin_last_staged(stream, plan2, 1)? };
    unsafe {
        layer_pass(
            o.nn,
            o.bank,
            o.decoder,
            &mut main2,
            &mut dsa2,
            stream,
            plan2,
            local2,
            rank,
            capacity_nn::MTP_LAYER,
            false,
        )?
    };
    let logits2 = o.nn.mtp_finish_chained(stream, n)?;
    reduce_rows_at(greedy, stage, stream, &logits2, n)?;
    Ok((main2, dsa2))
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
    /// The next step's encoded vision images keyed by internal request_id (`set_step_vision`).
    step_vision: Vec<(u32, Vec<(crate::serve_vision::ImageLayout, *const std::ffi::c_void)>)>,
    /// Debug-only second-draft timing events [start, end] (`step_profile`), and the span
    /// and gap they measured in the current step.
    phase_b: Option<[Event; 2]>,
    phase_b_ms: Option<(f32, f32)>,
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
        if glm53f_kernels::is_stub_build() {
            return Err(error("a CUDA build is required"));
        }
        if current_device_index() != i32::from(options.rank)
            || glm53f_kernels::CaptureGuard::active()
            || std::env::var_os("GLM53F_R5_NATIVE_MLA_DIR").is_some()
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
        if crate::mtp_head::sha256_hex(&raw) != crate::flash_contract::CONFIG_SHA {
            return Err(error("checkpoint configuration SHA changed"));
        }
        let config = crate::config::Glm53fConfig::from_json(&raw)?;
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
        cfg.layers = crate::flash_contract::LAYERS as u16;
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
        let mut bank = unsafe {
            let dsa_layers: Vec<u16> = {
                let mut v = crate::flash_contract::FULL_LAYERS.to_vec();
                if options.mtp {
                    v.push(crate::flash_contract::MTP_LAYER as u16);
                }
                v
            };
            Bank::open_layers(
                &artifacts.projection,
                owner.clone(),
                i32::from(options.rank),
                options.chunk_rows,
                projection::required_bytes(options.chunk_rows)?,
                dsa_layers.len(),
                |slot| {
                    let layer = dsa_layers[usize::from(slot)];
                    Ok((
                        f.resident_view(layer, "self_attn.kv_b_proj.weight")?,
                        DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 0),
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
            options.resident_tokens > 1_048_576,
            mtp_leaf.as_ref(),
        )?;
        bank.enable_deepgemm_einsum(&artifacts.nn.head.directory)?;
        super::capacity_worker::startup_mark("nn_open");
        if options.verify_shared_overlap {
            nn.enable_verify_shared_overlap(options.output_rows())?;
            eprintln!(
                "GLM53F_R10K_VERIFY_SHARED_OVERLAP rank={} rows={}",
                options.rank,
                options.output_rows()
            );
        }
        let main_bytes = serving_mla::required_bytes_fp8_layers(
            options.resident_tokens,
            options.chunk_rows,
            options.mtp,
        )?;
        // Exact own-allocation bound: FP8 MLA main caches, 11 (or 12 with MTP) kpool=4 index
        // caches + block mirrors, fixed DSA scratch (<256 MiB), SDK scratch (384 MiB), and
        // 1 GiB headroom.
        let dsa_layers = 11 + u64::from(options.mtp);
        let kpool_total_pages = if options.resident_tokens <= 1_048_576 {
            ((options.resident_tokens as usize) / crate::kpool_indexer::POOL_PAGE_TOKENS).max(64) * 8
        } else {
            (((options.resident_tokens as usize) / crate::kpool_indexer::POOL_PAGE_TOKENS) * 2).max(32_768)
        };
        let arena_blocks = ((options.resident_tokens as usize) / 128).max(128);
        let dsa_cache_bytes = dsa_layers
            * ((kpool_total_pages * crate::kpool_indexer::PAGE_BYTES_TOTAL + arena_blocks * 32 * 132) as u64);
        let cache_upper_bound = main_bytes as u64
            + dsa_cache_bytes
            + options.score_bytes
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
                        &["62bbd731cc833a495b968f0b77b5f2680d15443a00ee468923ba1f8365016dc3"],
                    )?,
                    score: leaf(
                        &artifacts.leaves,
                        "libmqa_score.so",
                        &["e1a85e9d2ab56b68e3f8a2c089d8ef6d7b46beb0af9814d1189254eee4569fdb"],
                    )?,
                    exact: leaf(
                        &artifacts.leaves,
                        "libdsa_exact.so",
                        &["b410cf67da566c1ff6d15c5dfcbb0706d670e835fde05a5ddf35fcc7a0191d76"],
                    )?,
                    paged: if PAGED_DECODE {
                        Some(leaf(
                            &artifacts.leaves,
                            "libmqa_paged.so",
                            &["34b45af6b111c0043e0543432d8c551f491449eb6648918b47970ffd01d81302"],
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
            &["18c99b3949f1fba72a376921a18cac22c169076a8c4c2bbcb91a925242af63b2"],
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
            step_vision: Vec::new(),
            phase_b: if step_profile() {
                Some([Event::new_timing().map_err(error)?, Event::new_timing().map_err(error)?])
            } else {
                None
            },
            phase_b_ms: None,
        })
    }
    pub fn enable_vision(&mut self, checkpoint_dir: &Path) -> Result<()> {
        self.check()?;
        if !self.decoder.has_dense() {
            return Err(error("the vision tower's attention needs the FlashInfer cubin wheel next to the SDK"));
        }
        self.nn.enable_vision(checkpoint_dir)
    }
    pub fn encode_vision_image(&mut self, height: u32, width: u32, rgb_u8: &[u8]) -> Result<DeviceBuf> {
        self.check()?;
        let stream = self.owner.lock().map_err(error)?;
        let out = self.nn.encode_vision_image(&stream, &mut self.decoder, height, width, rgb_u8)?;
        sync_kernel_writes(&stream, "vision encode completion")?;
        Ok(out)
    }
    pub fn set_step_vision(
        &mut self,
        vision: Vec<(u32, Vec<(crate::serve_vision::ImageLayout, *const std::ffi::c_void)>)>,
    ) {
        self.step_vision = vision;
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
            || glm53f_kernels::CaptureGuard::active()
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
        self.forward_late(
            epoch,
            requests,
            chunks,
            group_mode,
            output_requests,
            observe_complete_logits,
            next_tokens,
            None,
        )
    }
    /// [`Self::forward`] with an optional late-mask callback invoked once the trunk and heads
    /// have been enqueued on the device stream and before device sampling is enqueued.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_late(
        &mut self,
        epoch: u64,
        requests: &mut Requests,
        chunks: &[Chunk<'_>],
        group_mode: crate::serving_batch::CollectiveMode,
        output_requests: &[u32],
        observe_complete_logits: bool,
        next_tokens: &[(u32, u32)],
        late_masks: Option<&mut dyn FnMut(&mut Vec<(u32, super::capacity_sampler::StepSampling)>) -> Result<()>>,
    ) -> Result<Output> {
        let drafts = self.options.mtp_drafts;
        self.forward_drafts_late(
            epoch,
            requests,
            chunks,
            group_mode,
            output_requests,
            observe_complete_logits,
            next_tokens,
            drafts,
            late_masks,
        )
    }
    /// [`Self::forward`] producing `step_drafts` drafts per output request, at most the
    /// configured count (a shallow step of the adaptive depth produces fewer). Every
    /// rank passes the same count: each further draft is one more collective MTP-only pass.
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
    ) -> Result<Output> {
        self.forward_drafts_late(
            epoch,
            requests,
            chunks,
            group_mode,
            output_requests,
            observe_complete_logits,
            next_tokens,
            step_drafts,
            None,
        )
    }
    /// [`Self::forward_drafts`] with an optional late-mask callback (`GLM53F_GRAMMAR_OVERLAP`)
    /// invoked right after the trunk / verify-graph launch and before device sampling.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_drafts_late(
        &mut self,
        epoch: u64,
        requests: &mut Requests,
        chunks: &[Chunk<'_>],
        group_mode: crate::serving_batch::CollectiveMode,
        output_requests: &[u32],
        observe_complete_logits: bool,
        next_tokens: &[(u32, u32)],
        step_drafts: u8,
        late_masks: Option<&mut dyn FnMut(&mut Vec<(u32, super::capacity_sampler::StepSampling)>) -> Result<()>>,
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
                self.forward_inner(epoch, &plan, output_requests, observe_complete_logits, next_tokens, late_masks)
            }))
            .unwrap_or_else(|_| Err(error("native capacity epoch panicked")))
        };
        since = std::time::Instant::now();
        if result.is_err() {
            self.drain();
        }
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
                let verified = u32::from(step_drafts) - 1;
                if verified == 2 && extra_drafts() == 0 {
                    // Chained Draft 2 + Draft 3 in a single GPU submission / CUDA graph with
                    // one final host synchronization (eliminates the mid-draft host round-trip).
                    let (d2_tokens, d2_finite, d3_tokens, d3_finite, mode) =
                        self.second_drafts_chain(requests, group_mode, &seconds)?;
                    for (input, _) in seconds.iter().zip(&d2_finite).filter(|(_, &f)| !f) {
                        if !output.failed.iter().any(|(id, _)| *id == input.0) {
                            output.failed.push((input.0, "non-finite MTP logits".to_string()));
                        }
                    }
                    for (input, _) in seconds.iter().zip(&d3_finite).filter(|(_, &f)| !f) {
                        if !output.failed.iter().any(|(id, _)| *id == input.0) {
                            output.failed.push((input.0, "non-finite MTP logits".to_string()));
                        }
                    }
                    if let Some((span, gap)) = self.phase_b_ms.take() {
                        output.gpu_b_ms = Some(output.gpu_b_ms.unwrap_or(0.0) + span);
                        output.gpu_ab_gap_ms.get_or_insert(gap);
                    }
                    if d2_tokens.len() != seconds.len() || d3_tokens.len() != seconds.len() {
                        return Err(error("chained further drafts differ from the first"));
                    }
                    for (((request, &t2), &t3), input) in drafts
                        .iter_mut()
                        .zip(&d2_tokens)
                        .zip(&d3_tokens)
                        .zip(&seconds)
                    {
                        request.push(Prediction { request_id: input.0, token_id: t2 });
                        request.push(Prediction { request_id: input.0, token_id: t3 });
                    }
                    output.verify_graph_b = mode as u8;
                    output.drafts = Some(drafts.into_iter().flatten().collect());
                } else {
                    let mut inputs = seconds;
                    let mut graph_b = GraphMode::Replayed as u8;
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
        if result.is_err() {
            self.drain();
        }
        result
    }
    /// Run Draft 2 (offset 0) and Draft 3 (offset 1) back-to-back on the device stream (and in
    /// one CUDA graph once warmed up) with a single final synchronization.
    #[allow(clippy::type_complexity)]
    fn second_drafts_chain(
        &mut self,
        requests: &mut Requests,
        group_mode: crate::serving_batch::CollectiveMode,
        seconds: &[SecondDraft],
    ) -> Result<(Vec<u32>, Vec<bool>, Vec<u32>, Vec<bool>, GraphMode)> {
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
            let plan1 = requests.plan_drafts(&chunks, group_mode, 0)?;
            let plan2 = requests.plan_drafts(&chunks, group_mode, 1)?;
            host_mark(27, &mut since);
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                self.mtp_chain_inner(&plan1, &plan2, seconds)
            }))
            .unwrap_or_else(|_| Err(error("native chained MTP step panicked")))
        };
        if result.is_err() {
            self.drain();
        }
        result
    }
    #[allow(clippy::type_complexity)]
    unsafe fn mtp_chain_inner<D: ArenaDevice>(
        &mut self,
        plan1: &PackedBatch<'_, D>,
        plan2: &PackedBatch<'_, D>,
        seconds: &[SecondDraft],
    ) -> Result<(Vec<u32>, Vec<bool>, Vec<u32>, Vec<bool>, GraphMode)> {
        let mut since = std::time::Instant::now();
        let rank = usize::from(self.rank);
        let local1 = plan1.rank_rows()[rank].clone();
        let local2 = plan2.rank_rows()[rank].clone();
        let sequences1: Vec<_> = plan1
            .sequences()
            .iter()
            .filter(|s| usize::from(s.rank) == rank)
            .collect();
        let sequences2: Vec<_> = plan2
            .sequences()
            .iter()
            .filter(|s| usize::from(s.rank) == rank)
            .collect();
        if sequences1.len() != seconds.len()
            || local1.len() != seconds.len()
            || sequences2.len() != seconds.len()
            || local2.len() != seconds.len()
        {
            return Err(error("chained MTP plans differ from the draft requests"));
        }
        let n = local1.len();
        let mut ids = vec![0u32; n];
        let mut hidden = vec![0u32; n];
        let mut order = Vec::with_capacity(n);
        for &(request_id, token, row) in seconds {
            let s1 = sequences1
                .iter()
                .find(|s| s.request_id == request_id && s.rows.len() == 1)
                .ok_or_else(|| error("second-draft request is not in chained plan 1"))?;
            let s2 = sequences2
                .iter()
                .find(|s| s.request_id == request_id && s.rows.len() == 1)
                .ok_or_else(|| error("second-draft request is not in chained plan 2"))?;
            let at1 = s1.rows.start - local1.start;
            let at2 = s2.rows.start - local2.start;
            if at1 != at2 {
                return Err(error("chained MTP plan row order diverged"));
            }
            ids[at1] = token;
            hidden[at1] = row;
            order.push(at1);
        }
        let every_row = {
            let mut sorted = order.clone();
            sorted.sort_unstable();
            sorted.iter().enumerate().all(|(index, &row)| index == row)
        };
        if !every_row {
            return Err(error("chained MTP plans do not cover 0..n contiguously"));
        }
        let stream = self.owner.lock().map_err(error)?;
        let extend = plan1.mode() == crate::serving_batch::CollectiveMode::Extend;
        let long_kpool1 = plan1.rows()[local1.clone()]
            .iter()
            .any(|r| r.causal_len > crate::flash_contract::INDEX_TOPK as u32);
        let long_kpool2 = plan2.rows()[local2.clone()]
            .iter()
            .any(|r| r.causal_len > crate::flash_contract::INDEX_TOPK as u32);
        let graph_key = (
            true,
            n | (usize::from(long_kpool1) << 24)
                | (usize::from(long_kpool2) << 25)
                | (1usize << 26),
        );
        let graph_shape = self.options.verify_graph
            && !extend
            && sequences1.iter().all(|s| s.phase == RequestPhase::Draft && s.rows.len() == 1)
            && sequences2.iter().all(|s| s.phase == RequestPhase::Draft && s.rows.len() == 1)
            && plan1.rows()[local1.clone()].iter().all(|r| r.causal_len <= GRAPH_CONTEXT)
            && plan2.rows()[local2.clone()].iter().all(|r| r.causal_len <= GRAPH_CONTEXT);
        let graph_mode = if graph_shape { self.graphs.mode(graph_key) } else { GraphMode::Eager };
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
        let phase_b = self.phase_b.as_ref();
        let (main, dsa) = match graph_mode {
            GraphMode::Eager => {
                if let Some(events) = phase_b {
                    events[0].record(&stream).map_err(error)?;
                }
                unsafe {
                    submit_mtp_chain(
                        step_owners, &stream, plan1, &local1, plan2, &local2, &ids, &hidden,
                        extend, rank, &mut since,
                    )?
                }
            }
            GraphMode::Captured => {
                let api = step_owners.nn.verify_graph().ok_or_else(|| error("no verify graph library"))?;
                let pool = self.graphs.pool();
                step_owners.main.settle_staged();
                step_owners.dsa.settle_staged();
                let (stream_ref, local1_ref, local2_ref, ids_ref, hidden_ref, since_ref) =
                    (&*stream, &local1, &local2, ids.as_slice(), hidden.as_slice(), &mut since);
                let (graph, (mut main, mut dsa), mut layout) =
                    api.capture(i32::from(self.rank), stream_ref, pool, move || unsafe {
                        submit_mtp_chain(
                            step_owners, stream_ref, plan1, local1_ref, plan2, local2_ref,
                            ids_ref, hidden_ref, extend, rank, since_ref,
                        )
                    })?;
                layout.sort_unstable_by_key(|r| (r.dst, r.stage, r.bytes));
                eprintln!(
                    "GLM53F_R10B_VERIFY_GRAPH rank={} captured=1 phase=mtp_chain rows={} nodes={} h2d={} bytes={}",
                    self.rank,
                    n,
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
                self.graphs.store(graph_key, Captured { graph, layout, end: self.nn.host_state() });
                (main, dsa)
            }
            GraphMode::Replayed => {
                let captured = self.graphs.captured(graph_key).ok_or_else(|| error("no captured graph"))?;
                let end_state = captured.end;
                let Owners { nn, main: main_runtime, dsa: dsa_runtime, .. } = step_owners;
                main_runtime.settle_staged();
                dsa_runtime.settle_staged();
                let mtp_dsa_slot = crate::flash_contract::FULL_LAYERS.len() as u16;
                let (stream_ref, ids_ref, hidden_ref) = (&*stream, ids.as_slice(), hidden.as_slice());
                let (staged, mut layout) = glm53f_kernels::host::stage_only(move || -> Result<_> {
                    nn.restage_mtp_chain(stream_ref, ids_ref, hidden_ref, end_state)?;
                    let mut main1 = unsafe { main_runtime.begin_last_staged(stream_ref, plan1, 0)? };
                    let mut dsa1 = unsafe { dsa_runtime.begin_last_staged(stream_ref, plan1, 0)? };
                    main1.mark_replayed()?;
                    dsa1.mark_replayed()?;
                    main1.settle_layer(mtp_dsa_slot)?;
                    dsa1.settle_layer(mtp_dsa_slot)?;
                    main1.finish_chained()?;
                    dsa1.finish_chained()?;
                    let main2 = unsafe { main_runtime.begin_last_staged(stream_ref, plan2, 1)? };
                    let dsa2 = unsafe { dsa_runtime.begin_last_staged(stream_ref, plan2, 1)? };
                    Ok((main2, dsa2))
                })
                .map_err(error)?;
                let (mut main, mut dsa) = staged?;
                layout.sort_unstable_by_key(|r| (r.dst, r.stage, r.bytes));
                if layout != captured.layout {
                    return Err(error("a replayed chained MTP step staged another H2D layout than its capture"));
                }
                host_mark(31, &mut since);
                if let Some(events) = phase_b {
                    events[0].record(&stream).map_err(error)?;
                }
                captured.graph.launch()?;
                host_mark(32, &mut since);
                main.mark_replayed()?;
                dsa.mark_replayed()?;
                main.settle_layer(mtp_dsa_slot)?;
                dsa.settle_layer(mtp_dsa_slot)?;
                (main, dsa)
            }
        };
        let (greedy, stage) = self
            .draft_greedy
            .as_ref()
            .ok_or_else(|| error("chained drafts need the MTP layer"))?;
        if let Some(events) = phase_b {
            events[1].record(&stream).map_err(error)?;
        }
        if let Err(e) = sync_kernel_writes(&stream, "capacity chained MTP steps and greedy keys") {
            eprintln!("capacity-forward: unknown chained MTP completion ({e}); abort with all owners live");
            std::process::abort();
        }
        main.finish_drained()?;
        dsa.finish_drained()?;
        host_mark(33, &mut since);
        if let (Some(events), Some(end)) = (phase_b, self.previous_end) {
            let span = events[1].elapsed_ms(&events[0]).map_err(error)?;
            let gap = events[0].elapsed_ms(&self.timing[end]).map_err(error)?;
            self.phase_b_ms = Some((span, gap));
        }
        self.nn.check_completed()?;
        let read_at = |offset: usize| {
            order
                .iter()
                .map(|&index| match greedy.read_after_sync(stage, offset + index).map_err(error)? {
                    Reduced::Token(id) => Ok((id, true)),
                    Reduced::NonFinite(id) => Ok((id, false)),
                })
                .collect::<Result<(Vec<u32>, Vec<bool>)>>()
        };
        let (d2_tokens, d2_finite) = read_at(0)?;
        let (d3_tokens, d3_finite) = read_at(n)?;
        host_mark(28, &mut since);
        Ok((d2_tokens, d2_finite, d3_tokens, d3_finite, graph_mode))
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
        // (or none) replays the graph of its exact row count (and short vs long kpool mode).
        let long_kpool = plan.rows()[local.clone()]
            .iter()
            .any(|r| r.causal_len > crate::flash_contract::INDEX_TOPK as u32);
        let graph_key = (true, local.len() | (usize::from(long_kpool) << 24));
        let graph_shape = self.options.verify_graph
            && !extend
            && every_row
            && sequences.iter().all(|s| s.phase == RequestPhase::Draft && s.rows.len() == 1)
            && plan.rows()[local.clone()].iter().all(|r| r.causal_len <= GRAPH_CONTEXT);
        let graph_mode = if graph_shape { self.graphs.mode(graph_key) } else { GraphMode::Eager };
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
                    "GLM53F_R10B_VERIFY_GRAPH rank={} captured=1 phase=mtp_only rows={} nodes={} h2d={} bytes={}",
                    self.rank,
                    local.len(),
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
                self.graphs.store(graph_key, Captured { graph, layout, end: self.nn.host_state() });
                (main, dsa)
            }
            GraphMode::Replayed => {
                let captured = self.graphs.captured(graph_key).ok_or_else(|| error("no captured graph"))?;
                let end_state = captured.end;
                let Owners { nn, main: main_runtime, dsa: dsa_runtime, .. } = step_owners;
                main_runtime.settle_staged();
                dsa_runtime.settle_staged();
                let (stream_ref, input_ref) = (&*stream, &input);
                let (staged, mut layout) = glm53f_kernels::host::stage_only(move || -> Result<_> {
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
                let mtp_dsa_slot = crate::flash_contract::FULL_LAYERS.len() as u16;
                main.settle_layer(mtp_dsa_slot)?;
                dsa.settle_layer(mtp_dsa_slot)?;
                (main, dsa)
            }
        };
        let (greedy, stage) = self
            .draft_greedy
            .as_ref()
            .ok_or_else(|| error("second drafts need the MTP layer"))?;
        if let Some(events) = phase_b {
            events[1].record(&stream).map_err(error)?;
        }
        if let Err(e) = sync_kernel_writes(&stream, "capacity MTP-only step and its greedy keys") {
            eprintln!("capacity-forward: unknown MTP-only completion ({e}); abort with all owners live");
            std::process::abort();
        }
        main.finish_drained()?;
        dsa.finish_drained()?;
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
        late_masks: Option<&mut dyn FnMut(&mut Vec<(u32, super::capacity_sampler::StepSampling)>) -> Result<()>>,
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
        let step_vision = std::mem::take(&mut self.step_vision);
        let mut vision_pieces = Vec::new();
        if !step_vision.is_empty() {
            for s in &sequences {
                if let Some((_, imgs)) = step_vision.iter().find(|(id, _)| *id == s.request_id) {
                    crate::serve_vision::collect_embed_pieces(
                        s.rows.start - local.start,
                        s.prefix_len,
                        s.rows.len(),
                        imgs,
                        &mut vision_pieces,
                    );
                }
            }
        }
        let input = StepInputs {
            epoch,
            rank,
            tokens: &tokens,
            extend: plan.mode() == crate::serving_batch::CollectiveMode::Extend,
            layer_end,
            verify_step,
            mtp_ids: &mtp_ids,
            mtp_dest: &mtp_dest,
            last: &head_rows,
            output_requests,
            vision_pieces: &vision_pieces,
        };
        // Verify graph: a decode step whose local rows are all verify rows of the bonus row and
        // every draft (or none), every row an output row, every context within the fixed 32K
        // kernel bounds, replays the graph of its exact row count. Sampled steps share the
        // identical trunk + lm_head + MTP graph and run device sampling on `scratch.logits` on
        // the same stream right after the graph replay before the single step synchronization.
        // The key also carries the rows of one request (above bit 16): 32 requests of four
        // rows and 16 requests of eight are different shapes of 128 rows (adaptive depth).
        let verify_span = sequences.first().map_or(0, |s| s.rows.len());
        let long_kpool = plan.rows()[local.clone()]
            .iter()
            .any(|r| r.causal_len > crate::flash_contract::INDEX_TOPK as u32);
        let graph_key = (false, local.len() | (verify_span << 16) | (usize::from(long_kpool) << 24));
        let mut step_sampling = std::mem::take(&mut self.step_sampling);
        let graph_shape = self.options.verify_graph
            && vision_pieces.is_empty()
            && plan.mode() == crate::serving_batch::CollectiveMode::Decode
            && (sequences.is_empty() || (2..=1 + usize::from(self.options.mtp_drafts)).contains(&verify_span))
            && sequences.iter().all(|s| s.phase == RequestPhase::Verify && s.rows.len() == verify_span)
            && every_row
            && plan.rows()[local.clone()].iter().all(|r| r.causal_len <= GRAPH_CONTEXT);
        let graph_mode = if graph_shape { self.graphs.mode(graph_key) } else { GraphMode::Eager };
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
        let (main, dsa, mut logits, kda_lazy_verify) = match graph_mode {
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
                let (graph, (mut main, mut dsa, logits, kda_lazy), mut layout) =
                    api.capture(i32::from(self.rank), stream_ref, pool, move || unsafe {
                        submit(step_owners, stream_ref, plan, local_ref, input_ref, since_ref)
                    })?;
                layout.sort_unstable_by_key(|r| (r.dst, r.stage, r.bytes));
                eprintln!(
                    "GLM53F_R10B_VERIFY_GRAPH rank={} captured=1 rows={} nodes={} h2d={} bytes={}",
                    self.rank,
                    local.len(),
                    graph.nodes(),
                    layout.len(),
                    layout.iter().map(|r| r.bytes).sum::<usize>()
                );
                self.timing[start].record(&stream).map_err(error)?;
                graph.launch()?;
                main.mark_replayed()?;
                dsa.mark_replayed()?;
                self.graphs.store(graph_key, Captured { graph, layout, end: self.nn.host_state() });
                (main, dsa, logits, kda_lazy)
            }
            GraphMode::Replayed => {
                let captured = self.graphs.captured(graph_key).ok_or_else(|| error("no captured graph"))?;
                let end_state = captured.end;
                let Owners { nn, main: main_runtime, dsa: dsa_runtime, .. } = step_owners;
                main_runtime.settle_staged();
                dsa_runtime.settle_staged();
                let (stream_ref, input_ref) = (&*stream, &input);
                let (staged, mut layout) = glm53f_kernels::host::stage_only(move || -> Result<_> {
                    let (logits, _) = nn.restage_verify(
                        stream_ref,
                        input_ref.epoch,
                        input_ref.tokens,
                        input_ref.mtp_ids,
                        input_ref.mtp_dest,
                        input_ref.last,
                        end_state,
                    )?;
                    let (_, kda_lazy) = stage_kda_for_step(nn, stream_ref, plan, input_ref.rank, input_ref.verify_step, &[])?;
                    let main = unsafe { main_runtime.begin(stream_ref, plan)? };
                    let dsa = unsafe { dsa_runtime.begin(stream_ref, plan)? };
                    Ok((main, dsa, logits, kda_lazy))
                })
                .map_err(error)?;
                let (mut main, mut dsa, logits, kda_lazy) = staged?;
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
                let dsa_count = if self.options.mtp {
                    crate::flash_contract::TOTAL_DSA_LAYERS as u16
                } else {
                    crate::flash_contract::FULL_LAYERS.len() as u16
                };
                for dsa_slot in 0..dsa_count {
                    main.settle_layer(dsa_slot)?;
                    dsa.settle_layer(dsa_slot)?;
                }
                (main, dsa, logits, kda_lazy)
            }
        };
        if self.draft_greedy.is_none() {
            logits = target_head(&mut self.nn, &mut self.greedy, &self.stage, &stream, &head_rows, false)?;
        }
        if let Some(late) = late_masks {
            // Kick the already-enqueued trunk/graph launch so the GPU runs while the host
            // waits for late constrained-decoding bitmasks before enqueuing device sampling.
            let _ = stream.query_complete();
            if let Err(e) = late(&mut step_sampling) {
                let _ = sync_kernel_writes(&stream, "capacity late grammar mask abort");
                return Err(e);
            }
        }
        // Device sampling of the step's sampling requests, pipelined on the same stream after
        // the heads and greedy reductions before the single step synchronization.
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
        if let Err(e) = sync_kernel_writes(&stream, "capacity all model outputs and greedy snapshots") {
            eprintln!("capacity-forward: unknown output completion ({e}); abort with all owners live");
            std::process::abort();
        }
        main.finish_drained()?;
        dsa.finish_drained()?;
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
        if verify_step {
            let prefix_enabled = self.nn.kda_pool_mut().prefix_cache_enabled();
            let all_rows = plan.rows();
            if kda_lazy_verify {
                let mut repairs = Vec::new();
                self.nn.kda_pool_mut().begin_step();
                let commit_res: Result<()> = (|| {
                    for s in &sequences {
                        if s.phase != RequestPhase::Verify {
                            continue;
                        }
                        let accepted_toks = committed
                            .get(&s.request_id)
                            .copied()
                            .unwrap_or(s.rows.len() as u32) as usize;
                        let mut boundaries: Vec<(usize, u32, bool)> = Vec::new();
                        if prefix_enabled {
                            for (tok_idx, g_idx) in s.rows.clone().take(accepted_toks).enumerate() {
                                let row = &all_rows[g_idx];
                                let next_pos = row.position + 1;
                                if next_pos % 128 == 0 {
                                    let block_id = row.local_token_location / 128;
                                    boundaries.push((tok_idx, block_id, is_coarse_kda_anchor(next_pos)));
                                }
                            }
                        }
                        let (_, repair) = self.nn.kda_pool_mut().commit_mtp_verify_lazy(
                            u64::from(s.request_id),
                            accepted_toks,
                            &boundaries,
                        )?;
                        if let Some(r) = repair {
                            repairs.push(r);
                        }
                    }
                    Ok(())
                })();
                if commit_res.is_ok() && !repairs.is_empty() {
                    // 1-launch exact FP32 replay across all 34 KDA layers on `stream`
                    // (drained by `forward_drafts`'s `self.drain()` before the next step).
                    let replay_res = self.nn.replay_kda_lazy_verify(&stream, &repairs);
                    self.nn.kda_pool_mut().end_step();
                    replay_res?;
                } else {
                    self.nn.kda_pool_mut().end_step();
                    commit_res?;
                }
            } else {
                for s in &sequences {
                    if s.phase != RequestPhase::Verify {
                        continue;
                    }
                    let accepted_toks = committed
                        .get(&s.request_id)
                        .copied()
                        .unwrap_or(s.rows.len() as u32) as usize;
                    let mut boundaries: Vec<(usize, u32, bool)> = Vec::new();
                    if prefix_enabled {
                        for (tok_idx, g_idx) in s.rows.clone().take(accepted_toks).enumerate() {
                            let row = &all_rows[g_idx];
                            let next_pos = row.position + 1;
                            if next_pos % 128 == 0 {
                                let block_id = row.local_token_location / 128;
                                boundaries.push((tok_idx, block_id, next_pos % 4096 == 0));
                            }
                        }
                    }
                    self.nn.kda_pool_mut().commit_mtp_verify_with_snapshots(
                        u64::from(s.request_id),
                        accepted_toks,
                        &boundaries,
                    )?;
                }
            }
        }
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
    /// Enable 128-token boundary KDA state snapshots for hybrid prefix caching.
    pub fn enable_kda_prefix_cache(&mut self) {
        let total = self.nn.kda_pool_mut().total_slots();
        let max_prefix = total.saturating_sub(96).max(32);
        self.nn.kda_pool_mut().enable_prefix_cache(max_prefix);
    }
    pub fn kda_has_snapshot(&mut self, block_id: u32) -> bool {
        self.nn.kda_pool_mut().snapshot_for_block(block_id).is_some()
    }
    pub fn kda_set_request_junction(&mut self, req_id: u32, token_pos: u32) {
        self.nn.kda_pool_mut().set_request_junction(u64::from(req_id), token_pos);
    }
    pub fn kda_set_request_prompt_boundaries(&mut self, req_id: u32, primary_pos: u32, prev_pos: u32) {
        self.nn
            .kda_pool_mut()
            .set_request_prompt_boundaries(u64::from(req_id), primary_pos, prev_pos);
    }
    pub fn kda_pin_prompt_block(&mut self, req_id: u32, block_id: u32) {
        self.nn.kda_pool_mut().pin_prompt_block(u64::from(req_id), block_id);
    }
    pub fn kda_clear_prefix_snapshots(&mut self) {
        self.nn.kda_pool_mut().clear_prefix_snapshots();
    }
    pub fn kda_invalidate_blocks(&mut self, blocks: &[u32]) {
        self.nn.kda_pool_mut().invalidate_blocks(blocks);
    }
    pub fn kda_transfer_snapshot(&mut self, from_block: u32, to_block: u32) -> bool {
        self.nn.kda_pool_mut().transfer_prefix_snapshot(from_block, to_block)
    }
    pub fn kda_download_snapshot(&mut self, block_id: u32) -> Result<Option<Vec<u8>>> {
        self.check()?;
        let stream = self.owner.lock().map_err(|_| error("poisoned owner stream"))?;
        self.nn.download_kda_snapshot(&stream, block_id)
    }
    pub(crate) fn kda_enqueue_download_snapshot(
        &mut self,
        block_id: u32,
        prefix_len: usize,
        hash: String,
        disk_policy: Option<KdaDiskPolicy>,
        anchor: bool,
        completed: &mut Vec<CompletedKdaDownload>,
    ) -> Result<bool> {
        self.check()?;
        let stream = self.owner.lock().map_err(|_| error("poisoned owner stream"))?;
        self.nn
            .enqueue_kda_download_snapshot(&stream, block_id, prefix_len, hash, disk_policy, anchor, self.rank, completed)
    }
    pub(crate) fn kda_poll_downloads(&mut self, completed: &mut Vec<CompletedKdaDownload>) -> Result<()> {
        self.check()?;
        let stream = self.owner.lock().map_err(|_| error("poisoned owner stream"))?;
        self.nn.poll_kda_downloads(&stream, completed)
    }
    pub(crate) fn kda_drain_downloads(
        &mut self,
        which: CopyDrain<'_>,
        completed: &mut Vec<CompletedKdaDownload>,
    ) -> Result<()> {
        self.check()?;
        let stream = self.owner.lock().map_err(|_| error("poisoned owner stream"))?;
        self.nn.drain_kda_downloads(&stream, which, completed)
    }
    pub(crate) fn kda_drain_disk_writes(&self) {
        self.nn.drain_kda_disk_writes();
    }
    pub(crate) fn kda_recycle_download_buffer(&self, buf: Vec<u8>) {
        self.nn.recycle_kda_download_buffer(buf);
    }
    pub fn kda_upload_snapshot(&mut self, block_id: u32, bytes: &[u8]) -> Result<bool> {
        self.check()?;
        let stream = self.owner.lock().map_err(|_| error("poisoned owner stream"))?;
        self.nn.upload_kda_snapshot(&stream, block_id, bytes)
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
            if let Some(&last_block) = borrowed.last() {
                if let Some(snap) = self.nn.kda_pool_mut().snapshot_for_block(last_block) {
                    self.nn.kda_pool_mut().touch_prefix_snapshot(last_block);
                    self.nn.kda_pool_mut().bind_admitted_prefix(u64::from(request_id), snap);
                }
            }
        }
        Ok(rank)
    }
    pub fn retire(&mut self, requests: &mut Requests, request_id: u32, seq: u64) -> Result<()> {
        self.check()?;
        self.nn.kda_pool_mut().release(u64::from(request_id));
        self.dsa.release_request(request_id);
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
                resident_tokens: crate::serve_launch::MAX_RESIDENT_TOKENS + 128,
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
        Options {
            resident_tokens: crate::serve_launch::PREFIX_CACHE_RESIDENT_TOKENS,
            ..base
        }
        .validate()
        .unwrap();
    }

    #[test]
    fn coarse_kda_anchors_match_retirement_mirror_stride() {
        assert!(is_coarse_kda_anchor(4096));
        assert!(!is_coarse_kda_anchor(8192));
        assert!(!is_coarse_kda_anchor(12288));
        assert!(is_coarse_kda_anchor(16384));
        assert!(!is_coarse_kda_anchor(20480));
        assert!(is_coarse_kda_anchor(32768));
        assert!(is_coarse_kda_anchor(49152));
        assert!(!is_coarse_kda_anchor(0));
        assert!(!is_coarse_kda_anchor(128));
    }
}
