//! Complete native 78-layer capacity composition over actual rank-local plans, with the
//! optional MTP layer 78 (speculative drafts) after the trunk's LM head in every step.
//! This bring-up profile is independent from the frozen short-request entry.
pub use super::capacity_nn::{Bundle, Bundles};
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
use hy4f_kernels::hy4f::r5_greedy::{Reduced, RowsWorkspace as GreedyRows};
use hy4f_kernels::host::{DeviceBuf, Event, H2dRecord, Stream, current_device_index, device_memory_info, h2d_async};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("capacity-forward: {value}"))
}
/// The DFly2 drafter's attention side and host bookkeeping.
#[path = "capacity_dfly.rs"]
pub(crate) mod dfly;
/// Verify graph: the context bound within which every kernel bound of a verify step is fixed
/// (`serving_batch::decode_context`).
const GRAPH_CONTEXT: u32 = 32_768;
/// Mega MoE + DFly2 dual CUDA graph supports the full 1M context window via power-of-two
/// IndexPool score buckets (`512..262_144`) and matching power-of-two MLA context bounds.
const MEGA_GRAPH_MAX_CONTEXT: u32 = crate::serving_mla::MAX_POOL_TOKENS;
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
    /// Batch-invariant logits (the rank configuration's `service.batch_invariant`; hy4f-serve
    /// `[scheduler] batch_invariant`): every sparse MLA decode launch keeps
    /// each sequence's KV on one CTA (`packed::launch_sm_count`). Off: the derivation
    /// baseline's launch arguments.
    pub batch_invariant: bool,
    /// The attention output gate's projection reuses q_a's quantization of the same normed rows
    /// (the rank configuration's `service.share_qkv_gate_quant`; hy4f-serve `[scheduler]
    /// share_qkv_gate_quant`; absent: `HY4F_DEBUG_SHARE_QKV_GATE_QUANT=1`). The same bits, one
    /// quantization fewer per layer. On in the served defaults; off when the key is absent.
    pub share_qkv_gate_quant: bool,
    /// Every row of a sparse MLA decode in one launch, oversubscribed launches on the static tile
    /// scheduler of the patched libfmha.so (`packed::Decoder::set_static_sparse`; the rank
    /// configuration's `service.static_sparse_decode`; hy4f-serve `[scheduler] static_sparse_decode`;
    /// absent: `HY4F_DEBUG_STATIC_SPARSE_DECODE=1`). On in the served defaults. Off (the key absent):
    /// at most one row per SM per launch.
    pub static_sparse_decode: bool,
    /// DFly2 speculative decoding: the five draft layers (`capacity_dfly_weights`) propose
    /// `mtp_drafts` (K, 1 to `DFLY_DRAFTS`) drafts per request after every step, which the next
    /// step verifies. Exclusive with `mtp`.
    pub dfly: bool,
    /// Device bytes the rank's vision path takes after the runtime opens (P6,
    /// `serve_vision::VisionBudget::total` when `[scheduler] vision` is on, else 0): part of the
    /// startup bound below, so a rank that cannot hold the KV pool and the vision tower refuses
    /// to start.
    pub vision_reserve_bytes: u64,
    /// The most rows all ranks put into one step (hy4f-serve `[scheduler] step_rows`,
    /// `serve_scheduler::RankScheduler::set_step_rows`): `serve_scheduler::MACHINE_STEP_ROWS` by
    /// default. Above it the startup bound holds the prefill layer's overflow block for the worst
    /// routing (`serve_scheduler::overflow_reserve_bytes`), so that allocation fits any round.
    pub step_rows: u32,
    /// Pooled prefill (context parallel across the ranks, `cp_plan`; the rank configuration's
    /// `pooled_prefill`, absent: off). On: every layer's main and indexer caches hold a scratch
    /// region of [`crate::cp_plan::CP_SCRATCH_TOKENS`] slots after the arena's, for the foreign
    /// rows a pooled step brings. Off: the allocations and every step exactly as without it.
    pub pooled_prefill: bool,
}
impl Options {
    /// Slots of the scratch region after the arena's in every KV allocation (0 with pooling off).
    pub(crate) fn scratch_tokens(self) -> u32 {
        if self.pooled_prefill { crate::cp_plan::CP_SCRATCH_TOKENS as u32 } else { 0 }
    }
    /// Slots of every KV allocation: the arena's and the scratch region's.
    pub(crate) fn cache_tokens(self) -> u32 {
        self.resident_tokens + self.scratch_tokens()
    }
    pub(crate) fn step_requests(self) -> usize {
        (self.active_per_rank as usize).min(serving_dsa::MAX_DSA_SEQUENCES_PER_STEP)
    }
    /// Greedy rows per step: one per output request, 1 + drafts for a verify request (MTP or DFly2).
    pub(crate) fn output_rows(self) -> usize {
        self.step_requests() * (1 + if self.mtp || self.dfly { usize::from(self.mtp_drafts) } else { 0 })
    }

    pub fn validate(self) -> Result<()> {
        // Refused by name, the code kept for the later speculative decoding: the MTP layer, libmtp and
        // its head path are GLM-5.3's (a vocabulary of 154880); Hy4f has no MTP layer and its
        // speculative decoding is DFly2, which P5 builds.
        if self.mtp {
            return Err(error(
                "Hy4f has no MTP layer: libmtp and the MTP head path are GLM-5.3's (vocabulary 154880); \
                 Hy4f's speculative decoding is DFly2, which P5 builds",
            ));
        }
        if self.dfly {
            use super::capacity_dfly_weights::DFLY_DRAFTS;
            // The MTP refusal above already holds; DFly2 never sets `mtp`.
            if !(1..=DFLY_DRAFTS).contains(&usize::from(self.mtp_drafts)) || self.chunk_rows <= 64 || self.verify_graph {
                return Err(error(format!(
                    "DFly2 takes mtp_drafts from 1 to {DFLY_DRAFTS}, more than 64 rows per step and no verify graph"
                )));
            }
        }
        if self.verify_graph && (!self.mtp || self.mtp_drafts < 2 || cfg!(feature = "digest")) {
            return Err(error("verify graphs need MTP with two or more drafts and a build without digests"));
        }
        if self.verify_shared_overlap && cfg!(feature = "digest") {
            return Err(error("the verify shared overlap needs a build without digests"));
        }
        if self.rank >= 8
            || self.resident_tokens == 0
            || !self.resident_tokens.is_multiple_of(128)
            || self.resident_tokens > crate::serving_mla::MAX_POOL_TOKENS
            || self.cache_tokens() > crate::serving_mla::MAX_POOL_TOKENS
            || !(1..=crate::serving_batch::MAX_STEP_ROWS).contains(&self.chunk_rows)
            || !(1..=MAX_ACTIVE_PER_RANK).contains(&self.active_per_rank)
            || self.active_per_rank as usize > self.chunk_rows
            || self.score_bytes > 512 << 20
            || self.score_bytes < (u64::from(self.resident_tokens.min(1_048_576)) + 128) * 16
            || (self.mtp && self.chunk_rows <= 64)
            || !(1..=crate::serving_batch::MAX_MTP_DRAFTS).contains(&usize::from(self.mtp_drafts))
            || (!self.mtp && !self.dfly && self.mtp_drafts != 1)
            || !(crate::serve_scheduler::EP_RANKS..=crate::serve_scheduler::MAX_MACHINE_STEP_ROWS)
                .contains(&(self.step_rows as usize))
        {
            return Err(error(
                "rank, initial NN rows, resident extent or physical four-row score budget refused",
            ));
        }
        Ok(())
    }
}
/// Conservative own-allocation bound of the KV pool and the owners that open after the weights
/// (`Runtime::open` refuses to start when the free device memory is below it): the main cache
/// (`main_bytes`), 21 index caches (22 with the MTP layer) plus gathered keys, fixed DSA scratch
/// <64 MiB, one full RoPE with its mRoPE step table and stage, SDK scratch, the vision path (P6,
/// `Options::vision_reserve_bytes`; loaded after this runtime opened), the allocations after
/// startup ([`lazy_bytes`]: the torch cache's reserve and the plain allocations of the first
/// sampled and penalized requests), DFly2's draft workspace with DFly2 on
/// (`capacity_dfly_weights::DFLY_WORKSPACE_RESERVE`; the draft step allocates it after the check),
/// the prefill layer's overflow block for a launch of more machine step rows than its workspace
/// takes (`serve_scheduler::overflow_reserve_bytes`, allocated per round, so it must stay free),
/// and 1 GiB headroom. The MTP layer's weights and experts, and DFly2's weights, are already
/// allocated when it is taken.
pub(crate) fn cache_upper_bound(options: &Options, main_bytes: u64) -> u64 {
    main_bytes
        + u64::from(options.cache_tokens()) * 33 * 12
        + options.score_bytes
        + (64 << 20)
        + (crate::serving_rope::DEVICE_BYTES + crate::serving_rope::PINNED_BYTES) as u64
        + (384 << 20)
        + options.vision_reserve_bytes
        + lazy_bytes(options.batch_invariant)
        + if options.dfly { super::capacity_dfly_weights::DFLY_WORKSPACE_RESERVE } else { 0 }
        + crate::serve_scheduler::overflow_reserve_bytes(options.step_rows as usize)
        + (1 << 30)
}

/// DeepEP's tensors of one round per received row of a prefill chunk (DeepEP's dispatch,
/// `csrc/elastic/buffer.hpp`): recv_x 6,144 B (FP8), recv_sf 48 B (12 int32 scale packs),
/// recv_topk_idx 64 B, recv_topk_weights 32 B and the source metadata 40 B, 6,328 B.
const RECEIVE_BYTES_PER_ROW: u64 = 6_144 + 48 + 64 + 32 + 40;
/// One 4,096-row chunk's receive tensors and the combine output that lives beside them until the
/// round retires (6,144 BF16 values per row): 4,096 x 6,328 + 4,096 x 6,144 x 2 = 76,251,136 B.
pub(crate) const CHUNK_RECEIVE_BYTES: u64 = 4_096 * RECEIVE_BYTES_PER_ROW + 4_096 * 6_144 * 2;
/// The libtorch caching allocator's segment size for large requests (c10 `kRoundLarge`).
const TORCH_SEGMENT: u64 = 2 << 20;
/// The reserve's small-pool part: tensors of 1 MiB or less (c10 `kSmallSize`) come only from 2 MiB
/// small segments, which the large segment's slack cannot serve. A round's tensors of that size total
/// at most 3.4 MiB: at 16,384 received rows recv_topk_idx is 1 MiB, recv_sf 0.75, the source
/// metadata 0.625 and recv_topk_weights 0.5 (above that row count each in turn goes to the large pool;
/// at 32,768 rows recv_topk_weights alone is exactly 1 MiB), plus about 0.5 MiB of the sender's
/// (copied ids, token metadata, combine weights). They take two small segments; an asynchronous combine
/// keeps the previous round's small blocks until its event (DeepEP buffer.hpp's deferred frees), so
/// four: 8 MiB, taken as eight 1 MiB blocks.
pub(crate) const TORCH_SMALL_RESERVE: u64 = 8 << 20;
/// What the torch cache holds after startup for DeepEP's per-round tensors, the base of
/// [`TORCH_RESERVE_BI_ON`]: at full 4,096-row chunks on all eight ranks with the routing skewed to
/// one rank, 32,768 received rows x 6,328 B and 4,096 sent rows x 12,416 B live at once, 268 MiB of
/// allocator segments (192 + 48 + 20 large, and [`TORCH_SMALL_RESERVE`]). Every step is an extend.
pub(crate) const TORCH_RESERVE_BASE_BI_ON: u64 = (192 + 48 + 20 + 8) << 20;
/// The base of [`TORCH_RESERVE_BI_OFF`]: a serving rank's measured growth, 964 MiB (2 + 428 + 126 +
/// 408: one small segment, the first expanded-decode round's 408 MiB receive block and its 20 MiB
/// scale segment, the 126 MiB of [`UNATTRIBUTED_BI_OFF`], and a second 408 MiB receive block), less
/// those 126 MiB, which are outside the torch cache, with [`TORCH_SMALL_RESERVE`] for its one small
/// segment: 964 - 126 - 2 + 8 = 844 MiB.
pub(crate) const TORCH_RESERVE_BASE_BI_OFF: u64 = (964 - 126 - 2 + 8) << 20;
/// The torch cache's reserve with batch_invariant on: the base plus fragmentation slack, the larger
/// of a quarter of the base and one chunk's receive tensors ([`CHUNK_RECEIVE_BYTES`]), in whole
/// segments: max(268 MiB x 1.25 = 351,272,960 B, 268 MiB + 76,251,136 B = 357,269,504 B) =
/// 357,269,504 B, up to 2 MiB: 358,612,992 B (342 MiB).
pub(crate) const TORCH_RESERVE_BI_ON: u64 = reserve_with_slack(TORCH_RESERVE_BASE_BI_ON);
/// The same with batch_invariant off: max(844 MiB x 1.25 = 1,106,247,680 B, 844 MiB + 76,251,136 B =
/// 961,249,280 B) = 1,106,247,680 B, up to 2 MiB: 1,107,296,256 B (1,056 MiB).
pub(crate) const TORCH_RESERVE_BI_OFF: u64 = reserve_with_slack(TORCH_RESERVE_BASE_BI_OFF);
const _: () = assert!(TORCH_RESERVE_BI_ON == 342 << 20 && TORCH_RESERVE_BI_OFF == 1_056 << 20);
// The reserve's two parts: the small-pool part in 1 MiB blocks and one large segment (more than 1 MiB).
const _: () = assert!(
    TORCH_SMALL_RESERVE.is_multiple_of(1 << 20) && TORCH_RESERVE_BI_ON - TORCH_SMALL_RESERVE > 1 << 20
);
/// Plain device allocations after startup, outside the torch cache: the Sampler at a rank's first
/// non-greedy request (`capacity_sampler::Sampler::new`: four 32-row x 120,832 x 4 B planes and the
/// 32 MiB softmax workspace, 91 MiB, counted with its small buffers as 98 MiB) and its penalty state
/// at the first penalized request (three 32-slot x 120,832 x 4 B planes, 44.25 MiB, counted as
/// 46 MiB).
pub(crate) const SAMPLER_BYTES: u64 = (98 + 46) << 20;
/// With batch_invariant off, a rank's first step with rows adds 126 MiB outside the torch cache,
/// whatever its rows. What allocates it is not known yet; it is counted as measured.
pub(crate) const UNATTRIBUTED_BI_OFF: u64 = 126 << 20;

/// `base` plus the fragmentation slack, in whole torch segments.
const fn reserve_with_slack(base: u64) -> u64 {
    let quarter = base + base / 4;
    let chunk = base + CHUNK_RECEIVE_BYTES;
    (if quarter > chunk { quarter } else { chunk }).div_ceil(TORCH_SEGMENT) * TORCH_SEGMENT
}

/// The torch cache's reserve for a mode: (base, reserve with slack).
pub(crate) const fn torch_reserve(batch_invariant: bool) -> (u64, u64) {
    if batch_invariant {
        (TORCH_RESERVE_BASE_BI_ON, TORCH_RESERVE_BI_ON)
    } else {
        (TORCH_RESERVE_BASE_BI_OFF, TORCH_RESERVE_BI_OFF)
    }
}

/// What the startup bound counts for the allocations after startup: the torch cache's reserve and
/// the plain ones (the Sampler and its penalty state; with batch_invariant off, also
/// [`UNATTRIBUTED_BI_OFF`]): 342 + 144 = 486 MiB on, 1,056 + 144 + 126 = 1,326 MiB off.
pub(crate) const fn lazy_bytes(batch_invariant: bool) -> u64 {
    if batch_invariant {
        TORCH_RESERVE_BI_ON + SAMPLER_BYTES
    } else {
        TORCH_RESERVE_BI_OFF + SAMPLER_BYTES + UNATTRIBUTED_BI_OFF
    }
}
/// The bytes the torch cache's reserve holds, from the allocator's reserved bytes before and after it,
/// at most the reserve (the bound counts no more).
pub(crate) fn reserve_held(before: i64, after: i64, reserve: u64) -> u64 {
    u64::try_from(after.saturating_sub(before)).unwrap_or(0).min(reserve)
}

/// The outcome of `hy4f_bf16_reserve_cache`: the allocator's reserved bytes before and after, or a
/// startup error naming its status (a start never goes on without the reserve).
pub(crate) fn reserve_outcome(returned: std::result::Result<(i64, i64), i32>) -> Result<(i64, i64)> {
    returned.map_err(|status| {
        error(format!("the torch cache's reserve (hy4f_bf16_reserve_cache) returned {status}; the start is refused"))
    })
}

/// The startup bound's check of a start (`free`: device memory read after the torch reserve, plus
/// what the reserve holds): a start short of the bound is refused (NOT_RESIDENT).
pub(crate) fn resident(free: u64, cache_upper_bound: u64) -> Result<()> {
    if free < cache_upper_bound {
        return Err(error(format!("NOT_RESIDENT: free={free}, cache_upper_bound={cache_upper_bound}")));
    }
    Ok(())
}

/// The outcome of the startup bound's check ([`startup_fit`]).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum StartupFit {
    /// The start fits as it is.
    Resident,
    /// Pooled prefill on and some rank short of the bound with the exchange in place: every rank's
    /// shortfall, in rank order (0: that rank fits).
    FallBack([u64; crate::cp_plan::CP_RANKS]),
}

/// The startup bound's check, with pooled prefill's fallback. Off (`share` none): [`resident`].
/// On, the exchange's communicator came out of the room the pool's rounding leaves under the bound,
/// which the machine measured and the bound's formula does not hold, so a rank may fall short:
/// `share` hands every rank's shortfall to every rank (a collective, [`Exchange::share_shortfall`]),
/// and when any rank is short every rank falls back together, so no rank waits on an exchange the
/// others dropped. The caller then retires its exchange and the ranks agree on going on ([`agree_after_retire`]).
///
/// [`Exchange::share_shortfall`]: crate::cp_runtime::Exchange::share_shortfall
pub(crate) fn startup_fit(
    free: u64,
    cache_upper_bound: u64,
    share: Option<impl FnOnce(u64) -> Result<[u64; crate::cp_plan::CP_RANKS]>>,
) -> Result<StartupFit> {
    let Some(share) = share else {
        return resident(free, cache_upper_bound).map(|()| StartupFit::Resident);
    };
    let short = share(cache_upper_bound.saturating_sub(free))?;
    if short.iter().all(|&s| s == 0) {
        return Ok(StartupFit::Resident);
    }
    Ok(StartupFit::FallBack(short))
}

/// After a fallback ([`StartupFit::FallBack`]) has retired every rank's exchange: the check again with
/// `free_after` (read after the agreement's barrier, plus the reserve), and on success the line the start
/// logs (why, and by how many bytes each rank was short). The pool and the served length stay as the switch set them;
/// only the pooled steps are gone.
pub(crate) fn fell_back(
    rank: u8,
    free: u64,
    cache_upper_bound: u64,
    short: &[u64; crate::cp_plan::CP_RANKS],
    free_after: u64,
) -> Result<String> {
    resident(free_after, cache_upper_bound).map_err(|e| {
        error(format!("{e} (with pooled prefill fallen back: the exchange's room was short by {} B on some rank)", short.iter().max().unwrap_or(&0)))
    })?;
    let ranks: Vec<String> = short.iter().enumerate().filter(|(_, &s)| s > 0).map(|(r, _)| r.to_string()).collect();
    Ok(format!(
        "HY4F_POOLED_PREFILL_FALLBACK rank={rank} reason=startup_bound short_bytes={} short_max={} short_ranks={} free={free} cache_upper_bound={cache_upper_bound} free_without_exchange={free_after}",
        short[usize::from(rank)],
        short.iter().max().unwrap_or(&0),
        ranks.join(",")
    ))
}

/// The startup agreement's limit on each meeting ([`agree_after_retire`]): the first covers the slowest
/// rank's retire ([`crate::cp_runtime::RETIRE_TIMEOUT`]) and the reads around it.
pub(crate) const AGREE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// How a start that fell back ended its agreement ([`agree_after_retire`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Agreed {
    /// Every rank has room with the exchange retired: the start goes on without pooled steps.
    Continue,
    /// Some rank is still short, or some rank failed: every rank refuses the start.
    Refuse,
    /// This rank's retire or one of its meetings did not end in time: the start is refused.
    Timeout,
}

impl Agreed {
    fn label(self) -> &'static str {
        match self {
            Agreed::Continue => "continue",
            Agreed::Refuse => "refuse",
            Agreed::Timeout => "timeout",
        }
    }
}

/// The agreement's result on one rank ([`agree_after_retire`]).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Retired {
    pub outcome: Agreed,
    /// `HY4F_POOLED_PREFILL_RETIRE`: the outcome, its cause, free memory before the retire, after it
    /// (before the first meeting, the barrier) and after the barrier, what the retire gave back by then, and
    /// the largest shortfall over the ranks (`none` where the agreement ended before that reading).
    pub record: String,
    /// The fallback line (going on), or why the start is refused.
    pub message: String,
    /// This rank's own retire or meeting failed: it declares the group failed, so no rank waits on.
    pub declare_failed: bool,
}

/// After a fallback ([`StartupFit::FallBack`]): the ranks agree whether the start goes on. Each rank
/// has retired its exchange (`retired`: `Ok(true)` done, `Ok(false)` not within its bound), reads
/// free memory, meets the others (`meet`: one word to and from every rank on the host) so that no
/// rank reads again while a peer still holds the communicator's memory, reads free memory again, and
/// meets once more with its shortfall under the bound: the largest over the ranks decides for all,
/// so every rank goes on or every rank refuses. A meeting that times out refuses the start like a
/// shortfall.
pub(crate) fn agree_after_retire(
    rank: u8,
    cache_upper_bound: u64,
    short: &[u64; crate::cp_plan::CP_RANKS],
    free_before_retire: u64,
    retired: Result<bool>,
    mut read_free: impl FnMut() -> Result<u64>,
    mut meet: impl FnMut(u64) -> std::result::Result<[u64; crate::cp_plan::CP_RANKS], crate::cp_runtime::Missed>,
) -> Retired {
    use crate::cp_runtime::Missed;
    let (mut before_meeting, mut after_meeting, mut global) = (None, None, None);
    let missed = |m: Missed, at: &str| match m {
        Missed::TimedOut => (
            Agreed::Timeout,
            format!("{at}_timeout"),
            format!("pooled prefill fell back, and not every rank met ({at}) within {} s", AGREE_TIMEOUT.as_secs()),
            true,
        ),
        Missed::Failed(r) => (Agreed::Refuse, format!("rank{r}_failed"), format!("pooled prefill fell back, and rank {r} ended the agreement ({at})"), false),
        Missed::Error(e) => (Agreed::Refuse, "error".to_string(), format!("pooled prefill fell back: the agreement ({at}): {e}"), true),
    };
    let (outcome, cause, message, declare_failed) = 'agree: {
        match retired {
            Ok(true) => {}
            Ok(false) => {
                break 'agree (
                    Agreed::Timeout,
                    "retire_timeout".to_string(),
                    format!(
                        "pooled prefill fell back, and retiring the exchange communicator did not finish within {} s",
                        crate::cp_runtime::RETIRE_TIMEOUT.as_secs()
                    ),
                    true,
                )
            }
            Err(e) => break 'agree (Agreed::Refuse, "error".to_string(), format!("pooled prefill fell back: retiring the exchange: {e}"), true),
        }
        let first = match read_free() {
            Ok(v) => v,
            Err(e) => break 'agree (Agreed::Refuse, "error".to_string(), format!("pooled prefill fell back: reading free memory: {e}"), true),
        };
        before_meeting = Some(first);
        if let Err(m) = meet(0) {
            break 'agree missed(m, "retired");
        }
        let free_after = match read_free() {
            Ok(v) => v,
            Err(e) => break 'agree (Agreed::Refuse, "error".to_string(), format!("pooled prefill fell back: reading free memory: {e}"), true),
        };
        after_meeting = Some(free_after);
        let all = match meet(cache_upper_bound.saturating_sub(free_after)) {
            Ok(all) => all,
            Err(m) => break 'agree missed(m, "shortfall"),
        };
        let most = all.iter().copied().max().unwrap_or(0);
        global = Some(most);
        if most > 0 {
            let ranks: Vec<String> = all.iter().enumerate().filter(|(_, &s)| s > 0).map(|(r, _)| r.to_string()).collect();
            break 'agree (
                Agreed::Refuse,
                "short".to_string(),
                format!(
                    "NOT_RESIDENT: free={free_after}, cache_upper_bound={cache_upper_bound} (pooled prefill fell back, and with the \
                     exchange retired on every rank, rank(s) {} are still short by up to {most} B: every rank refuses the start)",
                    ranks.join(",")
                ),
                false,
            );
        }
        match fell_back(rank, free_before_retire, cache_upper_bound, short, free_after) {
            Ok(line) => (Agreed::Continue, "fits".to_string(), line, false),
            Err(e) => (Agreed::Refuse, "error".to_string(), e.to_string(), true),
        }
    };
    let shown = |v: Option<u64>| v.map_or_else(|| "none".to_string(), |v| v.to_string());
    let returned = after_meeting.map_or_else(|| "none".to_string(), |v| (i128::from(v) - i128::from(free_before_retire)).to_string());
    let record = format!(
        "HY4F_POOLED_PREFILL_RETIRE rank={rank} outcome={} cause={cause} free_before_retire={free_before_retire} \
         free_before_barrier={} free_after_barrier={} returned={returned} global_short={} cache_upper_bound={cache_upper_bound}",
        outcome.label(),
        shown(before_meeting),
        shown(after_meeting),
        shown(global)
    );
    Retired { outcome, record, message, declare_failed }
}

/// How often a serving rank reads the torch cache's counters: at every step whose epoch is a multiple of
/// 256, and once at stop (`HY4F_TORCH_CACHE_STATS`). The allocator keeps its peaks itself, so no
/// maximum between two reads is missed; the period only sets how soon a peak shows in the log. A read
/// is one lock of the allocator and a copy of its counters, and the line is a few hundred bytes, so at
/// 256 steps both are nothing beside the steps themselves.
pub(crate) const TORCH_CACHE_STATS_EVERY: u64 = 256;

/// What the torch cache's peak leaves of its reserve: reserve - (reserved_peak -
/// reserved_before_reserve), negative once the peak has gone past it. The allocator's reserved bytes
/// before the reserve are segments of live tensors that emptyCache could not return, not the
/// reserve's, so the peak (reset once after the reserve, never while serving) counts from there.
pub(crate) fn cache_headroom(reserve: u64, reserved_before_reserve: i64, reserved_peak: i64) -> i64 {
    i64::try_from(reserve).unwrap_or(i64::MAX).saturating_sub(reserved_peak.saturating_sub(reserved_before_reserve))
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
/// The second-draft and MTP-only passes' result: the drafts in request order, each one's row
/// among the pass's draft rows, whether each draft's logits were finite, and the graph mode.
type DraftRows = (Vec<u32>, Vec<u32>, Vec<bool>, GraphMode);
/// Checkpoint reader threads per rank (eight ranks share the host page cache).
const READ_THREADS: usize = 16;
/// Paged decode: decode steps score the paged index-K cache directly (`libmqa_paged.so`). Turning
/// this off returns every step to the gather path.
const PAGED_DECODE: bool = true;
/// The MTP layer's `eh_proj` GEMM leaf (`native/capacity/mtp.c`, `capacity-build-mtp.py`).
/// The MTP leaf: the 1,024-row build, the 4,096-row build (the same source
/// with `-DHY4_CAPACITY_ROWS=4096`, built by an internal build script), and
/// that build with a batched LM head of 128 rows for three drafts
/// (`--mtp-head-rows 128`).
const MTP_LEAF_SHA: [&str; 4] = [
    "34db88ec0671ae8f5db511bf79f5168ab9b3ce61ed638a8d85af2450b7851113",
    "aa35edad2000776067d87ba81316ff2b837848e2b8f3ba66183258863f04b946",
    "589dd6b1d9b1bc373830a8f3d4b755ebb8c26c030e33598a62b3ef5ea3630616",
    // A head of 256 rows for seven drafts (`--mtp-head-rows 256`).
    "5fdb7b03449ec5d7c45d7677dd79e7f00854d688037b626bd0367b018cf09762",
];
/// A leaf whose bytes match `manifest.json` (when present) or one of the qualified builds `shas`.
fn leaf(directory: &Path, name: &'static str, shas: &[&str]) -> Result<serving_dsa::Library> {
    let path = directory.join(name);
    let meta = std::fs::symlink_metadata(&path).map_err(error)?;
    if !meta.is_file() {
        return Err(error("original leaf must be an actual file"));
    }
    let body = std::fs::read(path).map_err(error)?;
    let digest = crate::mtp_head::sha256_hex(&body);
    let manifest_path = directory.join("manifest.json");
    let manifest_ok = if manifest_path.is_file() {
        let m: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&manifest_path).map_err(error)?).map_err(error)?;
        let row = &m["modules"][name];
        row["bytes"].as_u64() == Some(body.len() as u64)
            && row["sha256"].as_str() == Some(digest.as_str())
    } else {
        false
    };
    if !manifest_ok && !shas.contains(&digest.as_str()) {
        return Err(error(format!("original leaf SHA changed: {name}")));
    }
    Ok(serving_dsa::Library {
        directory: directory.to_owned(),
        bytes: body.len(),
        fnv1a64: super::fnv1a64_bytes(&body),
    })
}

/// Step-level sliding-window (`width = 512`) physical slot table shared by all 30 SWA layers.
struct SwaWindow {
    indices: DeviceBuf,
    lengths: DeviceBuf,
    row_desc_dev: DeviceBuf,
    row_desc_stage: DeviceBuf,
    blocks_dev: DeviceBuf,
    blocks_stage: DeviceBuf,
    host_desc: Vec<u8>,
    host_blocks: Vec<u8>,
    max_rows: usize,
    max_blocks: usize,
}

impl SwaWindow {
    const WIDTH: usize = crate::hy4f_contract::SLIDING_WINDOW as usize;
    /// Maximum flattened KV blocks needed across all active sequences' 512-token SWA windows in one step.
    const MAX_FLAT_BLOCKS: usize = 4096;

    fn open(max_rows: usize) -> Result<Self> {
        let idx_bytes = max_rows * Self::WIDTH * 4;
        let len_bytes = max_rows * 4;
        let desc_bytes = max_rows * 4 * 4;
        let blk_bytes = Self::MAX_FLAT_BLOCKS * 4;
        Ok(Self {
            indices: DeviceBuf::alloc(idx_bytes).map_err(error)?,
            lengths: DeviceBuf::alloc(len_bytes).map_err(error)?,
            row_desc_dev: DeviceBuf::alloc(desc_bytes).map_err(error)?,
            row_desc_stage: DeviceBuf::alloc_pinned(desc_bytes).map_err(error)?,
            blocks_dev: DeviceBuf::alloc(blk_bytes).map_err(error)?,
            blocks_stage: DeviceBuf::alloc_pinned(blk_bytes).map_err(error)?,
            host_desc: vec![0u8; desc_bytes],
            host_blocks: vec![0u8; blk_bytes],
            max_rows,
            max_blocks: Self::MAX_FLAT_BLOCKS,
        })
    }

    /// Build `[rows, 512]` physical sliding-window indices and `[rows]` lengths on GPU
    /// from compact per-row descriptors (`16 B/row`) and the minimal per-sequence window blocks.
    fn stage<D: ArenaDevice>(&mut self, stream: &Stream, plan: &PackedBatch<'_, D>, rank: usize) -> Result<()> {
        let local = plan.rank_rows()[rank].clone();
        let rows = local.len();
        if rows == 0 {
            return Ok(());
        }
        if rows > self.max_rows {
            return Err(error("SWA window rows exceed chunk capacity"));
        }
        let arena = plan.arena(rank)?;
        let seqs = &plan.sequences()[plan.rank_sequences()[rank].clone()];
        let all_rows = plan.rows();
        let mut flat_block_count = 0usize;
        for seq in seqs {
            if seq.rows.is_empty() {
                continue;
            }
            let (block_off, base_page): (i32, i32) = if seq.foreign.is_none() {
                let blks = arena
                    .pool()
                    .owned(seq.slot)
                    .ok_or_else(|| error("SWA window: owned sequence missing block table"))?
                    .blocks
                    .as_slice();
                let mut min_causal = usize::MAX;
                let mut max_causal = 0usize;
                for global_row in seq.rows.clone() {
                    let c = usize::try_from(all_rows[global_row].causal_len).map_err(error)?;
                    min_causal = min_causal.min(c);
                    max_causal = max_causal.max(c);
                }
                let min_pos = min_causal.saturating_sub(Self::WIDTH);
                let max_pos = max_causal.saturating_sub(1);
                let p0 = min_pos / 128;
                let p1 = max_pos / 128;
                let need = p1 - p0 + 1;
                if flat_block_count + need > self.max_blocks || p1 >= blks.len() {
                    return Err(error("SWA window: flat block table overflow"));
                }
                let off = flat_block_count as i32;
                for &b in &blks[p0..=p1] {
                    let pos = flat_block_count * 4;
                    self.host_blocks[pos..pos + 4].copy_from_slice(&b.to_le_bytes());
                    flat_block_count += 1;
                }
                (off, p0 as i32)
            } else {
                (-1, 0)
            };
            for global_row in seq.rows.clone() {
                let r = global_row - local.start;
                let row = &all_rows[global_row];
                let base = r * 16;
                self.host_desc[base..base + 4].copy_from_slice(&(row.causal_len as i32).to_le_bytes());
                self.host_desc[base + 4..base + 8].copy_from_slice(&block_off.to_le_bytes());
                self.host_desc[base + 8..base + 12]
                    .copy_from_slice(&(row.local_token_location as i32).to_le_bytes());
                self.host_desc[base + 12..base + 16].copy_from_slice(&base_page.to_le_bytes());
            }
        }
        h2d_async(
            &mut self.row_desc_dev,
            0,
            &self.host_desc[..rows * 16],
            &self.row_desc_stage,
            0,
            stream,
        )
        .map_err(error)?;
        if flat_block_count > 0 {
            h2d_async(
                &mut self.blocks_dev,
                0,
                &self.host_blocks[..flat_block_count * 4],
                &self.blocks_stage,
                0,
                stream,
            )
            .map_err(error)?;
        }
        unsafe {
            hy4f_kernels::hy4f::ihc3072::launch_build_swa_window(
                self.row_desc_dev.ptr().cast::<i32>(),
                self.blocks_dev.ptr().cast::<u32>(),
                self.indices.ptr().cast_mut().cast::<i32>(),
                self.lengths.ptr().cast_mut().cast::<i32>(),
                rows as i32,
                stream,
            )
            .map_err(error)?;
        }
        Ok(())
    }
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
    /// Debug-only step profile (`HY4F_DEBUG_STEP_PROFILE`): GPU span of the second draft
    /// and the GPU gap from this step's end to its start (ms).
    pub gpu_b_ms: Option<f32>,
    pub gpu_ab_gap_ms: Option<f32>,
    /// Debug-only deeper drafts (`HY4F_DEBUG_EXTRA_DRAFTS`): per output request, in request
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
    *VALUE.get_or_init(|| match std::env::var("HY4F_DEBUG_MTP_INPUT").as_deref() {
        Ok("unshifted") => Some("unshifted"),
        Ok("swapped") => Some("swapped"),
        Ok("always_accept") => Some("always_accept"),
        Ok("second_row0") => Some("second_row0"),
        _ => None,
    })
}
/// Debug-only step profile switch (`HY4F_DEBUG_STEP_PROFILE=1`): time the second draft on
/// the GPU and report the host stages in service step events. Off, no event is recorded.
pub(crate) fn step_profile() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("HY4F_DEBUG_STEP_PROFILE").as_deref() == Ok("1"))
}
/// Debug-only fault injection (`HY4F_DEBUG_NONFINITE_SEED=S`): the final greedy reduction of
/// every output row of a device-sampled request whose seed is `S` reads as non-finite, as it
/// does when the model's logits there hold a NaN. Tests the handling of non-finite logits on
/// a real service; off (the default), nothing changes.
pub(crate) fn nonfinite_seed() -> Option<u64> {
    static VALUE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("HY4F_DEBUG_NONFINITE_SEED").ok().and_then(|v| v.parse().ok()))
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
/// Debug-only measurement of deeper drafts (`HY4F_DEBUG_EXTRA_DRAFTS=n`, 1 to 8): `n` more
/// MTP-only passes per step after the configured drafts. Their drafts are reported in the
/// service step events and never verified, so the emitted tokens do not change.
pub(crate) fn extra_drafts() -> u32 {
    static VALUE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("HY4F_DEBUG_EXTRA_DRAFTS")
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|count| (1..=8).contains(count))
            .unwrap_or(0)
    })
}
/// Debug-only measurement (`HY4F_DEBUG_DRAFT_ACCEPT=n`, 1 to 999): the scheduler lets a
/// draft reach verification unchanged with probability n / 1000 (see
/// `RankScheduler::set_draft_accept`).
pub(crate) fn draft_accept() -> Option<u16> {
    static VALUE: std::sync::OnceLock<Option<u16>> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("HY4F_DEBUG_DRAFT_ACCEPT")
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|share| (1..=999).contains(share))
    })
}
/// Debug-only measurement (`HY4F_DEBUG_FIRST_CHUNK=n`, a positive multiple of 128): every
/// prompt longer than n tokens is prefilled in a first chunk of n tokens and the rest in later
/// steps, the extend a request continues from after a prefix-cache hit of n tokens.
pub(crate) fn first_chunk() -> Option<usize> {
    static VALUE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("HY4F_DEBUG_FIRST_CHUNK")
            .ok()
            .and_then(|value| value.parse().ok())
            .filter(|tokens: &usize| *tokens > 0 && tokens.is_multiple_of(128))
    })
}
/// Debug-only measurement (`HY4F_DEBUG_VERIFY_EXTEND=1`): the service runs its pure verify
/// steps in the extend collective mode, the path the verify rows of a mixed step take, with
/// no prompt rows on any rank.
pub(crate) fn verify_extend() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("HY4F_DEBUG_VERIFY_EXTEND").as_deref() == Ok("1"))
}
/// The inputs of one request's next draft: (request, its previous draft, index of the
/// row whose post-norm MTP hidden it reads among the draft rows of the pass before).
/// With DFly: (request, its bonus token, its head row), the bonus being the token the target
/// emitted at the request's last accepted row and the head row that row's index among the
/// step's head rows (the final hidden and the top-k snapshots are kept in head-row order).
type SecondDraft = (u32, u32, u32);
/// A committed step's deferred DFly draft pass: the step's draft sources (request, bonus token,
/// head row, in output order) and the requests that failed in it.
struct DflyPending {
    sources: Vec<SecondDraft>,
    failed: Vec<u32>,
}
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
/// The head rows of a step whose output rows are `last` (local rows, output order) among
/// `local_rows`: when every local row is an output row (a verify step), the heads run over
/// the rows in plan order and `order[i]` is the head row of output row `i`; otherwise the head
/// rows are `last` itself, in output order. Either way `head_rows[order[i]] == last[i]`, and
/// the head-ordered state a step keeps (final hidden, DFly snapshots) is read at `order[i]`.
/// Returns (every row, head rows, order).
fn head_order(last: &[usize], local_rows: usize) -> (bool, Vec<usize>, Vec<usize>) {
    let every_row = last.len() == local_rows && {
        let mut sorted = last.to_vec();
        sorted.sort_unstable();
        sorted.iter().enumerate().all(|(index, &row)| index == row)
    };
    if every_row {
        (true, (0..last.len()).collect(), last.to_vec())
    } else {
        (false, last.to_vec(), (0..last.len()).collect())
    }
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
/// included). A rank without rows still joins the layer's collectives. In a pooled step the
/// layer's KV exchange (`exchange`) runs once the rows' KV is written and before anything reads
/// it: on a full layer right after the indexer K store, on a shared layer after the main append,
/// on a rank without rows after its (empty) append.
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
    swa: &SwaWindow,
    stream: &Stream,
    plan: &PackedBatch<'_, D>,
    local: &std::ops::Range<usize>,
    layer: u16,
    snapshot: Option<&mut dfly::Attention>,
    exchange: Option<&mut crate::cp_runtime::Exchange>,
) -> Result<()> {
    let mut since = std::time::Instant::now();
    let mut inputs = nn.prepare(stream, layer)?;
    host_mark(0, &mut since);
    let exchange = exchange.filter(|e| e.is_active());
    // The layer's main cache, viewed before the append borrows the main step.
    let main_cache = match exchange {
        Some(_) => Some(main.cache_view(layer)?),
        None => None,
    };
    if local.is_empty() {
        let keys = exchange.as_ref().and_then(|_| dsa.key_cache_view(layer));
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
        if let (Some(exchange), Some((cache, tokens))) = (exchange, &main_cache) {
            unsafe { exchange.layer(stream, cache, *tokens, keys.as_ref())? };
        }
        drop(inputs);
        nn.finish_layer(stream, layer, &empty)?;
        return Ok(());
    }
    let is_dsa = crate::hy4f_contract::is_dsa_layer(usize::from(layer));
    let _heads = crate::hy4f_contract::layer_heads(usize::from(layer));
    let absorbed = unsafe {
        bank
            .project(stream, layer, local.len(), &inputs.query, PathKind::Query)?
    };
    let absorbed_nope =
        unsafe { absorbed.buffer(stream, layer, local.len(), PathKind::Query)? };
    host_mark(1, &mut since);
    capacity_digest!(stream, layer, "absorbed", absorbed_nope, local.len() * heads * 512 * 2, local.len());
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
    let latent = if is_dsa {
        let selection = match &inputs.index {
            Some(index) => unsafe {
                let projection = serving_dsa::Projection {
                    query: &index.query,
                    key_and_gates: &index.key_and_gates,
                    token_key_norm: index.token_key_norm,
                    w_val: index.w_val,
                    w_gate: index.w_gate,
                    ape: index.ape,
                    key_norm: index.key_norm,
                };
                match (inputs.index_dump.as_deref_mut(), exchange) {
                    (None, None) => dsa.full(layer, projection)?,
                    (None, Some(exchange)) => {
                        let (cache, tokens) = main_cache.as_ref().ok_or_else(|| error("a pooled step's layer has no main cache view"))?;
                        dsa.full_exchanged(layer, projection, &mut |keys| exchange.layer(stream, cache, *tokens, Some(keys)))?
                    }
                    (Some(dump), None) => capacity_nn::index_dump::full(dump, stream, dsa, layer, projection)?,
                    (Some(_), Some(_)) => return Err(error("the index dump does not take a pooled step")),
                }
            },
            None => return Err(error(format!("DSA layer {layer} missing compressed_indexer projections"))),
        };
        if let Some(snapshot) = snapshot {
            let (_, physical, _) = unsafe { selection.buffers(stream)? };
            snapshot.snapshot_layer(stream, layer, physical, local.len())?;
        }
        host_mark(3, &mut since);
        #[cfg(feature = "digest")]
        {
            let (raw, physical, _) = unsafe { selection.buffers(stream)? };
            let rows = selection.rows();
            capacity_digest!(stream, layer, "select_raw", raw, rows * 2048 * 4, rows);
            capacity_digest!(stream, layer, "select_physical", physical, rows * 2048 * 4, rows);
        }
        unsafe { decoder.attend(stream, plan, &main_view, &selection)? }
    } else {
        // SWA layer (64H, theta=1e4, sliding window 512): advance DSA ledger as shared/no-op and
        // run FlashInfer 0.7.4 FP8 sparse MLA with exact [rows, 512] sliding-window physical slots.
        if let (Some(exchange), Some((cache, tokens))) = (exchange, &main_cache) {
            unsafe { exchange.layer(stream, cache, *tokens, None)? };
        }
        let _ = dsa.shared(layer)?;
        host_mark(3, &mut since);
        unsafe {
            decoder.attend_indices(
                stream,
                plan,
                &main_view,
                &swa.indices,
                &swa.lengths,
                SwaWindow::WIDTH,
                layer,
            )?
        }
    };
    host_mark(4, &mut since);
    capacity_digest!(
        stream,
        layer,
        "attention_latent",
        unsafe { latent.buffer(stream)? },
        local.len() * heads * 512 * 2,
        local.len()
    );
    capacity_digest!(
        stream,
        layer,
        "attention_check",
        unsafe { latent.check_buffer(stream)? },
        local.len() * heads * 512 * 2,
        local.len()
    );
    #[cfg(feature = "digest-poison")]
    {
        let bytes = local.len() * heads * 512 * 2;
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
    capacity_digest!(stream, layer, "restored", restored_value, local.len() * heads * 256 * 2, local.len());
    host_mark(5, &mut since);
    nn.finish_layer(stream, layer, restored_value)?;
    host_mark(6, &mut since);
    Ok(())
}
/// One DFly draft layer over the draft plan's rows: its input norm and projections, the
/// absorbed query, the MLA append into its KV layer's cache (`DFLY_KV_LAYERS[index]`), the
/// sparse attention over the caller's index rows `(rows, valid lengths, width)` with the draft
/// layer's own sinks, the value restoration, the gated o_proj and the dense MLP. The weights,
/// norms, projection bank and sinks are the draft layer's (key `DFLY_FIRST_KEY + index`); no
/// iHC, no indexer, no MoE.
///
/// # Safety
/// As [`layer_pass`].
#[allow(clippy::too_many_arguments)]
unsafe fn dfly_layer_pass<D: ArenaDevice>(
    nn: &mut capacity_nn::Layers,
    bank: &mut Bank,
    decoder: &mut Decoder,
    main: &mut serving_mla::DraftStep<'_, '_, '_, D>,
    stream: &Stream,
    plan: &PackedBatch<'_, D>,
    index: usize,
    (indices, lengths, width): (&DeviceBuf, &DeviceBuf, usize),
) -> Result<()> {
    let key = dfly::DFLY_FIRST_KEY + index as u16;
    let n = plan.rank_rows()[usize::from(main.rank())].len();
    let mut inputs = nn.dfly_prepare(stream, index)?;
    let absorbed = unsafe { bank.project(stream, key, n, &inputs.query, PathKind::Query)? };
    let absorbed_nope = unsafe { absorbed.buffer(stream, key, n, PathKind::Query)? };
    let view = unsafe {
        main.layer(
            dfly::DFLY_KV_LAYERS[index],
            serving_mla::Projection {
                query: &mut inputs.query,
                kv_projection: &mut inputs.kv,
                normalized_latent: &inputs.latent,
                absorbed_nope,
            },
        )?
    };
    drop(absorbed);
    let latent = unsafe { decoder.attend_indices(stream, plan, &view, indices, lengths, width, key)? };
    let restored = unsafe { bank.project(stream, key, n, latent.buffer(stream)?, PathKind::Value)? };
    drop(inputs);
    let restored_value = unsafe { restored.buffer(stream, key, n, PathKind::Value)? };
    nn.dfly_finish_layer(stream, index, restored_value)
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
        .any(|(index, row)| row.ptr() as usize != base + index * crate::hy4f_contract::VOCAB * 4)
    {
        return Err(error("model output rows are not contiguous"));
    }
    let block = DeviceBuf::from_dev_ptr(first.ptr().cast_mut(), logits.len() * crate::hy4f_contract::VOCAB * 4);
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
/// are done after the first; the rest keep rare shapes eager), and the graphs per step kind.
const GRAPH_WARMUP: u32 = 8;
const GRAPH_SHAPES: usize = 8;
/// Mega MoE + DFly2 CUDA graph warmup (primary steady-state shapes capture quickly; transient
/// intermediate ramp-up/ramp-down shapes require more consecutive hits so they do not stall
/// timed runs with one-off `cudaGraphInstantiate` pauses).
const MEGA_GRAPH_WARMUP_PRIMARY: u32 = 2;
const MEGA_GRAPH_WARMUP_OTHER: u32 = 16;
const MEGA_GRAPH_SHAPES: usize = 128;

/// Side-stream parallel overlap for AttentionGate and Shared BF16 MLP under Mega MoE (on by
/// default; set `HY4F_MEGA_OVERLAP=0` to serialize for A/B testing).
fn mega_overlap_enabled() -> bool {
    !matches!(std::env::var("HY4F_MEGA_OVERLAP").as_deref(), Ok("0" | "false" | "off"))
}

fn is_primary_target_rows(rows: usize) -> bool {
    matches!(rows, 0 | 6 | 12 | 24 | 48 | 96 | 192)
}

fn is_primary_dfly_reqs(reqs: usize) -> bool {
    matches!(reqs, 1 | 2 | 4 | 8 | 16 | 32)
}

/// Whether Mega MoE + DFly2 CUDA graphs are enabled (on by default; `HY4F_MEGA_GRAPH=0` disables).
fn mega_graph_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("HY4F_MEGA_GRAPH").as_deref() != Ok("0"))
}

/// The verify graphs, one per exact local shape (`(kind, key)`: kind 0 legacy verify, 1 legacy
/// mtp_only, 2 Mega MoE target decode, 3 Mega MoE DFly2 draft), all in the first graph's private
/// pool. Exact shapes need no padding, so every replay is the eager step.
#[derive(Default)]
struct VerifyGraphs {
    slots: std::collections::BTreeMap<(u8, usize), GraphSlot>,
}
#[derive(Default)]
struct GraphSlot {
    eager: u32,
    captured: Option<Captured>,
    failed: bool,
}
impl VerifyGraphs {
    /// How a legacy verify/MTP step of `key`'s shape runs; counts its eager steps.
    fn mode(&mut self, key: (bool, usize)) -> GraphMode {
        self.mode_with((u8::from(key.0), key.1), GRAPH_WARMUP, GRAPH_SHAPES)
    }
    /// How a step of `(kind, shape_key)` runs under `warmup` and `max_shapes`.
    fn mode_with(&mut self, key: (u8, usize), warmup: u32, max_shapes: usize) -> GraphMode {
        let graphs = self.slots.iter().filter(|(k, s)| k.0 == key.0 && s.captured.is_some()).count();
        let slot = self.slots.entry(key).or_default();
        if slot.failed {
            GraphMode::Eager
        } else if slot.captured.is_some() {
            GraphMode::Replayed
        } else if slot.eager >= warmup && graphs < max_shapes {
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
        self.captured_key((u8::from(key.0), key.1))
    }
    fn captured_key(&self, key: (u8, usize)) -> Option<&Captured> {
        self.slots.get(&key).and_then(|slot| slot.captured.as_ref())
    }
    fn store(&mut self, key: (bool, usize), captured: Captured) {
        self.store_key((u8::from(key.0), key.1), captured);
    }
    fn store_key(&mut self, key: (u8, usize), captured: Captured) {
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
    swa: &'o SwaWindow,
    /// The drafter's snapshots, taken during the target step's layers (eager steps only).
    dfly: Option<&'o mut dfly::Attention>,
    /// A pooled step's exchange (eager steps only).
    exchange: Option<&'o mut crate::cp_runtime::Exchange>,
}
/// One step's host inputs to its submission.
struct StepInputs<'s> {
    epoch: u64,
    tokens: &'s [u32],
    /// Embedding rows replaced by encoded image rows (P6; empty in a step without image pads).
    vision: &'s [crate::serve_vision::EmbeddingPiece],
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
    o.nn.begin(stream, input.epoch, input.tokens, input.vision, input.extend)?;
    #[cfg(feature = "digest")]
    super::capacity_digest::begin(stream)?;
    host_mark(21, since);
    let mut main = unsafe { o.main.begin(stream, plan)? };
    let mut dsa = unsafe { o.dsa.begin(stream, plan)? };
    host_mark(22, since);
    let mut logits = Vec::new();
    let mut snapshot = o.dfly;
    let mut exchange = o.exchange;
    for layer in 0..input.layer_end {
        if layer == capacity_nn::MTP_LAYER {
            // The trunk is complete: its LM head and greedy run first, then the MTP
            // layer reads the final hidden and this step's greedy keys.
            logits = target_head(o.nn, o.greedy, o.stage, stream, input.last, input.verify_step)?;
            o.nn.mtp_begin(stream, input.mtp_ids, input.mtp_dest, o.greedy.results())?;
        }
        unsafe {
            layer_pass(
                o.nn,
                o.bank,
                o.decoder,
                &mut main,
                &mut dsa,
                o.swa,
                stream,
                plan,
                local,
                layer,
                snapshot.as_deref_mut(),
                exchange.as_deref_mut(),
            )?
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
    unsafe { layer_pass(o.nn, o.bank, o.decoder, &mut main, &mut dsa, o.swa, stream, plan, local, capacity_nn::MTP_LAYER, None, None)? };
    let (greedy, stage) = o.draft_greedy.as_mut().ok_or_else(|| error("second drafts need the MTP layer"))?;
    let logits = o.nn.mtp_finish(stream, input.last)?;
    reduce_rows(greedy, stage, stream, &logits)?;
    Ok((main, dsa))
}
/// Rows of another rank's prompt this rank computes in a pooled step (`serving_batch::ForeignInput`,
/// owning its tokens).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForeignRows {
    pub request_id: u32,
    pub owner: u8,
    pub slot: u32,
    pub epoch: u32,
    pub start: u32,
    pub tokens: Vec<u32>,
    pub region: u32,
    /// Two prompt tokens preceding `start` (`-1` if before position 0) for Engram N-gram hashing.
    pub prev1: i32,
    pub prev2: i32,
}
/// Where this rank holds a pooled step's prompt (by the step's prompt index, as the transfers name
/// it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptPlace {
    /// Its own request (the id), in its own pages.
    Own(u32),
    /// Another rank's prompt it computes rows of, from this scratch slot.
    Region(u32),
    /// Neither.
    Absent,
}
/// This rank's part of a pooled step ([`Runtime::set_pooled_step`]): the rows of other ranks'
/// prompts it computes, the rows of its own prompts others compute (request id, rows), and the
/// step's transfers (`cp_exchange::transfers`, the same on every rank) with where this rank holds
/// each prompt.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PooledStep {
    pub foreign: Vec<ForeignRows>,
    pub received: Vec<(u32, u32)>,
    /// For each own request with `received > 0`: `(request_id, prev1, prev2)` at the end of the
    /// received segment (`prefix + received`), used to seed Engram lookback for own tail slices
    /// and to advance `engram_history` on commit.
    pub received_lookbacks: Vec<(u32, i32, i32)>,
    pub transfers: Vec<crate::cp_exchange::Transfer>,
    pub places: Vec<PromptPlace>,
}
pub struct Runtime {
    /// Dropped first, so the graphs retire before the buffers their nodes read.
    graphs: VerifyGraphs,
    /// The pooled prefill's exchange (`Options::pooled_prefill`), dropped before the runtimes whose
    /// caches and row copies it uses and the MoE communicator it was split from.
    exchange: Option<crate::cp_runtime::Exchange>,
    /// The next step's pooled part ([`Self::set_pooled_step`]), taken by the next step.
    pooled_step: Option<PooledStep>,
    id: u64,
    nn: capacity_nn::Layers,
    bank: Bank,
    decoder: Decoder,
    main: serving_mla::Runtime,
    dsa: serving_dsa::Runtime,
    swa: SwaWindow,
    engram_history: crate::engram_resident::EngramHistoryTable,
    /// Per-step Engram lookback overrides for pooled prefill: `(request_id, is_foreign, lookback)`.
    step_engram_overrides: Vec<(u32, bool, hy4f_kernels::engram_hash::RequestLookback)>,
    /// Own requests' Engram lookbacks at the end of received pooled segments, applied on commit.
    step_received_engram: Vec<(u32, i32, i32)>,
    greedy: GreedyRows,
    stage: DeviceBuf,
    /// The MTP head's greedy reduction and its pinned keys.
    draft_greedy: Option<(GreedyRows, DeviceBuf)>,
    /// The DFly2 drafter's attention side (snapshots, index rows, draft greedy), with
    /// `Options::dfly`.
    dfly: Option<dfly::Attention>,
    /// The draft pass of the last committed step, deferred by [`Self::forward_deferred`] until
    /// [`Self::dfly_pass`] runs it (no other step or retirement runs in between).
    dfly_pending: Option<DflyPending>,
    owner: Arc<Mutex<Stream>>,
    actor: ThreadId,
    rank: u8,
    poisoned: bool,
    options: Options,
    resident_free_before_cache: u64,
    cache_upper_bound: u64,
    /// The torch cache's counters (peaks reset once, after the reserve), its reserve and the
    /// allocator's reserved bytes before the reserve (`torch_cache_reading`).
    cache_counters: super::r5_native_bf16::CacheCounters,
    torch_reserve: u64,
    torch_reserved_before_reserve: i64,
    /// Step timing events: [start, end] for two alternating steps, read after the
    /// step's final drain only, so they add no synchronization.
    timing: [Event; 4],
    parity: usize,
    previous_end: Option<usize>,
    /// Device sampling, allocated on the first sampling step.
    sampler: Option<super::capacity_sampler::Sampler>,
    /// The next step's sampling requests (`set_step_sampling`); empty: all greedy.
    step_sampling: Vec<(u32, super::capacity_sampler::StepSampling)>,
    /// The next step's encoded images (`set_step_vision`); empty: no embedding replacement.
    step_vision: Vec<crate::serve_vision::VisionSpan>,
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
        if hy4f_kernels::is_stub_build() {
            return Err(error("a CUDA build is required"));
        }
        if current_device_index() != i32::from(options.rank)
            || hy4f_kernels::CaptureGuard::active()
            || std::env::var_os("HY4F_R5_NATIVE_MLA_DIR").is_some()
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
        // The Hy4f model contract: every listed item (expected and actual named), then the sha.
        let config = crate::hy4f_contract::check_config_bytes(&raw)?;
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
        cfg.layers = crate::hy4f_contract::LAYERS as u16;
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
        // DFly2's draft checkpoint (host checks only), the source of its absorbed kv_b banks
        // (layers 78 to 82 of the projection bank) and of its weights below.
        let dfly_source = if options.dfly {
            if options.mtp || options.verify_graph || options.chunk_rows < options.output_rows() {
                return Err(error("DFly runs without MTP and verify graphs, with a chunk of every draft row"));
            }
            Some(dfly::w1::DflyCheckpoint::open(checkpoint)?)
        } else {
            None
        };
        let mut bank = unsafe {
            Bank::open_layers(
                &artifacts.projection,
                owner.clone(),
                i32::from(options.rank),
                options.chunk_rows,
                projection::required_bytes(options.chunk_rows)?,
                if options.mtp {
                    usize::from(capacity_nn::TRUNK_LAYERS) + 1
                } else if options.dfly {
                    dfly::w1::DFLY_BANK_LAYERS
                } else {
                    usize::from(capacity_nn::TRUNK_LAYERS)
                },
                // Hy4f's kv_b_proj is BF16 with no block scale (P3 list); DFly2's draft layers'
                // (78 + i) dequantised to BF16 from their checkpoint.
                |layer| match &dfly_source {
                    Some(source) if layer >= dfly::DFLY_FIRST_KEY => source.kv_b_device(layer),
                    _ => f.resident_view(layer, "self_attn.kv_b_proj.weight"),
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
        // Head and router under batch_invariant, before any launch or graph capture.
        nn.set_batch_invariant(options.batch_invariant)?;
        // The absorbed bmm under batch_invariant: DeepGEMM's deterministic einsum.
        bank.set_batch_invariant(if options.batch_invariant { Some(nn.open_bf16(options.chunk_rows)?) } else { None });
        nn.set_share_qkv_gate_quant(options.share_qkv_gate_quant)?;
        eprintln!(
            "HY4F_SHARE_QKV_GATE_QUANT rank={} on={}",
            options.rank,
            u8::from(options.share_qkv_gate_quant)
        );
        if (options.verify_shared_overlap || (nn.is_mega_moe() && mega_overlap_enabled()))
            && !cfg!(feature = "digest")
        {
            nn.enable_verify_shared_overlap(options.output_rows())?;
            eprintln!(
                "HY4F_R10K_VERIFY_SHARED_OVERLAP rank={} rows={}",
                options.rank,
                options.output_rows()
            );
        }
        // DFly2's weights, after the target's banks are packed and the norm runtime opened, before
        // the torch cache is returned and the free memory read (the draft workspace opens after
        // that read, inside the startup bound).
        if let Some(source) = &dfly_source {
            nn.open_dfly_weights(source)?;
        }
        drop(dfly_source);
        // Hy4f Engram: 4 host-pinned THP tables (118 GiB host RAM) + small device weights (~176 MiB).
        nn.open_engram(checkpoint)?;
        super::capacity_worker::startup_mark("engram_open");
        // The pooled exchange's communicator and buffers, before free memory is read: the startup
        // bound then counts what NCCL's connections took (the pool gave up room for them,
        // `serve_launch::with_pooled_prefill`). Its row copies bind once the main runtime opens.
        let mut exchange = if options.pooled_prefill {
            let stream = owner.lock().map_err(error)?;
            Some(unsafe { crate::cp_runtime::Exchange::open(nn.moe_communicator(), options.rank, &stream)? })
        } else {
            None
        };
        // The end of weight loading: the libtorch caching allocator's cache returned to the driver,
        // once, before free memory is read against the startup bound.
        nn.empty_torch_cache()?;
        super::capacity_worker::startup_mark("torch_cache_returned");
        // The torch cache's reserve for DeepEP's per-round tensors, taken before free memory is read; a
        // failed reserve refuses the start. The startup bound counts it (lazy_bytes), so the bytes it
        // holds are added back to that read.
        let (base, reserve) = torch_reserve(options.batch_invariant);
        let (reserved_before, reserved_after) =
            reserve_outcome(nn.reserve_torch_cache(reserve - TORCH_SMALL_RESERVE, TORCH_SMALL_RESERVE)?)?;
        let held = reserve_held(reserved_before, reserved_after, reserve);
        eprintln!(
            "HY4F_STARTUP_TORCH_RESERVE {{\"rank\":{},\"status\":0,\"batch_invariant\":{},\"base\":{base},\"slack\":{},\"total\":{reserve},\"held\":{held},\"torch_reserved_before\":{reserved_before},\"torch_reserved_after\":{reserved_after}}}",
            options.rank,
            options.batch_invariant,
            reserve - base
        );
        // The allocator's peaks restart here, once, so the peaks read while serving
        // (`HY4F_TORCH_CACHE_STATS`) leave out the weight load's; nothing resets them again. A failed
        // reset refuses the start.
        let cache_counters = nn.open_cache_counters()?;
        cache_counters.reset_peaks().map_err(|status| {
            error(format!(
                "the torch cache's peak reset (hy4f_bf16_reset_cache_peaks) returned {status}; the start is refused"
            ))
        })?;
        super::capacity_worker::startup_mark("torch_cache_reserved");
        let main_bytes = serving_mla::required_bytes_fp8_layers(
            options.cache_tokens(),
            options.chunk_rows,
            options.mtp,
        )?;
        let cache_upper_bound = cache_upper_bound(&options, main_bytes as u64);
        let read_free = || -> Result<u64> { Ok(device_memory_info().map_err(error)?.0 + held) };
        let free = read_free()?;
        // With pooled prefill on, every rank learns every rank's fit; any short rank makes all of
        // them drop the exchange and serve with the switch's pool but no pooled steps.
        let share = exchange.as_mut().map(|e| {
            let owner = owner.clone();
            move |short: u64| -> Result<[u64; crate::cp_plan::CP_RANKS]> {
                let stream = owner.lock().map_err(error)?;
                e.share_shortfall(&stream, short)
            }
        });
        let pooled_fell_back = match startup_fit(free, cache_upper_bound, share)? {
            StartupFit::Resident => false,
            StartupFit::FallBack(short) => {
                // Every rank holds the same shortfalls, so every rank retires the exchange here and
                // takes part in the agreement; a rank that does not go on ends at once.
                let retired = match exchange.take() {
                    Some(e) => e.retire(crate::cp_runtime::RETIRE_TIMEOUT),
                    None => Ok(true),
                };
                let mut sync = crate::cp_runtime::startup_sync(options.rank);
                let agreed = agree_after_retire(options.rank, cache_upper_bound, &short, free, retired, &read_free, |value| {
                    match sync.as_mut() {
                        Ok(s) => crate::cp_runtime::meet(s, value, AGREE_TIMEOUT),
                        Err(e) => Err(crate::cp_runtime::Missed::Error(e.to_string())),
                    }
                });
                eprintln!("{}", agreed.record);
                if agreed.outcome != Agreed::Continue {
                    if let (true, Ok(s)) = (agreed.declare_failed, sync.as_ref()) {
                        s.fail();
                    }
                    eprintln!("inferground: error: {}", agreed.message);
                    crate::cp_runtime::exit_now();
                }
                eprintln!("{}", agreed.message);
                true
            }
        };
        let mut dsa = unsafe {
            serving_dsa::Runtime::open_with_mtp(
                serving_dsa::Assets {
                    qk: leaf(
                        &artifacts.leaves,
                        "libpacked_dsa.so",
                        // The plain build and the release asset of hy4f's build-leaves.py.
                        &[
                            "88fa0d9355799430986e99be0712a8ad661ddb06ee5a364b43dae740f0d6f897",
                            "d7d976d0aa8802b48c6b19c05f853ac62929e24c97654d4b63d79d60556d56c5",
                            // The release pack's path-mapped rebuild: device digest (scripts/build/device-sections.py)
                            // cf5dfbc2ab94917e0aa276885a8356325d8558303916eec42cdfb392fdd9ceb2, the release
                            // asset's; only host path strings differ.
                            "d578f62957bd93fe45386b388591f2c5a2b7d4b925a092f72ec75c3d566d99eb",
                        ],
                    )?,
                    score: leaf(
                        &artifacts.leaves,
                        "libmqa_score.so",
                        // The plain build and the release asset of hy4f's build-leaves.py.
                        &[
                            "fb7cf5ba41e4e78816d7bea08ed6db00c4b49642c6d35a2a200aabff3c902825",
                            "f6183f44c3c51ebd1f9af4e60b20432a56740d164c06151409b097e60f06d7d4",
                            // The release pack's path-mapped rebuild: device digest (scripts/build/device-sections.py)
                            // 5578d9d7f0fce6e9b380ce4ec6b1a2d66770fbf2c19e2ef7806b7392b0eb7067, the release
                            // asset's; only host path strings differ.
                            "fb62f53b72ad54a19f2279cc854329dfd9ea5c86f60360fedb39f35e8454e637",
                        ],
                    )?,
                    exact: leaf(
                        &artifacts.leaves,
                        "libdsa_exact.so",
                        // The plain build and the release asset of hy4f's build-leaves.py.
                        &[
                            "7764e622ce79dda654102a8ff1de75dc8f29e1b8a5e1404c4920e36bee57dd2c",
                            "0bc1c6ebb3ee14e27e3c2d596efdb71c1a1ef38dea3b21492806d02658e612bb",
                            // The release pack's path-mapped rebuild: device digest (scripts/build/device-sections.py)
                            // 24064c84e2db72787d53f8bf2baab872a3790548e11a0d130d1cb0efcdeaa421, the release
                            // asset's; only host path strings differ.
                            "e06609993d1d29ca7627796fb4a9f820c81cdc8c2a665ba775df39fb1cfcf0a9",
                        ],
                    )?,
                    paged: if PAGED_DECODE {
                        Some(leaf(
                            &artifacts.leaves,
                            "libmqa_paged.so",
                            // The plain build and the release asset of hy4f's build-leaves.py.
                            &[
                                "5fda7c6f28557b7fdac177e92ceb55684a773d8e18ccbc409ec5226fc04d172c",
                                "84849b6b3a6868c66f145fba9e9e89f70ef37eab8b6e325e40c2bc62284df9d6",
                                // The release pack's path-mapped rebuild: device digest
                                // (scripts/build/device-sections.py) fa92e5470ef02b49421bd155f469067b11c44f8e173d2c9ef74995108fc38e89,
                                // the release asset's; only host path strings differ.
                                "c37732a9d7920576f8a8a462c7c8d9bc843afc2966b55538eabbd4a4ae9666bc",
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
                options.cache_tokens(),
                options.score_bytes,
                options.mtp,
            )?
        };
        if options.pooled_prefill {
            dsa.set_scratch_tokens(options.scratch_tokens())?;
        }
        super::capacity_worker::startup_mark("dsa_open");
        let identity = leaf(
            &artifacts.leaves,
            "libmain_mla.so",
            // With hy4f_capacity_main_store_prechecked. The plain build and the release asset of hy4f's build-leaves.py.
            &[
                "c38805f9af1b0edb0d804e3200939a84a04c167ad1ec4e73f427bb08fc0240fd",
                "4cbf20e1f94d2e4441c7c978b7d73d2b535240745a2e7ec5aa3c9b1d9d7adfe4",
                // The release pack's path-mapped rebuild: device digest (scripts/build/device-sections.py)
                // 18f4fd5a70946cf52490795e07bac523040bfe49b8352b309d0cac1849ad10aa, the release asset's; only host
                // path strings differ.
                "72a782abc3503b44a98b01dbc5e20fcbdeca3c4bb3bce4a981b11aec7ce5609c",
            ],
        )?;
        let mut main = unsafe {
            serving_mla::Runtime::open_fp8_layers(
                &artifacts.leaves,
                identity.bytes,
                identity.fnv1a64,
                owner.clone(),
                Rc::clone(&dsa.full_rope()),
                options.rank,
                options.cache_tokens(),
                options.chunk_rows,
                main_bytes,
                &artifacts.fp8,
                options.mtp,
            )?
        };
        if options.pooled_prefill {
            main.set_scratch_tokens(options.scratch_tokens())?;
        }
        if let Some(exchange) = exchange.as_mut() {
            unsafe { exchange.bind(main.exchange_copies()?)? };
        }
        super::capacity_worker::startup_mark("main_mla_open");
        let mut decoder = unsafe {
            Decoder::open_fp8(
                &artifacts.sdk,
                owner.clone(),
                i32::from(options.rank),
                options.chunk_rows,
                0.0625,
            )?
        };
        // Before any launch or graph capture: the launch argument is part of a captured graph.
        decoder.set_batch_invariant(options.batch_invariant);
        decoder.set_static_sparse(options.static_sparse_decode)?;
        eprintln!("HY4F_STATIC_SPARSE_DECODE rank={} on={}", options.rank, u8::from(options.static_sparse_decode));
        // on: pooled steps run (the switch on and no fallback at the startup bound).
        eprintln!(
            "HY4F_POOLED_PREFILL rank={} on={} scratch_tokens={} fell_back={}",
            options.rank,
            u8::from(exchange.is_some()),
            options.scratch_tokens(),
            u8::from(pooled_fell_back)
        );
        // Hy4f's attention sinks, read as the competitor reads them, before any launch (P3 S1).
        {
            // With DFly2: the trunk's 78 rows, then the draft layers' at 78 + i.
            let sinks = if options.dfly {
                crate::attention_sinks::load_with_dfly(checkpoint)?
            } else {
                crate::attention_sinks::load(checkpoint)?
            };
            let stream = owner.lock().map_err(error)?;
            decoder.set_sinks(&stream, &sinks)?;
        }
        // The drafter's workspace: the NN side's and the attention side's (counted in the bound).
        let dfly = match options.dfly {
            true => {
                let (outputs, requests) = (options.output_rows(), options.step_requests());
                let block = dfly::block_rows(usize::from(options.mtp_drafts))
                    .ok_or_else(|| error("DFly2 takes one to five drafts per request"))?;
                nn.install_dfly(outputs, requests, block)?;
                let attention = dfly::Attention::open(outputs, requests, block)?;
                eprintln!(
                    "HY4F_DFLY_WORKSPACE rank={} drafts={} nn={} attention={} bound={} head_rows={outputs} requests={requests} index_width={}",
                    options.rank,
                    options.mtp_drafts,
                    capacity_nn::DflyNn::device_bytes(outputs, requests),
                    dfly::Attention::device_bytes(outputs, requests, block),
                    dfly::workspace_bytes(outputs, requests, block),
                    dfly::index_width(dfly::INDEX_MODE)
                );
                Some(attention)
            }
            false => None,
        };
        let id = NEXT_OWNER
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| error("runtime identity space exhausted"))?;
        if options.verify_graph && nn.verify_graph().is_none() {
            return Err(error("verify graphs need a transport library built with --verify-graph"));
        }
        let swa = SwaWindow::open(options.chunk_rows)?;
        Ok(Self {
            graphs: VerifyGraphs::default(),
            exchange,
            pooled_step: None,
            id,
            nn,
            bank,
            decoder,
            main,
            dsa,
            swa,
            engram_history: crate::engram_resident::EngramHistoryTable::default(),
            step_engram_overrides: Vec::new(),
            step_received_engram: Vec::new(),
            greedy: GreedyRows::new(crate::hy4f_contract::VOCAB as u32, options.output_rows() as u32).map_err(error)?,
            stage: DeviceBuf::alloc_pinned(options.output_rows() * 8).map_err(error)?,
            draft_greedy: if options.mtp {
                Some((
                    GreedyRows::new(crate::hy4f_contract::VOCAB as u32, options.output_rows() as u32).map_err(error)?,
                    DeviceBuf::alloc_pinned(options.output_rows() * 8).map_err(error)?,
                ))
            } else {
                None
            },
            dfly,
            dfly_pending: None,
            owner,
            actor: thread::current().id(),
            rank: options.rank,
            poisoned: false,
            options,
            resident_free_before_cache: free,
            cache_upper_bound,
            cache_counters,
            torch_reserve: reserve,
            torch_reserved_before_reserve: reserved_before,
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
    pub fn cold_retirement(&self) -> (u64, u64) {
        self.nn.cold_retirement()
    }
    /// The torch cache against its reserve now: the reserve, the allocator's reserved bytes before
    /// it, and its counters (peaks since the startup reset) or the read's status. Reads only.
    pub(crate) fn torch_cache_reading(
        &self,
    ) -> (u64, i64, std::result::Result<super::r5_native_bf16::CacheStats, i32>) {
        (self.torch_reserve, self.torch_reserved_before_reserve, self.cache_counters.read())
    }
    /// This rank's routed expert banks as allocated (the `ready` event's `routed_bank`).
    pub fn routed_bank_bytes(&self) -> crate::r5_native_moe::RoutedBankBytes {
        self.nn.routed_bank_bytes()
    }
    pub fn compact_retirement(&self) -> (u64, u64, u64, u64) {
        self.nn.compact_retirement()
    }
    fn check(&self) -> Result<()> {
        if self.poisoned
            || self.actor != thread::current().id()
            || current_device_index() != i32::from(self.rank)
            || hy4f_kernels::CaptureGuard::active()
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
        )
    }
    /// [`Self::forward`] producing `step_drafts` drafts per output request, at most the
    /// configured count (a shallow step of the adaptive depth produces fewer). Every
    /// rank passes the same count: each further draft is one more collective MTP-only pass.
    /// With DFly the draft pass runs after the commit, before this returns.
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
        self.forward_step(
            epoch,
            requests,
            chunks,
            group_mode,
            output_requests,
            observe_complete_logits,
            next_tokens,
            step_drafts,
            false,
        )
    }
    /// [`Self::forward_drafts`] with DFly's draft pass deferred: when this returns, the step is
    /// committed and its tokens are final, and `Output::drafts` is `None`. [`Self::dfly_pass`]
    /// then drafts for the step's requests that continue; it must run before the next step or
    /// retirement (both are refused until it has). The service streams the step's tokens in
    /// between, so the draft pass is off their latency. Only with DFly.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_deferred(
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
        if self.dfly.is_none() {
            return Err(error("only DFly defers its draft pass"));
        }
        self.forward_step(
            epoch,
            requests,
            chunks,
            group_mode,
            output_requests,
            observe_complete_logits,
            next_tokens,
            step_drafts,
            true,
        )
    }
    /// The deferred DFly draft pass of the last step ([`Self::forward_deferred`]): drafts for
    /// that step's output requests in `wanted` (the ones that continue: neither failed nor
    /// finished by the step); every other output request of the step takes no pass and gets
    /// placeholder drafts, which the service drops. Returns K drafts per output request of the
    /// step, in its output order, as `Output::drafts` holds them.
    pub fn dfly_pass(&mut self, requests: &mut Requests, wanted: &[u32]) -> Result<Vec<Prediction>> {
        let pending = self.dfly_pending.take().ok_or_else(|| error("no deferred draft pass"))?;
        self.check()?;
        if wanted.iter().any(|id| !pending.sources.iter().any(|s| s.0 == *id)) {
            return Err(error("a wanted draft request is not an output request of the step"));
        }
        requests.validate_runtime(
            self.rank,
            self.options.resident_tokens,
            self.options.chunk_rows,
            self.options.active_per_rank,
        )?;
        requests.bind_runtime(self.id)?;
        let excluded: Vec<u32> = pending
            .sources
            .iter()
            .map(|s| s.0)
            .filter(|id| pending.failed.contains(id) || !wanted.contains(id))
            .collect();
        let result = self.dfly_drafts(requests, &pending.sources, &excluded);
        if result.is_err() {
            self.poisoned = true;
            self.nn.poison();
        }
        result
    }
    #[allow(clippy::too_many_arguments)]
    fn forward_step(
        &mut self,
        epoch: u64,
        requests: &mut Requests,
        chunks: &[Chunk<'_>],
        group_mode: crate::serving_batch::CollectiveMode,
        output_requests: &[u32],
        observe_complete_logits: bool,
        next_tokens: &[(u32, u32)],
        step_drafts: u8,
        defer_dfly: bool,
    ) -> Result<Output> {
        if step_drafts == 0 || step_drafts > self.options.mtp_drafts {
            return Err(error("step drafts exceed the configured draft count"));
        }
        if self.dfly_pending.is_some() {
            return Err(error("the last step's deferred draft pass has not run"));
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
            let pooled = self.pooled_step.take();
            self.step_engram_overrides.clear();
            self.step_received_engram.clear();
            let plan = match &pooled {
                None => {
                    if let Some(exchange) = self.exchange.as_mut() {
                        exchange.clear();
                    }
                    requests.plan(chunks, group_mode)?
                }
                Some(step) => {
                    if group_mode != crate::serving_batch::CollectiveMode::Extend {
                        return Err(error("a pooled step is an extend step"));
                    }
                    for f in &step.foreign {
                        let lb = hy4f_kernels::engram_hash::RequestLookback {
                            prev1: (f.prev1 >= 0).then_some(f.prev1),
                            prev2: (f.prev2 >= 0).then_some(f.prev2),
                        };
                        self.step_engram_overrides.push((f.request_id, true, lb));
                    }
                    for &(req_id, prev1, prev2) in &step.received_lookbacks {
                        let lb = hy4f_kernels::engram_hash::RequestLookback {
                            prev1: (prev1 >= 0).then_some(prev1),
                            prev2: (prev2 >= 0).then_some(prev2),
                        };
                        self.step_engram_overrides.push((req_id, false, lb));
                        self.step_received_engram.push((req_id, prev1, prev2));
                    }
                    let foreign: Vec<_> = step
                        .foreign
                        .iter()
                        .map(|f| crate::serving_batch::ForeignInput {
                            request_id: f.request_id,
                            owner: f.owner,
                            slot: f.slot,
                            epoch: f.epoch,
                            start: f.start,
                            token_ids: &f.tokens,
                            region: f.region,
                        })
                        .collect();
                    let plan = requests.plan_pooled(chunks, &foreign, &step.received, self.options.scratch_tokens())?;
                    let exchange = self.exchange_plan(requests, step)?;
                    self.exchange.as_mut().ok_or_else(|| error("a pooled step without pooled prefill"))?.stage_plan(exchange);
                    plan
                }
            };
            host_mark(19, &mut since);
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                self.forward_inner(epoch, &plan, output_requests, observe_complete_logits, next_tokens)
            }))
            .unwrap_or_else(|_| Err(error("native capacity epoch panicked")))
        };
        since = std::time::Instant::now();
        self.drain();
        let result = result.and_then(|(mut output, receipt, mut seconds, engram_commits)| {
            requests.commit(receipt)?;
            for (req_id, prev1, prev2) in std::mem::take(&mut self.step_received_engram) {
                self.seed_engram_history(req_id, prev1, prev2);
            }
            for (req_id, block_tokens, accepted_count) in engram_commits {
                if accepted_count > 0 {
                    self.engram_history.commit_verify(req_id, &block_tokens, accepted_count)?;
                }
            }
            host_mark(26, &mut since);
            if self.dfly.is_some() {
                // DFly: one rank-local draft pass after the commit (no collective, so ranks
                // without outputs skip it); `seconds` are the draft sources. Deferred, it runs
                // in `dfly_pass` once the service has the step's tokens out.
                if step_drafts != self.options.mtp_drafts {
                    return Err(error("DFly drafts the configured count in every step"));
                }
                let failed: Vec<u32> = output.failed.iter().map(|(id, _)| *id).collect();
                if defer_dfly {
                    self.dfly_pending = Some(DflyPending { sources: std::mem::take(&mut seconds), failed });
                } else {
                    let mut since = std::time::Instant::now();
                    output.drafts = Some(self.dfly_drafts(requests, &seconds, &failed)?);
                    host_mark(28, &mut since);
                }
            }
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
    ) -> Result<DraftRows> {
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
    ) -> Result<DraftRows> {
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
        // (or none) replays the graph of its exact row count.
        let graph_key = (true, local.len());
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
            swa: &self.swa,
            dfly: None,
            exchange: None,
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
                    "HY4F_R10B_VERIFY_GRAPH rank={} captured=1 phase=mtp_only rows={} nodes={} h2d={} bytes={}",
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
                let (staged, mut layout) = hy4f_kernels::host::stage_only(move || -> Result<_> {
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
    /// The DFly draft pass after a committed target step: `sources` are the step's output
    /// requests in output order (request, bonus token, head row; `forward_inner`'s
    /// bookkeeping). Every request that is not `excluded` (failed, or finished by the step) and
    /// whose block fits its reservation takes one block of K + 1 rows at its anchor (its new
    /// committed prefix); the others get the bonus token as placeholder drafts (an excluded
    /// request's are dropped, and a request out of room ends). Returns K drafts per source, in
    /// source order.
    fn dfly_drafts(
        &mut self,
        requests: &mut Requests,
        sources: &[SecondDraft],
        excluded: &[u32],
    ) -> Result<Vec<Prediction>> {
        let block = self.dfly.as_ref().map(dfly::Attention::block).ok_or_else(|| error("the drafter is not installed"))?;
        let mut extents = Vec::with_capacity(sources.len());
        for &(request_id, _, _) in sources {
            extents.push((requests.prefix(request_id)?, requests.reserved(request_id)?));
        }
        let active = dfly::drafted_sources(sources, excluded, &extents, block);
        let mut drafted = std::collections::BTreeMap::new();
        if !active.is_empty() {
            let tokens: Vec<Vec<u32>> = active.iter().map(|s| dfly::block_tokens(s.1, block)).collect();
            let chunks: Vec<Chunk<'_>> = active
                .iter()
                .zip(&tokens)
                .map(|(s, tokens)| Chunk { request_id: s.0, tokens, phase: RequestPhase::DraftBlock })
                .collect();
            let result = {
                // Rank-local: the mode only sets the decode-step kernel bounds.
                let plan = requests.plan_drafts(&chunks, crate::serving_batch::CollectiveMode::Decode, 0)?;
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { self.dfly_inner(&plan, &active) }))
                    .unwrap_or_else(|_| Err(error("native DFly draft pass panicked")))
            };
            self.drain();
            if result.is_err() {
                self.nn.dfly_abort();
            }
            for (source, tokens) in active.iter().zip(result?) {
                drafted.insert(source.0, tokens);
            }
        }
        Ok(dfly::draft_outputs(sources, drafted, block - 1)
            .into_iter()
            .map(|(request_id, token_id)| Prediction { request_id, token_id })
            .collect())
    }
    /// The draft pass over `plan` (one K + 1-row draft block per request of `sources`, in
    /// slot order): embedding and fusion, the draft layers (each appending into its KV layer's
    /// cache and attending over the target's snapshot plus its causal block), the final norm,
    /// and the correction and head of every draft slot. Returns each source's drafts, in
    /// `sources` order.
    unsafe fn dfly_inner<D: ArenaDevice>(
        &mut self,
        plan: &PackedBatch<'_, D>,
        sources: &[SecondDraft],
    ) -> Result<Vec<Vec<u32>>> {
        let block = self.dfly.as_ref().map(dfly::Attention::block).ok_or_else(|| error("the drafter is not installed"))?;
        let (order, blocks, ids) = dfly::draft_blocks(plan, usize::from(self.rank), sources, block)?;
        let n = ids.len();
        let width = dfly::index_width(dfly::INDEX_MODE);
        let (meta, slots, lengths) = dfly::index_layout(&blocks, width)?;
        let bonus: Vec<u32> = order.iter().map(|&at| sources[at].1).collect();
        let heads: Vec<u32> = blocks.iter().map(|b| b.source).collect();
        let stream = self.owner.lock().map_err(error)?;
        let local_range = plan.rank_rows()[usize::from(self.rank)].clone();
        let dfly_max_causal = plan.rows()[local_range].iter().map(|r| r.causal_len).max().unwrap_or(0);
        let dfly_graph_eligible = mega_graph_enabled()
            && self.nn.is_mega_moe()
            && self.nn.verify_graph().is_some()
            && !cfg!(feature = "digest")
            && dfly_max_causal <= MEGA_GRAPH_MAX_CONTEXT;
        let dfly_ctx_bucket = if dfly_max_causal <= GRAPH_CONTEXT {
            1u32
        } else {
            dfly_max_causal.next_power_of_two()
        };
        let dfly_key = (3u8, sources.len() | ((dfly_ctx_bucket as usize) << 16));
        let dfly_warmup = if is_primary_dfly_reqs(sources.len()) {
            MEGA_GRAPH_WARMUP_PRIMARY
        } else {
            MEGA_GRAPH_WARMUP_OTHER
        };
        let dfly_mode = if dfly_graph_eligible {
            self.graphs.mode_with(dfly_key, dfly_warmup, MEGA_GRAPH_SHAPES)
        } else {
            GraphMode::Eager
        };
        let drafter = self.dfly.as_mut().ok_or_else(|| error("the drafter is not installed"))?;
        drafter.stage_assemble(&stream, &meta, &slots, &lengths, width)?;
        self.nn.dfly_stage_pass(&stream, &ids, &heads, &bonus)?;
        let mut main = unsafe { self.main.begin_draft(&stream, plan, &dfly::DFLY_KV_LAYERS)? };
        match dfly_mode {
            GraphMode::Eager => {
                drafter.run_assemble(&stream, n, width)?;
                self.nn.dfly_begin_device(&stream, n, sources.len())?;
                for index in 0..dfly::DFLY_LAYERS {
                    let (index_rows, row_lengths) = drafter.rows(index, n, width);
                    unsafe {
                        dfly_layer_pass(
                            &mut self.nn,
                            &mut self.bank,
                            &mut self.decoder,
                            &mut main,
                            &stream,
                            plan,
                            index,
                            (&index_rows, &row_lengths, width),
                        )?
                    };
                }
                self.nn.dfly_final_norm(&stream)?;
                let (greedy, stages) = drafter.greedy();
                self.nn.dfly_heads_device(&stream, greedy, stages)?;
            }
            GraphMode::Captured => {
                let api = self.nn.verify_graph().ok_or_else(|| error("no verify graph library"))?;
                let pool = self.graphs.pool();
                let (nn_ref, bank_ref, dec_ref) = (&mut self.nn, &mut self.bank, &mut self.decoder);
                let main_ref = &mut main;
                let stream_ref = &*stream;
                let requests_n = sources.len();
                let (graph, (), _) = api.capture(i32::from(self.rank), stream_ref, pool, move || {
                    drafter.run_assemble(stream_ref, n, width)?;
                    nn_ref.dfly_begin_device(stream_ref, n, requests_n)?;
                    for index in 0..dfly::DFLY_LAYERS {
                        let (index_rows, row_lengths) = drafter.rows(index, n, width);
                        unsafe {
                            dfly_layer_pass(
                                nn_ref,
                                bank_ref,
                                dec_ref,
                                main_ref,
                                stream_ref,
                                plan,
                                index,
                                (&index_rows, &row_lengths, width),
                            )?
                        };
                    }
                    nn_ref.dfly_final_norm(stream_ref)?;
                    let (greedy, stages) = drafter.greedy();
                    nn_ref.dfly_heads_device(stream_ref, greedy, stages)
                })?;
                eprintln!(
                    "HY4F_MEGA_GRAPH rank={} phase=dfly captured=1 requests={} rows={} nodes={}",
                    self.rank,
                    sources.len(),
                    n,
                    graph.nodes()
                );
                graph.launch()?;
                self.graphs.store_key(dfly_key, Captured { graph, layout: Vec::new(), end: self.nn.host_state() });
            }
            GraphMode::Replayed => {
                let captured = self.graphs.captured_key(dfly_key).ok_or_else(|| error("no captured dfly graph"))?;
                captured.graph.launch()?;
                self.nn.dfly_finish_graph_replay();
                main.settle_draft_layers();
            }
        }
        if sync_kernel_writes(&stream, "capacity DFly draft pass and its greedy keys").is_err() {
            eprintln!("capacity-forward: unknown DFly draft completion; abort with all owners live");
            std::process::abort();
        }
        main.finish()?;
        let drafter = self.dfly.as_mut().ok_or_else(|| error("the drafter is not installed"))?;
        let (greedy, stages) = drafter.greedy();
        // Drafts per sequence (plan order), then back to `sources` order. A non-finite draft
        // row keeps its token: a draft only proposes, the verify decides.
        let mut drafts = vec![Vec::new(); sources.len()];
        for (row, &at) in order.iter().enumerate() {
            drafts[at] = stages
                .iter()
                .map(|stage| match greedy.read_after_sync(stage, row).map_err(error)? {
                    Reduced::Token(id) | Reduced::NonFinite(id) => Ok(id),
                })
                .collect::<Result<Vec<u32>>>()?;
        }
        Ok(drafts)
    }
    unsafe fn forward_inner<D: ArenaDevice>(
        &mut self,
        epoch: u64,
        plan: &PackedBatch<'_, D>,
        output_requests: &[u32],
        observe: bool,
        next_tokens: &[(u32, u32)],
    ) -> Result<(Output, Commit, Vec<SecondDraft>, Vec<(u64, Vec<i32>, usize)>)> {
        let mut since = std::time::Instant::now();
        let rank = usize::from(self.rank);
        let local = plan.rank_rows()[rank].clone();
        if local.len() > self.options.chunk_rows
            || output_requests.len() > self.options.step_requests()
        {
            return Err(error("actual packed rows exceed cold NN capacity"));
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
                .find(|s| s.request_id == *request && s.foreign.is_none())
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
        let drafter = self.options.mtp || self.dfly.is_some();
        if sequences
            .iter()
            .any(|s| s.phase == RequestPhase::Verify && (!drafter || !seen.contains(&s.request_id)))
            || sequences.iter().any(|s| matches!(s.phase, RequestPhase::Draft | RequestPhase::DraftBlock))
            || last.len() > self.options.output_rows()
        {
            return Err(error("a verify request needs a drafter (the MTP layer or DFly) and its output rows"));
        }
        // When every local row is an output row (a verify step), the heads run over the
        // rows in plan order, one widen launch and one fixed graph shape, whatever order the
        // scheduler listed the requests in. `order[i]` is the head row of output row `i`; each
        // row's values are the same in either order.
        let (every_row, head_rows, order) = head_order(&last, local.len());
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
        // The pooled exchange's plan of this step (none: nothing moves), before the first layer.
        if let Some(exchange) = self.exchange.as_mut() {
            exchange.begin_step(&stream)?;
        }
        host_mark(20, &mut since);
        let (start, end) = (2 * self.parity, 2 * self.parity + 1);
        let enqueue_started = std::time::Instant::now();
        let cpu_started = thread_cpu_ns();
        let tokens: Vec<u32> = plan.rows()[local.clone()].iter().map(|r| r.token_id).collect();
        let layer_end = if self.options.mtp { capacity_nn::TRUNK_LAYERS + 1 } else { capacity_nn::TRUNK_LAYERS };
        // A step with verify rows takes the trunk head in one GEMM (P6c1); other steps keep
        // the qualified 8-row calls, so prefill outputs stay bitwise unchanged.
        let verify_step = sequences.iter().any(|s| s.phase == RequestPhase::Verify);
        // P6: the step's pad rows of encoded images, copied over the text embedding.
        let step_vision = std::mem::take(&mut self.step_vision);
        let vision_pieces = if step_vision.is_empty() {
            Vec::new()
        } else {
            let local_sequences = crate::serve_vision::step_sequences(plan, rank);
            let pieces = crate::serve_vision::embedding_pieces(&local_sequences, &step_vision);
            crate::serve_vision::check_pieces(&pieces, local.len())?;
            // Every replaced row is an image pad of its request.
            if pieces.iter().any(|p| tokens[p.dst_row..p.dst_row + p.rows].iter().any(|&t| t != crate::mrope::IMAGE_PAD)) {
                return Err(error("an embedding replacement row is not an image pad"));
            }
            pieces
        };
        let input = StepInputs {
            epoch,
            tokens: &tokens,
            vision: &vision_pieces,
            extend: plan.mode() == crate::serving_batch::CollectiveMode::Extend,
            layer_end,
            verify_step,
            mtp_ids: &mtp_ids,
            mtp_dest: &mtp_dest,
            last: &head_rows,
        };
        // Verify graph: a decode step whose local rows are all verify rows of the bonus row and
        // every draft (or none), every row an output row, every context within the fixed 32K
        // kernel bounds, replays the graph of its exact row count.
        // The key also carries the rows of one request (above bit 16): 32 requests of four
        // rows and 16 requests of eight are different shapes of 128 rows (adaptive depth).
        let verify_span = sequences.first().map_or(0, |s| s.rows.len());
        let graph_key = (false, local.len() | (verify_span << 16));
        let step_sampling = std::mem::take(&mut self.step_sampling);
        let graph_shape = self.options.verify_graph
            && step_sampling.is_empty()
            && vision_pieces.is_empty()
            && plan.mode() == crate::serving_batch::CollectiveMode::Decode
            && (sequences.is_empty() || (2..=1 + usize::from(self.options.mtp_drafts)).contains(&verify_span))
            && sequences.iter().all(|s| s.phase == RequestPhase::Verify && s.rows.len() == verify_span)
            && every_row
            && plan.rows()[local.clone()].iter().all(|r| r.causal_len <= GRAPH_CONTEXT);
        let graph_mode = if graph_shape { self.graphs.mode(graph_key) } else { GraphMode::Eager };
        // DFly: the head rows whose top-k slots the KV layers snapshot (and whose final hidden
        // the head keeps), in head order, staged before the first layer.
        if let Some(drafter) = self.dfly.as_mut() {
            if graph_mode != GraphMode::Eager {
                return Err(error("a DFly step runs eagerly"));
            }
            drafter.stage_rows(&stream, &head_rows)?;
        }
        // Stage SWA [rows, 512] physical window indices + Engram 4-layer relay async H2D prefetch.
        self.swa.stage(&stream, plan, rank)?;
        {
            let mut engram_tokens = vec![0i32; local.len()];
            let mut engram_lookbacks = vec![hy4f_kernels::engram_hash::RequestLookback::default(); local.len()];
            let all_rows = plan.rows();
            for seq in &sequences {
                let is_foreign = seq.foreign.is_some();
                let mut lb = self
                    .step_engram_overrides
                    .iter()
                    .find(|&&(id, f, _)| id == seq.request_id && f == is_foreign)
                    .map(|&(_, _, lb)| lb)
                    .unwrap_or_else(|| self.engram_history.get(u64::from(seq.request_id)));
                for global_row in seq.rows.clone() {
                    let r = global_row - local.start;
                    let tok = all_rows[global_row].token_id as i32;
                    engram_tokens[r] = tok;
                    engram_lookbacks[r] = lb;
                    lb.push(tok);
                }
            }
            self.nn.begin_engram(&stream, &engram_tokens, &engram_lookbacks)?;
        }
        let max_causal = plan.rows()[local.clone()].iter().map(|r| r.causal_len).max().unwrap_or(0);
        let mega_graph_eligible = mega_graph_enabled()
            && !self.options.verify_graph
            && self.nn.is_mega_moe()
            && self.dfly.is_some()
            && self.nn.verify_graph().is_some()
            && self.nn.engram_is_nvlink_p2p()
            && vision_pieces.is_empty()
            && self.exchange.as_ref().is_none_or(|e| !e.is_active())
            && !cfg!(feature = "digest")
            && !self.nn.dump_selects_epoch(epoch)
            && every_row
            && local.len() <= self.options.output_rows()
            && sequences.len() <= crate::serving_dsa::MAX_DSA_SEQUENCES_PER_STEP
            && max_causal <= MEGA_GRAPH_MAX_CONTEXT;
        let (mega_bucket, dsa_graph_pad) = if !mega_graph_eligible || local.is_empty() {
            (0u32, None)
        } else if max_causal <= 2048 {
            (
                1u32,
                Some(serving_dsa::GraphPad {
                    max_groups: local.len(),
                    max_tail: local.len(),
                    kv_page_stride: 32,
                    arena_page_stride: 16,
                    score_bucket: 1,
                }),
            )
        } else {
            let b = max_causal.div_ceil(4).next_power_of_two().max(512);
            (
                b,
                Some(serving_dsa::GraphPad {
                    max_groups: local.len(),
                    max_tail: local.len(),
                    kv_page_stride: (b as usize * 4).div_ceil(64),
                    arena_page_stride: (b as usize).div_ceil(32),
                    score_bucket: b,
                }),
            )
        };
        let mega_key = (2u8, local.len() | ((mega_bucket as usize) << 16));
        let mega_warmup = if is_primary_target_rows(local.len()) {
            MEGA_GRAPH_WARMUP_PRIMARY
        } else {
            MEGA_GRAPH_WARMUP_OTHER
        };
        let mega_mode = if mega_graph_eligible {
            self.graphs.mode_with(mega_key, mega_warmup, MEGA_GRAPH_SHAPES)
        } else {
            GraphMode::Eager
        };
        let (main, dsa, mut logits, reported_graph) = if mega_graph_eligible {
            // All H2D metadata uploads run eagerly on `stream` before graph capture/replay.
            self.nn.stage_tokens(&stream, epoch, &tokens, &vision_pieces, input.extend)?;
            host_mark(21, &mut since);
            let mut main = unsafe { self.main.begin(&stream, plan)? };
            let mut dsa = unsafe { self.dsa.begin_with_graph_pad(&stream, plan, dsa_graph_pad)? };
            host_mark(22, &mut since);
            let logits = match mega_mode {
                GraphMode::Eager => {
                    self.timing[start].record(&stream).map_err(error)?;
                    self.nn.begin_device(&stream, &vision_pieces)?;
                    for layer in 0..capacity_nn::TRUNK_LAYERS {
                        unsafe {
                            layer_pass(
                                &mut self.nn,
                                &mut self.bank,
                                &mut self.decoder,
                                &mut main,
                                &mut dsa,
                                &self.swa,
                                &stream,
                                plan,
                                &local,
                                layer,
                                self.dfly.as_mut(),
                                None,
                            )?
                        };
                    }
                    since = std::time::Instant::now();
                    target_head(&mut self.nn, &mut self.greedy, &self.stage, &stream, &head_rows, false)?
                }
                GraphMode::Captured => {
                    let api = self.nn.verify_graph().ok_or_else(|| error("no verify graph library"))?;
                    let pool = self.graphs.pool();
                    let (nn_ref, bank_ref, dec_ref) = (&mut self.nn, &mut self.bank, &mut self.decoder);
                    let (greedy_ref, stage_ref, swa_ref) = (&mut self.greedy, &self.stage, &self.swa);
                    let mut dfly_ref = self.dfly.as_mut();
                    let (main_ref, dsa_ref) = (&mut main, &mut dsa);
                    let (stream_ref, local_ref, head_ref, vis_ref) = (&*stream, &local, &head_rows, &vision_pieces);
                    let (graph, logits, _) = api.capture(i32::from(self.rank), stream_ref, pool, move || {
                        nn_ref.begin_device(stream_ref, vis_ref)?;
                        for layer in 0..capacity_nn::TRUNK_LAYERS {
                            unsafe {
                                layer_pass(
                                    nn_ref,
                                    bank_ref,
                                    dec_ref,
                                    main_ref,
                                    dsa_ref,
                                    swa_ref,
                                    stream_ref,
                                    plan,
                                    local_ref,
                                    layer,
                                    dfly_ref.as_deref_mut(),
                                    None,
                                )?
                            };
                        }
                        target_head(nn_ref, greedy_ref, stage_ref, stream_ref, head_ref, false)
                    })?;
                    eprintln!(
                        "HY4F_MEGA_GRAPH rank={} phase=target captured=1 rows={} bucket={} nodes={}",
                        self.rank,
                        local.len(),
                        mega_bucket,
                        graph.nodes()
                    );
                    self.timing[start].record(&stream).map_err(error)?;
                    graph.launch()?;
                    self.graphs.store_key(mega_key, Captured { graph, layout: Vec::new(), end: self.nn.host_state() });
                    logits
                }
                GraphMode::Replayed => {
                    let captured = self.graphs.captured_key(mega_key).ok_or_else(|| error("no captured mega graph"))?;
                    let end_state = captured.end;
                    host_mark(29, &mut since);
                    self.timing[start].record(&stream).map_err(error)?;
                    captured.graph.launch()?;
                    host_mark(30, &mut since);
                    let logits = self.nn.finish_mega_graph_replay(local.len(), end_state);
                    for layer in 0..capacity_nn::TRUNK_LAYERS {
                        main.settle_layer(layer)?;
                        dsa.settle_layer(layer)?;
                    }
                    logits
                }
            };
            (main, dsa, logits, mega_mode)
        } else {
            let step_owners = Owners {
                nn: &mut self.nn,
                bank: &mut self.bank,
                decoder: &mut self.decoder,
                greedy: &mut self.greedy,
                stage: &self.stage,
                draft_greedy: &mut self.draft_greedy,
                main: &mut self.main,
                dsa: &mut self.dsa,
                swa: &self.swa,
                // A captured or replayed verify step never carries the drafter (verify graphs need MTP).
                dfly: if graph_mode == GraphMode::Eager { self.dfly.as_mut() } else { None },
                exchange: if graph_mode == GraphMode::Eager { self.exchange.as_mut() } else { None },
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
                        "HY4F_R10B_VERIFY_GRAPH rank={} captured=1 rows={} nodes={} h2d={} bytes={}",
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
                    (main, dsa, logits)
                }
                GraphMode::Replayed => {
                    let captured = self.graphs.captured(graph_key).ok_or_else(|| error("no captured graph"))?;
                    let end_state = captured.end;
                    let Owners { nn, main: main_runtime, dsa: dsa_runtime, .. } = step_owners;
                    main_runtime.settle_staged();
                    dsa_runtime.settle_staged();
                    let (stream_ref, input_ref) = (&*stream, &input);
                    let (staged, mut layout) = hy4f_kernels::host::stage_only(move || -> Result<_> {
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
            if self.draft_greedy.is_none() {
                logits = target_head(&mut self.nn, &mut self.greedy, &self.stage, &stream, &head_rows, false)?;
            }
            (main, dsa, logits, graph_mode)
        };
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
        if let Some(exchange) = self.exchange.as_mut() {
            exchange.end_step(&stream)?;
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
        main.finish()?;
        dsa.finish()?;
        if let Some(exchange) = self.exchange.as_mut() {
            exchange.check_after_sync()?;
        }
        let gpu_ms = self.timing[end].elapsed_ms(&self.timing[start]).map_err(error)?;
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
        // DFly: each output request's draft source, in output order (`seconds` holds them):
        // the bonus token (the last emitted token, at the last accepted row) and that row's
        // head row, whose final hidden and top-k snapshots the draft pass reads.
        let dfly_sources = self.dfly.is_some();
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
                if dfly_sources {
                    seconds.push((request_id, greedy[key], order[key] as u32));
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
                if dfly_sources {
                    let bonus = decision.tokens.last().copied().unwrap_or(greedy[key + accepted]);
                    seconds.push((request_id, bonus, order[key + accepted] as u32));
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
            if dfly_sources {
                seconds.push((request_id, greedy[key + accepted], order[key + accepted] as u32));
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
        // A pooled step's foreign sequences commit nothing here (their owner commits their rows);
        // a local sequence that received rows commits them with its own, from its committed
        // prefix, and so does a local request that only received rows.
        let prefixes = sequences
            .iter()
            .filter(|s| s.foreign.is_none())
            .map(|s| {
                Ok(capacity_requests::PrefixCommit {
                    request_id: s.request_id,
                    slot: s.slot,
                    generation: s.epoch,
                    start: s.committed(),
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
            .chain(plan.received_only().iter().map(|r| {
                Ok(capacity_requests::PrefixCommit {
                    request_id: r.request_id,
                    slot: r.slot,
                    generation: r.epoch,
                    start: r.from,
                    end: r.to,
                })
            }))
            .collect::<Result<Vec<_>>>()?;
        let engram_commits: Vec<(u64, Vec<i32>, usize)> = sequences
            .iter()
            .filter(|s| s.foreign.is_none())
            .map(|s| {
                let block_tokens: Vec<i32> = plan.rows()[s.rows.clone()]
                    .iter()
                    .map(|r| r.token_id as i32)
                    .collect();
                let accepted = committed
                    .get(&s.request_id)
                    .copied()
                    .map(|n| n as usize)
                    .unwrap_or(block_tokens.len());
                (u64::from(s.request_id), block_tokens, accepted)
            })
            .collect();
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
                verify_graph: reported_graph as u8,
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
            engram_commits,
        ))
    }
    /// The sampling requests of the next forward (request id, parameters); the others of
    /// that step stay greedy. A step with none is the measured greedy step.
    pub fn set_step_sampling(&mut self, sampling: Vec<(u32, super::capacity_sampler::StepSampling)>) {
        self.step_sampling = sampling;
    }
    /// The next step's encoded images (P6): after the text embedding, the step's rows that are
    /// pads of these spans are overwritten from the encode cache (`serve_vision`).
    pub fn set_step_vision(&mut self, spans: Vec<crate::serve_vision::VisionSpan>) {
        self.step_vision = spans;
    }
    /// This rank's byte plan of `step`'s exchange: its own prompts in their pages, the others' in
    /// their scratch regions.
    fn exchange_plan(&self, requests: &Requests, step: &PooledStep) -> Result<crate::cp_exchange::RankPlan> {
        let blocks: Vec<Option<&[u32]>> = step
            .places
            .iter()
            .map(|p| match *p {
                PromptPlace::Own(request) => requests.table(request).map(Some),
                _ => Ok(None),
            })
            .collect::<Result<_>>()?;
        let regions: Vec<Option<u32>> =
            step.places.iter().map(|p| if let PromptPlace::Region(r) = *p { Some(r) } else { None }).collect();
        // Every transfer this rank takes part in names a prompt it holds, within its pages or its
        // scratch region.
        let rank = usize::from(self.rank);
        let scratch = self.options.scratch_tokens();
        let held = |t: &crate::cp_exchange::Transfer| {
            let end = u64::from(t.start) + u64::from(t.rows);
            match (step.places.get(t.prompt), blocks.get(t.prompt)) {
                (Some(PromptPlace::Own(_)), Some(Some(b))) => end <= b.len() as u64 * 128,
                (Some(PromptPlace::Region(r)), _) => u64::from(*r) + end <= u64::from(scratch),
                _ => false,
            }
        };
        if step.transfers.iter().any(|t| (t.src == rank || t.dst == rank) && !held(t)) {
            return Err(error("a pooled transfer names a prompt this rank does not hold, or rows beyond its place"));
        }
        let layout = crate::cp_exchange::Layout {
            rank,
            pool_tokens: self.options.resident_tokens,
            blocks: &blocks,
            regions: &regions,
        };
        Ok(crate::cp_exchange::rank_plan(&step.transfers, &layout))
    }
    /// Whether pooled steps run: the switch on and no fallback at the startup bound
    /// ([`StartupFit::FallBack`]); every rank answers the same.
    pub fn pooled_prefill(&self) -> bool {
        self.exchange.is_some()
    }

    /// Debug-only (`cp_runtime::TIMING_ENV`): the last pooled step's exchange time (ms) and layer
    /// count on this rank, taken; none without pooled prefill, without the knob or after a step that
    /// moved nothing here.
    pub fn take_pooled_exchange_timing(&mut self) -> Option<(f64, u32)> {
        self.exchange.as_mut().and_then(|e| e.take_timing())
    }
    /// The next step's pooled part: the next forward step plans its rows with it
    /// (`Requests::plan_pooled`) and runs its exchange in every layer. Refused with pooling off.
    pub fn set_pooled_step(&mut self, step: PooledStep) -> Result<()> {
        if self.exchange.is_none() {
            return Err(error("a pooled step without pooled prefill"));
        }
        self.pooled_step = Some(step);
        Ok(())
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
    /// Seed a prefix-cache hit request's 2-token Engram lookback (`prev1 = prompt[len-1]`,
    /// `prev2 = prompt[len-2]`) so the first post-prefix token hashes identically to uncached prefill.
    pub fn seed_engram_history(&mut self, request_id: u32, prev1: i32, prev2: i32) {
        self.engram_history.remove(u64::from(request_id));
        if prev2 >= 0 {
            self.engram_history.commit_one(u64::from(request_id), prev2);
        }
        if prev1 >= 0 {
            self.engram_history.commit_one(u64::from(request_id), prev1);
        }
    }
    pub fn retire(&mut self, requests: &mut Requests, request_id: u32, seq: u64) -> Result<()> {
        self.check()?;
        if self.dfly_pending.is_some() {
            return Err(error("a retirement before the last step's deferred draft pass"));
        }
        requests.validate_runtime(
            self.rank,
            self.options.resident_tokens,
            self.options.chunk_rows,
            self.options.active_per_rank,
        )?;
        requests.bind_runtime(self.id)?;
        requests.check_retirement(request_id, seq)?;
        self.drain();
        self.engram_history.remove(u64::from(request_id));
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

    /// The startup bound with pooled prefill on: room for the exchange keeps the start as it is;
    /// a rank short of it (this one or another) makes every rank fall back, log why and by how
    /// much, and start, unless the bound is short even without the exchange. Off, the plain check.
    #[test]
    fn a_start_short_of_the_exchange_room_falls_back_to_pooled_prefill_off() {
        // Bytes of the release machine's first pooled start: the bound with the switch on, free
        // memory without the communicator, and the default split's communicator.
        let bound = 55_255_911_428u64;
        let free_without = 56_272_633_852u64;
        let (fixed, default) = (620_838_908u64, 3_305_193_468u64);
        let no_share: Option<fn(u64) -> Result<[u64; 8]>> = None;
        // Off: the plain check, as before.
        assert_eq!(startup_fit(free_without, bound, no_share).unwrap(), StartupFit::Resident);
        let e = startup_fit(bound - 1, bound, no_share).unwrap_err().to_string();
        assert!(e.contains(&format!("NOT_RESIDENT: free={}, cache_upper_bound={bound}", bound - 1)), "{e}");
        // On, room enough on every rank: no fallback; every rank shares 0.
        let free = free_without - fixed;
        let mut asked = None;
        let fit = startup_fit(free, bound, Some(|short: u64| {
            asked = Some(short);
            Ok([short; 8])
        }))
        .unwrap();
        assert_eq!((fit, asked), (StartupFit::Resident, Some(0)));
        // On, this rank short (the default split): every rank falls back and starts.
        let free = free_without - default;
        let short = bound - free;
        assert_eq!(short, 2_288_471_044);
        let fit = startup_fit(free, bound, Some(|s: u64| Ok([s; 8]))).unwrap();
        assert_eq!(fit, StartupFit::FallBack([short; 8]));
        let StartupFit::FallBack(all) = fit else { unreachable!() };
        let line = fell_back(3, free, bound, &all, free_without).unwrap();
        assert_eq!(
            line,
            format!(
                "HY4F_POOLED_PREFILL_FALLBACK rank=3 reason=startup_bound short_bytes={short} short_max={short} \
                 short_ranks=0,1,2,3,4,5,6,7 free={free} cache_upper_bound={bound} free_without_exchange={free_without}"
            )
        );
        // On, only another rank short: this rank falls back too, with its own shortfall 0.
        let mut others = [0u64; 8];
        others[6] = 1_000;
        let fit = startup_fit(free_without - fixed, bound, Some(|_| Ok(others))).unwrap();
        assert_eq!(fit, StartupFit::FallBack(others));
        let line = fell_back(0, free_without - fixed, bound, &others, free_without).unwrap();
        assert!(line.contains(" short_bytes=0 short_max=1000 short_ranks=6 "), "{line}");
        // Short even without the exchange: refused, naming the fallback.
        let e = fell_back(0, free, bound, &all, bound - 1).unwrap_err().to_string();
        assert!(e.contains("NOT_RESIDENT: free=") && e.contains("pooled prefill fallen back"), "{e}");
        // A failed share refuses the start.
        assert!(startup_fit(free, bound, Some(|_| Err(error("ncclSend failed")))).is_err());
    }

    /// After a fallback the ranks agree on the host: the readings before the retire, before and after
    /// the barrier, what came back and the largest shortfall go into one line on every rank; every
    /// rank goes on, or every rank refuses (a shortfall left after every rank retired, a timeout, a
    /// failed rank), and only a rank whose own step failed declares the group failed.
    #[test]
    fn a_start_that_fell_back_goes_on_or_refuses_with_every_rank() {
        use crate::cp_runtime::Missed;
        let bound = 55_255_911_428u64;
        let free = 52_967_440_384u64;
        let short = [2_288_471_044u64; 8];
        // Free memory read twice: before the barrier and after it.
        let reads = |values: [u64; 2]| {
            let mut at = 0;
            move || -> Result<u64> {
                at += 1;
                Ok(values[at - 1])
            }
        };
        // The barrier's words, then the shortfalls'; what this rank sent is kept.
        let meetings = |answers: Vec<std::result::Result<[u64; 8], Missed>>, sent: std::rc::Rc<std::cell::RefCell<Vec<u64>>>| {
            let mut answers = answers.into_iter();
            move |value: u64| {
                sent.borrow_mut().push(value);
                answers.next().unwrap()
            }
        };
        let sent = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        // This rank read early, still short before the barrier, and has room after it: every rank goes on.
        let (early, late) = (free + 1_000_000_000, free + 3_101_687_808);
        let r = agree_after_retire(2, bound, &short, free, Ok(true), reads([early, late]), meetings(vec![Ok([0; 8]), Ok([0; 8])], sent.clone()));
        assert_eq!((r.outcome, r.declare_failed), (Agreed::Continue, false));
        assert_eq!(*sent.borrow(), vec![0, 0]);
        assert_eq!(
            r.record,
            format!(
                "HY4F_POOLED_PREFILL_RETIRE rank=2 outcome=continue cause=fits free_before_retire={free} \
                 free_before_barrier={early} free_after_barrier={late} returned=3101687808 global_short=0 cache_upper_bound={bound}"
            )
        );
        assert!(r.message.starts_with("HY4F_POOLED_PREFILL_FALLBACK rank=2 ") && r.message.ends_with(&format!(" free_without_exchange={late}")), "{}", r.message);
        // Rank 5 still short after every rank retired: every rank refuses, this one with its own room.
        sent.borrow_mut().clear();
        let mut others = [0u64; 8];
        others[5] = 7_000;
        let r = agree_after_retire(2, bound, &short, free, Ok(true), reads([early, late]), meetings(vec![Ok([0; 8]), Ok(others)], sent.clone()));
        assert_eq!((r.outcome, r.declare_failed), (Agreed::Refuse, false));
        assert!(r.record.contains(" outcome=refuse cause=short ") && r.record.contains(" global_short=7000 "), "{}", r.record);
        assert!(r.message.starts_with(&format!("NOT_RESIDENT: free={late}, cache_upper_bound={bound} (")) && r.message.contains("rank(s) 5 "), "{}", r.message);
        // This rank short after the barrier: it sends its shortfall.
        sent.borrow_mut().clear();
        let mut own = [0u64; 8];
        own[2] = bound - early;
        let r = agree_after_retire(2, bound, &short, free, Ok(true), reads([early, early]), meetings(vec![Ok([0; 8]), Ok(own)], sent.clone()));
        assert_eq!((r.outcome, sent.borrow()[1]), (Agreed::Refuse, bound - early));
        // The barrier times out on this rank: refused, it declares the group failed; no later reading.
        let r = agree_after_retire(2, bound, &short, free, Ok(true), reads([early, late]), meetings(vec![Err(Missed::TimedOut)], sent.clone()));
        assert_eq!((r.outcome, r.declare_failed), (Agreed::Timeout, true));
        assert!(r.record.contains(" outcome=timeout cause=retired_timeout ") && r.record.contains(&format!(" free_before_barrier={early} free_after_barrier=none returned=none global_short=none ")), "{}", r.record);
        // Another rank failed during the shortfalls' meeting: refused, without declaring again.
        let r = agree_after_retire(2, bound, &short, free, Ok(true), reads([early, late]), meetings(vec![Ok([0; 8]), Err(Missed::Failed(6))], sent.clone()));
        assert_eq!((r.outcome, r.declare_failed), (Agreed::Refuse, false));
        assert!(r.record.contains(" cause=rank6_failed ") && r.record.contains(" global_short=none "), "{}", r.record);
        // The retire did not finish in time, or failed: no reading, no meeting, the group declared failed.
        let never = |_: u64| -> std::result::Result<[u64; 8], Missed> { panic!("no meeting after a failed retire") };
        let r = agree_after_retire(2, bound, &short, free, Ok(false), reads([early, late]), never);
        assert_eq!((r.outcome, r.declare_failed), (Agreed::Timeout, true));
        assert!(r.record.contains(" cause=retire_timeout free_before_retire=52967440384 free_before_barrier=none "), "{}", r.record);
        let r = agree_after_retire(2, bound, &short, free, Err(error("ncclCommDestroy returned 3")), reads([early, late]), never);
        assert_eq!((r.outcome, r.declare_failed), (Agreed::Refuse, true));
        assert!(r.message.contains("ncclCommDestroy returned 3"), "{}", r.message);
        // No region to meet in (outside the service): refused.
        let r = agree_after_retire(2, bound, &short, free, Ok(true), reads([early, late]), |_| Err(Missed::Error("no region".into())));
        assert_eq!((r.outcome, r.declare_failed), (Agreed::Refuse, true));
        assert!(r.record.contains(" cause=error "), "{}", r.record);
    }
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
    /// The head rows and the output-to-head map: a verify step whose every row is an output
    /// row runs its heads in plan order whatever the output order; otherwise the heads follow
    /// the output order. Either way the head-ordered state of output row `i` (its final hidden,
    /// its DFly top-k snapshots and draft source) is at `order[i]`, the head row of `last[i]`.
    #[test]
    fn head_order_maps_every_output_row_to_its_head_row() {
        // Verify step: two requests of three rows, listed in the other order than planned.
        let last = [3, 4, 5, 0, 1, 2];
        let (every_row, head_rows, order) = head_order(&last, 6);
        assert!(every_row);
        assert_eq!(head_rows, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(order, last.to_vec());
        // A mixed step: a prefill's last row (9) and a decode row (2) among 10 local rows.
        let last = [9, 2];
        let (every_row, head_rows, order) = head_order(&last, 10);
        assert!(!every_row);
        assert_eq!((head_rows.clone(), order.clone()), (vec![9, 2], vec![0, 1]));
        for (i, &row) in last.iter().enumerate() {
            assert_eq!(head_rows[order[i]], row);
        }
        // Every row an output row but not each once: no plan-order heads.
        assert!(!head_order(&[0, 0], 2).0);
        assert_eq!(head_order(&[], 0), (true, vec![], vec![]));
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
            dfly: false,
            batch_invariant: false,
            share_qkv_gate_quant: false,
            static_sparse_decode: false,
            vision_reserve_bytes: 0,
            step_rows: 8192,
            pooled_prefill: false,
        };
        base.validate().unwrap();
        // GLM-5.3's MTP configuration, valid there, is refused by name (P5 builds DFly2).
        let mtp = Options { mtp: true, mtp_drafts: 3, chunk_rows: 4096, ..base }.validate().unwrap_err().to_string();
        assert!(mtp.contains("Hy4f has no MTP layer") && mtp.contains("DFly2"), "{mtp}");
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
                resident_tokens: crate::serving_mla::MAX_POOL_TOKENS + 128,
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
    #[test]
    fn pooled_prefill_adds_the_scratch_region_to_every_kv_allocation() {
        let off = Options {
            rank: 0,
            resident_tokens: 1_007_872,
            chunk_rows: 4096,
            score_bytes: 128 << 20,
            active_per_rank: 32,
            mtp: false,
            mtp_drafts: 3,
            verify_graph: false,
            verify_shared_overlap: false,
            dfly: true,
            batch_invariant: false,
            share_qkv_gate_quant: true,
            static_sparse_decode: true,
            vision_reserve_bytes: 0,
            step_rows: 8192,
            pooled_prefill: false,
        };
        off.validate().unwrap();
        // Off: the allocation is the pool, as before the switch.
        assert_eq!((off.scratch_tokens(), off.cache_tokens()), (0, 1_007_872));
        let scratch = crate::cp_plan::CP_SCRATCH_TOKENS as u32;
        let pool = off.resident_tokens - scratch;
        let on = Options { pooled_prefill: true, resident_tokens: pool, ..off };
        on.validate().unwrap();
        assert_eq!((on.scratch_tokens(), on.cache_tokens()), (scratch, 1_007_872));
        // A pool shrunk by the scratch region takes the same startup bound as the unshrunk pool off.
        let main = |o: Options| serving_mla::required_bytes_fp8_layers(o.cache_tokens(), o.chunk_rows, o.mtp).unwrap() as u64;
        assert_eq!(main(on), main(off));
        assert_eq!(cache_upper_bound(&on, main(on)), cache_upper_bound(&off, main(off)));
        // The allocation stays within the cache's extent.
        assert!(Options { pooled_prefill: true, resident_tokens: crate::serving_mla::MAX_POOL_TOKENS, ..off }.validate().is_err());
        Options { pooled_prefill: true, resident_tokens: crate::serving_mla::MAX_POOL_TOKENS - scratch, ..off }.validate().unwrap();
    }
    /// The startup bound of the served configuration (1M resident tokens, 4096 rows, 512 MiB of
    /// scores): the measured runs' bound (52,657,848,324 B in their ready events) plus the mRoPE step
    /// table and its stage (2 MiB) and the allocations after startup (`lazy_bytes`); with vision on,
    /// plus exactly the vision budget. Those runs had 56,861,851,648 B free before the cache, about
    /// 0.34 GB above the bound with vision before the allocations after startup were counted.
    #[test]
    fn the_startup_bound_counts_the_vision_budget() {
        let served = Options {
            rank: 0,
            resident_tokens: 1_048_576,
            chunk_rows: 4096,
            score_bytes: 536_870_912,
            active_per_rank: 32,
            mtp: false,
            mtp_drafts: 1,
            verify_graph: false,
            verify_shared_overlap: false,
            dfly: false,
            batch_invariant: true,
            share_qkv_gate_quant: false,
            static_sparse_decode: false,
            vision_reserve_bytes: 0,
            step_rows: 8192,
            pooled_prefill: false,
        };
        let main = serving_mla::required_bytes_fp8_layers(served.resident_tokens, served.chunk_rows, false).unwrap() as u64;
        let text = cache_upper_bound(&served, main);
        let budget = crate::serve_vision::VisionBudget::for_largest_image().total();
        let with_vision = cache_upper_bound(&Options { vision_reserve_bytes: budget, ..served }, main);
        assert_eq!(with_vision - text, budget);
        assert_eq!(with_vision, crate::serve_launch::VISION_ON_BOUND_AT_1M);
        let off = cache_upper_bound(&Options { batch_invariant: false, ..served }, main);
        assert_eq!(off - text, lazy_bytes(false) - lazy_bytes(true));
        assert!(crate::serve_launch::MEASURED_FREE_BEFORE_CACHE > with_vision);
    }

    #[test]
    fn the_pool_default_holds_the_vision_bound_with_the_revert_tables_bf16_banks() {
        use crate::serve_launch::{
            resident_tokens_for, round_to_tier, B200X8, B200X8_RESIDENT_TOKENS, EMPTY_CACHE_RETURNED,
            KV_BYTES_PER_TOKEN, KV_POOL_MARGIN, KV_POOL_TIER, MEASURED_FREE_BEFORE_CACHE, VISION_ON_BOUND_AT_1M,
            WORKSPACE_SAVINGS,
        };
        let served = Options {
            rank: 0,
            resident_tokens: 1_048_576,
            chunk_rows: 4096,
            score_bytes: 536_870_912,
            active_per_rank: 32,
            mtp: false,
            mtp_drafts: 1,
            verify_graph: false,
            verify_shared_overlap: false,
            dfly: false,
            batch_invariant: true,
            share_qkv_gate_quant: false,
            static_sparse_decode: false,
            vision_reserve_bytes: crate::serve_vision::VisionBudget::for_largest_image().total(),
            step_rows: 8192,
            pooled_prefill: false,
        };
        let bound = |tokens: u32| {
            let options = Options { resident_tokens: tokens, ..served };
            options.validate().unwrap();
            let main = serving_mla::required_bytes_fp8_layers(tokens, options.chunk_rows, false).unwrap() as u64;
            cache_upper_bound(&options, main)
        };
        assert_eq!(bound(1_048_576), VISION_ON_BOUND_AT_1M);
        assert_eq!(bound(1_048_576) - bound(1_048_576 - 128), 128 * KV_BYTES_PER_TOKEN);
        assert_eq!(KV_BYTES_PER_TOKEN, 576 * 42 + 33 * 12);
        assert_eq!(lazy_bytes(true), 509_607_936);
        assert_eq!(KV_POOL_MARGIN, 128 << 20);
        for (added, freed) in [
            (crate::r5_native_dense::bf16_bank_extra_bytes() as u64, 0),
            (crate::r5_native_dense::bf16_bank_extra_bytes() as u64, WORKSPACE_SAVINGS),
            (0, 0),
            (300_000_000, 0),
        ] {
            let tokens = resident_tokens_for(added, freed);
            let free = MEASURED_FREE_BEFORE_CACHE + freed - added;
            assert!(free - bound(tokens) >= KV_POOL_MARGIN, "added {added} freed {freed}");
            if tokens < crate::serve_launch::MAX_RESIDENT_TOKENS {
                assert!(free < bound(tokens + 128) + KV_POOL_MARGIN, "added {added} freed {freed}: the fewest pages");
            }
        }
        let extra = crate::r5_native_dense::bf16_bank_extra_bytes() as u64;
        let computed = resident_tokens_for(extra, WORKSPACE_SAVINGS + EMPTY_CACHE_RETURNED);
        assert_eq!(B200X8_RESIDENT_TOKENS, round_to_tier(computed, KV_POOL_TIER));
        assert_eq!(B200X8_RESIDENT_TOKENS, crate::serve_launch::MAX_RESIDENT_TOKENS);
        assert_eq!(crate::serve_launch::default_pool(false, 8192), B200X8_RESIDENT_TOKENS);
        assert_eq!(B200X8.resident_tokens, crate::serve_launch::default_pool(B200X8.dfly, B200X8.step_rows));
        assert_eq!(round_to_tier(1_048_576, 65_536), 1_048_576);
        assert_eq!(round_to_tier(1_040_384, 65_536), 983_040);
        assert_eq!(round_to_tier(1_011_968, 128), 1_011_968);
    }

    #[test]
    fn the_workspace_savings_are_the_workspaces_own_sizes() {
        use crate::r5_native_moe::budget;
        let sizes = budget::Geometry::capacity_normal(4096).scratch_bytes();
        assert_eq!((sizes[2], sizes[6], sizes[10]), (213_909_504, 855_638_016, 427_819_008));
        assert_eq!(budget::shared_combine_saving(&sizes), 427_819_008);
        let (union, offsets) = budget::shared_combine_layout(&sizes);
        assert_eq!((union, offsets[2], offsets[6], offsets[10]), (sizes[2] + sizes[6], Some(0), Some(sizes[2]), Some(0)));
        use crate::hy4f_contract::{DENSE_INTERMEDIATE, MOE_INTERMEDIATE};
        use crate::serving_batch::MAX_STEP_ROWS;
        let swiglu = MAX_STEP_ROWS * 2 * DENSE_INTERMEDIATE as usize * 2;
        assert!(sizes[6] >= swiglu);
        assert_eq!(budget::NORMAL_GROUPED, 139_264);
        let placeholder = crate::r5_native_moe::PREFILL_UNUSED_SLOT_BYTES;
        assert!(placeholder <= 2 << 20);
        let slot_14 = budget::NORMAL_GROUPED * MOE_INTERMEDIATE as usize * 2 - (2 << 20);
        let scratch = MAX_STEP_ROWS * (28_672 - crate::r5_native_dense::MAX_N) * 2;
        assert_eq!(budget::shared_combine_saving(&sizes) as u64, crate::serve_launch::COMBINE_SOURCE_SAVING);
        assert_eq!(
            crate::serve_launch::WORKSPACE_SAVINGS,
            (budget::shared_combine_saving(&sizes) + swiglu + slot_14 + scratch) as u64
        );
    }

    #[test]
    fn the_layer_dump_pool_keeps_the_margin_without_the_combine_source() {
        use crate::serve_launch::{
            layer_dump_resident_tokens, resident_tokens_for, round_to_tier, B200X8_RESIDENT_TOKENS,
            COMBINE_SOURCE_SAVING, EMPTY_CACHE_RETURNED, KV_POOL_MARGIN, KV_POOL_TIER, MEASURED_FREE_BEFORE_CACHE,
            WORKSPACE_SAVINGS,
        };
        let served = Options {
            rank: 0,
            resident_tokens: 1_048_576,
            chunk_rows: 4096,
            score_bytes: 536_870_912,
            active_per_rank: 32,
            mtp: false,
            mtp_drafts: 1,
            verify_graph: false,
            verify_shared_overlap: false,
            dfly: false,
            batch_invariant: true,
            share_qkv_gate_quant: false,
            static_sparse_decode: false,
            vision_reserve_bytes: crate::serve_vision::VisionBudget::for_largest_image().total(),
            step_rows: 8192,
            pooled_prefill: false,
        };
        let bound = |tokens: u32| {
            let options = Options { resident_tokens: tokens, ..served };
            options.validate().unwrap();
            let main = serving_mla::required_bytes_fp8_layers(tokens, options.chunk_rows, false).unwrap() as u64;
            cache_upper_bound(&options, main)
        };
        let extra = crate::r5_native_dense::bf16_bank_extra_bytes() as u64;
        let freed = WORKSPACE_SAVINGS - COMBINE_SOURCE_SAVING + EMPTY_CACHE_RETURNED;
        let tokens = layer_dump_resident_tokens();
        assert_eq!(tokens, round_to_tier(resident_tokens_for(extra, freed), KV_POOL_TIER));
        assert!(tokens <= B200X8_RESIDENT_TOKENS && tokens.is_multiple_of(KV_POOL_TIER));
        assert!(MEASURED_FREE_BEFORE_CACHE + freed - extra - bound(tokens) >= KV_POOL_MARGIN);
        assert_eq!(tokens, B200X8_RESIDENT_TOKENS);
        use crate::serve_launch::{layer_dump_resident_tokens_with, DFLY_VERIFY_ROW_BYTES, DFLY_WEIGHT_BYTES};
        let dfly_free = MEASURED_FREE_BEFORE_CACHE + freed - extra - DFLY_WEIGHT_BYTES - DFLY_VERIFY_ROW_BYTES;
        for step_rows in [8192, 16_384] {
            let tokens = layer_dump_resident_tokens_with(true, step_rows);
            for k in 1..=crate::serve_launch::DFLY_DRAFTS as u8 {
                let options = Options { resident_tokens: tokens, dfly: true, mtp_drafts: k, step_rows, ..served };
                options.validate().unwrap();
                let main = serving_mla::required_bytes_fp8_layers(tokens, options.chunk_rows, false).unwrap() as u64;
                assert!(dfly_free - cache_upper_bound(&options, main) >= KV_POOL_MARGIN, "K = {k} step rows {step_rows}");
            }
        }
    }

    /// The torch cache's reserve and the allocations after startup: each reserve is its base plus
    /// the larger of a quarter of it and one 4,096-row chunk's receive tensors, in whole 2 MiB
    /// segments; the bound counts the reserve and the plain allocations, per mode.
    #[test]
    fn the_allocations_after_startup_are_counted_per_mode() {
        assert_eq!(RECEIVE_BYTES_PER_ROW, 6_328);
        assert_eq!(CHUNK_RECEIVE_BYTES, 25_919_488 + 50_331_648);
        let slack = |base: u64| (base * 5 / 4).max(base + CHUNK_RECEIVE_BYTES).div_ceil(2 << 20) * (2 << 20);
        assert_eq!(TORCH_RESERVE_BI_ON, slack(268 << 20));
        assert_eq!(TORCH_RESERVE_BI_OFF, slack(844 << 20));
        assert_eq!((TORCH_RESERVE_BI_ON, TORCH_RESERVE_BI_OFF), (358_612_992, 1_107_296_256));
        assert_eq!(torch_reserve(true), (281_018_368, 358_612_992));
        assert_eq!(torch_reserve(false), (884_998_144, 1_107_296_256));
        assert_eq!((lazy_bytes(true), lazy_bytes(false)), (509_607_936, 1_390_411_776));
        // The small-pool part: eight 1 MiB blocks, four 2 MiB small segments.
        assert_eq!(TORCH_SMALL_RESERVE, 8 * (1 << 20));
        // What the reserve holds: the allocator's growth, at most the reserve.
        assert_eq!(reserve_held(100, 100 + 358_612_992, TORCH_RESERVE_BI_ON), 358_612_992);
        assert_eq!(reserve_held(100, 100 + (400 << 20), TORCH_RESERVE_BI_ON), TORCH_RESERVE_BI_ON);
        assert_eq!(reserve_held(100, 50, TORCH_RESERVE_BI_ON), 0);
        // A failed reserve refuses the start, naming its status.
        assert_eq!(reserve_outcome(Ok((1, 2))).unwrap(), (1, 2));
        let refused = reserve_outcome(Err(-1007)).unwrap_err().to_string();
        assert!(refused.contains("returned -1007") && refused.contains("refused"), "{refused}");
    }

    #[test]
    fn the_headroom_is_what_the_peak_leaves_of_the_reserve() {
        const MIB: i64 = 1 << 20;
        let reserve = TORCH_RESERVE_BI_ON;
        // 64 MiB of live tensors' segments stayed reserved through emptyCache: the peak counts from there.
        let before = 64 * MIB;
        // Right after the reserve and the peak reset: the whole reserve is cached, none of it used past.
        assert_eq!(cache_headroom(reserve, before, before + 342 * MIB), 0);
        // A peak 300 MiB above the level before the reserve leaves 42 MiB.
        assert_eq!(cache_headroom(reserve, before, before + 300 * MIB), 42 * MIB);
        // A peak past the reserve: the headroom is negative by the excess (58 MiB here).
        assert_eq!(cache_headroom(reserve, before, before + 400 * MIB), -58 * MIB);
        // With nothing reserved before, it is reserve - reserved_peak.
        assert_eq!(cache_headroom(TORCH_RESERVE_BI_OFF, 0, 1_000 * MIB), 56 * MIB);
        assert_eq!(cache_headroom(TORCH_RESERVE_BI_OFF, 0, 1_100 * MIB), -44 * MIB);
        // Out-of-range inputs saturate instead of overflowing.
        assert_eq!(cache_headroom(u64::MAX, 0, 0), i64::MAX);
        assert_eq!(cache_headroom(0, i64::MIN, i64::MAX), -i64::MAX);
        // A read every 256 steps: the epochs 256, 512, ...; the first step's epoch is 1.
        assert_eq!(TORCH_CACHE_STATS_EVERY, 256);
        let read: Vec<u64> = (1..=1_024).filter(|e| e % TORCH_CACHE_STATS_EVERY == 0).collect();
        assert_eq!(read, [256, 512, 768, 1_024]);
    }
}
