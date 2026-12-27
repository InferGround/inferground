use super::*;
use crate::{
    pro_paged_kv::{CachePool, Config as KvConfig, PagedKv},
    pro_schedule::{
        Phase, RankBatch, RankCompletion, RankLocalMode, RankLocalStepPlan, SequenceSpan, StepId,
        StepPlan, BIG_VARLEN_PREFILL_ROWS, DP_OWNERS, LONG_VARLEN_PREFILL_ROWS, MAX_PACKED_BF16_PREFILL_ROWS, MAX_SLOTS_PER_OWNER,
        WIDE_PACKED_BF16_PREFILL_ROWS,
    },
    ProPackedArtifact, ProPackedArtifacts, ProPackedAttentionLayer, ProPackedAttentionRank, ProPackedBf16Prefill,
    ProPackedLayerInputs, ProPackedSequence,
};

use super::decode_timing::{DecodePhase, DecodeTiming};
use super::super::{pro_block_attention::{PackedSpanLayout, ProB32Rotary}, pro_crash_diag as crash, pro_padding_dump as dump, pro_parity_trace as trace};
use super::super::pro_prep::ProStepRotaryRows;

const Q_BYTES: usize = 128 * 512 * 2;
const KV_BYTES: usize = 512 * 2;

pub(super) const PAGED_EAGER_ATTENTION: &str = "packed_flashmla_v4_eager";
use super::full_prefill::{FullPrefillBackend, ProFullPrefillArtifacts, BACKEND as FULL_PREFILL_BACKEND};
use crate::pro_schedule::FULL_PREFILL_PROMPT;

pub(super) const BF16_SPARSE_PREFILL: &str = "packed_flashmla_v4_bf16_sparse";

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum B32AttentionMode {
    Batched,
    Verify,
}

impl B32AttentionMode {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Batched => "batched",
            Self::Verify => "verify",
        }
    }
}

pub(super) struct PackedSlotBackend {
    pub(super) runtime: ProPackedAttentionRank,
    pub(super) layers: Vec<ProPackedAttentionLayer>,
    pub(super) slot_limit: usize,
    allocated_prefill_rows: usize,
    pub(super) b32_padding: bool,
    pub(super) bf16_prefill: Option<ProPackedBf16Prefill>,
    /// Long geometry: the BF16 sparse-prefill workspace of the long instance (the long FlashMLA
    /// bridge), which a long step's prefill binds; `None` without the long region.
    pub(super) bf16_prefill_long: Option<ProPackedBf16Prefill>,
    pub(super) full_prefill: Option<FullPrefillBackend>,
    pub(super) b32_attention_finish: Option<B32AttentionMode>,
    pub(super) b32_attention_prepare: Option<B32AttentionMode>,
    pub(super) rank_local_b32_prepare_launches: u64,
    pub(super) rank_local_b32_finish_launches: u64,
    pub(super) graph_raw_state: bool,
    pub(super) graph_raw_tracking: bool,
    pub(super) b32_rotary: [Option<ProB32Rotary>; 2],
    /// R2 D-1b: the NextN block's packed SWA layer (`IG_PRO_NEXTN_PREFILL=1`).
    pub(super) nextn_layer: Option<ProPackedAttentionLayer>,
    /// The host tier's copier (its pinned host pools), built
    /// once and shared by every slot epoch's tree.
    pub(super) host_copier: Option<Arc<crate::pro_l2_backend::cuda::CudaCopier>>,
    /// The host bytes this rank pinned on the first slot epoch (`Some(0)`: every pin failed and
    /// the rank serves without the host tier); later epochs keep it, as the copier's pools do.
    pub(super) host_pinned: Option<u64>,
}

/// Host tier, test only: the tree's device Full-page cap
/// (`IG_PRO_PREFIX_CACHE_DEVICE_PAGES`), which makes a host tier see
/// evictions under light load. Never in an official recipe.
fn device_page_cap() -> Result<Option<usize>> {
    match std::env::var("IG_PRO_PREFIX_CACHE_DEVICE_PAGES") {
        Err(_) => Ok(None),
        Ok(text) => text.parse::<usize>().map(Some)
            .map_err(|_| format!("IG_PRO_PREFIX_CACHE_DEVICE_PAGES is not a page count: {text}").into()),
    }
}

/// The disk tier: `IG_PRO_DISK_CACHE_DIR` (the launcher's
/// `--kv-disk-cache-dir`) and `IG_PRO_DISK_CACHE_BYTES` (the cap on that
/// directory, shared by every worker); `None` without a directory. Every
/// worker reads and writes the directory itself: the data-parallel owners
/// compute the same pages for the same prefix (no pool is split by rank), so
/// a prefix one owner wrote is a hit on any owner, as after a restart, when
/// the router no longer knows which owner served it.
pub(super) fn disk_cache() -> Result<Option<(std::path::PathBuf, u64)>> {
    disk_cache_from(std::env::var("IG_PRO_DISK_CACHE_DIR").ok(), std::env::var("IG_PRO_DISK_CACHE_BYTES").ok())
}

fn disk_cache_from(dir: Option<String>, bytes: Option<String>) -> Result<Option<(std::path::PathBuf, u64)>> {
    let Some(dir) = dir.filter(|dir| !dir.is_empty()) else { return Ok(None) };
    let dir = std::path::PathBuf::from(dir);
    if !dir.is_absolute() {
        return Err(format!("IG_PRO_DISK_CACHE_DIR must be absolute: {}", dir.display()).into());
    }
    let bytes = match bytes {
        None => 0,
        Some(text) => text.parse::<u64>().map_err(|_| format!("IG_PRO_DISK_CACHE_BYTES is not a byte count: {text}"))?,
    };
    Ok(Some((dir, bytes)))
}

/// Host tier: how the serving layer sized it, for the rank's `HOST_TIER` start-up line:
/// `IG_PRO_HOST_CACHE_SOURCE` (`auto` or `user`; `user` when unset), and with `auto` the host's
/// available memory and the model's reserve it was based on (`IG_PRO_HOST_CACHE_AVAILABLE`,
/// `IG_PRO_HOST_CACHE_RESERVE`, bytes).
pub(super) fn host_tier_origin() -> (String, u64, Option<u64>) {
    let bytes = |name: &str| std::env::var(name).ok().and_then(|text| text.trim().parse::<u64>().ok());
    let source = std::env::var("IG_PRO_HOST_CACHE_SOURCE").ok().filter(|text| !text.is_empty()).unwrap_or_else(|| "user".into());
    (source, bytes("IG_PRO_HOST_CACHE_AVAILABLE").unwrap_or(0), bytes("IG_PRO_HOST_CACHE_RESERVE"))
}

/// Host tier: with `IG_PRO_HOST_CACHE=1`, this rank's host-tier bytes (`IG_PRO_HOST_CACHE_BYTES`,
/// its share of `--kv-host-cache-size`); `None` keeps the tree device-only.
pub(super) fn host_cache_bytes() -> Result<Option<u64>> {
    if std::env::var("IG_PRO_HOST_CACHE").as_deref() != Ok("1") {
        return Ok(None);
    }
    match std::env::var("IG_PRO_HOST_CACHE_BYTES") {
        Err(_) => Ok(None),
        Ok(text) => match text.parse::<u64>() {
            Ok(0) => Ok(None),
            Ok(bytes) => Ok(Some(bytes)),
            Err(_) => Err(format!("IG_PRO_HOST_CACHE_BYTES is not a byte count: {text}").into()),
        },
    }
}

impl PackedSlotBackend {
    /// Host tier: the layer roles read off the resident layers (C4: KV
    /// and indexer pages, C128: KV pages, SWA only: neither; the NextN layer
    /// past the main ones) and every cached pool's device view, in the order
    /// `ProCacheSpec::pools` numbers its layers. The host tier needs the B32
    /// raw rings (the C4 state pools).
    /// A host tier of `bytes` for a tree over `pages`: the
    /// pool declarations of this rank's layers, the host page split, and the
    /// shared copier (built on the first epoch).
    /// Disk tier: with `disk` (this rank's directory and byte share) a
    /// disk tier goes behind the host tier.
    pub(super) fn host_tier(
        &mut self, pages: &PagedKv, bytes: u64, disk: Option<(std::path::PathBuf, u64)>,
    ) -> Result<crate::pro_prefix_cache::HostTier> {
        use crate::pro_host_tier::cache_spec::ProCacheSpec;
        use crate::pro_paged_kv::CachePool;
        use inferground_cache::{Anchor, ModelCacheSpec, PoolName, PoolRole};
        let (roles, views) = self.host_tier_views()?;
        let mtp = std::env::var("IG_PRO_NEXTN_MTP").as_deref() == Ok("1");
        let spec = ProCacheSpec::new(roles, mtp);
        // A tree with long-region pages takes the fixed long split (a window per 128 Full pages);
        // the short tree keeps SGLang's ratio over the short region's device pages.
        let split = if pages.long_prefix_cache() {
            spec.host_pages_long(bytes)
        } else {
            let (full, swa) = (u64::from(pages.layout(CachePool::C4).pages), u64::from(pages.layout(CachePool::Swa).pages));
            spec.host_pages(bytes, full, swa)
        };
        let copier = match &self.host_copier {
            Some(copier) => Arc::clone(copier),
            None => {
                let decls = spec.pools();
                let host_pages = |name: PoolName| {
                    let swa_side = decls.iter().find(|decl| decl.name == name).is_some_and(|decl| match decl.role {
                        PoolRole::Primary(inferground_cache::TreeComponent::Swa { .. }) => true,
                        PoolRole::Sidecar(side) => side.anchor == Anchor::Swa,
                        _ => false,
                    });
                    (if swa_side { split.swa } else { split.full }) as u32
                };
                let copier = Arc::new(crate::pro_l2_backend::cuda::CudaCopier::new(&decls, &views, host_pages)?);
                self.host_copier = Some(Arc::clone(&copier));
                copier
            }
        };
        let disk = disk.map(|(dir, bytes)| crate::pro_prefix_cache::DiskTier {
            dir,
            bytes,
            host_io: Arc::clone(&copier) as Arc<dyn inferground_cache::storage::HostPageIo>,
            min_free_bytes: crate::pro_prefix_cache::DISK_MIN_FREE_BYTES,
        });
        Ok(crate::pro_prefix_cache::HostTier {
            spec,
            host_bytes: bytes,
            pages: split,
            copier: crate::pro_l2_backend::AnyCopier::new(copier),
            disk,
        })
    }

    pub(super) fn host_tier_views(
        &self,
    ) -> Result<(crate::pro_host_tier::cache_spec::LayerRoles, Vec<inferground_cache::spec::DevicePoolView>)> {
        use crate::pro_host_tier::cache_spec::{sidecar, LayerRoles};
        use inferground_cache::spec::DevicePoolView;
        use inferground_cache::PoolName;
        let buffers: Vec<_> = self.layers.iter().map(ProPackedAttentionLayer::host_tier_buffers).collect();
        let mut roles = LayerRoles { c4: Vec::new(), c128: Vec::new(), swa_only: Vec::new(), main_layers: buffers.len() as u32 };
        for (layer, b) in buffers.iter().enumerate() {
            match (b.kv, b.index) {
                (Some(_), Some(_)) => roles.c4.push(layer as u32),
                (Some(_), None) => roles.c128.push(layer as u32),
                (None, _) => roles.swa_only.push(layer as u32),
            }
        }
        let view = |name: PoolName, parts: Vec<Option<(u64, u64, u64)>>| -> Result<DevicePoolView> {
            let parts: Vec<(u64, u64, u64)> = parts.into_iter().collect::<Option<_>>()
                .ok_or_else(|| format!("Pro host tier: a {name:?} layer has no buffer (the B32 raw rings must be bound)"))?;
            let (stride, rows) = parts.first().map_or((0, 0), |&(_, stride, rows)| (stride, rows));
            if parts.iter().any(|&(_, s, r)| s != stride || r != rows) {
                return Err(format!("Pro host tier: {name:?} layers differ in geometry").into());
            }
            Ok(DevicePoolView {
                name,
                layer_bases: parts.iter().map(|&(base, _, _)| (base, None)).collect(),
                row_stride_bytes: stride,
                num_rows: rows,
            })
        };
        let at = |layers: &[u32], pick: &dyn Fn(&super::super::pro_packed_attention::HostTierBuffers) -> Option<(u64, u64, u64)>| {
            layers.iter().map(|&layer| pick(&buffers[layer as usize])).collect::<Vec<_>>()
        };
        let mut views = vec![
            view(PoolName::Swa, buffers.iter().map(|b| Some(b.swa)).collect())?,
            view(PoolName::Sidecar(sidecar::C4_KV), at(&roles.c4, &|b| b.kv))?,
            view(PoolName::Sidecar(sidecar::C4_INDEXER), at(&roles.c4, &|b| b.index))?,
            view(PoolName::Sidecar(sidecar::C128_KV), at(&roles.c128, &|b| b.kv))?,
            view(PoolName::Sidecar(sidecar::C4_STATE), at(&roles.c4, &|b| b.state.map(|s| s[0])))?,
            view(PoolName::Sidecar(sidecar::C4_INDEXER_STATE), at(&roles.c4, &|b| b.state.map(|s| s[1])))?,
        ];
        if let Some(nextn) = &self.nextn_layer {
            roles.swa_only.push(roles.main_layers);
            views.push(view(PoolName::Sidecar(sidecar::NEXTN_SWA), vec![Some(nextn.host_tier_buffers().swa)])?);
        }
        Ok((roles, views))
    }
}

pub(super) struct PackedEpoch {
    pub(super) pages: PagedKv,
    pub(super) pending: Option<(Arc<RankLocalStepPlan>, RankCompletion)>,
    /// Prefix cache (`IG_PRO_PREFIX_CACHE=1`): this owner's
    /// prefix-cache tree over `pages`. `None` keeps every path as before.
    pub(super) prefix_cache: Option<crate::pro_prefix_cache::ProPrefixCache>,
    /// Form B: what a finishing request committed, noted by the worker
    /// before its retirement hands the pages to the tree. Shared so the
    /// worker can note it while a B32 episode owns the model.
    pub(super) finished: FinishedSink,
    /// The long prefix cache: whether the long free list holds what every resident's next
    /// [`LONG_ROOM_ROWS`] positions take ([`PackedEpoch::note_long_room`]), as of the last
    /// completed step. Shared so the worker reports it with each completion while a B32 episode
    /// owns the model; always true without the long prefix cache.
    pub(super) long_room: LongRoomFlag,
    /// The KV pages in use ([`kv_pages_used`]) as of the last completed step of a graph or
    /// verify episode, for the worker to report with the completion.
    pub(super) kv_used: KvUsed,
}

/// [`PackedEpoch::kv_used`].
pub type KvUsed = std::sync::Arc<std::sync::atomic::AtomicUsize>;

/// The owner's KV pages in use by requests ([`PagedKv::kv_pages_used`], less what `cache` holds
/// unlocked). A few counter reads.
pub(super) fn kv_pages_used(pages: &PagedKv, cache: Option<&crate::pro_prefix_cache::ProPrefixCache>) -> usize {
    pages.kv_pages_used(cache.map_or(0, |cache| cache.evictable_pages()))
}

/// The long prefix cache: [`PackedEpoch::long_room`].
pub type LongRoomFlag = std::sync::Arc<std::sync::atomic::AtomicBool>;

/// Positions every resident may advance in the next two steps (a verify step takes up to
/// `MTP_VERIFY_LANES`): two, since the serving layer grants a continuation one step ahead of the
/// completion it follows.
pub(super) const LONG_ROOM_ROWS: usize = 2 * crate::pro_schedule::MTP_VERIFY_LANES;

/// The long prefix cache, at each completed step of a graph or verify episode, before the
/// completion is reported: evict until the long free list holds what every
/// resident's next [`LONG_ROOM_ROWS`] positions take, and note in `flag` whether it does. The
/// serving layer continues an episode only while every owner noted room (SGLang checks
/// `check_decode_mem` before each decode batch), so no step of an episode, which runs no eager
/// stage, finds the long region short. Nothing (and no time) without the long prefix cache.
pub(super) fn note_long_room(
    pages: &mut PagedKv, cache: Option<&mut crate::pro_prefix_cache::ProPrefixCache>, flag: &LongRoomFlag,
) -> Result<()> {
    if !pages.long_prefix_cache() {
        return Ok(());
    }
    let Some(cache) = cache else { return Ok(()) };
    let room = cache.long_room(pages, &|pages: &PagedKv| pages.long_growth_need(LONG_ROOM_ROWS))?;
    flag.store(room, std::sync::atomic::Ordering::SeqCst);
    Ok(())
}

/// Prepare the next step of a graph or verify episode: with the long prefix cache, first evict
/// until the long free list holds the long pages it takes (SGLang evicts for an allocation as it
/// allocates). A retirement inside the episode hands its pages to the tree, not to the free
/// lists, so pages the planner counts free may be the tree's. With the prefix cache the step is
/// marked as leaving page-scoped state rows ([`PagedKv::set_page_scoped`]): every step of an
/// episode is a B32 graph replay, which writes them for each position, and an unmarked page could
/// not be hit, so a reply decoded inside an episode would never enter the tree.
pub(super) fn prepare_continuation(
    pages: &mut PagedKv, cache: Option<&mut crate::pro_prefix_cache::ProPrefixCache>, plan: &RankLocalStepPlan,
) -> Result<()> {
    if let Some(cache) = cache.filter(|_| pages.long_prefix_cache()) {
        let spans = &plan.ranks[pages.config().owner].sequences;
        cache.long_room(pages, &|pages: &PagedKv| pages.long_step_need(spans, |_| 0))?;
    }
    pages.prepare(plan)?;
    if pages.prefix_cache() {
        pages.set_page_scoped(plan.id)?;
    }
    Ok(())
}

/// A long-room flag that reports room until a check says otherwise.
pub(super) fn long_room_flag() -> LongRoomFlag {
    std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true))
}

/// Form B: finished requests' committed tokens, keyed by request ordinal.
pub type FinishedSink = std::sync::Arc<std::sync::Mutex<std::collections::HashMap<u64, FinishedTokens>>>;

/// Form B: a finished request's committed tokens (`prompt ++ output`, its
/// committed positions), prompt length and cache namespace.
pub struct FinishedTokens {
    pub tokens: Vec<u32>,
    pub prompt_len: usize,
    pub salt: Option<String>,
}

/// Form B: the worker keeps a prefix-cache tree (off unless asked for). Keys
/// are bigrams when NextN MTP drafts run.
pub(super) fn prefix_cache_requested() -> bool {
    std::env::var("IG_PRO_PREFIX_CACHE").as_deref() == Ok("1")
}

impl PackedEpoch {
    pub(super) fn new(
        owner: usize,
        epoch: u64,
        max_context: usize,
        slot_limit: usize,
        prefill_rows: usize,
    ) -> Result<Self> {
        let pages = PagedKv::new(KvConfig {
            owner,
            epoch,
            slots: slot_limit,
            max_context,
            prefill_tokens_per_owner: prefill_rows,
        })?;
        // Long geometry: the C4 / C128 long region after the short one (IG_PRO_LONG_POOL_PAGES;
        // unset or 0 keeps the page book exactly as before).
        let pages = pages.with_long_region(crate::pro_geometry::long_pool_pages()?)?;
        Ok(Self { pages, pending: None, prefix_cache: None, finished: Default::default(), long_room: long_room_flag(),
                  kv_used: Default::default() })
    }

    /// Note [`kv_pages_used`] for the completion about to be reported.
    pub(super) fn note_kv_used(&self) {
        self.kv_used.store(kv_pages_used(&self.pages, self.prefix_cache.as_ref()), std::sync::atomic::Ordering::SeqCst);
    }

    /// [`note_long_room`] on this epoch's pages.
    pub(super) fn note_long_room(&mut self) -> Result<()> {
        note_long_room(&mut self.pages, self.prefix_cache.as_mut(), &self.long_room)
    }

    /// The long prefix cache, at an eager stage before anything of it is staged: evict until the
    /// long free list holds the long pages the step of `spans` takes (a span opening its slot from
    /// the pages of its prefix-cache hit), and refuse the step ([`LongRoomShort`]) when it still
    /// does not: the serving layer then drops the step and retracts a request on this owner
    /// instead of this worker failing. Nothing (and no time) without the long prefix cache.
    pub(super) fn check_eager_long_room(&mut self, spans: &[crate::pro_schedule::SequenceSpan]) -> Result<()> {
        if !self.pages.long_prefix_cache() {
            return Ok(());
        }
        let Some(cache) = self.prefix_cache.as_mut() else { return Ok(()) };
        // A span opening its slot past 0 starts from its hit's pages; one from 0 declines its hit.
        let adopted: Vec<usize> = spans.iter()
            .map(|span| if span.positions.start == 0 { 0 } else {
                cache.adoption_length(span.request.ordinal) / crate::pro_flashmla_v4::FULL_PAGE_TOKENS
            })
            .collect();
        let adopted_of = |span: &crate::pro_schedule::SequenceSpan| spans.iter().position(|other| other == span)
            .map_or(0, |index| adopted[index]);
        if cache.long_room(&mut self.pages, &|pages: &PagedKv| pages.long_step_need(spans, adopted_of))? {
            return Ok(());
        }
        let pages = &self.pages;
        Err(Box::new(crate::pro_paged_kv::LongRoomShort {
            owner: pages.config().owner,
            requests: spans.iter()
                .filter(|span| pages.long_step_need(std::slice::from_ref(*span), adopted_of) > 0)
                .map(|span| span.request)
                .collect(),
        }))
    }

    /// The prefix cache, at an eager stage before anything of it is staged: evict until the free
    /// lists hold the short-region and SWA pages the step of `spans` takes (a span opening its
    /// slot from the pages of its prefix-cache hit), waiting a bounded time for host
    /// write-throughs in flight, which lock their tree pages until they land and which the
    /// planner's budget does not see. Refuse the step ([`ShortRoomShort`]) when the free lists
    /// still lack them: the serving layer then drops the step and retracts a request on this
    /// owner instead of `prepare` running out and this worker failing. Nothing without the tree.
    ///
    /// [`ShortRoomShort`]: crate::pro_paged_kv::ShortRoomShort
    pub(super) fn check_eager_short_room(&mut self, spans: &[crate::pro_schedule::SequenceSpan]) -> Result<()> {
        let Some(cache) = self.prefix_cache.as_mut() else { return Ok(()) };
        // A span opening its slot past 0 starts from its hit's pages; one from 0 declines its hit.
        let adopted: Vec<usize> = spans.iter()
            .map(|span| if span.positions.start == 0 { 0 } else {
                cache.adoption_length(span.request.ordinal) / crate::pro_flashmla_v4::FULL_PAGE_TOKENS
            })
            .collect();
        let adopted_of = |span: &crate::pro_schedule::SequenceSpan| spans.iter().position(|other| other == span)
            .map_or(0, |index| adopted[index]);
        if cache.short_room(&mut self.pages, &|pages: &PagedKv| pages.short_step_need(spans, adopted_of))? {
            return Ok(());
        }
        let pages = &self.pages;
        Err(Box::new(crate::pro_paged_kv::ShortRoomShort {
            owner: pages.config().owner,
            requests: spans.iter()
                .filter(|span| {
                    let need = pages.short_step_need(std::slice::from_ref(*span), adopted_of);
                    need.swa + need.c4 + need.c128 > 0
                })
                .map(|span| span.request)
                .collect(),
        }))
    }

    /// Retire an exact generation. Form B: with the tree, its pages go to the
    /// tree, finishing a request the worker noted as finished and only
    /// releasing one that was cancelled.
    pub(super) fn retire_request(
        &mut self, request: crate::pro_schedule::RequestId, slot: crate::pro_schedule::SlotId,
    ) -> Result<()> {
        let Some(cache) = self.prefix_cache.as_mut() else {
            return Ok(self.pages.retire(request, slot)?);
        };
        let retired = self.pages.retire_to_tree(request, slot)?;
        let done = self.finished.lock().unwrap_or_else(|e| e.into_inner()).remove(&request.ordinal);
        match done {
            Some(done) => cache.finish(request.ordinal, done.salt.as_deref(), &done.tokens, done.prompt_len, retired, &mut self.pages),
            None => cache.release(request.ordinal, Some(&retired), &mut self.pages),
        }
    }

    /// Prefix cache: release the match of `request`, cancelled before its first prefill step
    /// ran here (its scheduler slot never reached this owner). Nothing with the cache off.
    pub(super) fn release_unstarted(&mut self, request: crate::pro_schedule::RequestId) -> Result<()> {
        match self.prefix_cache.as_mut() {
            Some(cache) => cache.release_unstarted(request.ordinal, &mut self.pages),
            None => Ok(()),
        }
    }

    /// Form B: size the pages for a prefix-cache tree and create it. Call
    /// before [`Self::with_b32_padding`]; a no-op when `enabled` is false.
    /// With a long region and the long prefix cache switch, the tree keeps
    /// long-region pages too ([`PagedKv::with_long_prefix_cache`]).
    pub(super) fn with_prefix_cache(mut self, enabled: bool) -> Result<Self> {
        if enabled {
            self.pages = self.pages.with_prefix_cache()?;
            if self.pages.long_pages() > 0 && crate::pro_geometry::long_prefix_cache() {
                self.pages = self.pages.with_long_prefix_cache()?;
            }
            let bigram = std::env::var("IG_PRO_NEXTN_MTP").as_deref() == Ok("1");
            self.prefix_cache = Some(crate::pro_prefix_cache::ProPrefixCache::new(bigram)?.with_device_page_cap(device_page_cap()?));
        }
        Ok(self)
    }

    /// Host tier: put a host tier behind the tree (after
    /// [`Self::with_prefix_cache`]).
    pub(super) fn with_host_tier(mut self, tier: crate::pro_prefix_cache::HostTier) -> Result<Self> {
        if self.prefix_cache.is_none() {
            return Err("Pro host tier needs the prefix cache (IG_PRO_PREFIX_CACHE=1)".into());
        }
        // With the long prefix cache the tree holds long-region pages too: the copier's views
        // cover the whole arena and a load-back borrows its pages by logical position
        // (`PagedKv::lend_for_load`), so the host tier takes that tree as well.
        let bigram = std::env::var("IG_PRO_NEXTN_MTP").as_deref() == Ok("1");
        self.prefix_cache = Some(crate::pro_prefix_cache::ProPrefixCache::with_host_tier(bigram, tier)?.with_device_page_cap(device_page_cap()?));
        Ok(self)
    }

    pub(super) fn with_b32_padding(mut self, enabled: bool) -> Result<Self> {
        if enabled {
            self.pages = self.pages.with_b32_padding()?;
        }
        Ok(self)
    }
}

impl ProModel {
    /// Provision the explicit packed eager slot path. Legacy calls keep their
    /// original attention backend, including controls run before a slot epoch.
    pub fn enable_packed_slot_attention(
        &mut self,
        frequencies: &Path,
        artifacts: ProPackedArtifacts<'_>,
        reserve: u64,
    ) -> Result<()> {
        self.enable_packed_slot_attention_with_limit(
            frequencies, artifacts, reserve, MAX_SLOTS_PER_OWNER,
        )
    }

    pub fn enable_packed_slot_attention_with_limit(
        &mut self,
        frequencies: &Path,
        artifacts: ProPackedArtifacts<'_>,
        reserve: u64,
        slot_limit: usize,
    ) -> Result<()> {
        self.enable_packed_slot_attention_for_prefill(
            frequencies, artifacts, reserve, slot_limit, self.packed_prefill_rows(slot_limit),
        )
    }

    pub fn enable_packed_slot_attention_for_prefill(
        &mut self,
        frequencies: &Path,
        artifacts: ProPackedArtifacts<'_>,
        reserve: u64,
        slot_limit: usize,
        allocated_prefill_rows: usize,
    ) -> Result<()> {
        self.enable_packed_slot_attention_inner(
            frequencies, artifacts, reserve, slot_limit, allocated_prefill_rows, None, false,
        )
    }

    pub fn enable_full_prefill_attention(
        &mut self,
        frequencies: &Path,
        packed: ProPackedArtifacts<'_>,
        full: ProFullPrefillArtifacts<'_>,
        reserve: u64,
        b32_padding: bool,
    ) -> Result<()> {
        if self.max_context != 9472
            || self.packed_experts.as_ref().map(ProMegaMoeRuntime::max_rows) != Some(8320)
        {
            return Err("SGLang full prefill needs context 9472 and MegaMoE capacity 8320".into());
        }
        self.enable_packed_slot_attention_inner(
            frequencies, packed, reserve, MAX_PLANNER_SLOTS_PER_OWNER,
            FULL_PREFILL_PROMPT, Some(full), b32_padding,
        )
    }

    fn enable_packed_slot_attention_inner(
        &mut self,
        frequencies: &Path,
        artifacts: ProPackedArtifacts<'_>,
        reserve: u64,
        slot_limit: usize,
        allocated_prefill_rows: usize,
        full: Option<ProFullPrefillArtifacts<'_>>,
        b32_padding: bool,
    ) -> Result<()> {
        self.owner.check()?;
        if full.is_none() && allocated_prefill_rows > MAX_PLANNER_SLOTS_PER_OWNER
            && (!matches!(allocated_prefill_rows, MAX_PACKED_BF16_PREFILL_ROWS | WIDE_PACKED_BF16_PREFILL_ROWS)
                || slot_limit != MAX_PLANNER_SLOTS_PER_OWNER
                || !self.packed_experts.as_ref().is_some_and(|runtime| runtime.max_rows() >= allocated_prefill_rows))
        {
            return Err("Pro packed attention page budget requires matching MegaMoE prefill capacity".into());
        }
        let wide_megamoe = slot_limit == MAX_PLANNER_SLOTS_PER_OWNER
            && self.packed_experts.as_ref().is_some_and(|runtime| runtime.max_rows() >= slot_limit);
        if !matches!(slot_limit, MAX_SLOTS_PER_OWNER | PRO_PACKED_MASKED_SLOTS_PER_OWNER) && !wide_megamoe {
            return Err("Pro packed slots require a qualified two, eight, or MegaMoE thirty-two-row capacity".into());
        }
        if !self.healthy || self.slot_epoch.is_some() || self.packed_backend.is_some() {
            return Err("Pro packed attention must be configured before the slot epoch".into());
        }
        let pages = PackedEpoch::new(
            self.rank.rank(), 1, self.max_context, slot_limit, allocated_prefill_rows,
        )?.with_prefix_cache(prefix_cache_requested())?.with_b32_padding(b32_padding)?.pages;
        let rotary = ProRotaryCache::load(&self.source, frequencies, crate::real::static_context(self.max_context))?;
        let long = crate::pro_geometry::long_pool_pages()? > 0;
        let long_artifacts = match (long, &artifacts.long) {
            (true, None) => return Err("IG_PRO_LONG_POOL_PAGES > 0 needs the long packed artifacts".into()),
            _ => artifacts.long.as_ref()
                .map(|long| (long.flash_bridge, long.c4_index, long.c4_nonpaged, long.c128_combine.clone())),
        };
        let mut runtime =
            ProPackedAttentionRank::load(self.rank, self.max_context, reserve, &rotary, artifacts)?;
        // Long geometry: the long instances load after the short ones (the long FlashMLA bridge
        // adopts the operator the short one registered).
        if long {
            let (flash_bridge, c4_index, c4_nonpaged, c128_combine) = long_artifacts.expect("checked above");
            let long_rotary = self.long_rotary.clone()
                .ok_or("IG_PRO_LONG_POOL_PAGES > 0 needs the long frequency tables")?;
            runtime.load_long_geometry(flash_bridge, &long_rotary)?;
            runtime.load_long_c4_index(c4_index)?;
            if crate::real::pro_c4_nonpaged_long::enabled() {
                let c4_nonpaged = c4_nonpaged
                    .ok_or("the long nonpaged indexer needs the long assets' c4_nonpaged entry (IG_PRO_LONG_NONPAGED_INDEXER=0 keeps the paged path)")?;
                runtime.load_long_c4_nonpaged(c4_nonpaged)?;
            }
            // The long C128 layers' indices on the device (this rank thread's cubins).
            if crate::real::pro_packed_attention::c128_device::switch_on() {
                let combine = c128_combine
                    .ok_or("the long C128 device plan needs the long assets' c128_combine entry (IG_PRO_LONG_C128_DEVICE=0 keeps the host plan)")?;
                crate::real::pro_packed_attention::c128_device::install(&self.owner, &combine)?;
            }
        }
        let mut layers = Vec::with_capacity(self.blocks.len());
        for (layer, block) in self.blocks.iter().enumerate() {
            let (norm, rank) = block.attention.packed_swa_norm_source();
            if rank != self.rank {
                return Err("Pro packed attention layer has another rank owner".into());
            }
            layers.push(runtime.allocate_layer(layer, &pages, norm)?);
        }
        let full_prefill = match full {
            Some(artifacts) => Some(FullPrefillBackend::allocate(
                &self.owner, &runtime, &mut self.blocks,
                self.packed_experts.as_mut().ok_or("Full prefill requires MegaMoE")?,
                artifacts, reserve,
            )?),
            None => None,
        };
        let mut backend = PackedSlotBackend {
            runtime,
            layers,
            slot_limit,
            allocated_prefill_rows,
            b32_padding,
            bf16_prefill: None,
            bf16_prefill_long: None,
            full_prefill,
            b32_attention_finish: None,
            b32_attention_prepare: None,
            rank_local_b32_prepare_launches: 0,
            rank_local_b32_finish_launches: 0,
            graph_raw_state: false,
            graph_raw_tracking: false,
            b32_rotary: [None, None],
            nextn_layer: None,
            host_copier: None,
            host_pinned: None,
        };
        if super::nextn::prefill_enabled() {
            let nextn = self.nextn.as_mut().ok_or("IG_PRO_NEXTN_PREFILL=1 requires IG_PRO_NEXTN=1")?;
            Self::attach_nextn_full_prefill(nextn, &mut backend, &pages)?;
        }
        self.packed_backend = Some(backend);
        Ok(())
    }

    /// Allocate raw compressor rings before the first aligned 8K prefill.
    /// The initial graph witness owns a fresh, dedicated packed slot epoch.
    pub fn enable_b32_graph_raw_state(&mut self) -> Result<()> {
        self.allocate_b32_graph_raw_state(false)
    }

    /// Allocate the graph arenas without excluding eager steps. Fresh eager
    /// slots retain unbiased scores for the eventual prepared B32 reseed.
    pub fn enable_b32_eager_reseed(&mut self) -> Result<()> {
        self.allocate_b32_graph_raw_state(true)
    }

    fn allocate_b32_graph_raw_state(&mut self, tracking: bool) -> Result<()> {
        self.owner.check()?;
        if !self.healthy || self.epoch != 0 || self.slot_epoch.is_some() || self.max_context != 9472 {
            return Err("B32 graph raw state requires a fresh 9472-context worker".into());
        }
        let backend = self.packed_backend.as_mut().ok_or("B32 graph needs packed attention")?;
        if backend.graph_raw_state || backend.graph_raw_tracking || backend.full_prefill.is_none()
            || backend.slot_limit != MAX_PLANNER_SLOTS_PER_OWNER || !backend.runtime.full_decode_c4_ready()
            || backend.layers.len() != crate::PRO_LAYERS
        {
            return Err("B32 graph raw state requires exact full prefill and C4 score assets".into());
        }
        let pages = PackedEpoch::new(
            self.rank.rank(), 1, self.max_context, backend.slot_limit, backend.allocated_prefill_rows,
        )?.with_prefix_cache(prefix_cache_requested())?.with_b32_padding(backend.b32_padding)?.pages;
        let roles = super::b32_graph::full_b32_layer_roles(&self.source.config.compress_ratios)?;
        self.healthy = false;
        for (role, cache) in roles.into_iter().zip(&mut backend.layers) {
            match role {
                crate::pro_flashmla_v4::Compression::C4 => cache.enable_c4_b32_raw_capture(&pages)?,
                crate::pro_flashmla_v4::Compression::C128 => cache.enable_c128_b32_raw_capture(&pages)?,
                crate::pro_flashmla_v4::Compression::None => unreachable!("validated main layer roles"),
            }
        }
        if crate::real::pro_compressor::paged_compressor_state() {
            // Paged compressor state: from here on the raw rings are the only compressor
            // state; slots allocated later start paged.
            for block in &mut self.blocks {
                block.attention.enter_paged_compressor_state()?;
                if let Some(attention) = &mut block.secondary_attention {
                    attention.enter_paged_compressor_state()?;
                }
                for attention in block.packed_extra_attention.iter_mut().flatten() {
                    attention.enter_paged_compressor_state()?;
                }
            }
        }
        backend.graph_raw_state = !tracking;
        backend.graph_raw_tracking = tracking;
        self.healthy = true;
        Ok(())
    }

    /// Provision the sparse-prefill workspace once, before admitting slots.
    /// Its dispatcher must reside in the exact DSO already bound for decode.
    pub fn enable_packed_bf16_prefill(&mut self, flash_bridge: ProPackedArtifact<'_>) -> Result<()> {
        self.enable_packed_bf16_prefill_with_rows(flash_bridge, MAX_PLANNER_SLOTS_PER_OWNER)
    }

    pub fn enable_packed_bf16_prefill_with_rows(
        &mut self,
        flash_bridge: ProPackedArtifact<'_>,
        query_cap: usize,
    ) -> Result<()> {
        self.owner.check()?;
        let megamoe = self.packed_experts.as_ref()
            .ok_or("Pro BF16 sparse prefill requires packed MegaMoE before the slot epoch")?;
        if !self.healthy || self.slot_epoch.is_some() {
            return Err("Pro BF16 sparse prefill requires a healthy worker before the slot epoch".into());
        }
        let backend = self.packed_backend.as_mut().ok_or("Pro packed attention is not enabled")?;
        if backend.bf16_prefill.is_some() || backend.full_prefill.is_some() {
            return Err("Pro BF16 sparse prefill was already provisioned".into());
        }
        if query_cap != MAX_PLANNER_SLOTS_PER_OWNER {
            if !matches!(query_cap, MAX_PACKED_BF16_PREFILL_ROWS | WIDE_PACKED_BF16_PREFILL_ROWS)
                || megamoe.max_rows() < query_cap
            {
                return Err("Pro wide BF16 sparse prefill requires matching MegaMoE capacity".into());
            }
            let budget = |prefill_tokens_per_owner| KvConfig {
                owner: self.rank.rank(),
                epoch: 1,
                slots: backend.slot_limit,
                max_context: self.max_context,
                prefill_tokens_per_owner,
            }.page_budget();
            if budget(backend.allocated_prefill_rows)? != budget(query_cap)? {
                return Err("Pro wide BF16 prefill would change the allocated paged KV geometry".into());
            }
        }
        backend.bf16_prefill = Some(backend.runtime.allocate_bf16_prefill_with_rows(
            flash_bridge, backend.slot_limit, query_cap,
        )?);
        backend.bf16_prefill_long = backend.runtime.long_flash_artifact()
            .map(|long| backend.runtime.allocate_bf16_prefill_with_rows(long, backend.slot_limit, query_cap))
            .transpose()?;
        Ok(())
    }

    pub fn enable_variable_full_prefill(&mut self, flash_bridge: ProPackedArtifact<'_>) -> Result<()> {
        self.enable_variable_full_prefill_rows(flash_bridge, MAX_PACKED_BF16_PREFILL_ROWS)
    }

    /// The variable chunks' BF16 sparse-prefill workspace takes `rows`
    /// (128, or 1024: an owner's chunks then share 1024 rows per step; or, varlen 2048,
    /// 2048: an owner's whole spans share 2048 rows per step in one varlen block).
    pub fn enable_variable_full_prefill_rows(&mut self, flash_bridge: ProPackedArtifact<'_>, rows: usize) -> Result<()> {
        use crate::real::pro_packed_attention::varlen;
        self.owner.check()?;
        varlen::check_varlen_switches(varlen::varlen_prefill(), crate::real::pro_compressor::paged_compressor_state(), rows)?;
        let megamoe_rows = self.packed_experts.as_ref().map_or(0, |runtime| runtime.max_rows());
        let backend = self.packed_backend.as_mut().ok_or("Pro variable prefill needs packed attention")?;
        if !self.healthy || self.slot_epoch.is_some() || backend.full_prefill.is_none()
            || backend.allocated_prefill_rows != FULL_PREFILL_PROMPT || backend.bf16_prefill.is_some()
        {
            return Err("Pro variable prefill needs a fresh M8192 packed arena".into());
        }
        if !matches!(rows, MAX_PACKED_BF16_PREFILL_ROWS | WIDE_PACKED_BF16_PREFILL_ROWS | BIG_VARLEN_PREFILL_ROWS)
            || megamoe_rows < rows
        {
            return Err("Pro variable prefill rows need 128, 1024 or 2048 and matching MegaMoE capacity".into());
        }
        // Long prefill blocks (`IG_PRO_LONG_PREFILL_8192`, on unless 0): with the 2048-row
        // block and the long instance loaded, the long instance's workspace takes 8192 rows (the
        // planner reads the same switch); the short instance's keeps 2048.
        let long_rows = (rows == BIG_VARLEN_PREFILL_ROWS && crate::pro_geometry::long_blocks()
            && backend.runtime.long_geometry_loaded())
            .then_some(LONG_VARLEN_PREFILL_ROWS);
        if long_rows.is_some() && megamoe_rows < LONG_VARLEN_PREFILL_ROWS {
            return Err("Pro long prefill blocks need 8192 MegaMoE rows".into());
        }
        if rows == BIG_VARLEN_PREFILL_ROWS {
            // The step metadata kept resident (writer rows, fused C4 K plan, C4 device score)
            // takes the largest block's rows (2048, or 8192 with the long prefill blocks); sized
            // before the reservations below and the C4 combine install.
            varlen::set_block_capacity(long_rows.unwrap_or(rows))?;
            let experts = self.packed_experts.as_mut().ok_or("Pro variable prefill 2048 needs MegaMoE")?;
            // MegaMoE: the 1025..=2048-row calls (and the long blocks' 2049..=8192-row calls) take
            // the tile config of a 1024-row call.
            experts.enable_big_varlen_hint()?;
            if long_rows.is_some() {
                experts.enable_long_varlen_hint()?;
            }
        }
        let backend = self.packed_backend.as_mut().ok_or("Pro variable prefill needs packed attention")?;
        backend.bf16_prefill = Some(backend.runtime.allocate_bf16_prefill_with_rows(
            flash_bridge, backend.slot_limit, rows,
        )?);
        // Item B4: the resident metadata slots exist before any graph capture.
        backend.bf16_prefill.as_ref().ok_or("Pro variable prefill workspace is absent")?.reserve_resident(false)?;
        // Long geometry: a long step's chunks bind the long instance's workspace (the long
        // prefill blocks' 8192 rows when on).
        backend.bf16_prefill_long = backend.runtime.long_flash_artifact()
            .map(|long| backend.runtime.allocate_bf16_prefill_with_rows(long, backend.slot_limit, long_rows.unwrap_or(rows)))
            .transpose()?;
        if let Some(long) = &backend.bf16_prefill_long {
            long.reserve_resident(false)?;
        }
        Ok(())
    }

    /// Varlen prefill (`[scheduler] varlen_prefill`): open one mHC plan per row bucket
    /// (`(rows, artifacts)`, each with its split-K prenorm cubin and fused pre + norm) and
    /// load every layer's attention and FFN norm for them. Needs the variable prefill
    /// workspace; without this call a varlen block keeps the generic HC operators.
    pub fn enable_varlen_mhc(&mut self, buckets: Vec<(usize, crate::ProMhcM8192Artifacts<'_>)>) -> Result<()> {
        self.owner.check()?;
        if !crate::real::pro_packed_attention::varlen::varlen_prefill() {
            return Err("Pro varlen mHC plans need varlen_prefill".into());
        }
        if !self.variable_full_prefill_enabled() || buckets.is_empty() {
            return Err("Pro varlen mHC plans need the variable prefill workspace and at least one bucket".into());
        }
        // Varlen 2048: a 2048-row block runs the 1024 bucket's plan over each 1024-row piece.
        if self.variable_prefill_rows() == BIG_VARLEN_PREFILL_ROWS
            && !buckets.iter().any(|(rows, _)| *rows == WIDE_PACKED_BF16_PREFILL_ROWS)
        {
            return Err("Pro varlen 2048-row blocks need the 1024-row varlen mHC plan".into());
        }
        let plans = buckets.into_iter()
            .map(|(rows, artifacts)| crate::real::pro_mhc_m8192::ProMhcM8192::open_rows(&self.owner, artifacts, rows))
            .collect::<Result<Vec<_>>>()?;
        let norms = self.blocks.iter()
            .map(|block| Ok([block.attention.load_full_prefill_mhc_norm()?, block.ffn.load_full_prefill_mhc_norm()?]))
            .collect::<Result<Vec<_>>>()?;
        let mhc = crate::real::pro_packed_attention::varlen::VarlenMhc::new(plans, norms)?;
        Ok(crate::real::pro_packed_attention::varlen::install_varlen_mhc(mhc)?)
    }

    /// Item B4: open SGLang's sparse prefill index combine for the varlen C4 layers on
    /// this rank thread (`IG_PRO_C4_DEVICE_PLAN`, with varlen prefill and resident metadata).
    pub fn enable_c4_device_plan(&mut self, artifacts: &crate::ProC4CombineArtifacts<'_>) -> Result<()> {
        self.owner.check()?;
        if !crate::real::pro_packed_attention::varlen::resident_meta() {
            return Err("IG_PRO_C4_DEVICE_PLAN needs varlen_prefill, IG_PRO_VARLEN_RESIDENT_META and DS_PRO_R3_PREFILL_NO_DRAIN".into());
        }
        if !self.variable_full_prefill_enabled() {
            return Err("Pro C4 device plan needs the variable prefill workspace".into());
        }
        crate::real::pro_packed_attention::c4_device::install(&self.owner, artifacts)?;
        let backend = self.packed_backend.as_ref().ok_or("Pro C4 device plan needs the variable prefill workspace")?;
        backend.bf16_prefill.as_ref()
            .ok_or("Pro C4 device plan needs the variable prefill workspace")?.reserve_resident(true)?;
        // Long geometry: the long workspace stages a long step's device score metadata.
        if let Some(long) = &backend.bf16_prefill_long {
            long.reserve_resident(true)?;
        }
        Ok(())
    }

    /// Long prefill blocks: the long instance's varlen row capacity (8192) when its workspace
    /// takes the long blocks; `None` otherwise (a long step then keeps the variable rows).
    pub(super) fn long_prefill_rows(&self) -> Option<usize> {
        self.packed_backend.as_ref().and_then(|backend| backend.bf16_prefill_long.as_ref())
            .map(ProPackedBf16Prefill::query_cap)
            .filter(|&rows| rows == LONG_VARLEN_PREFILL_ROWS)
    }

    /// The variable chunks' row capacity per owner and step (V5).
    pub(super) fn variable_prefill_rows(&self) -> usize {
        self.packed_backend.as_ref().and_then(|backend| backend.bf16_prefill.as_ref())
            .map_or(MAX_PACKED_BF16_PREFILL_ROWS, ProPackedBf16Prefill::query_cap)
    }

    pub(super) fn variable_full_prefill_enabled(&self) -> bool {
        self.packed_backend.as_ref().is_some_and(|backend| backend.full_prefill.is_some() && backend.bf16_prefill.is_some())
    }

    pub fn packed_bf16_prefill_backend(&self) -> Option<&'static str> {
        let backend = self.packed_backend.as_ref()?;
        if backend.full_prefill.is_some() {
            Some(FULL_PREFILL_BACKEND)
        } else {
            backend.bf16_prefill.as_ref().map(|_| BF16_SPARSE_PREFILL)
        }
    }

    pub fn enable_b32_attention_finish(&mut self, verify: bool) -> Result<()> {
        self.owner.check()?;
        if !self.healthy || self.slot_epoch.is_some() || self.packed_experts.is_none() {
            return Err("Pro B32 attention finish requires packed MegaMoE before the slot epoch".into());
        }
        let backend = self.packed_backend.as_mut().ok_or("Pro packed attention is not enabled")?;
        if backend.slot_limit != MAX_PLANNER_SLOTS_PER_OWNER || backend.b32_attention_finish.is_some() {
            return Err("Pro B32 attention finish needs 32 slots and one configuration".into());
        }
        backend.b32_attention_finish = Some(if verify { B32AttentionMode::Verify } else { B32AttentionMode::Batched });
        Ok(())
    }

    pub fn b32_attention_finish_mode(&self) -> Option<&'static str> {
        self.packed_backend.as_ref()?.b32_attention_finish.map(B32AttentionMode::name)
    }

    pub fn enable_b32_attention_prepare(&mut self, verify: bool) -> Result<()> {
        self.owner.check()?;
        if !self.healthy || self.slot_epoch.is_some() || self.packed_experts.is_none() {
            return Err("Pro B32 attention prepare requires packed MegaMoE before the slot epoch".into());
        }
        let backend = self.packed_backend.as_mut().ok_or("Pro packed attention is not enabled")?;
        if backend.slot_limit != MAX_PLANNER_SLOTS_PER_OWNER || backend.b32_attention_prepare.is_some() {
            return Err("Pro B32 attention prepare needs 32 slots and one configuration".into());
        }
        backend.b32_attention_prepare = Some(if verify { B32AttentionMode::Verify } else { B32AttentionMode::Batched });
        Ok(())
    }

    pub fn b32_attention_prepare_mode(&self) -> Option<&'static str> {
        self.packed_backend.as_ref()?.b32_attention_prepare.map(B32AttentionMode::name)
    }

    pub fn packed_slot_attention_enabled(&self) -> bool {
        self.packed_backend.is_some()
    }

    pub(super) fn packed_prefill_rows(&self, slots: usize) -> usize {
        let query_cap = match &self.packed_backend {
            Some(backend) if backend.full_prefill.is_some() => FULL_PREFILL_PROMPT,
            Some(backend) => backend.bf16_prefill.as_ref()
                .map_or(MAX_PLANNER_SLOTS_PER_OWNER, ProPackedBf16Prefill::query_cap),
            None => MAX_PLANNER_SLOTS_PER_OWNER,
        };
        self.packed_experts.as_ref()
            .map_or(slots, |runtime| runtime.max_rows().min(query_cap))
    }

    pub fn slot_capacity(&self) -> usize {
        self.packed_backend
            .as_ref()
            .map_or(MAX_SLOTS_PER_OWNER, |packed| packed.slot_limit)
    }
}

/// The worker currently accepts only the common-phase M1-per-request wire
/// shape. Adapt that validated plan to the real rank-local page-book API.
pub(super) fn page_plan(plan: &StepPlan) -> RankLocalStepPlan {
    RankLocalStepPlan {
        id: plan.id,
        mode: match plan.phase {
            Phase::Prefill => RankLocalMode::Prefill,
            Phase::Decode => RankLocalMode::Decode,
        },
        rank_modes: std::array::from_fn(|owner| {
            (!plan.ranks[owner].tokens.is_empty()).then_some(plan.phase)
        }),
        ranks: std::array::from_fn(|owner| RankBatch {
            tokens: plan.ranks[owner].tokens.clone(),
            sequences: plan.ranks[owner].sequences.clone(),
            sampling: plan.ranks[owner].sampling.clone(),
        }),
        global_token_offsets: plan.global_token_offsets,
    }
}

pub(super) fn validate_packed_commit(
    plan: &RankLocalStepPlan,
    local: &RankCompletion,
    done: &[RankCompletion; DP_OWNERS],
) -> Result<()> {
    if done.get(local.owner) != Some(local) {
        return Err("Pro packed commit differs from this rank's drained completion".into());
    }
    for (owner, (receipt, batch)) in done.iter().zip(&plan.ranks).enumerate() {
        if receipt.owner != owner
            || receipt.step != plan.id
            || receipt.sequences.len() != batch.sequences.len()
        {
            return Err("Pro packed commit does not cover the common eight-owner step".into());
        }
        for (sequence, span) in receipt.sequences.iter().zip(&batch.sequences) {
            if sequence.request != span.request
                || sequence.slot != span.slot
                || sequence.positions != span.positions
                || sequence.sampled_token.is_some() != span.sample
                || sequence
                    .sampled_token
                    .is_some_and(|token| !(0..129280).contains(&token))
            {
                return Err("Pro packed commit completion does not match its request span".into());
            }
        }
    }
    Ok(())
}

pub(super) fn pack_rows(owner: &ProOperatorOwner, rows: &[&DeviceBuf], row_bytes: usize) -> Result<DeviceBuf> {
    if rows.is_empty()
        || rows
            .iter()
            .any(|row| row.device() != owner.device || row.is_pinned() || row.bytes() != row_bytes)
    {
        return Err("Pro packed layer input rows differ from their device owner or extent".into());
    }
    let mut output = allocate(owner, rows.len() * row_bytes)?;
    let copied = rows.iter().enumerate().try_for_each(|(row, input)| {
        ig_kernels::copy_d2d_async(&mut output, row * row_bytes, input, 0, row_bytes)
    });
    if let Err(error) = ig_kernels::sync_per_thread() {
        eprintln!("Pro packed layer row copy could not drain: {error}");
        std::process::exit(1);
    }
    copied?;
    Ok(output)
}

pub(super) enum AttendedRows {
    Sequences(Vec<ProBf16Activation>),
    CompactB32(ProBf16Activation),
}

pub(super) fn packed_attend(
    block: &mut Block,
    layer: &mut ProPackedAttentionLayer,
    runtime: &ProPackedAttentionRank,
    context: &ProDeepGemmContext,
    owner: &ProOperatorOwner,
    pages: &PagedKv,
    id: StepId,
    layer_id: usize,
    spans: &[SequenceSpan],
    residual: &[ProBf16Activation],
    bf16_prefill: Option<&mut ProPackedBf16Prefill>,
    witness: &mut Option<Vec<Vec<Value>>>,
    timing: &mut Option<DecodeTiming>,
    finish_mode: Option<B32AttentionMode>,
    finish_proof: &mut Vec<Value>,
    prepare_mode: Option<B32AttentionMode>,
    prepare_proof: &mut Vec<Value>,
    rotary: Option<&ProB32Rotary>,
    // H1: a prefill step's rotary rows, shared by its layers; `None` outside prefill.
    mut step_rotary: Option<&mut ProStepRotaryRows>,
    // H5: the full prefill's query module (the fused head norm + RoPE of varlen prefill).
    full_query: Option<&crate::real::pro_packed_attention::ProPackedFullQuery>,
) -> Result<AttendedRows> {
    if spans.len() != residual.len() {
        return Err("Pro packed attention residual count differs from local requests".into());
    }
    if spans.is_empty() {
        return Ok(AttendedRows::Sequences(Vec::new()));
    }
    let mut slots = [const { None }; MAX_PLANNER_SLOTS_PER_OWNER];
    slots[0] = Some(&mut block.attention);
    if pages.config().slots > MAX_SLOTS_PER_OWNER {
        for (slot, attention) in slots[1..].iter_mut().zip(&mut block.packed_extra_attention) {
            *slot = attention.as_mut();
        }
    } else {
        slots[1] = block.secondary_attention.as_mut();
    }
    let mut owned = spans.iter().map(|span| {
        slots.get_mut(span.slot.index).and_then(Option::take)
            .ok_or("Pro packed request slot is absent or reused in one forward".into())
    }).collect::<Result<Vec<_>>>()?;
    if crate::real::pro_compressor::paged_compressor_state() {
        // Paged compressor state: every eager append of this layer reads and writes the
        // paged raw state; bind each span to it before the prepare advances.
        for (slot, span) in owned.iter_mut().zip(spans) {
            let mapped = pages.span_pages(id, span.request, span.slot)?;
            slot.arm_paged_compression(layer, &mapped, span.positions.clone())?;
        }
    }
    let c4_path = layer.c4_index_path_in(runtime.step_geometry(), pages, id, spans, bf16_prefill.is_some(),
        prepare_mode == Some(B32AttentionMode::Verify))?;
    // A rank's variable prefill spans run the dense chain once
    // over their packed aggregate (`[scheduler] variable_packed_prepare`).
    // Varlen prefill (`[scheduler] varlen_prefill`): every prefill step of the rank
    // takes the packed aggregate, one span included, and the spans' compressor
    // state advances once for all of them. Switch off: no varlen layout is built.
    let varlen = prepare_mode.is_none() && bf16_prefill.is_some()
        && crate::real::pro_packed_attention::varlen::varlen_prefill();
    let span_layout = if varlen {
        let block = crate::real::pro_packed_attention::varlen::VarlenLayout::new(spans)
            .map_err(|refusal| format!("Pro varlen prefill step {}: {refusal}", id.ordinal))?;
        Some(PackedSpanLayout::from_varlen(&block)?)
    } else {
        (prepare_mode.is_none() && bf16_prefill.is_some() && super::slots::variable_packed_prepare())
            .then(|| PackedSpanLayout::new(spans.iter().map(|span| (span.tokens.clone(), span.positions.clone()))))
            .flatten()
    };
    let mut packed_spans = None;
    let (prepared, batched_inputs) = if let Some(layout) = &span_layout {
        if crash::enabled() {
            crash::mark(&format!("step={} layer={layer_id} op=attention_prepare_packed spans={} rows={} bucket={}",
                id.ordinal, spans.len(), layout.total(), layout.rows()));
        }
        crate::real::pro_prefill_marks::restart();
        let mut unshared = ProStepRotaryRows::default();
        let step_rotary = step_rotary.unwrap_or(&mut unshared);
        let batch = ProAttentionRuntime::prepare_packed_spans(
            owned, context, residual, layout, c4_path, varlen, layer_id, step_rotary,
            full_query.map(|query| (query, runtime)),
        )?;
        packed_spans = Some(batch.packed);
        (batch.slots, None)
    } else if let Some(mode) = prepare_mode {
        let positions = spans.iter().map(|span| span.positions.start).collect::<Vec<_>>();
        let batch = ProAttentionRuntime::prepare_decode_b32(
            owned, context, residual, &positions,
            rotary.ok_or("Pro B32 prepare is missing staged rotary rows")?,
            mode == B32AttentionMode::Verify, c4_path,
        )?;
        prepare_proof.extend(batch.proof);
        (batch.slots, Some((batch.packed_query, batch.packed_swa_projection)))
    } else {
        let slots = owned.into_iter().zip(spans).zip(residual).enumerate().map(|(row, ((slot, span), input))| {
            trace::select_row(row);
            if crash::enabled() {
                crash::mark(&format!("step={} layer={layer_id} op=attention_prepare span={row} tokens={} positions={:?}",
                    id.ordinal, span.tokens.len(), span.positions));
            }
            if row == 0 {
                crate::real::pro_prefill_marks::restart();
            }
            let prepared = slot.prepare_packed_rows(
                context, input, span.positions.start, span.positions.len(), c4_path, step_rotary.as_deref_mut(),
            );
            crate::real::pro_prefill_marks::mark("span.prepare");
            prepared
        }).collect::<Result<Vec<_>>>()?;
        (slots, None)
    };
    trace::select_row(0);
    if prepared.iter().zip(spans).any(|(prep, span)| prep.positions() != span.positions) {
        return Err("Pro packed attention prepared cursor differs".into());
    }
    if dump::enabled() && prepare_mode.is_none() {
        // The projections every prefill path shares, per real position.
        for (span, prep) in spans.iter().zip(&prepared) {
            let rows = span.positions.len();
            for (stage, value) in [("query", prep.query()), ("swa_projection", prep.swa_projection())] {
                dump::span_rows(id, layer_id, stage, span, value.buffer(), rows.min(value.rows), value.cols * 2)?;
            }
            if let Some((query, weights)) = prep.c4_index_input() {
                dump::span_rows(id, layer_id, "index_q", span, query.buffer(), rows.min(query.rows), query.cols * 2)?;
                dump::span_rows(id, layer_id, "index_w", span, weights.buffer(), rows.min(weights.rows), weights.cols * 2)?;
            }
            for (stage, row) in [("compressed", prep.compressed()), ("c4_index_write", prep.c4_index_write())] {
                if let Some((first, value)) = row {
                    dump::compressed_rows(id, layer_id, stage, span, first, value.buffer(), value.rows, value.cols * 2)?;
                }
            }
        }
    }

    if crash::enabled() {
        crash::mark(&format!("step={} layer={layer_id} op=attention_prepared stage_c4_index", id.ordinal));
    }
    layer.stage_c4_index(runtime, pages, id, spans, &prepared)?;
    crate::real::pro_prefill_marks::mark("attn.stage_c4");
    if crash::enabled() {
        crash::mark(&format!("step={} layer={layer_id} op=attention_execute bf16={}", id.ordinal, bf16_prefill.is_some()));
    }
    if let Some(workspace) = bf16_prefill {
        DecodeTiming::mark(timing, DecodePhase::AttentionPrepare);
        let output = layer.execute_timed_bf16_chunk(
            runtime, context, pages, id, spans, prepared, workspace, packed_spans,
            |executed| DecodeTiming::mark(timing, if executed {
                DecodePhase::AttentionExecute
            } else {
                DecodePhase::AttentionPlanPack
            }),
        )?;
        DecodeTiming::mark(timing, DecodePhase::AttentionFinish);
        return Ok(AttendedRows::Sequences(output));
    }
    if spans.iter().any(|span| span.tokens.len() > 1) {
        return layer.execute_prepared_chunk(runtime, context, pages, id, spans, prepared)
            .map(AttendedRows::Sequences);
    }
    DecodeTiming::mark(timing, DecodePhase::AttentionPrepare);
    let sequences: Vec<_> = spans
        .iter()
        .zip(&prepared)
        .map(|(span, prep)| ProPackedSequence {
            span,
            c4_selection: prep.c4_selection().map_or(&[], |(ids, _)| ids),
        })
        .collect();
    // R2 E-5: fewer than 32 paged-scored spans take the raw score path.
    if prepared[0].c4_index_input().is_some() && spans.len() != crate::ProPackedAttentionLayer::C4_SCORE_BATCH {
        drop(sequences);
        let output = layer.execute_prepared_chunk(runtime, context, pages, id, spans, prepared)?;
        DecodeTiming::mark(timing, DecodePhase::AttentionFinish);
        return Ok(AttendedRows::Sequences(output));
    }
    let plan = if prepared[0].c4_index_input().is_some() {
        layer.plan_c4_decode(runtime, pages, id, spans, &sequences, &prepared)?
    } else {
        layer.plan(runtime, pages, id, &sequences)?
    };
    trace::row("query", prepared[0].query().buffer(), Q_BYTES, true)?;
    trace::row("swa_projection", prepared[0].swa_projection().buffer(), KV_BYTES, true)?;
    if let Some((_, value)) = prepared[0].compressed() {
        trace::row("compressed_projection", value.buffer(), KV_BYTES, true)?;
    }
    if trace::detailed() {
        let ids: Vec<_> = sequences[0].c4_selection.iter().copied().filter(|&id| id >= 0).collect();
        let bytes = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        trace::host("c4_logical_ids", bytes, json!({"ids":ids}))?;
    }
    let sink = prepared[0].attention_sink();
    if prepared
        .iter()
        .any(|prep| prep.attention_sink().ptr() != sink.ptr())
        || prepared
            .iter()
            .filter(|prep| prep.compressed().is_some())
            .count()
            != plan.compressed_writes().len()
    {
        return Err("Pro packed layer sink owner or compressed write count differs".into());
    }
    let repack = || -> Result<(DeviceBuf, DeviceBuf)> {
        let query = pack_rows(
            owner,
            &prepared
                .iter()
                .map(|prep| prep.query().buffer())
                .collect::<Vec<_>>(),
            Q_BYTES,
        )?;
        let projection = pack_rows(
            owner,
            &prepared
                .iter()
                .map(|prep| prep.swa_projection().buffer())
                .collect::<Vec<_>>(),
            KV_BYTES,
        )?;
        Ok((query, projection))
    };
    let (query, projection) = if let Some((query, projection)) = batched_inputs {
        if prepare_mode == Some(B32AttentionMode::Verify) {
            let (control_query, control_projection) = repack()?;
            for (source, control) in [
                (query.buffer(), &control_query),
                (projection.buffer(), &control_projection),
            ] {
                if source.bytes() != control.bytes() {
                    return Err("Pro B32 direct attention input extent differs".into());
                }
                let mut direct = vec![0; source.bytes()];
                let mut repacked = vec![0; control.bytes()];
                source.read(0, &mut direct)?;
                control.read(0, &mut repacked)?;
                if direct != repacked {
                    return Err("Pro B32 direct attention input differs from packed rows".into());
                }
            }
        }
        (query.data, projection.data)
    } else {
        repack()?
    };
    let compressed_rows = plan
        .compressed_writes()
        .iter()
        .map(|write| {
            let (logical, value) = prepared[write.batch_row]
                .compressed()
                .ok_or("Pro packed compression boundary has no prepared value")?;
            if logical != write.logical_row {
                return Err("Pro packed compressed logical position differs".into());
            }
            Ok(value.buffer())
        })
        .collect::<Result<Vec<_>>>()?;
    let compressed = (!compressed_rows.is_empty())
        .then(|| pack_rows(owner, &compressed_rows, KV_BYTES))
        .transpose()?;
    DecodeTiming::mark(timing, DecodePhase::AttentionPlanPack);
    trace::row("packed_query", &query, Q_BYTES, true)?;
    trace::row("packed_swa_projection", &projection, KV_BYTES, true)?;
    let output = layer.execute(
        runtime,
        &plan,
        ProPackedLayerInputs {
            query_bf16: &query,
            swa_projection_bf16: &projection,
            attention_sink_f32: sink,
            compressed_bf16: compressed.as_ref(),
        },
    )?;
    DecodeTiming::mark(timing, DecodePhase::AttentionExecute);
    trace::row("flashmla_bf16", &output, Q_BYTES, true)?;
    let attended = if let Some(mode) = finish_mode {
        let (values, proof) = crate::ProPackedAttentionPrepared::finish_decode_b32(
            prepared, context, output, rotary.ok_or("Pro B32 finish is missing staged rotary rows")?,
            mode == B32AttentionMode::Verify, runtime.flash_graph_bridge(),
        )?;
        finish_proof.extend(proof);
        AttendedRows::CompactB32(values)
    } else {
        let rows = prepared
            .into_iter()
            .enumerate()
            .map(|(row, prep)| {
                let output = slice_copy(owner, &output, row * Q_BYTES, Q_BYTES)?;
                // The packed launch and slice both drained on this owner stream,
                // and the row comes from the exact prepared request's batch index.
                unsafe { prep.finish_packed(context, output) }
            })
            .collect::<Result<Vec<_>>>()?;
        AttendedRows::Sequences(rows)
    };
    DecodeTiming::mark(timing, DecodePhase::AttentionFinish);
    if let Some(witness) = witness {
        let (swa, extra) = layer.cache_extents()?;
        let layout = plan.layout();
        for (row, span) in spans.iter().enumerate() {
            let reserved = pages.span_pages(id, span.request, span.slot)?;
            let position = span.positions.start;
            witness[row].push(json!({
                "layer":layer_id,
                "position":span.positions.end,
                "swa":swa,"swa_pages":layout.swa.pages,
                "swa_row":reserved.row_id(CachePool::Swa,position)?,
                "swa_window":reserved.swa_window(position)?,
                "extra":extra,"extra_pages":layout.extra.pages,
                "extra_ratio":layout.extra_ratio,
                "extra_row":plan.compressed_writes().iter()
                    .find(|write| write.batch_row == row)
                    .map(|write| write.physical_row)
            }));
        }
    }
    Ok(attended)
}

#[cfg(test)]
mod disk_cache_tests {
    use super::disk_cache_from;

    /// Every worker gets the directory itself and the whole cap (no rank-<r>
    /// subdirectory, no share): a prefix any owner wrote is found by all.
    #[test]
    fn every_worker_shares_the_directory_and_its_whole_cap() {
        let got = disk_cache_from(Some("/srv/kv".into()), Some("274877906944".into())).unwrap();
        assert_eq!(got, Some((std::path::PathBuf::from("/srv/kv"), 274_877_906_944)));
        assert_eq!(disk_cache_from(None, Some("1".into())).unwrap(), None);
        assert_eq!(disk_cache_from(Some(String::new()), None).unwrap(), None);
        assert!(disk_cache_from(Some("kv".into()), None).is_err(), "a relative directory is refused");
        assert!(disk_cache_from(Some("/srv/kv".into()), Some("1G".into())).is_err());
    }
}
