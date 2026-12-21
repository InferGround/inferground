//! One eager rank-local decode forward over independent requests.
#[path = "prefill_batch_forward.rs"]
mod prefill_batch_forward;
pub(super) use prefill_batch_forward::packed_prefill_post_publication_reset_enabled;
pub(super) use prefill_batch_forward::{
    packed_prefill_baseline_enabled, set_r11_yoco_election, yoco_producer_only, OssInstall, OssSnapshot,
    PackedPrefillProgress, PackedPrefillRequest, RequestImage, R11_PLACEHOLDER_REQUEST,
};

#[path = "decode_batch_metadata.rs"]
mod decode_batch_metadata;
#[path = "dspark_feature.rs"]
mod dspark_feature;
#[path = "dspark_draft.rs"]
mod dspark_draft;
pub(in crate::decode40) use dspark_draft::{defer_draft_read, draft_one_upload, DraftRequest, BLOCK as DSPARK_BLOCK, PLACEHOLDER_DRAFT as DSPARK_PLACEHOLDER_DRAFT};
#[path = "decode_batch_graph.rs"]
mod decode_batch_graph;
#[path = "g1024_persistent_cache_observer.rs"]
pub(in crate::decode40) mod g1024_persistent_cache_observer;
#[path = "decode_batch_graph_profile.rs"]
pub(super) mod decode_batch_graph_profile;
pub(in crate::decode40) use decode_batch_graph::GraphLaunchWitness;
use decode_batch_graph_profile::{ReplayDurations, since, start_if};
use decode_batch_metadata::{BatchMetadata, RatioMetadata};

use super::batch_prefill::{prefill_batch_output, PrefillOutput};
use super::decode_batch_trace as first_diff;
use super::decode_native_kv::NativeDecodeKv;
use super::decode_native_sampler::{NativeSampler, PrestagedSamplerInputs, SamplingRow};
use super::*;
use resident_graph::{HistoricalN16Source, HistoricalN512Source, HistoricalReplay, HistoricalSource};
use crate::cudamem;
use crate::layer0::{KvNormRopeArgs, PackedCache, COMPRESS_DIM_FOR_DECODE};
use std::time::Instant;

const PLACEHOLDER_QUERY_INDEX: i32 = 998_244_353;

fn r11_duplicate_negative() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R11_DUPLICATE_NEGATIVE").as_deref() == Ok("1"))
}

/// A host-gap switch (`DS41F_HOSTGAP_*`): on unless set to `0`; any value but `0` and `1` is an
/// error, so a typo cannot silently pick a path.
pub(in crate::decode40) fn switch_default_on(name: &str, value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(other) => Err(format!("{name} must be 0 or 1, got {other:?}")),
    }
}

/// [`switch_default_on`] of the process environment.
pub(in crate::decode40) fn env_switch_default_on(name: &str) -> Result<bool, String> {
    switch_default_on(name, std::env::var(name).ok().as_deref())
}

#[derive(Clone, Copy)]
pub(super) struct BatchDecodeRequest<'a> {
    pub slot: usize,
    /// Prompt and generated prefix, including the token consumed by this step.
    pub ids: &'a [usize],
}

struct BatchSource {
    ratio: usize,
    main: PackedCache,
    index: Buffer,
    /// Four contiguous compressor state blocks per request.
    compressor: Option<Buffer>,
}

struct BatchSelection {
    indices: Buffer,
    lens: Buffer,
}

enum DecodeBatchOutput {
    Logits(Vec<u8>),
    Tokens(Vec<usize>),
    Placeholder,
}

impl DecodeBatchOutput {
    fn logits(self) -> Result<Vec<u8>, String> {
        match self {
            Self::Logits(bytes) => Ok(bytes),
            Self::Tokens(_) | Self::Placeholder => Err("Expected batch logits".into()),
        }
    }
}

struct BatchPosition {
    slot: usize,
    position: usize,
}

pub(super) struct NativeDecodeBatch {
    graph: Option<decode_batch_graph::BatchGraph>,
    /// The verify graphs not in use this step, by context geometry and rows.
    parked_graphs: BTreeMap<(layer0::Geometry, usize), decode_batch_graph::BatchGraph>,
    /// The context geometry `graph` is built for (its metadata tables and index widths).
    graph_geometry: layer0::Geometry,
    /// The EP rank a bucket graph is built for (set by `enable_verify_graph`).
    verify_rank: Option<i32>,
    positions: Vec<Option<usize>>,
    max_context: usize,
    pages_per_slot: usize,
    swa_geo: SwaGeometry,
    swa: Vec<SwaCache>,
    /// One ring per DSpark draft layer (`DS41F_R11_DSPARK_DRAFT=1`), same
    /// geometry and slots as `swa`; empty otherwise.
    draft_swa: Vec<SwaCache>,
    /// The rank's feature-hook state, bound on the first forward.
    dspark: Option<&'static dspark_feature::DsparkFeature>,
    /// The eager draft forward's state, built on the first draft step.
    draft: Option<Box<dspark_draft::DsparkDraft>>,
    /// A launched draft step whose drafts are not yet read back.
    draft_pending: Option<dspark_draft::PendingDraft>,
    sources: BTreeMap<usize, BatchSource>,
    historical: Option<HistoricalBatch>,
    index_rope: Buffer,
    native_kv: Option<NativeDecodeKv>,
    prefill_kernels: Option<std::rc::Rc<super::prefill_batch_kernels::NativePrefillKernels>>,
    prefill_baseline: Option<prefill_batch_forward::PackedPrefillCache>,
    prefill_engram_workers: Option<model40::EngramCheckpointWorkers>,
    /// Step metadata by context geometry and rows (a dual-geometry engine keeps both sets).
    metadata_by_width: BTreeMap<(layer0::Geometry, usize), BatchMetadata>,
    placeholder_mask: Option<Buffer>,
    /// Trailing rows of the current step that duplicate row 0 to fill the graph width.
    duplicate_rows: usize,
    /// Rows of the real graph when it differs from the slot count (verify: 32 x 6).
    graph_rows: Option<usize>,
    failed: bool,
    first_single: Option<(Vec<u8>, first_diff::Trace)>,
    first_trace: Option<Value>,
    /// The paged buffers' physical memory on a long-context tier (`None`: static).
    kv_arena: Option<crate::kv_arena::KvArena>,
    /// The images of requests whose prompts are not yet prefilled, by request.
    request_images: BTreeMap<usize, Vec<prefill_batch_forward::RequestImage>>,
    /// The vision tower's output of each image a later dispatch of its request still needs.
    image_encodings: prefill_batch_forward::ImageEncodings<Buffer>,
    /// Prefix cache (reservation): the cache pages and snapshot slots.
    prefix_cache: Option<PrefixCacheStore>,
}

/// Prefix cache (reservation): pages and snapshot slots the serving layer asks for
/// before it builds the engine that serves requests (`reserve_prefix_cache`), so that they are
/// allocated before the KV arena is sized from the free memory.
static PREFIX_CACHE_RESERVATION: std::sync::Mutex<Option<(usize, usize)>> = std::sync::Mutex::new(None);

/// Prefix cache (interface D): reserve `pages` cache pages of 128 tokens and `state_slots`
/// snapshot slots for the next engine built with more than one slot. The page format is the
/// engine's (each KV source layer's main-KV block and index-K block, the KV arena's layout);
/// a snapshot slot holds the producer layers' SWA rings. `pages == 0 && state_slots == 0` clears it.
#[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
pub(in crate::decode40) fn reserve_prefix_cache(pages: usize, state_slots: usize) {
    *PREFIX_CACHE_RESERVATION.lock().unwrap_or_else(|e| e.into_inner()) =
        (pages != 0 || state_slots != 0).then_some((pages, state_slots));
}

/// Prefix cache (interface D): what the engine allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::decode40) struct PrefixCacheGeometry {
    /// Cache pages of `KV_ALLOCATION_PAGE` (128) tokens.
    pub pages: usize,
    pub state_slots: usize,
    /// Device bytes of one cache page (all source layers' main-KV and index-K blocks).
    pub page_bytes: usize,
    /// Device bytes of one snapshot slot (all producer layers' SWA rings).
    pub state_slot_bytes: usize,
}

/// Prefix cache (interface D): one device buffer per KV source layer for the main-KV pages and
/// one for the index-K pages (`pages` blocks of the slot pages' strides), and one per producer
/// layer for the SWA ring snapshots (`state_slots` blocks of the ring stride).
struct PrefixCacheStore {
    geometry: PrefixCacheGeometry,
    main: BTreeMap<usize, (Buffer, usize)>,
    /// Per source layer the index-K pages and their stride.
    index: BTreeMap<usize, (Buffer, usize)>,
    rings: Vec<Buffer>,
    ring_stride: usize,
    /// Generated tokens (interface E2): per producer layer, one staged ring per engine slot
    /// (`slots` blocks of `ring_stride`), the slot's ring as it stood when its decode crossed a
    /// 128-aligned point (`snapshot_generated`), consumed by `capture_generated`.
    generated: Vec<Buffer>,
    /// The point each slot's staged ring holds, if any.
    generated_point: Vec<Option<usize>>,
}

/// Rows a request may write past its prompt and output (DeepInfer's runtime
/// overhead under nextn 5 and zero-overhead scheduling, `config.py:11-17`).
pub(super) const KV_LOOKAHEAD: usize = 16;

/// `DS41F_KV_ARENA_MAP_PROMPT=1` (off in the engine; `inferground serve` turns it on by default,
/// `[scheduler] kv_arena_map_prompt`): on a KV-arena tier the packed prefill maps
/// a slot's pages for the whole prompt on its first chunk instead of chunk by chunk, so a long
/// prompt's chunks are mapped in a few contiguous runs (one access call each, `KvArena::grow`)
/// and not in one call per producer chunk: a 1M-token prompt made 2,132 access calls, about
/// 9 s of a rank's first 1M request on a traced run. The scheduler admits a request
/// against its whole account (`KvBudget::need`), so mapping the prompt early stays inside it.
pub(super) fn kv_arena_map_prompt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("DS41F_KV_ARENA_MAP_PROMPT").as_deref() {
        Err(_) | Ok("") | Ok("0") => false,
        Ok("1") => true,
        Ok(other) => panic!("DS41F_KV_ARENA_MAP_PROMPT must be 0 or 1, got {other:?}"),
    })
}

/// `DS41F_P3_KV_ARENA` = `1` maps the paged buffers through the KV arena, `0`
/// keeps the static layout; unset uses the arena on a tier longer than the frozen 16384.
/// `DS41F_LONG_DECODE_GRAPH` (dual geometry): long verify steps replay their own graph (default `1`)
/// or run eagerly (`0`).
pub(in crate::decode40) fn long_decode_graph() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS41F_LONG_DECODE_GRAPH").as_deref() != Ok("0"))
}

/// `DS41F_KV_ARENA_EAGER_RECLAIM=1` (diagnostic only, off by default): every decode dispatch
/// first unmaps the KV arena's idle chunks ([`crate::kv_arena::KvArena::reclaim_idle`]), so a
/// retired request's chunks are gone at the next step instead of when the pool runs dry. It makes
/// a read of an unmapped KV page fault at once (with `DS41F_KV_ARENA_PIN=0`, the page-0 padding
/// reads of a free slot 0); it costs a device synchronisation per step that has idle chunks.
fn kv_arena_eager_reclaim() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS41F_KV_ARENA_EAGER_RECLAIM").as_deref() == Ok("1"))
}

fn kv_arena_requested(max_context: usize) -> bool {
    match std::env::var("DS41F_P3_KV_ARENA").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => max_context > layer0::FROZEN_CONTEXT_LIMIT,
    }
}

/// The arena's size in bytes. `DS41F_P3_KV_ARENA_MB` sets it; otherwise every
/// slot's account at full length (`full_bytes`, so the arena admits whatever the static layout
/// would), capped by the free device memory less the allocator pool (`DS41F_ALLOC_POOL_MB`) and
/// 16 GiB for graphs, workspaces and the prefill transients. A dual-geometry engine also keeps
/// the short tier's prefill peak outside the pool ([`short_prefill_reserve_bytes`]): its short
/// dispatches pack the short tier's rows, as on that tier, which the long tier's small packed
/// dispatches never reach.
fn kv_arena_bytes(full_bytes: usize) -> Result<usize, String> {
    if let Ok(text) = std::env::var("DS41F_P3_KV_ARENA_MB") {
        let mb: usize = text.parse().map_err(|_| format!("DS41F_P3_KV_ARENA_MB is not an integer: {text}"))?;
        return Ok(mb << 20);
    }
    let (_, free) = crate::cudamem::mem_info()?;
    let pool = std::env::var("DS41F_ALLOC_POOL_MB").ok().and_then(|text| text.parse::<usize>().ok()).unwrap_or(0) << 20;
    let reserve = pool + (16 << 30) + short_prefill_reserve_bytes()?;
    Ok(full_bytes.min((free as usize).saturating_sub(reserve)))
}

/// `DS41F_LONG_KV_REQUESTS` (dual geometry): full-length requests of the process tier the KV arena
/// holds beside every slot at the short tier's full length; default 1, at least 1 (a request of
/// the whole context must stay admissible).
fn long_kv_requests() -> Result<usize, String> {
    match std::env::var("DS41F_LONG_KV_REQUESTS") {
        Ok(text) => text.parse::<usize>().ok().filter(|&n| n >= 1)
            .ok_or_else(|| format!("DS41F_LONG_KV_REQUESTS must be a positive integer, got {text}")),
        Err(_) => Ok(1),
    }
}

/// `DS41F_SHORT_PREFILL_RESERVE_MB` (dual geometry): device memory the KV arena leaves for the
/// short dispatches' transient prefill peak outside the allocator pool. Default 22528 MiB: the
/// 32K tier's measured peak at 65,536 packed rows (21,656 MiB, the release default's per-GPU
/// margin measurement of 2026-11-27) rounded up to whole GiB. 0 without dual geometry.
fn short_prefill_reserve_bytes() -> Result<usize, String> {
    if !layer0::dual_geometry() {
        return Ok(0);
    }
    let mb = match std::env::var("DS41F_SHORT_PREFILL_RESERVE_MB") {
        Ok(text) => text.parse::<usize>().map_err(|_| format!("DS41F_SHORT_PREFILL_RESERVE_MB is not an integer: {text}"))?,
        Err(_) => 22528,
    };
    Ok(mb << 20)
}

/// The KV arena's chunks for `slots` slots under the account `sizing`. Dual geometry (`short`, the
/// short tier's length): every slot at the short tier's full length plus `long_requests` requests
/// at the process tier's (as DeepSeek-V4-Pro's long region holds one full request by default).
/// Sized for the whole free memory instead, the arena left the short dispatches' prefill too
/// little room: its allocations stalled them (+0.5 s on full dispatches, 8.6 % of the official
/// throughput, measured 12-04), while a 32K-tier-sized arena matched the 32K tier. One geometry:
/// every slot at full length.
fn kv_arena_wanted_chunks(
    sizing: &super::decode_scheduler::KvBudget, slots: usize, short: Option<usize>, long_requests: usize,
) -> usize {
    let full = sizing.need(sizing.max_context);
    match short {
        Some(short) => slots * sizing.need(short) + long_requests * full,
        None => slots * full,
    }
}

/// Bytes of one 128-token allocation page of every paged KV buffer, in the order the KV arena
/// reserves them: per KV source layer its main-KV pages (the packed 288 B rows, or the original
/// CA page), then its index-K pages (`compact_index_k`: [`model40::index_k_page_stride_of`]). The
/// scheduler's KV account (`KvBudget::page_bytes`) and the arena's size use them; a prefix cache
/// page is their sum.
fn kv_page_bytes(geo: &Geo, topo: &Topology, original_ca: bool, compact_index_k: bool) -> Result<Vec<usize>, String> {
    let mut page_bytes = Vec::new();
    for &source in &topo.kv_sources {
        let rows = model40::native_index_k_page_rows(geo.ratio(source))?;
        let main = if original_ca { layer0::ORIGINAL_CA_BLOCK_STRIDE } else { rows * PACKED_KV_BYTES_PER_TOKEN };
        page_bytes.extend([main, model40::index_k_page_stride_of(rows, compact_index_k)]);
    }
    Ok(page_bytes)
}

fn original_batch_index_rope(
    geo: &Geo,
    max_context: usize,
    original_ca: bool,
    native: impl FnOnce(crate::ref_layer0::RopeVariant, usize) -> Result<Option<Buffer>, String>,
) -> Result<Buffer, String> {
    if original_ca {
        if let Some(table) = native(model40::indexer_rope_variant(geo), max_context)? {
            eprintln!("DS41F_R10_BATCH_INDEX_ROPE_SOURCE producer=aten_cuda_yarn rows={max_context} dtype=f32");
            return Ok(table);
        }
    }
    model40::with_indexer_rope_bytes(geo, max_context, |bytes| {
        Buffer::from_bytes(&[max_context, geo.rope_dim], dtype::F32, bytes.to_vec())
    })
}

impl NativeDecodeBatch {
    pub(super) fn new(
        geo: &Geo,
        topo: &Topology,
        slots: usize,
        max_context: usize,
    ) -> Result<Self, String> {
        let nextn = crate::decode40::decode_scheduler::r11_nextn();
        let swa_geo = SwaGeometry::derive(geo, slots, nextn, None, false, 0);
        if !crate::cudamem::device_mode()
            || !(1..=192).contains(&slots)
            || !(3..=native_index_max_context()).contains(&max_context)
            || swa_geo.ring != crate::decode40::decode_scheduler::r11_swa_ring()
            || swa_geo.window != 128
            || geo.head_dim != KV_HEAD_DIM
            || geo.rope_dim != layer0::KV_ROPE_DIM
            || topo.candidate_block_size != 8
            || topo.candidate_topk_blocks != 2048
        {
            return Err(
                "Batched decode requires the fixed DSV41F device and cache geometry".into(),
            );
        }

        let native_kv = if std::env::var("DS41F_R10_NATIVE_DECODE_KV").as_deref() == Ok("1") {
            Some(NativeDecodeKv::load()?)
        } else {
            None
        };
        let original_ca = super::prefill_batch_kernels::original_ca_requested()?;
        if original_ca && (native_kv.is_none()
            || std::env::var("DS41F_R10_BATCH_PACKED_PREFILL").as_deref() != Ok("1"))
        {
            return Err("Original CA pages require packed prefill and the original decode KV store".into());
        }
        let pages_per_slot = max_context.div_ceil(layer0::KV_ALLOCATION_PAGE);
        let pages = slots * pages_per_slot;
        // Prefix cache (interface D): allocated first, so the arena below is sized around it.
        let reservation = *PREFIX_CACHE_RESERVATION.lock().unwrap_or_else(|e| e.into_inner());
        let prefix_cache = match reservation.filter(|_| slots > 1) {
            Some((cache_pages, state_slots)) => {
                let mut main = BTreeMap::new();
                let mut index = BTreeMap::new();
                let mut page_bytes = 0;
                for &source in &topo.kv_sources {
                    let ratio = geo.ratio(source);
                    let rows = model40::native_index_k_page_rows(ratio)?;
                    let index_stride = model40::native_index_k_page_stride(rows);
                    let probe = if original_ca {
                        PackedCache::for_rows_original_ca(geo, ratio, rows)?
                    } else {
                        PackedCache::for_rows(geo, ratio, rows)?
                    };
                    let stride = probe.block_stride;
                    page_bytes += stride + index_stride;
                    main.insert(source, (crate::allocpool::outside_slots(|| Buffer::zeros(&[cache_pages.max(1) * stride], dtype::U8)), stride));
                    index.insert(source, (crate::allocpool::outside_slots(|| Buffer::zeros(&[cache_pages.max(1) * index_stride], dtype::U8)), index_stride));
                }
                let producers = super::decode_scheduler::YOCO_BOUNDARY_LAYER;
                let ring_stride = swa_geo.block_stride;
                let rings = (0..producers)
                    .map(|_| crate::allocpool::outside_slots(|| Buffer::zeros(&[state_slots.max(1) * ring_stride], dtype::U8)))
                    .collect();
                let geometry = PrefixCacheGeometry {
                    pages: cache_pages, state_slots, page_bytes, state_slot_bytes: producers * ring_stride,
                };
                let generated = (0..producers)
                    .map(|_| crate::allocpool::outside_slots(|| Buffer::zeros(&[slots * ring_stride], dtype::U8)))
                    .collect();
                eprintln!("DS41F-PREFIX-CACHE pages={cache_pages} state_slots={state_slots} page_bytes={page_bytes} \
                           state_slot_bytes={} total_gib={:.2} index_k_compact={}", geometry.state_slot_bytes,
                          (cache_pages * page_bytes + state_slots * geometry.state_slot_bytes) as f64 / f64::from(1u32 << 30),
                          u8::from(model40::native_index_k_compact()));
                Some(PrefixCacheStore { geometry, main, index, rings, ring_stride, generated, generated_point: vec![None; slots] })
            }
            None => None,
        };
        // The engine that serves the requests (not a one-slot copy or placeholder)
        // maps its paged buffers through the arena on a long-context tier.
        let mut kv_arena = if slots > 1 && crate::cudamem::device_mode() && kv_arena_requested(max_context) {
            let compact = model40::native_index_k_compact();
            let page_bytes = kv_page_bytes(geo, topo, original_ca, compact)?;
            let page_sum: usize = page_bytes.iter().sum();
            let chunk = crate::kv_arena::KvArena::granularity()?;
            let static_bytes = pages * page_sum;
            // The scheduler's account of one full-length request (`KvBudget::need`).
            let account = super::decode_scheduler::KvBudget {
                chunk_bytes: chunk, page_bytes, chunks: 0, lookahead: KV_LOOKAHEAD, max_context,
            };
            let full = account.need(max_context);
            // The arena's size is the interleaved layout's account of these requests, so compact
            // index-K pages keep the arena's memory and hold more tokens in it.
            let sizing = super::decode_scheduler::KvBudget {
                page_bytes: kv_page_bytes(geo, topo, original_ca, false)?, ..account
            };
            let wanted = kv_arena_wanted_chunks(
                &sizing, slots, layer0::dual_geometry().then(|| layer0::Geometry::Short.tier().max_model_len),
                long_kv_requests()?,
            );
            let chunks = kv_arena_bytes(wanted * chunk)? / chunk;
            let arena = crate::kv_arena::KvArena::new(chunk, chunks, slots, pages_per_slot)?;
            eprintln!("DS41F-KV-ARENA chunk_bytes={chunk} chunks={chunks} arena_gib={:.2} static_gib={:.2} \
                       slots={slots} pages_per_slot={pages_per_slot} page_bytes={page_sum} full_request_chunks={full} \
                       index_k_compact={}",
                      (chunks * chunk) as f64 / f64::from(1u32 << 30), static_bytes as f64 / f64::from(1u32 << 30),
                      u8::from(model40::native_index_k_compact()));
            if kv_arena_eager_reclaim() {
                eprintln!("DS41F-KV-ARENA eager_reclaim=1 (diagnostic: idle chunks are unmapped before every decode dispatch)");
            }
            Some(arena)
        } else {
            None
        };
        let mut sources = BTreeMap::new();
        for &source in &topo.kv_sources {
            let ratio = geo.ratio(source);
            let page_rows = model40::native_index_k_page_rows(ratio)?;
            let (main, index) = if let Some(arena) = kv_arena.as_mut() {
                let probe = if original_ca {
                    PackedCache::for_rows_original_ca(geo, ratio, page_rows)?
                } else {
                    PackedCache::for_rows(geo, ratio, page_rows)?
                };
                let stride = probe.block_stride;
                let bytes = arena.reserve(stride, &[pages * stride], dtype::U8)?;
                let index_stride = model40::native_index_k_page_stride(page_rows);
                let index = arena.reserve(index_stride, &[pages, index_stride], dtype::U8)?;
                (PackedCache { bytes, num_blocks: pages, page: probe.page, block_stride: stride, ratio: probe.ratio }, index)
            } else {
                let main = if original_ca {
                    PackedCache::for_rows_original_ca(geo, ratio, pages * page_rows)?
                } else {
                    PackedCache::for_rows(geo, ratio, pages * page_rows)?
                };
                (main, Buffer::zeros(&[pages, model40::native_index_k_page_stride(page_rows)], dtype::U8))
            };
            // A complete prefill window leaves no pending row in the ratio-2 ring.
            let compressor = (ratio == 2).then(|| {
                // DeepInfer keeps ratio + backtracking - 1 rows (7 under nextn 5).
                let shape = if native_kv.is_some() {
                    [slots, crate::decode40::decode_scheduler::r11_compressor_state_ring(), 2, KV_HEAD_DIM]
                } else {
                    [
                        slots * (KV_HEAD_DIM / COMPRESS_DIM_FOR_DECODE),
                        ratio,
                        2,
                        COMPRESS_DIM_FOR_DECODE,
                    ]
                };
                Buffer::zeros(&shape, dtype::F32)
            });
            sources.insert(
                source,
                BatchSource {
                    ratio,
                    main,
                    index,
                    compressor,
                },
            );
        }
        let swa = (0..topo.layers)
            .map(|_| SwaCache::new(swa_geo.clone()))
            .collect();
        // DeepInfer gives every DFlash layer its own SWA cache of the main
        // geometry (`nextn_kv_caches[layer.layer_idx]`), addressed by the same slots.
        let draft_layers = layer0::r11_draft_layers();
        if draft_layers != 0
            && (draft_layers != dspark_feature::FEATURE_LAYERS || native_kv.is_none() || nextn != 5
                || topo.layers != 40 || geo.nextn != draft_layers)
        {
            return Err("DSpark draft rings require nextn 5, the native decode KV store and the 40+3 layer checkpoint".into());
        }
        let draft_swa = (0..draft_layers).map(|_| SwaCache::new(swa_geo.clone())).collect();
        let index_rope = original_batch_index_rope(
            geo, max_context, original_ca, layer0::try_owned_native_yarn_rope,
        )?;
        Ok(Self {
            graph: None,
            parked_graphs: BTreeMap::new(),
            verify_rank: None,
            positions: vec![None; slots],
            max_context,
            pages_per_slot,
            swa_geo,
            swa,
            draft_swa,
            dspark: None,
            draft: None,
            draft_pending: None,
            sources,
            historical: None,
            index_rope,
            native_kv,
            prefill_kernels: None,
            prefill_baseline: None,
            prefill_engram_workers: None,
            metadata_by_width: BTreeMap::new(),
            duplicate_rows: 0,
            graph_rows: None,
            graph_geometry: layer0::Geometry::for_context(0),
            placeholder_mask: None,
            failed: false,
            first_single: None,
            first_trace: None,
            kv_arena,
            request_images: BTreeMap::new(),
            image_encodings: prefill_batch_forward::ImageEncodings::from_env(),
            prefix_cache,
        })
    }

    /// Prefix cache (interface D): the pages and snapshot slots this engine holds, if any.
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(in crate::decode40) fn prefix_cache_geometry(&self) -> Option<PrefixCacheGeometry> {
        self.prefix_cache.as_ref().map(|store| store.geometry)
    }

    /// Prefix cache (interface E, host tier): the store's device buffers as regions in transfer
    /// order (per KV source layer its main-KV then its index-K buffer, then the producer rings), and
    /// the stream install and capture copy on, for the serving layer's host-tier copies
    /// (`host_tier_io`). `None` when this engine holds no prefix cache. Call on the worker thread:
    /// the stream is the thread's installed one.
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(in crate::decode40) fn prefix_cache_regions(&self) -> Option<super::host_tier_io::PrefixCacheRegions> {
        use super::host_tier_io::{CachePoolKind, CacheRegion, CudaStream, PrefixCacheRegions};
        let store = self.prefix_cache.as_ref()?;
        let mut page_regions = Vec::new();
        for (&layer, (main, stride)) in &store.main {
            page_regions.push(CacheRegion { pool: CachePoolKind::MainKv, layer: layer as u32, base: main.address() as u64, stride: *stride });
            let (index, index_stride) = store.index.get(&layer)?;
            page_regions.push(CacheRegion { pool: CachePoolKind::IndexK, layer: layer as u32, base: index.address() as u64, stride: *index_stride });
        }
        let ring_regions: Vec<CacheRegion> = store.rings.iter().enumerate()
            .map(|(layer, ring)| CacheRegion { pool: CachePoolKind::Ring, layer: layer as u32, base: ring.address() as u64, stride: store.ring_stride })
            .collect();
        Some(PrefixCacheRegions {
            pages: store.geometry.pages,
            state_slots: store.geometry.state_slots,
            page_bytes: page_regions.iter().map(|r| r.stride).sum(),
            state_slot_bytes: ring_regions.iter().map(|r| r.stride).sum(),
            page_regions,
            ring_regions,
            stream: CudaStream(crate::cudamem::copy_stream()),
        })
    }

    // The legacy prompt producer must install a complete verified seed through
    // install_historical_n16_seed before the owner can execute its first walk.
    pub(super) fn new_historical_n16(
        geo: &Geo,
        topo: &Topology,
    ) -> Result<Self, String> {
        Self::new_historical(geo, topo, HistoricalN16Source::PROMPT, HistoricalN16Source::LANES)
    }

    pub(super) fn new_historical_n512(geo: &Geo, topo: &Topology) -> Result<Self, String> {
        Self::new_historical(geo, topo, HistoricalN512Source::PROMPT, HistoricalN512Source::LANES)
    }

    pub(super) fn new_historical_n512_wide(geo: &Geo, topo: &Topology) -> Result<Self, String> {
        Self::new_historical(geo, topo, HistoricalN512Source::PROMPT, 32)
    }

    fn new_historical(geo: &Geo, topo: &Topology, prompt: usize, width: usize) -> Result<Self, String> {
        let (capacity, pages_per_slot) = match (prompt, width) {
            (16, 8) => (HistoricalN16Source::READ_ROWS, 1),
            (512, 8 | 32) => (HistoricalN512Source::READ_ROWS, 5),
            _ => return Err("Historical graph requires pinned N16/N512 and request width".into()),
        };
        if !cudamem::device_mode() || topo.layers != 40 || topo.kv_sources != [2, 8, 14, 20]
            || topo.candidate_block_size != 8 || topo.candidate_topk_blocks != 2048
            || geo.window != 128 || geo.head_dim != KV_HEAD_DIM || geo.rope_dim != layer0::KV_ROPE_DIM
            || !layer0::ref_arith()
            || !ds41f_shim::kv_norm_rope_device_linked()
            || ds41f_shim::w6_indexer::dispatch_kind() != ds41f_shim::w6_indexer::Dispatch::CompiledKernel
            || ds41f_shim::w6_indexer_mxfp4::dispatch_kind()
                != ds41f_shim::w6_indexer_mxfp4::Dispatch::CompiledKernel
        {
            return Err("Historical graph requires the fixed EP8 geometry and original device entries".into());
        }
        let mut swa_geo = SwaGeometry::derive(geo, width, 0, None, false, 0);
        swa_geo.num_state_slots = 2 * width;
        let swa = (0..topo.layers).map(|_| SwaCache::new(swa_geo.clone())).collect();
        let index_rope = model40::with_indexer_rope_bytes(geo, capacity, |bytes| {
            Buffer::from_bytes(&[capacity, geo.rope_dim], dtype::F32, bytes)
        })?;
        Ok(Self {
            graph: None,
            parked_graphs: BTreeMap::new(),
            verify_rank: None,
            positions: vec![None; width],
            max_context: capacity,
            pages_per_slot,
            swa_geo,
            swa,
            draft_swa: Vec::new(),
            dspark: None,
            draft: None,
            draft_pending: None,
            sources: BTreeMap::new(),
            historical: Some(match prompt {
                16 => HistoricalBatch::N16(HistoricalDenseBatch::new(geo, topo, width)?),
                512 => HistoricalBatch::N512(HistoricalDenseBatch::new(geo, topo, width)?),
                _ => unreachable!("historical prompt was checked before allocating"),
            }),
            index_rope,
            native_kv: None,
            prefill_kernels: None,
            prefill_baseline: None,
            prefill_engram_workers: None,
            metadata_by_width: BTreeMap::new(),
            duplicate_rows: 0,
            graph_rows: None,
            graph_geometry: layer0::Geometry::for_context(0),
            placeholder_mask: None,
            failed: false,
            first_single: None,
            first_trace: None,
            kv_arena: None,
            request_images: BTreeMap::new(),
            image_encodings: prefill_batch_forward::ImageEncodings::from_env(),
            prefix_cache: None,
        })
    }

    pub(super) fn install_historical_n16_seed(
        &mut self,
        slot: usize,
        seed: &DecodeCaches,
    ) -> Result<usize, String> {
        let Some(HistoricalBatch::N16(historical)) = self.historical.as_mut() else {
            return Err("Expected a historical N16 owner".into());
        };
        let prompt = HistoricalN16Source::PROMPT;
        if self.failed || slot >= self.positions.len()
            || self.positions[slot].is_some_and(|position| position != self.max_context - 1)
            || seed.prompt_tokens != prompt || seed.position != prompt || seed.state_id != 0
            || seed.cos_rows_capacity != self.max_context || seed.swa.len() != self.swa.len()
            || seed.native_swa_index.is_some() || seed.native_index_rope.is_some()
            || seed.extra_len.is_some() || seed.chain_take.is_some() || !seed.chain_take_sources.is_empty()
            || historical.sources.keys().ne(seed.sources.keys())
        {
            return Err("Historical N16 seed cannot replace this cache slot".into());
        }
        self.failed = true;
        let mut total = 0;
        for (layer, cache) in self.swa.iter_mut().enumerate() {
            let from = seed.swa.get(&layer).ok_or("Historical N16 seed lacks a SWA layer")?;
            resident_graph::copy_swa_seed_lane(cache, from, slot, seed.state_id)?;
            total += from.bytes.bytes_len();
        }
        for (layer, (source, _)) in &mut historical.sources {
            total += source.bind(slot, &seed.sources[layer])?;
        }
        self.positions[slot] = Some(prompt);
        self.failed = false;
        Ok(total)
    }

    pub(super) fn install_historical_n512_seed(
        &mut self, geo: &Geo, slot: usize, seed: &DecodeCaches,
    ) -> Result<usize, String> {
        let Some(HistoricalBatch::N512(historical)) = self.historical.as_mut() else {
            return Err("Expected a historical N512 owner".into());
        };
        if self.failed || slot >= self.positions.len()
            || self.positions[slot].is_some_and(|position| position != self.max_context - 1)
        {
            return Err("Historical N512 seed cannot replace this cache slot".into());
        }
        self.failed = true;
        let bytes = resident_graph::install_historical_n512_seed(
            geo, &mut self.swa, &mut historical.sources, slot, seed,
        )?;
        self.positions[slot] = Some(HistoricalN512Source::PROMPT);
        self.failed = false;
        Ok(bytes)
    }

    pub(super) fn enable_historical_n16_graph(&mut self, rank: i32) -> Result<(), String> {
        let prompt = self.historical.as_ref().ok_or("Missing historical graph owner")?.prompt();
        if self.failed || self.graph.is_some() || !(0..8).contains(&rank)
            || self.positions.iter().any(|position| *position != Some(prompt))
        {
            return Err("Historical graph requires a verified original prompt seed in every lane".into());
        }
        self.graph = Some(decode_batch_graph::BatchGraph::new(rank, self.positions.len(), false)?);
        Ok(())
    }

    pub(super) fn prefill_and_install(
        &mut self,
        slot: usize,
        model: &mut GenerationModel,
        ids: &[usize],
        lookahead: usize,
        direct_index_k: bool,
    ) -> Result<(Vec<u8>, Instant), String> {
        let (output, finished) =
            self.prefill_and_install_output(slot, model, ids, lookahead, direct_index_k, None)?;
        match output {
            PrefillOutput::Logits(bytes) => Ok((bytes, finished)),
            PrefillOutput::Sampled(_) => Err("Expected prefill logits".into()),
        }
    }

    pub(super) fn prefill_and_install_sampled(
        &mut self,
        slot: usize,
        model: &mut GenerationModel,
        ids: &[usize],
        lookahead: usize,
        direct_index_k: bool,
        sampler: &NativeSampler,
        seed: u64,
    ) -> Result<(usize, Instant), String> {
        if first_diff::enabled() {
            return Err("Sampled prefill requires timing without traces".into());
        }
        let (output, finished) = self.prefill_and_install_output(
            slot,
            model,
            ids,
            lookahead,
            direct_index_k,
            Some((sampler, seed)),
        )?;
        match output {
            PrefillOutput::Sampled(token) => Ok((token, finished)),
            PrefillOutput::Logits(_) => Err("Expected native prefill sample".into()),
        }
    }

    /// Map `slot`'s pages through `tokens` rows plus the draft lookahead (no-op
    /// on the static layout).
    pub(super) fn grow_kv_slot(&mut self, slot: usize, tokens: usize) -> Result<(), String> {
        match self.kv_arena.as_mut() {
            Some(arena) => arena.grow(slot, (tokens + KV_LOOKAHEAD).div_ceil(layer0::KV_ALLOCATION_PAGE)),
            None => Ok(()),
        }
    }

    /// `slot`'s request has retired (finished or aborted): its chunks go back to
    /// the arena. Call it after the commit that reports the request finished, or after an
    /// abort that returned the slot of a partial prefill.
    pub(in crate::decode40) fn release_slot(&mut self, slot: usize) {
        if let Some(arena) = self.kv_arena.as_mut() {
            arena.release(slot);
        }
        if let Some(point) = self.prefix_cache.as_mut().and_then(|store| store.generated_point.get_mut(slot)) {
            *point = None;
        }
    }

    /// The account the scheduler admits requests against (`None`: static).
    pub(in crate::decode40) fn kv_budget(&self) -> Option<super::decode_scheduler::KvBudget> {
        self.kv_arena.as_ref().map(|arena| super::decode_scheduler::KvBudget {
            chunk_bytes: arena.chunk_bytes(),
            page_bytes: arena.page_bytes(),
            chunks: arena.chunks(),
            lookahead: KV_LOOKAHEAD,
            max_context: self.max_context,
        })
    }

    fn prefill_and_install_output(
        &mut self,
        slot: usize,
        model: &mut GenerationModel,
        ids: &[usize],
        lookahead: usize,
        direct_index_k: bool,
        sampler: Option<(&NativeSampler, u64)>,
    ) -> Result<(PrefillOutput, Instant), String> {
        if self.failed || self.historical.is_some() || slot >= self.positions.len() {
            return Err("Batched prefill cannot address this slot".into());
        }
        if !self.draft_swa.is_empty() {
            return Err("DSpark draft rings are written by the packed prefill only".into());
        }
        let capacity = ids
            .len()
            .checked_add(lookahead)
            .filter(|&capacity| (3..=self.max_context).contains(&capacity))
            .ok_or("Batched prefill exceeds the slot's context capacity")?;
        self.grow_kv_slot(slot, capacity)?;
        let mut targets = BTreeMap::new();
        if direct_index_k {
            for (&layer, source) in &self.sources {
                let stride = source.index_stride();
                let offset = slot * self.pages_per_slot * stride;
                let blocks = (capacity / source.ratio).div_ceil(source.main.page);
                // The pool owns this view throughout prefill and install. The
                // prefill writer addresses logical pages inside the slot.
                let view = Buffer::reinterpreted_at(
                    &source.index,
                    offset,
                    &[blocks, stride],
                    &[stride as i64, 1],
                );
                targets.insert(layer, view);
            }
        }
        let (seed, output) = match prefill_batch_output(model, ids, lookahead, targets, sampler) {
            Ok(prefill) => prefill,
            Err(error) => {
                self.failed = true;
                return Err(error);
            }
        };
        let prefill_finished = Instant::now();
        let trace_logits = match &output {
            PrefillOutput::Logits(bytes)
                if slot == 0 && self.positions[0].is_none() && first_diff::enabled() =>
            {
                Some(bytes)
            }
            _ => None,
        };
        let single_seed = if let Some(logits) = trace_logits {
            // Run the existing single-row path on an independently owned seed.
            // The live batch's shared pages and state stay intact.
            let (single, single_logits) = super::batch_prefill::prefill_batch_request(
                model,
                ids,
                lookahead,
                BTreeMap::new(),
            )?;
            if single_logits != *logits {
                return Err("First decode trace started from different prefill logits".into());
            }
            Some(single)
        } else {
            None
        };
        if let Err(error) = self.install(slot, seed, direct_index_k) {
            self.failed = true;
            return Err(error);
        }
        if let (Some(mut single), Some(logits)) = (single_seed, trace_logits) {
            let mut prefix = ids.to_vec();
            prefix.push(top2_row(logits)?.top1);
            let mut sink = TapSink::collect();
            let mut scratch = Scratch::new();
            let (output, trace) = first_diff::run(|| {
                walk_decode(
                    &model.geo,
                    &model.topo,
                    &prefix,
                    &mut model.weights,
                    &mut single,
                    &mut sink,
                    &model.tap_layers,
                    false,
                    false,
                    true,
                    true,
                    &mut scratch,
                    None,
                )
            })?;
            let logits = output
                .logits
                .ok_or("Single decode trace did not produce logits")?;
            self.first_single = Some((logits, trace));
        }
        Ok((output, prefill_finished))
    }

    fn install(
        &mut self,
        slot: usize,
        seed: DecodeCaches,
        direct_index_k: bool,
    ) -> Result<(), String> {
        if self.failed
            || slot >= self.positions.len()
            || seed.position != seed.prompt_tokens
            || seed.position >= self.max_context
            || !seed.position.is_multiple_of(2)
            || seed.swa_geo.ring != self.swa_geo.ring
            || seed.swa_geo.block_stride != self.swa_geo.block_stride
            || seed.state_id >= seed.swa_geo.num_state_slots
            || seed.swa.len() != self.swa.len()
            || seed.sources.len() != self.sources.len()
        {
            return Err("Batched decode seed does not match a completed prefill slot".into());
        }
        self.failed = true;
        for (layer, cache) in self.swa.iter_mut().enumerate() {
            let from = seed
                .swa
                .get(&layer)
                .ok_or("Batched decode seed lacks a SWA layer")?;
            if !from.bytes.is_device() {
                return Err("Batched decode seed requires device SWA cache".into());
            }
            super::resident_graph::copy_swa_seed_lane(cache, from, slot, seed.state_id)?;
        }
        let page_start = slot * self.pages_per_slot;
        for (layer, cache) in &mut self.sources {
            let from = seed
                .sources
                .get(layer)
                .ok_or("Batched decode seed lacks a compressed source")?;
            let index = from
                .native_index_k
                .as_ref()
                .ok_or("Batched decode seed lacks native K pages")?;
            if from.ratio != cache.ratio
                || from.rows != seed.position / cache.ratio
                || from.page.block_stride != cache.main.block_stride
                || from.page.page != cache.main.page
                || index.page_rows != cache.main.page
                || !from.page.bytes.is_device()
                || !index.pages.is_device()
            {
                return Err("Batched decode seed compressed source geometry differs".into());
            }
            let main_len = from.rows * PACKED_KV_BYTES_PER_TOKEN;
            cache.main.bytes.copy_from(
                &from.page.bytes,
                0,
                page_start * cache.main.block_stride,
                main_len,
            )?;
            let stride = cache.index_stride();
            let offset = page_start * stride;
            if direct_index_k {
                let blocks = index.capacity.div_ceil(index.page_rows);
                if blocks > self.pages_per_slot
                    || index.pages.address() != cache.index.address() + offset
                    || index.pages.shape != [blocks, stride]
                    || index.pages.dtype != dtype::U8
                    || index.pages.bytes_len() != blocks * stride
                    || !index.pages.is_contiguous()
                {
                    return Err(format!(
                        "Prefill index K did not write the assigned slot at source {layer}"
                    ));
                }
            } else {
                let page_bytes = from.rows.div_ceil(cache.main.page) * stride;
                cache.index.copy_from(&index.pages, 0, offset, page_bytes)?;
            }
        }
        // The source allocations belong to the prefill result until the copies finish.
        cudamem::stream_synchronize(crate::cudamem::copy_stream())?;
        self.positions[slot] = Some(seed.position);
        self.failed = false;
        Ok(())
    }

    pub(super) fn enable_graph(&mut self, rank: i32) -> Result<(), String> {
        if !matches!(self.positions.len(), 1 | 8 | 32 | 192) {
            return Err("Real decode graph requires a fixed width of 1, 8 or 32".into());
        }
        self.attach_graph(rank, false)
    }

    pub(super) fn enable_placeholder_graph(
        &mut self,
        rank: i32,
        real: &NativeDecodeBatch,
    ) -> Result<(), String> {
        if self.positions.len() != 1 {
            return Err("Placeholder graph requires a private width-one engine".into());
        }
        let mut existing: Vec<&decode_batch_graph::BatchGraph> = real.parked_graphs.values().collect();
        existing.extend(real.graph.as_ref());
        if existing.is_empty() {
            return Err("Missing real batch graph".into());
        }
        self.attach_graph(rank, true)?;
        self.graph.as_mut().unwrap().protect_existing_uploads(&existing)
    }

    pub(super) fn with_historical_n16_real_bindings<T>(
        &self,
        run: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        let (_, bindings) = self.historical_n16_live_bindings()?;
        crate::copystage::with_protected_uploads(bindings, run)
    }

    fn historical_n16_live_bindings(&self) -> Result<(u64, &[crate::copystage::CaptureBind]), String> {
        if self.historical.is_none() || self.failed || cudamem::capture_active() {
            return Err("Historical N16 requires an active real owner outside capture".into());
        }
        self.graph.as_ref().ok_or("Historical N16 real graph missing")?.historical_live_bindings()
    }

    pub(super) fn step_historical_n16_idle(
        &mut self,
        real: &Self,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        sampler: &NativeSampler,
    ) -> Result<(), String> {
        let (owner, bindings) = real.historical_n16_live_bindings()?;
        let graph = self.graph.as_ref().ok_or("Historical N16 idle graph is missing")?;
        if self.historical.is_some() || self.max_context != real.max_context
            || self.positions.as_slice() != [None] || !graph.historical_idle_protects(owner)
        {
            return Err("Historical N16 idle owner is not bound to the retained real graph".into());
        }
        let (layer, decode, capacity) = (weights.layer(), weights.decode_mode(), weights.forward_capacity());
        let result = crate::copystage::with_protected_uploads(bindings, || {
            self.step_placeholder(geo, topo, weights, sampler)
        });
        weights.set_layer(layer);
        weights.set_decode_mode(decode);
        weights.set_forward_capacity(capacity);
        result
    }

    pub(super) fn bind_historical_n16_idle(&mut self, rank: i32, real: &Self) -> Result<(), String> {
        let (owner, _) = real.historical_n16_live_bindings()?;
        self.enable_placeholder_graph(rank, real)?;
        self.graph.as_mut().ok_or("Historical N16 idle graph missing")?.set_historical_idle_owner(owner)
    }

    // The historical driver supplies its real owner both at admission and
    // before/after every private placeholder step. Retain neither a second
    // GenerationModel nor an independent expert-parallel session.
    pub(super) fn enable_historical_placeholder_graph(
        &mut self,
        rank: i32,
        real: &resident_graph::RetainedGraph,
        weights: &Weights,
    ) -> Result<(), String> {
        if !matches!(real.caches.prompt_tokens, 16 | 512 | 1024)
            || self.max_context != real.caches.cos_rows_capacity
            || self.positions.as_slice() != [None]
            || self.graph.is_some()
            || self.native_kv.is_none()
            || weights.ep().is_none_or(|ep| ep.world != 8 || ep.rank as i32 != rank)
            || weights.engram_resident().is_some()
            || weights.native_engram().is_some()
            || !layer0::kv_norm_resident_enabled()
        {
            return Err("Historical placeholder requires independent C8 KV and the real EP8 session".into());
        }
        let owner = real.historical_placeholder_owner(weights)?;
        let mut graph = decode_batch_graph::BatchGraph::new(rank, 1, true)?;
        graph.protect_historical_uploads(owner, &real.binds)?;
        self.graph = Some(graph);
        Ok(())
    }

    pub(super) fn step_historical_placeholder(
        &mut self,
        real: &resident_graph::RetainedGraph,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        sampler: &NativeSampler,
    ) -> Result<(), String> {
        let owner = real.historical_placeholder_owner(weights)?;
        if self.graph.as_ref().and_then(decode_batch_graph::BatchGraph::historical_real_owner) != Some(owner) {
            return Err("Historical placeholder was admitted for a different real graph owner".into());
        }

        // Native KV uses this engine's private positions and slots and only
        // reads shared RoPE. Preserve the legacy driver's host execution mode.
        let (layer, decode, capacity) = (weights.layer(), weights.decode_mode(), weights.forward_capacity());
        let output = crate::copystage::with_protected_uploads(&real.binds, || {
            self.step_placeholder(geo, topo, weights, sampler)
        });
        weights.set_layer(layer);
        weights.set_decode_mode(decode);
        weights.set_forward_capacity(capacity);
        output?;
        if real.historical_placeholder_owner(weights)? != owner {
            return Err("Historical real graph owner changed during placeholder execution".into());
        }
        Ok(())
    }

    fn attach_graph(&mut self, rank: i32, placeholder: bool) -> Result<(), String> {
        if self.native_kv.is_none() || self.positions.iter().any(Option::is_some) || self.graph.is_some() {
            return Err("Batched graph requires fresh native decode KV".into());
        }
        let rows = self.graph_rows.unwrap_or(self.positions.len());
        self.graph = Some(decode_batch_graph::BatchGraph::new(rank, rows, placeholder)?);
        Ok(())
    }

    /// A real graph of `rows` rows over this engine's slots (DSpark verify, 32 x 6).
    pub(super) fn enable_verify_graph(&mut self, rank: i32, rows: usize) -> Result<(), String> {
        if rows < self.positions.len() || !matches!(rows, 192) {
            return Err("Verify graph requires 192 rows over at most 32 slots".into());
        }
        self.graph_rows = Some(rows);
        self.verify_rank = Some(rank);
        self.attach_graph(rank, false)
    }

    /// Make the verify graph of `geometry` that holds `rows` the active graph (the others stay
    /// parked with their captured state): the smallest bucket that holds them (without buckets
    /// the 192-row graph). A long step of a dual-geometry engine replays the long graph of its
    /// bucket, captured the first time a long step needs it, as the long tier's buckets are (one
    /// graph at the largest bucket made a 1M request's decode as slow as running it eagerly:
    /// 4.3 ms per token against 2.0 with the tier's buckets, measured 12-04). With
    /// `DS41F_LONG_DECODE_GRAPH=0` long steps keep the short graph selected and run eagerly.
    fn select_verify_graph(&mut self, rows: usize, geometry: layer0::Geometry) -> Result<usize, String> {
        let current = self.graph_rows.ok_or("Verify step requires a verify graph")?;
        let long = geometry == layer0::Geometry::Long && layer0::dual_geometry();
        if long && !long_decode_graph() {
            return Ok(current);
        }
        let buckets = crate::decode40::decode_scheduler::r11_verify_buckets();
        let target = buckets.iter().find(|&&bucket| bucket >= rows).copied().unwrap_or(current);
        if (geometry, target) == (self.graph_geometry, current) {
            return Ok(current);
        }
        let rank = self.verify_rank.ok_or("Verify buckets require an enabled verify graph")?;
        if let Some(graph) = self.graph.take() {
            self.parked_graphs.insert((self.graph_geometry, current), graph);
        }
        let graph = match self.parked_graphs.remove(&(geometry, target)) {
            Some(graph) => graph,
            None => decode_batch_graph::BatchGraph::new(rank, target, false)?,
        };
        self.graph = Some(graph);
        self.graph_rows = Some(target);
        self.graph_geometry = geometry;
        Ok(target)
    }

    /// Rows of the verify graph the last step replayed.
    pub(super) fn verify_graph_rows(&self) -> Option<usize> {
        self.graph_rows
    }

    /// The host segments of the last profiled replay of the current graph
    /// (`DS41F_R10_BATCH_GRAPH_PROFILE=1`), once.
    pub(super) fn take_last_replay(&mut self) -> Option<ReplayDurations> {
        self.graph.as_mut()?.take_last_replay()
    }

    /// One DSpark verify step. Each row is one request's committed prefix plus its drafts up
    /// to that row (`ids.len() == position + 1`); the rows of a slot are consecutive from
    /// its committed position. Rows short of the graph width are filled with copies of row
    /// 0, as for continuous-batching partial widths. Returns one sampled token per row;
    /// positions advance only through `commit_verify`.
    pub(super) fn step_verify(
        &mut self,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        requests: &[BatchDecodeRequest<'_>],
        sampler: &NativeSampler,
        seeds: &[u64],
    ) -> Result<Vec<usize>, String> {
        if requests.is_empty() {
            return Err("Verify step has no usable row set".into());
        }
        let geometry = Self::step_geometry_of(
            requests.iter().map(|request| request.ids.len().saturating_sub(1)).max().unwrap_or(0));
        let width = self.select_verify_graph(requests.len(), geometry)?;
        if self.failed || requests.is_empty() || requests.len() > width || requests.len() != seeds.len()
            || first_diff::enabled()
        {
            return Err("Verify step has no usable row set".into());
        }
        let mut next = BTreeMap::new();
        let mut rows = Vec::with_capacity(width);
        let mut ids = Vec::with_capacity(width);
        let mut sampling = Vec::with_capacity(width);
        for (request, &seed) in requests.iter().zip(seeds) {
            let position = request.ids.len().checked_sub(1).ok_or("Verify row has no input token")?;
            let committed = self.positions.get(request.slot).copied().flatten()
                .ok_or("Verify row has no prefill state")?;
            let expected = *next.entry(request.slot).or_insert(committed);
            if position != expected || position >= self.max_context {
                return Err("Verify rows must be consecutive from the committed position".into());
            }
            next.insert(request.slot, position + 1);
            rows.push(BatchPosition { slot: request.slot, position });
            ids.push(request.ids[position]);
            sampling.push(SamplingRow { seed, context_len: request.ids.len() });
        }
        let real = requests.len();
        let mut padded = requests.to_vec();
        if real < width {
            let first = BatchPosition { slot: rows[0].slot, position: rows[0].position };
            padded.extend(std::iter::repeat_n(requests[0], width - real));
            for _ in real..width {
                rows.push(BatchPosition { slot: first.slot, position: first.position });
                ids.push(ids[0]);
                sampling.push(sampling[0]);
            }
        }
        self.failed = true;
        let output = self.forward(geo, topo, weights, &padded, &rows, &ids, Some((sampler, &sampling)))?;
        if self.historical.is_none() {
            weights.finish_original_moe_step()?;
        }
        self.failed = false;
        match output {
            DecodeBatchOutput::Tokens(mut tokens) => {
                if tokens.len() != width || tokens[real..].iter().any(|&token| token != tokens[0]) {
                    return Err("Verify padding rows did not reproduce row 0".into());
                }
                tokens.truncate(real);
                Ok(tokens)
            }
            _ => Err("Expected native sampler tokens from the verify step".into()),
        }
    }

    /// Advance a slot after verification to the position of its last emitted token.
    pub(super) fn commit_verify(&mut self, slot: usize, position: usize) -> Result<(), String> {
        let current = self.positions.get(slot).copied().flatten().ok_or("Verify commit has no live slot")?;
        if position <= current || position >= self.max_context {
            return Err("Verify commit must advance within the slot's context".into());
        }
        self.positions[slot] = Some(position);
        Ok(())
    }

    #[cfg(feature = "cuda-mem")]
    pub(super) fn prepare_graph_event_profile(&mut self, count: usize) -> Result<(), String> {
        self.graph.as_mut().ok_or("Missing warmed decode graph")?.prepare_event_profile(count)
    }

    #[cfg(feature = "cuda-mem")]
    pub(super) fn stop_graph_event_profile(&mut self) -> Result<(), String> {
        self.graph.as_mut().ok_or("Missing warmed decode graph")?.stop_event_profile()
    }

    pub(super) fn take_dispatch_graph_witness(&mut self) -> Option<GraphLaunchWitness> {
        self.graph.as_mut()?.take_witness()
    }

    pub(super) fn graph_owner_info(&self) -> Result<Option<Value>, String> {
        self.graph.as_ref().map(decode_batch_graph::BatchGraph::owner_info).transpose().map(Option::flatten)
    }

    fn historical_addresses(&self, metadata: &BatchMetadata) -> Option<Vec<usize>> {
        let historical = self.historical.as_ref()?;
        let mut addresses = self.swa.iter().map(|cache| cache.bytes.address()).collect::<Vec<_>>();
        addresses.extend([
            &self.index_rope, &metadata.residual, &metadata.positions_device,
            &metadata.swa_slots_device, &metadata.swa_index.indices,
        ].map(Buffer::address));
        historical.extend_addresses(&mut addresses, true);
        Some(addresses)
    }

    pub(super) fn kv_storage_identity(&self) -> String {
        let mut addresses = Vec::new();
        for cache in self.swa.iter().chain(&self.draft_swa) {
            addresses.push(cache.bytes.address());
        }
        for source in self.sources.values() {
            addresses.extend([source.main.bytes.address(), source.index.address()]);
            addresses.extend(source.compressor.as_ref().map(Buffer::address));
        }
        if let Some(historical) = &self.historical {
            historical.extend_addresses(&mut addresses, false);
        }
        let bytes = addresses.into_iter().flat_map(usize::to_le_bytes).collect::<Vec<_>>();
        crate::tapio::sha256_hex(&bytes)
    }

    /// Report the live packed cache payloads and current Rust graph slots at a
    /// completed long-run wave boundary. Optionally sample the retained ATen
    /// private CUDA pool at this same boundary.
    pub(super) fn long_resource_receipt(&self, consumed_context: usize, report_aten_pool: bool) -> Result<Value, String> {
        if self.failed || self.historical.is_some() || self.prefill_baseline.is_some()
            || self.placeholder_mask.is_some() || consumed_context == 0
            || self.max_context.checked_sub(consumed_context) != Some(1)
            || self.positions.iter().any(|&position| position != Some(consumed_context))
        {
            return Err("Long-run resource receipt requires a completed wave in the shared packed KV owner".into());
        }
        let swa_bytes = self.swa.iter().map(|cache| cache.bytes.bytes_len()).sum::<usize>();
        let main_bytes = self.sources.values().map(|source| source.main.bytes.bytes_len()).sum::<usize>();
        let index_bytes = self.sources.values().map(|source| source.index.bytes_len()).sum::<usize>();
        let compressor_bytes = self.sources.values().filter_map(|source| source.compressor.as_ref())
            .map(Buffer::bytes_len).sum::<usize>();
        let graph_slots = self.graph.as_ref().map(|graph| {
            let workspace = graph.workspace();
            let mut slots = crate::allocpool::in_graph_workspace(workspace, crate::allocpool::graph_slot_identity);
            slots.dedup();
            json!({
                "workspace_id": workspace,
                "current_slots": slots.len(),
                "current_class_bytes": slots.iter().map(|&(_, class)| class).sum::<usize>(),
            })
        });
        let mut receipt = json!({
            "kv": {
                "payload_bytes": swa_bytes + main_bytes + index_bytes + compressor_bytes,
                "swa_bytes": swa_bytes,
                "main_k_bytes": main_bytes,
                "index_k_bytes": index_bytes,
                "compressor_state_bytes": compressor_bytes,
                "indexer_rope_metadata_bytes": self.index_rope.bytes_len(),
                "request_slots": self.positions.len(),
                "swa_state_slots": self.swa_geo.num_state_slots,
                "swa_window": self.swa_geo.window,
                "swa_ring": self.swa_geo.ring,
                "pages_per_request_per_source": self.pages_per_slot,
                "pages_per_source": self.positions.len() * self.pages_per_slot,
                "context_capacity_tokens": self.max_context,
                "model_context_limit_tokens": native_index_max_context(),
                "model_context_headroom_tokens": native_index_max_context().saturating_sub(self.max_context),
                "consumed_context_tokens": consumed_context,
                "last_kv_write_position": consumed_context - 1,
            },
            "rust_graph_position_slots": graph_slots,
        });
        if report_aten_pool {
            receipt["aten_graph_private_pool"] = self.graph.as_ref()
                .filter(|graph| graph.uncaptured_receipt().is_none())
                .map(decode_batch_graph::BatchGraph::torch_private_pool_receipt)
                .transpose()?
                .unwrap_or(Value::Null);
        }
        Ok(receipt)
    }

    pub(super) fn finish_graph(&mut self) -> Result<Option<Value>, String> {
        self.graph.as_mut().map(|graph| graph.finish()).transpose()
    }

    /// The receipts of every verify bucket graph (the active one and the parked
    /// ones), in rows order.
    pub(super) fn finish_bucket_graphs(&mut self) -> Result<Vec<Value>, String> {
        let mut receipts = Vec::new();
        for graph in self.parked_graphs.values_mut().chain(self.graph.as_mut()) {
            receipts.push(match graph.uncaptured_receipt() {
                Some(receipt) => receipt,
                None => graph.finish()?,
            });
        }
        receipts.sort_by_key(|receipt| receipt["width"].as_u64().unwrap_or(0));
        Ok(receipts)
    }

    pub(super) fn first_decode_trace(&self) -> Option<&Value> {
        self.first_trace.as_ref()
    }

    fn copy_graph_probe_caches(&self, geo: &Geo, topo: &Topology) -> Result<Self, String> {
        if self.historical.is_some() {
            return Err("Historical N16 decode requires the exact cache owner".into());
        }
        let mut copy = Self::new(geo, topo, self.positions.len(), self.max_context)?;
        copy.positions.clone_from(&self.positions);
        for (target, source) in copy.swa.iter_mut().zip(&self.swa) {
            target.bytes.copy_from(&source.bytes, 0, 0, source.bytes.bytes_len())?;
        }
        for (&layer, target) in &mut copy.sources {
            let source = &self.sources[&layer];
            target.main.bytes.copy_from(&source.main.bytes, 0, 0, source.main.bytes.bytes_len())?;
            target.index.copy_from(&source.index, 0, 0, source.index.bytes_len())?;
            if let (Some(target), Some(source)) = (&mut target.compressor, &source.compressor) {
                target.copy_from(source, 0, 0, source.bytes_len())?;
            }
        }
        Ok(copy)
    }

    fn copy_prompt_slot(
        &self,
        geo: &Geo,
        topo: &Topology,
        slot: usize,
        position: usize,
    ) -> Result<Self, String> {
        let mut single = Self::new(geo, topo, 1, self.max_context)?;
        let swa_stride = self.swa_geo.block_stride;
        for (dest, src) in single.swa.iter_mut().zip(&self.swa) {
            dest.bytes
                .copy_from(&src.bytes, slot * swa_stride, 0, swa_stride)?;
        }
        let first = slot * self.pages_per_slot;
        for (&layer, dest) in &mut single.sources {
            let src = &self.sources[&layer];
            let index_stride = src.index_stride();
            let rows = position / src.ratio;
            if src.main.block_stride != dest.main.block_stride {
                return Err("Packed prompt slot changed the CA block stride".into());
            }
            if src.main.block_stride == src.main.page * PACKED_KV_BYTES_PER_TOKEN {
                dest.main.bytes.copy_from(
                    &src.main.bytes,
                    first * src.main.block_stride,
                    0,
                    rows * PACKED_KV_BYTES_PER_TOKEN,
                )?;
            } else {
                for page in 0..rows.div_ceil(src.main.page) {
                    let live_rows = (rows - page * src.main.page).min(src.main.page);
                    dest.main.bytes.copy_from(
                        &src.main.bytes,
                        (first + page) * src.main.block_stride,
                        page * dest.main.block_stride,
                        live_rows * PACKED_KV_BYTES_PER_TOKEN,
                    )?;
                }
            }
            dest.index.copy_from(
                &src.index,
                first * index_stride,
                0,
                rows.div_ceil(src.main.page) * index_stride,
            )?;
        }
        single.positions[0] = Some(position);
        Ok(single)
    }

    pub(super) fn step(
        &mut self,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        requests: &[BatchDecodeRequest<'_>],
    ) -> Result<Vec<u8>, String> {
        self.step_output(geo, topo, weights, requests, None)?
            .logits()
    }

    pub(super) fn step_historical_n16(
        &mut self,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        requests: &[BatchDecodeRequest<'_>],
    ) -> Result<Vec<usize>, String> {
        if self.historical.is_none() || self.graph.is_none() {
            return Err("Original device top2 requires a seeded historical N16 graph".into());
        }
        match self.step_output(geo, topo, weights, requests, None)? {
            DecodeBatchOutput::Tokens(tokens) => Ok(tokens),
            DecodeBatchOutput::Logits(_) | DecodeBatchOutput::Placeholder => {
                Err("Historical N16 decode did not return original top2 tokens".into())
            }
        }
    }

    pub(super) fn step_sampled(
        &mut self,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        requests: &[BatchDecodeRequest<'_>],
        sampler: &NativeSampler,
        seeds: &[u64],
    ) -> Result<Vec<usize>, String> {
        if requests.len() != seeds.len() || first_diff::enabled() {
            return Err(
                "Sampled decode requires one seed per row and timing without traces".into(),
            );
        }
        let rows: Vec<_> = requests
            .iter()
            .zip(seeds)
            .map(|(request, &seed)| SamplingRow {
                seed,
                context_len: request.ids.len(),
            })
            .collect();
        // `DS41F_R11_CONTINUOUS=1`: a partial width replays the full-width graph with
        // the missing rows filled by exact copies of row 0 (same slot, position, token and
        // seed). Decode is batch-invariant, so each copy computes row 0's values bit for bit
        // and its cache writes repeat row 0's bytes at row 0's addresses; the copies' tokens
        // are dropped.
        let width = self.positions.len();
        let duplicates = if crate::decode40::decode_scheduler::r11_continuous() && self.graph.is_some() && requests.len() < width {
            width - requests.len()
        } else {
            0
        };
        let mut padded_requests = requests.to_vec();
        let mut padded_rows = rows;
        if duplicates != 0 {
            padded_requests.extend(std::iter::repeat_n(requests[0], duplicates));
            padded_rows.extend(std::iter::repeat_n(padded_rows[0].clone(), duplicates));
        }
        self.duplicate_rows = duplicates;
        let output = self.step_output(geo, topo, weights, &padded_requests, Some((sampler, &padded_rows)));
        self.duplicate_rows = 0;
        match output? {
            DecodeBatchOutput::Tokens(mut tokens) => {
                if duplicates != 0 {
                    if tokens.len() != width || (!r11_duplicate_negative()
                        && tokens[requests.len()..].iter().any(|&token| token != tokens[0]))
                    {
                        return Err("Duplicate decode rows did not reproduce row 0".into());
                    }
                    tokens.truncate(requests.len());
                }
                Ok(tokens)
            }
            DecodeBatchOutput::Logits(_) | DecodeBatchOutput::Placeholder => {
                Err("Expected native sampler tokens".into())
            }
        }
    }

    pub(super) fn step_placeholder(
        &mut self,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        sampler: &NativeSampler,
    ) -> Result<(), String> {
        if self.failed
            || self.positions.as_slice() != [None]
            || self.native_kv.is_none()
            || first_diff::enabled()
        {
            return Err("A decode placeholder needs its own unused native KV slot".into());
        }
        if self.placeholder_mask.is_none() {
            self.placeholder_mask = Some(crate::allocpool::outside_slots(|| {
                Buffer::zeros(&[1, 1], dtype::U8)
            }));
        }
        // Reference placeholder metadata is q=k=1, token 0, state/block 0.
        // It never owns a live request or advances the dummy cache position.
        self.failed = true;
        let row = BatchPosition { slot: 0, position: 0 };
        let request = BatchDecodeRequest { slot: 0, ids: &[0] };
        match self.forward(geo, topo, weights, &[request], &[row], &[0], Some((sampler, &[])))? {
            DecodeBatchOutput::Placeholder => {
                if self.historical.is_none() {
                    weights.finish_original_moe_step()?;
                }
                self.failed = false;
                Ok(())
            }
            _ => Err("Placeholder unexpectedly published model output".into()),
        }
    }

    fn step_output(
        &mut self,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        requests: &[BatchDecodeRequest<'_>],
        sampler: Option<(&NativeSampler, &[SamplingRow])>,
    ) -> Result<DecodeBatchOutput, String> {
        if self.failed || requests.is_empty() || requests.len() > self.positions.len() {
            return Err("Batched decode step has no usable request set".into());
        }
        let mut seen = BTreeSet::new();
        let mut rows = Vec::with_capacity(requests.len());
        let mut ids = Vec::with_capacity(requests.len());
        let first_duplicate = requests.len() - self.duplicate_rows.min(requests.len());
        for (index, request) in requests.iter().enumerate() {
            if index >= first_duplicate && index > 0 && request.slot == requests[0].slot
                && request.ids.len() == requests[0].ids.len()
            {
                // A padding duplicate of row 0; its position update below repeats row 0's.
                let first: &BatchPosition = &rows[0];
                let (slot, position) = (first.slot, first.position);
                rows.push(BatchPosition { slot, position });
                // `DS41F_R11_DUPLICATE_NEGATIVE=1` is the gate's negative control only: the
                // copies feed a different token, so their cache writes race row 0's.
                let id: usize = ids[0];
                ids.push(if r11_duplicate_negative() { (id + 1) % geo.vocab } else { id });
                continue;
            }
            let position = self
                .positions
                .get(request.slot)
                .copied()
                .flatten()
                .ok_or("Batched decode request has no prefill state")?;
            if !seen.insert(request.slot)
                || position >= self.max_context
                || request.ids.len() != position + 1
            {
                return Err("Batched decode request does not match its live cache slot".into());
            }
            ids.push(request.ids[position]);
            rows.push(BatchPosition {
                slot: request.slot,
                position,
            });
        }
        // A failed launch may have updated device state. Refuse to reuse it.
        self.failed = true;
        let result = if let Some((single_logits, single_trace)) = self.first_single.take() {
            let first = &rows[0];
            if first.slot != 0 || !first.position.is_multiple_of(2) {
                return Err("First decode trace requires an even prompt in slot 0".into());
            }
            let mut width_one = self.copy_prompt_slot(geo, topo, first.slot, first.position)?;
            let (width_one_logits, width_one_trace) = first_diff::run(|| {
                width_one
                    .forward(
                        geo,
                        topo,
                        weights,
                        &requests[..1],
                        &rows[..1],
                        &ids[..1],
                        None,
                    )?
                    .logits()
            })?;
            let (output, batched_trace) = first_diff::run(|| {
                self.forward(geo, topo, weights, requests, &rows, &ids, None)?
                    .logits()
            })?;
            let batch_row = &output[..single_logits.len()];
            self.first_trace = Some(json!({
                "slot": first.slot, "position": first.position,
                "single_vs_width_one": single_trace.compare(&width_one_trace)?,
                "width_one_vs_batch": width_one_trace.compare(&batched_trace)?,
                "single_vs_batch": single_trace.compare(&batched_trace)?,
                "single_logits_sha256": crate::tapio::sha256_hex(&single_logits),
                "width_one_logits_sha256": crate::tapio::sha256_hex(&width_one_logits),
                "batch_logits_sha256": crate::tapio::sha256_hex(batch_row),
            }));
            DecodeBatchOutput::Logits(output)
        } else {
            self.forward(geo, topo, weights, requests, &rows, &ids, sampler)?
        };
        if self.historical.is_none() {
            weights.finish_original_moe_step()?;
        }
        for row in rows {
            self.positions[row.slot] = Some(row.position + 1);
        }
        self.failed = false;
        Ok(result)
    }

    /// The rank's DSpark feature state, built (eagerly, outside any capture)
    /// on the first forward of a draft-mode engine. `None` without draft rings.
    fn bind_dspark(&mut self, weights: &mut Weights) -> Result<Option<&'static dspark_feature::DsparkFeature>, String> {
        if self.draft_swa.is_empty() {
            return Ok(None);
        }
        if self.dspark.is_none() {
            self.dspark = Some(dspark_feature::shared(weights)?);
        }
        Ok(self.dspark)
    }

    /// The context geometry of a decode step over `rows`: short while every row's position plus
    /// the draft lookahead stays within the short tier (the 32K tier's geometry and graphs, as
    /// on that tier), else long.
    fn step_geometry(rows: &[BatchPosition]) -> layer0::Geometry {
        Self::step_geometry_of(rows.iter().map(|row| row.position).max().unwrap_or(0))
    }

    /// [`Self::step_geometry`] of a step whose largest row position is `position`.
    fn step_geometry_of(position: usize) -> layer0::Geometry {
        layer0::Geometry::for_context(position + KV_LOOKAHEAD + 1)
    }

    fn forward(
        &mut self,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        requests: &[BatchDecodeRequest<'_>],
        rows: &[BatchPosition],
        ids: &[usize],
        sampler: Option<(&NativeSampler, &[SamplingRow])>,
    ) -> Result<DecodeBatchOutput, String> {
        let geometry = Self::step_geometry(rows);
        // A long step of a dual-geometry engine without its long graph selected (`select_verify_graph`;
        // a step other than a verify step, or `DS41F_LONG_DECODE_GRAPH=0`) runs eagerly on the long
        // tables: the short graphs keep their captured inputs and are reattached for the next short
        // step, also after an error.
        let detached = if geometry == layer0::Geometry::Long && layer0::dual_geometry()
            && self.graph_geometry != layer0::Geometry::Long
        {
            self.graph.take()
        } else {
            None
        };
        let result = self.forward_on(geo, topo, weights, requests, rows, ids, sampler, geometry);
        if let Some(graph) = detached {
            self.graph = Some(graph);
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_on(
        &mut self,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        requests: &[BatchDecodeRequest<'_>],
        rows: &[BatchPosition],
        ids: &[usize],
        sampler: Option<(&NativeSampler, &[SamplingRow])>,
        geometry: layer0::Geometry,
    ) -> Result<DecodeBatchOutput, String> {
        if self.draft_pending.is_some() {
            return Err("A decode dispatch cannot run before the pending draft step is read back".into());
        }
        decode_batch_graph::bump_dispatch_epoch();
        let n = rows.len();
        // Map every row's pages up to its position and the draft lookahead.
        if let Some(arena) = self.kv_arena.as_mut() {
            if kv_arena_eager_reclaim() {
                arena.reclaim_idle()?;
            }
            for row in rows {
                arena.grow(row.slot, (row.position + KV_LOOKAHEAD + 1).div_ceil(layer0::KV_ALLOCATION_PAGE))?;
            }
        }
        // Bind the feature state before any copy region, pin plan or capture,
        // and allocate the draft's persistent state before any decode graph warms.
        self.bind_dspark(weights)?;
        self.ensure_draft_state(geo, weights)?;
        // Stage graph inputs into the existing event-owned pinned ring.
        // The graph and sampler run on the same stream and the output tail
        // supplies the barrier before the scheduler can consume results.
        let _copy_region = self.graph.as_ref()
            .is_some_and(decode_batch_graph::BatchGraph::pinned_io)
            .then(crate::copystage::StepRegion::begin);
        let metadata_started = start_if(self.graph.as_ref()
            .is_some_and(decode_batch_graph::BatchGraph::profiling));
        if let Some(graph) = self.graph.as_mut() {
            graph.start_engram_cpu_prefetch(self.max_context, topo, weights, requests)?;
        }
        let key = (geometry, n);
        let new_metadata = !self.metadata_by_width.contains_key(&key);
        if new_metadata {
            let ratios = self.sources.values().map(|source| source.ratio).collect();
            // Metadata remains owned across prefill and cannot borrow a
            // step-local allocator slot.
            let metadata = crate::allocpool::outside_slots(|| {
                let swa_index = NativeSwaDecodeIndex::new(n, &self.swa_geo)?;
                BatchMetadata::new(geo, &self.swa_geo, rows, self.pages_per_slot, ratios, swa_index, geometry)
            })?;
            self.metadata_by_width.insert(key, metadata);
        }
        let mut metadata = self.metadata_by_width.remove(&key).unwrap();
        metadata.set_placeholder(self.placeholder_mask.is_some())?;
        weights.set_decode_mode(true);
        weights.set_forward_capacity(layer0::ENGINE_MAX_TOKENS);
        // The private graph placeholder repeats the same token, position and
        // slot for its entire lifetime. Its graph reads these stable inputs.
        if self.graph.as_ref().is_some_and(decode_batch_graph::BatchGraph::captures_metadata) {
            if !weights.has_native_token_embedding() {
                return Err("Original graph metadata requires the original token embedding path".into());
            }
            metadata.prepare_graph_inputs(rows, &self.swa_geo)?;
        } else if new_metadata || self.placeholder_mask.is_none() || self.graph.is_none() {
            if weights.has_native_token_embedding() {
                metadata.stage(rows, &self.swa_geo, None)?;
                if !self.graph.as_ref().is_some_and(decode_batch_graph::BatchGraph::captures_text) {
                    weights.gather_native_token_embedding(geo, ids, &metadata.residual)?;
                }
            } else {
                let input_bits = model40::embedding_bits(weights, ids, geo.vocab, geo.hidden)?;
                metadata.stage(rows, &self.swa_geo, Some(&input_bits))?;
            }
            if self.placeholder_mask.is_some() && layer0::resident_capture_constants_enabled()
                && !metadata.uses_shared_inputs()
            {
                stage_placeholder_query_indices(&mut metadata)?;
            }
        }
        if let Some(historical) = &mut self.historical {
            historical.stage(rows)?;
        }
        let mut graph = self.graph.take();
        let result = if let Some(graph) = &mut graph {
            crate::allocpool::in_graph_workspace(graph.workspace(), || {
                graph.forward(self, geo, topo, weights, requests, rows, ids, &mut metadata, sampler,
                    since(metadata_started))
            })
        } else {
            let owner = weights.native_engram();
            let mut owner = owner.as_ref().map(|owner| owner.borrow_mut());
            let mut native = owner.as_deref_mut().map(|owner| {
                begin_native_engram(owner, requests, self.placeholder_mask.is_some())
            }).transpose()?;
            let mut scratch = self.device_body(geo, topo, weights, requests, rows, ids, &mut metadata, None,
                native.as_mut().map(NativeEngramForward::Eager), None)?;
            if let Some(native) = native {
                native.finish()?;
            }
            self.output_tail(geo, topo, weights, n, &mut scratch, false, sampler, None, None)
        };
        self.graph = graph;
        self.metadata_by_width.insert(key, metadata);
        result
    }

    fn device_body(
        &mut self,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        requests: &[BatchDecodeRequest<'_>],
        rows: &[BatchPosition],
        ids: &[usize],
        metadata: &mut BatchMetadata,
        mut engram: Option<&mut BTreeMap<usize, (Buffer, Buffer)>>,
        mut native_engram: Option<NativeEngramForward<'_, '_>>,
        mut captured_direct_moe_layers: Option<&mut usize>,
    ) -> Result<Scratch, String> {
        let n = rows.len();
        let placeholder = self.placeholder_mask.as_ref();
        let historical = self.historical.is_some();
        if historical && crate::native_prefill_projection::requested() {
            return Err("Original current-hidden projection cannot use the historical decode branch".into());
        }
        let original_sf = layer0::original_i32_sf_requested();
        if original_sf && (historical || layer0::prefill_diag_enabled()
            || first_diff::enabled() || !(1..=192).contains(&n))
        {
            return Err("Original I32 SF requires production decode without historical or tap diagnostics".into());
        }
        let packed_mla = !historical && packed_mla_optimization_allowed();
        let original_mla_owners = layer0::original_mla_owners_requested();
        if original_mla_owners && (historical || !packed_mla || layer0::prefill_diag_enabled()) {
            return Err("Original FlashMLA owners require the trace-free ordinary decode path".into());
        }
        let retain_lse = !original_mla_owners && !(packed_mla && layer0::drop_unused_mla_lse_in_graph());
        let bind_mla_inputs = packed_mla
            && std::env::var("DS41F_R10_MLA_BIND_INPUTS_DIRECT").as_deref() == Ok("1");
        let reuse_mla_context = original_mla_owners || (packed_mla
            && cudamem::torch_model_capture_active()
            && !layer0::prefill_diag_enabled()
            && std::env::var("DS41F_R10_MLA_REUSE_NATIVE_CONTEXT").as_deref() == Ok("1"));
        let mut original_mla_owner_layers = 0;
        let packed_s14 = !historical && !original_sf && use_packed_s14(geo, n);
        let native_qa_norm = layer0::native_qa_norm_requested()
            && packed_mla
            && n == 1
            && crate::allocpool::graph_workspace() != 0
            && !layer0::prefill_diag_enabled();
        let mut native_qa_norm_strided = false;
        if placeholder.is_none() && !original_sf {
            let width8 = layer0::native_qa_norm_width8_requested();
            let width32 = layer0::native_qa_norm_width32_requested();
            if width8 || width32 {
                let expected_width = if width32 { 32 } else { 8 };
                if !packed_mla || (n, self.positions.len(), topo.layers) != (expected_width, expected_width, 40)
                    || crate::allocpool::graph_workspace() == 0 || layer0::prefill_diag_enabled()
                    || !native_qa_norm_strided_positions(expected_width, self.max_context, rows)
                {
                    return Err(
                        "Strided Q-a RMSNorm requires the complete admitted real request graph without taps".into(),
                    );
                }
                native_qa_norm_strided = true;
            }
        }
        if !historical {
            metadata.swa_index.expand()?;
        }
        let mut scratch = Scratch::default();
        if !historical && layer0::original_moe_sym_handoff_requested() {
            let (force, valid) = metadata.original_gate_inputs()?;
            scratch.insert("moe_force_random", force);
            scratch.insert("moe_valid_tokens", valid);
        }
        if let Some(mask) = placeholder {
            if !layer0::resident_capture_constants_enabled() && !metadata.uses_shared_inputs() {
                stage_placeholder_query_indices(metadata)?;
            }
            if !layer0::original_moe_sym_handoff_requested() {
                scratch.insert("moe_valid_tokens", Buffer::borrowed(mask));
            }
        }
        let no_taps = Taps::default();
        let mut shares = ShareCache::new(topo.kv_sources.clone(), topo.index_sources.clone());
        let scopes = topo.scopes();
        let mut selection = None;
        let reuse_index_schedules = !historical
            && std::env::var("DS41F_R10_REUSE_PAGED_INDEX_SCHEDULES").as_deref() == Ok("1");
        // Stage fresh schedules from the live inputs during each forward. In
        // a capture the producer nodes replay before the consumers, and the
        // Torch private pool retains their storage after this Rust scope ends.
        let mut index_schedules = BTreeMap::<usize, NativePagedIndexSchedules>::new();
        let original_decode_candidates = !historical && original_decode_candidates_requested();
        if original_decode_candidates && !reuse_index_schedules {
            return Err("Original decode candidates require one paged index schedule owner per ratio".into());
        }
        let native_mhc = super::native_mhc_decode::admit(false)?;
        let mut mhc = native_mhc.then(|| model40::mhc_boundary::Walk::decode(topo.layers));
        let original_moe = !historical && layer0::original_moe_sym_handoff_requested();
        let mut original_moe_layers = 0;
        let direct_moe = if original_moe {
            if !native_mhc || !matches!(n, 1 | 8 | 32 | 192) || topo.layers != 40 {
                return Err("Original MegaMoE requires the pinned packed decode with native mHC".into());
            }
            Some(layer0::DirectMoeInputs::for_original(geo, weights, n)?)
        } else if captured_direct_moe_layers.is_some() && layer0::r11_direct_moe_inputs() {
            if !packed_mla || !native_mhc || topo.layers != 40 || historical {
                return Err("Direct MegaMoE inputs require the packed native-mHC 40-layer decode".into());
            }
            Some(layer0::DirectMoeInputs::for_r11_capture(geo, weights, n)?)
        } else if captured_direct_moe_layers.is_some()
            && std::env::var("DS41F_R10_MOE_DIRECT_SYM_INPUTS").as_deref() == Ok("1")
        {
            let closed_loop = self.max_context == 32
                && std::env::var("DS41F_R10_CLOSED_LOOP_GRAPH").as_deref() == Ok("1")
                && std::env::var("DS41F_R10_CLOSED_LOOP_PLACEHOLDER_GRAPH").as_deref() == Ok("1");
            // Packed numerical and long-run probes use a single real graph
            // with the same width-one symmetric inputs as the dual-graph run.
            let real_probe = matches!(self.max_context, 32 | 144)
                && placeholder.is_none()
                && std::env::var("DS41F_R10_BATCH_GRAPH").as_deref() == Ok("1");
            if !packed_mla || !native_mhc || n != 1 || !(closed_loop || real_probe)
                || topo.layers != 40 || layer0::prefill_diag_enabled()
                || layer0::gate_diag_enabled() || crate::moe_oracle::enabled()
            {
                return Err("Direct MegaMoE inputs require an admitted N16/C8 packed Torch graph".into());
            }
            Some(layer0::DirectMoeInputs::for_capture(geo, weights)?)
        } else {
            None
        };
        // The DSpark feature hook (`dspark_feature`), bound by `forward`.
        let dspark = self.dspark;
        if !self.draft_swa.is_empty() && (dspark.is_none() || historical || self.native_kv.is_none()) {
            return Err("DSpark draft features require the bound native-KV decode owner".into());
        }
        let mut dspark_inputs = 0;
        for layer in 0..topo.layers {
            // Per-layer intermediates skip or poison their zero fill under
            // `DS41F_R11_TRANSIENT_ZEROS` (`DS41F_R11_DECODE_TRANSIENT_ZEROS=1`).
            let _transient = crate::allocpool::enter_decode_transient();
            let mut mla_context = None;
            let mut current_hidden = None;
            weights.set_layer(layer);
            let plan = if let Some(walk) = &mut mhc {
                walk.begin(
                    layer,
                    topo.engram.contains(&layer),
                    topo.engram.contains(&(layer + 1)),
                )?
            } else {
                model40::mhc_boundary::Plan {
                    native_input: false,
                    defer_tail: false,
                }
            };
            if plan.native_input {
                let _scope = (engram.is_some() || matches!(native_engram, Some(NativeEngramForward::Graph(_))))
                    .then(|| crate::allocpool::enter_step("mhc_cross_layer"));
                if n == 1 {
                    layer0::mega_mhc_attn_execute_decode(geo, weights, &mut scratch, false)?;
                } else {
                    layer0::mega_mhc_attn_execute(geo, n, weights, &mut scratch, false)?;
                }
            }
            // Hook H1 (`dspark_feature`): the attention-input HC trunk of a target layer,
            // after its mHC pre step (DeepInfer `_store_dflash_input(residual.residual)`,
            // decoder_layer.py:144-145).
            if let (Some(feature), Some(index)) = (dspark, dspark_feature::target_index(layer)) {
                if index != dspark_inputs || topo.engram.contains(&layer) {
                    return Err(format!("DSpark target layer {layer} is out of order or an Engram layer"));
                }
                // Step scope: graph-time allocations come from this workspace's slots, which
                // the eager warm walk records, never from the shared size-class pool.
                let _scope = crate::allocpool::enter_step("r11_dspark_h1");
                feature.store_input(layer0::scratch_get(&scratch, "trunk_attn")?, n, index)
                    .map_err(|error| format!("batch layer {layer} DSpark input: {error}"))?;
                dspark_inputs += 1;
            }
            let source = shares.kv_source_for(layer).unwrap_or(layer);
            for step in crate::native_prefill_projection::ordered_attention_steps(
                model40::layer_steps(layer, &scopes))? {
                let _scope = (engram.is_some() || matches!(native_engram, Some(NativeEngramForward::Graph(_))))
                    .then(|| crate::allocpool::enter_step(step.id));
                if step.id == "s5_q_a_kv_proj" {
                    current_hidden = crate::native_prefill_projection::CurrentHiddenProjection::prepare(
                        geo, weights, &scratch, n)?;
                }
                let result = match step.id {
                    "s19_tail_post_mix" if plan.defer_tail => Ok(()),
                    "s2a_hc_prenorm" | "s2b_hc_mix_reduce" | "s2c_hc_split_sinkhorn"
                        if plan.native_input =>
                    {
                        Ok(())
                    }
                    "s15_mhc_post_pre" if original_moe => {
                        let inputs = direct_moe.as_ref().ok_or("Missing original MegaMoE inputs")?;
                        layer0::mega_mhc_ffn_execute_direct(geo, weights, &mut scratch, inputs)
                            .map(|_| ())
                    }
                    "s15_mhc_post_pre" if native_mhc && (n == 1 || direct_moe.is_some()) => {
                        if let Some(inputs) = &direct_moe {
                            layer0::mega_mhc_ffn_execute_direct(geo, weights, &mut scratch, inputs)
                        } else {
                            layer0::mega_mhc_ffn_execute_decode(geo, weights, &mut scratch, false)
                        }
                        .map(|_| ())
                    }
                    "s17_moe_gate" | "s18_moe" if direct_moe.is_some() => {
                        let inputs = direct_moe.as_ref().unwrap();
                        layer0::execute_direct_moe_step(step, geo, weights, &mut scratch, inputs)
                            .and_then(|_| {
                                if step.id == "s18_moe" {
                                    let completed = if original_moe { &mut original_moe_layers } else {
                                        captured_direct_moe_layers.as_deref_mut()
                                            .expect("legacy direct inputs require a capture receipt")
                                    };
                                    if *completed != layer {
                                        return Err("Direct MegaMoE layers must launch once in order".into());
                                    }
                                    *completed += 1;
                                }
                                Ok(())
                            })
                    }
                    "s0_input"
                    | "i3_indexer_sparse_attn"
                    | "c2_shared_kv_attn"
                    | "cand1_select_blocks"
                    | "cand2_topk_in_candidates" => Ok(()),
                    "s7_kv_norm_rope" if historical => {
                        historical_store_swa(geo, weights, &scratch, &self.swa[layer], metadata, n, self.max_context)
                    }
                    "s7_kv_norm_rope" if self.native_kv.is_some() => {
                        let native = self.native_kv.as_ref().unwrap();
                        let kv = layer0::scratch_get(&scratch, "kv_proj")?;
                        let norm = weights.kv_norm_weight()?;
                        let rope = weights.kv_norm_resident_mut().cos_sin(
                            geo.rope_variant(layer),
                            self.max_context,
                            self.max_context,
                        )?;
                        native.store_swa(
                            &self.swa[layer],
                            kv,
                            &norm,
                            &rope,
                            &metadata.positions_device,
                            &metadata.swa_slots_device,
                        )
                    }
                    "s7_kv_norm_rope" => {
                        let kv = layer0::scratch_get(&scratch, "kv_proj")?;
                        let norm = weights.kv_norm_weight()?;
                        layer0::kv_store_rows_device(
                            geo,
                            layer,
                            &self.swa_geo,
                            &mut self.swa[layer],
                            &norm,
                            kv,
                            &metadata.positions,
                            &metadata.swa_slots,
                            self.max_context,
                            false,
                            weights.kv_norm_resident_mut(),
                        )
                        .map(|_| ())
                    }
                    "c1_compress_kv" | "c1b_compress_kv_ratio1" if historical => {
                        self.historical.as_mut().unwrap()
                            .append(geo, weights, &scratch, &self.index_rope)
                    }
                    "c1_compress_kv" | "c1b_compress_kv_ratio1" => {
                        let cache = self.sources.get_mut(&layer).ok_or_else(|| {
                            format!("No compressed cache at source layer {layer}")
                        })?;
                        cache.append(
                            geo,
                            weights,
                            &scratch,
                            rows,
                            &metadata.ratios[&cache.ratio],
                            &metadata.state_ids,
                            &metadata.context_lengths,
                            &self.index_rope,
                            self.native_kv.as_ref(),
                            current_hidden.as_ref(),
                        )
                    }
                    "s5_q_a_kv_proj" if original_sf => {
                        layer0::execute_original_i32_s5(step, geo, weights, &mut scratch, n, false)
                    }
                    "s8_q_a_norm" if original_sf => {
                        layer0::execute_original_i32_qa_norm(geo, weights, &mut scratch, n)
                    }
                    "s5_q_a_kv_proj" if native_qa_norm_strided => {
                        layer0::execute_strided_q_a_projection(step, geo, weights, &mut scratch, n)
                    }
                    "s8_q_a_norm" if native_qa_norm_strided => {
                        layer0::execute_native_qa_norm_strided(geo, weights, &mut scratch, n)
                    }
                    "s8_q_a_norm" if native_qa_norm => {
                        layer0::execute_native_qa_norm(geo, weights, &mut scratch)
                    }
                    "i1_indexer_qk_pack" => index_query(
                        geo,
                        weights,
                        &mut scratch,
                        &metadata.positions_device,
                        &self.index_rope,
                        n,
                        if historical { IndexQueryMode::Historical }
                        else if original_sf { IndexQueryMode::DecodeOriginalSf }
                        else { IndexQueryMode::Decode { native_qa_norm } },
                    ),
                    "i2_indexer_select" if historical => {
                        let state = self.historical.as_mut().unwrap();
                        selection = Some((source, state.select(geo, weights, &scratch, source, &self.index_rope)?));
                        Ok(())
                    }
                    "i2_indexer_select" => {
                        let cache = &self.sources[&source];
                        let ratio = &metadata.ratios[&cache.ratio];
                        let schedules = reuse_index_schedules
                            .then(|| index_schedules.entry(cache.ratio).or_default());
                        let indices = select(
                            geo, topo, weights, &scratch, cache,
                            &ratio.paged, &ratio.valid_lengths, n, schedules, current_hidden.as_ref(),
                            original_decode_candidates,
                        )?;
                        selection = Some((
                            source,
                            BatchSelection {
                                indices,
                                lens: Buffer::borrowed(&ratio.attention_lengths),
                            },
                        ));
                        Ok(())
                    }
                    "s11_attention" => {
                        let compressed = if geo.ratio(layer) >= 1 {
                            let (owner, index) = selection
                                .as_ref()
                                .ok_or_else(|| format!("Missing selection for layer {layer}"))?;
                            if *owner != source {
                                return Err(format!("Selection owner {owner} does not match KV source {source} at layer {layer}"));
                            }
                            Some((
                                if let Some(historical) = &self.historical {
                                    historical.page(source)?.kv_tensor()
                                } else {
                                    self.sources[&source].main.kv_tensor()
                                },
                                &index.indices,
                                // The original sparse CA uses -1 in the indices,
                                // with no separate per-query FlashMLA length.
                                (!original_decode_candidates).then_some(&index.lens),
                            ))
                        } else {
                            None
                        };
                        attention(
                            geo,
                            weights,
                            &mut scratch,
                            n,
                            &self.swa[layer],
                            &metadata.swa_index,
                            &metadata.positions_device,
                            self.max_context,
                            compressed
                                .as_ref()
                                .map(|(page, indices, lens)| (page, *indices, *lens)),
                            retain_lse,
                            bind_mla_inputs,
                            reuse_mla_context,
                        )
                        .map(|context| { mla_context = context; })
                    }
                    "e1_engram_hash" | "e2_engram_fetch" if native_engram.is_some() => Ok(()),
                    "e3_engram_kv_proj" if native_engram.is_some() => {
                        native_engram.as_mut().unwrap().project(layer, &mut scratch)
                    }
                    "e1_engram_hash" if engram.is_some() => Ok(()),
                    "e2_engram_fetch" if engram.is_some() => decode_batch_graph::take_engram_pages(
                        engram.as_deref_mut().unwrap(), layer, &mut scratch,
                    ),
                    "e1_engram_hash" => {
                        let mut entries = Vec::with_capacity(n * et::ENTRIES_PER_TOKEN);
                        if placeholder.is_some() {
                            entries.extend(placeholder_engram_rows(layer)?);
                        } else {
                            for request in requests {
                                entries.extend(decode_engram_rows(
                                    layer,
                                    request.ids,
                                    request.ids.len() - 1,
                                )?);
                            }
                        }
                        let mut buffer = Buffer::host(&[n, et::ENTRIES_PER_TOKEN], dtype::I32);
                        buffer.upload(&i32_bytes(&entries))?;
                        scratch.insert("engram_rows", buffer);
                        Ok(())
                    }
                    "s14_out_proj" if packed_s14 || original_sf => {
                        layer0::execute_s14_out_proj(geo, n, weights, &mut scratch, false, packed_s14, original_sf)
                            .map(|_| {
                                static OBSERVED: std::sync::Once = std::sync::Once::new();
                                OBSERVED.call_once(|| eprintln!("DS41F_R10_OBSERVED_S14_PACKED_SF"));
                            })
                    }
                    _ => model40::execute_row(
                        step,
                        geo,
                        n,
                        ids,
                        weights,
                        &no_taps,
                        (layer == 0 && step.id == "s1_expand")
                            .then_some(layer0::ResidualRows::Staged(&metadata.residual)),
                        &mut scratch,
                        &mut shares,
                        false,
                        Handoff::Scratch,
                    )
                    .map(|_| ()),
                };
                result.map_err(|error| format!("batch layer {layer} {}: {error}", step.id))?;
                if step.id == "s13_wv_einsum" {
                    if let Some(owner) = mla_context.take() {
                        scratch.remove("context_fp8");
                        scratch.remove("context_sf");
                        scratch.remove("context_lse");
                        owner.release()?;
                        original_mla_owner_layers += usize::from(original_mla_owners);
                        static OBSERVED: std::sync::Once = std::sync::Once::new();
                        OBSERVED.call_once(|| eprintln!("DS41F_R10_OBSERVED_MLA_REUSE_NATIVE_CONTEXT"));
                    }
                }
                let trace_scratch =
                    (step.id != "s19_tail_post_mix" || !plan.defer_tail).then_some(&scratch);
                first_diff::record(layer, step.id, trace_scratch)?;
            }
            if mla_context.is_some() {
                return Err(format!("Batch layer {layer} did not consume its FlashMLA context"));
            }
            if let Some(walk) = &mut mhc {
                walk.finish(layer)?;
            }
            if layer + 1 < topo.layers && !plan.defer_tail {
                model40::hand_off(&mut scratch)?;
            }
        }
        if let Some(walk) = &mhc {
            walk.complete()?;
        }
        // Hooks H2-H4 (`dspark_feature`) after the last layer (DeepInfer
        // `dflash.update_main_cache`, deepseek.py:220-223): every row, padding duplicates
        // included, writes its main key at its SWA slot.
        if let Some(feature) = dspark {
            if dspark_inputs != dspark_feature::FEATURE_LAYERS {
                return Err("DSpark decode did not store every target-layer feature".into());
            }
            let native = self.native_kv.as_ref().ok_or("DSpark draft rings require the native decode KV store")?;
            let rope = dspark_feature::draft_rope(geo, weights, self.max_context)?;
            // Step scope: the GEMMs' f32 scale expansions must come from this workspace's
            // slots. Outside a step they use the shared size-class pool, where an eager draft
            // step between the warm walk and the capture can take the cached block (same
            // 122,880-byte class as the draft's [160, 192] index) and force a cudaMalloc
            // inside the capture (CUDA error 900, seen on the device).
            let _scope = crate::allocpool::enter_step("r11_dspark_h2h4");
            feature.project_and_store(geo, n, native, &self.draft_swa, &rope,
                &metadata.positions_device, &metadata.swa_slots_device)?;
        }
        if let Some(inputs) = direct_moe {
            if original_moe {
                if original_moe_layers != topo.layers {
                    return Err("Original MegaMoE decode did not launch all layers".into());
                }
                eprintln!("DS41F_R10_OBSERVED_ORIGINAL_MOE_SYM_HANDOFF width={n} capture={} placeholder={} layers={original_moe_layers} shared_sf_pitch={}",
                    cudamem::capture_active(), placeholder.is_some(),
                    inputs.original_shared_pitch().ok_or("Missing original shared SF")?);
            } else if captured_direct_moe_layers.as_deref().copied() != Some(topo.layers) {
                return Err("Direct MegaMoE capture did not launch all layers".into());
            }
            for key in ["ffn_cast", "ffn_cast_sf", "topk_idx", "topk_weights", "mega_ffn_shared_sf"] {
                scratch.remove(key);
            }
        }
        if original_mla_owners {
            if original_mla_owner_layers != topo.layers {
                return Err("Original FlashMLA output ownership did not cover every decode layer".into());
            }
            eprintln!("DS41F_R10_OBSERVED_ORIGINAL_MLA_OWNERS width={n} capture={} placeholder={} layers={original_mla_owner_layers} output_copies=0",
                cudamem::capture_active(), placeholder.is_some());
        }
        if reuse_index_schedules {
            let [dense_generated, dense_reused, sparse_generated, sparse_reused] =
                index_schedules.values().fold([0; 4], |mut totals, scope| {
                    for (total, count) in totals.iter_mut().zip(scope.counts) {
                        *total += count;
                    }
                    totals
                });
            eprintln!(
                "DS41F_R10_OBSERVED_PAGED_INDEX_SCHEDULE_REUSE width={n} capture={} placeholder={} dense_generated={dense_generated} dense_reused={dense_reused} sparse_generated={sparse_generated} sparse_reused={sparse_reused}",
                cudamem::torch_model_capture_active(), placeholder.is_some(),
            );
        }
        if original_decode_candidates {
            let [source, compact_lens, restore] = index_schedules.values().fold([0; 3], |mut sums, scope| {
                for (sum, count) in sums.iter_mut().zip(scope.candidate_counts) {
                    *sum += count;
                }
                sums
            });
            eprintln!(
                "DS41F_R10_OBSERVED_ORIGINAL_DECODE_CANDIDATES width={n} capture={} placeholder={} source={source} compact_lens={compact_lens} restore={restore}",
                cudamem::torch_model_capture_active(), placeholder.is_some(),
            );
        }
        Ok(scratch)
    }

    fn model_output_norm(
        geo: &Geo,
        n: usize,
        weights: &mut Weights,
        scratch: &mut Scratch,
    ) -> Result<(), String> {
        let tail = model40::tail_steps();
        let norm = tail
            .first()
            .filter(|step| step.id == "s20_out_norm")
            .ok_or("Missing model final norm")?;
        layer0::execute(
            norm, geo, n, weights, &Taps::new(), None, scratch, false, Handoff::Scratch,
        )?;
        Ok(())
    }

    fn hand_off_captured_output(
        geo: &Geo,
        n: usize,
        weights: &mut Weights,
        scratch: &mut Scratch,
        output: &mut Buffer,
    ) -> Result<(), String> {
        Self::model_output_norm(geo, n, weights, scratch)?;
        // The original graph copies its normalized hidden state into the
        // stable output slot before the head and sampler consume it.
        let normalized = layer0::scratch_get(scratch, layer0::OUT_NORM_BF16)?;
        output.copy_from(normalized, 0, 0, output.bytes_len())?;
        scratch.insert(layer0::OUT_NORM_BF16, Buffer::borrowed(output));
        Ok(())
    }

    fn output_tail(
        &self,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        n: usize,
        scratch: &mut Scratch,
        normalized_in_model: bool,
        sampler: Option<(&NativeSampler, &[SamplingRow])>,
        prestaged_sampler_inputs: Option<&PrestagedSamplerInputs>,
        mut profile: Option<&mut ReplayDurations>,
    ) -> Result<DecodeBatchOutput, String> {
        let started = start_if(profile.is_some());
        if normalized_in_model {
            let hidden = layer0::scratch_get(scratch, layer0::OUT_NORM_BF16)?;
            if hidden.shape != [n, geo.hidden] || hidden.dtype != dtype::BF16 || !hidden.is_device() {
                return Err("Captured model output has an invalid normalized hidden descriptor".into());
            }
        }
        if self.historical.is_some() || sampler.is_some() {
            if !normalized_in_model {
                Self::model_output_norm(geo, n, weights, scratch)?;
            }
            let hidden = layer0::scratch_get(scratch, layer0::OUT_NORM_BF16)?;
            let logits = layer0::lm_head_device(geo, n, weights, hidden)?;
            if let Some(profile) = profile.as_deref_mut() {
                profile.final_norm_and_head = since(started);
            }
            if self.placeholder_mask.is_some() {
                let (sampler, _) = sampler.ok_or("Placeholder decode needs its native sampler")?;
                sampler.sample_placeholder_profiled(&logits, profile)?;
                return Ok(DecodeBatchOutput::Placeholder);
            }
            if self.historical.is_some() || packed_prefill_post_publication_reset_enabled() {
                let row_bytes = geo.vocab * size_of::<f32>();
                let mut tokens = Vec::with_capacity(n);
                for index in 0..n {
                    let row = Buffer::columns(&logits, index * row_bytes, &[geo.vocab], &[1]);
                    let scalars = layer0::top2_row_entry(true, &row, weights)?
                        .ok_or("Historical top2 policy requires the original device entry")?;
                    let row = ds41f_shim::top2::Top2Row::parse(scalars.bytes())?;
                    let top = Top2::from_row_top2(&row)?;
                    if top.nonfinite != 0 || top.top1 >= geo.vocab {
                        return Err("Historical top2 policy got invalid decode scalars".into());
                    }
                    tokens.push(top.top1);
                }
                cudamem::device_sync()?;
                return Ok(DecodeBatchOutput::Tokens(tokens));
            }
            let (sampler, sampling_rows) = sampler.ok_or("Missing native decode sampler")?;
            return Ok(DecodeBatchOutput::Tokens(
                sampler.sample_profiled(&logits, sampling_rows, prestaged_sampler_inputs, profile)?,
            ));
        }
        let _logits_scope = layer0::LogitsRowScope::enter(true);
        layer0::set_logits_full(true);
        let mut taps = Taps::default();
        for step in model40::tail_steps().iter().skip(usize::from(normalized_in_model)) {
            let mut produced = layer0::execute(
                step,
                geo,
                n,
                weights,
                &taps,
                None,
                scratch,
                true,
                Handoff::Scratch,
            )?;
            first_diff::record(topo.layers - 1, step.id, Some(scratch))?;
            taps.0.append(&mut produced.0);
        }

        // The full-logit path returns its row inside the head call.
        if let Some(profile) = profile {
            profile.output_wait = since(started);
        }
        let logits = taps
            .0
            .into_iter()
            .find(|tap| tap.name == "t14_logits")
            .ok_or_else(|| "Batched decode did not return full vocabulary logits".to_string())?;
        if logits.shape != [n, geo.vocab] || logits.bytes.len() != n * geo.vocab * 4 {
            return Err(format!(
                "Unexpected batched logits shape {:?}",
                logits.shape
            ));
        }
        Ok(DecodeBatchOutput::Logits(logits.bytes))
    }
}

fn stage_placeholder_query_indices(metadata: &mut BatchMetadata) -> Result<(), String> {
    for ratio in metadata.ratios.values_mut() {
        ratio.paged.query_index.upload(&PLACEHOLDER_QUERY_INDEX.to_le_bytes())?;
    }
    Ok(())
}

// This owner reproduces the frozen historical dense path only. The
// candidate still uses the original DeepInfer paged K path above.
enum HistoricalBatch {
    N16(HistoricalDenseBatch<16>),
    N512(HistoricalDenseBatch<512>),
}

impl HistoricalBatch {
    fn prompt(&self) -> usize {
        match self { Self::N16(_) => 16, Self::N512(_) => 512 }
    }

    fn stage(&mut self, rows: &[BatchPosition]) -> Result<(), String> {
        match self { Self::N16(b) => b.stage(rows), Self::N512(b) => b.stage(rows) }
    }

    fn append(&mut self, geo: &Geo, weights: &mut Weights, scratch: &Scratch, rope: &Buffer) -> Result<(), String> {
        match self {
            Self::N16(b) => b.append(geo, weights, scratch, rope),
            Self::N512(b) => b.append(geo, weights, scratch, rope),
        }
    }

    fn select(&self, geo: &Geo, weights: &mut Weights, scratch: &Scratch, layer: usize,
              rope: &Buffer) -> Result<BatchSelection, String> {
        match self {
            Self::N16(b) => b.select(geo, weights, scratch, layer, rope),
            Self::N512(b) => b.select(geo, weights, scratch, layer, rope),
        }
    }

    fn page(&self, layer: usize) -> Result<&PackedCache, String> {
        let page = match self {
            Self::N16(b) => b.sources.get(&layer).map(|(source, _)| &source.page),
            Self::N512(b) => b.sources.get(&layer).map(|(source, _)| &source.page),
        };
        page.ok_or_else(|| format!("Missing historical page for source layer {layer}"))
    }

    fn extend_addresses(&self, addresses: &mut Vec<usize>, replay_bindings: bool) {
        match self {
            Self::N16(b) => b.extend_addresses(addresses, replay_bindings),
            Self::N512(b) => b.extend_addresses(addresses, replay_bindings),
        }
    }
}

struct HistoricalDenseBatch<const PROMPT: usize> {
    sources: BTreeMap<usize, (HistoricalSource<PROMPT>, HistoricalReplay<PROMPT>)>,
    identity_rope: Buffer,
    zero_position: Buffer,
}

impl<const PROMPT: usize> HistoricalDenseBatch<PROMPT> {
    fn extend_addresses(&self, addresses: &mut Vec<usize>, replay_bindings: bool) {
        if replay_bindings {
            addresses.extend([&self.identity_rope, &self.zero_position].map(Buffer::address));
        }
        for (source, replay) in self.sources.values() {
            addresses.extend(source.addresses());
            if replay_bindings {
                addresses.extend(replay.compress_blocks.iter().chain([
                    &replay.context_lengths, &replay.rope_position, &replay.dense_start,
                    &replay.dense_end, &replay.attention_lengths, &replay.key_positions,
                ]).map(Buffer::address));
            }
        }
    }

    fn new(geo: &Geo, topo: &Topology, width: usize) -> Result<Self, String> {
        let mut sources = BTreeMap::new();
        for &layer in &topo.kv_sources {
            let source = HistoricalSource::<PROMPT>::with_lanes(geo, layer, width)?;
            let replay = HistoricalReplay::new(&source);
            sources.insert(layer, (source, replay));
        }
        let mut identity = vec![0f32; geo.rope_dim];
        identity[..geo.rope_dim / 2].fill(1.0);
        Ok(Self {
            sources,
            identity_rope: Buffer::from_bytes(&[1, geo.rope_dim], dtype::F32, f32_le(&identity)),
            zero_position: Buffer::zeros(&[1], dtype::I32),
        })
    }

    fn stage(&mut self, rows: &[BatchPosition]) -> Result<(), String> {
        for (source, replay) in self.sources.values_mut() {
            replay.stage(source, rows.iter().map(|r| (r.slot, r.position)))?;
        }
        Ok(())
    }

    fn append(
        &mut self,
        geo: &Geo,
        weights: &mut Weights,
        scratch: &Scratch,
        rope: &Buffer,
    ) -> Result<(), String> {
        let rows = HistoricalSource::<PROMPT>::READ_ROWS + 1;
        let (source, replay) = self.sources.get_mut(&weights.layer()).ok_or("Missing historical compressor source")?;
        let n = source.lanes();
        let ratio = source.page.ratio;
        let input = layer0::scratch_get(scratch, "attn_normed")?;
        let score = if ratio == 2 {
            layer0::decoder_compressor_projection_device(geo, n, weights, "wgate", input)?
        } else {
            Buffer::zeros(&[n, KV_HEAD_DIM], dtype::F32)
        };
        let latent = layer0::decoder_compressor_projection_device(geo, n, weights, "wkv", input)?;
        let full = Buffer::zeros(&[n, KV_HEAD_DIM], dtype::BF16);
        for (slice, blocks) in replay.compress_blocks.iter().enumerate() {
            compress_decode_slice(&score, &latent, &source.ring, blocks,
                &replay.context_lengths, &full, n, slice, ratio)?;
        }
        let norm = resident(weights, "layers.0.attn.compressor.norm.weight", &[KV_HEAD_DIM], dtype::BF16)?;
        for lane in 0..n {
            let row = Buffer::reinterpreted_at(&full, lane * KV_HEAD_DIM * 2, &[1, KV_HEAD_DIM], &[KV_HEAD_DIM as i64, 1]);
            let roped = norm_compressed(geo, &row, &norm, &replay.rope_position, rope)?;
            let store = Buffer::reinterpreted_at(&source.store_slot, lane * 4, &[1], &[1]);
            let mut page = source.lane_page(lane)?;
            page.store_rows_at_device_slot(&store, &roped)?;
            let mirror = Buffer::reinterpreted_at(
                &source.pre_rope, lane * rows * KV_HEAD_DIM * 2,
                &[rows, 1, KV_HEAD_DIM], &[KV_HEAD_DIM as i64, KV_HEAD_DIM as i64, 1],
            );
            let out_row = Buffer::reinterpreted_at(&source.out_row, lane * 4, &[1], &[1]);
            let input = Buffer::reinterpreted_at(&row, 0, &[1, 1, KV_HEAD_DIM], &[KV_HEAD_DIM as i64, KV_HEAD_DIM as i64, 1]);
            let mut args = kv_norm_args(geo, &input, &norm, &self.zero_position, &self.identity_rope, &mirror);
            args.out_row_offset = out_row.ptr();
            checked_historical_kv_norm(&args)?;
        }
        Ok(())
    }

    fn select(
        &self,
        geo: &Geo,
        weights: &mut Weights,
        scratch: &Scratch,
        source_layer: usize,
        rope: &Buffer,
    ) -> Result<BatchSelection, String> {
        let rows = HistoricalSource::<PROMPT>::READ_ROWS;
        let (source, replay) = self.sources.get(&source_layer).ok_or("Missing historical index source")?;
        let n = source.lanes();
        let pitch = source.page.page * (source.page.num_blocks / n);
        let copy_rows = source.dense_key_rows();
        let wk = resident(weights, &format!("layers.{source_layer}.attn.indexer.wk.weight"), &[128, KV_HEAD_DIM], dtype::BF16)?;
        let knorm = resident(weights, &format!("layers.{source_layer}.attn.indexer.k_norm.weight"), &[128], dtype::BF16)?;
        // The original dense selector returns absolute columns. Set the
        // packed K base to that lane's FP4 page base; bounds exclude all pads.
        let mut packed = Buffer::zeros(&[n * pitch, 64], dtype::U8);
        let mut scales = Buffer::zeros(&[n * pitch], dtype::I32);
        for lane in 0..n {
            let mirror = Buffer::reinterpreted_at(&source.pre_rope,
                lane * (rows + 1) * KV_HEAD_DIM * 2, &[rows, KV_HEAD_DIM], &[KV_HEAD_DIM as i64, 1]);
            let key = gemm_nt_bf16_desc(&mirror.tensor, &wk, rows, KV_HEAD_DIM, 128,
                "historical.index_k", rows, "historical indexer.wk")?;
            let key = Buffer::reinterpreted_at(&key, 0, &[rows, 1, 128], &[128, 128, 1]);
            let (key, scale) = model40::indexer_pack(
                &key, rows, 1, Some(&knorm), Some(&replay.key_positions), Some(rope), geo, None,
            )?;
            packed.copy_from(&key, 0, lane * pitch * 64, copy_rows * 64)?;
            scales.copy_from(&scale, 0, lane * pitch * 4, copy_rows * 4)?;
        }
        let projected = index_weights(geo, weights, scratch, n)?;
        let (indices, _) = model40::indexer_select_call(
            layer0::scratch_get(scratch, "index_q")?,
            layer0::scratch_get(scratch, "index_q_sf")?,
            &packed, &scales, &projected, n, n * pitch, 512, None, None,
            Some(model40::IndexerSelectStaged { bounds: (&replay.dense_start, &replay.dense_end), topk: None }),
        )?;
        Ok(BatchSelection { indices, lens: Buffer::borrowed(&replay.attention_lengths) })
    }
}

fn kv_norm_args(
    geo: &Geo,
    kv: &Buffer,
    norm: &Buffer,
    positions: &Buffer,
    rope: &Buffer,
    output: &Buffer,
) -> KvNormRopeArgs {
    KvNormRopeArgs {
        kv: kv.ptr(), weight: norm.ptr(), positions: positions.ptr(), cos_sin_cache: rope.ptr(),
        out: output.out_ptr(), head_dim: KV_HEAD_DIM as i32, rope_dim: geo.rope_dim as i32,
        rope_offset: (KV_HEAD_DIM - geo.rope_dim) as i32, is_neox: 0, cast_back: 0,
        num_per_channels: 0, norm_eps: geo.eps, cache_num_blocks: 0, cache_block_size: 0,
        cache_quant: std::ptr::null_mut(), cache_sf: std::ptr::null_mut(),
        slot_mapping: std::ptr::null(), out_row_offset: std::ptr::null(),
    }
}

fn checked_historical_kv_norm(args: &KvNormRopeArgs) -> Result<(), String> {
    let code = layer0::kv_norm_rope_call(args);
    if code != status::OK {
        return Err(format!("Historical KV norm/RoPE: {code}: {}", last_error()));
    }
    Ok(())
}

fn historical_store_swa(
    geo: &Geo,
    weights: &mut Weights,
    scratch: &Scratch,
    cache: &SwaCache,
    metadata: &BatchMetadata,
    n: usize,
    capacity: usize,
) -> Result<(), String> {
    let dims = [n, 1, KV_HEAD_DIM];
    let strides = [KV_HEAD_DIM as i64, KV_HEAD_DIM as i64, 1];
    let projection = layer0::scratch_get(scratch, "kv_proj")?;
    let projection = Buffer::reinterpreted_at(projection, 0, &dims, &strides);
    let norm = weights.kv_norm_weight()?;
    let variant = geo.rope_variant(weights.layer());
    let rope = weights.kv_norm_resident_mut().cos_sin(variant, capacity, capacity)?;
    let output = crate::decbuf::buffer("historical.swa_store_out", &dims, dtype::BF16, crate::decbuf::Fate::Overwritten);
    let mut quant = cache.store_quant_tensor();
    let mut sf = cache.store_sf_tensor();
    let mut args = kv_norm_args(geo, &projection, &norm, &metadata.positions_device, &rope, &output);
    args.cast_back = layer0::KV_CAST_BACK_PROMPT;
    args.num_per_channels = layer0::CAST_BLOCK_K;
    args.cache_num_blocks = cache.geo.num_state_slots as i32;
    args.cache_block_size = cache.geo.ring as i32;
    args.cache_quant = &mut quant;
    args.cache_sf = &mut sf;
    args.slot_mapping = metadata.swa_slots_device.ptr();
    checked_historical_kv_norm(&args)
}

impl BatchSource {
    /// Bytes of one index-K page of this source layer (its pages hold `main.page` rows).
    fn index_stride(&self) -> usize {
        model40::native_index_k_page_stride(self.main.page)
    }

    fn append(
        &mut self,
        geo: &Geo,
        weights: &mut Weights,
        scratch: &Scratch,
        rows: &[BatchPosition],
        metadata: &RatioMetadata,
        state_ids: &Buffer,
        context_lengths: &Buffer,
        rope: &Buffer,
        native: Option<&NativeDecodeKv>,
        projection: Option<&crate::native_prefill_projection::CurrentHiddenProjection>,
    ) -> Result<(), String> {
        if crate::native_prefill_projection::requested() && (projection.is_none() || native.is_none()) {
            return Err("Original decode compression requires its prepared projection and native KV owner".into());
        }
        let n = rows.len();
        let input = layer0::scratch_get(scratch, "attn_normed")?;
        let kv = if self.ratio == 2 {
            let (score, latent) = if let Some(projection) = projection {
                projection.compressor_parts()?
            } else {
                (layer0::decoder_compressor_projection_device(geo, n, weights, "wgate", input)?,
                 layer0::decoder_compressor_projection_device(geo, n, weights, "wkv", input)?)
            };
            if let Some(native) = native {
                let state = self
                    .compressor
                    .as_ref()
                    .ok_or("Missing ratio-2 compressor state")?;
                native.compress_r2(&score, &latent, state, state_ids, context_lengths)?
            } else {
                self.compress(&score, &latent, rows, context_lengths)?
            }
        } else if let Some(projection) = projection {
            projection.shared_kv()?
        } else {
            let weight = resident(
                weights,
                "layers.0.attn.compressor.wkv.weight",
                &[KV_HEAD_DIM, geo.hidden],
                dtype::BF16,
            )?;
            let input = input.view(&[n, geo.hidden], &[geo.hidden as i64, 1]);
            gemm_nt_bf16_desc(
                &input,
                &weight,
                n,
                geo.hidden,
                KV_HEAD_DIM,
                "batch.compress_r1",
                n,
                "compressor.wkv",
            )?
        };
        let norm = resident(
            weights,
            "layers.0.attn.compressor.norm.weight",
            &[KV_HEAD_DIM],
            dtype::BF16,
        )?;
        let pre_rope = if let Some(native) = native {
            native.store_main(
                &self.main,
                &kv,
                &norm,
                rope,
                &metadata.positions,
                &metadata.slots,
            )?
        } else {
            let kv_roped = norm_compressed(geo, &kv, &norm, &metadata.positions, rope)?;
            self.main
                .store_rows_at_device_slots(&metadata.slots, &kv_roped)?;

            let weight = weights.get("layers.0.attn.compressor.norm.weight")?;
            let pre_rope = Buffer::zeros(&[n, KV_HEAD_DIM], dtype::BF16);
            let offset = Buffer::zeros(&[1], dtype::I32);
            model40::compressor_pre_rope_device_into(
                geo,
                &kv,
                &weight.bytes,
                n,
                KV_HEAD_DIM,
                0,
                &pre_rope,
                &offset,
            )?;
            pre_rope
        };
        let k_weight = resident(
            weights,
            "layers.0.attn.indexer.wk.weight",
            &[128, KV_HEAD_DIM],
            dtype::BF16,
        )?;
        let k_norm = resident(
            weights,
            "layers.0.attn.indexer.k_norm.weight",
            &[128],
            dtype::BF16,
        )?;
        let projected = gemm_nt_bf16(
            &pre_rope,
            &k_weight,
            n,
            KV_HEAD_DIM,
            128,
            "batch.index_k",
            n,
            "indexer.wk",
        )?;
        model40::native_store_index_k(
            self.ratio,
            &projected,
            &k_norm,
            rope,
            &metadata.positions,
            &metadata.slots,
            &self.index,
        )
    }

    fn compress(
        &mut self,
        score: &Buffer,
        latent: &Buffer,
        rows: &[BatchPosition],
        context_lengths: &Buffer,
    ) -> Result<Buffer, String> {
        let n = rows.len();
        let state = self
            .compressor
            .as_mut()
            .ok_or("Missing ratio-2 compressor state")?;
        let output = Buffer::zeros(&[n, KV_HEAD_DIM], dtype::BF16);
        let dim = COMPRESS_DIM_FOR_DECODE;
        let slices = KV_HEAD_DIM / dim;
        for slice in 0..slices {
            let blocks: Vec<i32> = rows.iter().map(|row| (row.slot * slices + slice) as i32).collect();
            let blocks = i32_buffer(&blocks);
            compress_decode_slice(score, latent, state, &blocks, context_lengths, &output, n, slice, 2)?;
        }
        Ok(output)
    }
}

#[allow(clippy::too_many_arguments)]
fn compress_decode_slice(
    score: &Buffer,
    latent: &Buffer,
    state: &Buffer,
    blocks: &Buffer,
    context_lengths: &Buffer,
    output: &Buffer,
    n: usize,
    slice: usize,
    ratio: usize,
) -> Result<(), String> {
    let dim = COMPRESS_DIM_FOR_DECODE;
    let first = slice * dim;
    let strides = [KV_HEAD_DIM as i64, 1];
    let score = Buffer::reinterpreted_at(score, first * 4, &[n, dim], &strides);
    let latent = Buffer::reinterpreted_at(latent, first * 4, &[n, dim], &strides);
    let part = Buffer::zeros(&[n, dim], dtype::BF16);
    let status = unsafe {
        d41f_compress_and_update_state_decode(score.ptr(), latent.ptr(), state.out_ptr(),
            blocks.ptr(), context_lengths.ptr(), part.out_ptr(), ratio as i32, cudamem::copy_stream())
    };
    if status != 0 {
        return Err(format!("Compressor slice {slice} returned {status}"));
    }
    cudamem::d2d_2d_async(
        (output.address() + first * 2) as *mut _, KV_HEAD_DIM * 2,
        part.tensor.data, dim * 2, dim * 2, n, cudamem::copy_stream(),
    )
}

extern "C" {
    fn d41f_compress_and_update_state_decode(
        score: *const Tensor,
        latent: *const Tensor,
        state: *mut Tensor,
        blocks: *const Tensor,
        lengths: *const Tensor,
        output: *mut Tensor,
        ratio: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
}

fn norm_compressed(
    geo: &Geo,
    kv: &Buffer,
    norm: &Buffer,
    positions: &Buffer,
    rope: &Buffer,
) -> Result<Buffer, String> {
    let n = kv.tensor.shape[0] as usize;
    let shape = [n, 1, KV_HEAD_DIM];
    let strides = [KV_HEAD_DIM as i64, KV_HEAD_DIM as i64, 1];
    let input = Buffer::reinterpreted(kv, &shape, &strides);
    let output = Buffer::zeros(&[n, KV_HEAD_DIM], dtype::BF16);
    let view = Buffer::reinterpreted(&output, &shape, &strides);
    let args = kv_norm_args(geo, &input, norm, positions, rope, &view);
    let code = layer0::kv_norm_rope_call(&args);
    if code != status::OK {
        return Err(format!(
            "Batch compressed KV norm/RoPE: {code}: {}",
            last_error()
        ));
    }
    Ok(output)
}

enum NativeEngramForward<'step, 'owner> {
    Eager(&'step mut crate::native_engram::ModelFetch<'owner>),
    Graph(&'step mut crate::native_engram::GraphEngram<'owner>),
}

impl NativeEngramForward<'_, '_> {
    fn project(&mut self, layer: usize, scratch: &mut Scratch) -> Result<(), String> {
        match self {
            Self::Eager(fetch) => fetch.project(layer, scratch),
            // The batch graph is scoped to the run and released before Weights closes Engram.
            Self::Graph(fetch) => unsafe { fetch.project(layer, scratch) },
        }
    }
}

fn begin_native_engram<'a>(
    owner: &'a mut crate::native_engram::ModelEngram,
    requests: &[BatchDecodeRequest<'_>],
    placeholder: bool,
) -> Result<crate::native_engram::ModelFetch<'a>, String> {
    let windows = native_engram_windows(requests, placeholder)?;
    owner.begin_windows(requests.len(), &windows)
}

fn native_engram_windows(
    requests: &[BatchDecodeRequest<'_>],
    placeholder: bool,
) -> Result<Vec<i64>, String> {
    let mut windows = Vec::with_capacity(requests.len() * et::MAX_NGRAM);
    if placeholder {
        if requests.len() != 1 {
            return Err("Native Engram expects one placeholder request".into());
        }
        windows.extend(placeholder_engram_window());
    } else {
        let map = TokenMap::cached()?;
        for request in requests {
            let position = request.ids.len().checked_sub(1).ok_or("Empty Engram decode input")?;
            windows.extend(model40::ngram_window(request.ids, position, map)?);
        }
    }
    Ok(windows)
}

fn placeholder_engram_window() -> [i64; et::MAX_NGRAM] {
    let mut window = [model40::ENGRAM_PAD_TOKEN; et::MAX_NGRAM];
    window[0] = 0; // The reference's compressed token ID.
    window
}

fn placeholder_engram_rows(layer: usize) -> Result<Vec<i32>, String> {
    let position = et::LAYERS
        .iter()
        .position(|&engram_layer| engram_layer == layer)
        .ok_or("Invalid Engram placeholder layer")?;
    Ok(model40::engram_hash_rows(&placeholder_engram_window(), position))
}

#[derive(Clone, Copy)]
enum IndexQueryMode {
    Prefill,
    PrefillOriginalSf,
    DecodeOriginalSf,
    Historical,
    Decode { native_qa_norm: bool },
}

impl IndexQueryMode {
    fn uses_packed_weight_scale(self) -> bool {
        self.original_sf() || matches!(self, Self::Decode { native_qa_norm: true })
    }

    fn is_prefill(self) -> bool {
        matches!(self, Self::Prefill | Self::PrefillOriginalSf)
    }

    fn original_sf(self) -> bool {
        matches!(self, Self::PrefillOriginalSf | Self::DecodeOriginalSf)
    }
}

fn index_query(
    geo: &Geo,
    weights: &mut Weights,
    scratch: &mut Scratch,
    positions: &Buffer,
    rope: &Buffer,
    n: usize,
    mode: IndexQueryMode,
) -> Result<(), String> {
    if mode.original_sf() && layer0::original_joined_qb_requested() {
        let projected = layer0::scratch_get(scratch, "joined_index_q_b")?;
        let (q, sf) = model40::native_pack_index_q(projected, rope, positions, mode.is_prefill())?;
        weights.record_joined_qb_enqueue(n, true);
        scratch.insert("index_q", q);
        scratch.insert("index_q_sf", sf);
        return Ok(());
    }

    let native_qa_norm = mode.uses_packed_weight_scale();
    let act = layer0::scratch_get(scratch, "q_a_cast")?;
    let act_sf = layer0::scratch_get(scratch, "q_a_cast_sf")?;
    if mode.original_sf() {
        layer0::require_original_i32_sf(act_sf, n, geo.q_lora)?;
    }
    let width = 32 * 128;
    let (weight, weight_sf) = if native_qa_norm {
        weights.resident_packed_index_q(width, geo.q_lora)?
    } else {
        weights.resident_fp8("layers.0.attn.indexer.wq_b", width, geo.q_lora)?
            .ok_or("Batched decode requires resident indexer query weights")?
    };
    let mut q = crate::decbuf::buffer(
        "batch.index_q",
        &[n, width],
        dtype::BF16,
        crate::decbuf::Fate::Overwritten,
    );
    if native_qa_norm {
        layer0::qb_row_sf_gemm(act, act_sf, &weight, &weight_sf, &q, n, geo.q_lora, width)?;
    } else {
        layer0::fp8_block_gemm(act, act_sf, &weight, &weight_sf, &q, n, geo.q_lora, width)?;
    }
    q.reshape(&[n, 32, 128]);
    let (q, sf) = if matches!(mode, IndexQueryMode::Historical) {
        model40::indexer_pack(&q, n, 32, None, Some(positions), Some(rope), geo, None)?
    } else {
        model40::native_pack_index_q(&q, rope, positions, mode.is_prefill())?
    };
    scratch.insert("index_q", q);
    scratch.insert("index_q_sf", sf);
    Ok(())
}

#[cfg(test)]
#[test]
fn production_batch_index_rope_keeps_the_selected_owned_table() {
    let config = include_str!("../../ds41f-model/tests/fixtures/config.json");
    let geo = Geo::from_json(config).unwrap();
    let max_context = 9216;
    let expected = model40::indexer_rope_variant(&geo);
    let marker = Buffer::zeros(&[max_context, geo.rope_dim], dtype::F32);
    let address = marker.address();
    let selected = original_batch_index_rope(&geo, max_context, true, |variant, rows| {
        assert_eq!(variant, expected);
        assert_eq!(rows, max_context);
        Ok(Some(marker))
    })
    .unwrap();
    assert_eq!(selected.address(), address);
    assert_eq!(selected.shape, [max_context, 64]);

    let off = original_batch_index_rope(&geo, 3, true, |_, _| Ok(None)).unwrap();
    let other_profile = original_batch_index_rope(&geo, 3, false, |_, _| {
        panic!("The old profile must not call the native builder")
    })
    .unwrap();
    let original = model40::with_indexer_rope_bytes(&geo, 3, |bytes| bytes.to_vec()).unwrap();
    assert_eq!(off.download().unwrap(), original);
    assert_eq!(other_profile.download().unwrap(), original);
    assert!(matches!(
        original_batch_index_rope(&geo, 3, true, |_, _| Err("native construction failed".into())),
        Err(error) if error == "native construction failed"
    ));
}

/// The receipt of a full engine in the process' index-K layout, the default compact pages
/// (`DS41F_INDEX_K_COMPACT` unset): 40 pages per source of 8,704 B (ratio 1) and 3 x 4,352 B
/// (ratio 2), 870,400 B; the interleaved stride would give 18,247,680 B of index K and a payload
/// of 49,586,688 B.
#[cfg(test)]
#[test]
fn long_resource_receipt_uses_the_live_packed_kv_geometry() {
    let _device = crate::cudamem::fake::enter_device();
    let config = include_str!("../../ds41f-model/tests/fixtures/config.json");
    let geo = Geo::from_json(config).unwrap();
    let topo = Topology::from_json(config).unwrap();
    let mut engine = NativeDecodeBatch::new(&geo, &topo, 8, 640).unwrap();
    assert!(engine.long_resource_receipt(639, false).is_err());
    engine.positions.fill(Some(639));
    let receipt = engine.long_resource_receipt(639, false).unwrap();
    let kv = &receipt["kv"];
    assert_eq!(kv["payload_bytes"], 32_209_408);
    assert_eq!(kv["swa_bytes"], 27_456_000);
    assert_eq!(kv["main_k_bytes"], 3_686_400);
    assert_eq!(kv["index_k_bytes"], 870_400);
    assert_eq!(kv["compressor_state_bytes"], 196_608);
    assert_eq!(kv["indexer_rope_metadata_bytes"], 163_840);
    assert_eq!(kv["request_slots"], 8);
    assert_eq!(kv["swa_state_slots"], 10);
    assert_eq!(kv["pages_per_request_per_source"], 5);
    assert_eq!(kv["pages_per_source"], 40);
    assert_eq!(kv["context_capacity_tokens"], 640);
    assert_eq!(kv["model_context_limit_tokens"], 16_384);
    assert_eq!(kv["model_context_headroom_tokens"], 15_744);
    assert_eq!(kv["last_kv_write_position"], 638);
    assert!(receipt["rust_graph_position_slots"].is_null());
    assert!(receipt.get("aten_graph_private_pool").is_none());
    let mut eager_receipt = engine.long_resource_receipt(639, true).unwrap();
    assert_eq!(eager_receipt.as_object_mut().unwrap().remove("aten_graph_private_pool"), Some(Value::Null));
    assert_eq!(receipt, eager_receipt);
    engine.positions[7] = Some(638);
    assert!(engine.long_resource_receipt(639, false).is_err());
}

/// The KV page account of both index-K layouts on the checkpoint's four KV source layers (one
/// ratio 1, three ratio 2): a 128-token page is 548,352 B interleaved and 113,920 B compact (the
/// prefix cache's page), and the main-KV pages are the same in both.
#[cfg(test)]
#[test]
fn kv_page_bytes_follow_the_index_k_layout() {
    let _device = crate::cudamem::fake::enter_device();
    let config = include_str!("../../ds41f-model/tests/fixtures/config.json");
    let geo = Geo::from_json(config).unwrap();
    let topo = Topology::from_json(config).unwrap();
    let mut ratios: Vec<usize> = topo.kv_sources.iter().map(|&source| geo.ratio(source)).collect();
    ratios.sort_unstable();
    assert_eq!(ratios, [1, 2, 2, 2]);
    let interleaved = kv_page_bytes(&geo, &topo, false, false).unwrap();
    let compact = kv_page_bytes(&geo, &topo, false, true).unwrap();
    for (i, &source) in topo.kv_sources.iter().enumerate() {
        let rows = 128 / geo.ratio(source);
        assert_eq!([interleaved[2 * i], interleaved[2 * i + 1]], [rows * 288, 114_048]);
        assert_eq!([compact[2 * i], compact[2 * i + 1]], [rows * 288, rows * 68]);
        // The main-KV pages the engine allocates have these strides.
        let ratio = geo.ratio(source);
        assert_eq!(PackedCache::for_rows(&geo, ratio, rows).unwrap().block_stride, interleaved[2 * i]);
        assert_eq!(PackedCache::for_rows_original_ca(&geo, ratio, rows).unwrap().block_stride,
                   layer0::ORIGINAL_CA_BLOCK_STRIDE);
    }
    assert_eq!(interleaved.iter().sum::<usize>(), 548_352);
    assert_eq!(compact.iter().sum::<usize>(), 113_920);
    // Original CA main pages keep their stride; the index-K pages follow the layout alone.
    let original = kv_page_bytes(&geo, &topo, true, true).unwrap();
    assert!(original.iter().step_by(2).all(|&main| main == layer0::ORIGINAL_CA_BLOCK_STRIDE));
    assert_eq!(original.iter().skip(1).step_by(2).copied().collect::<Vec<_>>(),
               compact.iter().skip(1).step_by(2).copied().collect::<Vec<_>>());
}

/// The KV arena of a 1M-tier rank with dual geometry (32 slots, 2 MiB chunks, one full-length
/// request): the interleaved account gives 4,648 chunks (78 per 32K request, 2,152 per 1M
/// request, as served). Compact index-K pages keep those chunks and need 27 and 453 of them.
#[cfg(test)]
#[test]
fn kv_arena_keeps_its_bytes_and_holds_more_with_compact_index_k() {
    use super::decode_scheduler::KvBudget;
    let config = include_str!("../../ds41f-model/tests/fixtures/config.json");
    let geo = Geo::from_json(config).unwrap();
    let topo = Topology::from_json(config).unwrap();
    let budget = |compact: bool| KvBudget {
        chunk_bytes: 2 << 20, page_bytes: kv_page_bytes(&geo, &topo, false, compact).unwrap(), chunks: 0,
        lookahead: KV_LOOKAHEAD, max_context: 1 << 20,
    };
    let (interleaved, compact) = (budget(false), budget(true));
    assert_eq!((interleaved.need(32_768), interleaved.need(1 << 20)), (78, 2152));
    assert_eq!((compact.need(32_768), compact.need(1 << 20)), (27, 453));
    let chunks = kv_arena_wanted_chunks(&interleaved, 32, Some(32_768), 1);
    assert_eq!(chunks, 4648);
    assert_eq!(kv_arena_wanted_chunks(&interleaved, 32, None, 1), 32 * 2152);
    // The same 4,648 chunks: 2 requests of the whole context against 10, 59 of 32K against 172.
    assert_eq!((chunks / interleaved.need(1 << 20), chunks / compact.need(1 << 20)), (2, 10));
    assert_eq!((chunks / interleaved.need(32_768), chunks / compact.need(32_768)), (59, 172));
    let account = |b: &KvBudget| KvBudget { chunks, ..b.clone() };
    assert_eq!(account(&interleaved).tokens_for(chunks), (1 << 20) - KV_LOOKAHEAD, "a whole-context request fits either way");
    assert_eq!(account(&compact).tokens_for(453), (1 << 20) - KV_LOOKAHEAD);
    assert_eq!(account(&interleaved).tokens_for(453), 216_432, "the compact need admits a fifth of it interleaved");
}

#[cfg(test)]
#[test]
fn index_query_mode_preserves_packed_prefill() {
    assert!(IndexQueryMode::PrefillOriginalSf.is_prefill());
    assert!(IndexQueryMode::PrefillOriginalSf.uses_packed_weight_scale());
    assert!(!IndexQueryMode::DecodeOriginalSf.is_prefill());
    assert!(IndexQueryMode::DecodeOriginalSf.uses_packed_weight_scale());
    let prefill = IndexQueryMode::Prefill;
    assert!(prefill.is_prefill());
    assert!(!prefill.uses_packed_weight_scale());
    for native_qa_norm in [false, true] {
        let decode = IndexQueryMode::Decode { native_qa_norm };
        assert!(!decode.is_prefill());
        assert_eq!(decode.uses_packed_weight_scale(), native_qa_norm);
    }
}

fn index_weights(
    geo: &Geo,
    weights: &mut Weights,
    scratch: &Scratch,
    n: usize,
) -> Result<Buffer, String> {
    let input = layer0::scratch_get(scratch, "attn_normed")?;
    let weight = resident(
        weights,
        "layers.0.attn.indexer.weights_proj.weight",
        &[32, geo.hidden],
        dtype::BF16,
    )?;
    let input = input.view(&[n, geo.hidden], &[geo.hidden as i64, 1]);
    gemm_nt_bf16_desc(&input, &weight, n, geo.hidden, 32,
        "batch.index_weights", n, "indexer.weights_proj")
}

fn select(
    geo: &Geo,
    topo: &Topology,
    weights: &mut Weights,
    scratch: &Scratch,
    cache: &BatchSource,
    paged: &NativePagedIndex,
    lengths: &Buffer,
    n: usize,
    schedules: Option<&mut NativePagedIndexSchedules>,
    projection: Option<&crate::native_prefill_projection::CurrentHiddenProjection>,
    original_candidates: bool,
) -> Result<Buffer, String> {
    let weights_proj = if let Some(projection) = projection {
        projection.index_weights_view()?
    } else if crate::native_prefill_projection::requested() {
        return Err("Original index projection was not prepared before selection".into());
    } else {
        index_weights(geo, weights, scratch, n)?
    };
    let mut logical = crate::decbuf::buffer(
        "batch.index_logical",
        &[n, 512],
        dtype::I32,
        crate::decbuf::Fate::Overwritten,
    );
    let q = layer0::scratch_get(scratch, "index_q")?;
    let sf = layer0::scratch_get(scratch, "index_q_sf")?;
    let source = topo.is_candidate_source(weights.layer());
    let consumer = topo.is_candidate_consumer(weights.layer());
    if original_candidates && (source || consumer) {
        let schedules = schedules.ok_or("Missing original candidate schedule owner")?;
        paged.select_original_candidates(
            (q, sf, &weights_proj), &cache.index, lengths, source, &mut logical, schedules,
        )?;
    } else {
        paged.select_logical(
            (q, sf, &weights_proj), &cache.index, lengths, consumer, &logical, schedules,
        )?;
        paged.convert_output(lengths, &mut logical)?;
    }
    Ok(logical)
}

fn use_packed_s14(geo: &Geo, n: usize) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R10_S14_PACKED_SF").as_deref() == Ok("1"))
        && (1..=32).contains(&n)
        && geo.hidden == 5120
        && geo.wv_width() == 8192
        && layer0::sf_device_enabled()
        && std::env::var("DS41F_R10_BATCH_PACKED_PREFILL").as_deref() == Ok("1")
        && !first_diff::enabled()
        && attention_audits_inactive()
}

fn audit_switch_inactive(value: Option<&std::ffi::OsStr>) -> bool {
    match value {
        None => true,
        Some(value) => matches!(value.to_str(), Some("" | "0" | "off" | "false")),
    }
}

fn attention_audits_inactive() -> bool {
    [
        "DS41F_FIRST_DECODE_ATTN_AUDIT",
        "DS41F_L24_FIRST_DECODE_ATTN_AUDIT",
    ]
    .iter()
    .all(|key| audit_switch_inactive(std::env::var_os(key).as_deref()))
}

#[cfg(test)]
#[test]
fn packed_decode_options_respect_attention_audit_switches() {
    use std::ffi::OsStr;
    assert!(audit_switch_inactive(None));
    for value in ["", "0", "off", "false"] {
        assert!(audit_switch_inactive(Some(OsStr::new(value))));
    }
    for value in ["1", "on", "true", "bad"] {
        assert!(!audit_switch_inactive(Some(OsStr::new(value))));
    }
}

fn native_qa_norm_strided_positions(width: usize, max_context: usize, rows: &[BatchPosition]) -> bool {
    let prompt = match (width, max_context) {
        (8, 528 | 640) => 512,
        (32, 1040) => 1024,
        _ => return false,
    };
    rows.len() == width && rows.first().is_some_and(|first| {
        (prompt..max_context - 1).contains(&first.position)
            && rows.iter().all(|row| row.position == first.position)
    })
}

#[cfg(test)]
#[test]
fn strided_qa_norm_accepts_only_complete_rank_local_decode_positions() {
    let rows = |width, position| (0..width).map(|slot| BatchPosition { slot, position }).collect::<Vec<_>>();
    for (width, context, first, last) in [(8, 528, 512, 526), (8, 640, 512, 638), (32, 1040, 1024, 1038)] {
        assert!(native_qa_norm_strided_positions(width, context, &rows(width, first)));
        assert!(native_qa_norm_strided_positions(width, context, &rows(width, last)));
        assert!(!native_qa_norm_strided_positions(width, context, &rows(width, first - 1)));
        assert!(!native_qa_norm_strided_positions(width, context, &rows(width, last + 1)));
        assert!(!native_qa_norm_strided_positions(width, context, &rows(width - 1, first)));
        let mut mixed = rows(width, first);
        mixed[width - 1].position += 1;
        assert!(!native_qa_norm_strided_positions(width, context, &mixed));
    }
    assert!(!native_qa_norm_strided_positions(8, 641, &rows(8, 512)));
    assert!(!native_qa_norm_strided_positions(32, 1152, &rows(32, 1024)));
    assert!(!native_qa_norm_strided_positions(8, 640, &[]));
}

fn packed_mla_optimization_allowed() -> bool {
    std::env::var("DS41F_R10_BATCH_PACKED_PREFILL").as_deref() == Ok("1")
        && std::env::var("DS41F_R10_BATCH_GRAPH_COMPARE").as_deref() != Ok("1")
        && !first_diff::enabled()
        && attention_audits_inactive()
}

fn attention(
    geo: &Geo,
    weights: &mut Weights,
    scratch: &mut Scratch,
    n: usize,
    swa: &SwaCache,
    swa_index: &NativeSwaDecodeIndex,
    positions: &Buffer,
    capacity: usize,
    extra: Option<(&Tensor, &Buffer, Option<&Buffer>)>,
    retain_lse: bool,
    bind_inputs_direct: bool,
    reuse_mla_context: bool,
) -> Result<Option<layer0::NativeMlaContext>, String> {
    let q = layer0::scratch_get(scratch, "q_b_permuted")?;
    let sink = resident(weights, "layers.0.attn.attn_sink", &[geo.heads], dtype::F32)?;
    let variant = geo.rope_variant(weights.layer());
    let rope = weights
        .kv_norm_resident_mut()
        .cos_sin(variant, capacity, capacity)?;
    let indices = swa_index.indices();
    let (owner, context, context_sf, lse) = if reuse_mla_context {
        let (owner, fp8, sf, lse) = layer0::mla_decode_call_native_context(
            geo, n, swa, q, &indices, &sink, positions, &rope, extra, retain_lse,
        )?;
        (Some(owner), fp8, sf, lse)
    } else {
        let (fp8, sf, lse) = layer0::mla_decode_call_permuted_with_lse(
            geo, n, swa, q, indices, &sink, positions, &rope, capacity, extra,
            retain_lse, bind_inputs_direct,
        )?;
        if bind_inputs_direct {
            static OBSERVED: std::sync::Once = std::sync::Once::new();
            OBSERVED.call_once(|| eprintln!("DS41F_R10_OBSERVED_MLA_BIND_INPUTS_DIRECT"));
        }
        (None, fp8, sf, lse)
    };
    scratch.insert("context_fp8", context);
    scratch.insert("context_sf", context_sf);
    scratch.insert("context_lse", lse);
    Ok(owner)
}

fn i32_buffer(values: &[i32]) -> Buffer {
    Buffer::from_bytes(&[values.len()], dtype::I32, i32_bytes(values))
}

fn resident(
    weights: &mut Weights,
    name: &str,
    shape: &[usize],
    dtype: i32,
) -> Result<Buffer, String> {
    weights
        .resident_tensor(name, shape, dtype)?
        .ok_or_else(|| format!("Batched decode requires resident {name}"))
}

#[cfg(test)]
#[test]
fn host_gap_switches_are_on_unless_zero_and_refuse_other_values() {
    assert_eq!(switch_default_on("X", None), Ok(true));
    assert_eq!(switch_default_on("X", Some("1")), Ok(true));
    assert_eq!(switch_default_on("X", Some("0")), Ok(false));
    for bad in ["", "on", "true", "2", " 1"] {
        assert!(switch_default_on("X", Some(bad)).unwrap_err().starts_with("X must be 0 or 1"), "{bad:?}");
    }
}
