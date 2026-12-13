//! Eager packed V4 device ownership for the rank-local request planner.

use super::{
    pro_block_attention::{C4IndexMode, C4IndexPath}, pro_file_sha256,
    pro_flashmla_v4_bridge::{
        BorrowedDecode, ExtraKv, FlashMlaV4Bridge, FlashMlaV4BridgeError, FlashMlaV4Graph, Library,
    },
    pro_flashmla_v4_prefill::FlashMlaV4PrefillBridge,
    pro_ops::ProOperatorOwner,
    ProBf16Activation, ProCheckpoint, ProDeepGemmContext, ProHostTensor,
    ProPackedAttentionPrepared, ProRank, ProRmsNorm, ProRotaryCache, ProTensorFormat, Result,
};
use crate::{
    pro_flashmla_v4::{Compression, DecodeLayout, DecodeMetadata, PoolLayout, SWA_WINDOW},
    pro_paged_kv::{CachePool, PagedKv},
    pro_schedule::{
        packed_prefill_span_supported, Phase, SequenceSpan, StepId, MAX_PACKED_BF16_PREFILL_ROWS, WIDE_PACKED_BF16_PREFILL_ROWS,
        MAX_PLANNER_SLOTS_PER_OWNER,
    },
};
use ig_kernels::DeviceBuf;
use std::{
    ffi::{c_char, c_int, c_void, CStr, CString},
    mem::size_of,
    os::unix::ffi::OsStrExt,
    path::Path,
    rc::Rc,
    ptr::{null_mut, NonNull},
    sync::Arc,
};

#[path = "pro_packed_c4_layer_graph.rs"]
mod c4_layer_graph;
use c4_layer_graph::{C4LayerGraph, GraphMode};

#[path = "pro_packed_compress_b32.rs"]
mod compress_b32;
pub(super) use compress_b32::{
    ProB32CompressMetadata, ProB32CompressRuntime, ProB32CompressStep, ProCompressPrefillRuntime, COMPRESS_C128_OUT, COMPRESS_C128_PLAN,
    COMPRESS_C4_OUT, COMPRESS_C4_PLAN, COMPRESS_STEP_BYTES,
};

#[path = "pro_packed_c128_graph.rs"]
mod c128_graph;
pub(super) use c128_graph::{DecodeStageMemo, ProB32PackedMetadata};

/// R2 D-3e: the C4 score metadata of one staging pass (one verify lane of one
/// step), shared by every C4 layer.
#[derive(Default)]
pub(in crate::real) struct C4StageMemo {
    metadata: Option<(StepId, usize, Box<c4_index::GraphMetadata>)>,
    /// The long geometry's metadata of the pass (4,096-page tables), gathered once for its
    /// C4 layers.
    long: Option<(StepId, usize, Box<c4_index::LongGraphMetadata>)>,
    copies: ig_kernels::CopyBatch,
}

impl C4StageMemo {
    /// # Safety
    /// As [`ig_kernels::CopyBatch::submit`]; `stream` is the replay stream.
    pub(in crate::real) unsafe fn submit(&mut self, stream: &ig_kernels::SideStream) -> Result<()> {
        unsafe { self.copies.submit(stream)? };
        Ok(())
    }
}
pub use c128_graph::{ProPackedC128Graph, ProPackedResidentDecodeGraph};

#[path = "pro_packed_c128_full_prefill.rs"]
mod c128_full_prefill;
pub use c128_full_prefill::{ProC128FullPrefill, ProC128FullPrefillInputs};

#[path = "pro_packed_varlen.rs"]
pub(in crate::real) mod varlen;

#[path = "pro_packed_c4_device.rs"]
pub(in crate::real) mod c4_device;
pub use c4_device::ProC4CombineArtifacts;

#[path = "pro_packed_c128_device.rs"]
pub(in crate::real) mod c128_device;
pub use c128_device::ProC128CombineArtifacts;

#[path = "pro_packed_bf16_prefill.rs"]
mod bf16_prefill;
pub use bf16_prefill::ProPackedBf16Prefill;
pub(in crate::real) use bf16_prefill::MegaLayerInputs;
use bf16_prefill::{make_bf16_gather, Bf16Gather};
#[path = "pro_packed_c4_index.rs"]
mod c4_index;
pub use c4_index::{ProPackedC4IndexArtifacts, ProPackedC4ScoreArtifacts};
pub(in crate::real) use c4_index::{GraphInputs as C4GraphInputs, TABLE as C4_TABLE};

#[path = "pro_packed_c4_full_prefill.rs"]
mod c4_full_prefill;
pub use c4_full_prefill::{
    ProC4FullCache, ProC4FullCacheInputs, ProPackedC4FullPrefill,
    ProPackedC4FullPrefillArtifacts, ProPackedC4FullPrefillInputs,
};
use c4_index::{C4IndexGeometry, IndexCache, IndexRuntime};

#[path = "pro_packed_full_query.rs"]
mod full_query;
pub(super) use full_query::{varlen_fused_query, ProPackedB32Query, ProPackedFullQuery, VarlenFusedQuery};

#[path = "pro_packed_long.rs"]
mod long_geometry;
pub use long_geometry::AttentionGeometry;
pub(in crate::real) use long_geometry::{long_attn_s2, LONG_PREFILL_BLOCK_ROWS};
use long_geometry::{arena_layout, LongInstance};

#[path = "pro_packed_q_lora_8192.rs"]
mod q_lora;
pub use q_lora::ProPackedQLora8192Artifacts;
pub(super) use q_lora::ProPackedQLora8192;

#[path = "pro_packed_full_prefill.rs"]
mod full_prefill;
pub use full_prefill::ProFullAttentionArtifacts;
pub(super) use full_prefill::ProFullPrefillAttention;

const HEAD_DIM: usize = 512;
const Q_HEADS: usize = 128;
const C4_WIDTH: usize = 1024;
const INDEX_ALIGNMENT: usize = 64;
const INDEX_CAP_ALIGNMENT: usize = 128;
const EAGER_QUERY_CAP: usize = 32;
#[cfg(test)]
const CHUNK_ROWS: usize = 8;
const PER_THREAD_STREAM: *mut c_void = 2usize as *mut c_void;

/// A read-only deployment artifact identified by its approved build receipt.
#[derive(Clone, Copy)]
pub struct ProPackedArtifact<'a> {
    pub path: &'a Path,
    pub sha256: &'a str,
}

impl ProPackedArtifact<'_> {
    pub(super) fn verify(&self) -> Result<()> {
        if !self.path.is_absolute()
            || !self.path.is_file()
            || self.sha256.len() != 64
            || pro_file_sha256(self.path)? != self.sha256
        {
            return Err("Pro packed artifact path or SHA256 differs".into());
        }
        Ok(())
    }
}

pub struct ProPackedArtifacts<'a> {
    pub writer_bridge: ProPackedArtifact<'a>,
    pub swa_module: ProPackedArtifact<'a>,
    pub c4_module: Option<ProPackedArtifact<'a>>,
    pub c128_module: Option<ProPackedArtifact<'a>>,
    pub flash_bridge: ProPackedArtifact<'a>,
    pub c4_index: Option<ProPackedC4IndexArtifacts<'a>>,
    /// The FlashMLA loader verifies and seals the fixed wheel member itself.
    pub flash_legacy_elf: &'a Path,
    /// Long geometry (`IG_PRO_LONG_POOL_PAGES` > 0): the long instances' libraries.
    pub long: Option<ProPackedLongArtifacts<'a>>,
}

/// The long geometry's libraries: the long FlashMLA bridge (`IG_PRO_FLASHMLA_V4_LONG`) and the
/// long paged C4 index set (`DS_PRO_C4_LONG`).
pub struct ProPackedLongArtifacts<'a> {
    pub flash_bridge: ProPackedArtifact<'a>,
    pub c4_index: ProPackedC4IndexArtifacts<'a>,
    /// The long nonpaged C4 indexer's bridge and gather cubin, loaded unless
    /// `IG_PRO_LONG_NONPAGED_INDEXER=0`.
    pub c4_nonpaged: Option<crate::ProC4NonpagedLongArtifacts<'a>>,
    /// The long C128 layers' device index combine (one cubin per index width), loaded unless
    /// `IG_PRO_LONG_C128_DEVICE=0`.
    pub c128_combine: Option<ProC128CombineArtifacts<'a>>,
}

#[repr(C)]
struct Buffer {
    ptr: *mut c_void,
    bytes: u64,
}

impl Buffer {
    fn read(buffer: &DeviceBuf) -> Self {
        Self {
            ptr: buffer.ptr().cast_mut(),
            bytes: buffer.bytes() as u64,
        }
    }

    fn write(buffer: &mut DeviceBuf) -> Self {
        Self {
            ptr: buffer.ptr_mut(),
            bytes: buffer.bytes() as u64,
        }
    }
}

#[repr(C)]
struct SwaWrite {
    projection: Buffer,
    norm_weight: Buffer,
    rotary: Buffer,
    positions: Buffer,
    slots: Buffer,
    pages: Buffer,
    rows: i64,
    projection_row_stride: i64,
    rotary_rows: i64,
    page_count: i64,
}

#[repr(C)]
struct ExtraWrite {
    values: Buffer,
    slots: Buffer,
    pages: Buffer,
    rows: i64,
    page_count: i64,
}

type OpenSwa = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int;
type OpenExtra = unsafe extern "C" fn(*const c_char, i32, *mut *mut c_void) -> c_int;
type LaunchSwa = unsafe extern "C" fn(*mut c_void, *const SwaWrite, i32, *mut c_void, f32) -> c_int;
type LaunchExtra = unsafe extern "C" fn(*mut c_void, *const ExtraWrite, i32, *mut c_void) -> c_int;
type Close = unsafe extern "C" fn(*mut c_void);
type LastError = unsafe extern "C" fn() -> *const c_char;

struct Writer<T> {
    handle: NonNull<c_void>,
    launch: T,
    close: Close,
}

impl<T> Drop for Writer<T> {
    fn drop(&mut self) {
        unsafe { (self.close)(self.handle.as_ptr()) };
    }
}

fn writer_status(status: c_int, last_error: LastError) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let ptr = unsafe { last_error() };
    if ptr.is_null() {
        return Err("Pro packed writer failed without an error string".into());
    }
    let message = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
    Err(format!("Pro packed writer status {status}: {message}").into())
}

struct Writers {
    swa: Writer<LaunchSwa>,
    c4: Option<Writer<LaunchExtra>>,
    c128: Option<Writer<LaunchExtra>>,
    last_error: LastError,
    _library: Library,
}

impl Writers {
    fn load(artifacts: &ProPackedArtifacts<'_>) -> Result<Self> {
        artifacts.writer_bridge.verify()?;
        let library = Library::open(artifacts.writer_bridge.path)?;
        let error = library.symbol(c"ds_pro_packed_swa_last_error")?;
        let last_error = unsafe { std::mem::transmute::<*mut c_void, LastError>(error.as_ptr()) };
        let open = library.symbol(c"ds_pro_packed_swa_open")?;
        let launch = library.symbol(c"ds_pro_packed_swa_launch")?;
        let close = library.symbol(c"ds_pro_packed_swa_close")?;
        let open = unsafe { std::mem::transmute::<*mut c_void, OpenSwa>(open.as_ptr()) };
        let launch = unsafe { std::mem::transmute::<*mut c_void, LaunchSwa>(launch.as_ptr()) };
        let close = unsafe { std::mem::transmute::<*mut c_void, Close>(close.as_ptr()) };
        artifacts.swa_module.verify()?;
        let path = CString::new(artifacts.swa_module.path.as_os_str().as_bytes())?;
        let mut handle = null_mut();
        writer_status(unsafe { open(path.as_ptr(), &mut handle) }, last_error)?;
        let swa = Writer {
            handle: NonNull::new(handle).ok_or("Pro packed SWA writer returned no owner")?,
            launch,
            close,
        };
        let c4 = artifacts
            .c4_module
            .map(|artifact| Self::extra(&library, last_error, artifact, 4))
            .transpose()?;
        let c128 = artifacts
            .c128_module
            .map(|artifact| Self::extra(&library, last_error, artifact, 128))
            .transpose()?;
        Ok(Self {
            swa,
            c4,
            c128,
            last_error,
            _library: library,
        })
    }

    fn extra(
        library: &Library,
        error: LastError,
        artifact: ProPackedArtifact<'_>,
        ratio: i32,
    ) -> Result<Writer<LaunchExtra>> {
        artifact.verify()?;
        let open = library.symbol(c"ds_pro_packed_extra_open")?;
        let launch = library.symbol(c"ds_pro_packed_extra_launch")?;
        let close = library.symbol(c"ds_pro_packed_extra_close")?;
        let open = unsafe { std::mem::transmute::<*mut c_void, OpenExtra>(open.as_ptr()) };
        let launch = unsafe { std::mem::transmute::<*mut c_void, LaunchExtra>(launch.as_ptr()) };
        let close = unsafe { std::mem::transmute::<*mut c_void, Close>(close.as_ptr()) };
        let path = CString::new(artifact.path.as_os_str().as_bytes())?;
        let mut handle = null_mut();
        writer_status(unsafe { open(path.as_ptr(), ratio, &mut handle) }, error)?;
        Ok(Writer {
            handle: NonNull::new(handle).ok_or("Pro packed extra writer returned no owner")?,
            launch,
            close,
        })
    }

    fn extra_for(&self, compression: Compression) -> Option<&Writer<LaunchExtra>> {
        match compression {
            Compression::None => None,
            Compression::C4 => self.c4.as_ref(),
            Compression::C128 => self.c128.as_ref(),
        }
    }
}

fn upload(owner: &ProOperatorOwner, bytes: &[u8]) -> Result<DeviceBuf> {
    owner.budget(bytes.len() as u64)?;
    let mut buffer = DeviceBuf::alloc(bytes.len())?;
    buffer.write(0, bytes)?;
    Ok(buffer)
}

fn upload_i32(owner: &ProOperatorOwner, values: &[i32]) -> Result<DeviceBuf> {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    upload(owner, &bytes)
}

fn device_span(owner: &ProOperatorOwner, data: &DeviceBuf, bytes: usize) -> Result<()> {
    if data.device() != owner.device
        || data.is_pinned()
        || data.ptr().is_null()
        || data.bytes() != bytes
    {
        return Err("Pro packed buffer owner or extent differs".into());
    }
    Ok(())
}

struct DevicePool {
    /// The short region: the page book's layout and a view of its bytes, what every short
    /// instance (release bridges, graphs, short plans) binds.
    layout: PoolLayout,
    bytes: DeviceBuf,
    /// The whole arena: the short region, then the long region (page ids from `layout.pages`)
    /// that only long instances bind. Equal to `layout` without a long region.
    arena: PoolLayout,
    allocation: DeviceBuf,
}

impl DevicePool {
    fn allocate(owner: &ProOperatorOwner, layout: PoolLayout) -> Result<Self> {
        Self::allocate_arena(owner, layout, layout)
    }

    fn allocate_arena(owner: &ProOperatorOwner, layout: PoolLayout, arena: PoolLayout) -> Result<Self> {
        long_geometry::region_layout(layout, arena, AttentionGeometry::Short)?;
        owner.budget(arena.allocation_bytes() as u64)?;
        let mut allocation = DeviceBuf::alloc(arena.allocation_bytes())?;
        let clear = ig_kernels::zero_async(&mut allocation, arena.allocation_bytes());
        let drain = ig_kernels::sync_per_thread();
        clear?;
        drain?;
        // The short region is the arena's prefix; the view never frees it.
        let bytes = DeviceBuf::from_dev_ptr(allocation.ptr_mut(), layout.allocation_bytes());
        Ok(Self { layout, bytes, arena, allocation })
    }

    /// The host tier's view of this pool: base, page stride and pages of the whole arena (the
    /// short region, then the long region), so a tree that holds long-region pages backs them
    /// up and loads them back through it.
    fn host_tier_view(&self) -> (u64, u64, u64) {
        (self.allocation.ptr() as u64, u64::from(self.arena.page_stride_bytes), u64::from(self.arena.pages))
    }
}

/// One DP/EP worker owns these exact bridge handles and the two role tables.
pub struct ProPackedAttentionRank {
    owner: ProOperatorOwner,
    rank: ProRank,
    max_context: usize,
    writers: Rc<Writers>,
    c4_index: Option<IndexRuntime>,
    flash: FlashMlaV4Bridge,
    flash_path: std::path::PathBuf,
    legacy_path: std::path::PathBuf,
    main_rope: DeviceBuf,
    compressed_rope: Rc<DeviceBuf>,
    /// The long instance (`load_long_geometry`), when this rank serves long requests.
    long: Option<LongInstance>,
    /// The long paged C4 index runtime (`load_long_c4_index`), when this rank serves long requests.
    c4_index_long: Option<IndexRuntime>,
    /// The long nonpaged C4 indexer (`load_long_c4_nonpaged`), unless `IG_PRO_LONG_NONPAGED_INDEXER=0`.
    c4_nonpaged_long: Option<crate::real::pro_c4_nonpaged_long::ProC4NonpagedLong>,
    /// The instance this owner's current step binds (`set_step_geometry`).
    geometry: std::cell::Cell<AttentionGeometry>,
}

impl ProPackedAttentionRank {
    pub(super) fn flash_graph_bridge(&self) -> &FlashMlaV4Bridge {
        &self.flash
    }

    pub(super) fn full_decode_c4_ready(&self) -> bool {
        self.c4_index.as_ref().is_some_and(IndexRuntime::full_decode_ready)
    }

    pub(super) fn c4_index_counters(&self, layers: &[ProPackedAttentionLayer]) -> Option<serde_json::Value> {
        let mode = self.c4_index.as_ref()?.mode();
        let mut counters = c4_index::C4IndexCounters::default();
        for cache in layers.iter().filter_map(|layer| layer.c4_index.as_ref()) {
            cache.collect(&mut counters);
        }
        Some(serde_json::json!({
            "mode": mode, "layers": counters.layers, "write_rows": counters.write_rows,
            "prefill_tiles": counters.prefill_tiles, "decode_batches": counters.decode_batches,
        }))
    }

    pub fn load(
        rank: ProRank,
        max_context: usize,
        reserve: u64,
        rotary: &ProRotaryCache,
        artifacts: ProPackedArtifacts<'_>,
    ) -> Result<Self> {
        if !(128..=16384).contains(&max_context) || !max_context.is_multiple_of(128) {
            return Err("Pro packed attention context differs".into());
        }
        let device = rank.rank() as i32;
        if ig_kernels::get_device() != device {
            return Err("Pro packed attention must open on the selected rank device".into());
        }
        let owner = ProOperatorOwner::new(device, reserve)?;
        artifacts.flash_bridge.verify()?;
        let writers = Rc::new(Writers::load(&artifacts)?);
        let c4_index = artifacts.c4_index.map(|config| IndexRuntime::load(config, max_context)).transpose()?;
        let flash =
            FlashMlaV4Bridge::load(artifacts.flash_bridge.path, artifacts.flash_legacy_elf)?;
        let main_rope = upload(&owner, rotary.prefix_bytes(0, max_context)?)?;
        let compressed_rope = Rc::new(upload(&owner, rotary.prefix_bytes(4, max_context)?)?);
        Ok(Self {
            owner,
            rank,
            max_context,
            writers,
            c4_index,
            flash,
            flash_path: artifacts.flash_bridge.path.canonicalize()?,
            legacy_path: artifacts.flash_legacy_elf.canonicalize()?,
            main_rope,
            compressed_rope,
            long: None,
            c4_index_long: None,
            c4_nonpaged_long: None,
            geometry: std::cell::Cell::new(AttentionGeometry::Short),
        })
    }

    /// Bind BF16 prefill in the already loaded eager bridge DSO and
    /// allocate one resident workspace for serial use by this rank's layers.
    pub fn allocate_bf16_prefill(
        &self,
        bridge: ProPackedArtifact<'_>,
        slot_capacity: usize,
    ) -> Result<ProPackedBf16Prefill> {
        self.allocate_bf16_prefill_with_rows(bridge, slot_capacity, EAGER_QUERY_CAP)
    }

    pub(super) fn allocate_bf16_prefill_with_rows(
        &self,
        bridge: ProPackedArtifact<'_>,
        slot_capacity: usize,
        query_cap: usize,
    ) -> Result<ProPackedBf16Prefill> {
        // The short bridge binds a short workspace, the loaded long bridge a long one.
        let geometry = self.bridge_geometry(bridge.path)?;
        ProPackedBf16Prefill::load(self, bridge, &self.legacy_path, slot_capacity, query_cap, geometry)
    }

    /// Allocate this model layer's packed arenas with the real rank page counts.
    /// norm is the existing attention KV norm; its F32 device copy is never
    /// passed to the fused writer, which uses the checkpoint BF16 weight.
    pub fn allocate_layer(
        &self,
        layer: usize,
        pages: &PagedKv,
        norm: &ProRmsNorm,
    ) -> Result<ProPackedAttentionLayer> {
        self.owner.check()?;
        let config = pages.config();
        if config.owner != self.rank.rank() || config.max_context != self.max_context {
            return Err("Pro packed layer page book owner or context differs".into());
        }
        if norm.source_name() != format!("{}attn.kv_norm.weight", crate::real::pro_native::layer_prefix(layer))
            || norm.dim() != HEAD_DIM
        {
            return Err("Pro packed SWA norm source does not belong to this layer".into());
        }
        let source = norm.source();
        let compression = match crate::real::pro_native::layer_compress_ratio(&source.config, layer) {
            Some(0) => Compression::None,
            Some(4) => Compression::C4,
            Some(128) => Compression::C128,
            _ => return Err("Pro packed attention layer compression ratio differs".into()),
        };
        if compression != Compression::None && self.writers.extra_for(compression).is_none() {
            return Err("Pro packed compressed writer artifact is absent for this layer".into());
        }
        let ProHostTensor::Raw { spec, bytes } = source.read(self.rank, norm.source_name())? else {
            return Err("Pro packed SWA checkpoint norm must be raw BF16".into());
        };
        if spec.format != ProTensorFormat::Bf16
            || spec.shape != [HEAD_DIM as u64]
            || bytes.len() != HEAD_DIM * 2
        {
            return Err("Pro packed SWA checkpoint norm geometry differs".into());
        }

        let norm_bf16 = upload(&self.owner, &bytes)?;
        let mut swa = DevicePool::allocate(&self.owner, pages.layout(CachePool::Swa))?;
        if let Some(page) = pages.b32_padding_swa_page() {
            // V4 packs seven E8M0 scales and a BF16 rotary tail. Use scale
            // 2^0 (127) for the immutable all-zero payload.
            let row = i32::try_from(page * swa.layout.page_tokens)?;
            swa.bytes.write(swa.layout.offsets(row)?.scale, &[127; 7])?;
        }
        // The short region keeps the page book's layout; the arena adds the long region.
        let extra = extra_pool(compression)
            .map(|pool| DevicePool::allocate_arena(&self.owner, pages.layout(pool), arena_layout(pages, pool)))
            .transpose()?;
        let c4_index = self.c4_index.as_ref().filter(|_| compression == Compression::C4)
            .map(|index| IndexCache::allocate_with_arena(index, &self.owner, pages.layout(CachePool::C4).pages as usize,
                pages.arena_layout(CachePool::C4).pages as usize))
            .transpose()?;
        let c4_graph_mode = if layer == c4_layer_graph::LAYER && compression == Compression::C4
            && config.slots == c4_layer_graph::BATCH
        {
            let mode = GraphMode::requested()?;
            if mode.is_some() && !c4_index.as_ref().is_some_and(|cache| cache.has_score()) {
                return Err("Pro C4 layer graph requires the paged index scorer".into());
            }
            mode
        } else {
            None
        };
        Ok(ProPackedAttentionLayer {
            c4_graph_mode,
            c4_graph: None,
            owner: self.owner.child(),
            c4_index,
            graph_c4_raw: None,
            graph_c128_raw: None,
            compress_prefill: None,
            layer,
            source: Arc::clone(source),
            compression,
            swa,
            extra,
            norm_bf16,
            epsilon: norm.epsilon(),
            poisoned: false,
            last_step: None,
        })
    }
}

fn extra_pool(compression: Compression) -> Option<CachePool> {
    match compression {
        Compression::None => None,
        Compression::C4 => Some(CachePool::C4),
        Compression::C128 => Some(CachePool::C128),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProPackedCompressedWrite {
    /// Flat query row whose token completes this compression window.
    pub batch_row: usize,
    pub logical_row: usize,
    pub physical_row: i32,
}

pub struct ProPackedSequence<'a> {
    pub span: &'a SequenceSpan,
    /// Native logical C4 selections in query order, with one row per token.
    /// Other ratios supply an empty slice.
    pub c4_selection: &'a [i32],
}

/// Item B2: what makes two layers' sparse plans equal (everything but the layer).
#[derive(PartialEq, Eq)]
struct SharedPlanKey {
    pages: usize,
    step: StepId,
    owner: usize,
    compression: Compression,
    max_context: usize,
    query_cap: usize,
    instance: PlanInstance,
    /// Whether the plan carries the paged decode metadata (see [`plan_decode_metadata`]): a long
    /// BF16 prefill plan without it is never served to a plan that reads it, nor the reverse.
    decode_metadata: bool,
    spans: Vec<(std::ops::Range<usize>, std::ops::Range<usize>, bool)>,
}

/// The instance a layer plan binds: its geometry and the compressed arena region it reads
/// (`DevicePool::region`; absent for SWA-only layers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlanInstance {
    geometry: AttentionGeometry,
    extra: PoolLayout,
}

impl PlanInstance {
    /// Today's plan: the short instance over the page book's own layout.
    fn short(pages: &PagedKv, compression: Compression) -> Self {
        Self {
            geometry: AttentionGeometry::Short,
            extra: extra_pool(compression).map(|pool| pages.layout(pool)).unwrap_or_default(),
        }
    }
}

/// Item B2: the last shared plan of this rank thread per compression, reused by the step's later layers.
struct SharedPlan {
    key: SharedPlanKey,
    /// H4: shared by every layer plan of the step (the BF16 prefill path reads none of
    /// its indices; a C4 plan's extra indices alone are batch x 1024).
    metadata: Arc<DecodeMetadata>,
    positions: Vec<i64>,
    swa_writes: Vec<i32>,
    compressed: Vec<ProPackedCompressedWrite>,
}

std::thread_local! {
    static SHARED_PLAN: std::cell::RefCell<Vec<SharedPlan>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn shared_plan_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_SHARED_PLAN_CHECK").as_deref() == Ok("1"))
}

pub struct ProPackedLayerPlan<'a> {
    // Keep the page book borrowed until the device caller completes. It cannot
    // retire, remap, or discard these rows during launch.
    pages: &'a PagedKv,
    step: StepId,
    owner: usize,
    layer: usize,
    metadata: Arc<DecodeMetadata>,
    resident_c4: bool,
    /// The instance whose bridge, arena region and rotary tables execute this plan.
    geometry: AttentionGeometry,
    /// Whether `metadata` holds the paged decode indices and lengths; without them only the
    /// BF16 sparse prefill (which reads its own gather plan) may execute this plan.
    decode_metadata: bool,
    positions: Vec<i64>,
    swa_writes: Vec<i32>,
    compressed: Vec<ProPackedCompressedWrite>,
}

impl ProPackedLayerPlan<'_> {
    pub fn layout(&self) -> DecodeLayout {
        self.metadata.layout
    }

    pub fn compressed_writes(&self) -> &[ProPackedCompressedWrite] {
        &self.compressed
    }
}

fn decode_layout(
    pages: &PagedKv,
    batch: usize,
    compression: Compression,
    max_context: usize,
) -> DecodeLayout {
    decode_layout_for(pages, batch, compression, max_context, PlanInstance::short(pages, compression))
}

/// The decode layout of an instance: the long one widens the C128 index rows to a full-length
/// request and binds the whole arena; the short one is today's layout.
fn decode_layout_for(
    pages: &PagedKv,
    batch: usize,
    compression: Compression,
    max_context: usize,
    instance: PlanInstance,
) -> DecodeLayout {
    let extra_width = match compression {
        Compression::None => 0,
        Compression::C4 => C4_WIDTH,
        Compression::C128 => instance.geometry.c128_decode_width(max_context),
    };
    DecodeLayout {
        abi_version: 1,
        struct_bytes: size_of::<DecodeLayout>() as u32,
        batch: batch as u32,
        query_tokens: 1,
        query_heads: Q_HEADS as u32,
        kv_heads: 1,
        qk_dim: HEAD_DIM as u32,
        value_dim: HEAD_DIM as u32,
        swa_width: SWA_WINDOW as u32,
        extra_width: extra_width as u32,
        extra_ratio: compression as u32,
        reserved: 0,
        softmax_scale: 0.04419417382415922,
        swa: pages.layout(CachePool::Swa),
        extra: instance.extra,
    }
}

#[cfg(test)]
fn make_plan<'a>(
    pages: &'a PagedKv,
    step: StepId,
    owner: usize,
    layer: usize,
    compression: Compression,
    max_context: usize,
    sequences: &[ProPackedSequence<'_>],
) -> Result<ProPackedLayerPlan<'a>> {
    make_plan_with_query_cap(pages, step, owner, layer, compression, max_context, sequences, EAGER_QUERY_CAP, false, false)
}

#[allow(clippy::too_many_arguments)]
/// The CPU plan replay (pro_model slots tests): the packed layer plan of one
/// owner's dispatched step, C4 selections taken causal.
#[cfg(test)]
pub(crate) fn replay_packed_plan(
    pages: &PagedKv, step: StepId, owner: usize, compression: Compression, query_cap: usize,
    spans: &[SequenceSpan], varlen: bool,
) -> Result<usize> {
    let selections: Vec<Vec<i32>> = spans.iter().map(|span| {
        if compression != Compression::C4 {
            return Vec::new();
        }
        let stride = native_c4_stride(span.positions.end);
        let mut rows = vec![-1; span.positions.len() * stride];
        for (row, pos) in span.positions.clone().enumerate() {
            let live = (pos + 1) / 4;
            for (slot, id) in (0..live.min(C4_WIDTH)).enumerate() {
                rows[row * stride + slot] = id as i32;
            }
        }
        rows
    }).collect();
    let inputs: Vec<_> = spans.iter().zip(&selections)
        .map(|(span, selection)| ProPackedSequence { span, c4_selection: selection }).collect();
    let plan = make_plan_with_query_cap(pages, step, owner, 0, compression, 9472, &inputs, query_cap, false, varlen)?;
    // The aggregate's own launch admissions. The BF16 sparse prefill
    // (gather union and query rows against the resident workspace) ...
    if pages.dispatched_phase(step)? == Some(Phase::Prefill) {
        bf16_prefill::replay_bf16_gather(pages, step, compression, &inputs, query_cap)?;
        // ... and, in C4 layers, the fused K index writer and, on the paged score
        // path (`c4_index_path`), the raw score.
        if compression == Compression::C4 {
            let paged_score = spans.iter().any(|span| span.positions.end / 4 > C4_WIDTH);
            // The workers' block capacity: 2048 with the 2048-row workspace (8192 with the long
            // prefill blocks' workspace), else 1024.
            let capacity = if matches!(query_cap, crate::pro_schedule::BIG_VARLEN_PREFILL_ROWS
                | crate::pro_schedule::LONG_VARLEN_PREFILL_ROWS) { query_cap } else { 1024 };
            c4_index::replay_c4_index_step(spans, true, paged_score, capacity)?;
        }
    }
    Ok(plan.layout().batch as usize)
}

/// The CPU replay of a long prefill block (an owner's long-geometry varlen step of `rows` block
/// rows): the long workspace's own admissions of what the step hands its operators. The fused C4
/// K writer and the device score at the 8192-row block capacity, the nonpaged indexer's calls
/// (one per span, each within its 8192 rows), and the long gather sized from the spans'
/// history against the long FlashMLA bridge: query rows within its whole-block launch, index
/// width and gathered rows within its bounds, lengths and output within the long workspace.
/// On the step's page book, the nonpaged score's ranged metadata keeps the 8192-row layout, its
/// C128 layers route to the device combine exactly as the host plan would leave the resident
/// workspace, and (`compare_c128`) the ranges equal the whole metadata blob and the combine gives
/// the host plan's rows. Returns the step's long gather bytes, the C128 width and whether the device combine
/// takes the C128 layers.
#[cfg(test)]
pub(crate) fn replay_long_block(
    pages: &PagedKv, step: StepId, spans: &[SequenceSpan], rows: usize, compare_c128: bool,
) -> Result<(bf16_prefill::LongGatherBytes, usize, bool)> {
    use crate::pro_schedule::LONG_VARLEN_PREFILL_ROWS;
    if varlen::varlen_bucket(rows) != Some(rows) || rows > LONG_VARLEN_PREFILL_ROWS {
        return Err(format!("long block of {rows} rows is no varlen bucket within 8192").into());
    }
    c4_index::replay_long_c4_index_step(spans, LONG_VARLEN_PREFILL_ROWS)?;
    let total = spans.last().map_or(0, |span| span.tokens.end);
    let calls = super::pro_c4_nonpaged_long::plan_calls(spans, total, LONG_VARLEN_PREFILL_ROWS)?;
    if calls.len() != spans.len() || calls.iter().any(|call| call.rows.len() > super::pro_c4_nonpaged_long::MAX_ROWS) {
        return Err("long nonpaged calls differ from the block's spans".into());
    }
    // The nonpaged score's step metadata in ranges (IG_PRO_LONG_SCORE_META_ROWS): the 8192-row
    // layout's positions and live counts and one table row per call, ascending inside the C4
    // score slot of that capacity; with `compare_c128`, byte for byte the whole blob there.
    let long_meta = C4IndexGeometry::long_with_pool(crate::pro_geometry::long_pool_min_pages(crate::pro_geometry::LONG_MAX_CONTEXT))?;
    let table_rows: Vec<usize> = calls.iter().map(|call| call.table_row).collect();
    let ranges = c4_index::device_score_meta_ranges_for_rows(&long_meta, pages, step, spans, &table_rows, LONG_VARLEN_PREFILL_ROWS)?;
    let slot = c4_index::device_meta_bytes_for(&long_meta, LONG_VARLEN_PREFILL_ROWS);
    let mut end = 0;
    for (offset, bytes) in &ranges {
        if *offset < end || offset + bytes.len() > slot {
            return Err("long nonpaged score metadata ranges leave the C4 score slot or overlap".into());
        }
        end = offset + bytes.len();
    }
    if ranges.len() != 1 + calls.len() || ranges[0].1.len() != 2 * LONG_VARLEN_PREFILL_ROWS * 4 {
        return Err("long nonpaged score metadata ranges differ from the calls".into());
    }
    if compare_c128 {
        let whole = c4_index::device_score_meta_for_rows(&long_meta, pages, step, spans, LONG_VARLEN_PREFILL_ROWS)?;
        if ranges.iter().any(|(offset, bytes)| whole.get(*offset..offset + bytes.len()) != Some(bytes.as_slice())) {
            return Err("long nonpaged score metadata ranges differ from the whole blob".into());
        }
    }
    let positions: Vec<_> = spans.iter().map(|span| span.positions.clone()).collect();
    let gather = bf16_prefill::LongGatherBytes::for_step(rows, &positions);
    let width = gather.indices / 4 / rows;
    let kv_rows = gather.kv / (HEAD_DIM * 2);
    if !(1..=LONG_PREFILL_BLOCK_ROWS).contains(&total) || width > long_geometry::LONG_PREFILL_INDEX_WIDTH
        || kv_rows > long_geometry::LONG_WORKSPACE_ROWS
    {
        return Err(format!("long gather of {total} rows, width {width}, {kv_rows} KV rows exceeds the long bridge").into());
    }
    bf16_prefill::replay_long_block_workspace(rows)?;
    let inputs: Vec<_> = spans.iter().map(|span| ProPackedSequence { span, c4_selection: &[] }).collect();
    let (width, takes) = bf16_prefill::replay_long_block_c128(pages, step, &inputs, compare_c128)?;
    Ok((gather, width, takes))
}

/// The plan without the device C4 selection (the tests and the CPU replay; the layers
/// call [`make_plan_with_mode`]).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn make_plan_with_query_cap<'a>(
    pages: &'a PagedKv,
    step: StepId,
    owner: usize,
    layer: usize,
    compression: Compression,
    max_context: usize,
    sequences: &[ProPackedSequence<'_>],
    query_cap: usize,
    resident_c4: bool,
    // Varlen prefill: the rank's spans run as one packed block, so an unpadded span may
    // take any width up to `query_cap` (the planner's `variable_whole_spans`).
    varlen: bool,
) -> Result<ProPackedLayerPlan<'a>> {
    make_plan_with_mode(pages, step, owner, layer, compression, max_context, sequences, query_cap, resident_c4, varlen, false,
        PlanInstance::short(pages, compression), true)
}

/// Whether a layer plan builds the paged decode metadata (SWA and compressed indices and
/// lengths). Only `decode_paged` and the detailed parity trace read it; the BF16 sparse
/// prefill reads its own gather plan. With `IG_PRO_LONG_ATTN_S2` on (the default) a long-geometry BF16 prefill
/// plan leaves it out (at 1M a C128 plan's indices alone are rows x 8192, each live entry a page
/// lookup), unless it carries a host C4 selection, which the plan validates for the gather.
/// Every other plan (short geometry, decode, B32, verify, paged eager) builds it as before.
fn plan_decode_metadata(
    s2: bool, geometry: AttentionGeometry, bf16_prefill: bool, detailed_trace: bool, resident_c4: bool,
    compression: Compression, device_c4: bool,
) -> bool {
    !(s2 && geometry == AttentionGeometry::Long && bf16_prefill && !detailed_trace && !resident_c4
        && (compression != Compression::C4 || device_c4))
}

/// A layer's packed plan. `device_c4` (item B4): a C4 layer whose selection and sparse
/// indices are made on the device carries no host selection, and its plan (writes, SWA
/// rows, lengths) depends only on the step, like a C128 layer's.
#[allow(clippy::too_many_arguments)]
fn make_plan_with_mode<'a>(
    pages: &'a PagedKv,
    step: StepId,
    owner: usize,
    layer: usize,
    compression: Compression,
    max_context: usize,
    sequences: &[ProPackedSequence<'_>],
    query_cap: usize,
    resident_c4: bool,
    // Varlen prefill: the rank's spans run as one packed block, so an unpadded span may
    // take any width up to `query_cap` (the planner's `variable_whole_spans`).
    varlen: bool,
    device_c4: bool,
    instance: PlanInstance,
    // False (`plan_decode_metadata`): leave the paged decode metadata out.
    decode_metadata: bool,
) -> Result<ProPackedLayerPlan<'a>> {
    let config = pages.config();
    if config.owner != owner || config.max_context != max_context {
        return Err("Pro packed layer page book owner or context differs".into());
    }
    let batch = sequences.last().map_or(0, |input| input.span.tokens.end);
    let reserved_rows = pages.dispatched_rows(step)?;
    // Varlen 2048: the 2048-row workspace, whose plans are varlen blocks only; long prefill
    // blocks: the long instance's 8192-row workspace, likewise.
    let big_varlen = varlen && (query_cap == crate::pro_schedule::BIG_VARLEN_PREFILL_ROWS
        || (query_cap == crate::pro_schedule::LONG_VARLEN_PREFILL_ROWS && instance.geometry == AttentionGeometry::Long));
    if (!matches!(query_cap, EAGER_QUERY_CAP | MAX_PACKED_BF16_PREFILL_ROWS | WIDE_PACKED_BF16_PREFILL_ROWS) && !big_varlen)
        || !(1..=query_cap).contains(&batch)
        || sequences.len() > MAX_PLANNER_SLOTS_PER_OWNER
        || sequences.len() != reserved_rows.len()
    {
        return Err(
            "Pro packed layer needs the full nonempty rank batch within its query capacity"
                .into(),
        );
    }
    if resident_c4 && (compression != Compression::C4 || batch != c4_index::BATCH
        || pages.dispatched_phase(step)? != Some(Phase::Decode)) {
        return Err("Pro resident C4 metadata requires a full B32 C4 decode step".into());
    }
    if !decode_metadata && (instance.geometry != AttentionGeometry::Long || resident_c4
        || (compression == Compression::C4 && !device_c4)) {
        return Err("Pro packed plan without decode metadata requires a long plan without a host C4 selection".into());
    }
    let extra = extra_pool(compression);
    let layout = decode_layout_for(pages, batch, compression, max_context, instance);
    let extra_width = layout.extra_width as usize;
    // Every compressed row the plan reads or writes lies in its instance's arena region: the
    // short instance never binds a long request's long-region pages.
    let extra_rows = layout.extra.pages as usize * layout.extra.page_tokens as usize;
    let in_region = |row: i32| -> Result<i32> {
        if usize::try_from(row).is_ok_and(|row| row < extra_rows) {
            Ok(row)
        } else {
            Err("Pro packed compressed row lies outside its instance's arena".into())
        }
    };
    let mut metadata = if decode_metadata {
        DecodeMetadata {
            layout,
            swa_indices: vec![-1; batch * SWA_WINDOW],
            swa_lengths: Vec::with_capacity(batch),
            extra_indices: if resident_c4 { Vec::new() } else { vec![-1; batch * extra_width] },
            extra_lengths: Vec::with_capacity(if extra.is_some() && !resident_c4 { batch } else { 0 }),
        }
    } else {
        DecodeMetadata {
            layout, swa_indices: Vec::new(), swa_lengths: Vec::new(), extra_indices: Vec::new(), extra_lengths: Vec::new(),
        }
    };
    let mut plan = ProPackedLayerPlan {
        pages,
        step,
        owner,
        layer,
        resident_c4,
        geometry: instance.geometry,
        decode_metadata,
        // Filled below, then shared (H4).
        metadata: Arc::new(DecodeMetadata {
            layout, swa_indices: Vec::new(), swa_lengths: Vec::new(), extra_indices: Vec::new(), extra_lengths: Vec::new(),
        }),
        positions: Vec::with_capacity(batch),
        swa_writes: Vec::with_capacity(batch),
        compressed: Vec::new(),
    };
    let mut next_row = 0;
    // Padding rows write their SWA rows to the sentinel page past
    // its zero row 0 (which decode graphs read), cycling over rows 1..=255: no
    // reader ever reads them, so rows the padding of one step shares hold junk.
    let mut padding_rows = 0;
    for (input, (span, reserved)) in sequences.iter().zip(reserved_rows) {
        let rows = span.positions.len();
        let width = span.tokens.len();
        if input.span != span
            || !(packed_prefill_span_supported(width, query_cap) || (varlen && rows == width && width <= query_cap))
            || span.tokens.start != next_row
            || rows == 0
            || rows > width
            // A padded span is a tail's last chunk, or a long tail's first padded wide
            // chunk (pro_schedule::padded_wide_real_rows), which does not sample.
            || (rows < width && (resident_c4 || !(span.sample || (width == WIDE_PACKED_BF16_PREFILL_ROWS
                && rows == crate::pro_schedule::padded_wide_real_rows(span.positions.start)))))
            || span.tokens.end > batch
        {
            return Err("Pro packed layer needs exact reserved spans with supported row counts".into());
        }
        next_row = span.tokens.end;
        let c4_stride = if resident_c4 {
            if rows != 1 || !input.c4_selection.is_empty() {
                return Err("Pro resident C4 metadata requires an M1 row without host selection".into());
            }
            0
        } else if compression == Compression::C4 && device_c4 {
            if !input.c4_selection.is_empty() {
                return Err("Pro device C4 plan cannot carry a host selection".into());
            }
            0
        } else if compression == Compression::C4 {
            let stride = input.c4_selection.len() / rows;
            if !input.c4_selection.len().is_multiple_of(rows)
                || (rows > 1 && stride != native_c4_stride(span.positions.end))
            {
                return Err("Pro packed C4 selection does not match the native span stride".into());
            }
            stride
        } else {
            if !input.c4_selection.is_empty() {
                return Err("Pro packed non-C4 span cannot carry C4 selection".into());
            }
            0
        };
        for (span_row, (row, position)) in
            span.tokens.clone().zip(span.positions.clone()).enumerate()
        {
            if decode_metadata {
                let main = reserved.swa_window(position)?;
                let base = row * SWA_WINDOW;
                metadata.swa_indices[base..base + main.len()].copy_from_slice(&main);
                metadata.swa_lengths.push(main.len() as i32);
            }
            plan.positions.push(position as i64);
            plan.swa_writes
                .push(reserved.row_id(CachePool::Swa, position)?);

            let Some(pool) = extra else { continue };
            let ratio = compression as usize;
            let live = (position + 1) / ratio;
            if (position + 1).is_multiple_of(ratio) {
                let logical_row = live - 1;
                plan.compressed.push(ProPackedCompressedWrite {
                    batch_row: row,
                    logical_row,
                    physical_row: in_region(reserved.row_id(pool, logical_row)?)?,
                });
            }
            if resident_c4 || !decode_metadata {
                continue;
            }
            let indices =
                &mut metadata.extra_indices[row * extra_width..(row + 1) * extra_width];
            let count = if compression == Compression::C4 && device_c4 {
                // The device combine writes this row's indices (item B4).
                live.min(C4_WIDTH)
            } else if compression == Compression::C4 {
                let mut seen = vec![false; live];
                let mut selected = 0;
                let ids = &input.c4_selection[span_row * c4_stride..(span_row + 1) * c4_stride];
                for &id in ids {
                    if id == -1 {
                        continue;
                    }
                    let logical = usize::try_from(id)?;
                    if logical >= live || selected >= C4_WIDTH || seen[logical] {
                        return Err(
                            "Pro packed C4 selection is noncausal, duplicate, or too wide".into(),
                        );
                    }
                    seen[logical] = true;
                    indices[selected] = in_region(reserved.row_id(pool, logical)?)?;
                    selected += 1;
                }
                if selected != live.min(C4_WIDTH) {
                    return Err(
                        "Pro packed C4 selection does not cover its actual top-k length".into(),
                    );
                }
                selected
            } else {
                if live > indices.len() {
                    return Err("Pro packed C128 live rows exceed its index width".into());
                }
                for (logical, dst) in indices[..live].iter_mut().enumerate() {
                    *dst = in_region(reserved.row_id(pool, logical)?)?;
                }
                live
            };
            metadata.extra_lengths.push(count.max(1) as i32);
        }
        for row in span.tokens.start + rows..span.tokens.end {
            let sentinel = pages.b32_padding_swa_page()
                .ok_or("Pro padded prefill rows need the SWA sentinel page")?;
            let page = CachePool::Swa.page_tokens_public();
            let offset = 1 + padding_rows % (page - 1);
            padding_rows += 1;
            plan.positions.push((span.positions.start + (row - span.tokens.start)) as i64);
            plan.swa_writes.push(i32::try_from(sentinel as usize * page + offset)?);
            if decode_metadata {
                metadata.swa_lengths.push(0);
                if extra.is_some() {
                    metadata.extra_lengths.push(1);
                }
            }
        }
    }
    plan.metadata = Arc::new(metadata);
    Ok(plan)
}

pub struct ProPackedLayerInputs<'a> {
    pub query_bf16: &'a DeviceBuf,
    pub swa_projection_bf16: &'a DeviceBuf,
    pub attention_sink_f32: &'a DeviceBuf,
    /// Compact BF16 rows after RoPE, in compressed_writes() order.
    pub compressed_bf16: Option<&'a DeviceBuf>,
}

enum LayerAttentionOutput<'a> {
    Paged(&'a mut DeviceBuf),
    Bf16(&'a mut ProPackedBf16Prefill, std::rc::Rc<Bf16Gather>),
    /// Item B4: a C4 layer's gather ids (no indices), the step's device selection and,
    /// under `IG_PRO_C4_DEVICE_PLAN_CHECK=1`, the host plan to compare with.
    Bf16Device(&'a mut ProPackedBf16Prefill, std::rc::Rc<Bf16Gather>, c4_device::DeviceStep, Option<Bf16Gather>),
    /// Long geometry: a C128 layer's gather ids (no indices), the step's device combine inputs
    /// and, under `IG_PRO_LONG_C128_DEVICE_CHECK=1`, the host plan to compare with.
    Bf16C128Device(
        &'a mut ProPackedBf16Prefill, std::rc::Rc<Bf16Gather>, c128_device::C128Inputs, Option<std::rc::Rc<Bf16Gather>>,
    ),
}

pub struct ProPackedAttentionLayer {
    // The graph must drain and drop before its captured cache/index owners.
    c4_graph: Option<C4LayerGraph>,
    c4_graph_mode: Option<GraphMode>,
    owner: ProOperatorOwner,
    layer: usize,
    source: Arc<ProCheckpoint>,
    compression: Compression,
    swa: DevicePool,
    extra: Option<DevicePool>,
    c4_index: Option<IndexCache>,
    graph_c4_raw: Option<compress_b32::C4RawState>,
    graph_c128_raw: Option<DeviceBuf>,
    /// Paged compressor state: the pinned prefill reducers of the paged compressor state.
    compress_prefill: Option<std::rc::Rc<ProCompressPrefillRuntime>>,
    norm_bf16: DeviceBuf,
    epsilon: f32,
    poisoned: bool,
    last_step: Option<StepId>,
}

/// A layer executes each step once, except the draft-row pass of an MTP
/// verify step (R2 D-2), which reuses the step after its bonus-row pass.
fn fresh_step(last: Option<StepId>, step: StepId, pages: &PagedKv) -> bool {
    last.is_none_or(|last| {
        (step.epoch, step.ordinal) > (last.epoch, last.ordinal)
            || (last == step && pages.verify_subpass() == Some(1))
    })
}

/// Host tier: one layer's cached device buffers, each `(base, row
/// stride, rows)`: the SWA pages, the compressed KV pages (C4 or C128), the
/// C4 indexer pages, and the C4 main and indexer raw state rows.
pub(in crate::real) struct HostTierBuffers {
    pub swa: (u64, u64, u64),
    pub kv: Option<(u64, u64, u64)>,
    pub index: Option<(u64, u64, u64)>,
    pub state: Option<[(u64, u64, u64); 2]>,
}

/// The step facts a C4 layer's index path depends on (`c4_index_path_in`).
#[derive(Clone, Copy)]
struct C4PathStep {
    long: bool,
    has_score: bool,
    verify: bool,
    phase: Option<Phase>,
    use_bf16_prefill: bool,
    no_shadow: bool,
}

/// A C4 layer's index path with the paged scorer loaded or not: BF16 prefill scores through the
/// paged scorer once a span passes 1024 C4 rows (whole prefix below); a decode of one-position
/// spans scores paged at 32 spans (or any count with `no_shadow`, or on the long instance);
/// everything else maintains the BF16 shadow, which a long step does not have.
fn c4_path_choice(step: C4PathStep, spans: &[SequenceSpan]) -> Result<C4IndexPath> {
    if !step.verify && step.has_score {
        if step.phase == Some(Phase::Prefill) && step.use_bf16_prefill {
            return Ok(if spans.iter().any(|span| span.positions.end / 4 > C4_WIDTH) {
                C4IndexPath::PagedScore
            } else {
                C4IndexPath::DirectPrefix
            });
        }
        if step.phase == Some(Phase::Decode)
            && (spans.len() == c4_index::BATCH || step.no_shadow || step.long)
            && spans.iter().all(|span| span.positions.len() == 1) {
            return Ok(C4IndexPath::PagedScore);
        }
    }
    if step.long {
        return Err("Pro long C4 step needs the paged score (BF16 prefill or one-position decode)".into());
    }
    Ok(C4IndexPath::MaintainCache)
}

impl ProPackedAttentionLayer {
    /// Host tier: this layer's buffers for the host tier's copies, each over its pool's whole
    /// arena ([`DevicePool::host_tier_view`]; the short region is its prefix).
    pub(in crate::real) fn host_tier_buffers(&self) -> HostTierBuffers {
        HostTierBuffers {
            swa: self.swa.host_tier_view(),
            kv: self.extra.as_ref().map(DevicePool::host_tier_view),
            index: self.c4_index.as_ref().map(IndexCache::host_tier_buffer),
            state: self.graph_c4_raw.as_ref().map(compress_b32::C4RawState::host_tier_buffers),
        }
    }

    /// The resident paged C4 decode score batch (one row per slot).
    pub(in crate::real) const C4_SCORE_BATCH: usize = c4_index::BATCH;

    /// R2 E-5: this C4 layer can score eager decode through the paged cache.
    pub(in crate::real) fn has_c4_score(&self) -> bool {
        self.c4_index.as_ref().is_some_and(IndexCache::has_score)
    }

    /// # Safety
    /// Retain this layer and the query/weight owners until graph teardown.
    /// Only graph-ordered writes may touch these cache spans while bound.
    pub(in crate::real) unsafe fn bind_c4_graph_score(
        &mut self, runtime: &ProPackedAttentionRank, query: &DeviceBuf, weights: &DeviceBuf,
        replay: &ig_kernels::SideStream, score: &ig_kernels::SideStream,
    ) -> Result<()> {
        unsafe { self.bind_c4_graph_score_split(runtime, query, weights, replay, score, score, 0) }
    }

    /// # Safety
    /// Retain the layer, runtime and fixed operands until graph teardown. Join
    /// the query stream and index cache writes into the score stream before MQA.
    pub(in crate::real) unsafe fn bind_c4_graph_score_split(
        &mut self, runtime: &ProPackedAttentionRank, query: &DeviceBuf, weights: &DeviceBuf,
        replay: &ig_kernels::SideStream, query_stream: &ig_kernels::SideStream,
        score: &ig_kernels::SideStream, tag: u8,
    ) -> Result<()> {
        self.owner.check()?;
        runtime.owner.check()?;
        if self.poisoned || self.compression != Compression::C4
            || self.owner.device != runtime.owner.device || self.c4_graph.is_some()
        {
            return Err("Pro C4 score graph requires its own healthy attention layer".into());
        }
        let index = self.c4_index.as_mut().ok_or("Pro C4 score cache is absent")?;
        unsafe {
            index.bind_graph(&self.owner, query, weights, &runtime.compressed_rope, replay, query_stream, score, tag,
                None, None)
        }
    }

    /// R2 D-4a-3: [`Self::bind_c4_graph_score_split`] writing the TopK ids
    /// and lengths into the caller's spans (one half of a 64-row verify
    /// FlashMLA input per tag).
    ///
    /// # Safety
    /// As [`Self::bind_c4_graph_score_split`]; `outputs` outlive the graph.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) unsafe fn bind_c4_graph_score_into(
        &mut self, runtime: &ProPackedAttentionRank, query: &DeviceBuf, weights: &DeviceBuf,
        replay: &ig_kernels::SideStream, query_stream: &ig_kernels::SideStream,
        score: &ig_kernels::SideStream, tag: u8, outputs: (&DeviceBuf, &DeviceBuf),
        inputs: Option<C4GraphInputs<'_>>,
    ) -> Result<()> {
        self.owner.check()?;
        runtime.owner.check()?;
        if self.poisoned || self.compression != Compression::C4
            || self.owner.device != runtime.owner.device || self.c4_graph.is_some()
        {
            return Err("Pro C4 score graph requires its own healthy attention layer".into());
        }
        let index = self.c4_index.as_mut().ok_or("Pro C4 score cache is absent")?;
        unsafe {
            index.bind_graph(&self.owner, query, weights, &runtime.compressed_rope, replay, query_stream, score, tag,
                Some(outputs), inputs)
        }
    }

    /// [`Self::bind_c4_graph_score_into`] through the long instance: binds the cache's long
    /// index (4,096-page tables over the whole arena of `pages`) and a graph score that reads the
    /// long compressed rotary table (a long verify graph).
    ///
    /// # Safety
    /// As [`Self::bind_c4_graph_score_into`].
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) unsafe fn bind_c4_graph_score_into_long(
        &mut self, runtime: &ProPackedAttentionRank, pages: &PagedKv, query: &DeviceBuf, weights: &DeviceBuf,
        replay: &ig_kernels::SideStream, query_stream: &ig_kernels::SideStream,
        score: &ig_kernels::SideStream, tag: u8, outputs: (&DeviceBuf, &DeviceBuf),
        inputs: Option<C4GraphInputs<'_>>,
    ) -> Result<()> {
        self.owner.check()?;
        runtime.owner.check()?;
        if self.poisoned || self.compression != Compression::C4
            || self.owner.device != runtime.owner.device || self.c4_graph.is_some()
        {
            return Err("Pro long C4 score graph requires its own healthy attention layer".into());
        }
        let long = runtime.c4_index_long().ok_or("Pro long C4 score graph needs the long C4 index runtime")?;
        let geometry = c4_index::C4IndexGeometry::long(c4_index::long_arena_pages(pages)?)?;
        let rope = runtime.compressed_rope_for(AttentionGeometry::Long)?;
        let index = self.c4_index.as_mut().ok_or("Pro C4 score cache is absent")?;
        index.bind_long(long, &self.owner, geometry)?;
        unsafe {
            index.bind_graph_long(&self.owner, query, weights, rope, replay, query_stream, score, tag,
                Some(outputs), inputs)
        }
    }

    /// The long graph score's staging ([`Self::stage_c4_graph_metadata_memo`] for a score bound
    /// with [`Self::bind_c4_graph_score_into_long`]): in-graph metadata only advances the step;
    /// host metadata is gathered for the long tables. `rows`: false stages no rows (an idle
    /// verify lane or the startup capture). With `memo` (one verify lane of one step), the
    /// pass's C4 layers share one gather and queue their copies on it.
    ///
    /// # Safety
    /// As [`Self::stage_c4_graph_metadata`]; with `memo`, submit it on `replay` before the
    /// replay.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) unsafe fn stage_c4_graph_metadata_long(
        &mut self, runtime: &ProPackedAttentionRank, pages: &PagedKv, step: StepId,
        replay: &ig_kernels::SideStream, tag: u8, rows: bool, memo: Option<&mut C4StageMemo>,
    ) -> Result<()> {
        self.owner.check()?;
        runtime.owner.check()?;
        if self.poisoned || self.owner.device != runtime.owner.device
            || self.extra.as_ref().map(|x| x.layout) != Some(pages.layout(CachePool::C4))
            || self.last_step.is_some_and(|last|
                (step.epoch, step.ordinal) <= (last.epoch, last.ordinal))
        {
            return Err("Pro long C4 score graph page arena, owner or step differs".into());
        }
        let index = self.c4_index.as_mut().ok_or("Pro C4 score cache is absent")?;
        let geometry = index.long_geometry().ok_or("Pro long C4 score graph is unbound")?;
        if !rows || index.graph_external(replay, tag)? {
            return unsafe { index.stage_graph_long(&c4_index::LongGraphMetadata::empty(), step, replay, tag) };
        }
        let rank = runtime.rank.rank();
        let Some(C4StageMemo { long, copies, .. }) = memo else {
            let metadata = c4_index::LongGraphMetadata::gather(pages, step, rank, &geometry)?;
            return unsafe { index.stage_graph_long(&metadata, step, replay, tag) };
        };
        if long.as_ref().is_none_or(|(staged, owner, _)| *staged != step || *owner != rank) {
            *long = Some((step, rank, Box::new(c4_index::LongGraphMetadata::gather(pages, step, rank, &geometry)?)));
        }
        let metadata = &long.as_ref().expect("memo was just filled").2;
        unsafe { index.stage_graph_long_batched(metadata, step, replay, tag, copies) }
    }

    /// R2 D-5 O-4b: the host-staged C4 score metadata (positions, live,
    /// lengths, table) of graph score `tag` on `replay`.
    pub(in crate::real) fn c4_graph_metadata(&self, replay: &ig_kernels::SideStream, tag: u8) -> Result<[&DeviceBuf; 4]> {
        self.c4_index.as_ref().ok_or("Pro C4 score cache is absent")?.graph_metadata(replay, tag)
    }

    /// # Safety
    /// The previous staging and replay have drained. Keep this cache and the
    /// staging owner alive through the new replay and check the step before commit.
    pub(in crate::real) unsafe fn stage_c4_graph_metadata(
        &mut self, runtime: &ProPackedAttentionRank, pages: &PagedKv, step: StepId,
        replay: &ig_kernels::SideStream, tag: u8,
    ) -> Result<()> {
        self.owner.check()?;
        runtime.owner.check()?;
        if self.poisoned || self.owner.device != runtime.owner.device
            || self.extra.as_ref().map(|x| x.layout) != Some(pages.layout(CachePool::C4))
            || self.last_step.is_some_and(|last|
                (step.epoch, step.ordinal) <= (last.epoch, last.ordinal))
        {
            return Err("Pro C4 score graph page arena, owner or step differs".into());
        }
        let metadata = c4_index::GraphMetadata::gather(pages, step, runtime.rank.rank())?;
        let index = self.c4_index.as_mut().ok_or("Pro C4 score cache is absent")?;
        unsafe { index.stage_graph(&metadata, step, replay, tag) }
    }

    /// [`Self::stage_c4_graph_metadata`] through `memo` (one verify lane of one step).
    ///
    /// # Safety
    /// As [`Self::stage_c4_graph_metadata`].
    pub(in crate::real) unsafe fn stage_c4_graph_metadata_memo(
        &mut self, runtime: &ProPackedAttentionRank, pages: &PagedKv, step: StepId,
        replay: &ig_kernels::SideStream, tag: u8, memo: &mut C4StageMemo,
    ) -> Result<()> {
        self.owner.check()?;
        runtime.owner.check()?;
        if self.poisoned || self.owner.device != runtime.owner.device
            || self.extra.as_ref().map(|x| x.layout) != Some(pages.layout(CachePool::C4))
            || self.last_step.is_some_and(|last|
                (step.epoch, step.ordinal) <= (last.epoch, last.ordinal))
        {
            return Err("Pro C4 score graph page arena, owner or step differs".into());
        }
        let rank = runtime.rank.rank();
        let C4StageMemo { metadata, copies, .. } = memo;
        // R2 D-5 O-4: in-graph metadata; staging only advances the step.
        if self.c4_index.as_ref().ok_or("Pro C4 score cache is absent")?.graph_external(replay, tag)? {
            let index = self.c4_index.as_mut().ok_or("Pro C4 score cache is absent")?;
            return unsafe { index.stage_graph(&c4_index::GraphMetadata::empty(), step, replay, tag) };
        }
        if metadata.as_ref().is_none_or(|(staged, owner, _)| *staged != step || *owner != rank) {
            *metadata = Some((step, rank, Box::new(c4_index::GraphMetadata::gather(pages, step, rank)?)));
        }
        let metadata = &metadata.as_ref().expect("memo was just filled").2;
        let index = self.c4_index.as_mut().ok_or("Pro C4 score cache is absent")?;
        unsafe { index.stage_graph_batched(metadata, step, replay, tag, copies) }
    }

    /// R2 D-3: stage no rows for a verify subpass that has none this step.
    ///
    /// # Safety
    /// As [`Self::stage_c4_graph_metadata`].
    pub(in crate::real) unsafe fn stage_idle_c4_graph_metadata(
        &mut self, runtime: &ProPackedAttentionRank, pages: &PagedKv, step: StepId,
        replay: &ig_kernels::SideStream, tag: u8,
    ) -> Result<()> {
        self.owner.check()?;
        runtime.owner.check()?;
        if self.poisoned || self.owner.device != runtime.owner.device
            || self.extra.as_ref().map(|x| x.layout) != Some(pages.layout(CachePool::C4))
            || self.last_step.is_some_and(|last|
                (step.epoch, step.ordinal) <= (last.epoch, last.ordinal))
        {
            return Err("Pro C4 idle score graph page arena, owner or step differs".into());
        }
        let index = self.c4_index.as_mut().ok_or("Pro C4 score cache is absent")?;
        unsafe { index.stage_graph(&c4_index::GraphMetadata::empty(), step, replay, tag) }
    }

    /// # Safety
    /// Startup only. The arena is empty and all index pages remain unchanged.
    pub(in crate::real) unsafe fn stage_empty_c4_graph_metadata(
        &mut self, runtime: &ProPackedAttentionRank, pages: &PagedKv, step: StepId,
        replay: &ig_kernels::SideStream, tag: u8,
    ) -> Result<()> {
        self.owner.check()?;
        runtime.owner.check()?;
        if self.poisoned || self.last_step.is_some() || step.ordinal != 0
            || pages.b32_padding_swa_page().is_none()
            || pages.config().owner != runtime.rank.rank()
            || self.owner.device != runtime.owner.device
            || self.extra.as_ref().map(|x| x.layout) != Some(pages.layout(CachePool::C4))
        {
            return Err("Pro C4 dummy page arena, owner or epoch differs".into());
        }
        let index = self.c4_index.as_mut().ok_or("Pro C4 score cache is absent")?;
        unsafe { index.stage_graph(&c4_index::GraphMetadata::empty(), step, replay, tag) }
    }

    /// # Safety
    /// The fixed operands, cache updates and metadata must precede this leaf
    /// on its graph stream. Join that stream before FlashMLA or reuse.
    pub(in crate::real) unsafe fn enqueue_c4_graph_score(&mut self, stream: *mut c_void, tag: u8) -> Result<()> {
        self.owner.check()?;
        let index = self.c4_index.as_mut().ok_or("Pro C4 score cache is absent")?;
        unsafe { index.enqueue_graph(stream, tag) }
    }

    /// # Safety
    /// The Q/weight producers and metadata must precede this enqueue.
    /// Join the bound query stream before enqueueing paged score.
    pub(in crate::real) unsafe fn enqueue_c4_graph_query(&mut self, stream: *mut c_void, tag: u8) -> Result<()> {
        self.owner.check()?;
        let index = self.c4_index.as_mut().ok_or("Pro C4 score cache is absent")?;
        unsafe { index.enqueue_graph_query(stream, tag) }
    }

    /// # Safety
    /// Index compression and graph query must precede this enqueue. FlashMLA
    /// must wait on the bound score stream before reading physical IDs.
    pub(in crate::real) unsafe fn enqueue_c4_graph_topk(&self, stream: *mut c_void, tag: u8) -> Result<()> {
        self.owner.check()?;
        let index = self.c4_index.as_ref().ok_or("Pro C4 score cache is absent")?;
        unsafe { index.enqueue_graph_topk(stream, tag) }
    }

    pub(in crate::real) fn c4_graph_physical_metadata(&self, tag: u8) -> Result<(&DeviceBuf, &DeviceBuf)> {
        self.c4_index.as_ref().ok_or("Pro C4 score cache is absent")?.graph_physical_metadata(tag)
    }

    /// # Safety
    /// Release execution authority only after the matching graph commit and drain.
    pub(in crate::real) unsafe fn park_c4_graph_score(
        &mut self, step: StepId, replay: &ig_kernels::SideStream, tag: u8,
    ) -> Result<()> {
        self.owner.check()?;
        let index = self.c4_index.as_mut().ok_or("Pro C4 score cache is absent")?;
        unsafe { index.park_graph(step, replay, tag) }
    }

    /// # Safety
    /// Destroy all graphs using this owner and drain both streams first.
    pub(in crate::real) unsafe fn release_c4_graph_score(
        &mut self, replay: &ig_kernels::SideStream, score: &ig_kernels::SideStream,
    ) -> Result<()> {
        unsafe { self.release_c4_graph_score_split(replay, score, score, 0) }
    }

    /// # Safety
    /// Destroy all graphs using this owner and drain all bound streams first.
    pub(in crate::real) unsafe fn release_c4_graph_score_split(
        &mut self, replay: &ig_kernels::SideStream, query_stream: &ig_kernels::SideStream,
        score: &ig_kernels::SideStream, tag: u8,
    ) -> Result<()> {
        self.owner.check()?;
        let index = self.c4_index.as_mut().ok_or("Pro C4 score cache is absent")?;
        unsafe { index.release_graph(replay, query_stream, score, tag) }
    }

    pub(super) fn c4_graph_descriptor(&self) -> Option<serde_json::Value> {
        let mode = self.c4_graph_mode?;
        let (replays, verified_replays) = self.c4_graph.as_ref()
            .map_or((0, 0), C4LayerGraph::counts);
        Some(serde_json::json!({"mode":mode.name(), "layer":self.layer,
            "rows_per_rank":c4_layer_graph::BATCH, "replays":replays, "verified_replays":verified_replays}))
    }

    pub fn plan<'a>(
        &self,
        runtime: &ProPackedAttentionRank,
        pages: &'a PagedKv,
        step: StepId,
        sequences: &[ProPackedSequence<'_>],
    ) -> Result<ProPackedLayerPlan<'a>> {
        self.plan_with_query_cap(runtime, pages, step, sequences, EAGER_QUERY_CAP, false, false, false)
    }

    /// `bf16_prefill`: the plan feeds the BF16 sparse prefill workspace (not `decode_paged`).
    #[allow(clippy::too_many_arguments)]
    fn plan_with_query_cap<'a>(
        &self,
        runtime: &ProPackedAttentionRank,
        pages: &'a PagedKv,
        step: StepId,
        sequences: &[ProPackedSequence<'_>],
        query_cap: usize,
        resident_c4: bool,
        device_c4: bool,
        bf16_prefill: bool,
    ) -> Result<ProPackedLayerPlan<'a>> {
        self.owner.check()?;
        runtime.owner.check()?;
        if self.owner.device != runtime.owner.device {
            return Err("Pro packed layer and rank own different CUDA devices".into());
        }
        // The owner's step instance: the short region and widths, or the long ones.
        let geometry = runtime.step_geometry();
        let instance = PlanInstance {
            geometry,
            extra: self.extra.as_ref().map(|pool| pool.region(geometry).map(|(layout, _)| layout))
                .transpose()?.unwrap_or_default(),
        };
        let decode_metadata = plan_decode_metadata(
            long_attn_s2(), geometry, bf16_prefill, super::pro_parity_trace::detailed(), resident_c4,
            self.compression, device_c4,
        );
        // Varlen prefill: a step's C128 and SWA-only layers share one sparse plan
        // (it depends on positions, spans and pages, not on the layer); C4 layers carry their
        // own top-k selection and keep planning per layer, unless the device selects (B4).
        let shared = varlen::varlen_prefill() && !resident_c4 && (self.compression != Compression::C4 || device_c4);
        let key = shared.then(|| SharedPlanKey {
            pages: std::ptr::from_ref(pages) as usize,
            step,
            owner: runtime.rank.rank(),
            compression: self.compression,
            max_context: runtime.max_context,
            query_cap,
            instance,
            decode_metadata,
            spans: sequences.iter().map(|input| (input.span.tokens.clone(), input.span.positions.clone(), input.span.sample)).collect(),
        });
        if let Some(key) = &key {
            let hit = SHARED_PLAN.with(|cell| cell.borrow().iter().find(|plan| plan.key == *key).map(|plan| ProPackedLayerPlan {
                pages,
                step,
                owner: key.owner,
                layer: self.layer,
                metadata: plan.metadata.clone(),
                resident_c4: false,
                geometry: key.instance.geometry,
                decode_metadata: key.decode_metadata,
                positions: plan.positions.clone(),
                swa_writes: plan.swa_writes.clone(),
                compressed: plan.compressed.clone(),
            }));
            if let Some(plan) = hit {
                // Diagnostic (`IG_PRO_SHARED_PLAN_CHECK=1`): plan again and require equality.
                if shared_plan_check() {
                    let fresh = make_plan_with_mode(
                        pages, step, runtime.rank.rank(), self.layer, self.compression,
                        runtime.max_context, sequences, query_cap, resident_c4, varlen::varlen_prefill(), device_c4,
                        instance, decode_metadata,
                    )?;
                    let (a, b) = (&fresh.metadata, &plan.metadata);
                    if a.swa_indices != b.swa_indices || a.swa_lengths != b.swa_lengths
                        || a.extra_indices != b.extra_indices || a.extra_lengths != b.extra_lengths
                        || a.layout != b.layout || fresh.positions != plan.positions
                        || fresh.swa_writes != plan.swa_writes || fresh.compressed != plan.compressed
                    {
                        return Err(format!("Pro shared sparse plan differs from layer {}'s own plan", self.layer).into());
                    }
                }
                return Ok(plan);
            }
        }
        let plan = make_plan_with_mode(
            pages,
            step,
            runtime.rank.rank(),
            self.layer,
            self.compression,
            runtime.max_context,
            sequences,
            query_cap,
            resident_c4,
            varlen::varlen_prefill(),
            device_c4,
            instance,
            decode_metadata,
        )?;
        if let Some(key) = key {
            SHARED_PLAN.with(|cell| {
                // One plan per compression: a step's layers alternate between them.
                let mut plans = cell.borrow_mut();
                plans.retain(|plan| plan.key.compression != key.compression);
                plans.push(SharedPlan {
                    key,
                    metadata: plan.metadata.clone(),
                    positions: plan.positions.clone(),
                    swa_writes: plan.swa_writes.clone(),
                    compressed: plan.compressed.clone(),
                });
            });
        }
        Ok(plan)
    }

    /// The C4 index path of a step: [`Self::c4_index_path_in`] for the geometry its spans need
    /// (long when one ends past the short context, the rule `step_geometry` follows).
    pub(super) fn c4_index_path(
        &self, pages: &PagedKv, step: StepId, spans: &[SequenceSpan], use_bf16_prefill: bool, verify: bool,
    ) -> Result<C4IndexMode> {
        let geometry = if spans.iter().any(|span| span.positions.end > crate::pro_geometry::SHORT_MAX_CONTEXT) {
            AttentionGeometry::Long
        } else {
            AttentionGeometry::Short
        };
        self.c4_index_path_in(geometry, pages, step, spans, use_bf16_prefill, verify)
    }

    /// The C4 index path of a step on `geometry`'s instance. A long step scores every decode
    /// through the paged long instance (any number of one-position spans) and has no BF16
    /// shadow to fall back to.
    pub(super) fn c4_index_path_in(
        &self, geometry: AttentionGeometry, pages: &PagedKv, step: StepId, spans: &[SequenceSpan],
        use_bf16_prefill: bool, verify: bool,
    ) -> Result<C4IndexMode> {
        let Some(cache) = &self.c4_index else {
            return Ok(C4IndexMode { path: C4IndexPath::Existing, fused_k: false });
        };
        let path = c4_path_choice(C4PathStep {
            long: geometry == AttentionGeometry::Long,
            has_score: cache.has_score(),
            verify,
            phase: pages.dispatched_phase(step)?,
            use_bf16_prefill,
            // R2 E-5 (`IG_PRO_C4_NO_SHADOW=1`): fewer than 32 one-row spans
            // score through the raw paged path too (no BF16 shadow).
            no_shadow: crate::real::pro_block_attention::c4_no_shadow(),
        }, spans)?;
        Ok(C4IndexMode { path, fused_k: cache.has_fused_k() })
    }

    /// The long C4 index geometry of a long step (`step_geometry`), with this layer's long
    /// instance bound on first use; `None` for a short step.
    fn c4_long(&mut self, runtime: &ProPackedAttentionRank, pages: &PagedKv) -> Result<Option<C4IndexGeometry>> {
        if runtime.step_geometry() != AttentionGeometry::Long {
            return Ok(None);
        }
        let index = runtime.c4_index_long().ok_or("Pro long C4 step needs the long C4 index runtime")?;
        let geometry = C4IndexGeometry::long(pages.arena_layout(CachePool::C4).pages as usize)?;
        let cache = self.c4_index.as_mut().ok_or("Pro C4 resident cache is absent")?;
        cache.bind_long(index, &self.owner, geometry)?;
        Ok(Some(geometry))
    }

    pub(super) fn stage_c4_index(
        &mut self, runtime: &ProPackedAttentionRank, pages: &PagedKv, step: StepId,
        spans: &[SequenceSpan], prepared: &[ProPackedAttentionPrepared<'_, '_>],
    ) -> Result<()> {
        if self.c4_index.is_some() {
            if self.poisoned || !fresh_step(self.last_step, step, pages) {
                return Err("Pro C4 index layer step is poisoned or stale".into());
            }
            let long = self.c4_long(runtime, pages)?;
            let cache = self.c4_index.as_mut().ok_or("Pro C4 resident cache is absent")?;
            let rope = runtime.compressed_rope_for(runtime.step_geometry())?;
            self.poisoned = true;
            if long.is_some() {
                let index = runtime.c4_index_long().ok_or("Pro long C4 index writer runtime is absent")?;
                cache.write_long(index, &self.owner, pages, step, spans, prepared, rope)?;
            } else {
                let index = runtime.c4_index.as_ref().ok_or("Pro C4 index writer runtime is absent")?;
                cache.write(index, &self.owner, pages, step, spans, prepared, rope)?;
            }
            self.poisoned = false;
        }
        Ok(())
    }

    pub(super) fn plan_c4_decode<'a>(
        &mut self, runtime: &ProPackedAttentionRank, pages: &'a PagedKv, step: StepId,
        spans: &[SequenceSpan], sequences: &[ProPackedSequence<'_>],
        prepared: &[ProPackedAttentionPrepared<'_, '_>],
    ) -> Result<ProPackedLayerPlan<'a>> {
        let plan = self.plan_with_query_cap(runtime, pages, step, sequences, EAGER_QUERY_CAP, true, false, false)?;
        let long = self.c4_long(runtime, pages)?;
        let cache = self.c4_index.as_mut().ok_or("Pro C4 resident cache is absent")?;
        self.poisoned = true;
        let rope = runtime.compressed_rope_for(runtime.step_geometry())?;
        if long.is_some() {
            cache.score_long(&self.owner, pages, step, spans, prepared, rope, false)?;
        } else {
            cache.score(&self.owner, pages, step, spans, prepared, rope, false)?;
        }
        self.poisoned = false;
        Ok(plan)
    }

    /// Execute one eager packed layer for a dispatched rank-local step.
    ///
    /// The caller prepares the corresponding attention slot for each span in
    /// planner order. This entry point accepts M1 and M8 spans through 32 flat
    /// query rows. It groups all appends before the causal paged attention
    /// call, then finishes each slot with its own output rows. A failed step
    /// must not publish the page book or reuse these prepared slots.
    pub fn execute_prepared_chunk(
        &mut self,
        runtime: &ProPackedAttentionRank,
        context: &ProDeepGemmContext,
        pages: &PagedKv,
        step: StepId,
        spans: &[SequenceSpan],
        prepared: Vec<ProPackedAttentionPrepared<'_, '_>>,
    ) -> Result<Vec<ProBf16Activation>> {
        self.execute_chunk(runtime, context, pages, step, spans, prepared, None, None, |_| {})
    }

    /// Run the pinned SGLang BF16 gather and sparse-prefill operator boundary.
    /// Keep the rank workspace live and exclusive through the layer call.
    pub fn execute_prepared_bf16_chunk(
        &mut self,
        runtime: &ProPackedAttentionRank,
        context: &ProDeepGemmContext,
        pages: &PagedKv,
        step: StepId,
        spans: &[SequenceSpan],
        prepared: Vec<ProPackedAttentionPrepared<'_, '_>>,
        workspace: &mut ProPackedBf16Prefill,
    ) -> Result<Vec<ProBf16Activation>> {
        self.execute_timed_bf16_chunk(runtime, context, pages, step, spans, prepared, workspace, None, |_| {})
    }

    pub(super) fn execute_timed_bf16_chunk(
        &mut self,
        runtime: &ProPackedAttentionRank,
        context: &ProDeepGemmContext,
        pages: &PagedKv,
        step: StepId,
        spans: &[SequenceSpan],
        prepared: Vec<ProPackedAttentionPrepared<'_, '_>>,
        workspace: &mut ProPackedBf16Prefill,
        packed: Option<super::ProPackedSpanValues>,
        observe: impl FnMut(bool),
    ) -> Result<Vec<ProBf16Activation>> {
        workspace.check(runtime, pages)?;
        self.execute_chunk(runtime, context, pages, step, spans, prepared, Some(workspace), packed, observe)
    }

    fn execute_chunk(
        &mut self,
        runtime: &ProPackedAttentionRank,
        context: &ProDeepGemmContext,
        pages: &PagedKv,
        step: StepId,
        spans: &[SequenceSpan],
        prepared: Vec<ProPackedAttentionPrepared<'_, '_>>,
        workspace: Option<&mut ProPackedBf16Prefill>,
        // The spans' packed aggregate, whose queries and SWA projection
        // are already in the plan's row order and whose output projection runs once.
        packed: Option<super::ProPackedSpanValues>,
        mut observe: impl FnMut(bool),
    ) -> Result<Vec<ProBf16Activation>> {
        if spans.len() != prepared.len() || spans.is_empty() || context.rank() != runtime.rank {
            return Err("Pro packed chunk owner or prepared span count differs".into());
        }
        let has_score = prepared[0].c4_index_input().is_some();
        // Item B4 (C4 part): the step's score metadata and combine inputs go up once (resident,
        // shared by its C4 layers); the score writes raw ids on the device and the combine
        // makes the sparse indices there. Nothing comes back to the host.
        // A long step scores on the layer's long instance (4096-page tables, the whole arena).
        let long = if self.compression == Compression::C4 { self.c4_long(runtime, pages)? } else { None };
        let device_step = if self.compression == Compression::C4 && workspace.is_some() && c4_device::enabled() {
            let rows = spans.last().map_or(0, |span| span.tokens.end);
            let inputs = c4_device::CombineInputs::new(spans, rows)?;
            let meta = long.unwrap_or(C4IndexGeometry::SHORT);
            let capacity = c4_index::device_rows();
            // The metadata is a function of the page book, the step, the instance's table width
            // and the spans, so the step's later C4 layers reuse the first one's device copy
            // without building it again (on the long instance a 4096-page table per row).
            let key = varlen::ResidentKey::new(
                [0x2000, std::ptr::from_ref(pages) as u64, step.epoch, step.ordinal, meta.table as u64, rows as u64]
                    .into_iter()
                    .chain(spans.iter().flat_map(|span| [
                        span.request.epoch, span.request.ordinal, span.slot.owner as u64, span.slot.index as u64,
                        span.slot.generation, span.tokens.start as u64, span.tokens.end as u64,
                        span.positions.start as u64, span.positions.end as u64,
                    ])),
            );
            // A long step scored by the nonpaged indexer reads one page table row per span (its
            // calls' table rows), so only those rows are built and staged with the positions,
            // live counts and combine inputs, not a whole-block table (16 MiB per 1024 rows).
            let nonpaged_rows = long.is_some() && runtime.c4_nonpaged_long().is_some()
                && crate::real::pro_c4_nonpaged_long::meta_rows();
            let meta_capacity = c4_index::device_meta_capacity(capacity)?;
            let base = if nonpaged_rows {
                let table_rows: Vec<usize> = crate::real::pro_c4_nonpaged_long::plan_calls(spans, rows, capacity)?
                    .iter().map(|call| call.table_row).collect();
                varlen::stage_resident_keyed_ranges(
                    &self.owner, varlen::ResidentKind::C4Score, 4, meta_capacity, key, || {
                        let mut ranges = c4_index::device_score_meta_ranges_for(&meta, pages, step, spans, &table_rows)?;
                        ranges.push((c4_index::device_meta_combine_for(&meta, capacity), inputs.bytes()));
                        Ok(ranges)
                    },
                )?
            } else {
                varlen::stage_resident_keyed(
                    &self.owner, varlen::ResidentKind::C4Score, 4, meta_capacity, key, || {
                        let mut bytes = c4_index::device_score_meta_for(&meta, pages, step, spans)?;
                        bytes.extend_from_slice(&inputs.bytes());
                        Ok(bytes)
                    },
                )?
            };
            let source = if has_score {
                let cache = self.c4_index.as_mut().ok_or("Pro C4 resident cache is absent")?;
                let ids = c4_device::ids_view()?;
                self.poisoned = true;
                let rope = runtime.compressed_rope_for(runtime.step_geometry())?;
                if long.is_some() {
                    let nonpaged = runtime.c4_nonpaged_long();
                    cache.score_device_long(&self.owner, spans, &prepared, rope, rows, base, ids.ptr(), nonpaged)?;
                } else {
                    cache.score_device(&self.owner, spans, &prepared, rope, rows, base, ids.ptr())?;
                }
                self.poisoned = false;
                crate::real::pro_prefill_marks::mark("attn.score");
                c4_device::TopkSource::Scored
            } else {
                c4_device::TopkSource::Prefix
            };
            // SAFETY: in bounds of the resident metadata staged above.
            let combine_base = unsafe { base.cast::<u8>().add(c4_index::device_meta_combine_for(&meta, capacity)) }.cast();
            Some(c4_device::DeviceStep { inputs, base: combine_base, source })
        } else {
            None
        };
        let check = device_step.is_some() && c4_device::check();
        let raw_selection = if has_score && (device_step.is_none() || check) {
            let cache = self.c4_index.as_mut().ok_or("Pro C4 resident cache is absent")?;
            self.poisoned = true;
            let rope = runtime.compressed_rope_for(runtime.step_geometry())?;
            let ids = if long.is_some() {
                cache.score_long(&self.owner, pages, step, spans, &prepared, rope, true)?
            } else {
                cache.score(&self.owner, pages, step, spans, &prepared, rope, true)?
            };
            self.poisoned = false;
            crate::real::pro_prefill_marks::mark("attn.score");
            ids
        } else {
            None
        };
        let sink = prepared[0].attention_sink();
        let source_name = format!("{}attn.kv_norm.weight", crate::real::pro_native::layer_prefix(self.layer));
        let ratio = self.compression as usize;
        let mut inputs = Vec::with_capacity(spans.len());
        let mut host_inputs = Vec::new();
        let mut compressed = Vec::new();
        for (index, (span, values)) in spans.iter().zip(&prepared).enumerate() {
            let (norm, rank) = values.packed_origin();
            if rank != runtime.rank
                || norm.source_name() != source_name
                || !Arc::ptr_eq(norm.source(), &self.source)
                || values.positions() != span.positions
                || values.ratio() != ratio
                || values.attention_sink().ptr() != sink.ptr()
            {
                return Err("Pro packed chunk prepared layer, rank or position differs".into());
            }
            let rows = span.positions.len();
            let host_selection = raw_selection.as_ref().map(|ids|
                (ids[index].as_slice(), native_c4_stride(span.positions.end)));
            let selection = match host_selection.or_else(|| values.c4_selection()) {
                // The device selects (item B4) and nothing checks it on the host.
                _ if device_step.is_some() && !check => &[],
                Some((ids, stride))
                    if ratio == 4
                        && stride == native_c4_stride(span.positions.end)
                        && ids.len() == rows * stride =>
                {
                    ids
                }
                None if ratio != 4 => &[],
                _ => return Err("Pro packed chunk native C4 stride differs".into()),
            };
            if device_step.is_some() {
                // The device selects (item B4); the host selection serves the check only.
                host_inputs.push(ProPackedSequence { span, c4_selection: selection });
                inputs.push(ProPackedSequence { span, c4_selection: &[] });
            } else {
                inputs.push(ProPackedSequence {
                    span,
                    c4_selection: selection,
                });
            }
            let first = span.positions.start.checked_div(ratio).unwrap_or(0);
            let end = span.positions.end.checked_div(ratio).unwrap_or(0);
            let writes = end - first;
            if values.compressed_rows() != end {
                return Err("Pro packed chunk completed compression cursor differs".into());
            }
            match values.compressed() {
                Some((logical, rows)) if writes > 0 && logical == first => {
                    compressed.push((rows.buffer(), writes));
                }
                None if writes == 0 => {}
                _ => return Err("Pro packed chunk compressed windows differ".into()),
            }
        }
        let query_cap = workspace.as_ref().map_or(EAGER_QUERY_CAP, |ws| ws.query_cap());
        let plan = self.plan_with_query_cap(
            runtime, pages, step, &inputs, query_cap, false, device_step.is_some(), workspace.is_some(),
        )?;
        crate::real::pro_prefill_marks::mark("attn.plan");
        let batch = plan.layout().batch as usize;
        let q_row_bytes = Q_HEADS * HEAD_DIM * 2;
        let kv_row_bytes = HEAD_DIM * 2;
        let joined_queries;
        let joined_swa;
        let (queries, swa) = if let Some(packed) = &packed {
            if packed.layout().total() != batch {
                return Err("Pro packed span aggregate rows differ from the attention plan".into());
            }
            (joined_queries, joined_swa) = packed.plan_inputs();
            device_span(&self.owner, &joined_queries, batch * q_row_bytes)?;
            device_span(&self.owner, &joined_swa, batch * kv_row_bytes)?;
            (&joined_queries, &joined_swa)
        } else if let [span] = spans {
            if span.tokens != (0..batch) {
                return Err("Pro single-span attention does not cover its packed rows".into());
            }
            let queries = prepared[0].query().buffer();
            let swa = prepared[0].swa_projection().buffer();
            device_span(&self.owner, queries, batch * q_row_bytes)?;
            device_span(&self.owner, swa, batch * kv_row_bytes)?;
            (queries, swa)
        } else {
            joined_queries = join_device_rows(
                &self.owner,
                prepared.iter().zip(spans)
                    .map(|(prep, span)| (prep.query().buffer(), span.tokens.len())),
                q_row_bytes, batch,
            )?;
            joined_swa = join_device_rows(
                &self.owner,
                prepared.iter().zip(spans)
                    .map(|(prep, span)| (prep.swa_projection().buffer(), span.tokens.len())),
                kv_row_bytes, batch,
            )?;
            (&joined_queries, &joined_swa)
        };
        let extra_rows = plan.compressed_writes().len();
        let joined_extra;
        let extra = match compressed.as_slice() {
            [] if extra_rows == 0 => None,
            [(rows, count)] if *count == extra_rows => {
                device_span(&self.owner, rows, extra_rows * kv_row_bytes)?;
                Some(*rows)
            }
            _ => {
                // Each prepared output is in ascending window order, and
                // the planner concatenates groups in the same span order.
                joined_extra = join_device_rows(&self.owner, compressed, kv_row_bytes, extra_rows)?;
                Some(&joined_extra)
            }
        };
        let input = ProPackedLayerInputs {
            query_bf16: queries,
            swa_projection_bf16: swa,
            attention_sink_f32: sink,
            compressed_bf16: extra,
        };
        crate::real::pro_prefill_marks::mark("attn.inputs");
        let mut owned_output;
        // Long geometry: a C128 layer whose plan takes the on-demand workspace gets its indices
        // and lengths from the device combine, once a step; the host builds its gather ids only.
        let c128_device = self.compression == Compression::C128 && c128_device::enabled();
        let output: &mut DeviceBuf = if let Some(workspace) = workspace {
            let attention = match device_step {
                Some(device) => {
                    let ids = bf16_prefill::shared_bf16_gather(pages, step, self.compression, &inputs, false)?;
                    let host = check.then(|| make_bf16_gather(pages, step, self.compression, &host_inputs)).transpose()?;
                    LayerAttentionOutput::Bf16Device(workspace, ids, device, host)
                }
                None if c128_device && workspace.geometry() == AttentionGeometry::Long => {
                    let ids = bf16_prefill::shared_bf16_gather(pages, step, self.compression, &inputs, false)?;
                    if workspace.c128_device_takes(&ids) {
                        let combine = c128_device::C128Inputs::new(spans, ids.rows())?;
                        let host = c128_device::check()
                            .then(|| bf16_prefill::shared_bf16_gather(pages, step, self.compression, &inputs, true))
                            .transpose()?;
                        LayerAttentionOutput::Bf16C128Device(workspace, ids, combine, host)
                    } else {
                        LayerAttentionOutput::Bf16(
                            workspace, bf16_prefill::shared_bf16_gather(pages, step, self.compression, &inputs, true)?,
                        )
                    }
                }
                None => LayerAttentionOutput::Bf16(
                    workspace, bf16_prefill::shared_bf16_gather(pages, step, self.compression, &inputs, true)?,
                ),
            };
            observe(false);
            let output = self.execute_with(
                runtime,
                &plan,
                input,
                attention,
            )?;
            observe(true);
            // The resident result remains borrowed until the exact slices drain, or (packed
            // aggregate) until the output projection has been queued after its reads.
            output.ok_or("Pro BF16 sparse prefill produced no resident output")?
        } else {
            owned_output = self.execute(runtime, &plan, input)?;
            &mut owned_output
        };
        crate::real::pro_prefill_marks::mark("attn.execute");
        if let Some(packed) = packed {
            // The exact spans' rows came from this layer's packed launch. H3: `finish` zeroes
            // their padding and the bucket tail on the resident output and projects it as a
            // view, all queued on this per-thread stream ahead of the next FlashMLA launch
            // that rewrites it; only an output narrower than the bucket is copied (drained).
            return unsafe { packed.finish(context, prepared, output) };
        }
        let output: &DeviceBuf = output;
        let mut slices = spans
            .iter()
            .map(|span| allocate_staging(&self.owner, span.tokens.len() * q_row_bytes))
            .collect::<Result<Vec<_>>>()?;
        let copied = spans.iter().zip(&mut slices).try_for_each(|(span, slice)| {
            ig_kernels::copy_d2d_async(
                slice,
                0,
                output,
                span.tokens.start * q_row_bytes,
                span.tokens.len() * q_row_bytes,
            )?;
            // Padding queries attend to nothing; their rows are zero.
            let real = span.positions.len();
            if real < span.tokens.len() {
                ig_kernels::zero_async_at(slice, real * q_row_bytes, (span.tokens.len() - real) * q_row_bytes)?;
            }
            Ok::<(), ig_kernels::Error>(())
        });
        drain_chunk_copies();
        copied?;
        prepared
            .into_iter()
            .zip(slices)
            .map(|(prep, slice)| {
                // The exact span's rows came from this layer's drained packed launch.
                let residual = unsafe { prep.finish_packed(context, slice) };
                crate::real::pro_prefill_marks::mark("span.finish");
                residual
            })
            .collect()
    }

    /// Writes the reserved rows and returns the exact BF16 FlashMLA output
    /// after the owner stream drains. An error after device writes poisons
    /// this layer; the enclosing worker must keep the rank plan uncommitted.
    pub fn execute(
        &mut self,
        runtime: &ProPackedAttentionRank,
        plan: &ProPackedLayerPlan<'_>,
        input: ProPackedLayerInputs<'_>,
    ) -> Result<DeviceBuf> {
        let batch = plan.layout().batch as usize;
        if batch > EAGER_QUERY_CAP || !plan.decode_metadata {
            return Err("Pro paged eager decode cannot use a wide BF16 prefill plan".into());
        }
        let q_bytes = batch * Q_HEADS * HEAD_DIM * 2;
        let mut output = allocate_staging(&self.owner, q_bytes)?;
        if let Some(mode) = self.c4_graph_mode.filter(|_| {
            c4_layer_graph::eligible(self.layer, self.compression, batch, plan.resident_c4)
                && !super::pro_parity_trace::detailed()
                && plan.geometry == AttentionGeometry::Short
        }) {
            self.execute_c4_layer_graph(runtime, plan, &input, &mut output, mode)?;
        } else {
            self.execute_with(runtime, plan, input, LayerAttentionOutput::Paged(&mut output))?;
        }
        Ok(output)
    }

    fn check_execute(
        &self,
        runtime: &ProPackedAttentionRank,
        plan: &ProPackedLayerPlan<'_>,
        input: &ProPackedLayerInputs<'_>,
    ) -> Result<()> {
        self.owner.check()?;
        runtime.owner.check()?;
        let layout = plan.metadata.layout;
        if self.poisoned
            || self.owner.device != runtime.owner.device
            || self.layer != plan.layer
            || plan.owner != runtime.rank.rank()
            || layout.swa != self.swa.layout
            || layout.swa != plan.pages.layout(CachePool::Swa)
            || layout.extra_ratio != self.compression as u32
            || layout.extra
                != self
                    .extra
                    .as_ref()
                    .map(|pool| pool.region(plan.geometry).map(|(region, _)| region))
                    .transpose()?
                    .unwrap_or_default()
            || !fresh_step(self.last_step, plan.step, plan.pages)
        {
            return Err("Pro packed layer plan ownership, geometry, or step differs".into());
        }
        let rows = layout.batch as usize;
        let q_bytes = rows * Q_HEADS * HEAD_DIM * 2;
        device_span(&self.owner, input.query_bf16, q_bytes)?;
        device_span(&self.owner, input.swa_projection_bf16, rows * HEAD_DIM * 2)?;
        device_span(&self.owner, input.attention_sink_f32, Q_HEADS * 4)?;
        Ok(())
    }

    fn execute_with<'a>(
        &mut self,
        runtime: &ProPackedAttentionRank,
        plan: &ProPackedLayerPlan<'_>,
        input: ProPackedLayerInputs<'_>,
        output: LayerAttentionOutput<'a>,
    ) -> Result<Option<&'a mut DeviceBuf>> {
        self.check_execute(runtime, plan, &input)?;
        let workspace_geometry = match &output {
            LayerAttentionOutput::Bf16(workspace, _)
            | LayerAttentionOutput::Bf16Device(workspace, ..)
            | LayerAttentionOutput::Bf16C128Device(workspace, ..) => Some(workspace.geometry()),
            LayerAttentionOutput::Paged(_) => None,
        };
        if workspace_geometry.is_some_and(|geometry| geometry != plan.geometry) {
            return Err("Pro BF16 prefill workspace and layer plan bind different instances".into());
        }
        let layout = plan.metadata.layout;
        let rows = layout.batch as usize;
        // Item B4: a varlen prefill layer's writer rows are its step's, shared by the
        // layers of its compression; they stay resident and the writers need no drain.
        let prefill = matches!(
            output,
            LayerAttentionOutput::Bf16(..) | LayerAttentionOutput::Bf16Device(..) | LayerAttentionOutput::Bf16C128Device(..)
        );
        let resident = prefill && varlen::resident_kind(varlen::ResidentKind::Writer);
        // Long geometry too: the long instance's workspace has the short one's resident sizes,
        // and a plan past them takes the on-demand workspace in `attend` whatever this says.
        let resident_gather = prefill && varlen::resident_kind(varlen::ResidentKind::Gather);
        let compressed_ids: Vec<i32> = plan.compressed.iter().map(|write| write.physical_row).collect();
        match (plan.compressed.is_empty(), input.compressed_bf16) {
            (true, None) => {}
            (false, Some(values)) => device_span(&self.owner, values, plan.compressed.len() * HEAD_DIM * 2)?,
            _ => {
                return Err("Pro packed compressed output does not match completed windows".into())
            }
        }
        let pos_bytes: Vec<_> = plan
            .positions
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let (comp_slots, positions, write_slots) = if resident {
            let parts = varlen::resident_writer_parts();
            let [positions_cap, swa_cap, comp_cap] = parts;
            let (bytes, offsets) = varlen::pack_resident_fixed(&[
                (&pos_bytes, positions_cap), (ig_kernels::as_bytes(&plan.swa_writes), swa_cap),
                (ig_kernels::as_bytes(&compressed_ids), comp_cap),
            ])?;
            let base = varlen::stage_resident(
                &self.owner, varlen::ResidentKind::Writer, self.compression as usize,
                varlen::resident_capacity(&parts), &bytes,
            )?;
            (
                (!compressed_ids.is_empty()).then(|| varlen::resident_view(base, offsets[2], compressed_ids.len() * 4)),
                varlen::resident_view(base, offsets[0], pos_bytes.len()),
                varlen::resident_view(base, offsets[1], plan.swa_writes.len() * 4),
            )
        } else {
            (
                (!compressed_ids.is_empty()).then(|| upload_i32(&self.owner, &compressed_ids)).transpose()?,
                upload(&self.owner, &pos_bytes)?,
                upload_i32(&self.owner, &plan.swa_writes)?,
            )
        };
        let (rope, rotary_rows) = runtime.rope_for(self.compression, plan.geometry)?;
        let swa = SwaWrite {
            projection: Buffer::read(input.swa_projection_bf16),
            norm_weight: Buffer::read(&self.norm_bf16),
            rotary: Buffer::read(rope),
            positions: Buffer::read(&positions),
            slots: Buffer::read(&write_slots),
            pages: Buffer::write(&mut self.swa.bytes),
            rows: rows as i64,
            projection_row_stride: HEAD_DIM as i64,
            rotary_rows: rotary_rows as i64,
            page_count: self.swa.layout.pages as i64,
        };

        self.poisoned = true;
        let writes = (|| -> Result<()> {
            let writer = &runtime.writers.swa;
            let status = unsafe {
                (writer.launch)(
                    writer.handle.as_ptr(),
                    &swa,
                    self.owner.device,
                    PER_THREAD_STREAM,
                    self.epsilon,
                )
            };
            writer_status(status, runtime.writers.last_error)?;
            if let (Some(values), Some(slots)) = (input.compressed_bf16, &comp_slots) {
                let (pool_layout, pool_bytes) = self
                    .extra
                    .as_mut()
                    .ok_or("Pro packed compressed arena is absent")?
                    .region_mut(plan.geometry)?;
                let writer = runtime
                    .writers
                    .extra_for(self.compression)
                    .ok_or("Pro packed compressed writer is absent")?;
                let write = ExtraWrite {
                    values: Buffer::read(values),
                    slots: Buffer::read(slots),
                    pages: Buffer::write(pool_bytes),
                    rows: plan.compressed.len() as i64,
                    page_count: pool_layout.pages as i64,
                };
                let status = unsafe {
                    (writer.launch)(
                        writer.handle.as_ptr(),
                        &write,
                        self.owner.device,
                        PER_THREAD_STREAM,
                    )
                };
                writer_status(status, runtime.writers.last_error)?;
            }
            Ok(())
        })();
        // Both writers borrow temporary device metadata. Drain even on a
        // partial writer failure before these buffers can leave scope.
        // Resident writer rows (item B4) outlive the queued writers: no drain.
        if !resident {
            if let Err(error) = ig_kernels::sync_per_thread() {
                eprintln!("Pro packed writer stream could not drain: {error}");
                // Returning would release borrowed metadata with work still
                // uncertain. End the opt-in worker without unwinding.
                std::process::exit(1);
            }
        }
        writes?;

        if super::pro_parity_trace::detailed() {
            self.trace_parity_cache(plan)?;
        }
        let resident = match output {
            LayerAttentionOutput::Bf16(workspace, gather) => Some(workspace.attend(
                &gather,
                &self.swa,
                self.extra.as_ref(),
                input.query_bf16,
                input.attention_sink_f32,
                resident_gather.then_some(self.compression as usize),
            )?),
            LayerAttentionOutput::Bf16Device(workspace, ids, device, host) => Some(workspace.attend_device(
                &ids,
                &self.swa,
                self.extra.as_ref(),
                input.query_bf16,
                input.attention_sink_f32,
                &device,
                host.as_ref(),
            )?),
            LayerAttentionOutput::Bf16C128Device(workspace, ids, inputs, host) => Some(workspace.attend_c128_device(
                &ids,
                &inputs,
                &self.swa,
                self.extra.as_ref(),
                input.query_bf16,
                input.attention_sink_f32,
                host.as_deref(),
            )?),
            LayerAttentionOutput::Paged(output) => {
                self.decode_paged(runtime, &layout, plan, &input, output)?;
                None
            }
        };
        self.last_step = Some(plan.step);
        self.poisoned = false;
        Ok(resident)
    }

    fn trace_parity_cache(&self, plan: &ProPackedLayerPlan<'_>) -> Result<()> {
        use super::pro_parity_trace as trace;
        let capture = |stage, pool: &DevicePool, ids: &[i32]| -> Result<()> {
            let mut bytes = Vec::with_capacity(ids.len() * 583);
            for &id in ids {
                let offsets = pool.layout.offsets(id)?;
                let start = bytes.len();
                bytes.resize(start + 583, 0);
                pool.bytes.read(offsets.data, &mut bytes[start..start + 576])?;
                pool.bytes.read(offsets.scale, &mut bytes[start + 576..])?;
            }
            trace::host(stage, bytes, serde_json::json!({"physical_ids":ids}))
        };
        if !plan.decode_metadata {
            return Err("Pro parity cache trace needs a plan with its decode metadata".into());
        }
        let swa = plan.metadata.swa_lengths[0] as usize;
        capture("swa_cache", &self.swa, &plan.metadata.swa_indices[..swa])?;
        if let Some(extra) = &self.extra {
            let width = plan.metadata.layout.extra_width as usize;
            let ids: Vec<_> = plan.metadata.extra_indices[..width].iter().copied()
                .take_while(|&id| id >= 0).collect();
            capture("extra_cache", extra, &ids)?;
        }
        Ok(())
    }

    fn decode_paged(
        &self,
        runtime: &ProPackedAttentionRank,
        layout: &DecodeLayout,
        plan: &ProPackedLayerPlan<'_>,
        input: &ProPackedLayerInputs<'_>,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        if !plan.decode_metadata {
            return Err("Pro paged decode needs a plan with its decode metadata".into());
        }
        let swa_indices = upload_i32(&self.owner, &plan.metadata.swa_indices)?;
        let swa_lengths = upload_i32(&self.owner, &plan.metadata.swa_lengths)?;
        let extra_meta = self
            .extra
            .as_ref()
            .filter(|_| !plan.resident_c4)
            .map(|_| -> Result<_> {
                Ok((
                    upload_i32(&self.owner, &plan.metadata.extra_indices)?,
                    upload_i32(&self.owner, &plan.metadata.extra_lengths)?,
                ))
            })
            .transpose()?;
        let region = self.extra.as_ref().map(|pool| pool.region(plan.geometry)).transpose()?;
        let extra = if plan.resident_c4 {
            let (_, cache) = region.ok_or("Pro C4 attention arena is absent")?;
            let index = self.c4_index.as_ref().ok_or("Pro C4 index arena is absent")?;
            let (indices, lengths) = match plan.geometry {
                AttentionGeometry::Short => index.physical_metadata()?,
                AttentionGeometry::Long => index.physical_metadata_long()?,
            };
            Some(ExtraKv { cache, indices, lengths })
        } else {
            region.zip(extra_meta.as_ref()).map(|((_, cache), (indices, lengths))| ExtraKv {
                cache, indices, lengths,
            })
        };
        let mut lse = super::pro_parity_trace::detailed()
            .then(|| allocate_staging(&self.owner, layout.batch as usize * Q_HEADS * 4))
            .transpose()?;
        let flash = runtime.flash_for(plan.geometry)?;
        let decoded = unsafe {
            flash.decode_paged_on_stream(
                layout,
                BorrowedDecode {
                    q_bf16: input.query_bf16,
                    swa_u8: &self.swa.bytes,
                    swa_indices_i32: &swa_indices,
                    swa_lengths_i32: &swa_lengths,
                    attn_sink_f32: input.attention_sink_f32,
                    extra,
                    output_bf16: output,
                    output_lse_f32: lse.as_mut(),
                },
                self.owner.device,
                PER_THREAD_STREAM,
            )
        };
        finish_borrowed_flash(decoded)?;
        if let Some(lse) = &lse {
            super::pro_parity_trace::row("flashmla_lse", lse, Q_HEADS * 4, true)?;
        }
        Ok(())
    }

    pub fn cache_extents(&self) -> Result<([usize; 2], Option<[usize; 2]>)> {
        self.owner.check()?;
        if self.poisoned {
            return Err("Pro packed cache witness requires a completed layer".into());
        }
        let extent = |pool: &DevicePool| [pool.bytes.ptr() as usize, pool.bytes.bytes()];
        Ok((extent(&self.swa), self.extra.as_ref().map(extent)))
    }
}

fn finish_borrowed_flash(result: Result<()>) -> Result<()> {
    if let Err(error) = &result {
        if error
            .downcast_ref::<FlashMlaV4BridgeError>()
            .is_some_and(FlashMlaV4BridgeError::work_uncertain)
        {
            eprintln!("Pro packed FlashMLA stream could not drain: {error}");
            std::process::exit(1);
        }
    }
    result
}

fn native_c4_stride(end_position: usize) -> usize {
    let rows = (end_position / 4).div_ceil(INDEX_CAP_ALIGNMENT).max(1) * INDEX_CAP_ALIGNMENT;
    rows.min(C4_WIDTH)
}

fn allocate_staging(owner: &ProOperatorOwner, bytes: usize) -> Result<DeviceBuf> {
    owner.budget(bytes as u64)?;
    Ok(DeviceBuf::alloc(bytes)?)
}

/// R2 E-6: the full prefill writers' drain (relaxed under `IG_PRO_PREFILL_ASYNC=1`).
#[track_caller]
fn drain_prefill_copies() {
    if let Err(error) = crate::real::pro_ops::prefill_drain() {
        eprintln!("Pro packed prefill copy could not drain: {error}");
        std::process::exit(1);
    }
}

#[track_caller]
fn drain_chunk_copies() {
    if let Err(error) = ig_kernels::sync_per_thread() {
        eprintln!("Pro packed chunk copy could not drain: {error}");
        // Device staging and its source buffers still belong to the stream.
        std::process::exit(1);
    }
}

fn join_device_rows<'a>(
    owner: &ProOperatorOwner,
    groups: impl IntoIterator<Item = (&'a DeviceBuf, usize)>,
    row_bytes: usize,
    rows: usize,
) -> Result<DeviceBuf> {
    let size = row_bytes * rows;
    let mut output = allocate_staging(owner, size)?;
    let copied = (|| -> Result<()> {
        let mut offset = 0;
        for (source, count) in groups {
            let bytes = count * row_bytes;
            device_span(owner, source, bytes)?;
            if offset + bytes > size {
                return Err("Pro packed chunk staging exceeds its declared row count".into());
            }
            ig_kernels::copy_d2d_async(&mut output, offset, source, 0, bytes)?;
            offset += bytes;
        }
        if offset != size {
            return Err("Pro packed chunk staging omitted declared rows".into());
        }
        Ok(())
    })();
    // Under `IG_PRO_VARLEN_LAYER_NO_SYNC=1` a queued layer's join follows the layer drain rule;
    // a bad switch value drains fully and then fails as an ordinary error.
    let no_sync = varlen::layer_no_sync_requested();
    if matches!(no_sync, Ok(true)) {
        if let Err(error) = varlen::layer_drain(copied.is_err()) {
            eprintln!("Pro packed chunk copy could not drain: {error}");
            std::process::exit(1);
        }
    } else {
        drain_chunk_copies();
    }
    no_sync?;
    copied?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        pro_paged_kv::Config as KvConfig,
        pro_schedule::{
            Config as ScheduleConfig, Phase, ProScheduler, RankCompletion, RankLocalStepPlan,
            SequenceCompletion, DP_OWNERS,
        },
    };
    use std::{mem::offset_of, sync::Arc};

    pub(super) const OWNER: usize = 3;
    const CONTEXT: usize = 9216;
    const EPOCH: u64 = 41;

    fn first_decode(first_prompt: usize) -> (PagedKv, Arc<RankLocalStepPlan>) {
        first_decode_rows(&[first_prompt, 1], CONTEXT, 1)
    }

    pub(super) fn first_decode_rows(
        prompts: &[usize],
        max_context: usize,
        prefill_tokens_per_owner: usize,
    ) -> (PagedKv, Arc<RankLocalStepPlan>) {
        let config = KvConfig {
            owner: OWNER,
            epoch: EPOCH,
            slots: prompts.len(),
            max_context,
            prefill_tokens_per_owner,
        };
        let mut pages = PagedKv::new(config).unwrap();
        let mut scheduler = ProScheduler::new(
            ScheduleConfig {
                slots_per_owner: prompts.len(),
                max_waiting_per_owner: prompts.len(),
                max_context,
                prefill_tokens_per_owner,
            },
            EPOCH,
        )
        .unwrap();
        for (row, &prompt) in prompts.iter().enumerate() {
            scheduler
                .submit(OWNER, vec![11 + row as i32; prompt], 3)
                .unwrap();
        }
        loop {
            let plan = scheduler
                .prepare_rank_local_step([true; DP_OWNERS])
                .unwrap()
                .unwrap();
            pages.prepare(&plan).unwrap();
            pages.mark_dispatched(plan.id).unwrap();
            if plan.rank_modes[OWNER] == Some(Phase::Decode) {
                return (pages, plan);
            }
            scheduler.mark_dispatched(plan.id).unwrap();
            let done = std::array::from_fn(|owner| RankCompletion {
                step: plan.id,
                owner,
                sequences: plan.ranks[owner]
                    .sequences
                    .iter()
                    .map(|span| SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                        request: span.request,
                        slot: span.slot,
                        positions: span.positions.clone(),
                        sampled_token: span.sample.then_some(17),
                    })
                    .collect(),
            });
            scheduler.complete_step(plan.id, &done).unwrap();
            pages.commit_drained(&done[OWNER]).unwrap();
        }
    }

    #[test]
    fn resident_c128_graph_matches_eager_paged_metadata_at_rollover() {
        for (context, prompts) in [(8192usize, [127, 259]), (9216, [383, 256])] {
            let (pages, plan) = first_decode_rows(&prompts, context, 256);
            let spans: Vec<_> = plan.ranks[OWNER]
                .sequences
                .iter()
                .map(|span| ProPackedSequence {
                    span,
                    c4_selection: &[],
                })
                .collect();
            let eager = make_plan(
                &pages,
                plan.id,
                OWNER,
                0,
                Compression::C128,
                context,
                &spans,
            )
            .unwrap();
            let table_width = context.div_ceil(256);
            let meta =
                c128_graph::gather_step_inputs(&pages, &plan, OWNER, 2, table_width).unwrap();
            let slots: Vec<_> = eager
                .compressed_writes()
                .iter()
                .map(|write| write.physical_row)
                .collect();
            assert_eq!(meta.extra_write_slots, slots);
            assert_eq!(slots.len(), 1);
            for row in 0..2 {
                let [position, first, page0, page1] =
                    meta.swa_rows[row * 4..row * 4 + 4].try_into().unwrap();
                assert_eq!(i64::from(position), eager.positions[row]);
                let pages = [page0, page1];
                let count = eager.metadata.swa_lengths[row] as usize;
                for lane in 0..count {
                    let logical = position as usize - lane;
                    let mapped =
                        pages[logical / 256 - first as usize] * 256 + (logical % 256) as i32;
                    assert_eq!(mapped, eager.metadata.swa_indices[row * SWA_WINDOW + lane]);
                }
                let count = (position as usize + 1) / 128;
                for lane in 0..count {
                    let mapped =
                        meta.c128_table[row * table_width + lane / 2] * 2 + (lane % 2) as i32;
                    assert_eq!(
                        mapped,
                        eager.metadata.extra_indices
                            [row * eager.layout().extra_width as usize + lane]
                    );
                }
            }
            assert!(c128_graph::gather_step_inputs(&pages, &plan, OWNER, 1, table_width).is_err());
            assert!(
                c128_graph::gather_step_inputs(&pages, &plan, OWNER, 2, table_width - 1).is_err()
            );
        }
    }

    #[test]
    fn resident_swa_b32_metadata_matches_eager_at_page_and_c128_boundaries() {
        let context = 9472;
        let prompts: Vec<_> = (0..32).map(|row| [127, 256, 259, 383][row % 4]).collect();
        let (pages, plan) = first_decode_rows(&prompts, context, 256);
        let spans: Vec<_> = plan.ranks[OWNER].sequences.iter()
            .map(|span| ProPackedSequence { span, c4_selection: &[] }).collect();
        let eager = make_plan(&pages, plan.id, OWNER, 0, Compression::None, context, &spans).unwrap();
        let table_width = context.div_ceil(256);
        let staged = c128_graph::gather_decode_inputs(
            &pages, &plan, OWNER, 32, table_width, Compression::None,
        ).unwrap();
        assert!(staged.c128_table.iter().all(|&page| page == -1));
        assert!(staged.extra_write_slots.is_empty());
        for row in 0..32 {
            let [position, first, page0, page1] = staged.swa_rows[row * 4..row * 4 + 4].try_into().unwrap();
            assert_eq!(i64::from(position), eager.positions[row]);
            for lane in 0..eager.metadata.swa_lengths[row] as usize {
                let logical = position as usize - lane;
                let page = [page0, page1][logical / 256 - first as usize];
                assert_eq!(page * 256 + (logical % 256) as i32, eager.metadata.swa_indices[row * 128 + lane]);
            }
        }
        assert!(c128_graph::gather_decode_inputs(
            &pages, &plan, OWNER, 31, table_width, Compression::None,
        ).is_err());
    }

    #[test]
    fn shared_c0_plan_preserves_every_real_batch_from_one_through_thirty_two() {
        for batch in 1..=MAX_PLANNER_SLOTS_PER_OWNER {
            let prompts: Vec<_> = (0..batch).map(|row| [1, 3, 127, 259][row % 4]).collect();
            let (pages, step) = first_decode_rows(&prompts, CONTEXT, 256);
            let spans = &step.ranks[OWNER].sequences;
            assert_eq!(spans.len(), batch);
            let inputs: Vec<_> = spans
                .iter()
                .map(|span| ProPackedSequence {
                    span,
                    c4_selection: &[],
                })
                .collect();
            let plan = make_plan(
                &pages,
                step.id,
                OWNER,
                60,
                Compression::None,
                CONTEXT,
                &inputs,
            )
            .unwrap();
            assert_eq!(plan.layout().batch as usize, batch);
            assert_eq!(plan.layout().swa, pages.layout(CachePool::Swa));
            assert_eq!(plan.layout().extra, PoolLayout::default());
            assert_eq!(plan.metadata.swa_indices.len(), batch * SWA_WINDOW);
            assert!(plan.metadata.extra_lengths.is_empty());
            assert!(plan.metadata.extra_indices.is_empty());
            let mut active_rows = std::collections::HashSet::new();
            for (row, span) in spans.iter().enumerate() {
                let reserved = pages.span_pages(step.id, span.request, span.slot).unwrap();
                let live = reserved.swa_window(prompts[row]).unwrap();
                let metadata = &plan.metadata.swa_indices[row * SWA_WINDOW..(row + 1) * SWA_WINDOW];
                assert_eq!(&metadata[..live.len()], live.as_slice());
                assert!(metadata[live.len()..].iter().all(|id| *id == -1));
                assert!(live.iter().all(|id| active_rows.insert(*id)));
                assert_eq!(plan.metadata.swa_lengths[row] as usize, live.len());
                assert_eq!(plan.swa_writes[row], live[0]);
            }
        }
    }

    #[test]
    fn wide_c4_and_c128_keep_independent_shared_pool_strides_and_real_write_rows() {
        for (batch, context, c128_width) in [(8, 8192, 64), (32, 16384, 128)] {
            let prompts: Vec<_> = (0..batch).map(|row| [1, 3, 127, 4100][row % 4]).collect();
            let (pages, step) = first_decode_rows(&prompts, context, 256);
            let spans = &step.ranks[OWNER].sequences;
            for (ratio, compression, pool, width, stride) in [
                (4, Compression::C4, CachePool::C4, 1024, 37440),
                (128, Compression::C128, CachePool::C128, c128_width, 1728),
            ] {
                let selections: Vec<Vec<i32>> = spans
                    .iter()
                    .map(|span| {
                        if compression == Compression::C4 {
                            let end = span.positions.end / ratio;
                            ((end - end.min(width))..end)
                                .rev()
                                .map(|n| n as i32)
                                .collect()
                        } else {
                            Vec::new()
                        }
                    })
                    .collect();
                let inputs: Vec<_> = spans
                    .iter()
                    .zip(&selections)
                    .map(|(span, ids)| ProPackedSequence {
                        span,
                        c4_selection: ids,
                    })
                    .collect();
                let plan =
                    make_plan(&pages, step.id, OWNER, 0, compression, context, &inputs).unwrap();
                let layout = plan.layout();
                assert_eq!(layout.batch as usize, batch);
                assert_eq!(layout.extra_width as usize, width);
                assert_eq!(layout.extra, pages.layout(pool));
                assert_eq!(layout.extra.page_stride_bytes, stride);
                assert_eq!(plan.metadata.extra_indices.len(), batch * width);
                let mut expected_writes = Vec::new();
                let mut all_active_ids = std::collections::HashSet::new();
                for (row, (span, selection)) in spans.iter().zip(&selections).enumerate() {
                    let reserved = pages.span_pages(step.id, span.request, span.slot).unwrap();
                    let writes = reserved.writes(pool);
                    let logical: Vec<_> = if compression == Compression::C4 {
                        selection.iter().map(|&id| id as usize).collect()
                    } else {
                        (0..writes.end).collect()
                    };
                    let physical: Vec<_> = logical
                        .iter()
                        .map(|&id| reserved.row_id(pool, id).unwrap())
                        .collect();
                    assert!(physical.iter().all(|id| all_active_ids.insert(*id)));
                    let index = &plan.metadata.extra_indices[row * width..(row + 1) * width];
                    assert_eq!(&index[..physical.len()], physical.as_slice());
                    assert!(index[physical.len()..].iter().all(|id| *id == -1));
                    assert_eq!(
                        plan.metadata.extra_lengths[row] as usize,
                        physical.len().max(1)
                    );
                    for logical_row in writes {
                        expected_writes.push(ProPackedCompressedWrite {
                            batch_row: row,
                            logical_row,
                            physical_row: reserved.row_id(pool, logical_row).unwrap(),
                        });
                    }
                }
                assert_eq!(plan.compressed_writes(), expected_writes.as_slice());
                assert!(!expected_writes.is_empty());
            }
        }
    }

    #[test]
    fn packed_plan_rejects_an_incomplete_or_reordered_rank_batch() {
        let (pages, step) = first_decode_rows(&[1; 8], CONTEXT, 256);
        let spans = &step.ranks[OWNER].sequences;
        let mut inputs: Vec<_> = spans
            .iter()
            .map(|span| ProPackedSequence {
                span,
                c4_selection: &[],
            })
            .collect();
        let plan = |id, owner, context, input: &[ProPackedSequence<'_>]| {
            make_plan(&pages, id, owner, 0, Compression::None, context, input)
        };
        assert!(plan(step.id, OWNER, CONTEXT, &inputs).is_ok());
        assert!(plan(step.id, OWNER, CONTEXT, &inputs[..7]).is_err());
        assert!(plan(step.id, OWNER, CONTEXT, &[]).is_err());
        assert!(plan(step.id, OWNER, CONTEXT - 128, &inputs).is_err());
        assert!(plan(step.id, OWNER - 1, CONTEXT, &inputs).is_err());
        assert!(plan(
            StepId {
                ordinal: step.id.ordinal + 1,
                ..step.id
            },
            OWNER,
            CONTEXT,
            &inputs
        )
        .is_err());
        let mut other = spans[1].clone();
        other.tokens = 0..1;
        inputs[0].span = &other;
        assert!(plan(step.id, OWNER, CONTEXT, &inputs).is_err());
        for _ in 0..26 {
            inputs.push(ProPackedSequence {
                span: &spans[0],
                c4_selection: &[],
            });
        }
        assert!(plan(step.id, OWNER, CONTEXT, &inputs[..33]).is_err());
    }

    #[test]
    fn packed_eager_rejects_undispatched_or_unsupported_m2_prefill() {
        let mut scheduler = ProScheduler::new(
            ScheduleConfig {
                slots_per_owner: 8,
                max_waiting_per_owner: 8,
                max_context: CONTEXT,
                prefill_tokens_per_owner: 2,
            },
            EPOCH,
        )
        .unwrap();
        scheduler.submit(OWNER, vec![11, 12], 2).unwrap();
        let step = scheduler
            .prepare_rank_local_step([true; DP_OWNERS])
            .unwrap()
            .unwrap();
        let mut pages = PagedKv::new(KvConfig {
            owner: OWNER,
            epoch: EPOCH,
            slots: 8,
            max_context: CONTEXT,
            prefill_tokens_per_owner: 2,
        })
        .unwrap();
        pages.prepare(&step).unwrap();
        assert!(pages.dispatched_rows(step.id).is_err());
        pages.mark_dispatched(step.id).unwrap();
        assert_eq!(pages.dispatched_rows(step.id).unwrap().len(), 1);
        let inputs = [ProPackedSequence {
            span: &step.ranks[OWNER].sequences[0],
            c4_selection: &[],
        }];
        assert!(make_plan(
            &pages,
            step.id,
            OWNER,
            0,
            Compression::None,
            CONTEXT,
            &inputs
        )
        .is_err());
    }

    fn test_span(
        owner: usize,
        slot: usize,
        tokens: std::ops::Range<usize>,
        positions: std::ops::Range<usize>,
    ) -> SequenceSpan {
        use crate::pro_schedule::{RequestId, SlotId};

        SequenceSpan {
            request: RequestId {
                epoch: EPOCH,
                ordinal: (owner * 8 + slot + 1) as u64,
            },
            slot: SlotId {
                owner,
                index: slot,
                generation: 1,
            },
            tokens,
            positions,
            sample: owner == 0,
        }
    }

    fn test_chunk_plan(ordinal: u64, mixed: bool, local: Vec<SequenceSpan>) -> RankLocalStepPlan {
        use crate::pro_schedule::{RankBatch, RankLocalMode};

        let mut ranks = std::array::from_fn(|_| RankBatch::default());
        let pos = if mixed { 1 } else { 0 };
        ranks[0].tokens.push(17);
        ranks[0].sequences.push(test_span(0, 0, 0..1, pos..pos + 1));
        ranks[OWNER].tokens = vec![11; local.last().unwrap().tokens.end];
        ranks[OWNER].sequences = local;
        let rank_modes = std::array::from_fn(|owner| match owner {
            0 if mixed => Some(Phase::Decode),
            0 | OWNER => Some(Phase::Prefill),
            _ => None,
        });
        let mut global_token_offsets = [0; DP_OWNERS + 1];
        for (owner, rank) in ranks.iter().enumerate() {
            global_token_offsets[owner + 1] = global_token_offsets[owner] + rank.tokens.len();
        }
        RankLocalStepPlan {
            id: StepId {
                epoch: EPOCH,
                ordinal,
            },
            mode: if mixed {
                RankLocalMode::Mixed
            } else {
                RankLocalMode::Prefill
            },
            rank_modes,
            ranks,
            global_token_offsets,
        }
    }

    pub(super) fn prepared_mixed_chunks() -> (PagedKv, PagedKv, RankLocalStepPlan) {
        let config = |owner| KvConfig {
            owner,
            epoch: EPOCH,
            slots: 3,
            max_context: CONTEXT,
            prefill_tokens_per_owner: 384,
        };
        let mut local = PagedKv::new(config(OWNER)).unwrap();
        let mut peer = PagedKv::new(config(0)).unwrap();
        let prefix = test_chunk_plan(
            1,
            false,
            vec![
                test_span(OWNER, 0, 0..252, 0..252),
                test_span(OWNER, 1, 252..376, 0..124),
            ],
        );
        let step = test_chunk_plan(
            2,
            true,
            vec![
                test_span(OWNER, 0, 0..8, 252..260),
                test_span(OWNER, 1, 8..16, 124..132),
                test_span(OWNER, 2, 16..17, 0..1),
            ],
        );
        for (owner, pages) in [(OWNER, &mut local), (0, &mut peer)] {
            pages.prepare(&prefix).unwrap();
            pages.mark_dispatched(prefix.id).unwrap();
            pages
                .commit_drained(&RankCompletion {
                    step: prefix.id,
                    owner,
                    sequences: prefix.ranks[owner]
                        .sequences
                        .iter()
                        .map(|span| SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                            request: span.request,
                            slot: span.slot,
                            positions: span.positions.clone(),
                            sampled_token: span.sample.then_some(17),
                        })
                        .collect(),
                })
                .unwrap();
            pages.prepare(&step).unwrap();
            pages.mark_dispatched(step.id).unwrap();
        }
        (local, peer, step)
    }

    /// A long-geometry page book (the short geometry with a full-length long region): slot `i`
    /// prefilled to `histories[i]` in chunks of 8,192 rows, then a prefill step of `spans`
    /// ([`long_test_span`] slots, token rows from 0) prepared and dispatched.
    pub(super) fn prepared_long_step(histories: &[usize], spans: Vec<SequenceSpan>) -> (PagedKv, RankLocalStepPlan) {
        const BUDGET: usize = 8192;
        let long_pages = crate::pro_geometry::long_pool_min_pages(crate::pro_geometry::LONG_MAX_CONTEXT);
        let mut pages = PagedKv::new(KvConfig {
            owner: OWNER,
            epoch: EPOCH,
            slots: crate::pro_geometry::SHORT_SLOTS,
            max_context: crate::pro_geometry::SHORT_MAX_CONTEXT,
            prefill_tokens_per_owner: BUDGET,
        }).unwrap().with_long_region(long_pages).unwrap();
        let mut ordinal = 0;
        for (slot, &history) in histories.iter().enumerate() {
            for start in (0..history).step_by(BUDGET) {
                let stop = (start + BUDGET).min(history);
                ordinal += 1;
                let chunk = test_chunk_plan(ordinal, false, vec![test_span(OWNER, slot, 0..stop - start, start..stop)]);
                pages.prepare(&chunk).unwrap();
                pages.mark_dispatched(chunk.id).unwrap();
                let span = &chunk.ranks[OWNER].sequences[0];
                pages.commit_drained(&RankCompletion {
                    step: chunk.id,
                    owner: OWNER,
                    sequences: vec![SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                        request: span.request, slot: span.slot, positions: span.positions.clone(),
                        sampled_token: None,
                    }],
                }).unwrap();
            }
        }
        let step = test_chunk_plan(ordinal + 1, false, spans);
        pages.prepare(&step).unwrap();
        pages.mark_dispatched(step.id).unwrap();
        (pages, step)
    }

    /// [`test_span`] for this owner's slot `slot`.
    pub(super) fn long_test_span(slot: usize, tokens: std::ops::Range<usize>, positions: std::ops::Range<usize>) -> SequenceSpan {
        test_span(OWNER, slot, tokens, positions)
    }

    pub(super) fn causal_c4_rows(span: &SequenceSpan) -> Vec<i32> {
        let stride = native_c4_stride(span.positions.end);
        let mut rows = vec![-1; span.tokens.len() * stride];
        for (row, pos) in span.positions.clone().enumerate() {
            let live = (pos + 1) / 4;
            let selected = live.min(C4_WIDTH);
            for (dest, id) in rows[row * stride..row * stride + selected]
                .iter_mut()
                .zip((live - selected..live).rev())
            {
                *dest = id as i32;
            }
        }
        rows
    }

    #[test]
    fn m1024_gather_keeps_request_local_ids_across_query_tiles() {
        let mut pages = PagedKv::new(KvConfig {
            owner: OWNER, epoch: EPOCH, slots: 32, max_context: CONTEXT,
            prefill_tokens_per_owner: 1024,
        }).unwrap();
        let prefix = test_chunk_plan(1, false, vec![test_span(OWNER, 0, 0..509, 0..509)]);
        pages.prepare(&prefix).unwrap();
        pages.mark_dispatched(prefix.id).unwrap();
        let span = &prefix.ranks[OWNER].sequences[0];
        pages.commit_drained(&RankCompletion {
            step: prefix.id, owner: OWNER,
            sequences: vec![SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                request: span.request, slot: span.slot, positions: span.positions.clone(),
                sampled_token: None,
            }],
        }).unwrap();
        let step = test_chunk_plan(2, true, vec![
            test_span(OWNER, 0, 0..513, 509..1022),
            test_span(OWNER, 1, 513..1024, 0..511),
        ]);
        pages.prepare(&step).unwrap();
        pages.mark_dispatched(step.id).unwrap();
        let spans = &step.ranks[OWNER].sequences;
        let selections: Vec<_> = spans.iter().map(causal_c4_rows).collect();
        for ratio in [Compression::None, Compression::C4, Compression::C128] {
            let inputs: Vec<_> = spans.iter().zip(&selections).map(|(span, ids)| {
                ProPackedSequence {
                    span,
                    c4_selection: if ratio == Compression::C4 { ids } else { &[] },
                }
            }).collect();
            let gather = make_bf16_gather(&pages, step.id, ratio, &inputs).unwrap();
            gather.verify_tiled_test_windows(&pages, step.id, spans, ratio);
        }
    }

    #[test]
    fn wide_bf16_prefill_preserves_kv_geometry_and_causal_windows_across_pages() {
        let config = |rows, slots, context| KvConfig {
            owner: OWNER,
            epoch: EPOCH,
            slots,
            max_context: context,
            prefill_tokens_per_owner: rows,
        };
        for slots in [2, 8, 32] {
            for context in [128, 256, 9472, 16384] {
                assert_eq!(
                    config(32, slots, context).page_budget().unwrap(),
                    config(128, slots, context).page_budget().unwrap(),
                );
            }
        }

        let mut pages = PagedKv::new(config(128, 3, CONTEXT)).unwrap();
        for (ordinal, start) in [(1, 0), (2, 128)] {
            let prefix = test_chunk_plan(
                ordinal, false, vec![test_span(OWNER, 0, 0..128, start..start + 128)],
            );
            pages.prepare(&prefix).unwrap();
            pages.mark_dispatched(prefix.id).unwrap();
            let span = &prefix.ranks[OWNER].sequences[0];
            pages.commit_drained(&RankCompletion {
                step: prefix.id,
                owner: OWNER,
                sequences: vec![SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                    request: span.request, slot: span.slot, positions: span.positions.clone(),
                    sampled_token: None,
                }],
            }).unwrap();
        }
        let step = test_chunk_plan(3, true, vec![test_span(OWNER, 0, 0..128, 256..384)]);
        pages.prepare(&step).unwrap();
        pages.mark_dispatched(step.id).unwrap();
        let span = &step.ranks[OWNER].sequences[0];
        let selection = causal_c4_rows(span);
        for (compression, write_count) in [
            (Compression::None, 0), (Compression::C4, 32), (Compression::C128, 1),
        ] {
            let inputs = [ProPackedSequence {
                span,
                c4_selection: if compression == Compression::C4 { &selection } else { &[] },
            }];
            assert!(make_plan(&pages, step.id, OWNER, 0, compression, CONTEXT, &inputs).is_err());
            let plan = make_plan_with_query_cap(
                &pages, step.id, OWNER, 0, compression, CONTEXT, &inputs, 128, false, false,
            ).unwrap();
            assert_eq!(plan.layout().batch, 128);
            assert_eq!(plan.compressed_writes().len(), write_count);
            let reserved = pages.span_pages(step.id, span.request, span.slot).unwrap();
            assert_ne!(
                reserved.row_id(CachePool::Swa, 255).unwrap(),
                reserved.row_id(CachePool::Swa, 256).unwrap(),
            );
            for (row, position) in span.positions.clone().enumerate() {
                let causal = reserved.swa_window(position).unwrap();
                assert_eq!(
                    &plan.metadata.swa_indices[row * SWA_WINDOW..(row + 1) * SWA_WINDOW],
                    causal.as_slice(),
                );
            }
            let gather = make_bf16_gather(&pages, step.id, compression, &inputs).unwrap();
            gather.verify_wide_test_windows(reserved, span.positions.clone(), compression);
        }
    }

    #[test]
    fn mixed_prefill_flattens_causal_queries_and_groups_real_writes() {
        let (pages, peer, step) = prepared_mixed_chunks();
        assert_eq!(step.rank_modes[0], Some(Phase::Decode));
        assert_eq!(step.rank_modes[OWNER], Some(Phase::Prefill));
        let spans = &step.ranks[OWNER].sequences;
        let selections: Vec<_> = spans.iter().map(causal_c4_rows).collect();
        for (compression, ratio, extra_width, pool) in [
            (Compression::None, 0, 0, None),
            (Compression::C4, 4, 1024, Some(CachePool::C4)),
            (Compression::C128, 128, 128, Some(CachePool::C128)),
        ] {
            let inputs: Vec<_> = spans
                .iter()
                .zip(&selections)
                .map(|(span, ids)| ProPackedSequence {
                    span,
                    c4_selection: if ratio == 4 { ids } else { &[] },
                })
                .collect();
            let plan = make_plan(&pages, step.id, OWNER, 0, compression, CONTEXT, &inputs).unwrap();
            assert_eq!(plan.layout().batch, 17);
            assert_eq!(plan.layout().extra_width as usize, extra_width);
            let mut writes = Vec::new();
            for span in spans {
                let pages = pages.span_pages(step.id, span.request, span.slot).unwrap();
                for (row, pos) in span.tokens.clone().zip(span.positions.clone()) {
                    let live_swa = pages.swa_window(pos).unwrap();
                    let main = &plan.metadata.swa_indices[row * SWA_WINDOW..(row + 1) * SWA_WINDOW];
                    assert_eq!(&main[..live_swa.len()], live_swa.as_slice());
                    assert_eq!(plan.metadata.swa_lengths[row] as usize, live_swa.len());
                    assert_eq!(plan.swa_writes[row], live_swa[0]);
                    assert!(main[live_swa.len()..].iter().all(|id| *id == -1));
                    if let Some(pool) = pool {
                        let live = (pos + 1) / ratio;
                        let logical = if ratio == 4 {
                            (live - live.min(C4_WIDTH)..live).rev().collect::<Vec<_>>()
                        } else {
                            (0..live).collect()
                        };
                        let compressed: Vec<_> = logical
                            .iter()
                            .map(|&index| pages.row_id(pool, index).unwrap())
                            .collect();
                        let indices = &plan.metadata.extra_indices
                            [row * extra_width..(row + 1) * extra_width];
                        assert_eq!(&indices[..compressed.len()], compressed.as_slice());
                        assert!(indices[compressed.len()..].iter().all(|id| *id == -1));
                        assert_eq!(
                            plan.metadata.extra_lengths[row] as usize,
                            compressed.len().max(1)
                        );
                        if (pos + 1).is_multiple_of(ratio) {
                            writes.push(ProPackedCompressedWrite {
                                batch_row: row,
                                logical_row: live - 1,
                                physical_row: pages.row_id(pool, live - 1).unwrap(),
                            });
                        }
                    }
                }
            }
            assert_eq!(plan.compressed_writes(), writes.as_slice());
            assert_eq!(
                writes
                    .iter()
                    .map(|write| write.batch_row)
                    .collect::<Vec<_>>(),
                match ratio {
                    4 => vec![3, 7, 11, 15],
                    128 => vec![3, 11],
                    _ => vec![],
                },
            );
        }
        let decode = [ProPackedSequence {
            span: &step.ranks[0].sequences[0],
            c4_selection: &[],
        }];
        let plan = make_plan(&peer, step.id, 0, 0, Compression::None, CONTEXT, &decode).unwrap();
        assert_eq!(plan.layout().batch, 1);
        assert_eq!(plan.positions, [1]);
    }

    #[test]
    fn chunk_c4_rejects_future_ids_and_bad_native_stride() {
        let (pages, _, step) = prepared_mixed_chunks();
        let spans = &step.ranks[OWNER].sequences;
        let mut selections: Vec<_> = spans.iter().map(causal_c4_rows).collect();
        // The first query at position 252 can only see logical C4 rows 0..63.
        // Logical row 63 is written in this same chunk at position 255.
        selections[0][0] = 63;
        let plan = |input: &[ProPackedSequence<'_>]| {
            make_plan(&pages, step.id, OWNER, 0, Compression::C4, CONTEXT, input)
        };
        let mut inputs: Vec<_> = spans
            .iter()
            .zip(&selections)
            .map(|(span, ids)| ProPackedSequence {
                span,
                c4_selection: ids,
            })
            .collect();
        assert!(plan(&inputs).is_err());
        inputs[0].c4_selection = &selections[0][..selections[0].len() - CHUNK_ROWS];
        assert!(plan(&inputs).is_err());
        assert_eq!(native_c4_stride(1), 128);
        assert_eq!(native_c4_stride(516), 256);
        assert_eq!(native_c4_stride(CONTEXT), 1024);
    }

    #[test]
    fn writer_abis_match_the_native_headers() {
        assert_eq!(size_of::<Buffer>(), 16);
        assert_eq!(size_of::<SwaWrite>(), 128);
        assert_eq!(offset_of!(SwaWrite, rows), 96);
        assert_eq!(offset_of!(SwaWrite, page_count), 120);
        assert_eq!(size_of::<ExtraWrite>(), 64);
        assert_eq!(offset_of!(ExtraWrite, rows), 48);
    }

    #[test]
    fn shared_c4_plan_uses_the_real_page_book_and_completed_window() {
        let (pages, step) = first_decode(3);
        let spans = &step.ranks[OWNER].sequences;
        assert_eq!(
            (spans[0].positions.clone(), spans[1].positions.clone()),
            (3..4, 1..2)
        );
        let sequences = [
            ProPackedSequence {
                span: &spans[0],
                c4_selection: &[0, -1],
            },
            ProPackedSequence {
                span: &spans[1],
                c4_selection: &[-1],
            },
        ];
        let plan = make_plan(
            &pages,
            step.id,
            OWNER,
            2,
            Compression::C4,
            CONTEXT,
            &sequences,
        )
        .unwrap();
        let layout = plan.layout();
        assert_eq!(
            (
                layout.batch,
                layout.swa.pages,
                layout.extra.pages,
                layout.extra_width
            ),
            (2, 7, 72, 1024)
        );
        assert_eq!(plan.metadata.swa_lengths, [4, 2]);
        assert_eq!(plan.metadata.extra_lengths, [1, 1]);
        assert_ne!(plan.swa_writes[0] / 256, plan.swa_writes[1] / 256);
        let first = pages
            .span_pages(step.id, spans[0].request, spans[0].slot)
            .unwrap();
        let physical = first.row_id(CachePool::C4, 0).unwrap();
        assert_eq!(
            plan.compressed_writes(),
            &[ProPackedCompressedWrite {
                batch_row: 0,
                logical_row: 0,
                physical_row: physical,
            }]
        );
        assert_eq!(plan.metadata.extra_indices[0], physical);
        assert!(plan.metadata.extra_indices[1..].iter().all(|id| *id == -1));
        assert_eq!(
            &plan.metadata.swa_indices[..4],
            first.swa_window(3).unwrap().as_slice()
        );
        for bad in [&[0, 0][..], &[1], &[-2], &[]] {
            let invalid = [
                ProPackedSequence {
                    span: &spans[0],
                    c4_selection: bad,
                },
                ProPackedSequence {
                    span: &spans[1],
                    c4_selection: &[],
                },
            ];
            assert!(make_plan(
                &pages,
                step.id,
                OWNER,
                2,
                Compression::C4,
                CONTEXT,
                &invalid
            )
            .is_err());
        }
    }

    #[test]
    fn shared_c128_and_c0_keep_their_own_extra_contracts() {
        let (pages, step) = first_decode(127);
        let spans = &step.ranks[OWNER].sequences;
        let sequences = [
            ProPackedSequence {
                span: &spans[0],
                c4_selection: &[],
            },
            ProPackedSequence {
                span: &spans[1],
                c4_selection: &[],
            },
        ];
        let plan = make_plan(
            &pages,
            step.id,
            OWNER,
            0,
            Compression::C128,
            CONTEXT,
            &sequences,
        )
        .unwrap();
        assert_eq!(plan.layout().extra_width, 128);
        assert_eq!(plan.compressed_writes().len(), 1);
        assert_eq!(plan.compressed_writes()[0].logical_row, 0);
        assert_eq!(plan.metadata.extra_lengths, [1, 1]);
        assert!(plan.metadata.extra_indices[128..]
            .iter()
            .all(|id| *id == -1));
        let c0 = make_plan(
            &pages,
            step.id,
            OWNER,
            60,
            Compression::None,
            CONTEXT,
            &sequences,
        )
        .unwrap();
        assert_eq!(c0.layout().extra, PoolLayout::default());
        assert!(c0.metadata.extra_lengths.is_empty() && c0.compressed_writes().is_empty());
    }

    /// The short instance's plan is today's plan; the long instance widens the C128 index rows to
    /// a full-length request (same rows, same writes) and binds its arena region; a plan whose
    /// rows leave its instance's region is refused.
    #[test]
    fn long_instance_widens_c128_rows_and_binds_its_arena_region() {
        let (pages, step) = first_decode_rows(&[8000, 300], CONTEXT, 1);
        let spans = &step.ranks[OWNER].sequences;
        let sequences: Vec<_> = spans.iter().map(|span| ProPackedSequence { span, c4_selection: &[] }).collect();
        for compression in [Compression::None, Compression::C4, Compression::C128] {
            assert_eq!(decode_layout(&pages, 2, compression, CONTEXT),
                       decode_layout_for(&pages, 2, compression, CONTEXT, PlanInstance::short(&pages, compression)));
        }
        let short = make_plan(&pages, step.id, OWNER, 0, Compression::C128, CONTEXT, &sequences).unwrap();
        let long_instance = PlanInstance {
            geometry: AttentionGeometry::Long,
            extra: pages.layout(CachePool::C128),
        };
        let long = make_plan_with_mode(&pages, step.id, OWNER, 0, Compression::C128, CONTEXT, &sequences,
            EAGER_QUERY_CAP, false, false, false, long_instance, true).unwrap();
        assert_eq!((short.geometry, long.geometry), (AttentionGeometry::Short, AttentionGeometry::Long));
        assert_eq!((short.layout().extra_width, long.layout().extra_width), (128, 8192));
        assert_eq!(long.layout().extra, short.layout().extra);
        assert_eq!(long.metadata.extra_lengths, short.metadata.extra_lengths);
        assert_eq!(long.metadata.extra_lengths, [8001 / 128, (300 + 1) / 128]);
        assert_eq!(long.compressed_writes(), short.compressed_writes());
        assert_eq!((long.positions.clone(), long.swa_writes.clone()), (short.positions.clone(), short.swa_writes.clone()));
        assert_eq!(long.metadata.swa_indices, short.metadata.swa_indices);
        for row in 0..2 {
            let live = long.metadata.extra_lengths[row] as usize;
            assert_eq!(long.metadata.extra_indices[row * 8192..row * 8192 + live],
                       short.metadata.extra_indices[row * 128..row * 128 + live]);
            assert!(long.metadata.extra_indices[row * 8192 + live..(row + 1) * 8192].iter().all(|&id| id == -1));
        }
        // A region of one C128 page holds rows 0 and 1 only.
        let narrow = PlanInstance { geometry: AttentionGeometry::Short, extra: PoolLayout::new(1, 2) };
        assert!(make_plan_with_mode(&pages, step.id, OWNER, 0, Compression::C128, CONTEXT, &sequences,
            EAGER_QUERY_CAP, false, false, false, narrow, true).is_err());
    }

    /// With the switch on, only a long-geometry BF16 prefill plan without a host C4 selection
    /// leaves the paged decode metadata out; every decode, B32, verify, paged eager, short,
    /// traced or host-selected plan keeps it, and with the switch off nothing changes.
    #[test]
    fn only_long_bf16_prefill_plans_skip_the_decode_metadata() {
        use AttentionGeometry::{Long, Short};
        let all = [Compression::None, Compression::C4, Compression::C128];
        for compression in all {
            for device_c4 in [false, true] {
                for geometry in [Short, Long] {
                    for (bf16, trace, resident) in [(false, false, false), (true, true, false), (false, false, true),
                                                    (true, false, true)] {
                        assert!(plan_decode_metadata(true, geometry, bf16, trace, resident, compression, device_c4));
                    }
                    for bf16 in [false, true] {
                        assert!(plan_decode_metadata(false, geometry, bf16, false, false, compression, device_c4));
                    }
                }
                assert!(plan_decode_metadata(true, Short, true, false, false, compression, device_c4));
                let host_c4 = compression == Compression::C4 && !device_c4;
                assert_eq!(plan_decode_metadata(true, Long, true, false, false, compression, device_c4), host_c4);
            }
        }
    }

    /// A long BF16 prefill plan without the decode metadata has empty SWA / compressed index and
    /// length arrays and the same layout, positions, SWA writes and compressed writes as the full
    /// plan; the full long plan is unchanged; a short, resident or host-selected C4 plan refuses
    /// to drop it; and the shared-plan key tells the two apart.
    #[test]
    fn long_bf16_prefill_plans_leave_the_decode_metadata_out() {
        let (pages, _, step) = prepared_mixed_chunks();
        let spans = &step.ranks[OWNER].sequences;
        let selections: Vec<_> = spans.iter().map(causal_c4_rows).collect();
        let empty: Vec<_> = spans.iter().map(|span| ProPackedSequence { span, c4_selection: &[] }).collect();
        let host: Vec<_> = spans.iter().zip(&selections)
            .map(|(span, ids)| ProPackedSequence { span, c4_selection: ids }).collect();
        for (compression, device_c4) in [(Compression::None, false), (Compression::C128, false), (Compression::C4, true)] {
            let instance = |geometry| PlanInstance {
                geometry,
                extra: extra_pool(compression).map(|pool| pages.layout(pool)).unwrap_or_default(),
            };
            let plan = |geometry, decode_metadata| make_plan_with_mode(
                &pages, step.id, OWNER, 0, compression, CONTEXT, &empty, EAGER_QUERY_CAP, false, false, device_c4,
                instance(geometry), decode_metadata,
            );
            let full = plan(AttentionGeometry::Long, true).unwrap();
            let lean = plan(AttentionGeometry::Long, false).unwrap();
            assert!(full.decode_metadata && !lean.decode_metadata);
            let m = &lean.metadata;
            assert!(m.swa_indices.is_empty() && m.swa_lengths.is_empty() && m.extra_indices.is_empty()
                && m.extra_lengths.is_empty(), "{compression:?}");
            assert_eq!(lean.layout(), full.layout());
            assert_eq!((&lean.positions, &lean.swa_writes), (&full.positions, &full.swa_writes));
            assert_eq!(lean.compressed_writes(), full.compressed_writes());
            assert_eq!(full.metadata.swa_indices.len(), 17 * SWA_WINDOW);
            assert_eq!(full.metadata.swa_lengths.len(), 17);
            if compression != Compression::None {
                assert_eq!(full.metadata.extra_lengths.len(), 17);
                assert_eq!(full.metadata.extra_indices.len(), 17 * full.layout().extra_width as usize);
            }
            // The short instance's full plan is today's plan.
            let short = plan(AttentionGeometry::Short, true).unwrap();
            assert_eq!(full.metadata.swa_indices, short.metadata.swa_indices);
            assert_eq!(full.metadata.swa_lengths, short.metadata.swa_lengths);
            assert_eq!(full.metadata.extra_lengths, short.metadata.extra_lengths);
            assert!(plan(AttentionGeometry::Short, false).is_err());
        }
        // A host C4 selection is validated by the plan: it keeps the metadata.
        let instance = PlanInstance { geometry: AttentionGeometry::Long, extra: pages.layout(CachePool::C4) };
        assert!(make_plan_with_mode(&pages, step.id, OWNER, 0, Compression::C4, CONTEXT, &host, EAGER_QUERY_CAP,
            false, false, false, instance, true).is_ok());
        assert!(make_plan_with_mode(&pages, step.id, OWNER, 0, Compression::C4, CONTEXT, &host, EAGER_QUERY_CAP,
            false, false, false, instance, false).is_err());
        assert!(make_plan_with_mode(&pages, step.id, OWNER, 0, Compression::C4, CONTEXT, &empty, EAGER_QUERY_CAP,
            true, false, false, instance, false).is_err());
        let key = |decode_metadata| SharedPlanKey {
            pages: 1, step: step.id, owner: OWNER, compression: Compression::C128, max_context: CONTEXT,
            query_cap: 2048, instance: PlanInstance { geometry: AttentionGeometry::Long, extra: PoolLayout::default() },
            decode_metadata, spans: vec![(0..17, 0..17, false)],
        };
        assert!(key(true) == key(true) && key(true) != key(false));
    }

    /// An owner's 1024-row step of sixteen padded short prompts holds
    /// far more than 255 padding rows; they cycle over the sentinel page's rows
    /// 1..=255 and never touch its zero row (a measured run refused it).
    #[test]
    fn padding_rows_of_a_1024_row_step_cycle_over_the_sentinel_page() {
        use crate::pro_schedule::{ProScheduler, DP_OWNERS};
        let mut scheduler = ProScheduler::new_full_prefill_8192(71, 64).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        scheduler.enable_variable_tail_padding().unwrap();
        scheduler.enable_variable_prefill_rows(1024).unwrap();
        for index in 0..16 {
            scheduler.submit(0, vec![100 + index; 34], 3).unwrap();
        }
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        let mut pages = PagedKv::new(KvConfig {
            owner: 0, epoch: 71, slots: 32, max_context: 9472, prefill_tokens_per_owner: 8192,
        }).unwrap().with_b32_padding().unwrap();
        pages.prepare(&plan).unwrap();
        pages.mark_dispatched(plan.id).unwrap();
        let inputs: Vec<_> = plan.ranks[0].sequences.iter()
            .map(|span| ProPackedSequence { span, c4_selection: &[] }).collect();
        let packed = make_plan_with_query_cap(&pages, plan.id, 0, 0, Compression::None, 9472, &inputs, 1024, false, false).unwrap();
        assert_eq!(packed.layout().batch, 1024);
        let sentinel = pages.b32_padding_swa_page().unwrap() as i32 * 256;
        let padding: Vec<i32> = plan.ranks[0].sequences.iter()
            .flat_map(|span| span.tokens.start + span.positions.len()..span.tokens.end)
            .map(|row| packed.swa_writes[row]).collect();
        assert_eq!(padding.len(), 16 * 30);
        assert!(padding.iter().all(|&row| (sentinel + 1..sentinel + 256).contains(&row)));
    }

    /// The short instance takes today's C4 paths; a long step scores every one-position decode
    /// on the paged long instance and never falls back to the BF16 shadow.
    #[test]
    fn long_steps_score_every_decode_and_refuse_the_bf16_shadow() {
        let step = |long, phase, use_bf16_prefill| C4PathStep {
            long, has_score: true, verify: false, phase, use_bf16_prefill, no_shadow: false,
        };
        let decode = |count: usize, start: usize| -> Vec<SequenceSpan> {
            (0..count).map(|row| test_span(3, row, row..row + 1, start + row..start + row + 1)).collect()
        };
        let decode_phase = Some(Phase::Decode);
        let prefill_phase = Some(Phase::Prefill);
        // Short decode: 32 spans score paged, fewer keep the shadow (unless no_shadow).
        let full = decode(c4_index::BATCH, 5000);
        let few = decode(3, 5000);
        assert!(matches!(c4_path_choice(step(false, decode_phase, false), &full).unwrap(), C4IndexPath::PagedScore));
        assert!(matches!(c4_path_choice(step(false, decode_phase, false), &few).unwrap(), C4IndexPath::MaintainCache));
        let no_shadow = C4PathStep { no_shadow: true, ..step(false, decode_phase, false) };
        assert!(matches!(c4_path_choice(no_shadow, &few).unwrap(), C4IndexPath::PagedScore));
        // Long decode: any count of one-position spans scores paged.
        let long_few = decode(3, 500_000);
        assert!(matches!(c4_path_choice(step(true, decode_phase, false), &long_few).unwrap(), C4IndexPath::PagedScore));
        assert!(matches!(c4_path_choice(step(true, decode_phase, false), &decode(32, 500_000)).unwrap(),
                         C4IndexPath::PagedScore));
        // BF16 prefill: the whole prefix up to 1024 C4 rows, the paged score past it, on both.
        let early = [test_span(3, 0, 0..1024, 0..1024)];
        let late = [test_span(3, 0, 0..1024, 9000..10024)];
        for long in [false, true] {
            assert!(matches!(c4_path_choice(step(long, prefill_phase, true), &early).unwrap(), C4IndexPath::DirectPrefix));
            assert!(matches!(c4_path_choice(step(long, prefill_phase, true), &late).unwrap(), C4IndexPath::PagedScore));
        }
        // No shadow for a long step: verify, a missing scorer or a prefill without BF16 refuse.
        assert!(c4_path_choice(C4PathStep { verify: true, ..step(true, decode_phase, false) }, &long_few).is_err());
        assert!(c4_path_choice(C4PathStep { has_score: false, ..step(true, decode_phase, false) }, &long_few).is_err());
        assert!(c4_path_choice(step(true, prefill_phase, false), &late).is_err());
        assert!(matches!(c4_path_choice(step(false, prefill_phase, false), &late).unwrap(), C4IndexPath::MaintainCache));
        let multi = [test_span(3, 0, 0..2, 500_000..500_002)];
        assert!(c4_path_choice(step(true, decode_phase, false), &multi).is_err());
    }

    /// GPU only (`cargo test -- --ignored`): with a long region, the host tier's view of a C4
    /// pool covers its whole arena, so a long-region page backed up to the host and loaded into
    /// another long-region page carries its bytes, and a page past the arena is refused.
    #[test]
    #[ignore = "needs a GPU"]
    fn the_host_tier_view_moves_long_region_pages() {
        use crate::pro_l2_backend::{cuda::CudaCopier, PageCopier};
        use inferground_cache::spec::{DevicePoolView, PoolDecl, PoolLayout as DeclLayout, PoolRole, TreeComponent};
        use inferground_cache::PoolName;
        let pages = PagedKv::new(crate::pro_paged_kv::Config {
            owner: 0, epoch: 1, slots: crate::pro_geometry::SHORT_SLOTS,
            max_context: crate::pro_geometry::SHORT_MAX_CONTEXT, prefill_tokens_per_owner: 2048,
        })
        .unwrap()
        .with_long_region(8)
        .unwrap();
        let owner = super::ProOperatorOwner::new(0, 0).unwrap();
        let c4 = crate::pro_paged_kv::CachePool::C4;
        let mut pool = DevicePool::allocate_arena(&owner, pages.layout(c4), pages.arena_layout(c4)).unwrap();
        let short = pages.layout(c4).pages;
        let (base, stride, rows) = pool.host_tier_view();
        assert_eq!(rows, u64::from(short) + 8, "the view covers the long region");
        let item = stride as usize;
        let pattern = |page: u32| -> Vec<u8> { (0..item).map(|i| (i as u32).wrapping_mul(29).wrapping_add(page * 11) as u8).collect() };
        let (from, to) = (short + 2, short + 6);
        pool.allocation.write(from as usize * item, &pattern(from)).unwrap();
        let name = PoolName::Sidecar(crate::pro_host_tier::cache_spec::sidecar::C4_KV);
        let decls = [PoolDecl {
            name,
            label: "test",
            role: PoolRole::Primary(TreeComponent::Full),
            layout: DeclLayout { layers: 1, rows_per_page: 1, row_bytes: stride as u32, split_kv: false },
        }];
        let views = [DevicePoolView { name, layer_bases: vec![(base, None)], row_stride_bytes: stride, num_rows: rows }];
        let copier = CudaCopier::new(&decls, &views, |_| 4).unwrap();
        let stream = copier.new_stream();
        copier.copy_pages(&stream, true, name, 0, &[(from, 1)]).unwrap();
        copier.copy_pages(&stream, false, name, 0, &[(to, 1)]).unwrap();
        copier.synchronize(&stream);
        let mut got = vec![0u8; item];
        pool.allocation.read(to as usize * item, &mut got).unwrap();
        assert_eq!(got, pattern(from), "long-region page {to} holds page {from}'s bytes");
        assert!(copier.copy_pages(&stream, true, name, 0, &[(short + 8, 0)]).is_err(), "past the arena");
    }
}
