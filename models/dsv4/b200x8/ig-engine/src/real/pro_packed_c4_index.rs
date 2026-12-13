//! Resident C4 index pages and the fixed B32 SGLang score boundary.
//!
//! Two instances of the paged C4 index family exist, described by a [`C4IndexGeometry`]: the
//! short one (37-page tables, the official path, unchanged) and the long one (4096-page tables,
//! 262,144 C4 entries per row, the whole arena of short and long regions) that owners with a
//! long-geometry request resident use, eager or in their long decode / verify graphs (see
//! [`IndexCache::bind_long`] and [`IndexCache::bind_graph_long`]).

use super::{
    allocate_staging, device_span, Buffer, Library, ProOperatorOwner, ProPackedArtifact,
    ProPackedAttentionPrepared, Result, PER_THREAD_STREAM,
};
use crate::{
    pro_geometry::{
        long_pool_pages, LONG_C4_ENTRIES, LONG_MAX_CONTEXT, LONG_TABLE_PAGES, SHORT_BOOK_PAGES,
        SHORT_MAX_CONTEXT, SHORT_TABLE_PAGES,
    },
    pro_paged_kv::{CachePool, PagedKv},
    pro_schedule::{Phase, SequenceSpan, StepId},
};
use crate::real::pro_c4_nonpaged_long::{self as nonpaged_long, ProC4NonpagedLong};
use ig_kernels::{DeviceBuf, SideStream};
use std::{
    collections::HashSet,
    ffi::{c_int, c_void},
    ptr::{null_mut, NonNull},
    rc::Rc,
};

pub(super) const BATCH: usize = 32;
pub(in crate::real) const TABLE: usize = SHORT_TABLE_PAGES;
const CONTEXT: usize = SHORT_MAX_CONTEXT;
const PAGE: usize = 64;
const ARENA: usize = SHORT_BOOK_PAGES;
pub(super) const PAGE_BYTES: usize = 8448;
const QUERY: usize = 64 * 128;
const HEADS: usize = 64;
const TOPK: usize = 1024;
const LOGITS: usize = logits_stride(TABLE);
const SCHEDULE: usize = 149 * 2;
const STAGING_ROWS: usize = 128;
/// The long instance's largest arena: the long native libraries admit up to 65,536 pages.
const LONG_MAX_ARENA_PAGES: usize = 65536;
const _: () = assert!(ARENA == BATCH * TABLE && LOGITS == 2560);
const _: () = assert!(logits_stride(LONG_TABLE_PAGES) == LONG_C4_ENTRIES && LONG_TABLE_PAGES * PAGE == LONG_C4_ENTRIES);

/// The MQA logits row stride for page tables `table` pages wide: their C4 entries rounded up
/// to the 256-entry split (the paged MQA bridge's rule).
const fn logits_stride(table: usize) -> usize {
    (table * PAGE).div_ceil(256) * 256
}

/// Which instance of the paged C4 index family a geometry or a runtime belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::real) enum C4IndexKind {
    /// The official instance: 37-page tables over the short region (`ARENA` pages).
    Short,
    /// The long instance: 4096-page tables over the whole arena.
    Long,
}

/// The shape of one paged C4 index instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::real) struct C4IndexGeometry {
    pub kind: C4IndexKind,
    /// Book pages of one row's page table.
    pub table: usize,
    /// Positions a request reaches: the rotary rows the query and the K writer read.
    pub context: usize,
    /// Pages of the device arena the score plans bind.
    pub arena: usize,
}

impl C4IndexGeometry {
    /// Today's instance, bit for bit.
    pub const SHORT: Self =
        Self { kind: C4IndexKind::Short, table: TABLE, context: CONTEXT, arena: ARENA };

    /// The long instance over an arena of `arena` pages (the short region plus the long one).
    pub fn long(arena: usize) -> Result<Self> {
        if !(SHORT_BOOK_PAGES..=LONG_MAX_ARENA_PAGES).contains(&arena) {
            return Err(format!(
                "Pro long C4 index arena of {arena} pages is outside {SHORT_BOOK_PAGES}..={LONG_MAX_ARENA_PAGES}"
            )
            .into());
        }
        Ok(Self { kind: C4IndexKind::Long, table: LONG_TABLE_PAGES, context: LONG_MAX_CONTEXT, arena })
    }

    /// The long instance for a long region of `long_pages` book pages per owner.
    pub fn long_with_pool(long_pages: usize) -> Result<Self> {
        Self::long(SHORT_BOOK_PAGES.checked_add(long_pages).ok_or("Pro long C4 index arena overflows")?)
    }

    /// The long instance for this process's long region (`IG_PRO_LONG_POOL_PAGES`).
    #[allow(dead_code)] // Called by the long eager and graph paths.
    pub fn long_from_env() -> Result<Self> {
        Self::long_with_pool(long_pool_pages()?)
    }

    /// C4 entries one row's page table covers (2,368 short, 262,144 long).
    pub const fn live(&self) -> usize {
        self.table * PAGE
    }

    /// The MQA logits row stride (2,560 short, 262,144 long): [`Self::live`] rounded up to the
    /// 256-entry split.
    pub const fn logits(&self) -> usize {
        self.live().div_ceil(256) * 256
    }

    pub const fn table_bytes(&self, rows: usize) -> usize {
        rows * self.table * 4
    }

    pub const fn logits_bytes(&self, rows: usize) -> usize {
        rows * self.logits() * 4
    }

    /// SGLang's TopK plan of `rows` rows: `[rows + 1, 2]` i32, row 0 the global plan word pair.
    pub const fn topk_plan_bytes(&self, rows: usize) -> usize {
        (rows + 1) * 8
    }

    /// The bytes of the rotary table the query and the K writer read.
    pub const fn rotary_bytes(&self) -> usize {
        self.context * 64 * 4
    }

    /// The pinned staging of one eager score tile: positions, live counts, lengths, tables.
    const fn host_tile_bytes(&self) -> usize {
        3 * SCALARS + SCALARS * self.table
    }

    /// The short instance binds exactly the short region; the long one exactly its arena.
    fn check_arena(&self, pages: usize) -> Result<()> {
        let expected = match self.kind {
            C4IndexKind::Short => ARENA,
            C4IndexKind::Long => self.arena,
        };
        if pages != expected {
            return Err("Pro C4 paged score requires the resident arena and a physical decode bucket".into());
        }
        Ok(())
    }
}
/// A varlen step's token rows: the block capacity (1024, or 2048 with the 2048-row variable
/// prefill; `varlen::block_capacity`).
fn max_prefill_rows() -> usize {
    super::varlen::block_capacity()
}
/// The fused K writes of a step of `rows` token rows: every completed C4 window, plus one
/// partial window per span.
const fn max_fused_writes_for(rows: usize) -> usize {
    rows / 4 + BATCH - 1
}
const FUSED_PLAN_BYTES: usize = 16;
/// Item B4: the resident fused K blob's parts at full capacity (slots, plan).
pub(super) fn fused_resident_parts() -> [usize; 2] {
    let writes = max_fused_writes_for(max_prefill_rows());
    [writes * 8, writes * FUSED_PLAN_BYTES]
}
const SCALARS: usize = 4 * BATCH;
const POSITION_BYTES: usize = 8 * BATCH;
const TABLE_BYTES: usize = SCALARS * TABLE;
const GRAPH_HOST_BYTES: usize = POSITION_BYTES + 2 * SCALARS + TABLE_BYTES;

/// The pinned staging of one graph score of `rows` rows: positions, live counts and lengths at
/// their 32-row offsets, then the tables (the short instance keeps its 32-row stage).
const fn graph_host_bytes(geometry: &C4IndexGeometry, rows: usize) -> usize {
    match geometry.kind {
        C4IndexKind::Short => GRAPH_HOST_BYTES,
        C4IndexKind::Long => POSITION_BYTES + 2 * SCALARS + geometry.table_bytes(rows),
    }
}

#[derive(Clone, Copy)]
pub struct ProPackedC4IndexArtifacts<'a> {
    pub store: ProPackedArtifact<'a>,
    pub fused_k: Option<ProPackedArtifact<'a>>,
    pub score: Option<ProPackedC4ScoreArtifacts<'a>>,
}

#[derive(Clone, Copy)]
pub struct ProPackedC4ScoreArtifacts<'a> {
    pub query: ProPackedArtifact<'a>,
    pub mqa: ProPackedArtifact<'a>,
    pub cubin: ProPackedArtifact<'a>,
    pub metadata: ProPackedArtifact<'a>,
}

type Store = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const i32,
    *mut i32,
    u32,
    u32,
    *mut c_void,
) -> c_int;
type MakeKPlan =
    unsafe extern "C" fn(*const KShape, *const u32, *const i64, *mut c_void, usize) -> c_int;
type StoreK = unsafe extern "C" fn(*const KShape, *const KBuffers, *mut c_void) -> c_int;
type Query = unsafe extern "C" fn(*const QueryShape, *const QueryBuffers, *mut c_void) -> c_int;
type Open = unsafe extern "C" fn(*mut *mut c_void, *const c_void, usize) -> c_int;
type BindMqa = unsafe extern "C" fn(
    *mut *mut c_void,
    *mut c_void,
    *const MqaShape,
    *const [Buffer; 7],
) -> c_int;
type BindMetadataRows = unsafe extern "C" fn(*mut *mut c_void, u32, *const [Buffer; 6]) -> c_int;
type BindMetadata = unsafe extern "C" fn(*mut *mut c_void, *const [Buffer; 6]) -> c_int;
type Enqueue = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type Close = unsafe extern "C" fn(*mut c_void) -> c_int;

#[repr(C)]
struct KShape {
    rows: u32,
    rotary_rows: u32,
    pages: u32,
    element_bytes: u32,
    epsilon: f32,
}

#[repr(C)]
struct KBuffers {
    pooled: *const c_void,
    norm: *const c_void,
    rope: *const c_void,
    plan: *const c_void,
    slots: *const c_void,
    cache: *mut c_void,
}

#[repr(C)]
struct MqaShape {
    batch: u32,
    arena: u32,
    table: u32,
    stride: u32,
}

#[repr(C)]
struct QueryShape {
    rows: u32,
    rotary_rows: u32,
    weight_stride_bf16: u32,
    position_bytes: u32,
}

#[repr(C)]
struct QueryBuffers {
    query_bf16: *const c_void,
    weights_bf16: *const c_void,
    rotary_f32: *const c_void,
    positions: *const c_void,
    query_fp8: *mut c_void,
    weights_f32: *mut c_void,
}

fn check(status: c_int, operation: &str) -> Result<()> {
    if status != 0 {
        return Err(format!("Pro C4 index {operation}: CUDA status {status}").into());
    }
    Ok(())
}

fn require_handle(status: c_int, ptr: *mut c_void, name: &str) -> Result<NonNull<c_void>> {
    check(status, name)?;
    NonNull::new(ptr).ok_or_else(|| format!("Pro C4 index {name} returned no handle").into())
}

fn open_library(artifact: ProPackedArtifact<'_>) -> Result<Library> {
    artifact.verify()?;
    Library::open(artifact.path)
}

macro_rules! symbol {
    ($library:expr, $name:expr, $ty:ty) => {{
        let raw = $library.symbol($name)?.as_ptr();
        unsafe { std::mem::transmute::<*mut c_void, $ty>(raw) }
    }};
}

struct Handle {
    ptr: NonNull<c_void>,
    close: Close,
}

impl Drop for Handle {
    fn drop(&mut self) {
        let status = unsafe { (self.close)(self.ptr.as_ptr()) };
        if status != 0 {
            eprintln!("Pro C4 index plan destruction failed with CUDA status {status}");
        }
    }
}

struct ScoreRuntime {
    module: Handle,
    bind_mqa: BindMqa,
    close_mqa: Close,
    bind_metadata: BindMetadata,
    close_metadata: Close,
    query: Query,
    /// Long instance only: the query fusion over a whole long prefill call (up to
    /// [`LONG_QUERY_CALL_ROWS`] rows) in one launch.
    query_call: Option<Query>,
    schedule: Enqueue,
    mqa: Enqueue,
    topk_physical: Enqueue,
    topk_raw: Enqueue,
    kind: C4IndexKind,
    _libraries: [Library; 3],
}

/// Query rows the long query library's one-launch entry admits (`kLongCallRows`, compared at load).
const LONG_QUERY_CALL_ROWS: usize = 8192;
// A long nonpaged call covers at most one varlen block's rows of one request: up to the long
// prefill blocks' 8192, the nonpaged indexer's own bound.
const _: () = assert!(crate::pro_schedule::LONG_VARLEN_PREFILL_ROWS <= LONG_QUERY_CALL_ROWS);
const _: () = assert!(nonpaged_long::MAX_ROWS <= LONG_QUERY_CALL_ROWS);

type Limits2 = unsafe extern "C" fn(*mut u32, *mut u32) -> c_int;
type Limits1 = unsafe extern "C" fn(*mut u32) -> c_int;

/// The admitted maxima a long-instance library reports (`*_limits` / `*_geometry`, exported
/// only by the long build): a short library loaded as long has no such symbol.
fn long_limits2(library: &Library, name: &std::ffi::CStr) -> Result<(u32, u32)> {
    let query = symbol!(library, name, Limits2);
    let (mut first, mut second) = (0, 0);
    check(unsafe { query(&mut first, &mut second) }, "long limits")?;
    Ok((first, second))
}

fn long_limits1(library: &Library, name: &std::ffi::CStr) -> Result<u32> {
    let query = symbol!(library, name, Limits1);
    let mut value = 0;
    check(unsafe { query(&mut value) }, "long limits")?;
    Ok(value)
}

fn require_long(found: bool, library: &str) -> Result<()> {
    if !found {
        return Err(format!("Pro long C4 index {library} library differs from the long geometry").into());
    }
    Ok(())
}

impl ScoreRuntime {
    fn load(artifacts: ProPackedC4ScoreArtifacts<'_>, kind: C4IndexKind) -> Result<Self> {
        let q = open_library(artifacts.query)?;
        let m = open_library(artifacts.mqa)?;
        let k = open_library(artifacts.metadata)?;
        if kind == C4IndexKind::Long {
            let (table, logits) = long_limits2(&k, c"ds_pro_c4_paged_geometry")?;
            require_long((table as usize, logits as usize) == (LONG_TABLE_PAGES, LONG_C4_ENTRIES), "metadata")?;
            let (arena, table) = long_limits2(&m, c"ds_pro_paged_mqa_limits")?;
            require_long(arena as usize == LONG_MAX_ARENA_PAGES && table as usize == LONG_TABLE_PAGES, "MQA")?;
            require_long(long_limits1(&q, c"ds_pro_c4_index_query_limits")? as usize == LONG_MAX_CONTEXT, "query")?;
            require_long(long_limits1(&q, c"ds_pro_c4_index_query_call_rows")? as usize == LONG_QUERY_CALL_ROWS, "query call")?;
        }
        let query_call =
            if kind == C4IndexKind::Long { Some(symbol!(q, c"ds_pro_c4_index_query_call_on_stream", Query)) } else { None };
        artifacts.cubin.verify()?;
        let cubin = std::fs::read(artifacts.cubin.path)?;
        let open = symbol!(m, c"ds_pro_paged_mqa_open", Open);
        let close = symbol!(m, c"ds_pro_paged_mqa_close", Close);
        let mut ptr = null_mut();
        let status = unsafe { open(&mut ptr, cubin.as_ptr().cast(), cubin.len()) };
        let module = Handle {
            ptr: require_handle(status, ptr, "open MQA cubin")?,
            close,
        };
        Ok(Self {
            module,
            bind_mqa: symbol!(m, c"ds_pro_paged_mqa_bind", BindMqa),
            close_mqa: symbol!(m, c"ds_pro_paged_mqa_unbind", Close),
            bind_metadata: symbol!(k, c"ds_pro_c4_paged_bind", BindMetadata),
            close_metadata: symbol!(k, c"ds_pro_c4_paged_unbind", Close),
            query: symbol!(q, c"ds_pro_c4_index_query_on_stream", Query),
            query_call,
            schedule: symbol!(k, c"ds_pro_c4_paged_schedule", Enqueue),
            mqa: symbol!(m, c"ds_pro_paged_mqa_enqueue", Enqueue),
            topk_physical: symbol!(k, c"ds_pro_c4_paged_topk", Enqueue),
            topk_raw: symbol!(k, c"ds_pro_c4_paged_topk_raw", Enqueue),
            kind,
            _libraries: [q, m, k],
        })
    }
}

struct FusedK {
    plan: MakeKPlan,
    store: StoreK,
    _library: Library,
}

impl FusedK {
    fn load(artifact: ProPackedArtifact<'_>, kind: C4IndexKind) -> Result<Self> {
        let library = open_library(artifact)?;
        if kind == C4IndexKind::Long {
            let (pages, rotary) = long_limits2(&library, c"ds_pro_c4_index_k_limits")?;
            require_long(pages as usize == LONG_MAX_ARENA_PAGES && rotary as usize == LONG_MAX_CONTEXT, "fused K")?;
        }
        Ok(Self {
            plan: symbol!(library, c"ds_pro_c4_index_k_plan", MakeKPlan),
            store: symbol!(library, c"ds_pro_c4_index_k_on_stream", StoreK),
            _library: library,
        })
    }
}

pub(super) struct IndexRuntime {
    store: Store,
    fused_k: Option<FusedK>,
    score: Option<Rc<ScoreRuntime>>,
    kind: C4IndexKind,
    _store_lib: Library,
}

impl IndexRuntime {
    /// The long instance's libraries (the `long/` set of the packed-attention assets): the
    /// paged-f32 profile, every library checked against the long geometry it was built for.
    #[allow(dead_code)] // Called by the long eager and graph paths.
    pub(in crate::real) fn load_long(artifacts: ProPackedC4IndexArtifacts<'_>) -> Result<Self> {
        let (Some(fused_k), Some(score)) = (artifacts.fused_k, artifacts.score) else {
            return Err("Pro long C4 index needs the fused K writer and the paged score".into());
        };
        let store = open_library(artifacts.store)?;
        require_long(long_limits1(&store, c"ds_pro_c4_index_store_limits")? as usize == LONG_MAX_ARENA_PAGES, "store")?;
        Ok(Self {
            store: symbol!(store, c"ds_pro_c4_index_store_on_stream", Store),
            fused_k: Some(FusedK::load(fused_k, C4IndexKind::Long)?),
            score: Some(Rc::new(ScoreRuntime::load(score, C4IndexKind::Long)?)),
            kind: C4IndexKind::Long,
            _store_lib: store,
        })
    }

    #[allow(dead_code)] // Called by the long eager and graph paths.
    pub(in crate::real) fn kind(&self) -> C4IndexKind {
        self.kind
    }

    pub(super) fn full_decode_ready(&self) -> bool {
        self.fused_k.is_some() && self.score.is_some()
    }

    pub(super) fn mode(&self) -> &'static str {
        if self.fused_k.is_some() {
            "paged-f32"
        } else if self.score.is_some() {
            "paged"
        } else {
            "cache"
        }
    }

    pub(super) fn load(
        artifacts: ProPackedC4IndexArtifacts<'_>,
        max_context: usize,
    ) -> Result<Self> {
        if artifacts.score.is_some() && max_context != CONTEXT {
            return Err("Pro C4 paged score requires the 9472-token B32 asset profile".into());
        }
        let store = open_library(artifacts.store)?;
        Ok(Self {
            store: symbol!(store, c"ds_pro_c4_index_store_on_stream", Store),
            fused_k: artifacts.fused_k.map(|artifact| FusedK::load(artifact, C4IndexKind::Short)).transpose()?,
            score: artifacts
                .score
                .map(|score| ScoreRuntime::load(score, C4IndexKind::Short))
                .transpose()?
                .map(Rc::new),
            kind: C4IndexKind::Short,
            _store_lib: store,
        })
    }
}

#[derive(Default)]
pub(crate) struct C4IndexCounters {
    pub(crate) layers: u64,
    pub(crate) write_rows: u64,
    pub(crate) prefill_tiles: u64,
    pub(crate) decode_batches: u64,
}

pub(super) struct IndexCache {
    // Both plans bind the same resident pages; close both before freeing them.
    graph_scores: Vec<GraphScore>,
    /// Item B4: one score plan per 32-row tile of a varlen block, bound to the
    /// resident step metadata and the device TopK buffer (first device score).
    device_tiles: Vec<ScorePlan>,
    /// The (metadata, TopK) addresses `device_tiles` are bound to.
    device_bases: Option<(usize, usize)>,
    score: Option<ScoreWorkspace>,
    bytes: DeviceBuf,
    write_values: DeviceBuf,
    write_slots: DeviceBuf,
    write_status: DeviceBuf,
    write_host: DeviceBuf,
    fused_k: Option<FusedKWorkspace>,
    counters: C4IndexCounters,
    /// Pages of the short region (`PagedKv::layout(C4).pages`): everything above binds them.
    pages: usize,
    /// Pages of the device arena (the short region plus the long one); `pages` without one.
    arena_pages: usize,
    /// A view of the short region's `pages` when the arena is longer, so the short pieces see
    /// exactly the extent they see today.
    short_region: Option<DeviceBuf>,
    /// The long instance, bound while the owner has a long-geometry request resident.
    long: Option<LongIndex>,
}

/// The long instance of one C4 layer's index: score plans with 4096-page tables bound to the
/// whole arena, and the long K writer's staging. It shares the arena with the short instance.
struct LongIndex {
    geometry: C4IndexGeometry,
    score: ScoreWorkspace,
    fused_k: FusedKWorkspace,
    device_tiles: Vec<ScorePlan>,
    device_bases: Option<(usize, usize)>,
}

impl IndexCache {
    /// Host tier: the indexer pages as a host-tier view, `(base, page
    /// stride, pages)`, one `PAGE_BYTES` page per Full page, over the whole
    /// arena (short region first) as the attention pools' views.
    pub(super) fn host_tier_buffer(&self) -> (u64, u64, u64) {
        (self.bytes.ptr() as u64, PAGE_BYTES as u64, self.arena_pages as u64)
    }

    #[allow(dead_code)] // The workers allocate with the page book's arena (allocate_with_arena).
    pub(super) fn allocate(
        runtime: &IndexRuntime,
        owner: &ProOperatorOwner,
        pages: usize,
    ) -> Result<Self> {
        Self::allocate_with_arena(runtime, owner, pages, pages)
    }

    /// [`Self::allocate`] with a device arena of `arena_pages` (`PagedKv::arena_layout(C4)`):
    /// the short region's `pages` (`PagedKv::layout(C4)`) first, the long region after them.
    /// The short instance binds and checks only the short region, exactly as today.
    pub(super) fn allocate_with_arena(
        runtime: &IndexRuntime,
        owner: &ProOperatorOwner,
        pages: usize,
        arena_pages: usize,
    ) -> Result<Self> {
        if !(1..=2048).contains(&pages) || runtime.kind != C4IndexKind::Short {
            return Err("Pro C4 index writer page extent differs".into());
        }
        if arena_pages < pages || (arena_pages > pages && C4IndexGeometry::long(arena_pages).is_err()) {
            return Err("Pro C4 index arena is shorter than its short region or too long".into());
        }
        let mut bytes = allocate_staging(owner, arena_pages * PAGE_BYTES)?;
        let n = bytes.bytes();
        let clear = ig_kernels::zero_async(&mut bytes, n);
        let drain = ig_kernels::sync_per_thread();
        clear?;
        drain?;
        let short_region =
            (arena_pages > pages).then(|| DeviceBuf::from_dev_ptr(bytes.ptr().cast_mut(), pages * PAGE_BYTES));
        let score = runtime
            .score
            .as_ref()
            .map(|runtime| {
                let region = short_region.as_ref().unwrap_or(&bytes);
                ScoreWorkspace::allocate(Rc::clone(runtime), owner, region, pages, C4IndexGeometry::SHORT)
            })
            .transpose()?;
        Ok(Self {
            graph_scores: Vec::new(),
            device_tiles: Vec::new(),
            device_bases: None,
            score,
            bytes,
            write_values: allocate_staging(owner, STAGING_ROWS * 128 * 2)?,
            write_slots: allocate_staging(owner, STAGING_ROWS * 4)?,
            write_status: allocate_staging(owner, STAGING_ROWS * 4)?,
            write_host: DeviceBuf::alloc_pinned(STAGING_ROWS * 8)?,
            fused_k: runtime
                .fused_k
                .as_ref()
                .map(|_| FusedKWorkspace::allocate(owner))
                .transpose()?,
            counters: C4IndexCounters::default(),
            pages,
            arena_pages,
            short_region,
            long: None,
        })
    }

    /// The short region: the whole buffer unless the arena has a long region.
    fn short_arena(&self) -> &DeviceBuf {
        self.short_region.as_ref().unwrap_or(&self.bytes)
    }

    /// Pages of the device arena (the short region plus the long one).
    #[allow(dead_code)] // Called by the long eager and graph paths.
    pub(super) fn arena_pages(&self) -> usize {
        self.arena_pages
    }

    pub(super) fn full_prefill_arena(&mut self, pages: usize) -> Result<&mut DeviceBuf> {
        if self.pages != pages {
            return Err("Full C4 index arena page count differs".into());
        }
        Ok(self.short_region.as_mut().unwrap_or(&mut self.bytes))
    }

    /// The whole arena (short and long regions) for writers of long requests' C4 index pages
    /// (the B32 compressor of a long graph); `pages` is `PagedKv::arena_layout(C4).pages`.
    #[allow(dead_code)] // Called by the long eager and graph paths.
    pub(super) fn whole_arena(&mut self, pages: usize) -> Result<&mut DeviceBuf> {
        if self.arena_pages != pages {
            return Err("Pro C4 index arena page count differs".into());
        }
        Ok(&mut self.bytes)
    }

    /// Bind the long instance for an owner with a long-geometry request resident: score plans
    /// with 4096-page tables over the whole arena (`geometry.arena`, which must be this
    /// cache's arena: `PagedKv::arena_layout(C4).pages`) and the long K writer's staging.
    /// `runtime` is [`IndexRuntime::load_long`]'s. The large score scratch (the 32 MiB logits)
    /// is shared by every layer on this thread; the per-layer part is about 1.2 MB of device
    /// memory and 2.6 MB pinned. A second bind with the same geometry keeps the bound one.
    pub(in crate::real) fn bind_long(
        &mut self,
        runtime: &IndexRuntime,
        owner: &ProOperatorOwner,
        geometry: C4IndexGeometry,
    ) -> Result<()> {
        if runtime.kind != C4IndexKind::Long
            || geometry.kind != C4IndexKind::Long
            || geometry.arena != self.arena_pages
            || C4IndexGeometry::long(geometry.arena)? != geometry
        {
            return Err("Pro long C4 index needs the long runtime and this cache's whole arena".into());
        }
        if self.long.as_ref().is_some_and(|long| long.geometry == geometry) {
            return Ok(());
        }
        let score = runtime.score.as_ref().ok_or("Pro long C4 score runtime is absent")?;
        self.long = None;
        self.long = Some(LongIndex {
            geometry,
            score: ScoreWorkspace::allocate(Rc::clone(score), owner, &self.bytes, geometry.arena, geometry)?,
            fused_k: FusedKWorkspace::allocate(owner)?,
            device_tiles: Vec::new(),
            device_bases: None,
        });
        Ok(())
    }

    /// Drop the long instance (the owner has no long request resident any more). The caller
    /// has drained every stream that used it.
    #[allow(dead_code)] // Called by the long eager and graph paths.
    pub(in crate::real) fn release_long(&mut self) {
        self.long = None;
    }

    #[allow(dead_code)] // Called by the long eager and graph paths.
    pub(in crate::real) fn long_geometry(&self) -> Option<C4IndexGeometry> {
        self.long.as_ref().map(|long| long.geometry)
    }

    pub(super) fn select_full_prefill(
        &self,
        nonpaged: &crate::ProC4Nonpaged8192,
        pages: &[u32],
        inputs: &crate::ProC4Nonpaged8192QueryOutput,
    ) -> Result<crate::ProC4Nonpaged8192Selection> {
        nonpaged.select_dual(
            self.short_arena(),
            self.pages,
            pages,
            inputs.query_e4m3fn(),
            inputs.weights_f32(),
        )
    }

    pub(super) fn select_full_prefill_staged(
        &self,
        nonpaged: &crate::ProC4Nonpaged8192,
        metadata: &crate::real::pro_c4_nonpaged_8192::ProC4Nonpaged8192Metadata,
        inputs: &crate::ProC4Nonpaged8192QueryOutput,
    ) -> Result<crate::ProC4Nonpaged8192Selection> {
        nonpaged.select_dual_staged(
            self.short_arena(),
            self.pages,
            metadata,
            inputs.query_e4m3fn(),
            inputs.weights_f32(),
        )
    }

    pub(super) fn collect(&self, counters: &mut C4IndexCounters) {
        counters.layers += 1;
        counters.write_rows += self.counters.write_rows;
        counters.prefill_tiles += self.counters.prefill_tiles;
        counters.decode_batches += self.counters.decode_batches;
    }

    pub(super) fn has_fused_k(&self) -> bool {
        self.fused_k.is_some()
    }

    pub(super) fn has_score(&self) -> bool {
        self.score.is_some()
    }

    pub(super) fn write(
        &mut self,
        runtime: &IndexRuntime,
        owner: &ProOperatorOwner,
        page_book: &PagedKv,
        step: StepId,
        spans: &[SequenceSpan],
        prepared: &[ProPackedAttentionPrepared<'_, '_>],
        rope: &DeviceBuf,
    ) -> Result<()> {
        if self.graph_scores.iter().any(|graph| graph.active) {
            return Err("Pro C4 eager index writer cannot run while graph score is bound".into());
        }
        if let Some(workspace) = &mut self.fused_k {
            let kernel = runtime
                .fused_k
                .as_ref()
                .ok_or("Pro fused C4 K runtime is absent")?;
            let rows = workspace.write(
                kernel,
                owner,
                page_book,
                step,
                spans,
                prepared,
                rope,
                &mut self.bytes,
                self.pages,
                &C4IndexGeometry::SHORT,
            )?;
            self.counters.write_rows += rows as u64;
            return Ok(());
        }
        let mut slots = Vec::with_capacity(STAGING_ROWS);
        let mut sources = Vec::with_capacity(spans.len());
        if page_book.layout(CachePool::C4).pages as usize != self.pages
            || spans.len() != prepared.len()
        {
            return Err("Pro C4 index writer page book or span count differs".into());
        }
        for (span, prep) in spans.iter().zip(prepared) {
            let map = page_book.span_pages(step, span.request, span.slot)?;
            let writes = map.writes(CachePool::C4);
            match (writes.is_empty(), prep.c4_index_write()) {
                (true, None) => (),
                (false, Some((first, value)))
                    if first == writes.start && value.rows == writes.len() && value.cols == 128 =>
                {
                    device_span(owner, value.buffer(), writes.len() * 256)?;
                    sources.push((slots.len() * 256, value.buffer()));
                    for row in writes {
                        slots.push(map.row_id(CachePool::C4, row)?);
                    }
                }
                _ => return Err("Pro C4 index producer differs from the reserved writes".into()),
            }
        }
        if slots.is_empty() {
            return Ok(());
        }
        if slots.len() > STAGING_ROWS
            || slots
                .iter()
                .enumerate()
                .any(|(row, id)| slots[..row].contains(id))
        {
            return Err("Pro C4 index writer exceeds the step capacity or overlaps slots".into());
        }
        let slots_bytes = ig_kernels::as_bytes(&slots);
        let queued = (|| -> Result<()> {
            ig_kernels::h2d_async(&mut self.write_slots, 0, slots_bytes, &self.write_host, 0)?;
            for (offset, data) in sources {
                ig_kernels::copy_d2d_async(&mut self.write_values, offset, data, 0, data.bytes())?;
            }
            for (group, rows) in slots.chunks(BATCH).enumerate() {
                let first = group * BATCH;
                check(
                    unsafe {
                        (runtime.store)(
                            self.bytes.ptr_mut(),
                            self.write_values.ptr_at(first * 256),
                            self.write_slots.ptr_at(first * 4).cast(),
                            self.write_status.ptr_at(first * 4).cast_mut().cast(),
                            rows.len() as u32,
                            self.pages as u32,
                            PER_THREAD_STREAM,
                        )
                    },
                    "store",
                )?;
            }
            ig_kernels::d2h_async(
                &self.write_host,
                STAGING_ROWS * 4,
                &self.write_status,
                0,
                slots_bytes.len(),
            )?;
            Ok(())
        })();
        drain_index();
        queued?;
        let tail = self
            .write_host
            .host_bytes(STAGING_ROWS * 4 + slots_bytes.len())
            .ok_or("Pro C4 index writer status is absent")?;
        if let Some(row) = tail[STAGING_ROWS * 4..]
            .chunks_exact(4)
            .position(|value| value != [0; 4])
        {
            return Err(format!("Pro C4 index writer rejected row {row}").into());
        }
        self.counters.write_rows += slots.len() as u64;
        Ok(())
    }

    /// [`Self::write`] through the long instance ([`Self::bind_long`]): the long fused K writer
    /// over the whole arena, reading the long rotary table (`LONG_MAX_CONTEXT` rows) as `rope`.
    /// `runtime` is [`IndexRuntime::load_long`]'s.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) fn write_long(
        &mut self,
        runtime: &IndexRuntime,
        owner: &ProOperatorOwner,
        page_book: &PagedKv,
        step: StepId,
        spans: &[SequenceSpan],
        prepared: &[ProPackedAttentionPrepared<'_, '_>],
        rope: &DeviceBuf,
    ) -> Result<()> {
        if self.graph_scores.iter().any(|graph| graph.active) {
            return Err("Pro C4 eager index writer cannot run while graph score is bound".into());
        }
        let long = self.long.as_mut().ok_or("Pro long C4 index is unbound")?;
        let kernel = runtime
            .fused_k
            .as_ref()
            .filter(|_| runtime.kind == C4IndexKind::Long)
            .ok_or("Pro long fused C4 K runtime is absent")?;
        let geometry = long.geometry;
        let rows = long.fused_k.write(
            kernel, owner, page_book, step, spans, prepared, rope, &mut self.bytes, geometry.arena, &geometry,
        )?;
        self.counters.write_rows += rows as u64;
        Ok(())
    }

    pub(super) fn score(
        &mut self,
        owner: &ProOperatorOwner,
        page_book: &PagedKv,
        step: StepId,
        spans: &[SequenceSpan],
        prepared: &[ProPackedAttentionPrepared<'_, '_>],
        rope: &DeviceBuf,
        raw: bool,
    ) -> Result<Option<Vec<Vec<i32>>>> {
        if self.graph_scores.iter().any(|graph| graph.active) {
            return Err("Pro C4 eager score cannot run while graph score is bound".into());
        }
        let workspace = self.score.as_mut().ok_or("Pro C4 score plan is absent")?;
        score_spans(workspace, &mut self.counters, owner, page_book, step, spans, prepared, rope, raw)
    }

    /// [`Self::score`] through the long instance ([`Self::bind_long`]): 4096-page tables over
    /// the whole arena, `rope` the long rotary table. Decode (`raw = false`) takes 1..=32
    /// one-position spans (no B32 padding needed); its physical TopK is
    /// [`Self::physical_metadata_long`].
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) fn score_long(
        &mut self,
        owner: &ProOperatorOwner,
        page_book: &PagedKv,
        step: StepId,
        spans: &[SequenceSpan],
        prepared: &[ProPackedAttentionPrepared<'_, '_>],
        rope: &DeviceBuf,
        raw: bool,
    ) -> Result<Option<Vec<Vec<i32>>>> {
        if self.graph_scores.iter().any(|graph| graph.active) {
            return Err("Pro C4 eager score cannot run while graph score is bound".into());
        }
        let long = self.long.as_mut().ok_or("Pro long C4 index is unbound")?;
        device_span(owner, rope, long.geometry.rotary_bytes())?;
        score_spans(&mut long.score, &mut self.counters, owner, page_book, step, spans, prepared, rope, raw)
    }

    /// Item B4: the varlen block's paged score and TopK on the device. Every token row
    /// (padding rows too, with live 0) of `rows` is scored in 32-row tiles; TopK writes the
    /// raw request-local ids by token row into the device buffer `ids_base`, read by the
    /// combine on this stream. `meta_base` is the resident [`device_score_meta`] copy.
    /// Nothing comes back to the host and nothing drains.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn score_device(
        &mut self,
        owner: &ProOperatorOwner,
        spans: &[SequenceSpan],
        prepared: &[ProPackedAttentionPrepared<'_, '_>],
        rope: &DeviceBuf,
        rows: usize,
        meta_base: *const c_void,
        ids_base: *const c_void,
    ) -> Result<()> {
        if self.graph_scores.iter().any(|graph| graph.active) {
            return Err("Pro C4 eager score cannot run while graph score is bound".into());
        }
        let workspace = self.score.as_mut().ok_or("Pro C4 score plan is absent")?;
        let arena = self.short_region.as_ref().unwrap_or(&self.bytes);
        let tiles = DeviceTiles { plans: &mut self.device_tiles, bases: &mut self.device_bases, arena, pages: self.pages };
        score_device_tiles(tiles, workspace, &mut self.counters, owner, spans, prepared, rope, rows, meta_base, ids_base)
    }

    /// [`Self::score_device`] through the long instance ([`Self::bind_long`]). `meta_base` is
    /// the resident copy of [`device_score_meta_for`] with the long geometry (its tables 4096
    /// pages wide: [`device_meta_bytes_for`]); `rope` is the long rotary table. With `nonpaged`
    /// (`IG_PRO_LONG_NONPAGED_INDEXER`, on unless `0`) the block scores through the long nonpaged indexer
    /// ([`score_device_nonpaged`]) instead of the 32-row paged tiles, into the same raw ids.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) fn score_device_long(
        &mut self,
        owner: &ProOperatorOwner,
        spans: &[SequenceSpan],
        prepared: &[ProPackedAttentionPrepared<'_, '_>],
        rope: &DeviceBuf,
        rows: usize,
        meta_base: *const c_void,
        ids_base: *const c_void,
        nonpaged: Option<&ProC4NonpagedLong>,
    ) -> Result<()> {
        if self.graph_scores.iter().any(|graph| graph.active) {
            return Err("Pro C4 eager score cannot run while graph score is bound".into());
        }
        let long = self.long.as_mut().ok_or("Pro long C4 index is unbound")?;
        device_span(owner, rope, long.geometry.rotary_bytes())?;
        let pages = long.geometry.arena;
        if let Some(nonpaged) = nonpaged {
            let target = NonpagedTarget { nonpaged, arena: &self.bytes, pages, geometry: long.geometry };
            let runtime = Rc::clone(&long.score.plan.runtime);
            return score_device_nonpaged(target, &runtime, &mut self.counters, owner, spans, prepared, rope, rows, meta_base, ids_base);
        }
        let tiles = DeviceTiles { plans: &mut long.device_tiles, bases: &mut long.device_bases, arena: &self.bytes, pages };
        score_device_tiles(tiles, &mut long.score, &mut self.counters, owner, spans, prepared, rope, rows, meta_base, ids_base)
    }

    /// The long instance's physical TopK ids and lengths of its last decode score.
    pub(in crate::real) fn physical_metadata_long(&self) -> Result<(&DeviceBuf, &DeviceBuf)> {
        let long = self.long.as_ref().ok_or("Pro long C4 index is unbound")?;
        Ok((&long.score.plan.ids, &long.score.plan.lengths))
    }

    /// # Safety
    /// Both operands and the cache must stay at these addresses until graph
    /// teardown. The caller serializes writes to this cache and workspace.
    pub(super) unsafe fn bind_graph(
        &mut self,
        owner: &ProOperatorOwner,
        query: &DeviceBuf,
        weights: &DeviceBuf,
        rope: &DeviceBuf,
        replay: &SideStream,
        query_stream: &SideStream,
        score: &SideStream,
        tag: u8,
        outputs: Option<(&DeviceBuf, &DeviceBuf)>,
        inputs: Option<GraphInputs<'_>>,
    ) -> Result<()> {
        let geometry = C4IndexGeometry::SHORT;
        unsafe {
            self.bind_graph_in(owner, query, weights, rope, replay, query_stream, score, tag, outputs, inputs, geometry)
        }
    }

    /// [`Self::bind_graph`] through the long instance ([`Self::bind_long`] first): a graph
    /// score with 4096-page tables over the whole arena, `rope` the long rotary table, staged
    /// with [`Self::stage_graph_long`] (or reading in-graph `inputs` whose table is
    /// `[rows, 4096]`). Everything it replays is device work on fixed buffers: the query, the
    /// DeepGEMM schedule, SGLang's TopK plan (a device kernel, launched only for more than 33
    /// rows, as SGLang's own graph decode records it), the paged MQA logits and the topk_v2
    /// cluster TopK. Its logits, query, weights, schedule and plan buffers are one scratch per
    /// tag shared by every layer and bucket on this thread (32 MiB of logits each): layer
    /// i + 1's score must follow layer i's TopK, as it does when its query depends on layer i's
    /// output. Ids, lengths, live counts and tables stay per score.
    ///
    /// # Safety
    /// As [`Self::bind_graph`].
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // Called by the long eager and graph paths.
    pub(in crate::real) unsafe fn bind_graph_long(
        &mut self,
        owner: &ProOperatorOwner,
        query: &DeviceBuf,
        weights: &DeviceBuf,
        rope: &DeviceBuf,
        replay: &SideStream,
        query_stream: &SideStream,
        score: &SideStream,
        tag: u8,
        outputs: Option<(&DeviceBuf, &DeviceBuf)>,
        inputs: Option<GraphInputs<'_>>,
    ) -> Result<()> {
        let geometry = self.long.as_ref().ok_or("Pro long C4 index is unbound")?.geometry;
        unsafe {
            self.bind_graph_in(owner, query, weights, rope, replay, query_stream, score, tag, outputs, inputs, geometry)
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn bind_graph_in(
        &mut self,
        owner: &ProOperatorOwner,
        query: &DeviceBuf,
        weights: &DeviceBuf,
        rope: &DeviceBuf,
        replay: &SideStream,
        query_stream: &SideStream,
        score: &SideStream,
        tag: u8,
        outputs: Option<(&DeviceBuf, &DeviceBuf)>,
        inputs: Option<GraphInputs<'_>>,
        geometry: C4IndexGeometry,
    ) -> Result<()> {
        let eager = match geometry.kind {
            C4IndexKind::Short => self.score.as_ref().ok_or("Pro C4 score plan is absent")?,
            C4IndexKind::Long => &self.long.as_ref().ok_or("Pro long C4 index is unbound")?.score,
        };
        let rows = query.bytes() / (QUERY * 2);
        // R2 D-3: an MTP verify graph binds one score per attention subpass
        // (tag 0 = bonus rows, 1 = draft rows) on the same replay stream.
        if !crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows)
            || self.graph_scores.iter().any(|graph| {
                (graph.active && graph.replay != replay.raw()) || (graph.replay == replay.raw() && graph.tag == tag)
            })
            || replay.capture_status() != 0
            || query_stream.capture_status() != 0
            || score.capture_status() != 0
            || ig_kernels::capture_status() != 0
            || replay.raw().addr() <= 2
            || query_stream.raw().addr() <= 2
            || score.raw().addr() <= 2
        {
            return Err(
                "Pro C4 graph score requires an idle exclusive workspace and explicit streams"
                    .into(),
            );
        }
        owner.check()?;
        device_span(owner, query, rows * QUERY * 2)?;
        device_span(owner, weights, rows * HEADS * 2)?;
        device_span(owner, rope, geometry.rotary_bytes())?;
        let (arena, pages, scratch) = match geometry.kind {
            C4IndexKind::Short => (self.short_region.as_ref().unwrap_or(&self.bytes), self.pages, None),
            C4IndexKind::Long => (&self.bytes, geometry.arena, Some(graph_scratch(owner, &geometry, tag)?)),
        };
        let plan = ScorePlan::allocate_rows(
            Rc::clone(&eager.plan.runtime),
            owner,
            arena,
            pages,
            rows,
            outputs,
            inputs,
            scratch.as_deref(),
            &geometry,
        )?;
        let positions = match inputs {
            Some(inputs) => {
                device_span(owner, inputs.positions, rows * 8)?;
                if inputs.positions.bytes() != rows * 8 {
                    return Err("Pro C4 graph score positions differ from their rows".into());
                }
                DeviceBuf::from_dev_ptr(inputs.positions.ptr().cast_mut(), rows * 8)
            }
            None => allocate_staging(owner, rows * 8)?,
        };
        let host = DeviceBuf::alloc_pinned(graph_host_bytes(&geometry, rows))?;
        self.graph_scores.push(GraphScore {
            geometry,
            tag,
            rows,
            plan,
            query: query.ptr(),
            weights: weights.ptr(),
            rope: rope.ptr(),
            replay: replay.raw(),
            query_stream: query_stream.raw(),
            score_stream: score.raw(),
            positions,
            host,
            active: true,
            step: None,
            external: inputs.is_some(),
            table_written: vec![geometry.table; rows],
        });
        Ok(())
    }

    /// R2 D-5 O-4: whether graph score `tag` on `replay` reads in-graph metadata.
    pub(super) fn graph_external(&self, replay: &SideStream, tag: u8) -> Result<bool> {
        self.graph_scores.iter().find(|graph| graph.replay == replay.raw() && graph.tag == tag)
            .map(|graph| graph.external).ok_or_else(|| "Pro C4 graph score is unbound".into())
    }

    /// R2 D-5 O-4b: the host-staged (positions, live, lengths, table) of the
    /// graph score `tag` bound on `replay`.
    pub(super) fn graph_metadata(&self, replay: &SideStream, tag: u8) -> Result<[&DeviceBuf; 4]> {
        let g = self.graph_scores.iter().find(|graph| graph.replay == replay.raw() && graph.tag == tag)
            .ok_or("Pro C4 graph score is unbound")?;
        Ok([&g.positions, &g.plan.live, &g.plan.lengths, &g.plan.table])
    }

    /// # Safety
    /// Call outside capture after the previous replay/staging has drained.
    /// Keep the pinned stage and resident cache alive through the new replay.
    pub(super) unsafe fn stage_graph(
        &mut self,
        metadata: &GraphMetadata,
        step: StepId,
        replay: &SideStream,
        tag: u8,
    ) -> Result<()> {
        unsafe { self.stage_graph_in(metadata.parts(), step, replay, tag, None) }
    }

    /// R2 D-3e: [`Self::stage_graph`] with the four copies queued on `copies`
    /// (submitted on `replay` before the replay).
    ///
    /// # Safety
    /// As [`Self::stage_graph`]; submit `copies` on `replay` before the replay.
    pub(super) unsafe fn stage_graph_batched(
        &mut self,
        metadata: &GraphMetadata,
        step: StepId,
        replay: &SideStream,
        tag: u8,
        copies: &mut ig_kernels::CopyBatch,
    ) -> Result<()> {
        unsafe { self.stage_graph_in(metadata.parts(), step, replay, tag, Some(copies)) }
    }

    /// [`Self::stage_graph`] for a long graph score ([`Self::bind_graph_long`]).
    ///
    /// # Safety
    /// As [`Self::stage_graph`].
    #[allow(dead_code)] // Called by the long eager and graph paths.
    pub(in crate::real) unsafe fn stage_graph_long(
        &mut self,
        metadata: &LongGraphMetadata,
        step: StepId,
        replay: &SideStream,
        tag: u8,
    ) -> Result<()> {
        unsafe { self.stage_graph_in(metadata.parts(), step, replay, tag, None) }
    }

    /// [`Self::stage_graph_batched`] for a long graph score.
    ///
    /// # Safety
    /// As [`Self::stage_graph_batched`].
    #[allow(dead_code)] // Called by the long eager and graph paths.
    pub(in crate::real) unsafe fn stage_graph_long_batched(
        &mut self,
        metadata: &LongGraphMetadata,
        step: StepId,
        replay: &SideStream,
        tag: u8,
        copies: &mut ig_kernels::CopyBatch,
    ) -> Result<()> {
        unsafe { self.stage_graph_in(metadata.parts(), step, replay, tag, Some(copies)) }
    }

    unsafe fn stage_graph_in(
        &mut self,
        metadata: GraphParts<'_>,
        step: StepId,
        replay: &SideStream,
        tag: u8,
        mut copies: Option<&mut ig_kernels::CopyBatch>,
    ) -> Result<()> {
        if self.graph_scores.iter().any(|graph| graph.active && graph.replay != replay.raw()) {
            return Err("Pro C4 graph score can stage only after parking the previous bucket".into());
        }
        let g = self.graph_scores.iter_mut().find(|graph| graph.replay == replay.raw() && graph.tag == tag)
            .ok_or("Pro C4 graph score is unbound")?;
        if replay.capture_status() != 0
            || g.step.is_some_and(|(last, ready)| {
                !ready || (step.epoch, step.ordinal) <= (last.epoch, last.ordinal)
            })
        {
            return Err("Pro C4 graph score metadata step or replay stream differs".into());
        }
        if metadata.width != g.geometry.table {
            return Err("Pro C4 graph score metadata geometry differs from the bound score".into());
        }
        g.active = true;
        g.step = Some((step, false));
        if g.external {
            g.step = Some((step, true));
            return Ok(());
        }
        for (dst, bytes, offset) in [
            (
                &mut g.positions,
                ig_kernels::as_bytes(&metadata.positions[..g.rows]),
                0,
            ),
            (
                &mut g.plan.live,
                ig_kernels::as_bytes(&metadata.live[..g.rows]),
                POSITION_BYTES,
            ),
            (
                &mut g.plan.lengths,
                ig_kernels::as_bytes(&metadata.lengths[..g.rows]),
                POSITION_BYTES + SCALARS,
            ),
        ] {
            unsafe { queue_h2d(&mut copies, dst, 0, bytes, &g.host, offset, replay)? };
        }
        let base = POSITION_BYTES + 2 * SCALARS;
        let width = metadata.width;
        if g.geometry.kind == C4IndexKind::Long {
            // A long row is 4,096 pages; a short request's row holds at most 37 of them. Copy
            // each row's live pages and the stale tail an earlier staging left, not the whole
            // table (32 rows x 16 KiB per C4 layer and verify lane).
            for (row, entries) in long_table_row_copies(&metadata.live[..g.rows], &mut g.table_written, width) {
                let start = row * width;
                let bytes = ig_kernels::as_bytes(&metadata.table[start..start + entries]);
                unsafe { queue_h2d(&mut copies, &mut g.plan.table, start * 4, bytes, &g.host, base + start * 4, replay)? };
            }
        } else {
            let bytes = ig_kernels::as_bytes(&metadata.table[..g.rows * width]);
            unsafe { queue_h2d(&mut copies, &mut g.plan.table, 0, bytes, &g.host, base, replay)? };
        }
        g.step = Some((step, true));
        Ok(())
    }

    /// # Safety
    /// The metadata and resident Q/weight producers must precede this leaf.
    /// Join this query stream into the index stream before paged scoring.
    pub(super) unsafe fn enqueue_graph_query(&mut self, stream: *mut c_void, tag: u8) -> Result<()> {
        let g = self.graph_scores.iter_mut().find(|graph| graph.active && graph.tag == tag)
            .ok_or("Pro C4 graph score is parked or unbound")?;
        if stream != g.query_stream || !g.step.is_some_and(|(_, ready)| ready) {
            return Err("Pro C4 graph query requires staged metadata and its bound stream".into());
        }
        let shape = QueryShape {
            rows: g.rows as u32,
            rotary_rows: g.geometry.context as u32,
            weight_stride_bf16: HEADS as u32,
            position_bytes: 8,
        };
        let query = QueryBuffers {
            query_bf16: g.query,
            weights_bf16: g.weights,
            rotary_f32: g.rope,
            positions: g.positions.ptr(),
            query_fp8: g.plan.query_fp8.ptr_mut(),
            weights_f32: g.plan.weights_f32.ptr_mut(),
        };
        unsafe { g.plan.enqueue_query(&shape, &query, stream) }
    }

    /// # Safety
    /// Join the query and order the index cache writes before scoring.
    /// FlashMLA must wait for these fixed TopK outputs before reading them.
    pub(super) unsafe fn enqueue_graph_topk(&self, stream: *mut c_void, tag: u8) -> Result<()> {
        let g = self.graph_scores.iter().find(|graph| graph.active && graph.tag == tag)
            .ok_or("Pro C4 graph score is parked or unbound")?;
        if stream != g.score_stream || !g.step.is_some_and(|(_, ready)| ready) {
            return Err("Pro C4 graph TopK requires staged metadata and its bound stream".into());
        }
        unsafe {
            g.plan
                .enqueue_paged_topk(g.plan.runtime.topk_physical, stream)
        }
    }

    /// # Safety
    /// The metadata, cache writes and Q/weight producers must precede both stages.
    pub(super) unsafe fn enqueue_graph(&mut self, stream: *mut c_void, tag: u8) -> Result<()> {
        let g = self.graph_scores.iter().find(|graph| graph.active && graph.tag == tag)
            .ok_or("Pro C4 graph score is parked or unbound")?;
        if stream != g.query_stream || stream != g.score_stream {
            return Err("Pro C4 serial score requires a common query and TopK stream".into());
        }
        unsafe {
            self.enqueue_graph_query(stream, tag)?;
            self.enqueue_graph_topk(stream, tag)
        }
    }

    /// # Safety
    /// The graph and its producers have drained and the scheduler has restored
    /// eager ownership. The next graph activation must stage a newer step.
    pub(super) unsafe fn park_graph(&mut self, step: StepId, replay: &SideStream, tag: u8) -> Result<()> {
        let graph = self.graph_scores.iter_mut().find(|graph| graph.active && graph.tag == tag)
            .ok_or("Pro C4 graph score is parked or unbound")?;
        if graph.step != Some((step, true))
            || graph.replay != replay.raw() || replay.capture_status() != 0
        {
            return Err("Pro C4 graph score cannot park before its drained commit".into());
        }
        graph.active = false;
        Ok(())
    }

    /// # Safety
    /// The bound streams are drained and every graph using this plan is destroyed.
    pub(super) unsafe fn release_graph(
        &mut self,
        replay: &SideStream,
        query: &SideStream,
        score: &SideStream,
        tag: u8,
    ) -> Result<()> {
        let index = self.graph_scores.iter().position(|graph| graph.replay == replay.raw() && graph.tag == tag)
            .ok_or("Pro C4 graph score is unbound")?;
        let g = &self.graph_scores[index];
        if g.query_stream != query.raw()
            || g.score_stream != score.raw()
            || replay.capture_status() != 0
            || query.capture_status() != 0
            || score.capture_status() != 0
        {
            return Err("Pro C4 graph score release requires its drained owner streams".into());
        }
        self.graph_scores.swap_remove(index);
        Ok(())
    }

    pub(super) fn graph_physical_metadata(&self, tag: u8) -> Result<(&DeviceBuf, &DeviceBuf)> {
        let graph = self.graph_scores.iter().find(|graph| graph.active && graph.tag == tag)
            .ok_or("Pro C4 graph score is parked or unbound")?;
        Ok((&graph.plan.ids, &graph.plan.lengths))
    }

    pub(super) fn physical_metadata(&self) -> Result<(&DeviceBuf, &DeviceBuf)> {
        let score = self
            .score
            .as_ref()
            .ok_or("Pro C4 physical TopK plan is absent")?;
        Ok((&score.plan.ids, &score.plan.lengths))
    }
}

/// The eager score of one step's spans through `workspace` (either instance): decode
/// (`raw = false`) leaves the physical TopK in the workspace's plan; a raw prefill score
/// returns each span's request-local TopK rows.
#[allow(clippy::too_many_arguments)]
fn score_spans(
    workspace: &mut ScoreWorkspace,
    counters: &mut C4IndexCounters,
    owner: &ProOperatorOwner,
    page_book: &PagedKv,
    step: StepId,
    spans: &[SequenceSpan],
    prepared: &[ProPackedAttentionPrepared<'_, '_>],
    rope: &DeviceBuf,
    raw: bool,
) -> Result<Option<Vec<Vec<i32>>>> {
    let geometry = workspace.geometry;
    let row_count = validate_score_spans_for(&geometry, spans, prepared.len(), raw)?;
    let mut sources = Vec::with_capacity(spans.len());
    let mut tables = Vec::with_capacity(spans.len());
    for (span, prep) in spans.iter().zip(prepared) {
        let (query, weights) = prep
            .c4_index_input()
            .ok_or("Pro C4 raw query producer is absent")?;
        // The projections cover every token row; only the
        // real positions (the first rows) are scored.
        let rows_in = span.tokens.len();
        device_span(owner, query.buffer(), rows_in * QUERY * 2)?;
        device_span(owner, weights.buffer(), rows_in * HEADS * 2)?;
        let mut table = vec![-1; geometry.table];
        let live = page_book
            .span_pages(step, span.request, span.slot)?
            .copy_c4_index_table(&mut table)?;
        if live as usize != span.positions.end / 4 {
            return Err("Pro C4 index page table differs from the prepared span".into());
        }
        sources.push((query.buffer(), weights.buffer(), span.positions.clone()));
        tables.push(table);
    }
    let mut rows = Vec::with_capacity(row_count);
    for ((query, weights, positions), table) in sources.into_iter().zip(&tables) {
        for (local, position) in positions.enumerate() {
            rows.push(ScoreRow { query, weights, local, position, table: table.as_slice() });
        }
    }
    if !raw {
        let queued = workspace.enqueue(&rows, rope, false, 0);
        drain_index();
        queued?;
        counters.decode_batches += 1;
        return Ok(None);
    }

    let mut selection = RawSelection::new(spans);
    for block in rows.chunks(STAGING_ROWS) {
        let queued = (|| -> Result<()> {
            for (index, tile) in block.chunks(BATCH).enumerate() {
                workspace.enqueue(tile, rope, true, index)?;
                ig_kernels::d2h_async(
                    &workspace.host_ids,
                    index * BATCH * TOPK * 4,
                    &workspace.plan.ids,
                    0,
                    tile.len() * TOPK * 4,
                )?;
            }
            Ok(())
        })();
        // Each group drains before reuse of pinned transfer intervals.
        drain_index();
        queued?;
        let data = workspace
            .host_ids
            .host_bytes(block.len() * TOPK * 4)
            .ok_or("Pro C4 raw TopK transfer is absent")?;
        selection.append(data)?;
    }
    let output = selection.finish()?;
    counters.prefill_tiles += row_count.div_ceil(BATCH) as u64;
    Ok(Some(output))
}

/// One instance's device score tiles (item B4) and the arena they bind.
struct DeviceTiles<'a> {
    plans: &'a mut Vec<ScorePlan>,
    /// The (metadata, TopK) addresses `plans` are bound to.
    bases: &'a mut Option<(usize, usize)>,
    arena: &'a DeviceBuf,
    pages: usize,
}

/// Item B4: the varlen block's paged score and TopK on the device through one instance's
/// tiles. Every token row (padding rows too, with live 0) of `rows` is scored in 32-row tiles;
/// TopK writes the raw request-local ids by token row into the device buffer `ids_base`, read
/// by the combine on this stream. `meta_base` is the resident [`device_score_meta_for`] copy of
/// the instance's geometry. Nothing comes back to the host and nothing drains.
#[allow(clippy::too_many_arguments)]
fn score_device_tiles(
    tiles: DeviceTiles<'_>,
    workspace: &mut ScoreWorkspace,
    counters: &mut C4IndexCounters,
    owner: &ProOperatorOwner,
    spans: &[SequenceSpan],
    prepared: &[ProPackedAttentionPrepared<'_, '_>],
    rope: &DeviceBuf,
    rows: usize,
    meta_base: *const c_void,
    ids_base: *const c_void,
) -> Result<()> {
    let geometry = workspace.geometry;
    let capacity = device_rows();
    if spans.len() != prepared.len() || rows > capacity || spans.last().is_none_or(|span| span.tokens.end > rows) {
        return Err("Pro C4 device score spans differ from the block".into());
    }
    if tiles.plans.is_empty() {
        let scratch = device_scratch(owner, &geometry)?;
        let at = |base: *const c_void, offset: usize, bytes: usize| {
            // SAFETY: in bounds of the resident metadata / TopK buffer (fixed addresses).
            DeviceBuf::from_dev_ptr(unsafe { base.cast::<u8>().add(offset) }.cast_mut().cast(), bytes)
        };
        let table_bytes = geometry.table_bytes(BATCH);
        for tile in 0..capacity / BATCH {
            let live = at(meta_base, device_meta_live(capacity) + tile * BATCH * 4, BATCH * 4);
            let table = at(meta_base, device_meta_table(capacity) + tile * table_bytes, table_bytes);
            let ids = at(ids_base, tile * BATCH * TOPK * 4, BATCH * TOPK * 4);
            let lengths = DeviceBuf::from_dev_ptr(scratch.lengths.ptr().cast_mut(), scratch.lengths.bytes());
            let plan = ScorePlan::allocate_rows(
                Rc::clone(&workspace.plan.runtime), owner, tiles.arena, tiles.pages, BATCH,
                Some((&ids, &lengths)), Some(GraphInputs { live: &live, table: &table, positions: &live }),
                Some(&scratch), &geometry,
            )?;
            tiles.plans.push(plan);
        }
        *tiles.bases = Some((meta_base as usize, ids_base as usize));
    }
    if *tiles.bases != Some((meta_base as usize, ids_base as usize)) || tiles.plans.len() != capacity / BATCH {
        return Err("Pro C4 device score metadata moved after its tiles were bound".into());
    }
    let sources = spans.iter().zip(prepared).map(|(span, prep)| {
        let (query, weights) = prep.c4_index_input().ok_or("Pro C4 raw query producer is absent")?;
        device_span(owner, query.buffer(), span.tokens.len() * QUERY * 2)?;
        device_span(owner, weights.buffer(), span.tokens.len() * HEADS * 2)?;
        Ok((span.tokens.clone(), query.buffer(), weights.buffer()))
    }).collect::<Result<Vec<_>>>()?;
    let count = rows.div_ceil(BATCH);
    for tile in 0..count {
        let first = tile * BATCH;
        let end = (first + BATCH).min(rows);
        if end - first < BATCH {
            let q_size = workspace.raw_query.bytes();
            let w_size = workspace.raw_weights.bytes();
            ig_kernels::zero_async(&mut workspace.raw_query, q_size)?;
            ig_kernels::zero_async(&mut workspace.raw_weights, w_size)?;
        }
        for (tokens, query, weights) in &sources {
            let (start, stop) = (tokens.start.max(first), tokens.end.min(end));
            if start >= stop {
                continue;
            }
            let local = start - tokens.start;
            ig_kernels::copy_d2d_async(&mut workspace.raw_query, (start - first) * QUERY * 2, query, local * QUERY * 2, (stop - start) * QUERY * 2)?;
            ig_kernels::copy_d2d_async(&mut workspace.raw_weights, (start - first) * HEADS * 2, weights, local * HEADS * 2, (stop - start) * HEADS * 2)?;
        }
        let plan = &mut tiles.plans[tile];
        let query = QueryBuffers {
            query_bf16: workspace.raw_query.ptr(),
            weights_bf16: workspace.raw_weights.ptr(),
            rotary_f32: rope.ptr(),
            // SAFETY: in bounds of the resident metadata.
            positions: unsafe { meta_base.cast::<u8>().add(DEVICE_META_POSITIONS + first * 4) }.cast(),
            query_fp8: plan.query_fp8.ptr_mut(),
            weights_f32: plan.weights_f32.ptr_mut(),
        };
        let shape = QueryShape { rows: BATCH as u32, rotary_rows: geometry.context as u32, weight_stride_bf16: HEADS as u32, position_bytes: 4 };
        unsafe {
            plan.enqueue_query(&shape, &query, PER_THREAD_STREAM)?;
            plan.enqueue_paged_topk(plan.runtime.topk_raw, PER_THREAD_STREAM)?;
        }
    }
    counters.prefill_tiles += count as u64;
    Ok(())
}

/// The long nonpaged indexer and the long instance's arena it gathers from.
struct NonpagedTarget<'a> {
    nonpaged: &'a ProC4NonpagedLong,
    arena: &'a DeviceBuf,
    pages: usize,
    geometry: C4IndexGeometry,
}

/// A long varlen block's score through the nonpaged indexer, one call per span: the long C4
/// query fills the call's fused queries and head weights (32-row launches, positions from the
/// resident metadata), then the bridge gathers the request's index K once, scores the span's
/// rows against it and writes their raw request-local TopK ids by token row into `ids_base`,
/// as [`score_device_tiles`] does. Every per-row input is a view of the resident
/// [`device_score_meta_for`] copy at `meta_base`: live counts (TopK lengths and DeepGEMM's key
/// ends) and, at the span's last real row, the request's page table. Nothing drains.
#[allow(clippy::too_many_arguments)]
fn score_device_nonpaged(
    target: NonpagedTarget<'_>,
    runtime: &ScoreRuntime,
    counters: &mut C4IndexCounters,
    owner: &ProOperatorOwner,
    spans: &[SequenceSpan],
    prepared: &[ProPackedAttentionPrepared<'_, '_>],
    rope: &DeviceBuf,
    rows: usize,
    meta_base: *const c_void,
    ids_base: *const c_void,
) -> Result<()> {
    let geometry = target.geometry;
    let capacity = device_rows();
    if spans.len() != prepared.len() || geometry.kind != C4IndexKind::Long || runtime.kind != C4IndexKind::Long {
        return Err("Pro long nonpaged C4 score spans or instance differ".into());
    }
    let calls = nonpaged_long::plan_calls(spans, rows, capacity)?;
    // SAFETY: every offset below stays in bounds of its buffer: the resident metadata (block
    // capacity rows, long tables), the `[capacity, TOPK]` raw TopK buffer, the span's query and
    // weights (checked below) and the call's query outputs.
    let at = |base: *const c_void, offset: usize| unsafe { base.cast::<u8>().add(offset) }.cast::<c_void>();
    let view = |base: *const c_void, offset: usize, bytes: usize| DeviceBuf::from_dev_ptr(at(base, offset).cast_mut(), bytes);
    for ((call, span), prep) in calls.iter().zip(spans).zip(prepared) {
        let (query, weights) = prep.c4_index_input().ok_or("Pro C4 raw query producer is absent")?;
        let count = call.rows.len();
        device_span(owner, query.buffer(), span.tokens.len() * QUERY * 2)?;
        device_span(owner, weights.buffer(), span.tokens.len() * HEADS * 2)?;
        let (query_fp8, weights_f32) = target.nonpaged.query_outputs(count)?;
        // One launch over the call's rows when the long library has it, else B32 pieces (the
        // kernel is row-parallel: either way every row's output is the same).
        let (fuse, step) = match runtime.query_call {
            Some(call_query) if nonpaged_long::query_one() && count <= LONG_QUERY_CALL_ROWS => (call_query, count),
            _ => (runtime.query, BATCH),
        };
        for first in (0..count).step_by(step) {
            let launch = (count - first).min(step);
            let buffers = QueryBuffers {
                query_bf16: at(query.buffer().ptr(), first * QUERY * 2),
                weights_bf16: at(weights.buffer().ptr(), first * HEADS * 2),
                rotary_f32: rope.ptr(),
                positions: at(meta_base, DEVICE_META_POSITIONS + (call.rows.start + first) * 4),
                query_fp8: at(query_fp8.ptr(), first * QUERY).cast_mut(),
                weights_f32: at(weights_f32.ptr(), first * HEADS * 4).cast_mut(),
            };
            let shape = QueryShape {
                rows: launch as u32,
                rotary_rows: geometry.context as u32,
                weight_stride_bf16: HEADS as u32,
                position_bytes: 4,
            };
            check(unsafe { fuse(&shape, &buffers, PER_THREAD_STREAM) }, "fuse long nonpaged query")?;
        }
        crate::real::pro_prefill_marks::mark("attn.score_query");
        let table_bytes = geometry.table_bytes(1);
        target.nonpaged.run(call, nonpaged_long::CallBuffers {
            cache: target.arena,
            arena_pages: target.pages,
            table: view(meta_base, device_meta_table(capacity) + call.table_row * table_bytes, table_bytes),
            live: view(meta_base, device_meta_live(capacity) + call.rows.start * 4, count * 4),
            ids: view(ids_base, call.rows.start * TOPK * 4, count * TOPK * 4),
        })?;
        // Each call's query and its gather / logits / TopK go to their own marks.
        crate::real::pro_prefill_marks::mark("attn.score");
    }
    counters.prefill_tiles += calls.len() as u64;
    Ok(())
}

/// R2 D-5 O-4: a verify score's metadata inputs computed in-graph (views of
/// the verify graph's shared core outputs): positions (`[rows]` i64), live
/// rows and the page table (`[rows]`, `[rows, TABLE]` i32).
#[derive(Clone, Copy)]
pub(in crate::real) struct GraphInputs<'a> {
    pub positions: &'a DeviceBuf,
    pub live: &'a DeviceBuf,
    pub table: &'a DeviceBuf,
}

/// One graph score step's host-staged inputs as slices: `[rows]` positions, live counts and
/// TopK lengths, then `[rows, width]` page tables.
struct GraphParts<'a> {
    positions: &'a [i64],
    live: &'a [i32],
    lengths: &'a [i32],
    table: &'a [i32],
    width: usize,
}

#[allow(dead_code)] // Called by the long graph paths.
/// A long graph score step's host-staged inputs ([`IndexCache::stage_graph_long`]): the
/// positions, live counts, TopK lengths and 4096-page tables of up to 32 decode rows.
pub(in crate::real) struct LongGraphMetadata {
    positions: [i64; BATCH],
    live: [i32; BATCH],
    lengths: [i32; BATCH],
    table: Vec<i32>,
}

#[allow(dead_code)] // Called by the long graph paths.
impl LongGraphMetadata {
    pub(in crate::real) fn empty() -> Self {
        Self { positions: [0; BATCH], live: [0; BATCH], lengths: [1; BATCH], table: vec![-1; BATCH * LONG_TABLE_PAGES] }
    }

    /// [`GraphMetadata::gather`] for the long instance: one dispatched decode of up to 32
    /// rows of `owner`, positions up to the long context, page ids anywhere in the arena.
    pub(in crate::real) fn gather(
        pages: &PagedKv,
        step: StepId,
        owner: usize,
        geometry: &C4IndexGeometry,
    ) -> Result<Self> {
        let config = pages.config();
        let layout = pages.layout(CachePool::C4);
        let rows = pages.dispatched_rows(step)?;
        let padded = pages.b32_padding_swa_page().is_some();
        let phase = (rows.len() != 0).then_some(Phase::Decode);
        if geometry.kind != C4IndexKind::Long
            || config.owner != owner
            || config.slots != BATCH
            || long_arena_pages(pages)? != geometry.arena
            || layout.page_tokens as usize != PAGE
            || rows.len() > BATCH
            || (!padded && rows.len() != BATCH)
            || pages.dispatched_phase(step)? != phase
        {
            return Err("Pro long C4 score metadata requires one exact dispatched decode of the long arena".into());
        }
        let mut metadata = Self::empty();
        let mut used = vec![false; geometry.arena];
        for (row, (span, map)) in rows.enumerate() {
            if span.slot.owner != owner
                || (!padded && span.slot.index != row)
                || span.tokens != (row..row + 1)
                || span.positions.len() != 1
                || span.positions.end > geometry.context
            {
                return Err("Pro long C4 score metadata lost exact slot order or position bounds".into());
            }
            let table = &mut metadata.table[row * LONG_TABLE_PAGES..(row + 1) * LONG_TABLE_PAGES];
            let live = map.copy_c4_index_table(table)?;
            if live != (span.positions.end / 4) as i32 {
                return Err("Pro long C4 score page history differs from the dispatched position".into());
            }
            validate_table_pages(table, live as usize, &mut used)?;
            metadata.positions[row] = span.positions.start as i64;
            metadata.live[row] = live;
            metadata.lengths[row] = live.clamp(1, TOPK as i32);
        }
        Ok(metadata)
    }

    fn parts(&self) -> GraphParts<'_> {
        GraphParts {
            positions: &self.positions,
            live: &self.live,
            lengths: &self.lengths,
            table: &self.table,
            width: LONG_TABLE_PAGES,
        }
    }
}

pub(super) struct GraphMetadata {
    positions: [i64; BATCH],
    live: [i32; BATCH],
    lengths: [i32; BATCH],
    table: [[i32; TABLE]; BATCH],
}

impl GraphMetadata {
    fn parts(&self) -> GraphParts<'_> {
        GraphParts {
            positions: &self.positions,
            live: &self.live,
            lengths: &self.lengths,
            table: self.table.as_flattened(),
            width: TABLE,
        }
    }

    pub(super) fn empty() -> Self {
        Self {
            positions: [0; BATCH],
            live: [0; BATCH],
            lengths: [1; BATCH],
            table: [[-1; TABLE]; BATCH],
        }
    }

    pub(super) fn gather(pages: &PagedKv, step: StepId, owner: usize) -> Result<Self> {
        let config = pages.config();
        let layout = pages.layout(CachePool::C4);
        let rows = pages.dispatched_rows(step)?;
        let padded = pages.b32_padding_swa_page().is_some();
        let phase = (rows.len() != 0).then_some(Phase::Decode);
        if config.owner != owner
            || config.slots != BATCH
            || config.max_context != CONTEXT
            || layout.pages as usize != ARENA
            || layout.page_tokens as usize != PAGE
            || rows.len() > BATCH
            || (!padded && rows.len() != BATCH)
            || pages.dispatched_phase(step)? != phase
        {
            return Err("Pro C4 score metadata requires one exact dispatched B32 decode".into());
        }
        let mut metadata = Self::empty();
        let mut used = [false; ARENA];
        for (row, (span, pages)) in rows.enumerate() {
            if span.slot.owner != owner
                || (!padded && span.slot.index != row)
                || span.tokens != (row..row + 1)
                || span.positions.len() != 1
                || span.positions.end > CONTEXT
            {
                return Err(
                    "Pro C4 score metadata lost exact slot order or position bounds".into(),
                );
            }
            let live = pages.copy_c4_index_table(&mut metadata.table[row])?;
            let end = span.positions.end;
            if live != (end / 4) as i32 {
                return Err(
                    "Pro C4 score page history differs from the dispatched position".into(),
                );
            }
            validate_graph_pages(&metadata.table[row], live as usize, &mut used)?;
            metadata.positions[row] = span.positions.start as i64;
            metadata.live[row] = live;
            metadata.lengths[row] = live.clamp(1, TOPK as i32);
        }
        Ok(metadata)
    }
}

fn validate_graph_pages(table: &[i32; TABLE], live: usize, used: &mut [bool; ARENA]) -> Result<()> {
    validate_table_pages(table, live, used)
}

/// One row's page table of either instance: `live` C4 entries backed by distinct pages of
/// the arena (`used`), -1 after them.
fn validate_table_pages(table: &[i32], live: usize, used: &mut [bool]) -> Result<()> {
    let present = live.div_ceil(PAGE);
    if present > table.len() || table[present..].iter().any(|&page| page != -1) {
        return Err("Pro C4 score page table padding differs".into());
    }
    for &page in &table[..present] {
        let seen = used
            .get_mut(page as usize)
            .ok_or("Pro C4 score needs a physical page for every live row")?;
        if *seen {
            return Err("Pro C4 score physical pages overlap slots or logical pages".into());
        }
        *seen = true;
    }
    Ok(())
}

#[cfg(test)]
fn validate_score_spans(spans: &[SequenceSpan], prepared: usize, raw: bool) -> Result<usize> {
    validate_score_spans_for(&C4IndexGeometry::SHORT, spans, prepared, raw)
}

/// [`validate_score_spans`] for an instance: positions up to its context; a long decode
/// takes 1..=32 one-position rows (the short one exactly the 32 rows of a B32 step).
fn validate_score_spans_for(
    geometry: &C4IndexGeometry,
    spans: &[SequenceSpan],
    prepared: usize,
    raw: bool,
) -> Result<usize> {
    validate_score_spans_in(spans, prepared, raw, max_prefill_rows(), geometry)
}

/// [`validate_score_spans`] for a step capacity of `max_rows` token rows.
#[cfg(test)]
fn validate_score_spans_within(spans: &[SequenceSpan], prepared: usize, raw: bool, max_rows: usize) -> Result<usize> {
    validate_score_spans_in(spans, prepared, raw, max_rows, &C4IndexGeometry::SHORT)
}

fn validate_score_spans_in(
    spans: &[SequenceSpan],
    prepared: usize,
    raw: bool,
    max_rows: usize,
    geometry: &C4IndexGeometry,
) -> Result<usize> {
    if spans.len() != prepared || spans.is_empty() || spans.len() > BATCH {
        return Err("Pro C4 score needs every prepared request span".into());
    }
    let mut rows = 0;
    for span in spans {
        if span.tokens.start != rows
            || span.tokens.is_empty()
            || span.positions.is_empty()
            || span.tokens.len() < span.positions.len()
            // A padded prefill span is a tail's last chunk (it samples) or a long tail's
            // first padded wide chunk (pro_schedule::padded_wide_real_rows), which does not.
            || (span.tokens.len() != span.positions.len() && !(raw && (span.sample
                || (span.tokens.len() == crate::pro_schedule::WIDE_PACKED_BF16_PREFILL_ROWS
                    && span.positions.len() == crate::pro_schedule::padded_wide_real_rows(span.positions.start)))))
            || span.positions.end > geometry.context
            || (!raw && span.positions.len() != 1)
        {
            return Err("Pro C4 score request span differs".into());
        }
        rows = span.tokens.end;
    }
    let decode_rows = match geometry.kind {
        C4IndexKind::Short => rows == BATCH,
        C4IndexKind::Long => rows <= BATCH,
    };
    if rows > max_rows || (!raw && !decode_rows) {
        return Err("Pro C4 score step does not fit the resident B32 tiles".into());
    }
    Ok(rows)
}

/// One rank-local prefill step of a C4 layer against the index
/// writer's own step capacity (fused K: `validate_fused_writes`; eager: STAGING_ROWS)
/// and, on the paged score path, the raw score's own span admission, for a block
/// capacity of `max_rows` token rows (`varlen::block_capacity` in the workers).
#[cfg(test)]
pub(crate) fn replay_c4_index_step(spans: &[SequenceSpan], fused: bool, paged_score: bool, max_rows: usize) -> Result<usize> {
    let writes: usize = spans.iter().map(|span| span.positions.end / 4 - span.positions.start / 4).sum();
    if fused {
        validate_fused_writes_within(&(0..writes as i64).collect::<Vec<_>>(), max_fused_writes_for(max_rows))?;
    } else if writes > STAGING_ROWS {
        return Err("Pro C4 index writer exceeds the step capacity or overlaps slots".into());
    }
    if paged_score {
        validate_score_spans_within(spans, spans.len(), true, max_rows)?;
    }
    Ok(writes)
}

/// [`replay_c4_index_step`] of a long prefill block on the long instance (positions to the long
/// context): the fused K writes and the device score's span admission at `max_rows` rows.
#[cfg(test)]
pub(crate) fn replay_long_c4_index_step(spans: &[SequenceSpan], max_rows: usize) -> Result<usize> {
    let writes: usize = spans.iter().map(|span| span.positions.end / 4 - span.positions.start / 4).sum();
    validate_fused_writes_within(&(0..writes as i64).collect::<Vec<_>>(), max_fused_writes_for(max_rows))?;
    validate_score_spans_in(spans, spans.len(), true, max_rows, &C4IndexGeometry::long(LONG_MAX_ARENA_PAGES)?)?;
    // Each span's nonpaged call fuses its query rows in one launch of the long query library.
    if spans.iter().any(|span| span.tokens.len() > LONG_QUERY_CALL_ROWS) {
        return Err("Pro long C4 query call exceeds the one-launch rows".into());
    }
    Ok(writes)
}

struct RawSelection<'a> {
    spans: &'a [SequenceSpan],
    output: Vec<Vec<i32>>,
    span: usize,
    row: usize,
}

impl<'a> RawSelection<'a> {
    fn new(spans: &'a [SequenceSpan]) -> Self {
        let output = spans
            .iter()
            .map(|span| {
                Vec::with_capacity(
                    span.positions.len() * super::native_c4_stride(span.positions.end),
                )
            })
            .collect();
        Self {
            spans,
            output,
            span: 0,
            row: 0,
        }
    }

    fn append(&mut self, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty()
            || !bytes.len().is_multiple_of(TOPK * 4)
            || bytes.len() > STAGING_ROWS * TOPK * 4
        {
            return Err("Pro C4 raw TopK block extent differs".into());
        }
        for row in bytes.chunks_exact(TOPK * 4) {
            let span = self
                .spans
                .get(self.span)
                .ok_or("Pro C4 raw TopK has excess rows")?;
            let width = super::native_c4_stride(span.positions.end);
            self.output[self.span].extend(
                row[..width * 4]
                    .chunks_exact(4)
                    .map(|value| i32::from_ne_bytes(value.try_into().expect("four-byte C4 ID"))),
            );
            self.row += 1;
            if self.row == span.positions.len() {
                self.span += 1;
                self.row = 0;
            }
        }
        Ok(())
    }

    fn finish(self) -> Result<Vec<Vec<i32>>> {
        if self.span != self.spans.len() {
            return Err("Pro C4 raw TopK did not cover every request row".into());
        }
        Ok(self.output)
    }
}

fn staging_ranges(rows: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    (0..rows)
        .step_by(STAGING_ROWS)
        .map(move |start| start..(start + STAGING_ROWS).min(rows))
}

fn fused_k_launch_ranges(
    block: std::ops::Range<usize>,
    source: &std::ops::Range<usize>,
) -> impl Iterator<Item = (std::ops::Range<usize>, usize)> {
    let start = block.start.max(source.start);
    let end = block.end.min(source.end);
    let first_source = source.start;
    (start..end)
        .step_by(BATCH)
        .map(move |first| (first..(first + BATCH).min(end), first - first_source))
}

fn validate_fused_writes(slots: &[i64]) -> Result<()> {
    validate_fused_writes_within(slots, max_fused_writes_for(max_prefill_rows()))
}

fn validate_fused_writes_within(slots: &[i64], max_writes: usize) -> Result<()> {
    let mut seen = HashSet::with_capacity(slots.len());
    if slots.len() > max_writes || slots.iter().any(|id| !seen.insert(*id)) {
        return Err("Pro fused C4 K exceeds the step capacity or overlaps slots".into());
    }
    Ok(())
}

/// The C4 pages of `page_book`'s whole arena (short region plus long region), which the long
/// instance binds.
pub(in crate::real) fn long_arena_pages(page_book: &PagedKv) -> Result<usize> {
    Ok(page_book.arena_layout(CachePool::C4).pages as usize)
}

struct FusedKWorkspace {
    slots: DeviceBuf,
    plan: DeviceBuf,
    host: DeviceBuf,
}

impl FusedKWorkspace {
    fn allocate(owner: &ProOperatorOwner) -> Result<Self> {
        Ok(Self {
            slots: allocate_staging(owner, STAGING_ROWS * 8)?,
            plan: allocate_staging(owner, STAGING_ROWS * FUSED_PLAN_BYTES)?,
            host: DeviceBuf::alloc_pinned(STAGING_ROWS * (8 + FUSED_PLAN_BYTES))?,
        })
    }

    fn write(
        &mut self,
        kernel: &FusedK,
        owner: &ProOperatorOwner,
        page_book: &PagedKv,
        step: StepId,
        spans: &[SequenceSpan],
        prepared: &[ProPackedAttentionPrepared<'_, '_>],
        rope: &DeviceBuf,
        cache: &mut DeviceBuf,
        pages: usize,
        geometry: &C4IndexGeometry,
    ) -> Result<usize> {
        let book_pages = match geometry.kind {
            C4IndexKind::Short => page_book.layout(CachePool::C4).pages as usize,
            C4IndexKind::Long => long_arena_pages(page_book)?,
        };
        if book_pages != pages || spans.len() != prepared.len() {
            return Err("Pro fused C4 K page book or span count differs".into());
        }
        validate_score_spans_for(geometry, spans, prepared.len(), true)?;
        let mut starts = Vec::new();
        let mut slots = Vec::new();
        let mut sources = Vec::with_capacity(spans.len());
        let mut norm: Option<&super::ProRmsNorm> = None;
        for (span, prep) in spans.iter().zip(prepared) {
            let map = page_book.span_pages(step, span.request, span.slot)?;
            let writes = map.writes(CachePool::C4);
            match (writes.is_empty(), prep.c4_index_write_f32()) {
                (true, None) => (),
                (false, Some(batch))
                    if batch.pooled.rows == writes.len()
                        && batch.pooled.cols == 128
                        && batch.window_starts.len() == writes.len() =>
                {
                    let weight = batch.norm.as_ref();
                    if norm.is_some_and(|previous| !std::ptr::eq(previous, weight)) {
                        return Err("Pro fused C4 K norm owner differs within one layer".into());
                    }
                    norm = Some(weight);
                    device_span(owner, batch.pooled.buffer(), writes.len() * 512)?;
                    sources.push((
                        starts.len()..starts.len() + writes.len(),
                        batch.pooled.buffer(),
                    ));
                    for (row, &position) in writes.zip(&batch.window_starts) {
                        if position as usize != row * 4 {
                            return Err("Pro fused C4 K absolute window start differs".into());
                        }
                        starts.push(position);
                        slots.push(i64::from(map.row_id(CachePool::C4, row)?));
                    }
                }
                _ => return Err("Pro fused C4 K producer differs from the reserved writes".into()),
            }
        }
        let Some(norm) = norm else { return Ok(0) };
        device_span(owner, norm.buffer(), 128 * 4)?;
        let rotary_rows = match geometry.kind {
            C4IndexKind::Short => page_book.config().max_context,
            C4IndexKind::Long => geometry.context,
        };
        device_span(owner, rope, rotary_rows * 64 * 4)?;
        validate_fused_writes(&slots)?;
        let shape = |rows: usize| KShape {
            rows: rows as u32,
            rotary_rows: rotary_rows as u32,
            pages: pages as u32,
            element_bytes: 4,
            epsilon: norm.epsilon(),
        };
        // Build all native plan bytes before any cache mutation. CUDA
        // launches may only borrow one producer's exact contiguous extent.
        let mut plan = vec![0u8; starts.len() * FUSED_PLAN_BYTES];
        let launch_ranges = |block: std::ops::Range<usize>| {
            sources.iter().flat_map(move |(range, value)| {
                fused_k_launch_ranges(block.clone(), range)
                    .map(move |(rows, local)| (rows, local, *value))
            })
        };
        for block in staging_ranges(starts.len()) {
            for (rows, _, _) in launch_ranges(block) {
                let bytes = rows.start * FUSED_PLAN_BYTES..rows.end * FUSED_PLAN_BYTES;
                check(
                    unsafe {
                        (kernel.plan)(
                            &shape(rows.len()),
                            starts[rows.clone()].as_ptr(),
                            slots[rows.clone()].as_ptr(),
                            plan[bytes.clone()].as_mut_ptr().cast(),
                            bytes.len(),
                        )
                    },
                    "plan fused K",
                )?;
            }
        }
        // Item B4: a step's fused K slots and plan are the same for all its C4 layers;
        // they stay resident (one upload a step) and the stores need no drain.
        if super::varlen::resident_kind(super::varlen::ResidentKind::FusedK) {
            // Each part starts aligned (the store checks alignof(Plan) and alignof(i64)).
            let parts = fused_resident_parts();
            let (bytes, offsets) = super::varlen::pack_resident_fixed(&[
                (ig_kernels::as_bytes(&slots), parts[0]), (&plan, parts[1]),
            ])?;
            let base = super::varlen::stage_resident(
                owner, super::varlen::ResidentKind::FusedK, 4, super::varlen::resident_capacity(&parts), &bytes,
            )?;
            let at = |offset: usize| -> *const c_void {
                // SAFETY: in bounds of the resident bank staged above.
                unsafe { base.cast::<u8>().add(offset).cast() }
            };
            let (slots_offset, plan_offset) = (offsets[0], offsets[1]);
            for (rows, local, value) in launch_ranges(0..starts.len()) {
                let buffers = KBuffers {
                    pooled: value.ptr_at(local * 512),
                    norm: norm.buffer().ptr(),
                    rope: rope.ptr(),
                    plan: at(plan_offset + rows.start * FUSED_PLAN_BYTES),
                    slots: at(slots_offset + rows.start * 8),
                    cache: cache.ptr_mut(),
                };
                check(
                    unsafe { (kernel.store)(&shape(rows.len()), &buffers, PER_THREAD_STREAM) },
                    "store fused K",
                )?;
            }
            return Ok(starts.len());
        }
        for block in staging_ranges(starts.len()) {
            let queued = (|| -> Result<()> {
                ig_kernels::h2d_async(
                    &mut self.slots,
                    0,
                    ig_kernels::as_bytes(&slots[block.clone()]),
                    &self.host,
                    0,
                )?;
                let bytes = block.start * FUSED_PLAN_BYTES..block.end * FUSED_PLAN_BYTES;
                ig_kernels::h2d_async(
                    &mut self.plan,
                    0,
                    &plan[bytes],
                    &self.host,
                    STAGING_ROWS * 8,
                )?;
                for (rows, local, value) in launch_ranges(block.clone()) {
                    let first = rows.start - block.start;
                    let buffers = KBuffers {
                        pooled: value.ptr_at(local * 512),
                        norm: norm.buffer().ptr(),
                        rope: rope.ptr(),
                        plan: self.plan.ptr_at(first * FUSED_PLAN_BYTES),
                        slots: self.slots.ptr_at(first * 8),
                        cache: cache.ptr_mut(),
                    };
                    check(
                        unsafe { (kernel.store)(&shape(rows.len()), &buffers, PER_THREAD_STREAM) },
                        "store fused K",
                    )?;
                }
                Ok(())
            })();
            drain_index();
            queued?;
        }
        Ok(starts.len())
    }
}

struct ScoreRow<'a> {
    query: &'a DeviceBuf,
    weights: &'a DeviceBuf,
    local: usize,
    position: usize,
    /// The span's page table, `geometry.table` pages wide.
    table: &'a [i32],
}

struct GraphScore {
    /// The instance this score belongs to (its tables, arena and rotary rows).
    geometry: C4IndexGeometry,
    /// R2 D-3: attention subpass of an MTP verify graph (0 for B32 buckets).
    tag: u8,
    rows: usize,
    plan: ScorePlan,
    query: *const c_void,
    weights: *const c_void,
    rope: *const c_void,
    replay: *mut c_void,
    query_stream: *mut c_void,
    score_stream: *mut c_void,
    positions: DeviceBuf,
    host: DeviceBuf,
    active: bool,
    step: Option<(StepId, bool)>,
    /// R2 D-5 O-4: the metadata is computed in-graph; staging only advances
    /// the step.
    external: bool,
    /// Long geometry: per row, how many table entries the device may hold past -1 (the whole
    /// row until the first staging). [`long_table_row_copies`] keeps the device table equal to
    /// a full copy of the staged one.
    table_written: Vec<usize>,
}

/// Queue one host-to-device copy through the pinned `host` stage: on `copies` when batching,
/// else on `replay`.
///
/// # Safety
/// As [`ig_kernels::h2d_async_on`]; a batch is submitted on `replay` before the replay.
unsafe fn queue_h2d(
    copies: &mut Option<&mut ig_kernels::CopyBatch>, dst: &mut DeviceBuf, offset: usize, bytes: &[u8],
    host: &DeviceBuf, stage_offset: usize, replay: &SideStream,
) -> Result<()> {
    match copies.as_deref_mut() {
        Some(copies) => copies.push_h2d(dst, offset, bytes, host, stage_offset)?,
        None => unsafe { ig_kernels::h2d_async_on(dst, offset, bytes, host, stage_offset, replay)? },
    }
    Ok(())
}

/// Long graph score tables: the part of each row a staging copies so the device table equals
/// a full copy of the staged one. A staged row is -1 past its live pages
/// (`PagedKv::copy_c4_index_table`, [`LongGraphMetadata::empty`]); the device row is -1 past
/// `written[row]`. A row copies its live pages and, past them, the entries an earlier staging
/// left (now -1). Returns (row, entries) for each row with something to copy and records each
/// row's live pages in `written`.
fn long_table_row_copies(live: &[i32], written: &mut [usize], width: usize) -> Vec<(usize, usize)> {
    live.iter().zip(written.iter_mut()).enumerate().filter_map(|(row, (&live, written))| {
        let pages = (live.max(0) as usize).div_ceil(PAGE).min(width);
        let entries = pages.max(*written);
        *written = pages;
        (entries > 0).then_some((row, entries))
    }).collect()
}

struct ScoreWorkspace {
    plan: ScorePlan,
    raw_query: DeviceBuf,
    raw_weights: DeviceBuf,
    positions: DeviceBuf,
    host: DeviceBuf,
    host_ids: DeviceBuf,
    geometry: C4IndexGeometry,
}

struct ScorePlan {
    // Descriptor handles must drop before the module and their buffers.
    mqa: Handle,
    metadata: Handle,
    runtime: Rc<ScoreRuntime>,
    query_fp8: DeviceBuf,
    weights_f32: DeviceBuf,
    live: DeviceBuf,
    table: DeviceBuf,
    ids: DeviceBuf,
    lengths: DeviceBuf,
    _logits: DeviceBuf,
    _schedule: DeviceBuf,
    _topk_plan: DeviceBuf,
}

impl ScorePlan {
    fn allocate(
        runtime: Rc<ScoreRuntime>,
        owner: &ProOperatorOwner,
        cache: &DeviceBuf,
        pages: usize,
    ) -> Result<Self> {
        Self::allocate_rows(runtime, owner, cache, pages, BATCH, None, None, None, &C4IndexGeometry::SHORT)
    }

    /// `outputs`, when given, are caller-owned (ids, lengths) spans of these
    /// rows that the TopK and the staging write in place of owned ones
    /// (R2 D-4a-3: the two halves of a 64-row verify FlashMLA input).
    fn allocate_rows(
        runtime: Rc<ScoreRuntime>,
        owner: &ProOperatorOwner,
        cache: &DeviceBuf,
        pages: usize,
        rows: usize,
        outputs: Option<(&DeviceBuf, &DeviceBuf)>,
        inputs: Option<GraphInputs<'_>>,
        scratch: Option<&ScoreScratch>,
        geometry: &C4IndexGeometry,
    ) -> Result<Self> {
        // The short instance takes scratch only for full 32-row tiles; a long graph score of
        // any decode bucket uses the leading `rows` of its tag's scratch.
        let scratch_rows = match geometry.kind {
            C4IndexKind::Short => rows == BATCH,
            C4IndexKind::Long => rows <= BATCH,
        };
        if geometry.check_arena(pages).is_err()
            || runtime.kind != geometry.kind
            || !crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows)
            || scratch.is_some_and(|scratch| !scratch_rows || scratch.geometry != geometry.kind)
        {
            return Err("Pro C4 paged score requires the resident arena and a physical decode bucket".into());
        }
        let table_bytes = geometry.table_bytes(rows);
        let allocate = |bytes| allocate_staging(owner, bytes);
        // The leading `bytes` of a scratch buffer (all of it for a 32-row tile).
        let lead = |buffer: &DeviceBuf, bytes: usize| DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), bytes);
        let query_fp8 = match scratch { Some(s) => lead(&s.query_fp8, rows * QUERY), None => allocate(rows * QUERY)? };
        let weights_f32 = match scratch { Some(s) => lead(&s.weights_f32, rows * HEADS * 4), None => allocate(rows * HEADS * 4)? };
        let (live, table) = match inputs {
            Some(inputs) => {
                device_span(owner, inputs.live, rows * 4)?;
                device_span(owner, inputs.table, table_bytes)?;
                if inputs.live.bytes() != rows * 4 || inputs.table.bytes() != table_bytes {
                    return Err("Pro C4 paged score inputs differ from their rows".into());
                }
                let view = |buffer: &DeviceBuf| DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), buffer.bytes());
                (view(inputs.live), view(inputs.table))
            }
            None => (allocate(rows * 4)?, allocate(table_bytes)?),
        };
        let (ids, lengths) = match outputs {
            Some((ids, lengths)) => {
                device_span(owner, ids, rows * TOPK * 4)?;
                device_span(owner, lengths, rows * 4)?;
                if ids.bytes() != rows * TOPK * 4 || lengths.bytes() != rows * 4 {
                    return Err("Pro C4 paged score outputs differ from their rows".into());
                }
                let view = |buffer: &DeviceBuf| DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), buffer.bytes());
                (view(ids), view(lengths))
            }
            None => (allocate(rows * TOPK * 4)?, allocate(rows * 4)?),
        };
        let (logits, schedule, topk_plan) = match scratch {
            Some(s) => (
                lead(&s.logits, geometry.logits_bytes(rows)),
                lead(&s.schedule, SCHEDULE * 4),
                lead(&s.topk_plan, geometry.topk_plan_bytes(rows)),
            ),
            None => (
                allocate(geometry.logits_bytes(rows))?,
                allocate(SCHEDULE * 4)?,
                allocate(geometry.topk_plan_bytes(rows))?,
            ),
        };
        let mut ptr = null_mut();
        let shape = MqaShape {
            batch: rows as u32,
            arena: pages as u32,
            table: geometry.table as u32,
            stride: geometry.logits() as u32,
        };
        let mqa_args = [
            &query_fp8,
            cache,
            &weights_f32,
            &live,
            &table,
            &schedule,
            &logits,
        ]
        .map(Buffer::read);
        let status =
            unsafe { (runtime.bind_mqa)(&mut ptr, runtime.module.ptr.as_ptr(), &shape, &mqa_args) };
        let mqa = Handle {
            ptr: require_handle(status, ptr, "bind MQA")?,
            close: runtime.close_mqa,
        };
        let metadata_args = [&live, &table, &logits, &schedule, &topk_plan, &ids].map(Buffer::read);
        ptr = null_mut();
        let status = unsafe {
            if rows == BATCH {
                (runtime.bind_metadata)(&mut ptr, &metadata_args)
            } else {
                let bind = symbol!(runtime._libraries[2], c"ds_pro_c4_paged_bind_rows", BindMetadataRows);
                bind(&mut ptr, rows as u32, &metadata_args)
            }
        };
        let metadata = Handle {
            ptr: require_handle(status, ptr, "bind scheduling and TopK")?,
            close: runtime.close_metadata,
        };
        Ok(Self {
            mqa,
            metadata,
            runtime,
            query_fp8,
            weights_f32,
            live,
            table,
            ids,
            lengths,
            _logits: logits,
            _schedule: schedule,
            _topk_plan: topk_plan,
        })
    }

    unsafe fn enqueue_query(
        &self,
        shape: &QueryShape,
        query: &QueryBuffers,
        stream: *mut c_void,
    ) -> Result<()> {
        check(
            unsafe { (self.runtime.query)(shape, query, stream) },
            "fuse query",
        )
    }

    unsafe fn enqueue_paged_topk(&self, topk: Enqueue, stream: *mut c_void) -> Result<()> {
        unsafe {
            check(
                (self.runtime.schedule)(self.metadata.ptr.as_ptr(), stream),
                "schedule",
            )?;
            check((self.runtime.mqa)(self.mqa.ptr.as_ptr(), stream), "score")?;
            check(topk(self.metadata.ptr.as_ptr(), stream), "TopK")?;
        }
        Ok(())
    }
}

impl ScoreWorkspace {
    /// The short instance owns its score buffers, as today; a long one shares the large
    /// scratch (logits of 32 x 262,144 F32) with every layer on this thread.
    fn allocate(
        runtime: Rc<ScoreRuntime>,
        owner: &ProOperatorOwner,
        cache: &DeviceBuf,
        pages: usize,
        geometry: C4IndexGeometry,
    ) -> Result<Self> {
        let plan = match geometry.kind {
            C4IndexKind::Short => ScorePlan::allocate(runtime, owner, cache, pages)?,
            C4IndexKind::Long => {
                let scratch = device_scratch(owner, &geometry)?;
                ScorePlan::allocate_rows(runtime, owner, cache, pages, BATCH, None, None, Some(&scratch), &geometry)?
            }
        };
        Ok(Self {
            plan,
            raw_query: allocate_staging(owner, BATCH * QUERY * 2)?,
            raw_weights: allocate_staging(owner, BATCH * HEADS * 2)?,
            positions: allocate_staging(owner, SCALARS)?,
            host: DeviceBuf::alloc_pinned(STAGING_ROWS / BATCH * geometry.host_tile_bytes())?,
            host_ids: DeviceBuf::alloc_pinned(STAGING_ROWS * TOPK * 4)?,
            geometry,
        })
    }

    fn enqueue(
        &mut self,
        rows: &[ScoreRow<'_>],
        rope: &DeviceBuf,
        raw: bool,
        tile: usize,
    ) -> Result<()> {
        let width = self.geometry.table;
        let tile_bytes = self.geometry.host_tile_bytes();
        let mut positions = [0; BATCH];
        let mut live = [0; BATCH];
        let mut lengths = [0; BATCH];
        let mut tables = vec![-1; BATCH * width];
        for (index, row) in rows.iter().enumerate() {
            positions[index] = row.position as i32;
            let count = (row.position + 1) / 4;
            live[index] = count as i32;
            lengths[index] = count.clamp(1, TOPK) as i32;
            let pages = count.div_ceil(PAGE);
            tables[index * width..index * width + pages].copy_from_slice(&row.table[..pages]);
        }
        let table = tables.as_slice();
        {
            for (index, (dst, data)) in [
                (&mut self.positions, positions.as_slice()),
                (&mut self.plan.live, live.as_slice()),
                (&mut self.plan.lengths, lengths.as_slice()),
                (&mut self.plan.table, table),
            ]
            .into_iter()
            .enumerate()
            {
                ig_kernels::h2d_async(
                    dst,
                    0,
                    ig_kernels::as_bytes(data),
                    &self.host,
                    tile * tile_bytes + index * SCALARS,
                )?;
            }
            if rows.len() < BATCH {
                let q_size = self.raw_query.bytes();
                let w_size = self.raw_weights.bytes();
                ig_kernels::zero_async(&mut self.raw_query, q_size)?;
                ig_kernels::zero_async(&mut self.raw_weights, w_size)?;
            }
            let mut start = 0;
            while start < rows.len() {
                let row = &rows[start];
                let count = 1 + rows[start + 1..]
                    .iter()
                    .enumerate()
                    .take_while(|(i, next)| {
                        std::ptr::eq(next.query, row.query)
                            && std::ptr::eq(next.weights, row.weights)
                            && next.local == row.local + i + 1
                    })
                    .count();
                ig_kernels::copy_d2d_async(
                    &mut self.raw_query,
                    start * QUERY * 2,
                    row.query,
                    row.local * QUERY * 2,
                    count * QUERY * 2,
                )?;
                ig_kernels::copy_d2d_async(
                    &mut self.raw_weights,
                    start * HEADS * 2,
                    row.weights,
                    row.local * HEADS * 2,
                    count * HEADS * 2,
                )?;
                start += count;
            }
            let query = QueryBuffers {
                query_bf16: self.raw_query.ptr(),
                weights_bf16: self.raw_weights.ptr(),
                rotary_f32: rope.ptr(),
                positions: self.positions.ptr(),
                query_fp8: self.plan.query_fp8.ptr_mut(),
                weights_f32: self.plan.weights_f32.ptr_mut(),
            };
            let shape = QueryShape {
                rows: BATCH as u32,
                rotary_rows: self.geometry.context as u32,
                weight_stride_bf16: HEADS as u32,
                position_bytes: 4,
            };
            let topk = if raw {
                self.plan.runtime.topk_raw
            } else {
                self.plan.runtime.topk_physical
            };
            unsafe {
                self.plan.enqueue_query(&shape, &query, PER_THREAD_STREAM)?;
                self.plan.enqueue_paged_topk(topk, PER_THREAD_STREAM)
            }
        }
    }
}

/// Item B4: rows of a varlen block (the device TopK buffer's): the block capacity, 1024,
/// or 2048 with the 2048-row variable prefill.
pub(super) fn device_rows() -> usize {
    super::c4_device::max_rows()
}
/// The resident score metadata of a varlen step of up to `rows` token rows
/// ([`device_rows`]): i32 positions and live counts of every token row, then each row's C4
/// page table (`TABLE` i32), then the combine's per-request inputs
/// (`c4_device::input_bytes`). Every part is 16-byte aligned.
pub(super) const DEVICE_META_POSITIONS: usize = 0;
pub(super) const fn device_meta_live(rows: usize) -> usize {
    rows * 4
}
pub(super) const fn device_meta_table(rows: usize) -> usize {
    2 * rows * 4
}
pub(super) const fn device_meta_combine(rows: usize) -> usize {
    device_meta_combine_for(&C4IndexGeometry::SHORT, rows)
}
pub(super) const fn device_meta_bytes(rows: usize) -> usize {
    device_meta_bytes_for(&C4IndexGeometry::SHORT, rows)
}
/// [`device_meta_combine`] for an instance: its page tables `geometry.table` pages wide.
pub(in crate::real) const fn device_meta_combine_for(geometry: &C4IndexGeometry, rows: usize) -> usize {
    device_meta_table(rows) + geometry.table_bytes(rows)
}
/// [`device_meta_bytes`] for an instance (the long one's tables take 16 MiB of a 1024-row block).
pub(in crate::real) const fn device_meta_bytes_for(geometry: &C4IndexGeometry, rows: usize) -> usize {
    device_meta_combine_for(geometry, rows) + super::c4_device::input_bytes(rows)
}

/// The resident score metadata slot of a block of `rows` token rows: the short layout's bytes,
/// or with a long region (`IG_PRO_LONG_POOL_PAGES` > 0) the long layout's, which both
/// instances then stage into (the slot is created once, by whichever reserves it first).
pub(in crate::real) fn device_meta_capacity(rows: usize) -> Result<usize> {
    let long = long_pool_pages()?;
    Ok(if long > 0 {
        device_meta_bytes_for(&C4IndexGeometry::long_with_pool(long)?, rows)
    } else {
        device_meta_bytes(rows)
    })
}
const _: () = assert!(device_meta_combine(1024) % 16 == 0 && device_meta_combine(2048) % 16 == 0);
const _: () = assert!(LONG_TABLE_PAGES * 4 % 16 == 0);

/// The score metadata part (up to [`device_meta_combine`]) of a varlen step: real rows
/// carry their position, live count and their request's C4 page table; padding rows
/// and rows past the block stay 0 / 0 / -1 (scored with nothing live).
#[cfg(test)]
pub(super) fn device_score_meta(page_book: &PagedKv, step: StepId, spans: &[SequenceSpan]) -> Result<Vec<u8>> {
    device_score_meta_for(&C4IndexGeometry::SHORT, page_book, step, spans)
}

/// [`device_score_meta`] for an instance: its tables `geometry.table` pages wide (up to
/// [`device_meta_combine_for`]).
pub(in crate::real) fn device_score_meta_for(
    geometry: &C4IndexGeometry,
    page_book: &PagedKv,
    step: StepId,
    spans: &[SequenceSpan],
) -> Result<Vec<u8>> {
    device_score_meta_for_rows(geometry, page_book, step, spans, device_rows())
}

/// [`device_score_meta_for`] laid out for a block capacity of `rows` token rows (the workers'
/// [`device_rows`]: 2048, or 8192 with the long prefill blocks).
pub(in crate::real) fn device_score_meta_for_rows(
    geometry: &C4IndexGeometry,
    page_book: &PagedKv,
    step: StepId,
    spans: &[SequenceSpan],
    rows: usize,
) -> Result<Vec<u8>> {
    let width = geometry.table;
    let mut positions = vec![0i32; rows];
    let mut live = vec![0i32; rows];
    let mut tables = vec![-1i32; rows * width];
    let mut table = vec![-1; width];
    for span in spans {
        if span.tokens.end > rows || span.positions.len() > span.tokens.len() {
            return Err("Pro C4 device score span exceeds the block".into());
        }
        let pages = page_book.span_pages(step, span.request, span.slot)?.copy_c4_index_table(&mut table)?;
        if pages as usize != span.positions.end / 4 {
            return Err("Pro C4 index page table differs from the prepared span".into());
        }
        for (row, position) in span.tokens.clone().zip(span.positions.clone()) {
            let count = (position + 1) / 4;
            positions[row] = i32::try_from(position)?;
            live[row] = i32::try_from(count)?;
            let used = count.div_ceil(PAGE);
            tables[row * width..row * width + used].copy_from_slice(&table[..used]);
        }
    }
    let mut bytes = Vec::with_capacity(device_meta_combine_for(geometry, rows));
    for part in [&positions, &live, &tables] {
        bytes.extend_from_slice(ig_kernels::as_bytes(part));
    }
    Ok(bytes)
}

/// [`device_score_meta_for`] for the long nonpaged score, as `(offset, bytes)` ranges of the same
/// layout: every row's position and live count, and the page table of `table_rows` only (each
/// nonpaged call reads its span's last real row's table; the rows of one request share it). The
/// other table rows are not built or staged: no reader of such a step reads them. Each staged
/// table row has the bytes the whole-blob builder gives it.
pub(in crate::real) fn device_score_meta_ranges_for(
    geometry: &C4IndexGeometry,
    page_book: &PagedKv,
    step: StepId,
    spans: &[SequenceSpan],
    table_rows: &[usize],
) -> Result<Vec<(usize, Vec<u8>)>> {
    device_score_meta_ranges_for_rows(geometry, page_book, step, spans, table_rows, device_rows())
}

/// [`device_score_meta_ranges_for`] laid out for a block capacity of `rows` token rows: the
/// positions and live counts of every capacity row, each table row at its offset of that layout.
pub(in crate::real) fn device_score_meta_ranges_for_rows(
    geometry: &C4IndexGeometry,
    page_book: &PagedKv,
    step: StepId,
    spans: &[SequenceSpan],
    table_rows: &[usize],
    rows: usize,
) -> Result<Vec<(usize, Vec<u8>)>> {
    let width = geometry.table;
    let mut positions = vec![0i32; rows];
    let mut live = vec![0i32; rows];
    let mut tables: Vec<(usize, Vec<i32>)> = Vec::with_capacity(table_rows.len());
    let mut table = vec![-1; width];
    for span in spans {
        if span.tokens.end > rows || span.positions.len() > span.tokens.len() {
            return Err("Pro C4 device score span exceeds the block".into());
        }
        let pages = page_book.span_pages(step, span.request, span.slot)?.copy_c4_index_table(&mut table)?;
        if pages as usize != span.positions.end / 4 {
            return Err("Pro C4 index page table differs from the prepared span".into());
        }
        for (row, position) in span.tokens.clone().zip(span.positions.clone()) {
            let count = (position + 1) / 4;
            positions[row] = i32::try_from(position)?;
            live[row] = i32::try_from(count)?;
            if table_rows.contains(&row) {
                let mut own = vec![-1i32; width];
                let used = count.div_ceil(PAGE);
                own[..used].copy_from_slice(&table[..used]);
                tables.push((row, own));
            }
        }
    }
    tables.sort_by_key(|(row, _)| *row);
    if tables.len() != table_rows.len() || tables.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err("Pro long C4 score table rows are not each one real row of the step".into());
    }
    let mut head = Vec::with_capacity(2 * rows * 4);
    head.extend_from_slice(ig_kernels::as_bytes(&positions));
    head.extend_from_slice(ig_kernels::as_bytes(&live));
    let table_bytes = width * 4;
    let mut ranges = vec![(DEVICE_META_POSITIONS, head)];
    ranges.extend(tables.into_iter().map(|(row, own)| {
        (device_meta_table(rows) + row * table_bytes, ig_kernels::as_bytes(&own).to_vec())
    }));
    Ok(ranges)
}

/// The device score's shared scratch (one tile at a time on this thread's stream). The long
/// instance's eager score plans share the long one as well (one layer at a time).
pub(super) struct ScoreScratch {
    query_fp8: DeviceBuf,
    weights_f32: DeviceBuf,
    logits: DeviceBuf,
    schedule: DeviceBuf,
    topk_plan: DeviceBuf,
    lengths: DeviceBuf,
    geometry: C4IndexKind,
}

std::thread_local! {
    static DEVICE_SCRATCH: std::cell::RefCell<Option<std::rc::Rc<ScoreScratch>>> = const { std::cell::RefCell::new(None) };
    static LONG_SCRATCH: std::cell::RefCell<Option<std::rc::Rc<ScoreScratch>>> = const { std::cell::RefCell::new(None) };
    /// The long graph scores' scratch, one per verify subpass tag (two subpasses of one
    /// layer may run concurrently; the eager scratch is never shared with a graph).
    static LONG_GRAPH_SCRATCH: std::cell::RefCell<Vec<std::rc::Rc<ScoreScratch>>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn allocate_scratch(owner: &ProOperatorOwner, geometry: &C4IndexGeometry) -> Result<ScoreScratch> {
    let allocate = |bytes| allocate_staging(owner, bytes);
    Ok(ScoreScratch {
        query_fp8: allocate(BATCH * QUERY)?,
        weights_f32: allocate(BATCH * HEADS * 4)?,
        logits: allocate(geometry.logits_bytes(BATCH))?,
        schedule: allocate(SCHEDULE * 4)?,
        topk_plan: allocate(geometry.topk_plan_bytes(BATCH))?,
        lengths: allocate(BATCH * 4)?,
        geometry: geometry.kind,
    })
}

fn graph_scratch(owner: &ProOperatorOwner, geometry: &C4IndexGeometry, tag: u8) -> Result<std::rc::Rc<ScoreScratch>> {
    LONG_GRAPH_SCRATCH.with(|cell| {
        let mut slots = cell.borrow_mut();
        while slots.len() <= tag as usize {
            slots.push(Rc::new(allocate_scratch(owner, geometry)?));
        }
        Ok(Rc::clone(&slots[tag as usize]))
    })
}

fn device_scratch(owner: &ProOperatorOwner, geometry: &C4IndexGeometry) -> Result<std::rc::Rc<ScoreScratch>> {
    let slot = match geometry.kind {
        C4IndexKind::Short => &DEVICE_SCRATCH,
        C4IndexKind::Long => &LONG_SCRATCH,
    };
    slot.with(|cell| {
        let mut cell = cell.borrow_mut();
        if let Some(scratch) = cell.as_ref() {
            return Ok(Rc::clone(scratch));
        }
        let scratch = Rc::new(allocate_scratch(owner, geometry)?);
        *cell = Some(Rc::clone(&scratch));
        Ok(scratch)
    })
}

#[track_caller]
fn drain_index() {
    if let Err(error) = ig_kernels::sync_per_thread() {
        eprintln!("Pro C4 index stream could not drain: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{first_decode_rows, OWNER};
    use super::*;
    use crate::pro_schedule::{RequestId, SlotId};

    /// A long graph score copies each row's live pages and the stale tail of an earlier
    /// staging, so the device table always equals a full copy: replaying the copies on a
    /// device table gives the staged table for every sequence of stagings.
    #[test]
    fn long_table_copies_keep_the_device_table_equal_to_a_full_copy() {
        let width = LONG_TABLE_PAGES;
        let rows = 4;
        let staged = |live: &[i32]| -> Vec<i32> {
            let mut table = vec![-1; rows * width];
            for (row, &live) in live.iter().enumerate() {
                let pages = (live as usize).div_ceil(PAGE);
                for page in 0..pages {
                    table[row * width + page] = (1000 * row + page) as i32;
                }
            }
            table
        };
        let mut device = vec![7; rows * width];  // unknown contents before the first staging
        let mut written = vec![width; rows];
        let mut copied = 0;
        // A 1M row, short rows, an empty slot; then the long row leaves and a short request takes
        // its slot; a row shrinks within a page; everything empty.
        for live in [[262_144, 2_368, 65, 0], [100, 2_368, 64, 0], [100, 1, 64, 2_368], [0, 0, 0, 0]] {
            let host = staged(&live);
            let copies = long_table_row_copies(&live, &mut written, width);
            for &(row, entries) in &copies {
                let start = row * width;
                device[start..start + entries].copy_from_slice(&host[start..start + entries]);
                copied += entries;
            }
            assert_eq!(device, host, "device table after staging {live:?}");
        }
        assert_eq!(written, vec![0; rows]);
        // First staging: whole rows (4 x 4096); then 4096 (the old long tail) + 37 + 2 (a row
        // shrinking from 2 pages to 1), then 2 + 37 (a short row clearing 36 stale pages) + 1 +
        // 37, then 2 + 1 + 1 + 37 stale entries cleared.
        assert_eq!(copied, 4 * width + (width + 37 + 2) + (2 + 37 + 1 + 37) + (2 + 1 + 1 + 37));
        // Live pages past the row width are clamped (the gather refuses them earlier).
        let mut written = vec![0];
        assert_eq!(long_table_row_copies(&[i32::MAX], &mut written, width), vec![(0, width)]);
    }

    /// The raw score admits a long tail's first padded wide chunk, which does
    /// not sample (pro_schedule::padded_wide_real_rows), as it admits a sampling padded
    /// tail; other non-sampling padded spans stay refused. The writer's own step capacity:
    /// fused K up to `max_fused_writes_for` windows, eager up to STAGING_ROWS.
    #[test]
    fn raw_score_and_writer_admit_v5_prefill_steps_by_their_own_rules() {
        let padded = |start: usize, real: usize, sample: bool| SequenceSpan {
            request: RequestId { epoch: 1, ordinal: 1 },
            slot: SlotId { owner: 0, index: 0, generation: 1 },
            positions: start..start + real,
            tokens: 0..crate::pro_schedule::WIDE_PACKED_BF16_PREFILL_ROWS,
            sample,
        };
        let start = 4400;
        let real = crate::pro_schedule::padded_wide_real_rows(start);
        assert!(real < 1024);
        assert_eq!(validate_score_spans(&[padded(start, real, false)], 1, true).unwrap(), 1024);
        assert_eq!(validate_score_spans(&[padded(start, real - 4, true)], 1, true).unwrap(), 1024);
        assert!(validate_score_spans(&[padded(start, real - 4, false)], 1, true).is_err());
        assert_eq!(replay_c4_index_step(&[padded(start, real, false)], true, true, 1024).unwrap(), 128);
        // Eight 128-row chunks: 256 windows fit fused K, not the eager staging rows.
        let chunks: Vec<_> = (0..8).map(|slot| span(slot * 128..(slot + 1) * 128, 4096, slot)).collect();
        assert_eq!(replay_c4_index_step(&chunks, true, true, 1024).unwrap(), 256);
        assert!(replay_c4_index_step(&chunks, false, false, 1024).is_err());
        assert_eq!(replay_c4_index_step(&chunks[..4], false, false, 1024).unwrap(), 128);
    }

    /// Varlen 2048: a 2048-row block of whole spans passes the fused K writer and the raw
    /// score at the 2048 capacity only; the 1024 capacity (the default) still refuses it.
    #[test]
    fn a_2048_row_block_fits_the_2048_capacity_only() {
        let whole = |rows: std::ops::Range<usize>, start: usize, slot: usize| SequenceSpan {
            request: RequestId { epoch: 1, ordinal: slot as u64 + 1 },
            slot: SlotId { owner: 0, index: slot, generation: 1 },
            positions: start..start + rows.len(),
            tokens: rows,
            sample: false,
        };
        // One long prompt's 2048 rows mid-prompt, and three prompts sharing 2048 rows.
        let long = [whole(0..2048, 4096, 0)];
        let shared = [whole(0..1000, 0, 0), whole(1000..1700, 6000, 1), whole(1700..2047, 300, 2)];
        for spans in [&long[..], &shared[..]] {
            let writes = replay_c4_index_step(spans, true, true, 2048).unwrap();
            assert!(writes <= max_fused_writes_for(2048), "{writes}");
            assert!(replay_c4_index_step(spans, true, true, 1024).is_err());
            assert_eq!(validate_score_spans_within(spans, spans.len(), true, 2048).unwrap(), spans.last().unwrap().tokens.end);
        }
        assert_eq!(max_fused_writes_for(2048), 543);
        assert!(validate_score_spans_within(&[whole(0..2049, 0, 0)], 1, true, 2048).is_err());
        // The default capacity keeps the 1024-row layouts.
        assert_eq!(max_prefill_rows(), 1024);
        assert_eq!(fused_resident_parts(), [287 * 8, 287 * FUSED_PLAN_BYTES]);
        assert_eq!(device_rows(), 1024);
        assert_eq!(device_meta_bytes(device_rows()), device_meta_combine(1024) + super::super::c4_device::input_bytes(1024));
    }

    #[test]
    fn graph_score_b32_fills_causal_physical_tables_from_real_pages() {
        let prompts = std::array::from_fn::<_, BATCH, _>(|row| {
            [1, 2, 3, 254, 255, 256, 4094, 4095, 4099, 8192, 8195, 9469][row % 12]
        });
        let (pages, plan) = first_decode_rows(&prompts, CONTEXT, 8192);
        let result = GraphMetadata::gather(&pages, plan.id, OWNER).unwrap();
        assert!(GraphMetadata::gather(&pages, plan.id, OWNER - 1).is_err());
        assert!(GraphMetadata::gather(
            &pages,
            StepId {
                ordinal: plan.id.ordinal + 1,
                ..plan.id
            },
            OWNER
        )
        .is_err());
        let mut seen = [false; ARENA];
        for (row, (span, map)) in pages.dispatched_rows(plan.id).unwrap().enumerate() {
            let live = (span.positions.start + 1) / 4;
            assert_eq!(result.positions[row], prompts[row] as i64);
            assert_eq!(result.live[row], live as i32);
            assert_eq!(result.lengths[row], live.clamp(1, TOPK) as i32);
            validate_graph_pages(&result.table[row], live, &mut seen).unwrap();
            for logical in 0..live {
                let page = result.table[row][logical / PAGE];
                let packed = page * PAGE as i32 + (logical % PAGE) as i32;
                assert_eq!(packed, map.row_id(CachePool::C4, logical).unwrap());
            }
        }
        assert!(result.table[0].iter().all(|&page| page == -1));
        assert!(result.table[1].iter().all(|&page| page == -1));
        assert_eq!(result.live[2], 1);
        assert_eq!(result.live[4], 64);
        assert_eq!(result.live[8], 1025);
        assert!(result.lengths.iter().any(|&length| length == TOPK as i32));
    }

    #[test]
    fn graph_score_rejects_unknown_out_of_range_duplicate_and_zero_padding() {
        let mut seen = [false; ARENA];
        let mut table = [-1; TABLE];
        validate_graph_pages(&table, 0, &mut seen).unwrap();
        assert!(validate_graph_pages(&table, 1, &mut seen).is_err());
        table[0] = 0;
        assert!(validate_graph_pages(&table, 0, &mut seen).is_err());
        assert!(!seen[0]);
        validate_graph_pages(&table, 1, &mut seen).unwrap();
        assert!(validate_graph_pages(&table, 1, &mut seen).is_err());
        table[0] = ARENA as i32;
        assert!(validate_graph_pages(&table, 1, &mut seen).is_err());
        table[0] = 2;
        table[1] = 2;
        assert!(validate_graph_pages(&table, PAGE + 1, &mut seen).is_err());
        assert!(validate_graph_pages(&table, (TABLE + 1) * PAGE, &mut seen).is_err());
    }

    /// The short instance is today's: the same constants and the same buffer and plan sizes.
    #[test]
    fn the_short_geometry_keeps_todays_numbers() {
        let short = C4IndexGeometry::SHORT;
        assert_eq!(short.kind, C4IndexKind::Short);
        assert_eq!((short.table, short.context, short.arena), (37, 9472, 1184));
        assert_eq!((TABLE, CONTEXT, ARENA, LOGITS), (37, 9472, 1184, 2560));
        assert_eq!((short.live(), short.logits()), (2368, 2560));
        assert_eq!(short.table_bytes(BATCH), TABLE_BYTES);
        assert_eq!(short.table_bytes(BATCH), 4736);
        assert_eq!(short.logits_bytes(BATCH), 32 * 2560 * 4);
        assert_eq!(short.topk_plan_bytes(BATCH), 33 * 8);
        assert_eq!(short.host_tile_bytes(), 3 * SCALARS + TABLE_BYTES);
        assert_eq!(short.host_tile_bytes(), 5120);
        assert_eq!(short.rotary_bytes(), 9472 * 64 * 4);
        assert_eq!((graph_host_bytes(&short, 8), GRAPH_HOST_BYTES), (5248, 5248));
        short.check_arena(1184).unwrap();
        assert!(short.check_arena(1183).is_err() && short.check_arena(1185).is_err());
        for rows in [1024, 2048] {
            assert_eq!(device_meta_combine(rows), 2 * rows * 4 + rows * 37 * 4);
            assert_eq!(device_meta_combine_for(&short, rows), device_meta_combine(rows));
            assert_eq!(device_meta_bytes_for(&short, rows), device_meta_bytes(rows));
        }
    }

    /// The long instance: 4096-page tables, 262,144-entry logits rows and SGLang's [rows + 1, 2]
    /// TopK plan, over an arena of the short region plus the long one.
    #[test]
    fn the_long_geometry_spans_the_whole_arena() {
        let long = C4IndexGeometry::long_with_pool(4096).unwrap();
        assert_eq!(long.kind, C4IndexKind::Long);
        assert_eq!((long.table, long.context, long.arena), (4096, 1 << 20, 1184 + 4096));
        assert_eq!((long.live(), long.logits()), (262_144, 262_144));
        assert_eq!(long.logits(), LONG_C4_ENTRIES);
        assert_eq!(long.logits_bytes(BATCH), 32 << 20);
        assert_eq!(long.table_bytes(BATCH), 512 << 10);
        assert_eq!(long.topk_plan_bytes(BATCH), 33 * 8);
        assert_eq!(long.host_tile_bytes(), 3 * 128 + 128 * 4096);
        assert_eq!(long.rotary_bytes(), 256 << 20);
        assert_eq!((graph_host_bytes(&long, 32), graph_host_bytes(&long, 1)), (512 + (512 << 10), 512 + (16 << 10)));
        long.check_arena(1184 + 4096).unwrap();
        assert!(long.check_arena(1184).is_err() && long.check_arena(1184 + 4097).is_err());
        assert_eq!(C4IndexGeometry::long_with_pool(0).unwrap().arena, 1184);
        assert_eq!(C4IndexGeometry::long(65536).unwrap().arena, 65536);
        assert!(C4IndexGeometry::long(1183).is_err() && C4IndexGeometry::long(65537).is_err());
        assert!(C4IndexGeometry::long_with_pool(usize::MAX).is_err());
        assert_eq!(device_meta_combine_for(&long, 1024), 2 * 1024 * 4 + 1024 * 4096 * 4);
        assert_eq!(device_meta_combine_for(&long, 2048) % 16, 0);
    }

    /// Long spans pass the short context, up to the checkpoint's 1,048,576 positions, and a
    /// long decode takes fewer than 32 rows; the short instance keeps refusing both.
    #[test]
    fn long_spans_pass_the_short_context_and_decode_unpadded() {
        let long = C4IndexGeometry::long_with_pool(4096).unwrap();
        let chunk = [span(0..1024, 524_288, 0)];
        assert!(validate_score_spans(&chunk, 1, true).is_err());
        assert_eq!(validate_score_spans_for(&long, &chunk, 1, true).unwrap(), 1024);
        let last = [span(0..1024, LONG_MAX_CONTEXT - 1024, 0)];
        assert_eq!(validate_score_spans_for(&long, &last, 1, true).unwrap(), 1024);
        let past = [span(0..1024, LONG_MAX_CONTEXT - 1023, 0)];
        assert!(validate_score_spans_for(&long, &past, 1, true).is_err());
        let decode: Vec<_> = (0..3).map(|row| span(row..row + 1, 100_000 + row, row)).collect();
        assert_eq!(validate_score_spans_for(&long, &decode, 3, false).unwrap(), 3);
        assert!(validate_score_spans_for(&C4IndexGeometry::SHORT, &decode, 3, false).is_err());
        let short_decode: Vec<_> = (0..3).map(|row| span(row..row + 1, 5000 + row, row)).collect();
        assert!(validate_score_spans(&short_decode, 3, false).is_err());
        let full: Vec<_> = (0..BATCH).map(|row| span(row..row + 1, 5000, row)).collect();
        assert_eq!(validate_score_spans(&full, BATCH, false).unwrap(), BATCH);
        assert_eq!(validate_score_spans_for(&long, &full, BATCH, false).unwrap(), BATCH);
    }

    /// A long graph score stages the same decode rows as the short one, each table widened
    /// with -1 to 4096 pages; it refuses another owner or the short geometry.
    #[test]
    fn long_graph_metadata_widens_the_short_graph_tables() {
        let prompts = std::array::from_fn::<_, BATCH, _>(|row| {
            [1, 2, 3, 254, 255, 256, 4094, 4095, 4099, 8192, 8195, 9469][row % 12]
        });
        let (pages, plan) = first_decode_rows(&prompts, CONTEXT, 8192);
        let short = GraphMetadata::gather(&pages, plan.id, OWNER).unwrap();
        let long = C4IndexGeometry::long(long_arena_pages(&pages).unwrap()).unwrap();
        let wide = LongGraphMetadata::gather(&pages, plan.id, OWNER, &long).unwrap();
        assert!(LongGraphMetadata::gather(&pages, plan.id, OWNER, &C4IndexGeometry::SHORT).is_err());
        assert!(LongGraphMetadata::gather(&pages, plan.id, OWNER - 1, &long).is_err());
        let (narrow, wide) = (short.parts(), wide.parts());
        assert_eq!((narrow.width, wide.width), (TABLE, LONG_TABLE_PAGES));
        assert_eq!((narrow.positions, narrow.live, narrow.lengths), (wide.positions, wide.live, wide.lengths));
        assert_eq!(wide.table.len(), BATCH * LONG_TABLE_PAGES);
        for row in 0..BATCH {
            let at = row * LONG_TABLE_PAGES;
            assert_eq!(wide.table[at..at + TABLE], narrow.table[row * TABLE..(row + 1) * TABLE]);
            assert!(wide.table[at + TABLE..at + LONG_TABLE_PAGES].iter().all(|&page| page == -1));
        }
    }

    /// An owner with a long resident scores its short requests through the long instance:
    /// the same positions and live counts, each table the short one widened with -1.
    #[test]
    fn long_score_metadata_widens_the_short_tables() {
        let prompts = [1, 255, 4095, 4099, 8195, 9469];
        let (pages, plan) = first_decode_rows(&prompts, CONTEXT, 8192);
        let spans: Vec<_> = pages.dispatched_rows(plan.id).unwrap().map(|(span, _)| span.clone()).collect();
        let long = C4IndexGeometry::long_with_pool(4096).unwrap();
        let short_meta = device_score_meta(&pages, plan.id, &spans).unwrap();
        let long_meta = device_score_meta_for(&long, &pages, plan.id, &spans).unwrap();
        let rows = device_rows();
        assert_eq!(short_meta.len(), device_meta_combine(rows));
        assert_eq!(long_meta.len(), device_meta_combine_for(&long, rows));
        let head = device_meta_table(rows);
        assert_eq!(short_meta[..head], long_meta[..head]);
        let words = |bytes: &[u8]| -> Vec<i32> {
            bytes.chunks_exact(4).map(|word| i32::from_ne_bytes(word.try_into().unwrap())).collect()
        };
        let (short_tables, long_tables) = (words(&short_meta[head..]), words(&long_meta[head..]));
        assert!(short_tables.iter().any(|&page| page >= 0));
        for row in 0..rows {
            assert_eq!(long_tables[row * 4096..row * 4096 + TABLE], short_tables[row * TABLE..(row + 1) * TABLE]);
            assert!(long_tables[row * 4096 + TABLE..(row + 1) * 4096].iter().all(|&page| page == -1));
        }
    }

    /// The long nonpaged indexer's per-call device inputs are views of the staged long score
    /// metadata: a call's rows carry the live counts its DeepGEMM key ends and TopK lengths are
    /// (the span positions' causal counts, 0 past the block), and the table of its last real row
    /// lists exactly the request's pages its gather reads, -1 after them.
    #[test]
    fn nonpaged_calls_read_live_counts_and_the_request_table_from_the_staged_metadata() {
        let prompts = [1, 255, 4095, 4099, 8195, 9469];
        let (pages, plan) = first_decode_rows(&prompts, CONTEXT, 8192);
        let spans: Vec<_> = pages.dispatched_rows(plan.id).unwrap().map(|(span, _)| span.clone()).collect();
        let long = C4IndexGeometry::long_with_pool(4096).unwrap();
        let arena = long_arena_pages(&pages).unwrap();
        let meta = device_score_meta_for(&long, &pages, plan.id, &spans).unwrap();
        let words = |bytes: &[u8]| -> Vec<i32> { bytes.as_chunks::<4>().0.iter().map(|word| i32::from_ne_bytes(*word)).collect() };
        let rows = device_rows();
        let live = words(&meta[device_meta_live(rows)..device_meta_table(rows)]);
        let tables = words(&meta[device_meta_table(rows)..]);
        let block = spans.last().unwrap().tokens.end;
        let calls = nonpaged_long::plan_calls(&spans, block, rows).unwrap();
        assert_eq!(calls.len(), spans.len());
        assert!(calls.iter().any(|call| call.keys > TOPK) && calls.iter().any(|call| call.keys <= TOPK));
        for (call, span) in calls.iter().zip(&spans) {
            let bounds = nonpaged_long::row_bounds(span);
            for (row, &(count, ks, ke)) in call.rows.clone().zip(&bounds) {
                assert_eq!((live[row] as usize, ks, ke), (count, 0, count), "row {row}");
            }
            assert_eq!(live[call.table_row] as usize, call.keys);
            let table = &tables[call.table_row * LONG_TABLE_PAGES..(call.table_row + 1) * LONG_TABLE_PAGES];
            let used = call.keys.div_ceil(PAGE);
            let mut request = vec![-1; LONG_TABLE_PAGES];
            pages.span_pages(plan.id, span.request, span.slot).unwrap().copy_c4_index_table(&mut request).unwrap();
            assert_eq!(table[..used], request[..used]);
            assert!(table[..used].iter().all(|&page| page >= 0 && (page as usize) < arena));
            assert!(table[used..].iter().all(|&page| page == -1));
        }
        assert!(live[block..].iter().all(|&count| count == 0));
    }

    /// The nonpaged score's ranged metadata stages, at the same offsets, exactly the bytes of the
    /// whole long blob that its calls read: every row's position and live count, and the page
    /// table of each call's table row (the span's last real row), ascending; a table row that is
    /// not one real row per span is refused.
    #[test]
    fn nonpaged_meta_ranges_are_the_whole_blob_bytes_its_calls_read() {
        let prompts = [1, 255, 4095, 4099, 8195, 9469];
        let (pages, plan) = first_decode_rows(&prompts, CONTEXT, 8192);
        let spans: Vec<_> = pages.dispatched_rows(plan.id).unwrap().map(|(span, _)| span.clone()).collect();
        let long = C4IndexGeometry::long_with_pool(4096).unwrap();
        let whole = device_score_meta_for(&long, &pages, plan.id, &spans).unwrap();
        let rows = device_rows();
        let block = spans.last().unwrap().tokens.end;
        let calls = nonpaged_long::plan_calls(&spans, block, rows).unwrap();
        let table_rows: Vec<usize> = calls.iter().map(|call| call.table_row).collect();
        let ranges = device_score_meta_ranges_for(&long, &pages, plan.id, &spans, &table_rows).unwrap();
        assert_eq!(ranges.len(), 1 + calls.len());
        assert_eq!(ranges[0], (DEVICE_META_POSITIONS, whole[..device_meta_table(rows)].to_vec()));
        let table_bytes = LONG_TABLE_PAGES * 4;
        let mut end = 0;
        for ((offset, bytes), call) in ranges.iter().zip(std::iter::once(None).chain(calls.iter().map(Some))) {
            assert!(*offset >= end && offset + bytes.len() <= whole.len());
            end = offset + bytes.len();
            assert_eq!(bytes[..], whole[*offset..end]);
            if let Some(call) = call {
                assert_eq!((*offset, bytes.len()), (device_meta_table(rows) + call.table_row * table_bytes, table_bytes));
            }
        }
        let staged: usize = ranges.iter().map(|(_, bytes)| bytes.len()).sum();
        assert!(staged * 100 < whole.len(), "staged {staged} of {}", whole.len());
        let padding = block;
        assert!(device_score_meta_ranges_for(&long, &pages, plan.id, &spans, &[padding]).is_err());
        let twice = [table_rows[0], table_rows[0]];
        assert!(device_score_meta_ranges_for(&long, &pages, plan.id, &spans, &twice).is_err());
    }

    /// Long prefill blocks: at the 8192-row block capacity the nonpaged score's ranges keep the
    /// whole blob's layout (positions and live counts of all 8192 rows, each call's table row at
    /// its offset of the 8192-row layout, inside the C4 score slot of that capacity) and its bytes:
    /// the first long block (8192 rows from position 2048), the block ending at 1M and a 1M tail
    /// beside a short span.
    #[test]
    fn nonpaged_meta_ranges_keep_the_8192_row_layout() {
        use super::super::tests::{long_test_span as span, prepared_long_step};
        let rows = crate::pro_schedule::LONG_VARLEN_PREFILL_ROWS;
        let end = LONG_MAX_CONTEXT;
        let long = C4IndexGeometry::long_with_pool(crate::pro_geometry::long_pool_min_pages(end)).unwrap();
        let table_bytes = LONG_TABLE_PAGES * 4;
        let slot = device_meta_bytes_for(&long, rows);
        for (histories, spans) in [
            (vec![2048], vec![span(0, 0..8192, 2048..10_240)]),
            (vec![end - 8192], vec![span(0, 0..8192, end - 8192..end)]),
            (vec![end - 6000, 300], vec![span(0, 0..6000, end - 6000..end), span(1, 6000..6100, 300..400)]),
        ] {
            let (pages, plan) = prepared_long_step(&histories, spans);
            let spans = &plan.ranks[OWNER].sequences;
            let block = spans.last().unwrap().tokens.end;
            let calls = nonpaged_long::plan_calls(spans, block, rows).unwrap();
            let table_rows: Vec<usize> = calls.iter().map(|call| call.table_row).collect();
            let whole = device_score_meta_for_rows(&long, &pages, plan.id, spans, rows).unwrap();
            assert_eq!(whole.len(), device_meta_combine_for(&long, rows));
            let ranges = device_score_meta_ranges_for_rows(&long, &pages, plan.id, spans, &table_rows, rows).unwrap();
            assert_eq!(ranges.len(), 1 + calls.len());
            assert_eq!(ranges[0], (DEVICE_META_POSITIONS, whole[..device_meta_table(rows)].to_vec()));
            assert_eq!(ranges[0].1.len(), 2 * rows * 4);
            let mut end_offset = 0;
            for (offset, bytes) in &ranges {
                assert!(*offset >= end_offset && offset + bytes.len() <= slot);
                end_offset = offset + bytes.len();
                assert_eq!(bytes[..], whole[*offset..end_offset]);
            }
            for (call, (offset, bytes)) in calls.iter().zip(&ranges[1..]) {
                assert_eq!((*offset, bytes.len()), (device_meta_table(rows) + call.table_row * table_bytes, table_bytes));
            }
            // The 1M calls' table rows are the whole 4096-page table; only one a span is staged.
            let staged: usize = ranges.iter().map(|(_, bytes)| bytes.len()).sum();
            assert_eq!(staged, 2 * rows * 4 + calls.len() * table_bytes);
        }
        // The slot of that capacity holds the whole blob and the combine inputs (about 128 MiB).
        assert_eq!(slot, device_meta_combine_for(&long, rows) + super::super::c4_device::input_bytes(rows));
        assert!(slot > 128 << 20 && slot < 129 << 20);
    }

    /// The resident score metadata slot holds the short layout, or the long one with a long
    /// region; the long layout of a block stays 16-byte aligned and covers the short one.
    #[test]
    fn the_score_metadata_slot_fits_the_instances_it_serves() {
        let long = long_pool_pages().unwrap();
        for rows in [1024, 2048] {
            let expected = if long == 0 {
                device_meta_bytes(rows)
            } else {
                device_meta_bytes_for(&C4IndexGeometry::long_with_pool(long).unwrap(), rows)
            };
            assert_eq!(device_meta_capacity(rows).unwrap(), expected);
            let wide = C4IndexGeometry::long_with_pool(4096).unwrap();
            assert!(device_meta_bytes_for(&wide, rows) > device_meta_bytes(rows));
            assert_eq!(device_meta_combine_for(&wide, rows) % 16, 0);
            assert_eq!(device_meta_bytes_for(&wide, rows) - device_meta_combine_for(&wide, rows),
                       device_meta_bytes(rows) - device_meta_combine(rows));
        }
    }

    fn span(rows: std::ops::Range<usize>, start: usize, slot: usize) -> SequenceSpan {
        SequenceSpan {
            request: RequestId {
                epoch: 1,
                ordinal: slot as u64 + 1,
            },
            slot: SlotId {
                owner: 0,
                index: slot,
                generation: 1,
            },
            positions: start..start + rows.len(),
            tokens: rows,
            sample: false,
        }
    }

    #[test]
    fn raw_topk_blocks_preserve_ragged_span_order_and_stride() {
        let mut spans = [span(0..513, 447, 0), span(513..1024, 7937, 1)];
        assert_eq!(validate_score_spans(&spans, 2, true).unwrap(), 1024);
        assert!(validate_score_spans(&spans, 1, true).is_err());
        assert!(validate_score_spans(&spans, 2, false).is_err());
        let mut selection = RawSelection::new(&spans);
        for block in staging_ranges(1024) {
            let bytes: Vec<_> = block
                .clone()
                .flat_map(|row| {
                    (0..TOPK).flat_map(move |col| ((row * TOPK + col) as i32).to_ne_bytes())
                })
                .collect();
            selection.append(&bytes).unwrap();
        }
        let results = selection.finish().unwrap();
        for (span, rows) in spans.iter().zip(results) {
            let stride = super::super::native_c4_stride(span.positions.end);
            assert_eq!(rows.len(), span.tokens.len() * stride);
            for (row, values) in span.tokens.clone().zip(rows.chunks_exact(stride)) {
                assert_eq!(values[0], (row * TOPK) as i32);
                assert_eq!(values[stride - 1], (row * TOPK + stride - 1) as i32);
            }
        }
        let mut incomplete = RawSelection::new(&spans);
        assert!(incomplete.append(&[0]).is_err());
        incomplete.append(&vec![0; TOPK * 4]).unwrap();
        assert!(incomplete.finish().is_err());
        spans[1].tokens.end += 1;
        spans[1].positions.end += 1;
        assert!(validate_score_spans(&spans, 2, true).is_err());
    }

    #[test]
    fn fused_k_staging_covers_mid_page_and_refuses_cross_block_duplicate() {
        let mut slots: Vec<i64> = (1100..1100 + max_fused_writes_for(1024) as i64).collect();
        assert_eq!(max_fused_writes_for(1024), 287);
        validate_fused_writes(&slots).unwrap();
        assert_eq!(
            staging_ranges(slots.len()).collect::<Vec<_>>(),
            [0..128, 128..256, 256..287]
        );
        slots[256] = slots[2];
        assert!(validate_fused_writes(&slots).is_err());
        slots[256] = 1356;
        slots.push(6000);
        assert!(validate_fused_writes(&slots).is_err());
        let sources = [0..127, 127..205, 205..287];
        let parts = staging_ranges(287)
            .flat_map(|block| {
                sources.iter().enumerate().flat_map(move |(source, rows)| {
                    fused_k_launch_ranges(block.clone(), rows)
                        .map(move |(span, offset)| (source, span, offset))
                })
            })
            .collect::<Vec<_>>();
        assert!(parts.iter().any(|part| *part == (1, 127..128, 0)));
        assert!(parts.iter().any(|part| *part == (1, 128..160, 1)));
        assert!(parts.iter().any(|part| *part == (2, 256..287, 51)));
        let flat: Vec<_> = parts
            .iter()
            .flat_map(|(source, rows, offset)| {
                assert!(rows.len() <= BATCH);
                assert_eq!(rows.start, sources[*source].start + offset);
                rows.clone()
            })
            .collect();
        assert_eq!(flat, (0..287).collect::<Vec<_>>());
    }
}
