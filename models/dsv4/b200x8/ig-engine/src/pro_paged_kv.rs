//! Rank-local ownership for shared packed Pro attention pages.
//!
//! Page IDs are relative to a pool and apply to each layer using that pool's
//! geometry. The executor owns the backing buffers and stream synchronization.

use crate::pro_flashmla_v4::{PoolLayout, FULL_PAGE_TOKENS, SWA_WINDOW};
use crate::pro_geometry::{SHORT_MAX_CONTEXT, SHORT_TABLE_PAGES};
use crate::pro_overlap::DecodeFuture;
use crate::pro_schedule::{
    Phase, RankCompletion, RankLocalStepPlan, RequestId, SequenceSpan, SlotId, StepId, DP_OWNERS,
    MAX_PLANNER_SLOTS_PER_OWNER,
};
use std::{fmt, ops::Range};

const POOLS: [CachePool; 3] = [CachePool::Swa, CachePool::C4, CachePool::C128];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum CachePool {
    Swa,
    C4,
    C128,
}

impl CachePool {
    fn ratio(self) -> usize {
        match self {
            Self::Swa => 1,
            Self::C4 => 4,
            Self::C128 => 128,
        }
    }

    fn page_tokens(self) -> usize {
        FULL_PAGE_TOKENS / self.ratio()
    }

    /// Rows per page of this pool.
    pub(crate) fn page_tokens_public(self) -> usize {
        self.page_tokens()
    }

    fn pages_at(self, cursor: usize) -> usize {
        (cursor / self.ratio()).div_ceil(self.page_tokens())
    }

    /// R2 D-5: pages a book holds at `cursor`. C4 and C128 share one book of
    /// "full" pages, one per 256 positions, allocated with the page's first
    /// position as SGLang's `req_to_token` does; its compressed caches are
    /// addressed by full page id. Never fewer than either pool needs, and
    /// equal at every page boundary (so at max_context).
    fn book_pages(self, cursor: usize) -> usize {
        match self {
            Self::Swa => self.pages_at(cursor),
            Self::C4 | Self::C128 => cursor.div_ceil(FULL_PAGE_TOKENS),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PagedKvError {
    Geometry,
    WrongStep,
    InFlight,
    NotDispatched,
    AlreadyDispatched,
    InvalidSpan,
    SlotIdentity,
    Exhausted(CachePool),
    InvalidCompletion,
    UnmappedRow,
}

impl fmt::Display for PagedKvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Pro packed KV ownership: {self:?}")
    }
}

impl std::error::Error for PagedKvError {}

/// The long prefix cache: an owner refused an eager step whose long-region pages it cannot give
/// even after its tree's eviction. Nothing of the step is staged there; the serving layer drops
/// the step and retracts a request on `owner` (the last one left: ends it), as SGLang's
/// `retract_decode` does when `check_decode_mem` fails, instead of the worker failing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LongRoomShort {
    pub owner: usize,
    /// The step's requests on `owner` that take long-region pages.
    pub requests: Vec<RequestId>,
}

impl fmt::Display for LongRoomShort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "owner {}: the long region cannot hold the step of {} request(s)", self.owner, self.requests.len())
    }
}

impl std::error::Error for LongRoomShort {}

/// The prefix cache's last line of defence for the short region and the SWA pool: an eager step
/// whose pages the free lists lack even after the tree's eviction, including waiting a bounded
/// time for host write-throughs in flight to land (each locks its tree pages until then). The
/// worker refuses the step before staging anything of it; the serving layer discards it and
/// retracts a request on `owner`, as for [`LongRoomShort`], instead of the worker failing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShortRoomShort {
    pub owner: usize,
    /// The step's requests on `owner` that take short-region or SWA pages.
    pub requests: Vec<RequestId>,
}

impl fmt::Display for ShortRoomShort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "owner {}: the short region cannot hold the step of {} request(s)", self.owner, self.requests.len())
    }
}

impl std::error::Error for ShortRoomShort {}

type Result<T> = std::result::Result<T, PagedKvError>;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub owner: usize,
    pub epoch: u64,
    pub slots: usize,
    pub max_context: usize,
    pub prefill_tokens_per_owner: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageCounts {
    pub swa: usize,
    pub c4: usize,
    pub c128: usize,
}

impl PageCounts {
    fn as_array(self) -> [usize; 3] {
        [self.swa, self.c4, self.c128]
    }
}

impl From<[usize; 3]> for PageCounts {
    fn from([swa, c4, c128]: [usize; 3]) -> Self {
        Self { swa, c4, c128 }
    }
}

impl Config {
    /// Enough pages for every resident to reach max_context and one bounded
    /// prefill step per owner. A drained SWA tail uses at most two pages/slot;
    /// one step can add ceil(chunk/page)+one page of rounding per span.
    pub fn page_budget(self) -> Result<PageCounts> {
        if self.owner >= DP_OWNERS
            || self.epoch == 0
            || !(1..=MAX_PLANNER_SLOTS_PER_OWNER).contains(&self.slots)
            || !(128..=16384).contains(&self.max_context)
            || !self.max_context.is_multiple_of(128)
            || !(1..=self.max_context).contains(&self.prefill_tokens_per_owner)
        {
            return Err(PagedKvError::Geometry);
        }
        let swa_transient = self.prefill_tokens_per_owner.div_ceil(FULL_PAGE_TOKENS) + self.slots;
        Ok(PageCounts {
            swa: (2 * self.slots + swa_transient)
                .min(self.slots * CachePool::Swa.pages_at(self.max_context)),
            c4: self.slots * CachePool::C4.book_pages(self.max_context),
            c128: self.slots * CachePool::C128.book_pages(self.max_context),
        })
    }
}

struct Pool {
    /// The short region: what every short-geometry component sees (page ids `0..layout.pages`).
    layout: PoolLayout,
    /// The device arena: the short region and, for C4 / C128 with a long region, its pages after it.
    arena: PoolLayout,
    free: Vec<u32>,
    /// Free pages of the long region (ids from `layout.pages`); empty without one.
    long_free: Vec<u32>,
}

impl Pool {
    fn new(kind: CachePool, pages: usize) -> Self {
        let layout = PoolLayout::new(pages, kind.page_tokens());
        Self {
            layout,
            arena: layout,
            free: (0..pages as u32).rev().collect(),
            long_free: Vec::new(),
        }
    }

    /// Append a long region of `pages` page ids after the short region.
    fn add_long_region(&mut self, kind: CachePool, pages: usize) {
        let short = self.layout.pages as usize;
        self.arena = PoolLayout::new(short + pages, kind.page_tokens());
        self.long_free = (short as u32..(short + pages) as u32).rev().collect();
    }

    /// Return a page to its region's free list.
    fn release(&mut self, page: u32) {
        if page >= self.layout.pages {
            self.long_free.push(page);
        } else {
            self.free.push(page);
        }
    }

    fn is_free(&self, page: u32) -> bool {
        self.free.contains(&page) || self.long_free.contains(&page)
    }

    /// The free list of the short or the long region.
    fn region_free(&mut self, long: bool) -> &mut Vec<u32> {
        if long { &mut self.long_free } else { &mut self.free }
    }

    /// As [`Self::candidate_pages`], from the long region.
    fn candidate_long_pages(&self, skip: usize, count: usize, kind: CachePool) -> Result<Vec<u32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let end = self.long_free.len().checked_sub(skip).ok_or(PagedKvError::Exhausted(kind))?;
        let start = end.checked_sub(count).ok_or(PagedKvError::Exhausted(kind))?;
        Ok(self.long_free[start..end].iter().rev().copied().collect())
    }

    // Assign from the free list without removing anything until the full
    // rank-local reservation passes.
    fn candidate_pages(&self, skip: usize, count: usize, kind: CachePool) -> Result<Vec<u32>> {
        let end = self.free.len() - skip;
        let start = end
            .checked_sub(count)
            .ok_or(PagedKvError::Exhausted(kind))?;
        Ok(self.free[start..end].iter().rev().copied().collect())
    }
}

#[derive(Clone, Default)]
struct PageBook {
    first: usize,
    pages: Vec<u32>,
}

impl PageBook {
    fn end(&self) -> usize {
        self.first + self.pages.len()
    }

    fn get(&self, logical: usize) -> Option<u32> {
        logical
            .checked_sub(self.first)
            .and_then(|index| self.pages.get(index))
            .copied()
    }

    /// Drop the pages before `logical`. A page whose logical index is below
    /// `tree_end` belongs to the prefix-cache tree and is not freed here.
    fn release_before(&mut self, logical: usize, tree_end: usize, free: &mut Vec<u32>) {
        let count = logical.saturating_sub(self.first).min(self.pages.len());
        let first = self.first;
        free.extend(
            self.pages
                .drain(..count)
                .enumerate()
                .filter(|&(index, _)| first + index >= tree_end)
                .map(|(_, page)| page),
        );
        self.first += count;
    }
}

struct Resident {
    request: RequestId,
    cursor: usize,
    books: [PageBook; 3],
    /// Form B: logical pages below `tree[pool]` were borrowed from the
    /// prefix-cache tree at admission. The tree owns them; this request only
    /// reads them, and neither the window release nor retire frees them.
    tree: [usize; 3],
    /// Form B: a logical SWA page to keep past the window (SGLang's early
    /// insert at `swa_branching_seqlen`), and the page once the window moved
    /// past it.
    pin: Option<usize>,
    pinned: Option<(usize, u32)>,
    /// Form B: logical SWA pages whose last four C4 state rows sit in the
    /// page-scoped ring (written by B32 decode or by the snapshot at a page
    /// boundary). Only these boundaries go to the tree with their SWA page.
    state_rows: Vec<usize>,
}

/// Form B: a prefix the tree matched for a new request. `length` is a
/// multiple of 256; `full` holds its shared C4 = C128 pages (one per 256
/// positions) and `swa` the live SWA pages of logical pages
/// `swa_first..length / 256`, which must include the page holding the 128
/// positions before `length` (SGLang's match validator).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdoptedPrefix {
    pub length: usize,
    pub full: Vec<u32>,
    pub swa_first: usize,
    pub swa: Vec<u32>,
}

impl AdoptedPrefix {
    /// The C4 rows an aligned hit restores into the eager compressors:
    /// positions `length - 4 .. length` of the hit's last SWA page, at the
    /// page-scoped raw-ring rows `b32_compression_resume_rows` uses.
    pub(crate) fn c4_restore_rows(&self) -> Vec<CompressionResumeRow> {
        let page = *self.swa.last().expect("an adopted prefix has its last SWA page") as usize;
        b32_live_compression_rows(self.length, 4)
            .map(|position| CompressionResumeRow { position, ring_row: page * B32_C4_RING + position % B32_C4_RING })
            .collect()
    }
}

/// Form B: the pages of a retired request, handed to the cache glue. The
/// paged pool no longer tracks any of them: every page below
/// `tree_full` / `tree_swa` is already the tree's; every other page must be
/// inserted into the tree or returned through [`PagedKv::absorb_tree_frees`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetiredPages {
    pub request: RequestId,
    pub cursor: usize,
    pub full: Vec<u32>,
    pub tree_full: usize,
    pub swa_first: usize,
    pub swa: Vec<u32>,
    pub tree_swa: usize,
    /// The pinned SWA page `(logical, page)`, when the window moved past it.
    pub pinned_swa: Option<(usize, u32)>,
    /// Logical SWA pages whose C4 state rows are page-scoped (see
    /// [`PagedKv::mark_state_rows`]); a boundary without them must not hit.
    pub state_rows: Vec<usize>,
}

/// Form B: a page the tree gives back (eviction, a duplicate at insert, or
/// the unaligned tail at finish). A Full page frees its C4 and C128 page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreePage {
    Full(u32),
    Swa(u32),
}

#[derive(Default)]
struct SlotState {
    generation: u64,
    live: Option<Resident>,
}

#[derive(Clone)]
struct ReservedSpan {
    span: SequenceSpan,
    added: [PageBook; 3],
}

struct Pending {
    id: StepId,
    phase: Option<Phase>,
    spans: Vec<ReservedSpan>,
    dispatched: bool,
    /// R2 D (MTP): one-row views of a verify step, over the same pages:
    /// [the bonus row of every span, the first draft row of every verify
    /// span, ..]; view `k` holds the spans of more than `k` rows (R3 9.38).
    verify: Option<Vec<Vec<ReservedSpan>>>,
    /// Form B: this step's executors leave page-scoped C4 state rows for the
    /// boundaries its spans commit past (see [`PagedKv::set_page_scoped`]).
    page_scoped: bool,
}

impl Pending {
    /// The spans attention reads: a selected verify row view, or the step.
    fn rows(&self, subpass: Option<usize>) -> &[ReservedSpan] {
        match (subpass, &self.verify) {
            (Some(index), Some(views)) => &views[index],
            _ => &self.spans,
        }
    }
}

/// A prospective view over committed pages and this step's reserved pages.
/// Planned writes become readable on-device after they are enqueued in order.
pub struct SpanPages<'a> {
    resident: Option<&'a Resident>,
    reserved: &'a ReservedSpan,
}

/// Raw projections still needed by a future complete compression window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompressionResumeRow {
    pub(crate) position: usize,
    pub(crate) ring_row: usize,
}

/// R2 D-4a-2: compressor state ring rows, SGLang's speculative layout
/// (`get_compress_state_ring_size` with draft tokens: C4 16 rows per SWA
/// page, C128 256 rows per request slot). Its `plan_compress_prefill` keeps
/// `ring - window + 2` trailing positions resident (10 / 130) so a rejected
/// draft never drops a row a later compression reads; ring 8 / 128 would
/// make that pad zero.
pub(crate) const B32_C4_RING: usize = 16;
pub(crate) const B32_C128_RING: usize = 256;

/// Logical positions the pinned decode writes and can subsequently read.
pub(crate) fn b32_live_compression_rows(cursor: usize, ratio: usize) -> Range<usize> {
    let aligned = cursor / ratio * ratio;
    let first = if ratio == 4 { aligned.saturating_sub(4) } else { aligned };
    first..cursor
}

impl SpanPages<'_> {
    /// R2 D-5: logical page `logical`'s shared full page (the C4 = C128 book,
    /// SGLang's full page id) and its SWA page, when the SWA page is live.
    pub(crate) fn full_and_swa_page(&self, logical: usize) -> Result<(u32, Option<u32>)> {
        let page = |pool: CachePool| {
            let index = pool as usize;
            self.resident
                .and_then(|resident| resident.books[index].get(logical))
                .or_else(|| self.reserved.added[index].get(logical))
        };
        Ok((page(CachePool::C4).ok_or(PagedKvError::UnmappedRow)?, page(CachePool::Swa)))
    }

    pub fn slot_index(&self) -> usize {
        self.reserved.span.slot.index
    }

    pub fn writes(&self, pool: CachePool) -> Range<usize> {
        let positions = &self.reserved.span.positions;
        positions.start / pool.ratio()..positions.end / pool.ratio()
    }

    pub fn row_id(&self, pool: CachePool, logical_row: usize) -> Result<i32> {
        let positions = &self.reserved.span.positions;
        let first_row = match pool {
            CachePool::Swa => positions.start.saturating_sub(SWA_WINDOW - 1),
            _ => 0,
        };
        if !(first_row..positions.end / pool.ratio()).contains(&logical_row) {
            return Err(PagedKvError::UnmappedRow);
        }
        let (index, page_tokens) = (pool as usize, pool.page_tokens());
        let logical_page = logical_row / page_tokens;
        let page = self
            .resident
            .and_then(|resident| resident.books[index].get(logical_page))
            .or_else(|| self.reserved.added[index].get(logical_page))
            .ok_or(PagedKvError::UnmappedRow)?;
        Ok((page as usize * page_tokens + logical_row % page_tokens) as i32)
    }

    /// Project the C4 prefix into the parallel indexer's physical page arena.
    /// Its page IDs are shared with the attention C4 arena.
    pub fn copy_c4_index_table(&self, table: &mut [i32]) -> Result<i32> {
        let page_tokens = CachePool::C4.page_tokens();
        let live = self.writes(CachePool::C4).end;
        let used = live.div_ceil(page_tokens);
        if table.is_empty() || table.len() < used {
            return Err(PagedKvError::Geometry);
        }
        table.fill(-1);
        for (logical, page) in table[..used].iter_mut().enumerate() {
            *page = self.row_id(CachePool::C4, logical * page_tokens)? / page_tokens as i32;
        }
        Ok(live as i32)
    }

    /// A resumed C4 row can still read the preceding complete 4-token
    /// window and the current 0..3 committed rows. Offline C128 reads only
    /// the current 0..127 committed rows. Targets use SGLang's raw-ring ABI.
    pub(crate) fn b32_compression_resume_rows(
        &self,
        pool: CachePool,
    ) -> Result<impl ExactSizeIterator<Item = Result<CompressionResumeRow>> + '_> {
        self.b32_compression_rows(pool, self.reserved.span.positions.start)
    }

    /// For a drained graph replay, include the just-written row and retain
    /// exactly the window an eager continuation at span.end will consume.
    #[allow(dead_code)] // The mixed handoff owner consumes this after replay.
    pub(crate) fn b32_compression_commit_rows(
        &self,
        pool: CachePool,
    ) -> Result<impl ExactSizeIterator<Item = Result<CompressionResumeRow>> + '_> {
        self.b32_compression_rows(pool, self.reserved.span.positions.end)
    }

    /// R2 D-3: the window an eager continuation consumes after a drained MTP
    /// verify replay that committed `[start, end)` of its one- or two-row span.
    pub(crate) fn b32_compression_commit_rows_at(
        &self,
        pool: CachePool,
        end: usize,
    ) -> Result<impl ExactSizeIterator<Item = Result<CompressionResumeRow>> + '_> {
        let positions = &self.reserved.span.positions;
        if !(positions.start < end && end <= positions.end) {
            return Err(PagedKvError::InvalidSpan);
        }
        self.b32_compression_rows_width(pool, end, crate::pro_schedule::MTP_VERIFY_LANES)
    }

    fn b32_compression_rows(
        &self,
        pool: CachePool,
        cursor: usize,
    ) -> Result<impl ExactSizeIterator<Item = Result<CompressionResumeRow>> + '_> {
        self.b32_compression_rows_width(pool, cursor, 1)
    }

    fn b32_compression_rows_width(
        &self,
        pool: CachePool,
        cursor: usize,
        max_width: usize,
    ) -> Result<impl ExactSizeIterator<Item = Result<CompressionResumeRow>> + '_> {
        let span = &self.reserved.span;
        let resident = self.resident.as_ref().ok_or(PagedKvError::SlotIdentity)?;
        if resident.request != span.request
            || resident.cursor != span.positions.start
            || !(1..=max_width).contains(&span.positions.len())
        {
            return Err(PagedKvError::InvalidSpan);
        }
        let ratio = pool.ratio();
        if pool == CachePool::Swa {
            return Err(PagedKvError::Geometry);
        }
        Ok(b32_live_compression_rows(cursor, ratio).map(move |position| {
            let ring_row = match pool {
                CachePool::C4 => {
                    let swa = usize::try_from(self.row_id(CachePool::Swa, position)?)
                        .map_err(|_| PagedKvError::UnmappedRow)?;
                    swa / FULL_PAGE_TOKENS * B32_C4_RING + position % B32_C4_RING
                }
                CachePool::C128 => span.slot.index * B32_C128_RING + position % B32_C128_RING,
                CachePool::Swa => unreachable!("SWA has no compressor"),
            };
            Ok(CompressionResumeRow { position, ring_row })
        }))
    }

    /// Newest first, for a query that belongs to this reserved span.
    pub fn swa_window(&self, query_position: usize) -> Result<Vec<i32>> {
        if !self.reserved.span.positions.contains(&query_position) {
            return Err(PagedKvError::UnmappedRow);
        }
        let first = query_position.saturating_sub(SWA_WINDOW - 1);
        (first..=query_position)
            .rev()
            .map(|row| self.row_id(CachePool::Swa, row))
            .collect()
    }

    /// Copy one reserved M1 decode row into stable-address graph staging.
    /// The compact SWA row contains position, first logical page, and up to
    /// two physical pages. C128 stores the complete causal compressed prefix.
    pub fn copy_decode_graph_metadata(
        &self,
        swa: &mut [i32; 4],
        c128_table: &mut [i32],
    ) -> Result<()> {
        let row = self.swa_decode_graph_row()?;
        let c128 = CachePool::C128;
        let c128_page_tokens = c128.page_tokens();
        let used = self.writes(c128).end.div_ceil(c128_page_tokens);
        if c128_table.is_empty() || c128_table.len() < used || c128_table.len() > 64 {
            return Err(PagedKvError::Geometry);
        }
        c128_table.fill(-1);
        for (logical, page) in c128_table[..used].iter_mut().enumerate() {
            *page = self.row_id(c128, logical * c128_page_tokens)? / c128_page_tokens as i32;
        }
        *swa = row;
        Ok(())
    }

    /// Compact newest-first SWA metadata shared by SWA-only and C128 graphs.
    pub(crate) fn swa_decode_graph_row(&self) -> Result<[i32; 4]> {
        let positions = &self.reserved.span.positions;
        if positions.len() != 1 {
            return Err(PagedKvError::InvalidSpan);
        }
        let position = positions.start;
        let first = position.saturating_sub(SWA_WINDOW - 1);
        let first_page = first / FULL_PAGE_TOKENS;
        let last_page = position / FULL_PAGE_TOKENS;
        let mut row = [position as i32, first_page as i32, -1, -1];
        let page_tokens = FULL_PAGE_TOKENS as i32;
        row[2] = self.row_id(CachePool::Swa, first)? / page_tokens;
        if first_page != last_page {
            row[3] = self.row_id(CachePool::Swa, position)? / page_tokens;
        }
        Ok(row)
    }
}

struct DecodeReadback {
    step: StepId,
    spans: Vec<SequenceSpan>,
}

pub struct PagedKv {
    config: Config,
    slots: Vec<SlotState>,
    pools: [Pool; 3],
    last_ordinal: u64,
    pending: Option<Pending>,
    decode_readback: Option<DecodeReadback>,
    b32_padding_swa_page: Option<u32>,
    /// R2 D (MTP): the verify row view attention currently reads.
    subpass: std::cell::Cell<Option<usize>>,
    /// Form B: the worker keeps a prefix-cache tree over these pages.
    prefix_cache: bool,
    /// Form B: SWA pins of requests that are not resident yet.
    pins: Vec<(RequestId, usize)>,
    /// Form B: SWA pages taken back from residents under pressure.
    extra_reclaims: u64,
    /// Book pages of the C4 / C128 long region (`crate::pro_geometry`); 0 admits no long request.
    long_pages: usize,
    /// The long prefix cache ([`Self::with_long_prefix_cache`]): the tree takes long requests'
    /// long-region pages too.
    long_tree: bool,
}

impl PagedKv {
    /// R2 D (MTP): attention of a verify step runs as two one-row-per-slot
    /// passes, first the bonus rows (positions p), then the draft rows (p+1).
    /// Commits and validation keep using the reserved two-row spans.
    /// The verify row view attention currently reads, if any.
    pub fn verify_subpass(&self) -> Option<usize> {
        self.subpass.get()
    }

    pub fn select_verify_subpass(&self, step: StepId, subpass: Option<usize>) -> Result<()> {
        let pending = self.pending(step)?;
        if subpass.is_some_and(|index| pending.verify.as_ref().is_none_or(|views| index >= views.len())) {
            return Err(PagedKvError::InvalidSpan);
        }
        self.subpass.set(subpass);
        Ok(())
    }

    pub fn new(config: Config) -> Result<Self> {
        Self::with_capacity(config, config.page_budget()?)
    }

    /// Use smaller arenas when supplied by a device memory budget. Prepare can
    /// return Exhausted without publishing slots or consuming any pages.
    pub fn with_capacity(config: Config, capacity: PageCounts) -> Result<Self> {
        let bounded = config.page_budget()?.as_array();
        let pages = capacity.as_array();
        if pages
            .iter()
            .zip(bounded)
            .any(|(&count, max)| count == 0 || count > max)
        {
            return Err(PagedKvError::Geometry);
        }
        Ok(Self {
            config,
            slots: (0..config.slots).map(|_| SlotState::default()).collect(),
            pools: std::array::from_fn(|index| Pool::new(POOLS[index], pages[index])),
            last_ordinal: 0,
            pending: None,
            decode_readback: None,
            b32_padding_swa_page: None,
            subpass: std::cell::Cell::new(None),
            prefix_cache: false,
            pins: Vec::new(),
            extra_reclaims: 0,
            long_pages: 0,
            long_tree: false,
        })
    }

    /// Long geometry (`crate::pro_geometry`): append a long region of `pages` C4 / C128 book
    /// pages after the short region. A request past the short context takes its first
    /// [`SHORT_TABLE_PAGES`] logical book pages from the short region, as every request does,
    /// and the rest from the long region, so page ids from the short region's end on appear in
    /// long requests' books only. The short region, [`Self::layout`] and the SWA pool do not
    /// change; [`Self::arena_layout`] covers both regions. Needs the short geometry's budget
    /// (32 slots of the short context). The planner admits long requests only while their
    /// reservations fit the region; the pool itself only refuses (Exhausted) past it.
    pub fn with_long_region(mut self, pages: usize) -> Result<Self> {
        if pages == 0 {
            return Ok(self);
        }
        if self.long_pages != 0 || self.pending.is_some() || self.last_ordinal != 0
            || self.config.slots != crate::pro_geometry::SHORT_SLOTS
            || self.config.max_context != SHORT_MAX_CONTEXT
            || self.pools[CachePool::C4 as usize].layout.pages as usize != crate::pro_geometry::SHORT_BOOK_PAGES
            || crate::pro_geometry::SHORT_BOOK_PAGES + pages > u32::MAX as usize
        {
            return Err(PagedKvError::Geometry);
        }
        for pool in [CachePool::C4, CachePool::C128] {
            self.pools[pool as usize].add_long_region(pool, pages);
        }
        self.long_pages = pages;
        Ok(self)
    }

    /// Book pages of the long region (0 without one).
    pub fn long_pages(&self) -> usize {
        self.long_pages
    }

    /// Free book pages of the long region.
    pub fn long_available(&self) -> usize {
        self.pools[CachePool::C4 as usize].long_free.len()
    }

    /// The device arena of `pool`: the short region plus, for C4 / C128, the long region
    /// (equal to [`Self::layout`] without one). Device buffers are allocated from it, and the
    /// long-geometry components read through it.
    pub fn arena_layout(&self, pool: CachePool) -> PoolLayout {
        self.pools[pool as usize].arena
    }

    /// Pages of `pool`'s short region (what [`Self::layout`] covers).
    pub fn short_region_pages(&self, pool: CachePool) -> usize {
        self.pools[pool as usize].layout.pages as usize
    }

    /// Book pages a prefix-cache tree may hold of one request: the short region's share with a long
    /// region, unless the long prefix cache lets it hold the whole book.
    fn tree_book_pages(&self) -> usize {
        if self.long_pages > 0 && !self.long_tree { SHORT_TABLE_PAGES } else { usize::MAX }
    }

    /// The longest prefix [`Self::adopt`] takes (exclusive): the configured context, or with the
    /// long prefix cache the long one. A tree match stays below it (the prefix cache's
    /// `adoptable_hit`).
    pub fn adopt_limit(&self) -> usize {
        if self.long_tree { self.max_positions() } else { self.config.max_context }
    }

    /// The furthest position a span may reach: the short context, or the long one with a long region.
    fn max_positions(&self) -> usize {
        if self.long_pages > 0 { crate::pro_geometry::LONG_MAX_CONTEXT } else { self.config.max_context }
    }

    /// How many of `count` new book pages from logical page `existing` on come from the short
    /// region (the rest from the long region): every C4 / C128 book page below
    /// [`SHORT_TABLE_PAGES`] is a short one, SWA pages always are.
    fn short_share(&self, pool: CachePool, existing: usize, count: usize) -> usize {
        if self.long_pages == 0 || pool == CachePool::Swa {
            return count;
        }
        count.min(SHORT_TABLE_PAGES.saturating_sub(existing))
    }

    /// Form B: keep SWA pages as SGLang does for a prefix-cache tree
    /// (`floor256(cursor - 1 - 256)` onward, one page more than the decode
    /// window needs, so a finished request still holds the page before its
    /// last 256 boundary). The pool keeps its size (the frozen FlashMLA
    /// bridges admit at most 160 SWA pages): that extra page, and a pinned
    /// branch-point page, are kept on a best-effort basis and taken back when
    /// a step would otherwise find no SWA page ([`Self::reclaim_extra_swa`]);
    /// a boundary that loses its page only stops being matchable. Call before
    /// any step.
    pub fn with_prefix_cache(mut self) -> Result<Self> {
        if self.prefix_cache || self.pending.is_some() || self.last_ordinal != 0 {
            return Err(PagedKvError::Geometry);
        }
        self.prefix_cache = true;
        Ok(self)
    }

    /// The long prefix cache: with the prefix cache and a long region, the tree keeps a long
    /// request's whole page book (its long-region pages included) at its checkpoint and finish,
    /// and a hit up to the long context is adopted, its pages past the short region's share
    /// staying long-region pages of the adopting request's book. The tree's long-region pages
    /// are evicted on demand ([`Self::long_shortfall`]). The pools and their layouts do not
    /// change. Call after [`Self::with_long_region`] and [`Self::with_prefix_cache`], before
    /// any step.
    pub fn with_long_prefix_cache(mut self) -> Result<Self> {
        if !self.prefix_cache || self.long_pages == 0 || self.long_tree || self.pending.is_some() || self.last_ordinal != 0 {
            return Err(PagedKvError::Geometry);
        }
        self.long_tree = true;
        Ok(self)
    }

    /// Whether the tree takes long-region pages ([`Self::with_long_prefix_cache`]).
    pub fn long_prefix_cache(&self) -> bool {
        self.long_tree
    }

    /// Form B: take back every resident's SWA pages the decode window does not
    /// read (the extra page SGLang's rule keeps, and a pinned branch-point
    /// page). Neither a prepared nor an in-flight step reads or writes them:
    /// attention reads the window and the compressor writes the current page.
    /// Returns the pages freed.
    pub fn reclaim_extra_swa(&mut self) -> usize {
        let mut freed = 0;
        let swa = &mut self.pools[CachePool::Swa as usize].free;
        for resident in self.slots.iter_mut().filter_map(|slot| slot.live.as_mut()) {
            let before = swa.len();
            let first_live_page = resident.cursor.saturating_sub(SWA_WINDOW) / FULL_PAGE_TOKENS;
            let tree_end = resident.tree[CachePool::Swa as usize];
            resident.books[CachePool::Swa as usize].release_before(first_live_page, tree_end, swa);
            if let Some((_, page)) = resident.pinned.take() {
                swa.push(page);
            }
            resident.pin = None;
            freed += swa.len() - before;
        }
        self.extra_reclaims += freed as u64;
        freed
    }

    /// Form B: SWA pages taken back by [`Self::reclaim_extra_swa`] so far.
    pub fn extra_reclaims(&self) -> u64 {
        self.extra_reclaims
    }

    /// Form B: the pages the free lists must still gain so every resident,
    /// plus `fresh` requests about to start, can grow to the full context and
    /// one bounded step fits, with nothing taken from a prefix-cache tree
    /// (the pool budget of [`Config::page_budget`], counted for the live
    /// slots only). The tree evicts this much before a step is prepared. These are the short
    /// region's and the SWA pool's; the long region's is [`Self::long_shortfall`].
    pub fn reserve_shortfall(&self, fresh: usize) -> PageCounts {
        let residents: Vec<&Resident> = self.slots.iter().filter_map(|slot| slot.live.as_ref()).collect();
        let live = residents.len() + fresh;
        let full_pages = CachePool::C4.book_pages(self.config.max_context);
        let full_need: usize = residents.iter()
            .map(|resident| full_pages.saturating_sub(resident.books[CachePool::C4 as usize].end()))
            .sum::<usize>() + fresh * full_pages;
        let swa_held: usize = residents.iter()
            .map(|resident| resident.books[CachePool::Swa as usize].pages.len() + usize::from(resident.pinned.is_some()))
            .sum();
        let swa_budget = 3 * live + self.config.prefill_tokens_per_owner.div_ceil(FULL_PAGE_TOKENS);
        let free = self.available();
        PageCounts {
            swa: swa_budget.saturating_sub(swa_held).saturating_sub(free.swa),
            c4: full_need.saturating_sub(free.c4),
            c128: full_need.saturating_sub(free.c128),
        }
    }

    /// The long prefix cache: the tree's long-region pages to evict before the step of `spans`
    /// (this owner's) is prepared, so that neither it nor the steps of a live episode after it
    /// (no eviction runs inside one) find the long region held by the tree. Every resident may
    /// reach its next span's end or cursor plus the planner's in-flight margin and one
    /// episode's rows ([`crate::pro_geometry::LONG_EPISODE_ROWS`]); a span that opens a slot
    /// cold, its end plus the same. The free list's shortfall against that, at most the long
    /// pages the tree holds ([`Self::long_tree_pages`]): the planner keeps the residents' own
    /// pages within the region (by its own, request-capped reach), so the rest is never the
    /// tree's to give and asks for no eviction. 0 without the long prefix cache.
    pub fn long_shortfall(&self, spans: &[SequenceSpan]) -> usize {
        if !self.long_tree {
            return 0;
        }
        let horizon = crate::pro_geometry::LONG_LEDGER_MARGIN + crate::pro_geometry::LONG_EPISODE_ROWS;
        let mut need = 0;
        for (index, state) in self.slots.iter().enumerate() {
            let Some(resident) = state.live.as_ref() else { continue };
            let end = spans.iter()
                .filter(|span| span.slot.index == index && span.request == resident.request)
                .map(|span| span.positions.end)
                .fold(resident.cursor, usize::max);
            let held = resident.books[CachePool::C4 as usize].end().saturating_sub(SHORT_TABLE_PAGES);
            need += crate::pro_geometry::long_pages_at(end.saturating_add(horizon)).saturating_sub(held);
        }
        for span in spans {
            let resident = self.slots.get(span.slot.index).and_then(|state| state.live.as_ref());
            if resident.is_none_or(|resident| resident.request != span.request) {
                need += crate::pro_geometry::long_pages_at(span.positions.end.saturating_add(horizon));
            }
        }
        match need.saturating_sub(self.long_available()) {
            0 => 0,
            short => short.min(self.long_tree_pages()),
        }
    }

    /// The long prefix cache: long-region pages neither free nor in a resident's book nor taken by
    /// the step in flight (a page an adopted prefix shares counts once), the tree's; 0 without the
    /// long prefix cache.
    pub fn long_tree_pages(&self) -> usize {
        if !self.long_tree {
            return 0;
        }
        let short = self.short_region_pages(CachePool::C4) as u32;
        let pending = self.pending.iter().flat_map(|pending| &pending.spans)
            .flat_map(|entry| entry.added[CachePool::C4 as usize].pages.iter().copied());
        let held: std::collections::HashSet<u32> = self.slots.iter()
            .filter_map(|state| state.live.as_ref())
            .flat_map(|resident| resident.books[CachePool::C4 as usize].pages.iter().copied())
            .chain(pending)
            .filter(|&page| page >= short)
            .collect();
        (self.long_pages - self.long_available()).saturating_sub(held.len())
    }

    /// Long-region pages a C4 book of `held` pages takes to reach `required` pages (0 when it
    /// holds them): the new pages past the short table.
    fn long_share(&self, held: usize, required: usize) -> usize {
        let count = required.saturating_sub(held);
        count - self.short_share(CachePool::C4, held, count)
    }

    /// Long-region pages the step of `spans` (this owner's) takes from the long free list, as
    /// `prepare` assigns them: a resident's span from its book's end, a span opening a slot from
    /// the `adopted` pages its prefix-cache hit brings (0 for a cold one). 0 without a long region.
    pub fn long_step_need(&self, spans: &[SequenceSpan], adopted: impl Fn(&SequenceSpan) -> usize) -> usize {
        if self.long_pages == 0 {
            return 0;
        }
        spans.iter().map(|span| {
            let held = self.slots.get(span.slot.index)
                .and_then(|state| state.live.as_ref())
                .filter(|resident| resident.request == span.request)
                .map_or_else(|| adopted(span), |resident| resident.books[CachePool::C4 as usize].end());
            self.long_share(held, CachePool::C4.book_pages(span.positions.end))
        }).sum()
    }

    /// Short-region and SWA pages the step of `spans` (this owner's) takes from the free lists,
    /// as `prepare` assigns them: a resident's span from its books' ends, a span opening a slot
    /// from the `adopted` pages its prefix-cache hit brings (0 for a cold one). C4 and C128 draw
    /// the same count.
    pub fn short_step_need(&self, spans: &[SequenceSpan], adopted: impl Fn(&SequenceSpan) -> usize) -> PageCounts {
        let mut need = [0usize; 3];
        for span in spans {
            let resident = self.slots.get(span.slot.index)
                .and_then(|state| state.live.as_ref())
                .filter(|resident| resident.request == span.request);
            for pool in POOLS {
                let held = resident.map_or_else(|| adopted(span), |resident| resident.books[pool as usize].end());
                let count = pool.book_pages(span.positions.end).saturating_sub(held);
                need[pool as usize] += self.short_share(pool, held, count);
            }
        }
        need.into()
    }

    /// Long-region pages every resident takes from the long free list when it advances `width`
    /// more positions past its furthest one (its cursor, or its span's end in the step in flight,
    /// whose pages it holds already). 0 without a long region.
    pub fn long_growth_need(&self, width: usize) -> usize {
        if self.long_pages == 0 {
            return 0;
        }
        let c4 = CachePool::C4 as usize;
        let limit = self.max_positions();
        let in_flight = |index: usize, request: RequestId| self.pending.iter()
            .flat_map(|pending| &pending.spans)
            .find(|entry| entry.span.slot.index == index && entry.span.request == request);
        let mut need = 0;
        for (index, state) in self.slots.iter().enumerate() {
            let Some(resident) = state.live.as_ref() else { continue };
            let (end, held) = match in_flight(index, resident.request) {
                Some(entry) => (entry.span.positions.end.max(resident.cursor), entry.added[c4].end()),
                None => (resident.cursor, resident.books[c4].end()),
            };
            need += self.long_share(held, CachePool::C4.book_pages(end.saturating_add(width).min(limit)));
        }
        // A span of the step in flight that opens its slot holds its pages in that step only.
        for entry in self.pending.iter().flat_map(|pending| &pending.spans) {
            let opened = self.slots.get(entry.span.slot.index).and_then(|state| state.live.as_ref())
                .is_none_or(|resident| resident.request != entry.span.request);
            if opened {
                let end = entry.span.positions.end.saturating_add(width).min(limit);
                need += self.long_share(entry.added[c4].end(), CachePool::C4.book_pages(end));
            }
        }
        need
    }

    /// The long prefix cache: what the tree must give for the long free list to hold `need`
    /// pages, at most its long pages ([`Self::long_tree_pages`]); 0 without the long prefix cache.
    pub fn long_tree_shortfall(&self, need: usize) -> usize {
        match need.saturating_sub(self.long_available()) {
            0 => 0,
            short => short.min(self.long_tree_pages()),
        }
    }

    pub fn prefix_cache(&self) -> bool {
        self.prefix_cache
    }

    /// Form B: keep `request`'s SWA page `logical` until it retires, so the
    /// tree can insert the window at a branch point that the request's
    /// decode would otherwise free first. Register before the first prefill.
    pub fn pin_swa_page(&mut self, request: RequestId, logical: usize) -> Result<()> {
        if !self.prefix_cache {
            return Err(PagedKvError::Geometry);
        }
        if let Some(live) = self.slots.iter_mut().filter_map(|slot| slot.live.as_mut()).find(|live| live.request == request) {
            if live.pin.is_some() || live.pinned.is_some() || logical < live.books[CachePool::Swa as usize].first {
                return Err(PagedKvError::InvalidSpan);
            }
            live.pin = Some(logical);
            return Ok(());
        }
        if self.pins.iter().any(|(pinned, _)| *pinned == request) {
            return Err(PagedKvError::InvalidSpan);
        }
        self.pins.push((request, logical));
        Ok(())
    }

    /// Form B: the C4 state rows of `request`'s logical SWA page `logical`
    /// (positions `256 * logical + 252 ..= 256 * logical + 255`) are now in the
    /// page-scoped ring, so its boundary `256 * (logical + 1)` may hit.
    pub fn mark_state_rows(&mut self, request: RequestId, logical: usize) -> Result<()> {
        if !self.prefix_cache {
            return Err(PagedKvError::Geometry);
        }
        let live = self.slots.iter_mut().filter_map(|slot| slot.live.as_mut()).find(|live| live.request == request)
            .ok_or(PagedKvError::SlotIdentity)?;
        if live.cursor < (logical + 1) * FULL_PAGE_TOKENS {
            return Err(PagedKvError::InvalidSpan);
        }
        if !live.state_rows.contains(&logical) {
            live.state_rows.push(logical);
        }
        Ok(())
    }

    /// Form B: the prepared `step` leaves page-scoped C4 state rows for every
    /// 256 boundary its spans commit past: a B32 graph writes the raw ring
    /// for every position, and an eager append writes it for the boundaries
    /// it was armed with. The full 8192-row prefill (one `0..8192` span)
    /// hands only its last four rows to the ring, so it marks boundary 8192
    /// alone. Commit then records the pages ([`Self::mark_state_rows`]).
    pub(crate) fn set_page_scoped(&mut self, step: StepId) -> Result<()> {
        if !self.prefix_cache {
            return Err(PagedKvError::Geometry);
        }
        let pending = self.pending.as_mut().filter(|pending| pending.id == step).ok_or(PagedKvError::WrongStep)?;
        pending.page_scoped = true;
        Ok(())
    }

    /// Form B: the boundaries a committed span `start..end` leaves page-scoped.
    fn page_scoped_pages(start: usize, end: usize) -> Vec<usize> {
        if (start, end) == (0, crate::pro_schedule::FULL_PREFILL_PROMPT) {
            return vec![end / FULL_PAGE_TOKENS - 1];
        }
        (start / FULL_PAGE_TOKENS + 1..=end / FULL_PAGE_TOKENS)
            .filter(|&boundary| boundary * FULL_PAGE_TOKENS > start)
            .map(|boundary| boundary - 1)
            .collect()
    }

    /// Form B: forget the pin of a request that leaves before it runs.
    pub fn drop_pin(&mut self, request: RequestId) {
        self.take_pin(request);
    }

    /// Form B: the branch-point pins of requests not resident yet ([`Self::pin_swa_page`]).
    pub fn waiting_pins(&self) -> usize {
        self.pins.len()
    }

    /// Whether `request` is resident in one of the slots (a step of it was prepared here).
    pub fn resident(&self, request: RequestId) -> bool {
        self.slots.iter().any(|state| state.live.as_ref().is_some_and(|live| live.request == request))
    }

    fn take_pin(&mut self, request: RequestId) -> Option<usize> {
        let index = self.pins.iter().position(|(pinned, _)| *pinned == request)?;
        Some(self.pins.swap_remove(index).1)
    }

    /// Form B: install a tree prefix as a new generation's resident at
    /// cursor `prefix.length`, so its first prefill span starts there. The
    /// tree keeps ownership of every adopted page. With the long prefix cache
    /// a prefix may pass the short context: its first [`SHORT_TABLE_PAGES`]
    /// pages are short-region pages and the rest long-region ones, as in the
    /// book of the request that wrote them.
    pub fn adopt(&mut self, request: RequestId, slot: SlotId, prefix: &AdoptedPrefix) -> Result<()> {
        if !self.prefix_cache {
            return Err(PagedKvError::Geometry);
        }
        if self.pending.is_some() || self.decode_readback.is_some() {
            return Err(PagedKvError::InFlight);
        }
        let pages = prefix.length / FULL_PAGE_TOKENS;
        let short_pages = self.short_region_pages(CachePool::C4) as u32;
        if prefix.length == 0
            || !prefix.length.is_multiple_of(FULL_PAGE_TOKENS)
            || prefix.length >= self.adopt_limit()
            || prefix.full.len() != pages
            || prefix.swa.is_empty()
            || prefix.swa_first + prefix.swa.len() != pages
            || (self.long_tree && prefix.full.iter().enumerate()
                .any(|(logical, &page)| (logical < SHORT_TABLE_PAGES) != (page < short_pages)))
        {
            return Err(PagedKvError::InvalidSpan);
        }
        if slot.owner != self.config.owner
            || request.epoch != self.config.epoch
            || request.ordinal == 0
            || self.slots.iter().any(|other| other.live.as_ref().is_some_and(|live| live.request == request))
        {
            return Err(PagedKvError::SlotIdentity);
        }
        let state = self.slots.get_mut(slot.index).ok_or(PagedKvError::SlotIdentity)?;
        if state.live.is_some() || slot.generation <= state.generation {
            return Err(PagedKvError::SlotIdentity);
        }
        let full = PageBook { first: 0, pages: prefix.full.clone() };
        state.generation = slot.generation;
        state.live = Some(Resident {
            request,
            cursor: prefix.length,
            books: [PageBook { first: prefix.swa_first, pages: prefix.swa.clone() }, full.clone(), full],
            tree: [pages; 3],
            pin: None,
            pinned: None,
            state_rows: Vec::new(),
        });
        let pin = self.take_pin(request);
        self.slots[slot.index].live.as_mut().expect("just adopted").pin = pin;
        Ok(())
    }

    /// The generation slot `index` last took (0 before its first), `None` past the slots.
    pub fn slot_generation(&self, index: usize) -> Option<u64> {
        self.slots.get(index).map(|state| state.generation)
    }

    /// Form B: undo [`Self::adopt`] of `request` at `slot` when the step that adopted it is
    /// discarded before it ran (nothing in flight): the slot goes back to `generation` with no
    /// resident, the adopted pages stay the tree's and the request's branch-point pin waits for
    /// its next adoption again. Whether it found that adoption, unmoved.
    pub fn unadopt(&mut self, request: RequestId, slot: SlotId, generation: u64) -> Result<()> {
        if self.pending.is_some() || self.decode_readback.is_some() {
            return Err(PagedKvError::InFlight);
        }
        let state = self.slots.get_mut(slot.index).ok_or(PagedKvError::SlotIdentity)?;
        let unmoved = state.live.as_ref().is_some_and(|live| live.request == request
            && live.cursor == live.tree[CachePool::C4 as usize] * FULL_PAGE_TOKENS
            && live.books[CachePool::C4 as usize].end() == live.tree[CachePool::C4 as usize]
            && live.state_rows.is_empty());
        if slot.owner != self.config.owner || state.generation != slot.generation || generation >= slot.generation
            || !unmoved
        {
            return Err(PagedKvError::SlotIdentity);
        }
        let live = state.live.take().expect("checked resident");
        state.generation = generation;
        if let Some(pin) = live.pin {
            self.pins.push((request, pin));
        }
        Ok(())
    }

    /// Form B: retire an exact generation and hand all of its pages to the
    /// cache glue instead of the free lists (see [`RetiredPages`]).
    pub fn retire_to_tree(&mut self, request: RequestId, slot: SlotId) -> Result<RetiredPages> {
        if !self.prefix_cache {
            return Err(PagedKvError::Geometry);
        }
        let resident = self.take_resident(request, slot)?;
        let [swa, mut c4, c128] = resident.books;
        if (c4.first, &c4.pages) != (c128.first, &c128.pages) || c4.first != 0 {
            return Err(PagedKvError::Geometry);
        }
        // Long geometry: the long-region pages go straight back to their free lists; the tree
        // gets the short-region view (see `checkpoint_pages`). The long prefix cache hands the
        // tree the whole book.
        if c4.pages.len() > self.tree_book_pages() {
            for page in c4.pages.split_off(self.tree_book_pages()).into_iter().rev() {
                self.pools[CachePool::C4 as usize].release(page);
                self.pools[CachePool::C128 as usize].release(page);
            }
        }
        Ok(RetiredPages {
            request,
            cursor: resident.cursor,
            full: c4.pages,
            tree_full: resident.tree[CachePool::C4 as usize],
            swa_first: swa.first,
            swa: swa.pages,
            tree_swa: resident.tree[CachePool::Swa as usize],
            pinned_swa: resident.pinned,
            state_rows: resident.state_rows,
        })
    }

    /// Form B (SGLang `checkpoint_kv_cache`): the pages of the resident
    /// `request` as [`Self::retire_to_tree`] would hand them over, leaving it
    /// resident, with its slot and whether it holds a branch-point pin.
    /// `None` when the request is not resident. Call at a step boundary.
    pub fn checkpoint_pages(&self, request: RequestId) -> Result<Option<(SlotId, RetiredPages, bool)>> {
        if !self.prefix_cache {
            return Err(PagedKvError::Geometry);
        }
        if self.pending.is_some() || self.decode_readback.is_some() {
            return Err(PagedKvError::InFlight);
        }
        let Some((index, state)) = self.slots.iter().enumerate()
            .find(|(_, state)| state.live.as_ref().is_some_and(|live| live.request == request)) else {
            return Ok(None);
        };
        let resident = state.live.as_ref().expect("found live");
        let [swa, c4, c128] = &resident.books;
        if (c4.first, &c4.pages) != (c128.first, &c128.pages) || c4.first != 0 {
            return Err(PagedKvError::Geometry);
        }
        let slot = SlotId { owner: self.config.owner, index, generation: state.generation };
        Ok(Some((slot, RetiredPages {
            request,
            cursor: resident.cursor,
            // Long geometry: the tree takes short-region pages only (its hits serve short
            // requests too), so a long request's view stops at the short context; with the long
            // prefix cache it takes the whole book.
            full: c4.pages[..c4.pages.len().min(self.tree_book_pages())].to_vec(),
            tree_full: resident.tree[CachePool::C4 as usize],
            swa_first: swa.first,
            swa: swa.pages.clone(),
            tree_swa: resident.tree[CachePool::Swa as usize],
            pinned_swa: resident.pinned,
            state_rows: resident.state_rows.clone(),
        }, resident.pin.is_some() || resident.pinned.is_some())))
    }

    /// Form B: after a checkpoint the tree owns the request's first
    /// `full.len()` Full pages (`full`, the tree's own where it held them
    /// already) and its SWA pages below logical `swa_tree_end`; `swa_rebind`
    /// names the logical SWA pages whose page is now the tree's. The request
    /// keeps reading them; neither its window release nor its retirement frees
    /// them. Call at a step boundary.
    pub fn commit_checkpoint(
        &mut self, request: RequestId, slot: SlotId, full: &[u32], swa_tree_end: usize, swa_rebind: &[(usize, u32)],
    ) -> Result<()> {
        if self.pending.is_some() || self.decode_readback.is_some() {
            return Err(PagedKvError::InFlight);
        }
        let state = self.slots.get_mut(slot.index).ok_or(PagedKvError::SlotIdentity)?;
        let resident = state.live.as_mut().filter(|live| live.request == request && slot.generation == state.generation)
            .ok_or(PagedKvError::SlotIdentity)?;
        let n = full.len();
        if n * FULL_PAGE_TOKENS > resident.cursor || n < resident.tree[CachePool::C4 as usize]
            || resident.books[CachePool::C4 as usize].pages.len() < n
        {
            return Err(PagedKvError::InvalidSpan);
        }
        for pool in [CachePool::C4, CachePool::C128] {
            resident.books[pool as usize].pages[..n].copy_from_slice(full);
            resident.tree[pool as usize] = n;
        }
        let swa = &mut resident.books[CachePool::Swa as usize];
        for &(logical, page) in swa_rebind {
            let at = logical.checked_sub(swa.first).filter(|&at| at < swa.pages.len()).ok_or(PagedKvError::InvalidSpan)?;
            swa.pages[at] = page;
        }
        let tree_swa = &mut resident.tree[CachePool::Swa as usize];
        *tree_swa = (*tree_swa).max(swa_tree_end);
        Ok(())
    }

    /// Form B: take back pages the tree released. Call at a step boundary.
    pub fn absorb_tree_frees(&mut self, pages: impl IntoIterator<Item = TreePage>) -> Result<()> {
        if !self.prefix_cache {
            return Err(PagedKvError::Geometry);
        }
        let pages: Vec<TreePage> = pages.into_iter().collect();
        // Many Full pages at once (an eviction of a long path): check them against a set of the
        // free pages rather than scanning both free lists once per page. Same checks, same order.
        let mut free_sets: Option<[std::collections::HashSet<u32>; 2]> = (pages.len() > 16).then(|| {
            std::array::from_fn(|k| {
                let pool = &self.pools[[CachePool::C4, CachePool::C128][k] as usize];
                pool.free.iter().chain(&pool.long_free).copied().collect()
            })
        });
        for page in pages {
            match page {
                TreePage::Full(id) => {
                    for (k, pool) in [CachePool::C4, CachePool::C128].into_iter().enumerate() {
                        let pool = &mut self.pools[pool as usize];
                        let free = match free_sets.as_mut() {
                            Some(sets) => !sets[k].insert(id),
                            None => pool.is_free(id),
                        };
                        if id >= pool.arena.pages || free {
                            return Err(PagedKvError::Geometry);
                        }
                        pool.release(id);
                    }
                }
                TreePage::Swa(id) => {
                    let pool = &mut self.pools[CachePool::Swa as usize];
                    if id >= pool.layout.pages || Some(id) == self.b32_padding_swa_page || pool.free.contains(&id) {
                        return Err(PagedKvError::Geometry);
                    }
                    pool.free.push(id);
                }
            }
        }
        Ok(())
    }

    /// Host tier: free pages the tree may use for a host-tier load-back
    /// (at most `full` Full pages, each the same id in C4 and C128, and at
    /// most `swa` SWA pages). The pages leave the free lists; the tree owns
    /// the ones a load-back takes and hands the rest back through
    /// [`Self::absorb_tree_frees`].
    pub fn lend_to_tree(&mut self, full: usize, swa: usize) -> Result<(Vec<u32>, Vec<u32>)> {
        if !self.prefix_cache {
            return Err(PagedKvError::Geometry);
        }
        let mut lent_full = Vec::with_capacity(full);
        while lent_full.len() < full {
            let Some(id) = self.pools[CachePool::C4 as usize].free.pop() else { break };
            let c128 = &mut self.pools[CachePool::C128 as usize].free;
            let Some(at) = c128.iter().rposition(|&other| other == id) else {
                // Hand back everything this call took, so a refusal leaves
                // both free lists as they were: the page just popped, then the
                // ones already lent in reverse (C4 regains its order).
                self.pools[CachePool::C4 as usize].free.push(id);
                for &page in lent_full.iter().rev() {
                    self.pools[CachePool::C4 as usize].free.push(page);
                    self.pools[CachePool::C128 as usize].free.push(page);
                }
                return Err(PagedKvError::Geometry);
            };
            c128.swap_remove(at);
            lent_full.push(id);
        }
        let swa_free = &mut self.pools[CachePool::Swa as usize].free;
        let take = swa.min(swa_free.len());
        let lent_swa = swa_free.split_off(swa_free.len() - take);
        Ok((lent_full, lent_swa))
    }

    /// Host tier with the long prefix cache: the Full pages a load-back of `pages` pages at
    /// logical book pages `first_logical..` needs from the short and the long region, as
    /// [`Self::adopt`] places them (the first [`SHORT_TABLE_PAGES`] logical pages short, the
    /// rest long). Without the long prefix cache every page is a short one.
    pub fn load_region_pages(&self, first_logical: usize, pages: usize) -> (usize, usize) {
        if !self.long_tree {
            return (pages, 0);
        }
        let short = SHORT_TABLE_PAGES.saturating_sub(first_logical).min(pages);
        (short, pages - short)
    }

    /// Host tier with the long prefix cache: free pages for one load-back that the tree places
    /// at logical book pages `first_logical..first_logical + pages`, in that order, each from
    /// the region its position needs ([`Self::load_region_pages`]) and the same id in C4 and
    /// C128; and at most `swa` SWA pages. Either every Full page is lent or nothing leaves the
    /// free lists ([`PagedKvError::Exhausted`]: the caller evicts first). The tree owns the
    /// pages its load-back takes and hands the rest back through [`Self::absorb_tree_frees`].
    pub fn lend_for_load(&mut self, first_logical: usize, pages: usize, swa: usize) -> Result<(Vec<u32>, Vec<u32>)> {
        if !self.prefix_cache {
            return Err(PagedKvError::Geometry);
        }
        let (short, long) = self.load_region_pages(first_logical, pages);
        let free = |pool: CachePool, long: bool| {
            let pool = &self.pools[pool as usize];
            if long { pool.long_free.len() } else { pool.free.len() }
        };
        if free(CachePool::C4, false).min(free(CachePool::C128, false)) < short
            || free(CachePool::C4, true).min(free(CachePool::C128, true)) < long
        {
            return Err(PagedKvError::Exhausted(CachePool::C4));
        }
        let mut lent = Vec::with_capacity(pages);
        for (count, long) in [(short, false), (long, true)] {
            for _ in 0..count {
                match self.take_paired_page(long) {
                    Some(id) => lent.push(id),
                    None => {
                        // The two pools' free lists disagree: give everything back.
                        for &id in lent.iter().rev() {
                            self.pools[CachePool::C4 as usize].release(id);
                            self.pools[CachePool::C128 as usize].release(id);
                        }
                        return Err(PagedKvError::Geometry);
                    }
                }
            }
        }
        let swa_free = &mut self.pools[CachePool::Swa as usize].free;
        let take = swa.min(swa_free.len());
        let lent_swa = swa_free.split_off(swa_free.len() - take);
        Ok((lent, lent_swa))
    }

    /// One free page id of the short (or long) region, taken from both C4 and C128.
    fn take_paired_page(&mut self, long: bool) -> Option<u32> {
        let id = self.pools[CachePool::C4 as usize].region_free(long).pop()?;
        let c128 = self.pools[CachePool::C128 as usize].region_free(long);
        match c128.iter().rposition(|&other| other == id) {
            Some(at) => {
                c128.swap_remove(at);
                Some(id)
            }
            None => {
                self.pools[CachePool::C4 as usize].release(id);
                None
            }
        }
    }

    pub(crate) fn with_b32_padding(mut self) -> Result<Self> {
        if self.b32_padding_swa_page.is_some()
            || self.pending.is_some()
            || self.last_ordinal != 0
            || self.config.slots != MAX_PLANNER_SLOTS_PER_OWNER
            || self.config.max_context != 9472
            || self.config.prefill_tokens_per_owner != 8192
        {
            return Err(PagedKvError::Geometry);
        }
        let swa = &mut self.pools[CachePool::Swa as usize];
        let sentinel = swa.layout.pages;
        swa.layout = PoolLayout::new(sentinel as usize + 1, CachePool::Swa.page_tokens());
        swa.arena = swa.layout;
        self.b32_padding_swa_page = Some(sentinel);
        Ok(self)
    }

    /// A graph may read this sentinel's zero row. It never enters the real
    /// page allocator, a request span, a cache snapshot or a retirement.
    pub(crate) fn b32_padding_swa_page(&self) -> Option<u32> {
        self.b32_padding_swa_page
    }

    pub(crate) fn config(&self) -> Config {
        self.config
    }

    pub fn layout(&self, pool: CachePool) -> PoolLayout {
        self.pools[pool as usize].layout
    }

    pub fn available(&self) -> PageCounts {
        std::array::from_fn(|index| self.pools[index].free.len()).into()
    }

    /// The owner's KV pages: the full-attention book pages (one per 256 positions, shared by C4
    /// and C128) of the short and the long region. The SWA pages, a fixed window per slot, are
    /// not among them.
    pub fn kv_pages(&self) -> usize {
        self.short_region_pages(CachePool::C4) + self.long_pages
    }

    /// The [`Self::kv_pages`] in use by requests, as vLLM's KV cache usage counts them: neither
    /// free nor cached with nobody reading them. `evictable` is the page count the prefix-cache
    /// tree could give back now (0 without one); a cached page several requests share counts once.
    pub fn kv_pages_used(&self, evictable: usize) -> usize {
        (self.kv_pages() - self.available().c4 - self.long_available()).saturating_sub(evictable)
    }

    /// Stage one owner's portion of a real planner step, including idle owners.
    pub fn prepare(&mut self, plan: &RankLocalStepPlan) -> Result<()> {
        let owner = self.config.owner;
        let rank = &plan.ranks[owner];
        let phase = plan.rank_modes[owner];
        if phase.is_none() != rank.sequences.is_empty()
            || rank.sequences.len() > self.config.slots
            || (phase == Some(Phase::Prefill)
                && rank.tokens.len() > self.config.prefill_tokens_per_owner)
            || plan.global_token_offsets[owner].checked_add(rank.tokens.len())
                != Some(plan.global_token_offsets[owner + 1])
        {
            return Err(PagedKvError::InvalidSpan);
        }

        self.prepare_owner(plan.id, phase, &rank.sequences, rank.tokens.len())
    }

    fn prepare_owner(
        &mut self, step: StepId, phase: Option<Phase>, sequences: &[SequenceSpan], token_count: usize,
    ) -> Result<()> {
        match self.prepare_owner_once(step, phase, sequences, token_count) {
            // Form B: the window-only rule needs no more SWA pages than the
            // pool was sized for; take the best-effort ones back and retry.
            Err(PagedKvError::Exhausted(CachePool::Swa)) if self.prefix_cache && self.reclaim_extra_swa() > 0 => {
                self.prepare_owner_once(step, phase, sequences, token_count)
            }
            other => other,
        }
    }

    fn prepare_owner_once(
        &mut self, step: StepId, phase: Option<Phase>, sequences: &[SequenceSpan], token_count: usize,
    ) -> Result<()> {
        if self.pending.is_some() {
            return Err(PagedKvError::InFlight);
        }
        if step.epoch != self.config.epoch || step.ordinal <= self.last_ordinal {
            return Err(PagedKvError::WrongStep);
        }
        let mut used = [0; 3];
        let mut used_long = [0; 3];
        let mut next_token = 0;
        let mut seen_slots = [false; MAX_PLANNER_SLOTS_PER_OWNER];
        let mut spans: Vec<ReservedSpan> = Vec::with_capacity(sequences.len());
        for span in sequences {
            if span.tokens.start != next_token
                || span.tokens.is_empty()
                || span.tokens.end > token_count
                // A padded prefill tail covers fewer positions than
                // token rows; pages back the real positions only. A long tail's first
                // padded wide chunk does not sample (pro_schedule::padded_wide_real_rows).
                || !(span.positions.len() == span.tokens.len()
                    || (phase == Some(Phase::Prefill) && !span.positions.is_empty()
                        && span.positions.len() < span.tokens.len()
                        && (span.sample || (span.tokens.len() == crate::pro_schedule::WIDE_PACKED_BF16_PREFILL_ROWS
                            && span.positions.len() == crate::pro_schedule::padded_wide_real_rows(span.positions.start)))))
                || span.positions.end > self.max_positions()
                // R2 D: a decode span is one row, or an MTP verify span of up to
                // one row per verify lane.
                || (phase == Some(Phase::Decode)
                    && (span.tokens.len() > crate::pro_schedule::MTP_VERIFY_LANES || !span.sample))
            {
                return Err(PagedKvError::InvalidSpan);
            }
            next_token = span.tokens.end;
            let resident = self.check_slot(span, phase)?;
            if seen_slots[span.slot.index]
                || spans.iter().any(|entry| entry.span.request == span.request)
            {
                return Err(PagedKvError::SlotIdentity);
            }
            seen_slots[span.slot.index] = true;

            let mut added: [PageBook; 3] = std::array::from_fn(|_| PageBook::default());
            for pool in POOLS {
                let index = pool as usize;
                let existing = resident.map_or(0, |entry| entry.books[index].end());
                let required = pool.book_pages(span.positions.end);
                let count = required
                    .checked_sub(existing)
                    .ok_or(PagedKvError::InvalidSpan)?;
                let short = self.short_share(pool, existing, count);
                let mut pages = self.pools[index].candidate_pages(used[index], short, pool)?;
                pages.extend(self.pools[index].candidate_long_pages(used_long[index], count - short, pool)?);
                added[index] = PageBook { first: existing, pages };
                used[index] += short;
                used_long[index] += count - short;
            }
            // C4 and C128 draw the same page ids from mirrored free lists.
            let [_, c4, c128] = &added;
            if (c4.first, &c4.pages) != (c128.first, &c128.pages) {
                return Err(PagedKvError::Geometry);
            }
            spans.push(ReservedSpan {
                span: span.clone(),
                added,
            });
        }
        if next_token != token_count {
            return Err(PagedKvError::InvalidSpan);
        }
        for ((pool, count), long) in self.pools.iter_mut().zip(used).zip(used_long) {
            pool.free.truncate(pool.free.len() - count);
            pool.long_free.truncate(pool.long_free.len() - long);
        }
        self.last_ordinal = step.ordinal;
        let verify = (phase == Some(Phase::Decode) && spans.iter().any(|entry| entry.span.tokens.len() >= 2))
            .then(|| {
                let view = |lane: usize| spans.iter()
                    .filter(|entry| entry.span.tokens.len() > lane)
                    .enumerate()
                    .map(|(row, entry)| {
                        let start = entry.span.positions.start + lane;
                        ReservedSpan {
                            span: SequenceSpan { tokens: row..row + 1, positions: start..start + 1, ..entry.span.clone() },
                            added: entry.added.clone(),
                        }
                    })
                    .collect::<Vec<_>>();
                (0..crate::pro_schedule::MTP_VERIFY_LANES).map(view).collect()
            });
        self.subpass.set(None);
        self.pending = Some(Pending {
            id: step,
            phase,
            spans,
            dispatched: false,
            verify,
            page_scoped: false,
        });
        Ok(())
    }

    fn check_slot(&self, span: &SequenceSpan, phase: Option<Phase>) -> Result<Option<&Resident>> {
        let slot = self
            .slots
            .get(span.slot.index)
            .ok_or(PagedKvError::SlotIdentity)?;
        if span.slot.owner != self.config.owner
            || span.request.epoch != self.config.epoch
            || span.request.ordinal == 0
        {
            return Err(PagedKvError::SlotIdentity);
        }
        match &slot.live {
            Some(resident)
                if span.slot.generation == slot.generation
                    && span.request == resident.request
                    && span.positions.start == resident.cursor =>
            {
                Ok(Some(resident))
            }
            None if phase == Some(Phase::Prefill)
                && span.positions.start == 0
                && span.slot.generation > slot.generation
                && !self.slots.iter().any(|other| {
                    other
                        .live
                        .as_ref()
                        .is_some_and(|resident| resident.request == span.request)
                }) =>
            {
                Ok(None)
            }
            _ => Err(PagedKvError::SlotIdentity),
        }
    }

    fn pending(&self, step: StepId) -> Result<&Pending> {
        self.pending
            .as_ref()
            .filter(|pending| pending.id == step)
            .ok_or(PagedKvError::WrongStep)
    }

    pub fn span_pages(
        &self,
        step: StepId,
        request: RequestId,
        slot: SlotId,
    ) -> Result<SpanPages<'_>> {
        let reserved = self
            .pending(step)?
            .rows(self.subpass.get())
            .iter()
            .find(|entry| entry.span.slot == slot && entry.span.request == request)
            .ok_or(PagedKvError::SlotIdentity)?;
        Ok(SpanPages {
            resident: self.slots[slot.index].live.as_ref(),
            reserved,
        })
    }

    /// View the same B32 page reservation before cohort voting or after
    /// dispatch. Existing request/generation/cursor identity was checked by
    /// prepare. In the padded live profile this is only the real prefix;
    /// its graph rows are compact and can differ from their slot indices.
    pub(crate) fn b32_decode_rows(
        &self,
        step: StepId,
    ) -> Result<impl ExactSizeIterator<Item = (&SequenceSpan, SpanPages<'_>)>> {
        let pending = self.pending(step)?;
        if self.b32_padding_swa_page.is_some()
            && (pending.phase == Some(Phase::Decode)
                || (pending.phase.is_none() && pending.spans.is_empty()))
        {
            return Ok(self.pending_rows(pending));
        }
        if self.config.slots != MAX_PLANNER_SLOTS_PER_OWNER
            || pending.spans.len() != MAX_PLANNER_SLOTS_PER_OWNER
            || pending.phase != Some(Phase::Decode)
            || pending.spans.iter().enumerate().any(|(row, entry)| {
                entry.span.slot.index != row
                    || entry.span.tokens != (row..row + 1)
                    || entry.span.positions.start == 0
            })
        {
            return Err(PagedKvError::InvalidSpan);
        }
        Ok(self.pending_rows(pending))
    }

    pub(crate) fn dispatched_phase(&self, step: StepId) -> Result<Option<Phase>> {
        let pending = self.pending(step)?;
        if !pending.dispatched {
            return Err(PagedKvError::NotDispatched);
        }
        Ok(pending.phase)
    }

    /// The full local device batch, in the order reserved by the planner.
    pub(crate) fn dispatched_rows(
        &self,
        step: StepId,
    ) -> Result<impl ExactSizeIterator<Item = (&SequenceSpan, SpanPages<'_>)>> {
        let pending = self.pending(step)?;
        if !pending.dispatched {
            return Err(PagedKvError::NotDispatched);
        }
        Ok(self.pending_rows(pending))
    }

    fn pending_rows<'a>(
        &'a self,
        pending: &'a Pending,
    ) -> impl ExactSizeIterator<Item = (&'a SequenceSpan, SpanPages<'a>)> {
        pending.rows(self.subpass.get()).iter().map(move |reserved| {
            let span = &reserved.span;
            let resident = self.slots[span.slot.index].live.as_ref();
            (span, SpanPages { resident, reserved })
        })
    }

    pub fn mark_dispatched(&mut self, step: StepId) -> Result<()> {
        if self.pending(step)?.dispatched {
            return Err(PagedKvError::AlreadyDispatched);
        }
        self.pending.as_mut().expect("step was checked").dispatched = true;
        Ok(())
    }

    /// Release only prospective pages. A dispatched step must drain.
    pub fn discard_prepared(&mut self, step: StepId) -> Result<()> {
        if self.pending(step)?.dispatched {
            return Err(PagedKvError::AlreadyDispatched);
        }
        let pending = self.pending.take().expect("step was checked");
        for entry in pending.spans {
            for (pool, book) in self.pools.iter_mut().zip(entry.added) {
                for page in book.pages.into_iter().rev() {
                    pool.release(page);
                }
            }
        }
        Ok(())
    }

    /// Check every rank's completion before the coordinator commits any rank.
    pub fn validate_drained(&self, completion: &RankCompletion) -> Result<()> {
        let pending = self.pending(completion.step)?;
        if !pending.dispatched {
            return Err(PagedKvError::NotDispatched);
        }
        if completion.owner != self.config.owner
            || completion.sequences.len() != pending.spans.len()
            || completion
                .sequences
                .iter()
                .zip(&pending.spans)
                .any(|(output, entry)| {
                    output.request != entry.span.request
                        || output.slot != entry.span.slot
                        || output.positions != entry.span.positions
                        || output.sampled_token.is_some() != entry.span.sample
                        || output.accepted.len()
                            > if entry.span.verify(pending.phase) { entry.span.tokens.len() - 1 } else { 0 }
                })
        {
            return Err(PagedKvError::InvalidCompletion);
        }
        Ok(())
    }

    /// All ranks vote before either paired graph launch. Include only
    /// currently free pages; the producer's old pages remain retained.
    pub(crate) fn decode_future_fits(
        &self, producer: &RankLocalStepPlan, future: &DecodeFuture,
    ) -> Result<bool> {
        if self.decode_readback.is_some() {
            return Err(PagedKvError::InFlight);
        }
        let owner = self.config.owner;
        let pending = self.pending(producer.id)?;
        if pending.phase != producer.rank_modes[owner]
            || pending.spans.iter().map(|span| &span.span).ne(&producer.ranks[owner].sequences)
            || DecodeFuture::reserve(producer, self.config.max_context).as_ref() != Ok(future)
        {
            return Err(PagedKvError::InvalidSpan);
        }
        for pool in POOLS {
            let index = pool as usize;
            let (needed, long) = pending.spans.iter().zip(&future.ranks[owner]).try_fold(
                (0usize, 0usize),
                |(count, long), (previous, next)| {
                    let existing = previous.added[index].end();
                    let extra = pool.book_pages(next.positions.end).checked_sub(existing)
                        .ok_or(PagedKvError::InvalidSpan)?;
                    // The long prefix cache: the tree may hold long-region pages, so a future's
                    // long pages are counted against the long free list, as prepare takes them.
                    let short = if self.long_tree { self.short_share(pool, existing, extra) } else { extra };
                    Ok::<_, PagedKvError>((count.checked_add(short).ok_or(PagedKvError::InvalidSpan)?, long + (extra - short)))
                },
            )?;
            if needed > self.pools[index].free.len() || long > self.pools[index].long_free.len() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Stage the same resident cohort's next physical page reservations
    /// while its previous result is still in host delivery. Nothing may
    /// retire or open a slot until the saved receipt is accepted.
    ///
    /// Allocation failure after creating the private readback receipt ends
    /// this worker epoch. There is no recovery that exposes speculative rows.
    pub(crate) fn dispatch_decode_future(
        &mut self, producer: &RankLocalStepPlan, future: &DecodeFuture,
    ) -> Result<()> {
        if !self.pending(producer.id)?.dispatched {
            return Err(PagedKvError::NotDispatched);
        }
        if !self.decode_future_fits(producer, future)? {
            return Err(PagedKvError::InvalidSpan);
        }
        let owner = self.config.owner;
        let pending = self.pending.take().expect("producer was checked");
        self.decode_readback = Some(DecodeReadback {
            step: producer.id,
            spans: pending.spans.iter().map(|span| span.span.clone()).collect(),
        });
        self.advance_slots(pending, false);
        let spans = &future.ranks[owner];
        self.prepare_owner(future.step, (!spans.is_empty()).then_some(Phase::Decode), spans, spans.len())?;
        if self.prefix_cache {
            // A decode future is a B32 graph replay.
            self.pending.as_mut().expect("just prepared").page_scoped = true;
        }
        self.mark_dispatched(future.step)
    }

    pub(crate) fn commit_prior_decode(&mut self, completion: &RankCompletion) -> Result<()> {
        let prior = self.decode_readback.as_ref().filter(|prior| prior.step == completion.step)
            .ok_or(PagedKvError::WrongStep)?;
        if completion.owner != self.config.owner
            || completion.sequences.len() != prior.spans.len()
            || completion.sequences.iter().zip(&prior.spans).any(|(done, span)| {
                done.request != span.request || done.slot != span.slot || done.positions != span.positions
                    || done.sampled_token.is_none_or(|token| !crate::pro_schedule::valid_token(token))
            })
        {
            return Err(PagedKvError::InvalidCompletion);
        }
        let prior = self.decode_readback.take().expect("producer receipt was checked");
        for span in prior.spans {
            let resident = self.slots[span.slot.index].live.as_mut().expect("producer keeps its slot");
            // The already-dispatched successor has copied its metadata and
            // accesses only the same or a later aligned live tail.
            Self::release_aligned_swa(resident, &mut self.pools[CachePool::Swa as usize].free, self.prefix_cache);
        }
        Ok(())
    }

    /// Call after the device stream has drained and the coordinator has
    /// accepted all ranks. SWA pages before the aligned live tail can be reused.
    pub fn commit_drained(&mut self, completion: &RankCompletion) -> Result<()> {
        if self.decode_readback.is_some() {
            return Err(PagedKvError::InFlight);
        }
        self.validate_drained(completion)?;
        let pending = self.pending.take().expect("completion was checked");
        // R2 D: a verify span commits its accepted rows; pages reserved for a
        // rejected row stay with the slot and its position is rewritten next.
        let ends: Vec<_> = completion.sequences.iter().zip(&pending.spans)
            .map(|(done, entry)| done.committed_end(&entry.span, pending.phase))
            .collect();
        self.advance_slots_to(pending, Some(&ends), true);
        Ok(())
    }

    fn advance_slots(&mut self, pending: Pending, reclaim: bool) {
        self.advance_slots_to(pending, None, reclaim);
    }

    fn advance_slots_to(&mut self, pending: Pending, ends: Option<&[usize]>, reclaim: bool) {
        let page_scoped = self.prefix_cache && pending.page_scoped;
        for (index, entry) in pending.spans.into_iter().enumerate() {
            let pin = if self.slots[entry.span.slot.index].live.is_none() { self.take_pin(entry.span.request) } else { None };
            let state = &mut self.slots[entry.span.slot.index];
            let resident = state.live.get_or_insert_with(|| Resident {
                request: entry.span.request,
                cursor: 0,
                books: std::array::from_fn(|_| PageBook::default()),
                tree: [0; 3],
                pin,
                pinned: None,
                state_rows: Vec::new(),
            });
            state.generation = entry.span.slot.generation;
            resident.cursor = ends.map_or(entry.span.positions.end, |ends| ends[index]);
            if page_scoped {
                for logical in Self::page_scoped_pages(entry.span.positions.start, resident.cursor) {
                    if !resident.state_rows.contains(&logical) {
                        resident.state_rows.push(logical);
                    }
                }
            }
            for (book, added) in resident.books.iter_mut().zip(entry.added) {
                debug_assert_eq!(book.end(), added.first);
                book.pages.extend(added.pages);
            }
            if reclaim {
                Self::release_aligned_swa(resident, &mut self.pools[CachePool::Swa as usize].free, self.prefix_cache);
            }
        }
    }

    fn release_aligned_swa(resident: &mut Resident, free: &mut Vec<u32>, prefix_cache: bool) {
        let first_live_page = if prefix_cache {
            // SGLang `free_swa_out_of_window_slots`: free [.., floor256(seq - 1 - 256)).
            resident.cursor.saturating_sub(1 + FULL_PAGE_TOKENS) / FULL_PAGE_TOKENS
        } else {
            resident.cursor.saturating_sub(SWA_WINDOW) / FULL_PAGE_TOKENS
        };
        let tree_end = resident.tree[CachePool::Swa as usize];
        let book = &mut resident.books[CachePool::Swa as usize];
        let kept = resident.pin.filter(|&logical| logical >= tree_end && logical < first_live_page)
            .and_then(|logical| book.get(logical).map(|page| (logical, page)));
        book.release_before(first_live_page, tree_end, free);
        if let Some((logical, page)) = kept {
            let at = free.iter().rposition(|&freed| freed == page).expect("the pinned page was just released");
            free.remove(at);
            resident.pinned = Some((logical, page));
            resident.pin = None;
        }
    }

    /// Retire an exact generation after a committed finish or cancellation.
    pub fn retire(&mut self, request: RequestId, slot: SlotId) -> Result<()> {
        let resident = self.take_resident(request, slot)?;
        if let Some((_, page)) = resident.pinned {
            self.pools[CachePool::Swa as usize].free.push(page);
        }
        for ((pool, book), tree_end) in self.pools.iter_mut().zip(resident.books).zip(resident.tree) {
            let first = book.first;
            let freed: Vec<u32> = book.pages
                .into_iter()
                .enumerate()
                .filter(|&(index, _)| first + index >= tree_end)
                .map(|(_, page)| page)
                .rev()
                .collect();
            for page in freed {
                pool.release(page);
            }
        }
        Ok(())
    }

    fn take_resident(&mut self, request: RequestId, slot: SlotId) -> Result<Resident> {
        if self.pending.is_some() || self.decode_readback.is_some() {
            return Err(PagedKvError::InFlight);
        }
        let state = self
            .slots
            .get_mut(slot.index)
            .ok_or(PagedKvError::SlotIdentity)?;
        if slot.owner != self.config.owner
            || slot.generation != state.generation
            || state
                .live
                .as_ref()
                .is_none_or(|resident| resident.request != request)
        {
            return Err(PagedKvError::SlotIdentity);
        }
        Ok(state.live.take().expect("slot was checked"))
    }
}

/// Tests: a resident Full page outside the region its position needs, as
/// `(request ordinal, pool, logical, page)`.
#[cfg(test)]
pub(crate) type MisplacedPage = (u64, CachePool, usize, u32);

#[cfg(test)]
impl PagedKv {
    /// Tests elsewhere in the crate: prepare, dispatch and commit one owner
    /// step of `(request, slot, positions)` spans (decode spans are one row).
    pub(crate) fn test_step(
        &mut self, ordinal: u64, phase: Phase, spans: &[(RequestId, SlotId, Range<usize>)],
    ) -> Result<()> {
        let mut next = 0;
        let spans: Vec<SequenceSpan> = spans
            .iter()
            .map(|(request, slot, positions)| {
                let rows = if phase == Phase::Decode { 1 } else { positions.len() };
                let span = SequenceSpan {
                    request: *request, slot: *slot, tokens: next..next + rows, positions: positions.clone(), sample: true,
                };
                next += rows;
                span
            })
            .collect();
        let id = StepId { epoch: self.config.epoch, ordinal };
        self.prepare_owner(id, Some(phase), &spans, next)?;
        self.mark_dispatched(id)?;
        let done = RankCompletion {
            step: id,
            owner: self.config.owner,
            sequences: spans
                .iter()
                .map(|span| crate::pro_schedule::SequenceCompletion {
                    logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                    request: span.request, slot: span.slot, positions: span.positions.clone(), sampled_token: Some(7),
                })
                .collect(),
        };
        self.commit_drained(&done)
    }

    /// Tests elsewhere in the crate: the Full (C4 = C128) and SWA pages the residents own, not
    /// counting the ones they borrowed from the tree (a pinned SWA page counts), and every
    /// resident Full page whose region does not match its logical position.
    pub(crate) fn test_live_pages(&self) -> (usize, usize, Vec<MisplacedPage>) {
        let (mut full, mut swa, mut misplaced) = (0, 0, Vec::new());
        for live in self.slots.iter().filter_map(|slot| slot.live.as_ref()) {
            let own = |pool: CachePool| {
                let book = &live.books[pool as usize];
                (book.first..book.end()).filter(|&logical| logical >= live.tree[pool as usize]).count()
            };
            assert_eq!(own(CachePool::C4), own(CachePool::C128), "C4 and C128 books move together");
            full += own(CachePool::C4);
            swa += own(CachePool::Swa) + usize::from(live.pinned.is_some());
            for pool in [CachePool::C4, CachePool::C128] {
                let short = self.pools[pool as usize].layout.pages;
                let book = &live.books[pool as usize];
                for (logical, &page) in (book.first..).zip(&book.pages) {
                    if self.long_pages > 0 && (logical < SHORT_TABLE_PAGES) != (page < short) {
                        misplaced.push((live.request.ordinal, pool, logical, page));
                    }
                }
            }
        }
        (full, swa, misplaced)
    }
}

#[cfg(test)]
#[path = "pro_paged_kv_tests.rs"]
mod tests;
