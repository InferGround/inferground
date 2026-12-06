//! The long-geometry nonpaged C4 indexer (on by default; `IG_PRO_LONG_NONPAGED_INDEXER=0` keeps the paged path).
//!
//! A long varlen prefill block's C4 score through SGLang's nonpaged prefill indexer
//! (`indexer.py` `_get_nonpaged_indexer_plan` / `_nonpaged_mqa_logits`) instead of the paged
//! decode scorer in 32-row tiles, which reads the request's whole C4 history once per tile.
//! Per request span of the block: the request's index K is gathered once into a contiguous
//! buffer (SGLang's Triton `_get_k_and_s_triton_kernel`), DeepGEMM `fp8_mqa_logits` scores the
//! span's rows against it in row blocks whose F32 logits fit a budget (SGLang's
//! `mqa_logits_rows_per_chunk`), and topk_v2 selects 1024 per row. The output is the raw
//! request-local form the paged path's `topk_raw` writes into the block's device TopK buffer,
//! so the combine downstream is unchanged; rows with at most 1024 live entries take TopK's
//! trivial path (0..live, then -1) in both.
//!
//! Every per-row input comes from the step's resident score metadata (positions, live counts and
//! the request's page table at its last real row); DeepGEMM's per-row key range is the causal
//! prefix `[0, live)`. The bridge never drains.

use super::pro_megamoe_abi::{checked, path_cstring, pt_stream, verified_elf, ErrorFn, Library};
use super::{DeviceBuf, ProOperatorOwner, ProPackedArtifact, Result};
use crate::pro_geometry::{LONG_C4_ENTRIES, LONG_TABLE_PAGES};
use crate::pro_schedule::SequenceSpan;
use std::{
    ffi::{c_char, c_int, c_void, CString},
    ops::Range,
    ptr::{null_mut, NonNull},
};

/// Query rows of one call: a request span of a varlen block (the long prefill blocks' 8192-row
/// block at most; `DS_C4_NPL_MAX_ROWS` of the bridge, compared at open).
pub(super) const MAX_ROWS: usize = crate::pro_schedule::LONG_VARLEN_PREFILL_ROWS;
/// C4 entries one request gathers: the long table's 4096 pages of 64 entries.
const MAX_KEYS: usize = LONG_C4_ENTRIES;
const TABLE: usize = LONG_TABLE_PAGES;
const PAGE: usize = 64;
const HEADS: usize = 64;
const DIM: usize = 128;
const TOPK: usize = 1024;
const QUERY_BYTES: usize = HEADS * DIM;
const WEIGHT_BYTES: usize = HEADS * 4;
const MAX_ARENA_PAGES: usize = 65536;
/// DeepGEMM pads the logits row stride to 1024 bytes.
const LOGITS_ALIGN: usize = 256;
const GATHER_MAX_BYTES: usize = 2 << 20;
const GATHER_MAX_SHARED: u32 = 48 << 10;
const GATHER_KERNEL: &str = "_get_k_and_s_triton_kernel";
const _: () = assert!(MAX_KEYS == TABLE * PAGE && MAX_KEYS == 262_144);

/// The switch: score long varlen prefill blocks with the nonpaged indexer (on unless `0`).
pub(in crate::real) const SWITCH: &str = "IG_PRO_LONG_NONPAGED_INDEXER";
/// The F32 logits bytes one row block may take, in MiB (default 512).
pub(in crate::real) const LOGITS_BUDGET_ENV: &str = "IG_PRO_LONG_NONPAGED_LOGITS_MIB";
const DEFAULT_LOGITS_BUDGET_MIB: u64 = 512;
const LOGITS_BUDGET_MIB: std::ops::RangeInclusive<u64> = 64..=8192;

/// Whether long varlen prefill blocks score through the nonpaged indexer: yes unless
/// [`SWITCH`] is `0`, which keeps the paged per-row path.
pub(in crate::real) fn enabled() -> bool {
    switch_on(crate::pro_host::settings::var(SWITCH).as_deref())
}

fn switch_on(value: Option<&str>) -> bool {
    value != Some("0")
}

/// The switch of the long nonpaged score's query fusion in one launch per call (on unless `0`;
/// `0` launches it in B32 pieces as before). The kernel is row-parallel, so the output is the same.
pub(in crate::real) const QUERY_ONE_SWITCH: &str = "IG_PRO_LONG_INDEX_QUERY_ONE";

/// Whether [`QUERY_ONE_SWITCH`] is on: yes unless it is `0`.
pub(in crate::real) fn query_one() -> bool {
    switch_on(crate::pro_host::settings::var(QUERY_ONE_SWITCH).as_deref())
}

/// The switch of the long nonpaged score's step metadata with only the page tables its calls
/// read (one row per span) instead of every row's (on unless `0`; `0` builds and stages the
/// whole table as before). The rows a call reads hold the same bytes either way.
pub(in crate::real) const META_ROWS_SWITCH: &str = "IG_PRO_LONG_SCORE_META_ROWS";

/// Whether [`META_ROWS_SWITCH`] is on: yes unless it is `0`.
pub(in crate::real) fn meta_rows() -> bool {
    switch_on(crate::pro_host::settings::var(META_ROWS_SWITCH).as_deref())
}

/// The logits budget in bytes ([`LOGITS_BUDGET_ENV`]).
pub(in crate::real) fn logits_budget() -> Result<u64> {
    logits_budget_from(crate::pro_host::settings::var(LOGITS_BUDGET_ENV).as_deref())
}

fn logits_budget_from(value: Option<&str>) -> Result<u64> {
    let mib = match value {
        None => DEFAULT_LOGITS_BUDGET_MIB,
        Some(text) => text
            .parse::<u64>()
            .ok()
            .filter(|mib| LOGITS_BUDGET_MIB.contains(mib))
            .ok_or_else(|| format!("{LOGITS_BUDGET_ENV} must be 64..=8192 (MiB), not {text}"))?,
    };
    Ok(mib << 20)
}

/// SGLang's `max_seqlen_k`: the gathered entries rounded up to the compressed page.
pub(super) const fn max_seqlen_k(keys: usize) -> usize {
    keys.div_ceil(PAGE) * PAGE
}

/// SGLang's `mqa_logits_row_bytes(max_seqlen_k)`: one F32 logits row at DeepGEMM's stride.
pub(super) const fn logits_row_bytes(keys: usize) -> u64 {
    (max_seqlen_k(keys).div_ceil(LOGITS_ALIGN) * LOGITS_ALIGN * 4) as u64
}

/// SGLang's `mqa_logits_rows_per_chunk`: all rows when their logits fit `budget`, else as many
/// rows as fit it (at least one).
pub(super) fn rows_per_block(rows: usize, keys: usize, budget: u64) -> usize {
    let row_bytes = logits_row_bytes(keys);
    if rows as u64 * row_bytes <= budget {
        return rows;
    }
    ((budget / row_bytes.max(1)).max(1) as usize).min(rows)
}

/// The rows of one call's blocks: sized for the whole key capacity whatever its key count, the
/// rule the bridge's validator applies (its logits keep one shape across a prompt's chunks).
pub(super) fn call_rows_per_block(rows: usize, budget: u64) -> usize {
    rows_per_block(rows, MAX_KEYS, budget)
}

/// The row blocks of one call (the bridge's loop): consecutive ranges of [`rows_per_block`] rows.
#[cfg(test)]
fn row_blocks(rows: usize, keys: usize, budget: u64) -> impl Iterator<Item = Range<usize>> {
    let block = rows_per_block(rows, keys, budget).max(1);
    (0..rows).step_by(block).map(move |first| first..(first + block).min(rows))
}

/// One request span's nonpaged score within a varlen block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct NonpagedCall {
    /// The span's token rows of the block (padding rows past its positions included).
    pub rows: Range<usize>,
    /// C4 entries gathered: the live count of the span's last real row.
    pub keys: usize,
    /// The block row whose staged page table is the request's for every gathered entry (the
    /// span's last real row).
    pub table_row: usize,
}

/// The calls of a varlen block of `rows` token rows (`capacity` the block capacity): one per
/// span, in token order. Spans are contiguous from row 0 and end at `rows`.
pub(super) fn plan_calls(spans: &[SequenceSpan], rows: usize, capacity: usize) -> Result<Vec<NonpagedCall>> {
    if spans.is_empty() || rows > capacity || spans.last().is_none_or(|span| span.tokens.end != rows) {
        return Err("Pro long nonpaged C4 spans differ from the block".into());
    }
    let mut next = 0;
    spans
        .iter()
        .map(|span| {
            if span.tokens.start != next
                || span.tokens.is_empty()
                || span.positions.is_empty()
                || span.positions.len() > span.tokens.len()
                || span.tokens.len() > MAX_ROWS
            {
                return Err("Pro long nonpaged C4 span is not a contiguous run of its token rows".into());
            }
            next = span.tokens.end;
            let keys = span.positions.end / 4;
            if keys > MAX_KEYS {
                return Err("Pro long nonpaged C4 span reaches past the long table".into());
            }
            Ok(NonpagedCall { rows: span.tokens.clone(), keys, table_row: span.tokens.start + span.positions.len() - 1 })
        })
        .collect()
}

/// The per-row bounds the device sees for `span`'s rows (the staged score metadata's rule):
/// `(live, ks, ke)` with `live = (position + 1) / 4` for real rows and 0 for padding rows,
/// and DeepGEMM's key range `[ks, ke) = [0, live)`.
#[cfg(test)]
pub(super) fn row_bounds(span: &SequenceSpan) -> Vec<(usize, usize, usize)> {
    let mut bounds = vec![(0, 0, 0); span.tokens.len()];
    for (bound, position) in bounds.iter_mut().zip(span.positions.clone()) {
        let live = (position + 1) / 4;
        *bound = (live, 0, live);
    }
    bounds
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Span {
    pointer: *mut c_void,
    bytes: u64,
}

impl Span {
    fn device(buffer: &DeviceBuf) -> Self {
        Self { pointer: buffer.ptr() as *mut c_void, bytes: buffer.bytes() as u64 }
    }
}

#[repr(C)]
struct Shape {
    rows: u32,
    keys: u32,
    arena_pages: u32,
    rows_per_block: u32,
    logits_budget_bytes: u64,
}

type Open = unsafe extern "C" fn(*mut *mut c_void, c_int, *const c_void, usize, *const c_char, u32, u32) -> c_int;
type Run = unsafe extern "C" fn(*mut c_void, *const Shape, *const [Span; 11], *mut c_void) -> c_int;
type Close = unsafe extern "C" fn(*mut c_void) -> c_int;
type Limits = unsafe extern "C" fn(*mut u32, *mut u32, *mut u32, *mut u32) -> c_int;

/// The long bridge and its pinned gather cubin (the long assets' `c4_nonpaged` entry).
#[derive(Clone, Copy)]
pub struct ProC4NonpagedLongArtifacts<'a> {
    pub bridge: ProPackedArtifact<'a>,
    pub gather: ProPackedArtifact<'a>,
    pub gather_kernel: &'a str,
    /// The dynamic shared extent recorded by the Triton AOT build.
    pub gather_shared_bytes: u32,
}

/// The device inputs and output of one call, views of the step's resident buffers.
pub(super) struct CallBuffers<'a> {
    /// The whole C4 index arena of `arena_pages` pages.
    pub cache: &'a DeviceBuf,
    pub arena_pages: usize,
    /// I32 [4096]: the staged page table of the call's `table_row`.
    pub table: DeviceBuf,
    /// I32 [rows]: the staged live counts of the call's rows.
    pub live: DeviceBuf,
    /// I32 [rows, 1024]: the call's rows of the block's raw TopK buffer.
    pub ids: DeviceBuf,
}

/// One rank's long nonpaged indexer: the bridge plan and the workspaces every C4 layer of this
/// thread shares (one call at a time on the per-thread stream).
pub(in crate::real) struct ProC4NonpagedLong {
    owner: ProOperatorOwner,
    handle: NonNull<c_void>,
    run: Run,
    close: Close,
    error: ErrorFn,
    budget: u64,
    /// E4M3 [8192, 64, 128] and F32 [8192, 64]: the call's fused queries and head weights.
    query: DeviceBuf,
    weights: DeviceBuf,
    /// E4M3 [262144, 128] and F32 [262144]: the gathered keys and scales.
    keys: DeviceBuf,
    scales: DeviceBuf,
    /// I32 [8193, 2]: SGLang's TopK plan.
    plan: DeviceBuf,
    /// I32 [8192]: DeepGEMM's key starts (the bridge clears them).
    starts: DeviceBuf,
    /// I32 [4]: the gather's length word (the bridge writes it).
    length: DeviceBuf,
    _library: Library,
}

/// The workspace bytes of one rank (about 99 MiB: 66 MiB for 8192 query rows, 33 MiB of keys).
const fn workspace_bytes() -> usize {
    MAX_ROWS * (QUERY_BYTES + WEIGHT_BYTES + 4) + MAX_KEYS * (DIM + 4) + (MAX_ROWS + 1) * 8 + 16
}

fn read_cubin(gather: ProPackedArtifact<'_>) -> Result<Vec<u8>> {
    use std::io::Read;
    path_cstring(gather.path)?;
    let file = std::fs::File::open(gather.path)?;
    if !file.metadata()?.is_file() {
        return Err("Long nonpaged C4 gather cubin requires a regular file".into());
    }
    let mut cubin = Vec::new();
    file.take((GATHER_MAX_BYTES + 1) as u64).read_to_end(&mut cubin)?;
    let hash = ring::digest::digest(&ring::digest::SHA256, &cubin);
    let hex: String = hash.as_ref().iter().map(|byte| format!("{byte:02x}")).collect();
    if !(64..=GATHER_MAX_BYTES).contains(&cubin.len()) || hex != gather.sha256 {
        return Err("Long nonpaged C4 gather cubin extent or SHA256 differs".into());
    }
    Ok(cubin)
}

impl ProC4NonpagedLong {
    /// Open the bridge on this rank's thread and device. The pinned DeepGEMM dispatcher must be
    /// initialized before the first call.
    pub(in crate::real) fn open(owner: &ProOperatorOwner, artifacts: ProC4NonpagedLongArtifacts<'_>) -> Result<Self> {
        owner.check()?;
        if artifacts.gather_kernel != GATHER_KERNEL || artifacts.gather_shared_bytes > GATHER_MAX_SHARED {
            return Err("Long nonpaged C4 gather kernel or dynamic shared extent differs".into());
        }
        let budget = logits_budget()?;
        let library = Library::open(&verified_elf(artifacts.bridge.path, artifacts.bridge.sha256)?)?;
        let limits: Limits = unsafe { library.symbol(c"ds_pro_c4_npl_limits")? };
        let mut found = [0u32; 4];
        let [rows, keys, table, arena] = &mut found;
        if unsafe { limits(rows, keys, table, arena) } != 0
            || found.map(|value| value as usize) != [MAX_ROWS, MAX_KEYS, TABLE, MAX_ARENA_PAGES]
        {
            return Err(format!("Long nonpaged C4 bridge limits {found:?} differ").into());
        }
        let cubin = read_cubin(artifacts.gather)?;
        let kernel = CString::new(artifacts.gather_kernel)?;
        let open: Open = unsafe { library.symbol(c"ds_pro_c4_npl_open")? };
        let run: Run = unsafe { library.symbol(c"ds_pro_c4_npl_run")? };
        let close: Close = unsafe { library.symbol(c"ds_pro_c4_npl_close")? };
        let error: ErrorFn = unsafe { library.symbol(c"ds_pro_c4_npl_last_error")? };
        owner.budget(workspace_bytes() as u64)?;
        let allocate = DeviceBuf::alloc;
        let (query, weights) = (allocate(MAX_ROWS * QUERY_BYTES)?, allocate(MAX_ROWS * WEIGHT_BYTES)?);
        let (keys, scales) = (allocate(MAX_KEYS * DIM)?, allocate(MAX_KEYS * 4)?);
        let (plan, starts, length) = (allocate((MAX_ROWS + 1) * 8)?, allocate(MAX_ROWS * 4)?, allocate(16)?);
        let mut handle = null_mut();
        let status = unsafe {
            open(&mut handle, owner.device, cubin.as_ptr().cast(), cubin.len(), kernel.as_ptr(), 4,
                 artifacts.gather_shared_bytes)
        };
        checked(status, error, "open long nonpaged C4")?;
        Ok(Self {
            owner: owner.child(),
            handle: NonNull::new(handle).ok_or("Missing long nonpaged C4 plan")?,
            run,
            close,
            error,
            budget,
            query,
            weights,
            keys,
            scales,
            plan,
            starts,
            length,
            _library: library,
        })
    }

    /// The fused query and head-weight outputs of a call of `rows` rows (E4M3 [rows, 64, 128]
    /// and F32 [rows, 64]), which the long C4 query writes before [`Self::run`].
    pub(super) fn query_outputs(&self, rows: usize) -> Result<(DeviceBuf, DeviceBuf)> {
        if !(1..=MAX_ROWS).contains(&rows) {
            return Err("Long nonpaged C4 call rows exceed the workspace".into());
        }
        let view = |buffer: &DeviceBuf, bytes| DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), bytes);
        Ok((view(&self.query, rows * QUERY_BYTES), view(&self.weights, rows * WEIGHT_BYTES)))
    }

    /// Enqueue `call`'s gather, scores and TopK on the per-thread stream after its queries
    /// ([`Self::query_outputs`]). Nothing drains.
    pub(super) fn run(&self, call: &NonpagedCall, buffers: CallBuffers<'_>) -> Result<()> {
        self.owner.check()?;
        let rows = call.rows.len();
        if !(1..=MAX_ROWS).contains(&rows) || call.keys > MAX_KEYS || !(1..=MAX_ARENA_PAGES).contains(&buffers.arena_pages) {
            return Err("Long nonpaged C4 call shape differs".into());
        }
        if buffers.table.bytes() != TABLE * 4 || buffers.live.bytes() != rows * 4 || buffers.ids.bytes() != rows * TOPK * 4 {
            return Err("Long nonpaged C4 call buffers differ from its rows".into());
        }
        let shape = Shape {
            rows: rows as u32,
            keys: call.keys as u32,
            arena_pages: buffers.arena_pages as u32,
            rows_per_block: call_rows_per_block(rows, self.budget) as u32,
            logits_budget_bytes: self.budget,
        };
        let (query, weights) = self.query_outputs(rows)?;
        let starts = DeviceBuf::from_dev_ptr(self.starts.ptr().cast_mut(), rows * 4);
        let spans = [
            buffers.cache, &buffers.table, &self.length, &query, &weights, &buffers.live, &starts, &self.keys,
            &self.scales, &self.plan, &buffers.ids,
        ]
        .map(Span::device);
        let status = unsafe { (self.run)(self.handle.as_ptr(), &shape, &spans, pt_stream()) };
        checked(status, self.error, "long nonpaged C4 gather, score and TopK")
    }
}

impl Drop for ProC4NonpagedLong {
    fn drop(&mut self) {
        if self.owner.check().is_err() {
            std::process::abort();
        }
        let status = unsafe { (self.close)(self.handle.as_ptr()) };
        if status != 0 {
            std::process::abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pro_schedule::{RequestId, SlotId};

    fn span(tokens: Range<usize>, start: usize, real: usize, slot: usize) -> SequenceSpan {
        SequenceSpan {
            request: RequestId { epoch: 1, ordinal: slot as u64 + 1 },
            slot: SlotId { owner: 0, index: slot, generation: 1 },
            positions: start..start + real,
            tokens,
            sample: false,
        }
    }

    /// The switches are on unless set to exactly "0"; the budget defaults to 512 MiB and refuses
    /// values outside 64..=8192 MiB.
    #[test]
    fn the_switch_is_on_unless_zero_and_the_budget_is_bounded() {
        assert!(switch_on(None) && switch_on(Some("1")));
        assert!(!switch_on(Some("0")));
        assert_eq!(logits_budget_from(None).unwrap(), 512 << 20);
        assert_eq!(logits_budget_from(Some("64")).unwrap(), 64 << 20);
        assert_eq!(logits_budget_from(Some("8192")).unwrap(), 8192 << 20);
        for bad in ["63", "8193", "0", "-1", "512M", ""] {
            assert!(logits_budget_from(Some(bad)).is_err(), "{bad}");
        }
    }

    /// A call's blocks are sized for the whole key capacity, whatever its key count (the rule
    /// the bridge's validator applies).
    #[test]
    fn call_blocks_are_sized_for_the_key_capacity() {
        let budget = 512 << 20;
        // The first long chunk (about 2,400 keys) takes the same 512-row blocks as a 1M chunk.
        assert_eq!(call_rows_per_block(2048, budget), 512);
        assert_eq!(call_rows_per_block(2048, budget), rows_per_block(2048, 262_144, budget));
        assert_ne!(call_rows_per_block(2048, budget), rows_per_block(2048, 2400, budget));
        assert_eq!(call_rows_per_block(100, budget), 100);
        assert_eq!(call_rows_per_block(2048, 64 << 20), 64);
        // A long prefill block's 8192-row span: sixteen 512-row blocks, at its first long block
        // (2,560 keys) as at 1M.
        assert_eq!(call_rows_per_block(MAX_ROWS, budget), 512);
        assert_eq!(row_blocks(MAX_ROWS, MAX_KEYS, budget).count(), 16);
    }

    /// SGLang's logits sizing: max_seqlen_k rounds up to the 64-entry page, the row stride to
    /// 256 F32 columns, and the rows split only when the block's logits exceed the budget.
    #[test]
    fn row_blocks_follow_the_logits_budget() {
        let budget = 512 << 20;
        assert_eq!((max_seqlen_k(0), max_seqlen_k(1), max_seqlen_k(64), max_seqlen_k(65)), (0, 64, 64, 128));
        assert_eq!(logits_row_bytes(262_144), 1 << 20);
        assert_eq!(logits_row_bytes(1025), 1280 * 4);
        assert_eq!(logits_row_bytes(65), 256 * 4);
        // 1M positions: 262,144 keys take 1 MiB a row, so 512 rows a block.
        assert_eq!(rows_per_block(2048, 262_144, budget), 512);
        assert_eq!(row_blocks(2048, 262_144, budget).collect::<Vec<_>>(), [0..512, 512..1024, 1024..1536, 1536..2048]);
        // 512K positions: 131,072 keys, 1024 rows a block.
        assert_eq!(rows_per_block(2048, 131_072, budget), 1024);
        // 256K positions fit one block; so does every trivial span.
        assert_eq!(rows_per_block(2048, 65_536, budget), 2048);
        assert_eq!(rows_per_block(2048, 1024, budget), 2048);
        assert_eq!(rows_per_block(2048, 0, budget), 2048);
        // Uneven: 200,000 keys pad to 200,192 columns, 670 rows a block and a 38-row tail.
        assert_eq!(rows_per_block(2048, 200_000, budget), 670);
        let blocks: Vec<_> = row_blocks(2048, 200_000, budget).collect();
        assert_eq!(blocks.last(), Some(&(2010..2048)));
        assert_eq!(blocks.iter().map(|block| block.len()).sum::<usize>(), 2048);
        for (rows, keys) in [(1, 262_144), (2048, 262_144), (777, 99_999), (2048, 4097)] {
            for block in row_blocks(rows, keys, budget) {
                assert!(block.len() as u64 * logits_row_bytes(keys) <= budget);
            }
        }
        // A budget below one row still scores one row a block.
        assert_eq!(rows_per_block(5, 262_144, 4096), 1);
        assert_eq!(row_blocks(5, 262_144, 4096).count(), 5);
    }

    /// One call per span: its token rows, the live count of its last real row as the gathered
    /// length, and that row's staged table as the request's table. Every row's DeepGEMM key range
    /// is its causal prefix, inside the gathered keys; padding rows score nothing.
    #[test]
    fn calls_take_their_rows_keys_and_table_from_the_span_positions() {
        // A 1M request's last 2048-row chunk alone.
        let last = [span(0..2048, (1 << 20) - 2048, 2048, 0)];
        let calls = plan_calls(&last, 2048, 2048).unwrap();
        assert_eq!(calls, [NonpagedCall { rows: 0..2048, keys: 262_144, table_row: 2047 }]);
        // A long chunk, a short prompt and a padded tail sharing a block.
        let spans = [span(0..1500, 300_000, 1500, 0), span(1500..1600, 0, 100, 1), span(1600..2048, 9000, 400, 2)];
        let calls = plan_calls(&spans, 2048, 2048).unwrap();
        assert_eq!(calls[0], NonpagedCall { rows: 0..1500, keys: 301_500 / 4, table_row: 1499 });
        assert_eq!(calls[1], NonpagedCall { rows: 1500..1600, keys: 25, table_row: 1599 });
        assert_eq!(calls[2], NonpagedCall { rows: 1600..2048, keys: 9400 / 4, table_row: 1999 });
        for (span, call) in spans.iter().zip(&calls) {
            let bounds = row_bounds(span);
            assert_eq!(bounds.len(), call.rows.len());
            assert_eq!(bounds[call.table_row - call.rows.start].0, call.keys);
            for (row, &(live, ks, ke)) in bounds.iter().enumerate() {
                assert!(ks == 0 && ke == live && live <= call.keys, "row {row}");
                match span.positions.clone().nth(row) {
                    Some(position) => assert_eq!(live, (position + 1) / 4),
                    None => assert_eq!(live, 0),
                }
            }
            // The table row covers every gathered entry.
            assert!(call.keys.div_ceil(PAGE) <= TABLE);
        }
        // The short prompt's rows are all trivial (live <= 1024): nothing is gathered.
        assert!(calls[1].keys <= TOPK);
        // Rows before position 4099 are trivial even in a scored call.
        let head = span(0..2048, 3072, 2048, 0);
        let bounds = row_bounds(&head);
        assert_eq!(bounds.iter().filter(|bound| bound.0 > TOPK).count(), 5120 - 4099);
        assert_eq!(plan_calls(&[head], 2048, 2048).unwrap()[0].keys, 1280);
    }

    #[test]
    fn calls_refuse_spans_that_differ_from_the_block() {
        let ok = [span(0..1024, 4096, 1024, 0)];
        assert!(plan_calls(&ok, 1024, 1024).is_ok());
        assert!(plan_calls(&[], 0, 1024).is_err());
        assert!(plan_calls(&ok, 1023, 1024).is_err());
        assert!(plan_calls(&ok, 1024, 512).is_err());
        assert!(plan_calls(&[span(1..1024, 4096, 1023, 0)], 1024, 1024).is_err());
        assert!(plan_calls(&[span(0..1024, 4096, 1025, 0)], 1024, 1024).is_err());
        assert!(plan_calls(&[span(0..1024, 4096, 0, 0)], 1024, 1024).is_err());
        let gap = [span(0..512, 0, 512, 0), span(513..1024, 0, 511, 1)];
        assert!(plan_calls(&gap, 1024, 1024).is_err());
        // Past the long table: 262,145 live entries.
        assert!(plan_calls(&[span(0..4, 1 << 20, 4, 0)], 4, 1024).is_err());
        assert_eq!(plan_calls(&[span(0..4, (1 << 20) - 4, 4, 0)], 4, 1024).unwrap()[0].keys, MAX_KEYS);
        assert!(plan_calls(&[span(0..8193, 0, 8193, 0)], 8193, 8193).is_err());
        assert!(plan_calls(&[span(0..4096, 0, 4096, 0)], 4096, 4096).is_ok());
    }

    /// Long prefill blocks: one 8192-row span is one call. The first long block (positions
    /// 2048..10240, across the short context) gathers 2,560 entries; the block ending at 1M
    /// gathers the whole table; a span past 8192 rows or a block past its capacity is refused.
    #[test]
    fn long_block_spans_are_one_call_each() {
        assert_eq!(MAX_ROWS, 8192);
        let first = [span(0..8192, 2048, 8192, 0)];
        assert_eq!(plan_calls(&first, 8192, 8192).unwrap(), [NonpagedCall { rows: 0..8192, keys: 2560, table_row: 8191 }]);
        let last = [span(0..8192, (1 << 20) - 8192, 8192, 0)];
        assert_eq!(plan_calls(&last, 8192, 8192).unwrap(), [NonpagedCall { rows: 0..8192, keys: MAX_KEYS, table_row: 8191 }]);
        // A 1M tail beside a short prompt's span in one block.
        let shared = [span(0..6000, (1 << 20) - 6000, 6000, 0), span(6000..6100, 0, 100, 1)];
        let calls = plan_calls(&shared, 6100, 8192).unwrap();
        assert_eq!(calls[0], NonpagedCall { rows: 0..6000, keys: MAX_KEYS, table_row: 5999 });
        assert_eq!(calls[1].rows, 6000..6100);
        assert!(plan_calls(&first, 8192, 2048).is_err(), "a 2048-row capacity refuses the block");
    }

    /// The bridge header's compiled bounds are the engine's (the bridge reports them at open and
    /// is refused otherwise), and the validator's rows-per-block rule gives the shapes its build's
    /// CPU self-check validates: the first long block (8192 rows, 2,560 keys), the block ending at
    /// 1M, a 6127-row tail, a 2048-row block and a short span.
    #[test]
    fn the_native_header_bounds_are_the_engines() {
        let header = include_str!("../../../ig-kernels/cuda/pro_r1/pro_c4_nonpaged_long.h");
        let value = |name: &str| -> usize {
            let line = header.lines().find(|line| line.trim_start().starts_with(&format!("{name} ="))).unwrap();
            line.split('=').nth(1).unwrap().trim().trim_end_matches(',').trim().parse().unwrap()
        };
        assert_eq!(value("DS_C4_NPL_MAX_ROWS"), MAX_ROWS);
        assert_eq!((value("DS_C4_NPL_TABLE"), value("DS_C4_NPL_PAGE")), (TABLE, PAGE));
        assert_eq!(value("DS_C4_NPL_MAX_ARENA_PAGES"), MAX_ARENA_PAGES);
        let budget = 512 << 20;
        for (rows, expected) in [(8192, 512), (6127, 512), (2048, 512), (100, 100)] {
            assert_eq!(call_rows_per_block(rows, budget), expected, "{rows}");
        }
    }

    /// The bridge ABI: the C structs' layout and the workspace size.
    #[test]
    fn the_bridge_abi_keeps_its_layout() {
        assert_eq!(std::mem::size_of::<Shape>(), 24);
        assert_eq!(std::mem::offset_of!(Shape, logits_budget_bytes), 16);
        assert_eq!(std::mem::size_of::<[Span; 11]>(), 11 * 16);
        assert_eq!(workspace_bytes(), 8192 * (8192 + 256 + 4) + 262_144 * 132 + 8193 * 8 + 16);
        assert!(workspace_bytes() < 100 << 20);
    }
}
