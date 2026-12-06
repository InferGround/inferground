//! R2 D-5 O-2: the verify step's core attention metadata built in-graph by
//! SGLang's own kernels, as `deepseek_v4_backend.make_core_attn_metadata`
//! does for TARGET_VERIFY: `_page_table_positions`, `_causal_swa_page_indices`
//! and `_init_compressed_attn_metadata` read device `req_to_token` and
//! `full_to_swa` tables; torch ops cast the positions to int64 and take each
//! row's SWA write slot (its newest window slot, disabled on padding rows).
//!
//! Layout: a "full" page is the C4 /
//! C128 book page of a logical 256-position page (the two pools share one
//! book); `req_to_token[slot][pos] = full * 256 + pos % 256` and
//! `full_to_swa[full * 256 + o] = swa * 256 + o` while the SWA page is live.
//! Request row 32 is the padding request: its position 0 maps to an extra
//! full page whose first slot is slot 0 of the read-only SWA sentinel page.
//! The host uploads table pages when a slot's pages change, as SGLang's
//! allocator writes `req_to_token` when it assigns pages.
//!
//! Rows follow the 64-row verify lanes `[bonus 0..31 | draft 0..31]`.
//! O-2b (`IG_PRO_VERIFY_CORE_META=shadow`) runs it beside the host-staged
//! per-layer path and compares both byte for byte after each replay; O-2c
//! (`=1`) binds every verify layer's metadata outputs to it.
use super::*;
use crate::pro_paged_kv::{CachePool, PagedKv};
use crate::pro_schedule::{RequestId, StepId};
use crate::real::pro_d4a::{CompressPlanDecodeArgs, D4aManifest, D4aRuntime, TorchOps, TritonKernel, TritonValue};
use crate::real::pro_packed_attention::{
    ProB32CompressMetadata, COMPRESS_C128_OUT, COMPRESS_C128_PLAN, COMPRESS_C4_OUT, COMPRESS_C4_PLAN,
    COMPRESS_STEP_BYTES,
};

const ROWS: usize = 2 * LANE_ROWS;
const SLOTS: usize = 32;
const PAD_REQUEST: usize = SLOTS;
const PAGE: usize = 256;
const SWA_WINDOW: usize = 128;
/// `req_to_token` row stride of the short geometry; the page table spans 64 pages so the
/// C128 page indices are `[rows, 128]`, the per-layer metadata's padded width.
const RT_STRIDE: usize = 16_384;
const UNSET: u32 = u32::MAX;
/// The C4 indexer's page table width, rows per C4 page and sparse top-k.
const C4_TABLE: usize = crate::real::pro_packed_attention::C4_TABLE;
const C4_PAGE: usize = 64;
const C4_TOPK: usize = 1024;

/// The request rows the core metadata is built for. The short geometry is today's (the
/// constants above); the long one serves the long verify graph to 1,048,576 positions. The
/// three SGLang Triton kernels (`HPTQXRHM`, `6CXZ57RI`, `EU4NJTNK`, the most general cached
/// variants) take every width below as a runtime argument (`rt_stride`, `num_pages`,
/// `max_pages`, `c128_cur_max_seq_len` are unspecialized; only `page_size` 256 and
/// `swa_window` 128 must stay 0 mod 16), as do the torch ops and the compress plan, so the
/// long instance reuses the same cubins with long arguments and long buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::real::pro_model) struct CoreGeometry {
    /// `req_to_token` row stride: the positions one request row holds.
    pub(in crate::real::pro_model) rt_stride: usize,
    /// The C4 indexer page table width (`[rows, c4_table]`).
    pub(in crate::real::pro_model) c4_table: usize,
}

impl CoreGeometry {
    pub(in crate::real::pro_model) const SHORT: Self = Self { rt_stride: RT_STRIDE, c4_table: C4_TABLE };
    pub(in crate::real::pro_model) const LONG: Self = Self {
        rt_stride: crate::pro_geometry::LONG_MAX_CONTEXT,
        c4_table: crate::pro_geometry::LONG_TABLE_PAGES,
    };

    /// Pages of one request row (the SGLang page table width).
    pub(in crate::real::pro_model) const fn num_pages(self) -> usize {
        self.rt_stride / PAGE
    }

    /// The C128 page index width: two C128 rows per page.
    pub(in crate::real::pro_model) const fn c128_width(self) -> usize {
        2 * self.num_pages()
    }

    /// The compared outputs at this geometry, as [`CORE_FIELDS`].
    pub(in crate::real::pro_model) const fn core_fields(self) -> [(&'static str, usize); 6] {
        [
            ("positions", 8),
            ("swa_write_slots", 4),
            ("swa_indices", SWA_WINDOW * 4),
            ("swa_lengths", 4),
            ("c128_indices", self.c128_width() * 4),
            ("c128_lengths", 4),
        ]
    }

    /// Bytes of the C4 indexer outputs of all rows, as [`c4_bytes`].
    pub(in crate::real::pro_model) const fn c4_bytes(self) -> usize {
        ROWS * (8 + 4 + 4 + self.c4_table * 4)
    }

    /// The C4 indexer outputs at this geometry, as [`C4_FIELDS`].
    pub(in crate::real::pro_model) const fn c4_fields(self) -> [(&'static str, usize); 4] {
        [("c4_positions", 8), ("c4_live", 4), ("c4_lengths", 4), ("c4_table", self.c4_table * 4)]
    }
}

// The short geometry is today's: 64 row pages and C128 rows 128 wide, the 9,472-context
// metadata's padded width. The long one: 4,096 pages and 8,192 C128 rows, as the long
// FlashMLA instance's C128 decode width.
const _: () = assert!(CoreGeometry::SHORT.num_pages() == 64 && CoreGeometry::SHORT.c128_width() == 128);
const _: () = assert!(CoreGeometry::LONG.num_pages() == crate::pro_geometry::LONG_TABLE_PAGES
    && CoreGeometry::LONG.c128_width() == crate::pro_geometry::LONG_C128_ENTRIES);

/// `IG_PRO_VERIFY_CORE_META`: `shadow` builds the core metadata beside the
/// host-staged path and compares them (O-2b); `1` makes every verify layer
/// read it (O-2c). Needs the single-pass attention and `IG_PRO_D4A_MANIFEST`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::real::pro_model) enum CoreMetaMode {
    Shadow,
    Switch,
}

pub(in crate::real::pro_model) fn core_meta_mode() -> Result<Option<CoreMetaMode>> {
    match std::env::var("IG_PRO_VERIFY_CORE_META").as_deref() {
        Err(_) | Ok("0") => Ok(None),
        Ok("shadow") => Ok(Some(CoreMetaMode::Shadow)),
        Ok("1") => Ok(Some(CoreMetaMode::Switch)),
        Ok(other) => Err(format!("IG_PRO_VERIFY_CORE_META={other} is neither 0, shadow nor 1").into()),
    }
}

/// `IG_PRO_VERIFY_SLOT_STATE=shadow` (O-5a): the per-slot device step state
/// beside the host-staged rows; needs the core metadata, the device state
/// and the NextN graph.
pub(in crate::real::pro_model) fn slot_state_shadow() -> bool {
    std::env::var("IG_PRO_VERIFY_SLOT_STATE").as_deref() == Ok("shadow")
}

/// Slot table entries: the 32 slots and the padding request.
const SLOT_TABLE: usize = SLOTS + 1;

/// O-5a readback: device lengths and tokens, then host-staged lengths and
/// tokens (`[64]` i32 each).
pub(in crate::real::pro_model) const SLOT_BYTES: usize = 4 * ROWS * 4;

/// O-5a: SGLang's FutureMap (`managers/overlap_utils.py`) for one verify
/// bucket: each slot's committed length, bonus and NextN draft, written by
/// the graph after a verify step and read by the next step's rows.
struct SlotState {
    lengths: DeviceBuf,
    bonus: DeviceBuf,
    draft: DeviceBuf,
    /// Pinned staging, `[SLOT_TABLE]` x (i64 length, i32 bonus, i32 draft).
    host: DeviceBuf,
    gathered: DeviceBuf,
    device_lengths: DeviceBuf,
    device_tokens: DeviceBuf,
    draft_scratch: DeviceBuf,
    /// The request (and its slot generation) whose state the device tables
    /// hold after the last replay.
    valid: [Option<(RequestId, u64)>; SLOTS],
    /// Requests (and slot generations) of the uniform verify step staged last, by slot.
    staged: [Option<(RequestId, u64)>; SLOTS],
    uniform: bool,
    last_step: Option<StepId>,
    /// Rows whose slot state the device held at stage time.
    checked: [bool; ROWS],
    checks: SlotChecks,
}

/// O-5a comparison counters.
#[derive(Default)]
pub(in crate::real::pro_model) struct SlotChecks {
    replays: u64,
    rows: u64,
    mismatched_rows: u64,
    reported: u32,
}

impl SlotChecks {
    /// `payload` is [`SLOT_BYTES`]: device lengths, device tokens, host
    /// lengths, host tokens; `checked` marks the compared rows.
    pub(in crate::real::pro_model) fn record(&mut self, payload: &[u8], checked: &[bool; ROWS]) -> Result<()> {
        if payload.len() != SLOT_BYTES {
            return Err("Pro verify slot state payload differs in size".into());
        }
        let word = |part: usize, row: usize| {
            let at = (part * ROWS + row) * 4;
            i32::from_le_bytes(payload[at..at + 4].try_into().expect("4 bytes"))
        };
        self.replays += 1;
        for row in (0..ROWS).filter(|&row| checked[row]) {
            self.rows += 1;
            let (device, host) = ((word(0, row), word(1, row)), (word(2, row), word(3, row)));
            if device != host {
                self.mismatched_rows += 1;
                if self.reported < 8 {
                    self.reported += 1;
                    eprintln!("PRO_VERIFY_SLOT_STATE mismatch replay={} row={row} device(len,token)={device:?} \
                        host={host:?}", self.replays);
                }
            }
        }
        if self.replays.is_multiple_of(200) {
            eprintln!("PRO_VERIFY_SLOT_STATE replays={} rows={} mismatched_rows={}", self.replays, self.rows,
                self.mismatched_rows);
        }
        Ok(())
    }
}

/// The compared outputs, in readback order: (name, bytes per row).
pub(in crate::real::pro_model) const CORE_FIELDS: [(&str, usize); 6] = CoreGeometry::SHORT.core_fields();

/// R2 D-5 O-3a: each lane's compressor step `[c4 PlanD | c128 PlanD | c4 out
/// | c128 out]`, built in-graph by SGLang's `plan_compress_decode` (one
/// decode row per verify row, as the host path builds them) and compared on
/// real rows: (name, offset, bytes per row).
const COMPRESS_FIELDS: [(&str, usize, usize); 4] = [
    ("c4_plan", COMPRESS_C4_PLAN, 16),
    ("c128_plan", COMPRESS_C128_PLAN, 16),
    ("c4_out", COMPRESS_C4_OUT, 8),
    ("c128_out", COMPRESS_C128_OUT, 8),
];

pub(in crate::real::pro_model) const COMPRESS_BYTES: usize = LANES * COMPRESS_STEP_BYTES;

/// R2 D-5 O-4: the C4 indexer metadata of every row, compared with the first
/// C4 layer's two host-staged scores: (name, bytes per row).
pub(in crate::real::pro_model) const C4_FIELDS: [(&str, usize); 4] = CoreGeometry::SHORT.c4_fields();

pub(in crate::real::pro_model) const fn c4_bytes() -> usize {
    CoreGeometry::SHORT.c4_bytes()
}

/// The outputs C4 scores bind before the core metadata opens: positions
/// (`[64]` i64, also the RoPE positions), live rows, sparse lengths and the
/// page table (`[64]`, `[64]`, `[64, 37]` i32).
pub(in crate::real::pro_model) struct CoreShared {
    positions: DeviceBuf,
    c4_live: DeviceBuf,
    c4_lengths: DeviceBuf,
    c4_table: DeviceBuf,
}

impl CoreShared {
    pub(in crate::real::pro_model) fn allocate(owner: &ProOperatorOwner) -> Result<Self> {
        Self::allocate_for(owner, CoreGeometry::SHORT)
    }

    /// The shared outputs of a core metadata of `geometry` (the C4 page table's width).
    pub(in crate::real::pro_model) fn allocate_for(owner: &ProOperatorOwner, geometry: CoreGeometry) -> Result<Self> {
        Ok(Self {
            positions: zero(owner, ROWS * 8)?,
            c4_live: zero(owner, ROWS * 4)?,
            c4_lengths: zero(owner, ROWS * 4)?,
            c4_table: zero(owner, ROWS * geometry.c4_table * 4)?,
        })
    }

    pub(in crate::real::pro_model) fn c4(&self) -> super::super::b32_attention_graph::SharedC4<'_> {
        super::super::b32_attention_graph::SharedC4 {
            positions: &self.positions,
            live: &self.c4_live,
            lengths: &self.c4_lengths,
            table: &self.c4_table,
        }
    }
}

pub(in crate::real::pro_model) const fn core_bytes() -> usize {
    let mut total = 0;
    let mut index = 0;
    while index < CORE_FIELDS.len() {
        total += ROWS * CORE_FIELDS[index].1;
        index += 1;
    }
    total
}

/// One slot's uploaded `req_to_token` row.
#[derive(Default)]
struct SlotMirror {
    /// The request and the slot generation it was admitted under: a request
    /// retracted and admitted again into the same slot holds new pages.
    request: Option<(RequestId, u64)>,
    /// Full page of each uploaded logical page.
    full: Vec<u32>,
}

/// What the device tables hold, so a step uploads only changed pages.
struct TableMirror {
    slots: Vec<SlotMirror>,
    /// SWA page each full page's `full_to_swa` page maps to.
    swa: Vec<u32>,
    /// Pages of one request row.
    num_pages: usize,
}

/// One planned upload: `req_to_token[slot][first * 256 ..]` for `full` pages,
/// or one `full_to_swa` page.
#[derive(Debug, PartialEq, Eq)]
enum TableWrite {
    Request { slot: usize, first: usize, full: Vec<u32> },
    Swa { full: u32, swa: u32 },
}

impl TableMirror {
    #[cfg(test)]
    fn new(full_pages: usize) -> Self {
        Self::with_row_pages(full_pages, CoreGeometry::SHORT.num_pages())
    }

    fn with_row_pages(full_pages: usize, num_pages: usize) -> Self {
        Self { slots: (0..SLOTS).map(|_| SlotMirror::default()).collect(), swa: vec![UNSET; full_pages], num_pages }
    }

    /// Plan the uploads row `position` of `slot` (request `request`, admitted
    /// under slot generation `generation`) needs: every logical page through
    /// the position's, and the SWA pages of its window. `page(logical)` is the
    /// (full page, live SWA page) of the slot.
    fn plan(
        &mut self, slot: usize, request: RequestId, generation: u64, position: usize,
        page: impl Fn(usize) -> Result<(u32, Option<u32>)>, writes: &mut Vec<TableWrite>,
    ) -> Result<()> {
        let mirror = self.slots.get_mut(slot).ok_or("Pro verify core metadata slot exceeds 32")?;
        if mirror.request != Some((request, generation)) {
            mirror.request = Some((request, generation));
            mirror.full.clear();
        }
        let last = position / PAGE;
        if last >= self.num_pages {
            return Err("Pro verify core metadata position exceeds the request row".into());
        }
        // A request's full pages never move while it holds the slot: upload new ones.
        let first = mirror.full.len();
        if first <= last {
            let mut full = Vec::with_capacity(last + 1 - first);
            for logical in first..=last {
                full.push(page(logical)?.0);
            }
            mirror.full.extend_from_slice(&full);
            writes.push(TableWrite::Request { slot, first, full });
        }
        let window = position.saturating_sub(SWA_WINDOW - 1) / PAGE;
        for logical in window..=last {
            let (full, swa) = page(logical)?;
            let swa = swa.ok_or("Pro verify core metadata window SWA page is not live")?;
            if mirror.full[logical] != full {
                return Err("Pro verify core metadata full page moved under a live request".into());
            }
            let entry = self.swa.get_mut(full as usize).ok_or("Pro verify core metadata full page is outside the book")?;
            if *entry != swa {
                *entry = swa;
                writes.push(TableWrite::Swa { full, swa });
            }
        }
        Ok(())
    }
}

/// Row `index`'s (request row, causal length): real rows `(slot, position + 1)`.
fn staged_rows(rows: &[Option<(usize, usize)>; ROWS]) -> Result<([i32; ROWS], [i64; ROWS])> {
    let mut lengths = [1i32; ROWS];
    let mut requests = [PAD_REQUEST as i64; ROWS];
    for (index, row) in rows.iter().enumerate() {
        if let Some((slot, position)) = *row {
            lengths[index] = i32::try_from(position + 1)?;
            requests[index] = slot as i64;
        }
    }
    Ok((lengths, requests))
}

pub(in crate::real::pro_model) struct VerifyCoreMetadata {
    owner: ProOperatorOwner,
    /// The request rows this metadata is built for.
    geometry: CoreGeometry,
    pages_kernel: TritonKernel,
    swa_kernel: TritonKernel,
    compressed_kernel: TritonKernel,
    torch: TorchOps,
    /// `[33, 16384]` i32 and its pinned staging mirror.
    req_to_token: DeviceBuf,
    host_req_to_token: DeviceBuf,
    /// `[(full pages + 1) * 256]` i64 and its pinned staging mirror.
    full_to_swa: DeviceBuf,
    host_full_to_swa: DeviceBuf,
    mirror: TableMirror,
    /// This step's rows, collected lane by lane.
    rows: [Option<(usize, usize)>; ROWS],
    seq_lens: DeviceBuf,
    req_pool: DeviceBuf,
    host_rows: DeviceBuf,
    copies: ig_kernels::CopyBatch,
    seq_lens_out: DeviceBuf,
    positions32: DeviceBuf,
    page_table: DeviceBuf,
    topk: DeviceBuf,
    swa_indices: DeviceBuf,
    raw_out_loc: DeviceBuf,
    c4_out_loc: DeviceBuf,
    c4_positions: DeviceBuf,
    c4_clamp: DeviceBuf,
    c128_out_loc: DeviceBuf,
    c128_positions: DeviceBuf,
    c128_raw: DeviceBuf,
    c128_clamp: DeviceBuf,
    c128_indices: DeviceBuf,
    /// positions, C4 live rows, sparse lengths and page table.
    shared: CoreShared,
    c4_columns: DeviceBuf,
    c4_used: DeviceBuf,
    c4_mask: DeviceBuf,
    swa_write_slots: DeviceBuf,
    padding_mask: DeviceBuf,
    /// O-3a: the cache location of each row, as int32 scratch.
    out_index: DeviceBuf,
    out_gathered: DeviceBuf,
    seq_lens64: DeviceBuf,
    remainder: DeviceBuf,
    boundary_mask: DeviceBuf,
    /// Both lanes' compressor steps, `[LANES][COMPRESS_STEP_BYTES]`.
    compress: DeviceBuf,
    /// O-5a: the per-slot device step state, when enabled.
    slot: Option<SlotState>,
    _runtime: D4aRuntime,
}

fn le_bytes<T: Copy, const N: usize>(values: impl IntoIterator<Item = T>, bytes: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    values.into_iter().flat_map(bytes).collect()
}

impl VerifyCoreMetadata {
    /// `tvm_ffi` is the `libtvm_ffi.so` the B32 bridges loaded (open after them).
    pub(in crate::real::pro_model) fn allocate(
        owner: &ProOperatorOwner, pages: &PagedKv, tvm_ffi: &std::path::Path, shared: CoreShared,
    ) -> Result<Self> {
        let full_pages = pages.layout(CachePool::C4).pages as usize;
        Self::allocate_for(owner, pages, tvm_ffi, shared, CoreGeometry::SHORT, full_pages)
    }

    /// The core metadata of `geometry` over `full_pages` compressed book pages: the short
    /// metadata covers the page book's short region, the long one the whole arena (short and
    /// long regions). The padding request's full page is the first id past them.
    pub(in crate::real::pro_model) fn allocate_for(
        owner: &ProOperatorOwner, pages: &PagedKv, tvm_ffi: &std::path::Path, shared: CoreShared,
        geometry: CoreGeometry, full_pages: usize,
    ) -> Result<Self> {
        owner.check()?;
        let config = pages.config();
        let padding_swa = pages.b32_padding_swa_page().ok_or("Pro verify core metadata needs the SWA sentinel page")?;
        if config.slots != SLOTS || config.max_context > geometry.rt_stride {
            return Err("Pro verify core metadata needs 32 slots within the request row".into());
        }
        if shared.c4_table.bytes() != ROWS * geometry.c4_table * 4 {
            return Err("Pro verify core metadata shared C4 table differs from its geometry".into());
        }
        let manifest = D4aManifest::from_env()?.ok_or("IG_PRO_VERIFY_CORE_META needs IG_PRO_D4A_MANIFEST")?;
        let torch = TorchOps::open(&manifest)?;
        let runtime = D4aRuntime::open_with_runtime(manifest, tvm_ffi)?;
        let device = owner.device;
        // Receipt variants: seq_lens i32, req_pool i64, req_to_token i32,
        // full_to_swa i64, raw_out_loc i64, page indices computed.
        let pages_kernel = runtime.triton_kernel(device, "_page_table_positions_kernel", "HPTQXRHM")?;
        let swa_kernel = runtime.triton_kernel(device, "_causal_swa_page_indices_kernel", "6CXZ57RI")?;
        let compressed_kernel = runtime.triton_kernel(device, "_init_compressed_attn_metadata_kernel", "EU4NJTNK")?;
        let book_pages = pages.layout(CachePool::C4).pages as usize;
        if pages.layout(CachePool::C128).pages as usize != book_pages || full_pages < book_pages {
            return Err("Pro verify core metadata needs one shared C4 / C128 page book".into());
        }
        let padding_full = full_pages;
        let request_bytes = (SLOTS + 1) * geometry.rt_stride * 4;
        let swa_bytes = (full_pages + 1) * PAGE * 8;
        let mut req_to_token = zero(owner, request_bytes)?;
        let host_req_to_token = DeviceBuf::alloc_pinned(request_bytes)?;
        let mut full_to_swa = allocate(owner, swa_bytes)?;
        let host_full_to_swa = DeviceBuf::alloc_pinned(swa_bytes)?;
        full_to_swa.write(0, &le_bytes(std::iter::repeat_n(-1i64, (full_pages + 1) * PAGE), i64::to_le_bytes))?;
        req_to_token.write(PAD_REQUEST * geometry.rt_stride * 4, &(i32::try_from(padding_full * PAGE)?).to_le_bytes())?;
        full_to_swa.write(padding_full * PAGE * 8, &((padding_swa as usize * PAGE) as i64).to_le_bytes())?;
        // Startup rows are all padding.
        let rows = [None; ROWS];
        let (lengths, requests) = staged_rows(&rows)?;
        let mut seq_lens = allocate(owner, ROWS * 4)?;
        seq_lens.write(0, &le_bytes(lengths, i32::to_le_bytes))?;
        let mut req_pool = allocate(owner, ROWS * 8)?;
        req_pool.write(0, &le_bytes(requests, i64::to_le_bytes))?;
        Ok(Self {
            owner: owner.child(),
            geometry,
            pages_kernel,
            swa_kernel,
            compressed_kernel,
            torch,
            req_to_token,
            host_req_to_token,
            full_to_swa,
            host_full_to_swa,
            mirror: TableMirror::with_row_pages(full_pages, geometry.num_pages()),
            rows,
            seq_lens,
            req_pool,
            host_rows: DeviceBuf::alloc_pinned(ROWS * 12)?,
            copies: ig_kernels::CopyBatch::default(),
            seq_lens_out: zero(owner, ROWS * 4)?,
            positions32: zero(owner, ROWS * 4)?,
            page_table: zero(owner, ROWS * geometry.num_pages() * 4)?,
            topk: zero(owner, ROWS * 4)?,
            swa_indices: zero(owner, ROWS * SWA_WINDOW * 4)?,
            raw_out_loc: zero(owner, ROWS * 8)?,
            c4_out_loc: zero(owner, ROWS * 8)?,
            c4_positions: zero(owner, ROWS * 4)?,
            c4_clamp: zero(owner, ROWS * 4)?,
            c128_out_loc: zero(owner, ROWS * 8)?,
            c128_positions: zero(owner, ROWS * 4)?,
            c128_raw: zero(owner, ROWS * 4)?,
            c128_clamp: zero(owner, ROWS * 4)?,
            c128_indices: zero(owner, ROWS * geometry.c128_width() * 4)?,
            shared,
            c4_columns: {
                let mut columns = allocate(owner, geometry.c4_table * 4)?;
                columns.write(0, &le_bytes((0..i32::try_from(geometry.c4_table)?).collect::<Vec<_>>(), i32::to_le_bytes))?;
                columns
            },
            c4_used: zero(owner, ROWS * 4)?,
            c4_mask: zero(owner, ROWS * geometry.c4_table)?,
            swa_write_slots: zero(owner, ROWS * 4)?,
            padding_mask: zero(owner, ROWS)?,
            out_index: zero(owner, ROWS * 8)?,
            out_gathered: zero(owner, ROWS * 4)?,
            seq_lens64: zero(owner, ROWS * 8)?,
            remainder: zero(owner, ROWS * 4)?,
            boundary_mask: zero(owner, ROWS)?,
            compress: zero(owner, COMPRESS_BYTES)?,
            slot: if slot_state_shadow() {
                Some(SlotState {
                    lengths: zero(owner, SLOT_TABLE * 8)?,
                    bonus: zero(owner, SLOT_TABLE * 4)?,
                    draft: zero(owner, SLOT_TABLE * 4)?,
                    host: DeviceBuf::alloc_pinned(SLOT_TABLE * 16)?,
                    gathered: zero(owner, ROWS * 8)?,
                    device_lengths: zero(owner, ROWS * 4)?,
                    device_tokens: zero(owner, ROWS * 4)?,
                    draft_scratch: zero(owner, LANE_ROWS * 4)?,
                    valid: [None; SLOTS],
                    staged: [None; SLOTS],
                    uniform: false,
                    last_step: None,
                    checked: [false; ROWS],
                    checks: SlotChecks::default(),
                })
            } else {
                None
            },
            _runtime: runtime,
        })
    }

    /// Collect verify lane `lane`'s rows from the row view selected on
    /// `pages` (`None` stages an idle lane) and plan their table uploads.
    pub(in crate::real::pro_model) fn collect(
        &mut self, pages: Option<(&PagedKv, StepId)>, lane: usize, tokens: &[i32],
    ) -> Result<()> {
        self.owner.check()?;
        if lane >= LANES {
            return Err("Pro verify core metadata lane exceeds two".into());
        }
        let base = lane * LANE_ROWS;
        self.rows[base..base + LANE_ROWS].fill(None);
        if let Some(slot) = self.slot.as_mut() {
            slot.checked[base..base + LANE_ROWS].fill(false);
        }
        let Some((pages, step)) = pages else { return Ok(()) };
        let mut writes = Vec::new();
        for (row, (span, mapped)) in pages.dispatched_rows(step)?.enumerate() {
            if row >= LANE_ROWS || span.positions.len() != 1 || mapped.slot_index() != span.slot.index
                || tokens.len() <= row
            {
                return Err("Pro verify core metadata lane row differs from a one-position view".into());
            }
            let (slot, position) = (span.slot.index, span.positions.start);
            let holder = (span.request, span.slot.generation);
            self.mirror.plan(slot, span.request, span.slot.generation, position,
                |logical| Ok(mapped.full_and_swa_page(logical)?), &mut writes)?;
            self.rows[base + row] = Some((slot, position));
            if let Some(state) = self.slot.as_mut() {
                // A slot the device holds is compared; any other is seeded
                // from the host: lane 0 its length and bonus, lane 1 its draft.
                if state.valid[slot] == Some(holder) {
                    state.checked[base + row] = true;
                } else {
                    let entry = slot * 16;
                    let token = tokens[row].to_le_bytes();
                    if lane == 0 {
                        let length = i64::try_from(position)?.to_le_bytes();
                        self.copies.push_h2d(&mut state.lengths, slot * 8, &length, &state.host, entry)?;
                        self.copies.push_h2d(&mut state.bonus, slot * 4, &token, &state.host, entry + 8)?;
                    } else {
                        self.copies.push_h2d(&mut state.draft, slot * 4, &token, &state.host, entry + 12)?;
                    }
                }
                if lane == 0 {
                    state.staged[slot] = Some(holder);
                }
            }
        }
        for write in writes {
            match write {
                TableWrite::Request { slot, first, full } => {
                    let values = full.iter().flat_map(|&page| (0..PAGE).map(move |o| (page as usize * PAGE + o) as i32));
                    let offset = (slot * self.geometry.rt_stride + first * PAGE) * 4;
                    self.copies.push_h2d(&mut self.req_to_token, offset, &le_bytes(values, i32::to_le_bytes),
                        &self.host_req_to_token, offset)?;
                }
                TableWrite::Swa { full, swa } => {
                    let values = (0..PAGE).map(|o| (swa as usize * PAGE + o) as i64);
                    let offset = full as usize * PAGE * 8;
                    self.copies.push_h2d(&mut self.full_to_swa, offset, &le_bytes(values, i64::to_le_bytes),
                        &self.host_full_to_swa, offset)?;
                }
            }
        }
        Ok(())
    }

    /// Queue this step's rows after both lanes were collected and issue
    /// every upload on `stream`.
    ///
    /// # Safety
    /// The previous replay drained; submit on the replay stream.
    pub(in crate::real::pro_model) unsafe fn submit(&mut self, stream: &SideStream) -> Result<()> {
        self.owner.check()?;
        stream.require_outside_capture()?;
        let (lengths, requests) = staged_rows(&self.rows)?;
        self.copies.push_h2d(&mut self.seq_lens, 0, &le_bytes(lengths, i32::to_le_bytes), &self.host_rows, 0)?;
        self.copies.push_h2d(&mut self.req_pool, 0, &le_bytes(requests, i64::to_le_bytes), &self.host_rows, ROWS * 4)?;
        unsafe { self.copies.submit(stream)? };
        Ok(())
    }

    /// The in-graph metadata of one replay.
    ///
    /// # Safety
    /// Capture on the origin stream; keep every owner through graph destruction.
    pub(in crate::real::pro_model) unsafe fn enqueue(&mut self, stream: &SideStream) -> Result<()> {
        self.owner.check()?;
        let device = self.owner.device;
        let pointer = |buffer: &DeviceBuf| TritonValue::Pointer(buffer.ptr() as usize);
        let int = |value: usize| -> Result<TritonValue> { Ok(TritonValue::I32(i32::try_from(value)?)) };
        let grid = [ROWS as u32, 1, 1];
        let CoreGeometry { rt_stride, c4_table } = self.geometry;
        let (num_pages, c128_width) = (self.geometry.num_pages(), self.geometry.c128_width());
        unsafe {
            // build_page_table_positions_triton(max_seq_len = 16384, page_size 256, SWA_WINDOW).
            self.pages_kernel.launch(grid, &[
                pointer(&self.req_to_token), pointer(&self.req_pool), pointer(&self.seq_lens),
                pointer(&self.seq_lens_out), pointer(&self.positions32), pointer(&self.page_table), pointer(&self.topk),
                int(rt_stride)?, int(num_pages)?, int(PAGE)?, int(SWA_WINDOW)?,
            ], stream.raw())?;
            // build_causal_swa_page_indices_triton without a replay floor: the
            // unused floor slot takes seq_lens_casual, as SGLang passes.
            self.swa_kernel.launch(grid, &[
                pointer(&self.req_to_token), pointer(&self.full_to_swa), pointer(&self.req_pool),
                pointer(&self.seq_lens_out), pointer(&self.seq_lens_out), pointer(&self.swa_indices),
                int(rt_stride)?, int(SWA_WINDOW)?, int(SWA_WINDOW)?,
            ], stream.raw())?;
            self.torch.cast_i32_i64(&self.positions32, &mut self.shared.positions, ROWS, device, stream.raw())?;
            // The verify out_cache_loc: req_to_token[req_pool, position].
            self.torch.gather_i32_i64(&self.req_to_token, rt_stride, &self.req_pool, &self.shared.positions,
                &mut self.out_index, &mut self.out_gathered, &mut self.raw_out_loc, ROWS, device, stream.raw())?;
            // _init_compression_metadata_triton(compute_page_indices) on
            // every row's write location.
            self.compressed_kernel.launch(grid, &[
                pointer(&self.seq_lens_out), pointer(&self.positions32), pointer(&self.raw_out_loc),
                pointer(&self.page_table), pointer(&self.c4_out_loc), pointer(&self.c4_positions),
                pointer(&self.shared.c4_live), pointer(&self.c4_clamp), pointer(&self.c128_out_loc),
                pointer(&self.c128_positions), pointer(&self.c128_raw), pointer(&self.c128_clamp),
                pointer(&self.c128_indices), int(ROWS)?, int(ROWS)?, int(num_pages)?, int(c128_width)?,
            ], stream.raw())?;
            self.torch.masked_column_i32(&self.swa_indices, SWA_WINDOW, &self.req_pool, PAD_REQUEST as i64, -1,
                &mut self.padding_mask, &mut self.swa_write_slots, ROWS, device, stream.raw())?;
            if let Some(state) = self.slot.as_mut() {
                // O-5a: this step's rows from the slot state the last step left.
                self.torch.load_slot_rows(&state.lengths, &state.bonus, &state.draft, SLOT_TABLE, &self.req_pool,
                    &self.padding_mask, &mut state.gathered, &mut state.device_lengths, &mut state.device_tokens,
                    LANE_ROWS, device, stream.raw())?;
            }
            self.enqueue_compress(stream)?;
            // O-4: init_flashmla_related's sparse lengths and the C4 page
            // table's live pages for the indexer.
            self.torch.c4_index_metadata(&self.c4_clamp, &self.shared.c4_live, &self.page_table, num_pages,
                &self.c4_columns, C4_TOPK, C4_PAGE, &mut self.c4_used, &mut self.c4_mask,
                &mut self.shared.c4_lengths, &mut self.shared.c4_table, ROWS, c4_table, device, stream.raw())?;
        }
        Ok(())
    }

    /// O-4: the C4 indexer metadata in [`C4_FIELDS`] order.
    pub(in crate::real::pro_model) fn c4_outputs(&self) -> [&DeviceBuf; 4] {
        [&self.shared.positions, &self.shared.c4_live, &self.shared.c4_lengths, &self.shared.c4_table]
    }

    /// O-3a: each lane's compressor decode plans (SGLang
    /// `CompressorDecodePlan.generate` on device inputs: C4 state through
    /// `full_to_swa` with 16-row rings per SWA page, C128 by request slot
    /// with 256-row rings), and the compressed write slots, `-1` off a
    /// compression boundary as the compressor expects.
    unsafe fn enqueue_compress(&mut self, stream: &SideStream) -> Result<()> {
        let device = self.owner.device;
        unsafe {
            self.torch.cast_i32_i64(&self.seq_lens_out, &mut self.seq_lens64, ROWS, device, stream.raw())?;
            let plan = &self._runtime.plan;
            for lane in 0..LANES {
                for (ratio, ring, offset) in [
                    (4, crate::pro_paged_kv::B32_C4_RING, COMPRESS_C4_PLAN),
                    (128, crate::pro_paged_kv::B32_C128_RING, COMPRESS_C128_PLAN),
                ] {
                    plan.decode(&CompressPlanDecodeArgs {
                        decode_plan: self.compress.ptr_at(lane * COMPRESS_STEP_BYTES + offset) as usize,
                        req_pool_indices: self.req_pool.ptr_at(lane * LANE_ROWS * 8) as usize,
                        req_to_token: self.req_to_token.ptr() as usize,
                        req_to_token_stride: i64::try_from(self.geometry.rt_stride)?,
                        full_to_state: self.full_to_swa.ptr() as usize,
                        seq_lens: self.seq_lens64.ptr_at(lane * LANE_ROWS * 8) as usize,
                        batch_size: LANE_ROWS as u32,
                        compress_ratio: ratio,
                        swa_page_size: PAGE as i32,
                        ring_size: i32::try_from(ring)?,
                        use_req_ring: 0,
                    }, stream.raw())?;
                }
            }
            for (ratio, values, offset) in [(4, &self.c4_out_loc, COMPRESS_C4_OUT), (128, &self.c128_out_loc, COMPRESS_C128_OUT)] {
                self.torch.select_by_remainder_i64(values, &self.seq_lens_out, ratio, -1, &mut self.remainder,
                    &mut self.boundary_mask, &mut self.compress, offset, COMPRESS_STEP_BYTES / 8, LANES, LANE_ROWS,
                    device, stream.raw())?;
            }
        }
        Ok(())
    }

    /// O-5a: store each span's committed length and bonus (the device
    /// state's commit outputs) and its NextN draft (`draft_pairs`) by slot.
    ///
    /// # Safety
    /// Capture after the commit and the NextN head on `stream`.
    pub(in crate::real::pro_model) unsafe fn enqueue_store_slots(
        &mut self, commit: [&DeviceBuf; 2], draft_pairs: &DeviceBuf, stream: &SideStream,
    ) -> Result<()> {
        let device = self.owner.device;
        let Some(state) = self.slot.as_mut() else { return Ok(()) };
        unsafe {
            self.torch.store_slot_state(commit[0], commit[1], draft_pairs, &self.req_pool, LANE_ROWS,
                &mut state.draft_scratch, &mut state.lengths, &mut state.bonus, &mut state.draft, SLOT_TABLE,
                device, stream.raw())
        }
    }

    /// O-5a: start a step's slot bookkeeping; a step that does not follow
    /// the last staged one invalidates every slot.
    pub(in crate::real::pro_model) fn begin_step(&mut self, step: StepId, uniform: bool) {
        if let Some(state) = self.slot.as_mut() {
            let follows = state.last_step.is_some_and(|last| last.epoch == step.epoch && last.ordinal + 1 == step.ordinal);
            if !follows {
                state.valid = [None; SLOTS];
            }
            state.staged = [None; SLOTS];
            state.uniform = uniform;
            state.last_step = Some(step);
        }
    }

    /// O-5a: after the replay, the device holds the state of every span of
    /// a uniform verify step (and nothing else is trusted).
    pub(in crate::real::pro_model) fn finish_step(&mut self) {
        if let Some(state) = self.slot.as_mut() {
            state.valid = if state.uniform { state.staged } else { [None; SLOTS] };
        }
    }

    pub(in crate::real::pro_model) fn has_slot_state(&self) -> bool {
        self.slot.is_some()
    }

    /// O-5a readback: device lengths, device tokens.
    pub(in crate::real::pro_model) fn slot_outputs(&self) -> Option<[&DeviceBuf; 2]> {
        self.slot.as_ref().map(|state| [&state.device_lengths, &state.device_tokens])
    }

    /// The host-staged causal lengths (`[64]` i32).
    pub(in crate::real::pro_model) fn staged_lengths(&self) -> &DeviceBuf {
        &self.seq_lens
    }

    /// O-5a: compare one replay's slot payload ([`SLOT_BYTES`]) on the rows
    /// the device held, then trust the device for this step's spans.
    pub(in crate::real::pro_model) fn record_slots(&mut self, payload: &[u8]) -> Result<()> {
        let Some(state) = self.slot.as_mut() else { return Ok(()) };
        state.checks.record(payload, &state.checked)?;
        self.finish_step();
        Ok(())
    }

    /// Both lanes' compressor steps (O-3a).
    pub(in crate::real::pro_model) fn compress_steps(&self) -> &DeviceBuf {
        &self.compress
    }

    /// O-3a switch: lane `lane`'s compressor metadata reads its in-graph step.
    ///
    /// # Safety
    /// As [`ProB32CompressMetadata::adopt_device`].
    pub(in crate::real::pro_model) unsafe fn adopt_compress(
        &self, metadata: &mut ProB32CompressMetadata, lane: usize,
    ) -> Result<()> {
        unsafe { metadata.adopt_device(&self.compress, lane * COMPRESS_STEP_BYTES) }
    }

    /// Real rows of each lane of the last staged step.
    pub(in crate::real::pro_model) fn lane_rows(&self) -> [usize; LANES] {
        std::array::from_fn(|lane| self.rows[lane * LANE_ROWS..(lane + 1) * LANE_ROWS].iter().flatten().count())
    }

    /// The compared outputs in [`CORE_FIELDS`] order.
    pub(in crate::real::pro_model) fn outputs(&self) -> [&DeviceBuf; 6] {
        [&self.shared.positions, &self.swa_write_slots, &self.swa_indices, &self.topk, &self.c128_indices, &self.c128_clamp]
    }

    /// Real rows of the last staged step.
    pub(in crate::real::pro_model) fn real_rows(&self) -> usize {
        self.rows.iter().flatten().count()
    }
}

/// O-2b / O-3a comparison counters of one verify bucket.
#[derive(Default)]
pub(in crate::real::pro_model) struct CoreMetaChecks {
    replays: u64,
    mismatched: u64,
    fields: [u64; CORE_FIELDS.len()],
    reported: u32,
    compress_mismatched: u64,
    compress_fields: [u64; COMPRESS_FIELDS.len()],
    compress_reported: u32,
    c4_mismatched: u64,
    c4_fields: [u64; C4_FIELDS.len()],
    c4_reported: u32,
}

impl CoreMetaChecks {
    /// Compare one replay's device (`ours`) and SGLang (`theirs`) payloads.
    pub(in crate::real::pro_model) fn record(&mut self, theirs: &[u8], ours: &[u8], real_rows: usize) -> Result<()> {
        if theirs.len() != core_bytes() || ours.len() != core_bytes() {
            return Err("Pro verify core metadata payload differs in size".into());
        }
        self.replays += 1;
        let mut offset = 0;
        let mut any = false;
        for (field, &(name, row_bytes)) in CORE_FIELDS.iter().enumerate() {
            let bytes = ROWS * row_bytes;
            let (a, b) = (&theirs[offset..offset + bytes], &ours[offset..offset + bytes]);
            if a != b {
                any = true;
                self.fields[field] += 1;
                if self.reported < 8 {
                    self.reported += 1;
                    let row = (0..ROWS).find(|&r| a[r * row_bytes..(r + 1) * row_bytes] != b[r * row_bytes..(r + 1) * row_bytes])
                        .unwrap_or(0);
                    let words = |s: &[u8]| -> Vec<i64> {
                        let s = &s[row * row_bytes..(row + 1) * row_bytes];
                        let w = if name == "positions" { 8 } else { 4 };
                        s.chunks_exact(w).take(8).map(|c| if w == 8 {
                            i64::from_le_bytes(c.try_into().expect("8 bytes"))
                        } else {
                            i64::from(i32::from_le_bytes(c.try_into().expect("4 bytes")))
                        }).collect()
                    };
                    eprintln!("PRO_VERIFY_CORE_META mismatch replay={} field={name} row={row} real_rows={real_rows} \
                        sglang={:?} ours={:?}", self.replays, words(a), words(b));
                }
            }
            offset += bytes;
        }
        self.mismatched += u64::from(any);
        if self.replays.is_multiple_of(200) {
            eprintln!("PRO_VERIFY_CORE_META replays={} mismatched={} fields={:?} compress_mismatched={} \
                compress_fields={:?} c4_mismatched={} c4_fields={:?}", self.replays, self.mismatched, self.fields,
                self.compress_mismatched, self.compress_fields, self.c4_mismatched, self.c4_fields);
        }
        Ok(())
    }

    /// Compare one replay's in-graph compressor steps (`theirs`, both lanes)
    /// with the host-staged ones (`ours`, lane 0 then lane 1) on real rows.
    /// Call before [`Self::record`] of the same replay.
    pub(in crate::real::pro_model) fn record_compress(
        &mut self, theirs: &[u8], ours: &[u8], lane_rows: [usize; LANES],
    ) -> Result<()> {
        if theirs.len() != COMPRESS_BYTES || ours.len() != COMPRESS_BYTES || lane_rows.iter().any(|&n| n > LANE_ROWS) {
            return Err("Pro verify compressor step payload differs in size".into());
        }
        let mut any = false;
        for (lane, &rows) in lane_rows.iter().enumerate() {
            for (field, &(name, offset, row_bytes)) in COMPRESS_FIELDS.iter().enumerate() {
                let start = lane * COMPRESS_STEP_BYTES + offset;
                let range = start..start + rows * row_bytes;
                let (a, b) = (&theirs[range.clone()], &ours[range]);
                if a != b {
                    any = true;
                    self.compress_fields[field] += 1;
                    if self.compress_reported < 8 {
                        self.compress_reported += 1;
                        let row = (0..rows).find(|&r| a[r * row_bytes..(r + 1) * row_bytes]
                            != b[r * row_bytes..(r + 1) * row_bytes]).unwrap_or(0);
                        let words = |s: &[u8]| -> Vec<i64> {
                            let s = &s[row * row_bytes..(row + 1) * row_bytes];
                            if row_bytes == 8 {
                                vec![i64::from_le_bytes(s.try_into().expect("8 bytes"))]
                            } else {
                                s.chunks_exact(4).map(|c| i64::from(i32::from_le_bytes(c.try_into().expect("4 bytes"))))
                                    .collect()
                            }
                        };
                        eprintln!("PRO_VERIFY_COMPRESS_PLAN mismatch replay={} lane={lane} field={name} row={row} \
                            rows={rows} sglang={:?} ours={:?}", self.replays + 1, words(a), words(b));
                    }
                }
            }
        }
        self.compress_mismatched += u64::from(any);
        Ok(())
    }

    /// Compare one replay's in-graph C4 indexer metadata (`theirs`) with the
    /// first C4 layer's host-staged scores (`ours`, tag 0 then tag 1 halves
    /// per field) on every row. Call before [`Self::record`].
    pub(in crate::real::pro_model) fn record_c4(&mut self, theirs: &[u8], ours: &[u8]) -> Result<()> {
        if theirs.len() != c4_bytes() || ours.len() != c4_bytes() {
            return Err("Pro verify C4 indexer metadata payload differs in size".into());
        }
        let mut offset = 0;
        let mut any = false;
        for (field, &(name, row_bytes)) in C4_FIELDS.iter().enumerate() {
            let bytes = ROWS * row_bytes;
            let (a, b) = (&theirs[offset..offset + bytes], &ours[offset..offset + bytes]);
            if a != b {
                any = true;
                self.c4_fields[field] += 1;
                if self.c4_reported < 8 {
                    self.c4_reported += 1;
                    let row = (0..ROWS).find(|&r| a[r * row_bytes..(r + 1) * row_bytes] != b[r * row_bytes..(r + 1) * row_bytes])
                        .unwrap_or(0);
                    let words = |s: &[u8]| -> Vec<i64> {
                        let s = &s[row * row_bytes..(row + 1) * row_bytes];
                        if row_bytes == 8 {
                            vec![i64::from_le_bytes(s.try_into().expect("8 bytes"))]
                        } else {
                            s.chunks_exact(4).take(8).map(|c| i64::from(i32::from_le_bytes(c.try_into().expect("4 bytes"))))
                                .collect()
                        }
                    };
                    eprintln!("PRO_VERIFY_C4_META mismatch replay={} field={name} row={row} sglang={:?} ours={:?}",
                        self.replays + 1, words(a), words(b));
                }
            }
            offset += bytes;
        }
        self.c4_mismatched += u64::from(any);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(ordinal: u64) -> RequestId {
        RequestId { epoch: 1, ordinal }
    }

    /// The short core geometry is today's constants exactly; the long one covers a full-length
    /// request row (and its C128 rows match the long FlashMLA instance's decode width).
    #[test]
    fn core_geometry_short_is_today_and_long_covers_a_full_request() {
        let short = CoreGeometry::SHORT;
        assert_eq!((short.rt_stride, short.num_pages(), short.c128_width(), short.c4_table), (16_384, 64, 128, 37));
        assert_eq!(short.core_fields(), CORE_FIELDS);
        assert_eq!(CORE_FIELDS[4], ("c128_indices", 512));
        assert_eq!(short.c4_fields(), C4_FIELDS);
        assert_eq!(short.c4_bytes(), c4_bytes());
        assert_eq!(c4_bytes(), ROWS * (16 + 37 * 4));
        let long = CoreGeometry::LONG;
        assert_eq!((long.rt_stride, long.num_pages(), long.c128_width(), long.c4_table), (1 << 20, 4096, 8192, 4096));
        assert_eq!(long.c128_width(),
            crate::real::pro_packed_attention::AttentionGeometry::Long.c128_decode_width(9472));
        assert_eq!(long.core_fields()[4], ("c128_indices", 8192 * 4));
        // The long request row table: 33 rows of 1M positions (132 MiB), uploaded page by page.
        assert_eq!((SLOTS + 1) * long.rt_stride * 4, 138_412_032);
        // A long row's last position fits; the next one does not.
        let page = |logical: usize| -> Result<(u32, Option<u32>)> { Ok((1184 + logical as u32, Some(7))) };
        let mut mirror = TableMirror::with_row_pages(1184 + 4096, long.num_pages());
        let mut writes = Vec::new();
        mirror.plan(5, request(9), 1, (1 << 20) - 1, page, &mut writes).unwrap();
        assert!(matches!(&writes[0], TableWrite::Request { slot: 5, first: 0, full } if full.len() == 4096));
        assert!(TableMirror::with_row_pages(1184 + 4096, long.num_pages())
            .plan(5, request(9), 1, 1 << 20, page, &mut Vec::new()).is_err());
        assert!(TableMirror::new(1184).plan(5, request(9), 1, 16_384, page, &mut Vec::new()).is_err());
    }

    #[test]
    fn mirror_uploads_new_pages_and_window_swa_once() {
        let mut mirror = TableMirror::new(64);
        let page = |logical: usize| -> Result<(u32, Option<u32>)> { Ok((10 + logical as u32, Some(100 + logical as u32))) };
        let mut writes = Vec::new();
        mirror.plan(3, request(7), 1, 300, page, &mut writes).unwrap();
        assert_eq!(writes, vec![
            TableWrite::Request { slot: 3, first: 0, full: vec![10, 11] },
            TableWrite::Swa { full: 10, swa: 100 },
            TableWrite::Swa { full: 11, swa: 101 },
        ]);
        writes.clear();
        mirror.plan(3, request(7), 1, 301, page, &mut writes).unwrap();
        assert!(writes.is_empty());
        // The window leaves page 0 behind; page 2 is new.
        mirror.plan(3, request(7), 1, 520, page, &mut writes).unwrap();
        assert_eq!(writes, vec![
            TableWrite::Request { slot: 3, first: 2, full: vec![12] },
            TableWrite::Swa { full: 12, swa: 102 },
        ]);
    }

    #[test]
    fn mirror_reuploads_a_reused_slot_and_reassigned_full_page() {
        let mut mirror = TableMirror::new(64);
        let mut writes = Vec::new();
        mirror.plan(0, request(1), 1, 10, |_| Ok((5, Some(9))), &mut writes).unwrap();
        writes.clear();
        // A new request in slot 0 on the same full page but another SWA page.
        mirror.plan(0, request(2), 1, 10, |_| Ok((5, Some(8))), &mut writes).unwrap();
        assert_eq!(writes, vec![
            TableWrite::Request { slot: 0, first: 0, full: vec![5] },
            TableWrite::Swa { full: 5, swa: 8 },
        ]);
        assert!(mirror.plan(0, request(2), 1, 10, |_| Ok((5, None)), &mut Vec::new()).is_err());
        assert!(mirror.plan(0, request(2), 1, 10, |_| Ok((6, Some(8))), &mut Vec::new()).is_err());
    }

    /// A request retracted and admitted again into the same slot (a later slot
    /// generation) holds new full pages: its row is uploaded again from page 0.
    #[test]
    fn mirror_reuploads_a_request_admitted_again_into_its_slot() {
        let mut mirror = TableMirror::new(64);
        let mut writes = Vec::new();
        let before = |logical: usize| -> Result<(u32, Option<u32>)> { Ok((10 + logical as u32, Some(40))) };
        mirror.plan(2, request(5), 3, 300, before, &mut writes).unwrap();
        let after = |logical: usize| -> Result<(u32, Option<u32>)> { Ok((20 + logical as u32, Some(41))) };
        // Under the old generation the moved pages are an error, as before.
        assert!(mirror.plan(2, request(5), 3, 300, after, &mut Vec::new()).is_err());
        writes.clear();
        mirror.plan(2, request(5), 4, 300, after, &mut writes).unwrap();
        assert_eq!(writes, vec![
            TableWrite::Request { slot: 2, first: 0, full: vec![20, 21] },
            TableWrite::Swa { full: 20, swa: 41 },
            TableWrite::Swa { full: 21, swa: 41 },
        ]);
    }

    #[test]
    fn staged_rows_pad_with_the_padding_request() {
        let mut rows = [None; ROWS];
        rows[0] = Some((4, 99));
        rows[LANE_ROWS] = Some((4, 100));
        let (lengths, requests) = staged_rows(&rows).unwrap();
        assert_eq!((lengths[0], requests[0]), (100, 4));
        assert_eq!((lengths[LANE_ROWS], requests[LANE_ROWS]), (101, 4));
        assert_eq!((lengths[1], requests[1]), (1, PAD_REQUEST as i64));
        assert_eq!(core_bytes(), ROWS * (8 + 4 + 512 + 4 + 512 + 4));
    }
}
