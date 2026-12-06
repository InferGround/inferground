//! Approved TRT compressor reduction with Pro native dtypes and owned state.
use super::pro_ops::ProOperatorOwner;
use super::{
    DeviceBuf, ProBf16Activation, ProBf16Matrix, ProCheckpoint, ProF32Activation, ProHostTensor,
    ProRank, ProRmsNorm, ProTensorFormat, Result,
};
use crate::pro_paged_kv::{b32_live_compression_rows, CompressionResumeRow};
use ig_kernels::pro_copy_ops::{copy_row_words_async, copy_rows, ProF32RowCopy};

#[path = "pro_compressor_joined_8192.rs"]
mod joined_8192;
pub use joined_8192::{ProCompressorJoined8192, ProIndexLinear, ProRowsLinear};
pub(in crate::real) use joined_8192::{INDEX_LINEAR_HIDDEN, INDEX_LINEAR_ROWS};
pub(crate) use joined_8192::packed_rows_linear;
#[cfg(test)]
pub(crate) use joined_8192::rows_linear_admitted;
#[path = "pro_compressor_paged.rs"]
mod paged;
#[cfg(test)]
pub(in crate::real) use paged::replay_varlen_compression;
pub(in crate::real) use paged::{log_handoff, paged_compressor_state, CompressPrefillFn, PagedBatchOutput, PagedCompression, PagedSpanAppend};
#[path = "pro_compressor_projection_b32.rs"]
mod projection_b32;
pub(super) use projection_b32::{projection_single_pass, ProB32CompressorOutputs, ProB32CompressorProjection};

use std::{rc::Rc, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProCompressRole {
    Attention,
    Indexer,
}
#[derive(Clone, Copy, Debug)]
pub struct ProCompressionGeometry {
    pub dim: usize,
    pub ratio: usize,
    pub capacity: usize,
}
#[derive(Debug, PartialEq, Eq)]
pub struct ProCompressionStep {
    pub end: usize,
    pub output_rows: usize,
    pub first_window: usize,
}
impl ProCompressionGeometry {
    /// Rows of a direct (position-indexed) eager state: the template's load-time state and a
    /// legacy slot's state. Sized for the short geometry (`static_context`): positions past it
    /// run only on the paged or ring states.
    pub(crate) fn direct_rows(self) -> usize {
        super::pro_static_sizing::compressor_direct_rows(self.capacity)
    }

    pub fn state_dim(self) -> Result<usize> {
        self.state_dim_with_limit(8192)
    }
    fn state_dim_with_limit(self, limit: usize) -> Result<usize> {
        if !matches!((self.dim, self.ratio), (512, 4) | (512, 128) | (128, 4))
            || !(128..=limit).contains(&self.capacity)
            || !self.capacity.is_multiple_of(128)
        {
            return Err("Pro compression geometry is outside its qualification bounds".into());
        }
        Ok(self.dim * if self.ratio == 4 { 2 } else { 1 })
    }
    pub fn step(self, next: usize, start: usize, rows: usize) -> Result<ProCompressionStep> {
        self.step_with_limit(next, start, rows, 8192)
    }
    fn step_with_limit(
        self,
        next: usize,
        start: usize,
        rows: usize,
        limit: usize,
    ) -> Result<ProCompressionStep> {
        self.plan_append(next, start, rows, limit, STATE_PAGE_ROWS)
    }

    fn plan_append(
        self,
        next: usize,
        start: usize,
        rows: usize,
        limit: usize,
        max_append: usize,
    ) -> Result<ProCompressionStep> {
        self.state_dim_with_limit(limit)?;
        let end = start
            .checked_add(rows)
            .ok_or("Pro compressor position overflow")?;
        // Long geometry: the paged and ring states run past the engine's context; a direct state
        // stops at `direct_rows` (`ProCompressor::plan_append`).
        if start != next || rows == 0 || rows > max_append || end > crate::pro_geometry::position_cap(self.capacity) {
            return Err(
                "Pro compressor append is discontinuous, empty or exceeds its capacity".into(),
            );
        }
        Ok(ProCompressionStep {
            end,
            output_rows: end / self.ratio - start / self.ratio,
            first_window: start / self.ratio,
        })
    }
}
fn prefix(layer: usize, role: ProCompressRole) -> Result<String> {
    if layer >= 61 {
        return Err("Pro compressor layer is outside the main model".into());
    }
    Ok(format!(
        "layers.{layer}.attn.{}compressor",
        if role == ProCompressRole::Indexer {
            "indexer."
        } else {
            ""
        }
    ))
}
fn upload(owner: &ProOperatorOwner, bytes: &[u8]) -> Result<DeviceBuf> {
    owner.budget(bytes.len() as u64)?;
    let mut b = DeviceBuf::alloc(bytes.len())?;
    b.write(0, bytes)?;
    Ok(b)
}
fn int_buffer(owner: &ProOperatorOwner, values: &[usize]) -> Result<DeviceBuf> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &value in values {
        bytes.extend_from_slice(
            &i32::try_from(value)
                .map_err(|_| "Pro metadata exceeds I32")?
                .to_le_bytes(),
        );
    }
    upload(owner, &bytes)
}
fn put_columns(
    out: &mut DeviceBuf,
    input: &DeviceBuf,
    rows: usize,
    width: usize,
    column: usize,
) -> Result<()> {
    let offset = column
        .checked_mul(4)
        .ok_or("Pro compressor column offset overflow")?;
    if offset >= out.bytes() {
        return Err("Pro compressor column offset exceeds owner".into());
    }
    // A non-owning, bounded view exists only during the synchronous checked copy.
    let mut view = DeviceBuf::from_dev_ptr(out.ptr_at(offset) as *mut _, out.bytes() - offset);
    copy_rows(
        &mut view,
        input,
        ProF32RowCopy {
            rows,
            width,
            src_pitch: width,
            dst_pitch: 2 * width,
            src_column: 0,
        },
    )?;
    Ok(())
}

struct ProCompressorWeights {
    wkv: ProBf16Matrix,
    wgate: ProBf16Matrix,
    joined_8192: Option<DeviceBuf>,
    /// The joined library's rows entry (set with the joined bank).
    rows_linear: Option<ProRowsLinear>,
    norm: Rc<ProRmsNorm>,
    ape: DeviceBuf,
    c4_reference_ape: Option<DeviceBuf>,
    blocks: DeviceBuf,
    geometry: ProCompressionGeometry,
    state_limit: usize,
    context: String,
    owner: ProOperatorOwner,
    source: Arc<ProCheckpoint>,
}

struct ProCompressorState {
    kv: DeviceBuf,
    score: DeviceBuf,
    unbiased_score: Option<DeviceBuf>,
    ring_blocks: Option<DeviceBuf>,
    next: usize,
    healthy: bool,
    /// Form B: page-scoped rows the next append writes (taken by `reduce`).
    page_tail: Option<PageTailSnapshot>,
    /// Paged compressor state: the state is the decode graph's paged raw layout (no
    /// device buffers here; `kv` / `score` are empty views).
    paged: bool,
    /// Paged compressor state: the binding of the next paged append.
    armed: Option<PagedCompression>,
}

/// Form B: one page-tail row of a snapshot: its position, whether this
/// append's projected inputs hold it (else the eager ring and the unbiased
/// tail do), and its raw-ring row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PageTailRow {
    position: usize,
    from_append: bool,
    raw_row: usize,
}

/// Form B: the rows a snapshot writes for an append of `[start, end)`.
fn page_tail_rows(boundaries: &[(usize, usize)], start: usize, end: usize) -> Vec<PageTailRow> {
    boundaries
        .iter()
        .filter(|&&(b, _)| start < b && b <= end)
        .flat_map(|&(b, base)| {
            (b - C4_OVERLAP_ROWS..b).map(move |position| PageTailRow {
                position,
                from_append: position >= start,
                raw_row: base + position % crate::pro_paged_kv::B32_C4_RING,
            })
        })
        .collect()
}

/// Prefix cache: the C4 state rows a prefix-cache boundary needs in
/// the page-scoped raw ring, written while the append that reaches it runs.
/// For every 256-aligned boundary `b` with `start < b <= end` of that append,
/// positions `b - 4 .. b` go to raw rows `ring_base + position % 16` in the
/// raw layout (`[kv | unbiased score]` per row), the rows SGLang's
/// `plan_compress_prefill` keeps at the end of every SWA page.
struct PageTailSnapshot {
    raw: *mut u8,
    raw_bytes: usize,
    /// `(b, ring_base)`; `ring_base = swa_page(b - 1) * B32_C4_RING`.
    boundaries: Vec<(usize, usize)>,
}

const STATE_PAGE_ROWS: usize = 128;
const STATE_RING_PAGES: usize = 3;
/// The production compressors' position bound (the checkpoint's 1,048,576 positions).
const PRODUCTION_STATE_LIMIT: usize = crate::pro_geometry::LONG_MAX_CONTEXT;
const MAX_PACKED_APPEND_ROWS: usize = 8192;

fn append_limit(packed: bool) -> usize {
    if packed { MAX_PACKED_APPEND_ROWS } else { STATE_PAGE_ROWS }
}

#[derive(Debug, PartialEq, Eq)]
struct CompressionTile {
    input: std::ops::Range<usize>,
    output: std::ops::Range<usize>,
    start: usize,
    end: usize,
}

fn compression_tiles(start: usize, end: usize, ratio: usize) -> impl Iterator<Item = CompressionTile> {
    let first_window = start / ratio;
    let first_end = if end - start > STATE_PAGE_ROWS {
        // Align later tiles to both compression ratios so a new window
        // is never partitioned across two launches within the outer span.
        start + STATE_PAGE_ROWS - start % STATE_PAGE_ROWS
    } else {
        end
    };
    std::iter::once(start..first_end)
        .chain((first_end..end).step_by(STATE_PAGE_ROWS).map(move |position| {
            position..(position + STATE_PAGE_ROWS).min(end)
        }))
        .map(move |positions| CompressionTile {
            input: positions.start - start..positions.end - start,
            output: positions.start / ratio - first_window..positions.end / ratio - first_window,
            start: positions.start,
            end: positions.end,
        })
}

const FULL_C4_PREFILL: usize = 8192;
const C4_OVERLAP_ROWS: usize = 4;

fn c4_tail_copy(
    geometry: ProCompressionGeometry,
    ring: bool,
) -> Result<(std::ops::Range<usize>, usize, ProF32RowCopy)> {
    if geometry.ratio != C4_OVERLAP_ROWS
        || !matches!(geometry.dim, 128 | 512)
        || geometry.capacity < FULL_C4_PREFILL
    {
        return Err("C4 continuation needs the complete fresh 8192-token projection".into());
    }
    let width = 2 * geometry.dim;
    let first = FULL_C4_PREFILL - C4_OVERLAP_ROWS;
    let physical_row = state_row(first, ring);
    Ok((
        first * 2 * width * 4..FULL_C4_PREFILL * 2 * width * 4,
        physical_row * width * 4,
        ProF32RowCopy {
            rows: C4_OVERLAP_ROWS,
            width,
            src_pitch: 2 * width,
            dst_pitch: width,
            src_column: 0,
        },
    ))
}

fn state_row(position: usize, ring: bool) -> usize {
    if ring { position % (STATE_PAGE_ROWS * STATE_RING_PAGES) } else { position }
}

fn raw_score_rows(ratio: usize) -> usize {
    if ratio == 4 { 8 } else { ratio }
}

fn raw_score_tail(start: usize, end: usize, ratio: usize) -> std::ops::Range<usize> {
    let live = b32_live_compression_rows(end, ratio);
    live.start.max(start)..live.end
}

fn ring_blocks(logical_pages: usize) -> Vec<usize> {
    (0..logical_pages).map(|page| page % STATE_RING_PAGES).collect()
}

impl ProCompressorState {
    fn buffer_shape(
        geometry: ProCompressionGeometry, state_limit: usize, ring: bool,
    ) -> Result<(usize, usize, usize)> {
        let dim = geometry.state_dim_with_limit(state_limit)?;
        let rows = if ring {
            if geometry.capacity <= STATE_RING_PAGES * STATE_PAGE_ROWS {
                return Err("Pro compression ring requires more than three logical pages".into());
            }
            STATE_RING_PAGES * STATE_PAGE_ROWS
        } else {
            geometry.direct_rows()
        };
        Ok((rows, dim, rows * dim * 4))
    }

    fn bytes_per_buffer(geometry: ProCompressionGeometry, state_limit: usize) -> Result<usize> {
        Ok(Self::buffer_shape(geometry, state_limit, false)?.2)
    }

    fn allocate(owner: &ProOperatorOwner, bytes: usize) -> Result<Self> {
        let kv = upload(owner, &vec![0; bytes])?;
        let initial: Vec<_> = (0..bytes / 4)
            .flat_map(|_| f32::NEG_INFINITY.to_le_bytes())
            .collect();
        let score = upload(owner, &initial)?;
        Ok(Self {
            kv,
            score,
            unbiased_score: None,
            ring_blocks: None,
            next: 0,
            healthy: true,
            page_tail: None,
            paged: false,
            armed: None,
        })
    }
}

/// R2 E-4 F3: one compressor's planned eager restore (see
/// [`ProCompressor::plan_b32_raw_restore`]).
pub(in crate::real) struct B32RawRestore {
    cursor: usize,
    /// (state row, APE row, rows) of each contiguous run.
    ape: Vec<(usize, usize, usize)>,
}

pub struct ProCompressor {
    weights: Rc<ProCompressorWeights>,
    state: ProCompressorState,
}

impl ProCompressor {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        source: Arc<ProCheckpoint>,
        rank: ProRank,
        layer: usize,
        role: ProCompressRole,
        capacity: usize,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        Self::load_impl(source, rank, layer, role, capacity, device, reserve, 8192)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn load_production(
        source: Arc<ProCheckpoint>,
        rank: ProRank,
        layer: usize,
        role: ProCompressRole,
        capacity: usize,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        Self::load_impl(
            source, rank, layer, role, capacity, device, reserve, PRODUCTION_STATE_LIMIT,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn load_impl(
        source: Arc<ProCheckpoint>,
        rank: ProRank,
        layer: usize,
        role: ProCompressRole,
        capacity: usize,
        device: i32,
        reserve: u64,
        state_limit: usize,
    ) -> Result<Self> {
        let context = prefix(layer, role)?;
        if !ig_kernels::pro_native_ops::pro_bf16_available() {
            return Err("Pro compressor requires the native CUDA BF16 backend".into());
        }
        let ratio = *source
            .config
            .compress_ratios
            .get(layer)
            .ok_or("Pro compression ratio absent")? as usize;
        if role == ProCompressRole::Indexer && ratio != 4 {
            return Err("Pro indexer compressor exists only at ratio 4".into());
        }
        let geometry = ProCompressionGeometry {
            dim: if role == ProCompressRole::Indexer {
                128
            } else {
                512
            },
            ratio,
            capacity,
        };
        let state_dim = geometry.state_dim_with_limit(state_limit)?;
        let owner = ProOperatorOwner::new(device, reserve)?;
        let wkv = ProBf16Matrix::load(
            Arc::clone(&source),
            rank,
            &(context.clone() + ".wkv.weight"),
            device,
            reserve,
        )?;
        let wgate = ProBf16Matrix::load(
            Arc::clone(&source),
            rank,
            &(context.clone() + ".wgate.weight"),
            device,
            reserve,
        )?;
        if (wkv.groups, wkv.n, wkv.k) != (1, state_dim, 7168)
            || (wgate.groups, wgate.n, wgate.k) != (1, state_dim, 7168)
        {
            return Err("Pro compressor projection geometry mismatch".into());
        }
        let norm = ProRmsNorm::load(
            Arc::clone(&source),
            rank,
            &(context.clone() + ".norm.weight"),
            device,
            reserve,
        )?;
        let ProHostTensor::Raw { spec, bytes } = source.read(rank, &(context.clone() + ".ape"))?
        else {
            return Err("Pro compressor APE must be raw F32".into());
        };
        if spec.format != ProTensorFormat::F32
            || spec.shape != [ratio as u64, state_dim as u64]
            || bytes
                .as_chunks::<4>()
                .0
                .iter()
                .any(|b| u32::from_le_bytes(*b) & 0x7f800000 == 0x7f800000)
        {
            return Err("Pro compressor APE dtype, shape or values are invalid".into());
        }
        let state_bytes = ProCompressorState::bytes_per_buffer(geometry, state_limit)?;
        let prepared_ape = (ratio == C4_OVERLAP_ROWS)
            .then(|| prepare_reference_c4_ape(&bytes, geometry.dim))
            .transpose()?;
        let prepared_bytes = prepared_ape.as_ref().map_or(0, Vec::len);
        let direct_pages = geometry.direct_rows() / STATE_PAGE_ROWS;
        owner.budget((2 * state_bytes + bytes.len() + prepared_bytes + direct_pages * 4) as u64)?;
        let ape = upload(&owner, &bytes)?;
        let c4_reference_ape = prepared_ape.as_ref().map(|values| upload(&owner, values)).transpose()?;
        let state = ProCompressorState::allocate(&owner, state_bytes)?;
        let blocks = int_buffer(&owner, &(0..direct_pages).collect::<Vec<_>>())?;
        Ok(Self {
            weights: Rc::new(ProCompressorWeights {
                wkv,
                wgate,
                joined_8192: None,
                rows_linear: None,
                norm: Rc::new(norm),
                ape,
                c4_reference_ape,
                blocks,
                geometry,
                state_limit,
                context,
                owner,
                source,
            }),
            state,
        })
    }

    /// Allocate independently writable state on the existing owner thread.
    /// The block table is read-only and describes slot-local buffer offsets.
    pub(super) fn allocate_slot(&self) -> Result<Self> {
        let weights = &self.weights;
        let bytes = ProCompressorState::bytes_per_buffer(weights.geometry, weights.state_limit)?;
        weights.owner.budget((2 * bytes) as u64)?;
        Ok(Self {
            weights: Rc::clone(weights),
            state: ProCompressorState::allocate(&weights.owner, bytes)?,
        })
    }

    /// Allocate state for a packed request whose full history lives in the
    /// compressed KV page pool. The reducer reads at most the current
    /// compression window and the previous C4 window. With at most 128 new
    /// rows, those reads and writes cover at most three logical state pages.
    /// A new request resets the ring; no prefix sharing borrows its pages.
    pub fn allocate_ring_slot(&self) -> Result<Self> {
        let weights = &self.weights;
        let geometry = weights.geometry;
        let logical_pages = geometry.capacity / STATE_PAGE_ROWS;
        if logical_pages <= STATE_RING_PAGES {
            return self.allocate_slot();
        }
        let (_, _, bytes) = ProCompressorState::buffer_shape(geometry, weights.state_limit, true)?;
        weights.owner.budget((2 * bytes + logical_pages * 4) as u64)?;
        let mut state = ProCompressorState::allocate(&weights.owner, bytes)?;
        state.ring_blocks = Some(int_buffer(&weights.owner, &ring_blocks(logical_pages))?);
        Ok(Self { weights: Rc::clone(weights), state })
    }

    pub fn geometry(&self) -> ProCompressionGeometry {
        self.weights.geometry
    }

    /// Device bytes of a production compressor template's context-proportional allocations
    /// (state KV and score buffers, block table) for a `dim` x `ratio` compressor of an engine
    /// configured for `max_context` positions: what [`Self::load_production`] allocates.
    pub(crate) fn template_state_bytes(dim: usize, ratio: usize, max_context: usize) -> Result<usize> {
        let geometry = ProCompressionGeometry { dim, ratio, capacity: max_context };
        let state = ProCompressorState::bytes_per_buffer(geometry, PRODUCTION_STATE_LIMIT)?;
        Ok(2 * state + geometry.direct_rows() / STATE_PAGE_ROWS * 4)
    }
    /// Start a new request without rereading any projection weights.
    pub fn reset(&mut self) -> Result<()> {
        self.weights.owner.check()?;
        if self.state.paged {
            // Positional rows of the paged layout need no clearing: every
            // read is bounded by the request's own sequence length.
            self.state.armed = None;
            self.state.next = 0;
            self.state.healthy = true;
            return Ok(());
        }
        self.state.healthy = false;
        let (rows, dim, bytes) = ProCompressorState::buffer_shape(
            self.weights.geometry, self.weights.state_limit, self.state.ring_blocks.is_some(),
        )?;
        if self.state.kv.bytes() != bytes || self.state.score.bytes() != bytes {
            return Err("Pro compression reset extent mismatch".into());
        }
        let launch = (|| -> Result<()> {
            ig_kernels::zero_async(&mut self.state.kv, bytes)?;
            ig_kernels::fill_row_tail(
                &mut self.state.score,
                u32::try_from(rows)?,
                u32::try_from(dim)?,
                0,
                f32::NEG_INFINITY,
            )?;
            Ok(())
        })();
        let done = ig_kernels::sync_unless_relaxed();
        launch?;
        done?;
        self.state.next = 0;
        self.state.healthy = true;
        Ok(())
    }
    pub fn next_position(&self) -> usize {
        self.state.next
    }
    /// R2 D (MTP): forget the rejected draft row of a verify span. State rows
    /// are positional, so the next verify rewrites that position in place.
    pub(super) fn rewind_to(&mut self, end: usize) -> Result<()> {
        if !self.state.healthy || end > self.state.next || end + 1 < self.state.next {
            return Err("Pro compressor rewind needs a healthy one-row step back".into());
        }
        self.state.next = end;
        Ok(())
    }
    pub fn context(&self) -> &str {
        &self.weights.context
    }
    pub fn source(&self) -> &Arc<ProCheckpoint> {
        &self.weights.source
    }
    pub fn ape_buffer(&self) -> &DeviceBuf {
        &self.weights.ape
    }
    pub(super) fn b32_raw_compress_weights(
        &self, source: &Arc<ProCheckpoint>, context: &str, ratio: usize, head: usize,
    ) -> Result<(&DeviceBuf, &DeviceBuf, f32)> {
        self.ready()?;
        let weights = &self.weights;
        if !Arc::ptr_eq(source, &weights.source) || weights.context != context
            || weights.geometry.ratio != ratio || weights.geometry.dim != head
        {
            return Err("Pro B32 graph compressor weight binding differs from the packed layer".into());
        }
        let ape = if ratio == C4_OVERLAP_ROWS {
            weights.c4_reference_ape.as_ref().ok_or("Pinned C4 compressor APE is absent")?
        } else {
            &weights.ape
        };
        Ok((ape, weights.norm.buffer(), weights.norm.epsilon()))
    }

    /// Turn on exact raw retention before a fresh packed request starts.
    /// The split KV buffer already owns the unchanged KV projection.
    pub(super) fn enable_b32_raw_tracking(&mut self) -> Result<()> {
        self.ready()?;
        if self.state.next != 0 || self.weights.geometry.capacity != 9472 {
            return Err("Pro B32 raw tracking requires a fresh 9472-context request".into());
        }
        // Paged state: the raw layout already holds unbiased scores.
        if !self.state.paged && self.state.unbiased_score.is_none() {
            let geometry = self.weights.geometry;
            let width = geometry.state_dim_with_limit(self.weights.state_limit)?;
            let bytes = raw_score_rows(geometry.ratio) * width * size_of::<f32>();
            self.weights.owner.budget(bytes as u64)?;
            self.state.unbiased_score = Some(DeviceBuf::alloc(bytes)?);
        }
        Ok(())
    }

    /// Stage the raw layout from a drained eager cursor. The caller obtained
    /// the destinations from the prepared page allocation and owns both
    /// buffers until the per-thread stream has drained.
    pub(super) fn enqueue_b32_raw_reseed(
        &self, cursor: usize, raw: &mut DeviceBuf, rows: &[CompressionResumeRow],
    ) -> Result<()> {
        self.ready()?;
        let geometry = self.weights.geometry;
        if self.state.paged {
            // The eager appends wrote these rows into the raw layout itself.
            if self.state.next != cursor
                || rows.iter().map(|row| row.position).ne(b32_live_compression_rows(cursor, geometry.ratio))
            {
                return Err("Pro B32 raw reseed of a paged compressor has an invalid cursor or rows".into());
            }
            paged::count_skipped(0, rows.len());
            return Ok(());
        }
        let width = geometry.state_dim_with_limit(self.weights.state_limit)?;
        let row_bytes = width * size_of::<f32>();
        let unbiased = self.state.unbiased_score.as_ref().ok_or("Pro B32 raw scores are untracked")?;
        if self.state.next != cursor
            || raw.device() != self.weights.owner.device || raw.is_pinned()
            || !raw.bytes().is_multiple_of(2 * row_bytes)
            || rows.iter().map(|row| row.position).ne(b32_live_compression_rows(cursor, geometry.ratio))
            || rows.iter().any(|row| row.ring_row >= raw.bytes() / (2 * row_bytes))
        {
            return Err("Pro B32 raw reseed has invalid cursor, owner or live rows".into());
        }
        let ring = self.state.ring_blocks.is_some();
        let score_rows = raw_score_rows(geometry.ratio);
        let mut remaining = rows;
        while let Some(first) = remaining.first() {
            let kv_row = state_row(first.position, ring);
            let score_row = first.position % score_rows;
            let count = remaining.iter().enumerate().take_while(|&(offset, row)| {
                row.ring_row == first.ring_row + offset
                    && state_row(row.position, ring) == kv_row + offset
                    && row.position % score_rows == score_row + offset
            }).count();
            let target = first.ring_row * 2 * row_bytes;
            let kv_source = kv_row * row_bytes;
            let score_source = score_row * row_bytes;
            let bytes = count * row_bytes;
            let kv = DeviceBuf::from_dev_ptr(self.state.kv.ptr_at(kv_source).cast_mut(), bytes);
            let score = DeviceBuf::from_dev_ptr(unbiased.ptr_at(score_source).cast_mut(), bytes);
            let mut output = DeviceBuf::from_dev_ptr(raw.ptr_at(target).cast_mut(), 2 * bytes);
            let shape = ProF32RowCopy {
                rows: count, width, src_pitch: width, dst_pitch: 2 * width, src_column: 0,
            };
            copy_row_words_async(&mut output, 0, &kv, shape)?;
            copy_row_words_async(&mut output, width, &score, shape)?;
            remaining = &remaining[count..];
        }
        Ok(())
    }

    /// Form B: write the page-scoped rows of the boundaries the next append
    /// reaches (see [`PageTailSnapshot`]). C4 only, with raw tracking on;
    /// `raw` is this layer's and role's B32 raw ring and must outlive the
    /// next append. Never called with the prefix cache off.
    pub(super) fn set_page_tail_snapshot(&mut self, raw: &mut DeviceBuf, boundaries: Vec<(usize, usize)>) -> Result<()> {
        self.ready()?;
        let geometry = self.weights.geometry;
        if self.state.paged {
            // The paged append's write plan keeps every SWA page's last rows.
            if geometry.ratio != C4_OVERLAP_ROWS {
                return Err("Pro page-tail snapshot needs a C4 compressor".into());
            }
            paged::count_skipped(2, boundaries.len());
            return Ok(());
        }
        let width = geometry.state_dim_with_limit(self.weights.state_limit)?;
        let raw_rows = raw.bytes() / (2 * width * size_of::<f32>());
        // A new arming replaces an unused one (that step ran as a B32 graph).
        if geometry.ratio != C4_OVERLAP_ROWS || self.state.unbiased_score.is_none()
            || raw.device() != self.weights.owner.device || raw.is_pinned()
            || boundaries.iter().any(|&(b, base)| {
                b < C4_OVERLAP_ROWS || !b.is_multiple_of(crate::pro_flashmla_v4::FULL_PAGE_TOKENS)
                    || !base.is_multiple_of(crate::pro_paged_kv::B32_C4_RING)
                    || base + crate::pro_paged_kv::B32_C4_RING > raw_rows
            })
        {
            return Err("Pro page-tail snapshot needs a tracked C4 compressor, its raw ring and aligned boundaries".into());
        }
        self.state.page_tail = Some(PageTailSnapshot { raw: raw.ptr_mut().cast::<u8>(), raw_bytes: raw.bytes(), boundaries });
        Ok(())
    }

    /// Form B: copy the page-tail rows of a pending snapshot before the
    /// append's tiles rewrite the eager ring. Rows before `start` come from
    /// the eager KV ring and the unbiased score tail (both still hold them:
    /// `b > start` puts them within three rows of `start`); the others from
    /// this append's projected inputs.
    fn snapshot_page_tails(
        &mut self, kv: &DeviceBuf, score: &DeviceBuf, start: usize, end: usize, row_bytes: usize,
    ) -> Result<()> {
        let Some(snapshot) = self.state.page_tail.take() else {
            return Ok(());
        };
        let ring = self.state.ring_blocks.is_some();
        let tail = self.state.unbiased_score.as_ref().ok_or("Pro page-tail snapshot lost its unbiased tail")?;
        let score_rows = raw_score_rows(C4_OVERLAP_ROWS);
        let mut segments = Vec::new();
        for row in page_tail_rows(&snapshot.boundaries, start, end) {
            let position = row.position;
            {
                let (kv_src, score_src) = if row.from_append {
                    let offset = (position - start) * row_bytes;
                    (kv.ptr_at(offset), score.ptr_at(offset))
                } else {
                    (self.state.kv.ptr_at(state_row(position, ring) * row_bytes),
                     tail.ptr_at(position % score_rows * row_bytes))
                };
                let target = row.raw_row * 2 * row_bytes;
                if target + 2 * row_bytes > snapshot.raw_bytes {
                    return Err("Pro page-tail snapshot row is out of range".into());
                }
                // SAFETY: the target was bounds-checked against the raw ring;
                // the sources are rows of live allocations checked by reduce.
                let dst = unsafe { snapshot.raw.add(target) };
                segments.push(ig_kernels::CopySeg { src: kv_src.cast::<u8>(), dst, bytes: row_bytes });
                segments.push(ig_kernels::CopySeg {
                    src: score_src.cast::<u8>(), dst: unsafe { dst.add(row_bytes) }, bytes: row_bytes,
                });
            }
        }
        ig_kernels::copy_segments_now(&segments)?;
        Ok(())
    }

    fn retain_b32_unbiased_scores(
        &mut self, score: &DeviceBuf, src_start: usize, end: usize, row_bytes: usize,
    ) -> Result<()> {
        let Some(tail) = &mut self.state.unbiased_score else {
            return Ok(());
        };
        let ratio = self.weights.geometry.ratio;
        let ring = raw_score_rows(ratio);
        let live = raw_score_tail(src_start, end, ratio);
        if live.is_empty() {
            return Ok(());
        }
        let first = live.start % ring;
        let leading = live.len().min(ring - first);
        let source = (live.start - src_start) * row_bytes;
        let queued = (|| -> Result<()> {
            ig_kernels::copy_d2d_async(tail, first * row_bytes, score, source, leading * row_bytes)?;
            if leading < live.len() {
                ig_kernels::copy_d2d_async(
                    tail, 0, score, source + leading * row_bytes, (live.len() - leading) * row_bytes,
                )?;
            }
            Ok(())
        })();
        let drained = ig_kernels::sync_per_thread();
        queued?;
        drained?;
        Ok(())
    }

    /// Restore the existing split F32 state after a drained graph cohort.
    /// Raw scores are still unbiased, so apply the eager kernel's APE once.
    #[allow(dead_code)] // The mixed handoff owner binds this after graph drain.
    pub(super) fn restore_b32_raw(
        &mut self, previous: usize, cursor: usize, raw: &DeviceBuf,
        rows: &[crate::pro_paged_kv::CompressionResumeRow],
    ) -> Result<()> {
        // B-2: one segmented copy for every row's kv / score / unbiased
        // tail bytes, then the APE add per contiguous run of rows. Same
        // bytes and the same per-element adds as the per-row version.
        let mut segments = Vec::with_capacity(rows.len() * 3);
        let plan = self.plan_b32_raw_restore(previous, cursor, raw, rows, &mut segments)?;
        let copy = (|| -> Result<()> {
            ig_kernels::copy_segments_now(&segments)?;
            self.apply_b32_raw_restore(plan)
        })();
        if let Err(error) = ig_kernels::sync_per_thread() {
            eprintln!("Pro B32 raw handoff could not drain: {error}");
            std::process::abort();
        }
        copy
    }

    /// R2 E-4 F3: check and plan this compressor's restore: append its copy
    /// segments (raw graph rows to the eager kv / score / unbiased tail) and
    /// return its APE runs. The state stays poisoned until
    /// [`Self::apply_b32_raw_restore`] runs after the segments were copied.
    pub(super) fn plan_b32_raw_restore(
        &mut self, previous: usize, cursor: usize, raw: &DeviceBuf,
        rows: &[crate::pro_paged_kv::CompressionResumeRow], segments: &mut Vec<ig_kernels::CopySeg>,
    ) -> Result<B32RawRestore> {
        self.ready()?;
        let geometry = self.weights.geometry;
        let width = geometry.state_dim_with_limit(self.weights.state_limit)?;
        let row_bytes = width * 4;
        let live = b32_live_compression_rows(cursor, geometry.ratio);
        if self.state.next != previous || previous >= cursor || cursor > crate::pro_geometry::position_cap(geometry.capacity)
            || raw.device() != self.weights.owner.device || raw.is_pinned()
            || rows.iter().map(|row| row.position).ne(live)
            || rows.iter().any(|row| row.ring_row >= raw.bytes() / (2 * row_bytes))
        {
            return Err("Pro B32 raw handoff has invalid cursor, owner or live rows".into());
        }
        self.state.healthy = false;
        if self.state.paged {
            // The graph wrote the raw layout, which is this compressor's state.
            paged::count_skipped(1, rows.len());
            return Ok(B32RawRestore { cursor, ape: Vec::new() });
        }
        let ring = self.state.ring_blocks.is_some();
        let kv_base = self.state.kv.ptr_mut().cast::<u8>();
        let score_base = self.state.score.ptr_mut().cast::<u8>();
        let tail_base = self.state.unbiased_score.as_mut().map(|tail| tail.ptr_mut().cast::<u8>());
        let raw_base = raw.ptr().cast::<u8>();
        for row in rows {
            let source = row.ring_row * 2 * row_bytes;
            let target = state_row(row.position, ring) * row_bytes;
            if target + row_bytes > self.state.kv.bytes() || target + row_bytes > self.state.score.bytes()
                || source + 2 * row_bytes > raw.bytes()
            {
                return Err("Pro B32 raw handoff row is out of range".into());
            }
            // SAFETY: offsets were bounds-checked against each allocation.
            unsafe {
                segments.push(ig_kernels::CopySeg { src: raw_base.add(source), dst: kv_base.add(target), bytes: row_bytes });
                segments.push(ig_kernels::CopySeg {
                    src: raw_base.add(source + row_bytes), dst: score_base.add(target), bytes: row_bytes,
                });
                if let (Some(base), Some(tail)) = (tail_base, self.state.unbiased_score.as_ref()) {
                    let offset = row.position % raw_score_rows(geometry.ratio) * row_bytes;
                    if offset + row_bytes > tail.bytes() {
                        return Err("Pro B32 raw handoff tail row is out of range".into());
                    }
                    segments.push(ig_kernels::CopySeg {
                        src: raw_base.add(source + row_bytes), dst: base.add(offset), bytes: row_bytes,
                    });
                }
            }
        }
        let mut ape = Vec::new();
        let mut index = 0;
        while index < rows.len() {
            let first = &rows[index];
            let target = state_row(first.position, ring);
            let ape_row = first.position % geometry.ratio;
            let mut run = 1;
            while index + run < rows.len() {
                let next = &rows[index + run];
                if state_row(next.position, ring) != target + run || next.position % geometry.ratio != ape_row + run {
                    break;
                }
                run += 1;
            }
            ape.push((target, ape_row, run));
            index += run;
        }
        Ok(B32RawRestore { cursor, ape })
    }

    /// R2 E-4 F3: after the planned segments were copied (stream order),
    /// enqueue the APE adds and take the restored cursor.
    pub(super) fn apply_b32_raw_restore(&mut self, plan: B32RawRestore) -> Result<()> {
        self.weights.owner.check()?;
        if self.state.healthy {
            return Err("Pro B32 raw handoff applies an unplanned restore".into());
        }
        let width = self.weights.geometry.state_dim_with_limit(self.weights.state_limit)?;
        let row_bytes = width * 4;
        for (target, ape_row, run) in plan.ape {
            let mut score = DeviceBuf::from_dev_ptr(
                self.state.score.ptr_at(target * row_bytes).cast_mut(), run * row_bytes,
            );
            let ape = DeviceBuf::from_dev_ptr(
                self.weights.ape.ptr_at(ape_row * row_bytes).cast_mut(), run * row_bytes,
            );
            ig_kernels::add_assign(&mut score, &ape, (run * width) as u32)?;
        }
        self.state.next = plan.cursor;
        self.state.healthy = true;
        Ok(())
    }

    pub fn state_buffers(&self) -> (&DeviceBuf, &DeviceBuf) {
        (&self.state.kv, &self.state.score)
    }
    pub fn projection_buffers(&self) -> (&DeviceBuf, &DeviceBuf) {
        (self.weights.wkv.buffer(), self.weights.wgate.buffer())
    }
    pub fn block_table(&self) -> &DeviceBuf {
        &self.weights.blocks
    }
    fn ready(&self) -> Result<()> {
        self.weights.owner.check()?;
        if !self.state.healthy {
            return Err("Pro compressor state is poisoned after an incomplete launch".into());
        }
        Ok(())
    }
    /// Fresh C128 covers only complete windows, so the aligned handoff
    /// advances the cursor without consuming any ring entries.
    pub(super) fn write_fresh_c128<T>(
        &mut self,
        source: &Arc<ProCheckpoint>,
        layer: usize,
        write: impl FnOnce(&DeviceBuf, &DeviceBuf, f32) -> Result<T>,
    ) -> Result<T> {
        self.ready()?;
        let step = self.plan_append(0, 8192, true)?;
        if self.weights.geometry.ratio != 128
            || self.weights.geometry.dim != 512
            || !Arc::ptr_eq(source, self.source())
            || self.context() != format!("layers.{layer}.attn.compressor")
            || step.first_window != 0
            || step.output_rows != 64
        {
            return Err("Full C128 writer requires a fresh packed official attention compressor".into());
        }
        self.state.healthy = false;
        let output = write(
            &self.weights.ape,
            self.weights.norm.buffer(),
            self.weights.norm.epsilon(),
        )?;
        self.state.next = step.end;
        self.state.healthy = true;
        Ok(output)
    }

    pub(super) fn full_c4_norm(&self) -> Rc<ProRmsNorm> {
        Rc::clone(&self.weights.norm)
    }

    /// Apply the full C4 cache writer, then translate the pinned SGLang
    /// overlap state to the current native continuation ABI.
    pub(super) fn write_fresh_c4<T>(
        &mut self,
        source: &Arc<ProCheckpoint>,
        layer: usize,
        joined: &DeviceBuf,
        write: impl FnOnce(&DeviceBuf, &DeviceBuf, f32) -> Result<T>,
    ) -> Result<T> {
        self.ready()?;
        if self.state.paged {
            return self.write_fresh_c4_paged(source, layer, joined, write);
        }
        let weights = &self.weights;
        let owner = &weights.owner;
        let geometry = weights.geometry;
        let reference_ape = weights.c4_reference_ape.as_ref().ok_or("Pinned C4 compressor APE is absent")?;
        let ring = self.state.ring_blocks.is_some();
        let step = self.plan_append(0, FULL_C4_PREFILL, true)?;
        let (tail, state_off, copy) = c4_tail_copy(geometry, ring)?;
        let state_bytes = C4_OVERLAP_ROWS * copy.width * 4;
        let context = if geometry.dim == 128 {
            format!("layers.{layer}.attn.indexer.compressor")
        } else {
            format!("layers.{layer}.attn.compressor")
        };
        if !Arc::ptr_eq(source, self.source())
            || self.context() != context
            || joined.device() != owner.device
            || joined.is_pinned()
            || joined.bytes() != tail.end
            || step.first_window != 0
            || step.output_rows != FULL_C4_PREFILL / C4_OVERLAP_ROWS
            || weights.ape.bytes() != state_bytes
            || reference_ape.bytes() != state_bytes
            || state_off + state_bytes > self.state.kv.bytes()
            || state_off + state_bytes > self.state.score.bytes()
        {
            return Err("Full C4 writer does not own the expected projection or slot state".into());
        }
        let source_tail = DeviceBuf::from_dev_ptr(joined.ptr_at(tail.start).cast_mut(), tail.len());
        let mut kv = DeviceBuf::from_dev_ptr(self.state.kv.ptr_at(state_off).cast_mut(), state_bytes);
        let mut score = DeviceBuf::from_dev_ptr(self.state.score.ptr_at(state_off).cast_mut(), state_bytes);
        self.state.healthy = false;
        let launched = (|| -> Result<T> {
            let result = write(reference_ape, weights.norm.buffer(), weights.norm.epsilon())?;
            if let Some(tail) = &mut self.state.unbiased_score {
                let first = raw_score_rows(geometry.ratio) - C4_OVERLAP_ROWS;
                let mut target = DeviceBuf::from_dev_ptr(
                    tail.ptr_at(first * copy.width * size_of::<f32>()).cast_mut(), state_bytes,
                );
                copy_row_words_async(
                    &mut target, 0, &source_tail, ProF32RowCopy { src_column: copy.width, ..copy },
                )?;
            }
            copy_row_words_async(&mut kv, 0, &source_tail, copy)?;
            copy_row_words_async(
                &mut score, 0, &source_tail, ProF32RowCopy { src_column: copy.width, ..copy },
            )?;
            // The native decoder persists score + the in-window APE once.
            ig_kernels::add_assign(&mut score, &weights.ape, (state_bytes / 4) as u32)?;
            Ok(result)
        })();
        if let Err(error) = crate::real::pro_ops::prefill_drain() {
            eprintln!("Full C4 writer stream could not drain: {error}");
            std::process::exit(1);
        }
        let result = launched?;
        self.state.next = step.end;
        self.state.healthy = true;
        Ok(result)
    }

    /// Paged state: the full C4 writer alone. Its last four raw rows reach
    /// the paged layout through the layer's M8192 tail stage
    /// (`seed_c4_b32_raw_tail`), which runs before this writer.
    fn write_fresh_c4_paged<T>(
        &mut self,
        source: &Arc<ProCheckpoint>,
        layer: usize,
        joined: &DeviceBuf,
        write: impl FnOnce(&DeviceBuf, &DeviceBuf, f32) -> Result<T>,
    ) -> Result<T> {
        let weights = &self.weights;
        let reference_ape = weights.c4_reference_ape.as_ref().ok_or("Pinned C4 compressor APE is absent")?;
        let step = self.plan_append(0, FULL_C4_PREFILL, true)?;
        let context = if weights.geometry.dim == 128 {
            format!("layers.{layer}.attn.indexer.compressor")
        } else {
            format!("layers.{layer}.attn.compressor")
        };
        if !Arc::ptr_eq(source, self.source()) || self.context() != context
            || joined.device() != weights.owner.device || joined.is_pinned()
            || joined.bytes() != FULL_C4_PREFILL * 4 * weights.geometry.dim * size_of::<f32>()
            || step.first_window != 0 || step.output_rows != FULL_C4_PREFILL / C4_OVERLAP_ROWS
        {
            return Err("Full C4 writer does not own the expected projection".into());
        }
        self.state.healthy = false;
        let launched = write(reference_ape, weights.norm.buffer(), weights.norm.epsilon());
        if let Err(error) = crate::real::pro_ops::prefill_drain() {
            eprintln!("Full C4 writer stream could not drain: {error}");
            std::process::exit(1);
        }
        let result = launched?;
        self.state.next = step.end;
        self.state.healthy = true;
        Ok(result)
    }

    pub fn project(
        &self,
        input: &ProBf16Activation,
    ) -> Result<(ProF32Activation, ProF32Activation)> {
        self.project_with_path(input, self.state.ring_blocks.is_some())
    }

    fn project_with_path(
        &self, input: &ProBf16Activation, packed: bool,
    ) -> Result<(ProF32Activation, ProF32Activation)> {
        self.ready()?;
        input.owner.check()?;
        if input.rows > STATE_PAGE_ROWS && packed {
            if let Some(projections) = self.project_rows_linear(input)? {
                return Ok(projections);
            }
            return Ok((
                self.weights.wkv.apply_compressor_prefill(input)?,
                self.weights.wgate.apply_compressor_prefill(input)?,
            ));
        }
        Ok((self.weights.wkv.apply(input)?, self.weights.wgate.apply(input)?))
    }

    fn plan_append(&self, start: usize, rows: usize, packed: bool) -> Result<ProCompressionStep> {
        let next = self.state.next;
        let geometry = self.weights.geometry;
        let limit = append_limit(packed);
        let step = geometry.plan_append(next, start, rows, self.weights.state_limit, limit).map_err(|error| {
            format!("{} {error} (next={next}, start={start}, rows={rows}, capacity={}, limit={limit}, packed={packed})",
                self.context(), geometry.capacity)
        })?;
        // A direct state holds the short geometry's positions (`direct_rows`); a longer
        // request needs the paged state.
        if !self.state.paged && self.state.ring_blocks.is_none() && step.end > geometry.direct_rows() {
            return Err(format!(
                "{}: a direct compressor state ends at {} positions (append to {}); a longer request needs the paged state",
                self.context(), geometry.direct_rows(), step.end
            ).into());
        }
        Ok(step)
    }

    pub fn advance(
        &mut self,
        input: &ProBf16Activation,
        start: usize,
    ) -> Result<Option<ProCompressionBatch>> {
        self.advance_with_path(input, start, self.state.ring_blocks.is_some())
    }

    pub(super) fn advance_with_path(
        &mut self, input: &ProBf16Activation, start: usize, packed: bool,
    ) -> Result<Option<ProCompressionBatch>> {
        self.advance_rows_with_path(input, start, packed, input.rows)
    }

    /// Advance by the first `real` rows of `input`; the rows after
    /// them are padding. The projection still runs over every row (its GEMM
    /// keeps the bucket shape); only the real rows reach the state and windows.
    pub(super) fn advance_rows_with_path(
        &mut self, input: &ProBf16Activation, start: usize, packed: bool, real: usize,
    ) -> Result<Option<ProCompressionBatch>> {
        let (kv, score) = self.project_for_advance(input, start, packed, real)?;
        self.reduce(&kv, &score, start, false, packed, real).map(|batch| batch.map(|(data, step)| {
            ProCompressionBatch {
                pooled: ProBf16Activation {
                    data, rows: step.output_rows, cols: self.weights.geometry.dim,
                    owner: self.weights.owner.child(),
                },
                window_starts: self.window_starts(&step),
                context: self.weights.context.clone(),
                source: Arc::clone(&self.weights.source),
            }
        }))
    }

    fn project_for_advance(
        &self, input: &ProBf16Activation, start: usize, packed: bool, real: usize,
    ) -> Result<(ProF32Activation, ProF32Activation)> {
        self.ready()?;
        if real == 0 || real > input.rows {
            return Err("Pro compressor real rows exceed the projected input".into());
        }
        self.plan_append(start, real, packed)?;
        self.project_with_path(input, packed)
    }

    pub(super) fn advance_index_f32(
        &mut self, input: &ProBf16Activation, start: usize, packed: bool,
    ) -> Result<Option<ProF32CompressionBatch>> {
        self.advance_index_f32_rows(input, start, packed, input.rows)
    }

    /// [`Self::advance_index_f32`] over the first `real` rows.
    pub(super) fn advance_index_f32_rows(
        &mut self, input: &ProBf16Activation, start: usize, packed: bool, real: usize,
    ) -> Result<Option<ProF32CompressionBatch>> {
        let geometry = self.weights.geometry;
        if (geometry.ratio, geometry.dim) != (4, 128) {
            return Err("Pro F32 compressor output requires the C4 indexer".into());
        }
        let (kv, score) = self.project_for_advance(input, start, packed, real)?;
        self.reduce(&kv, &score, start, true, packed, real).map(|batch| batch.map(|(data, step)| {
            ProF32CompressionBatch {
                pooled: ProF32Activation {
                    data, rows: step.output_rows, cols: geometry.dim, owner: self.weights.owner.child(),
                },
                window_starts: self.window_starts(&step),
                norm: Rc::clone(&self.weights.norm),
            }
        }))
    }

    fn window_starts(&self, step: &ProCompressionStep) -> Vec<u32> {
        (step.first_window..step.first_window + step.output_rows)
            .map(|window| (window * self.weights.geometry.ratio) as u32).collect()
    }
    /// Typed projected values also support independently constructed reduction
    /// qualification. Production obtains both arrays from the source matrices.
    pub fn advance_projected(
        &mut self,
        kv: &ProF32Activation,
        score: &ProF32Activation,
        start: usize,
    ) -> Result<Option<ProCompressionBatch>> {
        self.advance_projected_with_path(kv, score, start, self.state.ring_blocks.is_some())
    }

    fn advance_projected_with_path(
        &mut self, kv: &ProF32Activation, score: &ProF32Activation, start: usize, packed: bool,
    ) -> Result<Option<ProCompressionBatch>> {
        self.reduce(kv, score, start, false, packed, kv.rows).map(|batch| batch.map(|(data, step)| {
            ProCompressionBatch {
                pooled: ProBf16Activation {
                    data, rows: step.output_rows, cols: self.weights.geometry.dim,
                    owner: self.weights.owner.child(),
                },
                window_starts: self.window_starts(&step),
                context: self.weights.context.clone(),
                source: Arc::clone(&self.weights.source),
            }
        }))
    }

    /// Reduce the first `rows` projected rows (the rest, if any, are padding).
    fn reduce(
        &mut self, kv: &ProF32Activation, score: &ProF32Activation, start: usize, output_f32: bool, packed: bool,
        rows: usize,
    ) -> Result<Option<(DeviceBuf, ProCompressionStep)>> {
        self.ready()?;
        kv.owner.check()?;
        score.owner.check()?;
        let dim = self
            .weights
            .geometry
            .state_dim_with_limit(self.weights.state_limit)?;
        if rows > kv.rows {
            return Err("Pro compressor reduces more rows than were projected".into());
        }
        let step = self.plan_append(start, rows, packed)?;
        let row_bytes = dim * 4;
        if kv.cols != dim
            || score.cols != dim
            || score.rows != kv.rows
            || kv.buffer().bytes() != kv.rows * row_bytes
            || score.buffer().bytes() != kv.rows * row_bytes
            || kv.buffer().device() != self.weights.owner.device
            || score.buffer().device() != self.weights.owner.device
            || kv.buffer().is_pinned()
            || score.buffer().is_pinned()
        {
            return Err("Pro compressor projected input geometry mismatch".into());
        }
        if self.state.paged {
            if !packed {
                return Err("Pro paged compressor state needs a packed append".into());
            }
            return self.reduce_paged(kv, score, start, output_f32, rows);
        }
        let packed_bytes = rows.min(STATE_PAGE_ROWS) * row_bytes * 2;
        let output_bytes = step.output_rows.max(1) * self.weights.geometry.dim * if output_f32 { 4 } else { 2 };
        self.weights.owner.budget((packed_bytes + output_bytes + 24) as u64)?;
        let mut packed_tile = DeviceBuf::alloc(packed_bytes)?;
        let mut output = DeviceBuf::alloc(output_bytes)?;
        if self.state.page_tail.is_some() {
            // The unbiased tail the snapshot reads is kept for packed appends only.
            if !packed {
                return Err("Pro page-tail snapshot needs a packed append".into());
            }
            self.snapshot_page_tails(kv.buffer(), score.buffer(), start, step.end, row_bytes)?;
        }

        // Every tile drains before the next tile can recycle its input
        // packing or ring pages. The outer cursor advances only after all
        // output intervals and trailing state have completed.
        for tile in compression_tiles(start, step.end, self.weights.geometry.ratio) {
            let bytes = tile.input.len() * row_bytes;
            let offset = tile.input.start * row_bytes;
            let kv_tile = DeviceBuf::from_dev_ptr(kv.buffer().ptr_at(offset) as *mut _, bytes);
            let score_tile = DeviceBuf::from_dev_ptr(score.buffer().ptr_at(offset) as *mut _, bytes);
            put_columns(&mut packed_tile, &kv_tile, tile.input.len(), dim, 0)?;
            put_columns(&mut packed_tile, &score_tile, tile.input.len(), dim, dim)?;
            self.reduce_tile(&packed_tile, &mut output, &tile, output_f32)?;
        }
        if packed && self.state.unbiased_score.is_some() {
            self.state.healthy = false;
            self.retain_b32_unbiased_scores(score.buffer(), start, step.end, row_bytes)?;
        }
        self.state.next = step.end;
        self.state.healthy = true;
        Ok((step.output_rows != 0).then_some((output, step)))
    }

    fn reduce_tile(
        &mut self,
        packed: &DeviceBuf,
        output: &mut DeviceBuf,
        tile: &CompressionTile,
        output_f32: bool,
    ) -> Result<()> {
        let geometry = self.weights.geometry;
        let owner = &self.weights.owner;
        let end = int_buffer(owner, &[tile.end])?;
        let position = int_buffer(owner, &[tile.start])?;
        let seq = int_buffer(owner, &[0, tile.input.len()])?;
        // The CUDA kernel still persists the partial state for a tile
        // with no complete window. Such a tile never writes output.
        let comp = int_buffer(owner, &[tile.output.start, tile.output.end])?;
        self.state.healthy = false;
        let launch = ig_kernels::comp_prefill_reduction_typed(
            packed,
            0,
            &self.weights.ape,
            &mut self.state.kv,
            &mut self.state.score,
            self.state.ring_blocks.as_ref().unwrap_or(&self.weights.blocks),
            output,
            &end,
            &position,
            &seq,
            &comp,
            1,
            STATE_PAGE_ROWS as i32,
            // The block table's entries: the ring's logical pages, or the direct state's pages.
            (if self.state.ring_blocks.is_some() { geometry.capacity } else { geometry.direct_rows() }
                / STATE_PAGE_ROWS) as i32,
            geometry.dim as i32,
            geometry.ratio as i32,
            tile.output.len() as i32,
            output_f32,
        );
        ig_kernels::sync_per_thread()?;
        launch?;
        Ok(())
    }
    pub fn normalize(&self, batch: &ProCompressionBatch) -> Result<ProBf16Activation> {
        self.ready()?;
        if batch.context != self.weights.context
            || !Arc::ptr_eq(&batch.source, &self.weights.source)
        {
            return Err("Pro compressed rows belong to a different source/role".into());
        }
        self.weights.norm.apply_packed_attention(&batch.pooled)
    }
}
pub(super) struct ProF32CompressionBatch {
    pub(super) pooled: ProF32Activation,
    pub(super) window_starts: Vec<u32>,
    pub(super) norm: Rc<ProRmsNorm>,
}

pub struct ProCompressionBatch {
    pooled: ProBf16Activation,
    window_starts: Vec<u32>,
    context: String,
    source: Arc<ProCheckpoint>,
}
impl ProCompressionBatch {
    pub fn pooled(&self) -> &ProBf16Activation {
        &self.pooled
    }
    pub fn window_starts(&self) -> &[u32] {
        &self.window_starts
    }
}

// Match Compressor._apply_ape_hotfix at the pinned SGLang source: the
// checkpoint stores four [previous, current] rows, while c4_v2 reads
// the four previous lanes followed by the four current lanes. The
// native compressor and its continuation ring keep checkpoint order.
fn prepare_reference_c4_ape(raw: &[u8], head: usize) -> Result<Vec<u8>> {
    if !matches!(head, 128 | 512) {
        return Err("Pinned C4 APE head shape differs".into());
    }
    let lane_bytes = head * size_of::<f32>();
    if raw.len() != C4_OVERLAP_ROWS * 2 * lane_bytes {
        return Err("Pinned C4 APE checkpoint extent differs".into());
    }
    let mut prepared = Vec::with_capacity(raw.len());
    for half in 0..2 {
        for row in raw.chunks_exact(2 * lane_bytes) {
            prepared.extend_from_slice(&row[half * lane_bytes..(half + 1) * lane_bytes]);
        }
    }
    Ok(prepared)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_tail_rows_cover_each_boundary_the_append_reaches() {
        // SWA page 9 holds positions 768..1023; its ring rows start at 9 * 16.
        let boundaries = [(512, 5 * 16), (768, 9 * 16), (1024, 2 * 16)];
        // A prefill of [0, 1000) reaches 512 and 768 with all rows inside it.
        let rows = page_tail_rows(&boundaries, 0, 1000);
        assert_eq!(rows.iter().map(|r| r.position).collect::<Vec<_>>(), [508, 509, 510, 511, 764, 765, 766, 767]);
        assert!(rows.iter().all(|r| r.from_append));
        // SGLang's ring-row ABI: page base + position % 16 (764 % 16 = 12).
        assert_eq!(rows[4].raw_row, 9 * 16 + 12);
        assert_eq!(rows[3].raw_row, 5 * 16 + 15);
        // An append starting two rows before 1024 takes 1020..1021 from the
        // eager ring and the unbiased tail, 1022..1023 from its inputs; 768
        // was written by an earlier append.
        let rows = page_tail_rows(&boundaries, 1022, 1030);
        assert_eq!(
            rows.iter().map(|r| (r.position, r.from_append)).collect::<Vec<_>>(),
            [(1020, false), (1021, false), (1022, true), (1023, true)]
        );
        // One decode row at 1023 reaches 1024; an append starting at 1024 does not.
        assert_eq!(page_tail_rows(&boundaries, 1023, 1024).len(), 4);
        assert!(page_tail_rows(&boundaries, 1024, 1100).is_empty());
    }

    #[test]
    fn primary_slot_wide_append_depends_on_request_path() {
        let capacity = 9472;
        for (dim, ratio) in [(512, 4), (128, 4), (512, 128)] {
            let geometry = ProCompressionGeometry { dim, ratio, capacity };
            for start in [0, 1024, 1151, 8192] {
                let step = geometry.plan_append(start, start, 1024, capacity, append_limit(true)).unwrap();
                assert_eq!(step.end, start + 1024);
                assert_eq!(step.first_window, start / ratio);
                assert_eq!(step.output_rows, 1024 / ratio);
                assert!(geometry.plan_append(start, start, 1024, capacity, append_limit(false)).is_err());
            }
            assert!(geometry.plan_append(1, 0, 1024, capacity, append_limit(true)).is_err());
            assert!(geometry.plan_append(8960, 8960, 1024, capacity, append_limit(true)).is_err());
        }
    }

    #[test]
    fn wide_prefill_tiles_preserve_window_offsets_and_ring_rollover() {
        let context = 9472;
        for (start, rows) in [(381, 516), (383, 514), (381, 8192)] {
            for ratio in [4, 128] {
                let end = start + rows;
                let geometry = ProCompressionGeometry { dim: 512, ratio, capacity: context };
                let step = geometry.plan_append(start, start, rows, context, MAX_PACKED_APPEND_ROWS).unwrap();
                assert_eq!(step.first_window, start / ratio);
                assert_eq!(step.output_rows, end / ratio - start / ratio);
                assert!(geometry.step_with_limit(start, start, rows, context).is_err());

                let mut expected = vec![None; step.output_rows];
                let mut ring = [None; STATE_RING_PAGES * STATE_PAGE_ROWS];
                let first_history = (start / ratio * ratio).saturating_sub(ratio);
                for position in first_history..start {
                    ring[position % ring.len()] = Some(position);
                }
                let mut next = start;
                for tile in compression_tiles(start, end, ratio) {
                    assert_eq!(tile.start, next);
                    assert_eq!(tile.input, next - start..tile.end - start);
                    assert!(tile.input.len() <= STATE_PAGE_ROWS);
                    for position in tile.start..tile.end {
                        ring[position % ring.len()] = Some(position);
                    }
                    for row in tile.output.clone() {
                        let window_start = (step.first_window + row) * ratio;
                        let history_start = if ratio == 4 { window_start.saturating_sub(ratio) } else { window_start };
                        assert!(expected[row].is_none());
                        assert!((history_start..window_start + ratio)
                            .all(|position| ring[position % ring.len()] == Some(position)));
                        expected[row] = Some(window_start);
                    }
                    next = tile.end;
                }
                assert_eq!(next, end);
                assert_eq!(expected.first().copied().flatten(), Some(step.first_window * ratio));
                assert_eq!(expected.last().copied().flatten(), Some((end / ratio - 1) * ratio));
                assert!(expected.iter().all(Option::is_some));
                assert!(geometry.plan_append(start + 1, start, rows, context, MAX_PACKED_APPEND_ROWS).is_err());
            }
        }
        assert_eq!(compression_tiles(381, 509, 4).count(), 1);
        for ratio in [4, 128] {
            let mut tiles = compression_tiles(381, 897, ratio);
            assert_eq!(tiles.next().unwrap().end, 384);
            let last = tiles.last().unwrap();
            assert_eq!(last.start, 896);
            assert!(last.output.is_empty());
        }
    }

    #[test]
    fn active_compression_windows_never_alias_three_state_pages() {
        let context = 9472;
        let pages = ring_blocks(context / STATE_PAGE_ROWS);
        assert_eq!(&pages[..7], &[0, 1, 2, 0, 1, 2, 0]);
        for ratio in [4, 128] {
            for start in 0..context {
                for rows in 1..=STATE_PAGE_ROWS.min(context - start) {
                    let end = start + rows;
                    let first = start / ratio * ratio;
                    let earliest = if ratio == 4 { first.saturating_sub(ratio) } else { first };
                    let lo = earliest / STATE_PAGE_ROWS;
                    let hi = (end - 1) / STATE_PAGE_ROWS;
                    let mut seen = [false; STATE_RING_PAGES];
                    for &physical in &pages[lo..=hi] {
                        assert!(!std::mem::replace(&mut seen[physical], true));
                    }
                }
            }
        }
    }

    #[test]
    fn production_slot_buffer_size_covers_each_compression_role() {
        for (dim, ratio, elements_per_position) in [(512, 4, 1024), (512, 128, 512), (128, 4, 256)]
        {
            let geometry = ProCompressionGeometry {
                dim,
                ratio,
                capacity: 9216,
            };
            assert_eq!(
                ProCompressorState::bytes_per_buffer(geometry, 1048576).unwrap(),
                9216 * elements_per_position * 4,
            );
            assert!(ProCompressorState::bytes_per_buffer(geometry, 8192).is_err());
        }
    }
    #[test]
    fn long_context_reset_uses_the_allocated_physical_ring_extent() {
        for (ratio, dim) in [(4, 128), (4, 512), (128, 512)] {
            let geometry = ProCompressionGeometry { ratio, dim, capacity: 9472 };
            let (rows, width, bytes) =
                ProCompressorState::buffer_shape(geometry, 1048576, true).unwrap();
            assert_eq!(rows, 384);
            assert_eq!(width, dim * if ratio == 4 { 2 } else { 1 });
            assert_eq!(bytes, rows * width * 4);
            assert_eq!(
                ProCompressorState::buffer_shape(geometry, 1048576, false).unwrap(),
                (9472, width, 9472 * width * 4),
            );
            let short = ProCompressionGeometry { capacity: 256, ..geometry };
            assert!(ProCompressorState::buffer_shape(short, 1048576, true).is_err());
            assert_eq!(
                ProCompressorState::buffer_shape(short, 1048576, false).unwrap(),
                (256, width, 256 * width * 4),
            );
        }
    }

    #[test]
    fn b32_raw_score_tail_survives_eager_intervals_and_slot_reset() {
        for ratio in [4, 128] {
            let ring = raw_score_rows(ratio);
            for (start, end) in [(0, 8192), (8192, 8193), (8193, 8197), (8197, 8317),
                                 (8317, 8321), (8321, 9215), (9215, 9216), (0, 8192)] {
                assert!(raw_score_tail(start, end, ratio).len() <= ring);
            }
            let mut tail = vec![usize::MAX; ring];
            for (start, end) in [(0, 8192), (8192, 8193), (8193, 8197), (8197, 8317),
                                 (8317, 8321), (8321, 9215), (9215, 9216), (0, 8192)] {
                for position in raw_score_tail(start, end, ratio) {
                    tail[position % ring] = position;
                }
                assert!(b32_live_compression_rows(end, ratio).all(|position| tail[position % ring] == position));
            }
        }
    }

    #[test]
    fn b32_eager_restore_coordinates_preserve_c4_and_c128_tails() {
        use crate::pro_paged_kv::b32_live_compression_rows;

        for (ratio, cursor, expected) in [
            (4, 8192, 8188..8192),
            (4, 8195, 8188..8195),
            (4, 8196, 8192..8196),
            (128, 8319, 8192..8319),
            (128, 8320, 8320..8320),
        ] {
            let live = b32_live_compression_rows(cursor, ratio);
            assert_eq!(live, expected);
            for position in live {
                let page = position / STATE_PAGE_ROWS % STATE_RING_PAGES;
                assert_eq!(state_row(position, true), page * STATE_PAGE_ROWS + position % STATE_PAGE_ROWS);
                assert_eq!(state_row(position, false), position);
                assert_eq!(state_row(position, true) % ratio, position % ratio);
            }
        }
    }

    #[test]
    fn pinned_c4_ape_matches_both_reference_head_shapes() {
        for head in [128, 512] {
            let lane_bytes = head * size_of::<f32>();
            let raw: Vec<_> = (0..8 * head)
                .flat_map(|word| (0x3f00_0000u32 + word as u32).to_le_bytes())
                .collect();
            let prepared = prepare_reference_c4_ape(&raw, head).unwrap();
            // c4_v2.cuh loads the consecutive lane at i * head. The raw
            // checkpoint at the same offset has the wrong time/half index.
            for (i, source) in [0, 2, 4, 6, 1, 3, 5, 7].into_iter().enumerate() {
                assert_eq!(&prepared[i * lane_bytes..(i + 1) * lane_bytes],
                           &raw[source * lane_bytes..(source + 1) * lane_bytes]);
            }
            assert_ne!(&prepared[4 * lane_bytes..7 * lane_bytes], &raw[4 * lane_bytes..7 * lane_bytes]);
            assert!(prepare_reference_c4_ape(&raw[..raw.len() - 4], head).is_err());
        }
        assert!(prepare_reference_c4_ape(&[], 256).is_err());
    }

    #[test]
    fn c4_full_prefill_tail_rebases_ape_and_preserves_the_first_decode_overlap() {
        for (dim, width) in [(128, 256), (512, 1024)] {
            let geometry = ProCompressionGeometry { dim, ratio: 4, capacity: 9472 };
            let (tail, dense_offset, copy) = c4_tail_copy(geometry, false).unwrap();
            let (ring_tail, ring_offset, ring_copy) = c4_tail_copy(geometry, true).unwrap();
            assert_eq!(tail, (8188 * 2 * width * 4)..(8192 * 2 * width * 4));
            assert_eq!(tail, ring_tail);
            assert_eq!(dense_offset, 8188 * width * 4);
            assert_eq!(ring_offset, 124 * width * 4);
            assert_eq!(copy.bytes().unwrap(), (4 * width * 4, 7 * width * 4));
            assert_eq!(ring_copy.src_pitch, 2 * width);
            let continuation = geometry.plan_append(8192, 8192, 4, 8192 * 2, 128).unwrap();
            assert_eq!((continuation.first_window, continuation.output_rows), (2048, 1));
            for position in 8188..8192 {
                assert_eq!(position % 4, position - 8188);
            }
        }
    }

    #[test]
    fn production_capacity_does_not_relax_p2_domain() {
        let g = ProCompressionGeometry {
            dim: 512,
            ratio: 4,
            capacity: 8320,
        };
        assert!(g.state_dim().is_err());
        assert!(g.step(8192, 8192, 128).is_err());
        assert_eq!(g.state_dim_with_limit(1048576).unwrap(), 1024);
        assert_eq!(
            g.step_with_limit(8192, 8192, 128, 1048576).unwrap().end,
            8320
        );
        assert!(ProCompressionGeometry {
            capacity: 1048704,
            ..g
        }
        .state_dim_with_limit(1048576)
        .is_err());
    }
    #[test]
    fn actual_roles_and_state_geometry() {
        for (dim, ratio, state) in [(512, 4, 1024), (512, 128, 512), (128, 4, 256)] {
            assert_eq!(
                ProCompressionGeometry {
                    dim,
                    ratio,
                    capacity: 256
                }
                .state_dim()
                .unwrap(),
                state
            );
        }
        for (dim, ratio, capacity) in [
            (128, 128, 256),
            (512, 0, 256),
            (512, 4, 127),
            (512, 4, 129),
            (512, 4, 8320),
        ] {
            assert!(ProCompressionGeometry {
                dim,
                ratio,
                capacity
            }
            .state_dim()
            .is_err());
        }
        assert_eq!(
            prefix(2, ProCompressRole::Indexer).unwrap(),
            "layers.2.attn.indexer.compressor"
        );
        assert!(prefix(61, ProCompressRole::Attention).is_err());
    }
    #[test]
    fn remainder_cross_page_and_window_starts() {
        let g = ProCompressionGeometry {
            dim: 512,
            ratio: 4,
            capacity: 256,
        };
        assert_eq!(
            g.step(0, 0, 1).unwrap(),
            ProCompressionStep {
                end: 1,
                output_rows: 0,
                first_window: 0
            }
        );
        assert_eq!(
            g.step(1, 1, 3).unwrap(),
            ProCompressionStep {
                end: 4,
                output_rows: 1,
                first_window: 0
            }
        );
        assert_eq!(
            g.step(3, 3, 128).unwrap(),
            ProCompressionStep {
                end: 131,
                output_rows: 32,
                first_window: 0
            }
        );
        let g = ProCompressionGeometry {
            dim: 512,
            ratio: 128,
            capacity: 256,
        };
        assert_eq!(
            g.step(127, 127, 128).unwrap(),
            ProCompressionStep {
                end: 255,
                output_rows: 1,
                first_window: 0
            }
        );
        assert_eq!(
            g.step(255, 255, 1).unwrap(),
            ProCompressionStep {
                end: 256,
                output_rows: 1,
                first_window: 1
            }
        );
        for (next, start, rows) in [
            (1, 0, 1),
            (0, 1, 1),
            (0, 0, 0),
            (0, 0, 129),
            (256, 256, 1),
            (usize::MAX, usize::MAX, 1),
        ] {
            assert!(g.step(next, start, rows).is_err());
        }
    }
}
