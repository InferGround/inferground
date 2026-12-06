//! Rank-owned resident BF16 KV staging for bounded V4 sparse prefill.

use super::c4_full_prefill::C4GatherIds;
use super::*;
use ring::digest::{Context, SHA256};
use crate::real::pro_static_sizing::static_context;
use super::super::pro_flashmla_v4_prefill::{
    BorrowedMegaOutput, BorrowedPrefillOutput, MegaPrefillInputs, FULL_PREFILL_QUERY_ROWS, MAX_PREFILL_QUERY_TILE,
};
use crate::{
    pro_paged_kv::SpanPages,
    pro_schedule::{RequestId, SlotId, BIG_VARLEN_PREFILL_ROWS, LONG_VARLEN_PREFILL_ROWS, WIDE_PACKED_BF16_PREFILL_ROWS},
};
const KV_ROW_BYTES: usize = HEAD_DIM * 2;
const QUERY_ROW_BYTES: usize = Q_HEADS * KV_ROW_BYTES;

fn query_launches(
    rows: usize,
    single_call_rows: Option<usize>,
) -> impl Iterator<Item = std::ops::Range<usize>> {
    let extent = if rows > MAX_PREFILL_QUERY_TILE && single_call_rows == Some(rows) {
        rows
    } else {
        MAX_PREFILL_QUERY_TILE
    };
    (0..rows).step_by(extent).map(move |start| start..(start + extent).min(rows))
}

/// The launches over a block of `rows` query rows: one when the bridge takes whole blocks of up to
/// `block_rows` rows (the long workspace with `IG_PRO_LONG_ATTN_S2` on (the default)) and the block fits, else
/// [`query_launches`].
fn block_launches(
    rows: usize,
    single_call_rows: Option<usize>,
    block_rows: Option<usize>,
) -> impl Iterator<Item = std::ops::Range<usize>> {
    let single = match block_rows {
        Some(max) if (1..=max).contains(&rows) => Some(rows),
        _ => single_call_rows,
    };
    query_launches(rows, single)
}

/// Whether a whole-block launch over `rows` rows returns the operator's own output instead of
/// copying it into the resident output: when the rows fill their varlen bucket. The packed output
/// projection reads an attention output in place only when it holds the bucket's rows
/// (`PackedSpanLayout::output_plan`), so a block short of its bucket keeps the resident output.
fn borrow_block_output(rows: usize) -> bool {
    super::varlen::varlen_bucket(rows) == Some(rows)
}

/// The sparse prefill over a plan's `rows` query rows. With a bridge that takes whole blocks (the
/// long workspace with `IG_PRO_LONG_ATTN_S2` on (the default)) it is one launch without the operator's
/// statistics, and when [`borrow_block_output`] holds the result is the operator's own output,
/// kept in `borrowed` until the next launch on this workspace (every reader of it, the output
/// projection included, is queued on this per-thread stream before that launch); otherwise the
/// result is in `output` (the tiles of [`block_launches`] when the bridge has no whole blocks).
#[allow(clippy::too_many_arguments)]
fn launch_rows<'a>(
    bridge: &FlashMlaV4PrefillBridge,
    owner: &ProOperatorOwner,
    borrowed: &'a mut Option<BorrowedPrefillOutput>,
    output: &'a mut DeviceBuf,
    (query, kv, indices, lengths, sink): (&DeviceBuf, &DeviceBuf, &DeviceBuf, &DeviceBuf, &DeviceBuf),
    rows: usize,
    kv_rows: usize,
    width: usize,
    single_call_rows: Option<usize>,
) -> Result<&'a mut DeviceBuf> {
    if bridge.block_rows().is_some_and(|max| (1..=max).contains(&rows)) {
        // The previous block's output is consumed on this stream: release it to the allocator.
        *borrowed = None;
        let launched = unsafe {
            bridge.launch_block(
                query, kv, indices, lengths, sink, output, rows, kv_rows, width, borrow_block_output(rows),
                owner.device, PER_THREAD_STREAM,
            )
        };
        let launched = launched.map_err(|error| finish_borrowed_flash(Err(error)).unwrap_err())?;
        return Ok(match launched {
            Some(view) => &mut borrowed.insert(view).view,
            None => output,
        });
    }
    for tile in block_launches(rows, single_call_rows, bridge.block_rows()) {
        let result = unsafe {
            bridge.launch(query, kv, indices, lengths, sink, output, tile, kv_rows, width, owner.device, PER_THREAD_STREAM)
        };
        finish_borrowed_flash(result)?;
    }
    Ok(output)
}

struct GatherSpan<'a> {
    span: &'a SequenceSpan,
    pages: SpanPages<'a>,
    selected: &'a [i32],
}

pub(super) struct Bf16Gather {
    swa: Vec<i32>,
    extra: Vec<i32>,
    indices: Vec<i32>,
    lengths: Vec<i32>,
    width: usize,
    span_count: usize,
    /// Query rows: every span's token rows (`lengths.len()` when the plan has its indices).
    rows: usize,
    /// Item B4: what this plan's bytes are a function of when no span carries a per-layer
    /// selection (C128 and SWA-only layers, a device-selected C4 layer's gather ids), so
    /// the step's later layers of the compression reuse its resident copy; `None` for a
    /// host-selected C4 layer (its indices differ per layer) and outside the varlen layers.
    key: Option<super::varlen::ResidentKey>,
}

fn gather_plan(ratio: Compression, spans: &[GatherSpan<'_>]) -> Result<Bf16Gather> {
    gather_plan_with(ratio, spans, true)
}

/// `indices`: false leaves the indices and lengths out (the device combine makes them).
fn gather_plan_with(ratio: Compression, spans: &[GatherSpan<'_>], indices: bool) -> Result<Bf16Gather> {
    let ratio_n = ratio as usize;
    let queries: usize = spans.iter().map(|entry| entry.span.tokens.len()).sum();
    let topk = match ratio {
        Compression::None => 0,
        Compression::C4 => C4_WIDTH,
        Compression::C128 => spans
            .iter()
            .map(|entry| entry.span.positions.end / 128)
            .max()
            .unwrap_or(0)
            .max(1),
    };
    // A long request's C128 history widens its step's rows (long instance only, up to 8,320).
    let width = super::long_geometry::prefill_index_width(topk);
    let mut plan = Bf16Gather {
        swa: Vec::with_capacity(queries + spans.len() * (SWA_WINDOW - 1)),
        extra: Vec::new(),
        indices: if indices { vec![-1; queries * width] } else { Vec::new() },
        lengths: if indices { vec![0; queries] } else { Vec::new() },
        width,
        span_count: spans.len(),
        rows: queries,
        key: None,
    };
    let mut offsets = Vec::with_capacity(spans.len());
    for entry in spans {
        let span = entry.span;
        let first = span.positions.start.saturating_sub(SWA_WINDOW - 1);
        offsets.push((first, plan.swa.len(), plan.extra.len()));
        for pos in first..span.positions.end {
            plan.swa.push(entry.pages.row_id(CachePool::Swa, pos)?);
        }
        if let Some(pool) = extra_pool(ratio) {
            let live = span.positions.end / ratio_n;
            for row in 0..live {
                plan.extra.push(entry.pages.row_id(pool, row)?);
            }
            if ratio == Compression::C128 {
                // SGLang clamps the unread rectangular padding IDs to zero.
                plan.extra.resize(plan.extra.len() + topk - live, 0);
            }
        }
    }
    if !indices {
        return Ok(plan);
    }
    for (entry, (first_swa, swa_offset, extra_base)) in spans.iter().zip(offsets) {
        let span = entry.span;
        let swa_base = plan.extra.len() + swa_offset;
        let native_stride = if ratio == Compression::C4 {
            entry.selected.len() / span.positions.len()
        } else {
            0
        };
        for (relative, (row, pos)) in span.tokens.clone().zip(span.positions.clone()).enumerate() {
            let out = &mut plan.indices[row * width..(row + 1) * width];
            let live_extra = (pos + 1).checked_div(ratio_n).unwrap_or(0).min(topk);
            if ratio == Compression::C4 {
                // The paged builder already validated uniqueness and the
                // per-query causal bound. Preserve index order in workspace.
                let candidates =
                    &entry.selected[relative * native_stride..(relative + 1) * native_stride];
                for (dst, &id) in out[..live_extra]
                    .iter_mut()
                    .zip(candidates.iter().filter(|&&id| id >= 0))
                {
                    *dst = i32::try_from(extra_base + id as usize)?;
                }
            } else {
                for (j, dst) in out[..live_extra].iter_mut().enumerate() {
                    *dst = i32::try_from(extra_base + j)?;
                }
            }
            let begin = pos.saturating_sub(SWA_WINDOW - 1);
            let live_swa = pos + 1 - begin;
            for (absolute, dst) in (begin..=pos).zip(&mut out[live_extra..live_extra + live_swa]) {
                *dst = i32::try_from(swa_base + absolute - first_swa)?;
            }
            plan.lengths[row] = i32::try_from(live_extra + live_swa)?;
        }
    }
    Ok(plan)
}

impl Bf16Gather {
    /// Query rows: every span's token rows.
    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    #[cfg(test)]
    pub(super) fn geometry(&self) -> (usize, usize, usize, &[i32]) {
        (self.swa.len(), self.extra.len(), self.width, &self.lengths)
    }

    #[cfg(test)]
    pub(super) fn indices(&self) -> &[i32] {
        &self.indices
    }

    /// Item B4: the resident gather blob's parts (indices, lengths, SWA ids, compressed ids).
    fn resident_parts(&self) -> [&[u8]; 4] {
        [&self.indices, &self.lengths, &self.swa, &self.extra].map(|part| ig_kernels::as_bytes(part))
    }
}

/// Item B4: the repeat key of a rank step's gather plan built without per-layer selections
/// (see [`Bf16Gather::key`]): the page book, the step, the compression, whether the plan has
/// indices, and every span; `None` when a span carries a selection.
fn gather_key(
    pages: &PagedKv, step: StepId, ratio: Compression, indices: bool, inputs: &[ProPackedSequence<'_>],
) -> Option<super::varlen::ResidentKey> {
    if inputs.iter().any(|input| !input.c4_selection.is_empty()) {
        return None;
    }
    let head = [std::ptr::from_ref(pages) as u64, step.epoch, step.ordinal, ratio as u64, u64::from(indices)];
    let spans = inputs.iter().flat_map(|input| {
        let span = input.span;
        [
            span.request.epoch, span.request.ordinal, span.slot.owner as u64, span.slot.index as u64,
            span.slot.generation, span.tokens.start as u64, span.tokens.end as u64,
            span.positions.start as u64, span.positions.end as u64, u64::from(span.sample),
        ]
    });
    Some(super::varlen::ResidentKey::new(head.into_iter().chain(spans)))
}

const FULL_C0_WIDTH: usize = SWA_WINDOW;
const FULL_C128_WIDTH: usize = (SWA_WINDOW + FULL_PREFILL_QUERY_ROWS / 128).next_multiple_of(128);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DenseStep {
    page_book: *const PagedKv,
    step: StepId,
    request: RequestId,
    slot: SlotId,
}

impl DenseStep {
    fn from_span(pages: &PagedKv, step: StepId, span: &SequenceSpan) -> Self {
        Self { page_book: std::ptr::from_ref(pages), step, request: span.request, slot: span.slot }
    }
}

fn check_dense_step(ready: Option<DenseStep>, pages: &PagedKv, step: StepId) -> Result<()> {
    let (span, _) = c128_full_prefill::fresh_span(pages, step)?;
    if ready != Some(DenseStep::from_span(pages, step, span)) {
        return Err("Full prefill dense metadata does not own the dispatched step".into());
    }
    Ok(())
}

struct FullDensePlan {
    step: DenseStep,
    c0: Bf16Gather,
    c128: Bf16Gather,
}

impl FullDensePlan {
    fn build(pages: &PagedKv, step: StepId, owner: usize) -> Result<Self> {
        if pages.config().owner != owner {
            return Err("Full prefill dense metadata has a different page owner".into());
        }
        let (span, _) = c128_full_prefill::fresh_span(pages, step)?;
        let inputs = [ProPackedSequence { span, c4_selection: &[] }];
        let c0 = make_bf16_gather(pages, step, Compression::None, &inputs)?;
        let c128 = make_bf16_gather(pages, step, Compression::C128, &inputs)?;
        if c0.swa != c128.swa || !c0.extra.is_empty()
            || c0.swa.len() != FULL_PREFILL_QUERY_ROWS || c128.extra.len() != FULL_PREFILL_QUERY_ROWS / 128
            || c0.width != FULL_C0_WIDTH || c128.width != FULL_C128_WIDTH
            || c0.lengths.len() != FULL_PREFILL_QUERY_ROWS || c128.lengths.len() != FULL_PREFILL_QUERY_ROWS
        {
            return Err("Full prefill dense metadata has an unexpected C0 or C128 layout".into());
        }
        Ok(Self { step: DenseStep::from_span(pages, step, span), c0, c128 })
    }
}

/// R2 E-12 (`IG_PRO_FULL_DENSE_CACHE=1`): a full prefill is always one fresh span at
/// positions 0..8192, so its C0 / C128 selection indices and lengths are the same every
/// step (`full_dense_metadata_preserves_fixed_geometry_after_recycling`). Build and upload
/// them once; later steps rebuild and upload only the physical SWA and C128 row ids.
fn full_dense_cache() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_FULL_DENSE_CACHE").as_deref() == Ok("1"))
}

impl FullDensePlan {
    /// The per-step physical ids of [`Self::build`]: (`c0.swa`, `c128.extra`).
    fn ids(pages: &PagedKv, step: StepId, owner: usize) -> Result<(DenseStep, Vec<i32>, Vec<i32>)> {
        if pages.config().owner != owner {
            return Err("Full prefill dense metadata has a different page owner".into());
        }
        let (span, view) = c128_full_prefill::fresh_span(pages, step)?;
        let swa = (0..FULL_PREFILL_QUERY_ROWS)
            .map(|position| view.row_id(CachePool::Swa, position))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let extra = (0..FULL_PREFILL_QUERY_ROWS / 128)
            .map(|row| view.row_id(CachePool::C128, row))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok((DenseStep::from_span(pages, step, span), swa, extra))
    }
}

struct DenseIndices {
    indices: DeviceBuf,
    lengths: DeviceBuf,
}

impl DenseIndices {
    fn allocate(owner: &ProOperatorOwner, width: usize) -> Result<Self> {
        Ok(Self {
            indices: allocate_staging(owner, FULL_PREFILL_QUERY_ROWS * width * size_of::<i32>())?,
            lengths: allocate_staging(owner, FULL_PREFILL_QUERY_ROWS * size_of::<i32>())?,
        })
    }

    fn stage(&mut self, plan: &Bf16Gather) -> Result<()> {
        write_ids(&mut self.indices, &plan.indices)?;
        write_ids(&mut self.lengths, &plan.lengths)
    }
}

/// Match SGLang SparsePrefillChunkCache: C0 and C128 depend only on this
/// dispatched chunk. Keep them separate from the per-layer C4 combine buffers.
struct FullDenseCache {
    ready: Option<DenseStep>,
    /// R2 E-12: the fixed C0 / C128 indices and lengths are resident.
    template: bool,
    swa_ids: DeviceBuf,
    c128_ids: DeviceBuf,
    c128_physical: [i32; FULL_PREFILL_QUERY_ROWS / 128],
    c0: DenseIndices,
    c128: DenseIndices,
}

impl FullDenseCache {
    fn allocate(owner: &ProOperatorOwner) -> Result<Self> {
        Ok(Self {
            ready: None,
            template: false,
            swa_ids: allocate_staging(owner, FULL_PREFILL_QUERY_ROWS * size_of::<i32>())?,
            c128_ids: allocate_staging(owner, FULL_PREFILL_QUERY_ROWS / 128 * size_of::<i32>())?,
            c128_physical: [0; FULL_PREFILL_QUERY_ROWS / 128],
            c0: DenseIndices::allocate(owner, FULL_C0_WIDTH)?,
            c128: DenseIndices::allocate(owner, FULL_C128_WIDTH)?,
        })
    }

    fn stage(&mut self, plan: &FullDensePlan) -> Result<()> {
        self.ready = None;
        self.template = false;
        write_ids(&mut self.swa_ids, &plan.c0.swa)?;
        write_ids(&mut self.c128_ids, &plan.c128.extra)?;
        self.c0.stage(&plan.c0)?;
        self.c128.stage(&plan.c128)?;
        self.c128_physical.copy_from_slice(&plan.c128.extra);
        self.template = true;
        self.ready = Some(plan.step);
        Ok(())
    }

    /// R2 E-12: only the per-step physical ids over the resident fixed indices.
    fn stage_ids(&mut self, step: DenseStep, swa: &[i32], extra: &[i32]) -> Result<()> {
        self.ready = None;
        if !self.template || swa.len() != FULL_PREFILL_QUERY_ROWS || extra.len() != FULL_PREFILL_QUERY_ROWS / 128 {
            return Err("Full prefill dense ids need the resident fixed indices".into());
        }
        write_ids(&mut self.swa_ids, swa)?;
        write_ids(&mut self.c128_ids, extra)?;
        self.c128_physical.copy_from_slice(extra);
        self.ready = Some(step);
        Ok(())
    }

    fn check_step(&self, pages: &PagedKv, step: StepId) -> Result<()> {
        check_dense_step(self.ready, pages, step)
    }
}

/// One mutable workspace per rank, reused serially across its layers.
/// CUDA graph capture has a separate storage lifetime contract.
pub struct ProPackedBf16Prefill {
    bridge: FlashMlaV4PrefillBridge,
    /// The instance the bridge belongs to: a long workspace gathers from the whole arena.
    geometry: AttentionGeometry,
    owner: ProOperatorOwner,
    rank: ProRank,
    max_context: usize,
    slot_capacity: usize,
    query_cap: usize,
    /// The long instance's workspace of the long prefill blocks (8192 query rows of varlen blocks;
    /// never the M8192 full prefill's, which is the short instance's).
    long_block: bool,
    single_call_rows: Option<usize>,
    device: ResidentWorkspace,
    /// Long geometry: the on-demand gather workspace of prefill steps whose history passes
    /// `device` (see [`ProPackedBf16Prefill::reserve_long_gather`]); `None` otherwise.
    long: Option<LongGatherWorkspace>,
    full_dense: Option<FullDenseCache>,
    /// R2 E (`IG_PRO_PREFILL_BORROWED_OUTPUT=1`): the last full prefill's own
    /// FlashMLA output, used in place of the 1 GB copy into `device.output`.
    /// Kept until the next full prefill launch on this stream. The long workspace with
    /// `IG_PRO_LONG_ATTN_S2` on (the default) keeps its last whole-block output here the same way
    /// (`launch_rows`), until its next launch.
    borrowed: Option<BorrowedPrefillOutput>,
    /// R3 9.25: the fused attention inputs for the current full prefill layer (set per
    /// layer; non-owning views of the resident registry buffers) and its retained output.
    mega: Option<MegaLayerInputs>,
    borrowed_mega: Option<BorrowedMegaOutput>,
}

/// R3 9.25: non-owning views of the resident positions and cos/sin table.
pub(in crate::real) struct MegaLayerInputs {
    pub(in crate::real) positions: DeviceBuf,
    pub(in crate::real) cos_sin: DeviceBuf,
    pub(in crate::real) cos_sin_rows: usize,
    pub(in crate::real) rms_norm_eps: f32,
}

#[derive(Debug, PartialEq, Eq)]
struct WorkspaceBytes {
    kv: usize,
    swa_ids: usize,
    extra_ids: usize,
    indices: usize,
    lengths: usize,
    output: usize,
    status: usize,
}

impl WorkspaceBytes {
    fn new(slots: usize, context: usize, query_cap: usize) -> Result<Self> {
        Self::for_kind(slots, context, query_cap, false)
    }

    /// `long_block`: the long instance's workspace of the long prefill blocks (8192 query rows of
    /// varlen blocks, sized as the other varlen workspaces are), not the M8192 full prefill's.
    fn for_kind(slots: usize, context: usize, query_cap: usize, long_block: bool) -> Result<Self> {
        if !(1..=MAX_PLANNER_SLOTS_PER_OWNER).contains(&slots)
            || !(128..=16384).contains(&context)
            || !context.is_multiple_of(128)
            || !matches!(query_cap, EAGER_QUERY_CAP | MAX_PACKED_BF16_PREFILL_ROWS
                | WIDE_PACKED_BF16_PREFILL_ROWS | BIG_VARLEN_PREFILL_ROWS | FULL_PREFILL_QUERY_ROWS)
            || (long_block && query_cap != LONG_VARLEN_PREFILL_ROWS)
            || query_cap > context
        {
            return Err("Pro BF16 sparse prefill workspace slot capacity differs".into());
        }
        let (swa_rows, extra_rows) = workspace_rows(slots, context, query_cap, long_block);
        Ok(Self {
            kv: (swa_rows + extra_rows) * KV_ROW_BYTES,
            swa_ids: swa_rows * 4,
            extra_ids: extra_rows * 4,
            indices: query_cap * (C4_WIDTH + SWA_WINDOW) * 4,
            lengths: query_cap * 4,
            output: query_cap * QUERY_ROW_BYTES,
            status: 4,
        })
    }

    fn total(&self) -> usize {
        self.kv + self.swa_ids + self.extra_ids + self.indices + self.lengths + self.output + self.status
    }
}

const FULL_C4_INDEX_WIDTH: usize = C4_WIDTH + SWA_WINDOW;
const FULL_C4_INDEX_ROW_BYTES: usize = FULL_C4_INDEX_WIDTH * size_of::<i32>();
const FULL_C4_INDEX_SAMPLES: [usize; 3] = [4095, 4099, 8191];

pub(in crate::real) struct FullC4IndexTrace {
    pub indices_sha256: String,
    pub c4_membership_sha256: String,
    pub samples: std::collections::BTreeMap<String, Vec<i32>>,
}

fn trace_full_c4_indices(
    mut read: impl FnMut(usize, &mut [u8]) -> Result<()>,
) -> Result<FullC4IndexTrace> {
    let read_rows = (16 << 20) / FULL_C4_INDEX_ROW_BYTES;
    let mut host = vec![0u8; read_rows * FULL_C4_INDEX_ROW_BYTES];
    let mut indices = Context::new(&SHA256);
    let mut membership = Context::new(&SHA256);
    let mut samples = std::collections::BTreeMap::new();
    for start in (0..FULL_PREFILL_QUERY_ROWS).step_by(read_rows) {
        let rows = read_rows.min(FULL_PREFILL_QUERY_ROWS - start);
        let chunk = &mut host[..rows * FULL_C4_INDEX_ROW_BYTES];
        read(start * FULL_C4_INDEX_ROW_BYTES, chunk)?;
        indices.update(chunk);
        for (offset, raw) in chunk.chunks_exact(FULL_C4_INDEX_ROW_BYTES).enumerate() {
            let row = start + offset;
            let causal = row + 1;
            let live_c4 = causal / 4;
            let topk = live_c4.min(C4_WIDTH);
            let swa = causal.min(SWA_WINDOW);
            let valid = topk + swa;
            let swa_end = (FULL_PREFILL_QUERY_ROWS / 4 + causal) as i32;
            let values: [i32; FULL_C4_INDEX_WIDTH] = std::array::from_fn(|column| {
                let offset = column * size_of::<i32>();
                i32::from_le_bytes(raw[offset..offset + size_of::<i32>()].try_into().expect("I32 index"))
            });
            if values[..topk].iter().any(|&id| id < 0 || id >= live_c4 as i32)
                || !values[topk..valid].iter().copied().eq(swa_end - swa as i32..swa_end)
                || values[valid..].iter().any(|&id| id != -1)
            {
                return Err(format!("Full C4 combined index has invalid causal, SWA or padding values at row {row}").into());
            }
            // SGLang hashes signed I32LE logical TopK rows with all -1s sorted first.
            let mut ordered = [-1i32; C4_WIDTH];
            let chosen = &mut ordered[C4_WIDTH - topk..];
            chosen.copy_from_slice(&values[..topk]);
            chosen.sort_unstable();
            if chosen.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(format!("Full C4 combined index has duplicate selected IDs at row {row}").into());
            }
            let mut sorted_bytes = [0u8; C4_WIDTH * size_of::<i32>()];
            for (word, value) in sorted_bytes.chunks_exact_mut(size_of::<i32>()).zip(ordered) {
                word.copy_from_slice(&value.to_le_bytes());
            }
            membership.update(&sorted_bytes);
            if FULL_C4_INDEX_SAMPLES.contains(&row) {
                samples.insert(row.to_string(), values.to_vec());
            }
        }
    }
    let hex = |state: Context| state.finish().as_ref().iter().map(|byte| format!("{byte:02x}")).collect();
    Ok(FullC4IndexTrace {
        indices_sha256: hex(indices),
        c4_membership_sha256: hex(membership),
        samples,
    })
}

struct ResidentWorkspace {
    kv: DeviceBuf,
    swa_ids: DeviceBuf,
    extra_ids: DeviceBuf,
    indices: DeviceBuf,
    lengths: DeviceBuf,
    output: DeviceBuf,
    status: DeviceBuf,
}

impl ResidentWorkspace {
    /// Item B4: the resident gather blob's parts at this workspace's capacities
    /// (indices, lengths, SWA ids, compressed ids).
    fn resident_gather_parts(&self) -> [usize; 4] {
        [self.indices.bytes(), self.lengths.bytes(), self.swa_ids.bytes(), self.extra_ids.bytes()]
    }
}

/// Long geometry: the parts of a BF16 gather workspace sized from a prefill step's history
/// instead of the configured context. The query-row parts (lengths, output, status) stay the
/// resident workspace's: a long step's query rows are within its query capacity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LongGatherBytes {
    /// KV staging: the SWA rows and the compressed rows of the step's spans.
    pub(crate) kv: usize,
    pub(crate) swa_ids: usize,
    pub(crate) extra_ids: usize,
    /// The sparse index matrix (query rows x index width).
    pub(crate) indices: usize,
}

impl LongGatherBytes {
    /// What one rank's prefill step of `query_rows` query rows (padding rows included) whose
    /// spans cover `spans` (each span's positions) gathers on any of its layers (SWA-only, C4
    /// and C128): the maximum of [`gather_plan_with`]'s plans over the three compressions. C4
    /// layers gather every span's whole compressed history (`end / 4` rows); C128 layers
    /// `end / 128` rows of the longest span per span, and their index width grows with it.
    #[allow(dead_code)] // The long-geometry path calls it.
    pub(crate) fn for_step(query_rows: usize, spans: &[std::ops::Range<usize>]) -> Self {
        let queries = query_rows;
        let swa: usize = spans.iter().map(|span| span.end - span.start.saturating_sub(SWA_WINDOW - 1)).sum();
        let c4: usize = spans.iter().map(|span| span.end / 4).sum();
        let c128_topk = spans.iter().map(|span| span.end / 128).max().unwrap_or(0).max(1);
        let extra = c4.max(spans.len() * c128_topk);
        let width = [C4_WIDTH, c128_topk, 0].into_iter()
            .map(|topk| (topk + SWA_WINDOW).div_ceil(128) * 128).max().expect("three widths");
        Self { kv: (swa + extra) * KV_ROW_BYTES, swa_ids: swa * 4, extra_ids: extra * 4, indices: queries * width * 4 }
    }

    /// What `plan` itself needs.
    fn for_plan(plan: &Bf16Gather) -> Self {
        Self {
            kv: (plan.swa.len() + plan.extra.len()) * KV_ROW_BYTES,
            swa_ids: plan.swa.len() * 4,
            extra_ids: plan.extra.len() * 4,
            indices: plan.indices.len() * 4,
        }
    }

    /// What a plan built without its indices (`ids`) needs when the device writes its index
    /// matrix (query rows x index width) into the workspace.
    fn for_device_indices(ids: &Bf16Gather) -> Self {
        Self { indices: ids.rows * ids.width * 4, ..Self::for_plan(ids) }
    }

    fn covers(&self, other: &Self) -> bool {
        self.kv >= other.kv && self.swa_ids >= other.swa_ids && self.extra_ids >= other.extra_ids
            && self.indices >= other.indices
    }

    /// Each part the larger of the two.
    fn max(&self, other: &Self) -> Self {
        Self {
            kv: self.kv.max(other.kv), swa_ids: self.swa_ids.max(other.swa_ids),
            extra_ids: self.extra_ids.max(other.extra_ids), indices: self.indices.max(other.indices),
        }
    }

    /// Rounded up so a history growing by a step's rows reallocates rarely: each part to a
    /// multiple of 1/16 of its next power of two, at least 2 MiB (a 270 MB KV staging to 288 MiB,
    /// that is 18,432 C4 rows of headroom at most).
    fn rounded(&self) -> Self {
        let round = |bytes: usize| {
            let step = (bytes.next_power_of_two() / 16).max(LONG_GATHER_ROUNDING);
            bytes.div_ceil(step) * step
        };
        Self { kv: round(self.kv), swa_ids: round(self.swa_ids), extra_ids: round(self.extra_ids), indices: round(self.indices) }
    }

    pub(crate) fn total(&self) -> usize {
        self.kv + self.swa_ids + self.extra_ids + self.indices
    }
}

const LONG_GATHER_ROUNDING: usize = 2 << 20;

struct LongGatherWorkspace {
    bytes: LongGatherBytes,
    kv: DeviceBuf,
    swa_ids: DeviceBuf,
    extra_ids: DeviceBuf,
    indices: DeviceBuf,
    /// The gather key ([`Bf16Gather::key`]) of the plan whose index matrix `indices` holds
    /// (only [`ProPackedBf16Prefill::attend_long`] writes it): the step's later layers of the
    /// same plan (its C128 layers share one) skip the upload, at 1M 2048 x 8192 x 4 bytes.
    indices_key: Option<super::varlen::ResidentKey>,
    /// The same for the ids `swa_ids` and `extra_ids` hold (both long paths write them).
    ids_key: Option<super::varlen::ResidentKey>,
}

impl LongGatherWorkspace {
    fn allocate(owner: &ProOperatorOwner, bytes: LongGatherBytes) -> Result<Self> {
        owner.budget(bytes.total() as u64)?;
        Ok(Self {
            bytes,
            kv: allocate_staging(owner, bytes.kv.max(1))?,
            swa_ids: allocate_staging(owner, bytes.swa_ids.max(1))?,
            extra_ids: allocate_staging(owner, bytes.extra_ids.max(1))?,
            indices: allocate_staging(owner, bytes.indices.max(1))?,
            indices_key: None,
            ids_key: None,
        })
    }

    /// Whether `key` names what the buffers already hold (a plan without a key never does).
    fn holds(held: &Option<super::varlen::ResidentKey>, key: &Option<super::varlen::ResidentKey>) -> bool {
        key.is_some() && held == key
    }
}

/// Long geometry: whether the gather of a long prefill step may take the on-demand workspace
/// (`IG_PRO_LONG_POOL_PAGES` > 0; unset, a plan past the resident workspace is refused).
fn long_gather_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::pro_geometry::long_pool_pages().is_ok_and(|pages| pages > 0))
}

fn workspace_rows(slots: usize, context: usize, query_cap: usize, long_block: bool) -> (usize, usize) {
    if query_cap == FULL_PREFILL_QUERY_ROWS && !long_block {
        let max_tail = slots * (SWA_WINDOW - 1) + MAX_PACKED_BF16_PREFILL_ROWS;
        return (
            (FULL_PREFILL_QUERY_ROWS + SWA_WINDOW - 1).max(max_tail),
            slots * (context / 4),
        );
    }
    let active = slots.min(query_cap);
    // Every active slot contributes at most 127 old SWA rows plus
    // its new query rows. The compressed upper bound is the C4 case.
    (
        active * (SWA_WINDOW - 1) + query_cap,
        active * (context / 4),
    )
}

impl ProPackedBf16Prefill {
    pub(super) fn load(
        runtime: &ProPackedAttentionRank,
        artifact: ProPackedArtifact<'_>,
        legacy: &Path,
        slots: usize,
        query_cap: usize,
        geometry: AttentionGeometry,
    ) -> Result<Self> {
        runtime.owner.check()?;
        let long_block = geometry == AttentionGeometry::Long && query_cap == LONG_VARLEN_PREFILL_ROWS;
        let single_call_rows = if query_cap == FULL_PREFILL_QUERY_ROWS && !long_block {
            Some(FULL_PREFILL_QUERY_ROWS)
        } else {
            match std::env::var("IG_PRO_SINGLE_FLASHMLA_M1024").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("0") => None,
                Ok("1") if query_cap == WIDE_PACKED_BF16_PREFILL_ROWS => Some(WIDE_PACKED_BF16_PREFILL_ROWS),
                _ => return Err("Single-call Pro FlashMLA requires an exact M1024 workspace".into()),
            }
        };
        // Sized for the short geometry: a long prefill step's gather takes the on-demand
        // workspace sized from its history (`reserve_long_gather`).
        let bytes = WorkspaceBytes::for_kind(slots, static_context(runtime.max_context), query_cap, long_block)?;
        let owner = runtime.owner.child();
        owner.budget(bytes.total() as u64)?;
        // The long workspace with the switch on runs a whole varlen block in one launch.
        let whole_blocks = geometry == AttentionGeometry::Long && long_attn_s2();
        let bridge = FlashMlaV4PrefillBridge::load(artifact, legacy, whole_blocks)?;
        let device = ResidentWorkspace {
            kv: allocate_staging(&owner, bytes.kv)?,
            swa_ids: allocate_staging(&owner, bytes.swa_ids)?,
            extra_ids: allocate_staging(&owner, bytes.extra_ids)?,
            indices: allocate_staging(&owner, bytes.indices)?,
            lengths: allocate_staging(&owner, bytes.lengths)?,
            output: allocate_staging(&owner, bytes.output)?,
            status: allocate_staging(&owner, bytes.status)?,
        };
        let full_dense = (query_cap == FULL_PREFILL_QUERY_ROWS && !long_block)
            .then(|| FullDenseCache::allocate(&owner)).transpose()?;
        Ok(Self {
            bridge,
            geometry,
            owner,
            rank: runtime.rank,
            max_context: runtime.max_context,
            slot_capacity: slots,
            query_cap,
            long_block,
            single_call_rows,
            device,
            long: None,
            full_dense,
            borrowed: None,
            mega: None,
            borrowed_mega: None,
        })
    }

    /// R3 9.25: route this full prefill layer through the fused attention (Some) or the
    /// BF16 sparse prefill (None). The fused path reads the raw permuted Q from the
    /// projection scratch (`full_query_projection_scratch`).
    pub(in crate::real) fn set_mega(&mut self, inputs: Option<MegaLayerInputs>) -> Result<()> {
        if inputs.is_some() && !self.bridge.has_mega() {
            return Err("Pro R3 mega attention needs the mega FlashMLA bridge".into());
        }
        self.mega = inputs;
        Ok(())
    }

    /// R3 9.25: a non-owning view of the last fused attention's packed per-32 scales.
    pub(in crate::real) fn mega_scales_view(&self) -> Option<DeviceBuf> {
        self.borrowed_mega.as_ref().filter(|_| self.mega.is_some())
            .map(|out| DeviceBuf::from_dev_ptr(out.sf.ptr().cast_mut(), out.sf.bytes()))
    }

    /// Item B4: reserve this rank thread's resident metadata slots at startup, before any
    /// graph capture (`IG_PRO_VARLEN_RESIDENT_PREALLOC`, default on): the writer rows and
    /// gather blobs of the three compressions, the fused C4 K plan and, with the C4 device
    /// selection, its score metadata and gather ids.
    pub(in crate::real) fn reserve_resident(&self, device_c4: bool) -> Result<()> {
        use super::varlen::{reserve_resident, resident_capacity, resident_kind, resident_writer_parts, ResidentKind};
        if !super::varlen::resident_meta() || !super::varlen::resident_prealloc() {
            return Ok(());
        }
        let gather = self.device.resident_gather_parts();
        for ratio in [0, 4, 128] {
            if resident_kind(ResidentKind::Writer) {
                reserve_resident(&self.owner, ResidentKind::Writer, ratio, resident_capacity(&resident_writer_parts()))?;
            }
            if resident_kind(ResidentKind::Gather) {
                reserve_resident(&self.owner, ResidentKind::Gather, ratio, resident_capacity(&gather))?;
            }
        }
        if resident_kind(ResidentKind::FusedK) {
            reserve_resident(&self.owner, ResidentKind::FusedK, 4, resident_capacity(&super::c4_index::fused_resident_parts()))?;
        }
        if device_c4 && resident_kind(ResidentKind::C4Score) {
            // With a long region the slot holds the long layout's 4096-page tables too.
            reserve_resident(&self.owner, ResidentKind::C4Score, 4,
                             super::c4_index::device_meta_capacity(super::c4_index::device_rows())?)?;
        }
        if device_c4 && resident_kind(ResidentKind::GatherIds) {
            reserve_resident(&self.owner, ResidentKind::GatherIds, 4, resident_capacity(&gather[2..]))?;
        }
        Ok(())
    }

    pub(in super::super) fn query_cap(&self) -> usize {
        self.query_cap
    }

    /// The instance this workspace's bridge belongs to.
    pub(in crate::real) fn geometry(&self) -> AttentionGeometry {
        self.geometry
    }

    /// Long geometry: make the on-demand gather workspace hold `bytes` (from
    /// [`LongGatherBytes::for_step`] over a long prefill step's spans, or over the spans' final
    /// positions to allocate once per request). Allocates on the device when the current one is
    /// smaller (outside any graph capture); grows only, until [`Self::release_long_gather`].
    /// A step whose gather fits the resident workspace never uses it.
    pub(crate) fn reserve_long_gather(&mut self, bytes: LongGatherBytes) -> Result<()> {
        self.owner.check()?;
        let held = self.long.as_ref().map(|long| long.bytes);
        if held.is_some_and(|held| held.covers(&bytes)) {
            return Ok(());
        }
        let wanted = held.map_or(bytes, |held| held.max(&bytes)).rounded();
        // The old workspace goes before the new one is allocated (no long step is in flight
        // between layers of different steps; within a step every layer fits the first one).
        self.long = None;
        self.long = Some(LongGatherWorkspace::allocate(&self.owner, wanted)?);
        Ok(())
    }

    /// Long geometry: free the on-demand gather workspace (no long request is resident).
    #[allow(dead_code)] // The long-geometry path calls it.
    pub(crate) fn release_long_gather(&mut self) {
        self.long = None;
    }

    /// Long geometry: the on-demand gather workspace held now.
    #[allow(dead_code)] // The long-geometry path calls it.
    pub(crate) fn long_gather_bytes(&self) -> Option<LongGatherBytes> {
        self.long.as_ref().map(|long| long.bytes)
    }

    /// Long geometry: the workspace for a plan that does not fit the resident one: the
    /// on-demand workspace, grown to the plan when the long geometry is on.
    fn long_workspace_for(&mut self, plan: &Bf16Gather) -> Result<&mut LongGatherWorkspace> {
        self.long_workspace_with(LongGatherBytes::for_plan(plan))
    }

    /// [`Self::long_workspace_for`] for what `needed` lists.
    fn long_workspace_with(&mut self, needed: LongGatherBytes) -> Result<&mut LongGatherWorkspace> {
        if !self.long.as_ref().is_some_and(|long| long.bytes.covers(&needed)) {
            if !long_gather_enabled() {
                return Err("Pro BF16 sparse prefill rows exceed the resident workspace".into());
            }
            self.reserve_long_gather(needed)?;
        }
        Ok(self.long.as_mut().expect("reserved above"))
    }

    /// Device bytes of the resident workspace [`Self::load`] allocates for `slots` slots,
    /// `query_cap` query rows and an engine configured for `max_context` positions.
    pub(crate) fn static_workspace_bytes(slots: usize, max_context: usize, query_cap: usize) -> Result<usize> {
        Ok(WorkspaceBytes::new(slots, static_context(max_context), query_cap)?.total())
    }

    /// [`Self::static_workspace_bytes`] of the long instance's workspace of the long prefill
    /// blocks (8192 query rows of varlen blocks).
    #[cfg(test)]
    pub(crate) fn static_long_block_workspace_bytes(slots: usize, max_context: usize) -> Result<usize> {
        Ok(WorkspaceBytes::for_kind(slots, static_context(max_context), LONG_VARLEN_PREFILL_ROWS, true)?.total())
    }

    pub(in crate::real) fn full_query_projection_scratch(&mut self) -> Result<&mut DeviceBuf> {
        self.owner.check()?;
        if self.query_cap != FULL_PREFILL_QUERY_ROWS
            || self.single_call_rows != Some(FULL_PREFILL_QUERY_ROWS)
        {
            return Err("Full query projection needs the M8192 FlashMLA workspace".into());
        }
        let output = &mut self.device.output;
        device_span(&self.owner, output, ProPackedFullQuery::BYTES)?;
        // Query Norm+RoPE reads this scratch on the per-thread stream before
        // FlashMLA overwrites it with the attention result on the same stream.
        Ok(output)
    }

    pub(super) fn check(&self, runtime: &ProPackedAttentionRank, pages: &PagedKv) -> Result<()> {
        self.owner.check()?;
        if runtime.rank != self.rank
            || pages.config().slots != self.slot_capacity
            || pages.config().max_context != self.max_context
        {
            return Err("Pro BF16 sparse prefill workspace owner or capacity differs".into());
        }
        Ok(())
    }

    /// R2 E-3 (`DS_PRO_FLASHMLA_ASYNC=1`): the bridge's gathers neither clear
    /// nor read their status; it is cleared once per prefill step here (in
    /// stream order) and read after the step's drain.
    pub(in crate::real) fn clear_gather_status(&mut self) -> Result<()> {
        if flashmla_async() {
            self.owner.check()?;
            let bytes = self.device.status.bytes();
            ig_kernels::zero_async(&mut self.device.status, bytes)?;
        }
        Ok(())
    }

    /// # Safety
    /// Call after the prefill step drained its stream.
    pub(in crate::real) fn check_gather_status(&self) -> Result<()> {
        if flashmla_async() {
            let mut word = [0u8; 4];
            self.device.status.read(0, &mut word)?;
            if word != [0; 4] {
                return Err("Packed V4 gather physical row differs (deferred status)".into());
            }
        }
        Ok(())
    }

    pub(in crate::real) fn stage_full_dense(
        &mut self, runtime: &ProPackedAttentionRank, pages: &PagedKv, step: StepId,
    ) -> Result<()> {
        self.check(runtime, pages)?;
        let cache = self.full_dense.as_mut().ok_or("Full prefill dense workspace is absent")?;
        cache.ready = None;
        if full_dense_cache() && cache.template {
            let (dense, swa, extra) = FullDensePlan::ids(pages, step, self.rank.rank())?;
            return cache.stage_ids(dense, &swa, &extra);
        }
        let plan = FullDensePlan::build(pages, step, self.rank.rank())?;
        cache.stage(&plan)
    }

    pub(super) fn full_dense_slots(
        &self, pages: &PagedKv, step: StepId,
    ) -> Result<(Buffer, &[i32; FULL_PREFILL_QUERY_ROWS / 128])> {
        self.owner.check()?;
        let cache = self.full_dense.as_ref().ok_or("Full prefill dense workspace is absent")?;
        cache.check_step(pages, step)?;
        Ok((Buffer::read(&cache.swa_ids), &cache.c128_physical))
    }

    pub(super) fn attend_full_dense(
        &mut self, pages: &PagedKv, step: StepId, swa: &DevicePool, extra: Option<&DevicePool>,
        query: &DeviceBuf, sink: &DeviceBuf,
    ) -> Result<&mut DeviceBuf> {
        self.owner.check()?;
        let cache = self.full_dense.as_ref().ok_or("Full prefill dense workspace is absent")?;
        cache.check_step(pages, step)?;
        let rows = FULL_PREFILL_QUERY_ROWS;
        let (selection, width, compressed) = match extra {
            None => (&cache.c0, FULL_C0_WIDTH, 0),
            Some(_) => (&cache.c128, FULL_C128_WIDTH, cache.c128_physical.len()),
        };
        let kv_rows = rows + compressed;
        let device = &mut self.device;
        if self.single_call_rows != Some(rows) || kv_rows * KV_ROW_BYTES > device.kv.bytes()
            || query.bytes() != rows * QUERY_ROW_BYTES
        {
            return Err("Full sparse prefill needs the exact resident M8192 workspace".into());
        }
        gather_staged_kv(
            &self.bridge, &self.owner, &mut device.kv, &mut device.status, self.geometry,
            (swa, &cache.swa_ids, rows), extra.map(|pool| (pool, &cache.c128_ids, compressed)),
        )?;
        crate::real::pro_prefill_marks::mark("dense.gather");
        if let Some(mega) = self.mega.as_ref() {
            self.borrowed = None;
            self.borrowed_mega = None;
            let mut unused = DeviceBuf::from_dev_ptr(query.ptr().cast_mut(), query.bytes());
            let inputs = MegaPrefillInputs {
                positions: &mega.positions, cos_sin: &mega.cos_sin, cos_sin_rows: mega.cos_sin_rows,
                rms_norm_eps: mega.rms_norm_eps,
            };
            let launched = unsafe {
                self.bridge.launch_mega(
                    &device.output, &device.kv, &selection.indices, &selection.lengths, sink, &mut unused,
                    kv_rows, width, &inputs, self.owner.device, PER_THREAD_STREAM,
                )
            };
            crate::real::pro_prefill_marks::mark("dense.flash");
            let output = launched.map_err(|error| finish_borrowed_flash(Err(error)).unwrap_err())?;
            return Ok(&mut self.borrowed_mega.insert(output).fp8);
        }
        if self.bridge.has_borrowed_output() {
            self.borrowed = None;
            let launched = unsafe {
                self.bridge.launch_borrowed(
                    query, &device.kv, &selection.indices, &selection.lengths, sink, &mut device.output,
                    rows, kv_rows, width, self.owner.device, PER_THREAD_STREAM,
                )
            };
            crate::real::pro_prefill_marks::mark("dense.flash");
            let output = launched.map_err(|error| finish_borrowed_flash(Err(error)).unwrap_err())?;
            return Ok(&mut self.borrowed.insert(output).view);
        }
        let flash = finish_borrowed_flash(unsafe {
            self.bridge.launch(
                query, &device.kv, &selection.indices, &selection.lengths, sink, &mut device.output,
                0..rows, kv_rows, width, self.owner.device, PER_THREAD_STREAM,
            )
        });
        crate::real::pro_prefill_marks::mark("dense.flash");
        flash?;
        Ok(&mut device.output)
    }

    /// Read retained C4 operands only for the explicitly enabled quality trace.
    /// The caller finishes the original attention operation before visiting and
    /// invokes this before any later layer can reuse the shared workspace.
    pub(in crate::real) fn visit_c4_full_inputs(
        &self,
        mut visit: impl FnMut(&'static str, &DeviceBuf, usize) -> Result<()>,
    ) -> Result<FullC4IndexTrace> {
        self.owner.check()?;
        let rows = FULL_PREFILL_QUERY_ROWS;
        let kv_rows = rows + rows / 4;
        if self.single_call_rows != Some(rows)
            || crate::ProC4Nonpaged8192::BF16_INDEX_WIDTH != FULL_C4_INDEX_WIDTH
            || self.device.kv.bytes() < kv_rows * KV_ROW_BYTES
            || self.device.indices.bytes() != rows * FULL_C4_INDEX_ROW_BYTES
            || self.device.lengths.bytes() != rows * size_of::<i32>()
        {
            return Err("Full C4 input trace requires original M8192 geometry".into());
        }
        visit("kv", &self.device.kv, kv_rows * KV_ROW_BYTES)?;
        visit("lengths", &self.device.lengths, rows * size_of::<i32>())?;
        trace_full_c4_indices(|offset, chunk| Ok(self.device.indices.read(offset, chunk)?))
    }

    pub(super) fn attend_c4_full(
        &mut self,
        swa: &DevicePool,
        extra: &DevicePool,
        ids: C4GatherIds<'_>,
        nonpaged: &crate::ProC4Nonpaged8192,
        selection: &crate::ProC4Nonpaged8192Selection,
        query: &DeviceBuf,
        sink: &DeviceBuf,
    ) -> Result<&mut DeviceBuf> {
        self.owner.check()?;
        let rows = FULL_PREFILL_QUERY_ROWS;
        let extra_rows = rows / 4;
        let kv_rows = rows + extra_rows;
        let device = &mut self.device;
        if self.single_call_rows != Some(rows)
            || kv_rows * KV_ROW_BYTES > device.kv.bytes()
            || query.bytes() != rows * QUERY_ROW_BYTES
            || device.indices.bytes() != crate::ProC4Nonpaged8192::BF16_INDEX_BYTES
            || device.lengths.bytes() != crate::ProC4Nonpaged8192::BF16_LENGTH_BYTES
        {
            return Err("Full C4 sparse prefill needs the exact single-call resident workspace".into());
        }
        match ids {
            C4GatherIds::Host(swa_ids, extra_ids) => {
                gather_kv(&self.bridge, &self.owner, device, self.geometry, swa, swa_ids, Some(extra), extra_ids)?;
            }
            C4GatherIds::Staged(swa_ids, extra_ids) => {
                gather_staged_kv(
                    &self.bridge, &self.owner, &mut device.kv, &mut device.status, self.geometry,
                    (swa, swa_ids, rows), Some((extra, extra_ids, extra_rows)),
                )?;
            }
        }
        crate::real::pro_prefill_marks::mark("c4.gather");
        // The selection remains borrowed throughout the same-stream boxed call.
        // A launch error can still leave the combine owning these allocations.
        let combined = unsafe {
            nonpaged.combine_bf16_indices(selection, 0..rows, extra_rows, &mut device.indices, &mut device.lengths)
        };
        crate::real::pro_prefill_marks::mark("c4.combine");
        if let Some(mega) = self.mega.as_ref() {
            self.borrowed = None;
            self.borrowed_mega = None;
            let mut unused = DeviceBuf::from_dev_ptr(query.ptr().cast_mut(), query.bytes());
            let inputs = MegaPrefillInputs {
                positions: &mega.positions, cos_sin: &mega.cos_sin, cos_sin_rows: mega.cos_sin_rows,
                rms_norm_eps: mega.rms_norm_eps,
            };
            let launched = combined.and_then(|()| unsafe {
                self.bridge.launch_mega(
                    &device.output, &device.kv, &device.indices, &device.lengths, sink, &mut unused,
                    kv_rows, crate::ProC4Nonpaged8192::BF16_INDEX_WIDTH, &inputs, self.owner.device,
                    PER_THREAD_STREAM,
                )
            });
            crate::real::pro_prefill_marks::mark("c4.flash");
            let output = match launched {
                Ok(output) => output,
                Err(error) => {
                    let error = finish_borrowed_flash(Err(error)).unwrap_err();
                    drain_chunk_copies();
                    return Err(error);
                }
            };
            return Ok(&mut self.borrowed_mega.insert(output).fp8);
        }
        if self.bridge.has_borrowed_output() {
            self.borrowed = None;
            let launched = combined.and_then(|()| unsafe {
                self.bridge.launch_borrowed(
                    query, &device.kv, &device.indices, &device.lengths, sink, &mut device.output,
                    rows, kv_rows, crate::ProC4Nonpaged8192::BF16_INDEX_WIDTH,
                    self.owner.device, PER_THREAD_STREAM,
                )
            });
            crate::real::pro_prefill_marks::mark("c4.flash");
            let output = match launched {
                Ok(output) => output,
                Err(error) => {
                    let error = finish_borrowed_flash(Err(error)).unwrap_err();
                    drain_chunk_copies();
                    return Err(error);
                }
            };
            return Ok(&mut self.borrowed.insert(output).view);
        }
        let launched = combined.and_then(|()| {
            finish_borrowed_flash(unsafe {
                self.bridge.launch(
                    query, &device.kv, &device.indices, &device.lengths, sink, &mut device.output,
                    0..rows, kv_rows, crate::ProC4Nonpaged8192::BF16_INDEX_WIDTH,
                    self.owner.device, PER_THREAD_STREAM,
                )
            })
        });
        crate::real::pro_prefill_marks::mark("c4.flash");
        if launched.is_err() {
            drain_chunk_copies();
        }
        launched?;
        Ok(&mut device.output)
    }

    /// Whether `plan` fits the resident workspace: KV staging and query rows (the launch's
    /// admission) and each id part. Every plan of the short geometry does.
    fn resident_admits(&self, plan: &Bf16Gather) -> bool {
        let [indices, _, swa_ids, extra_ids] = self.device.resident_gather_parts();
        gather_admitted(plan, self.device.kv.bytes(), self.query_cap, self.long_block)
            && plan.indices.len() * 4 <= indices && plan.swa.len() * 4 <= swa_ids && plan.extra.len() * 4 <= extra_ids
    }

    /// Long geometry: [`Self::attend`] for a plan past the resident workspace, through the
    /// on-demand workspace (its ids, indices and KV staging; lengths, output and status stay
    /// resident). The ids are written per layer.
    fn attend_long(
        &mut self, plan: &Bf16Gather, swa: &DevicePool, extra: Option<&DevicePool>, query: &DeviceBuf, sink: &DeviceBuf,
    ) -> Result<&mut DeviceBuf> {
        self.long_workspace_for(plan)?;
        let Self { bridge, owner, device, long, single_call_rows, geometry, borrowed, .. } = self;
        let long = long.as_mut().expect("reserved above");
        // A plan whose key the workspace already holds (the step's earlier layer of the same
        // plan) is on the device: only the lengths, which the resident combine also writes, go up.
        if !LongGatherWorkspace::holds(&long.indices_key, &plan.key) {
            long.indices_key = None;
            write_ids(&mut long.indices, &plan.indices)?;
            long.indices_key = plan.key.clone();
        }
        write_ids(&mut device.lengths, &plan.lengths)?;
        if !LongGatherWorkspace::holds(&long.ids_key, &plan.key) {
            long.ids_key = None;
            write_ids(&mut long.swa_ids, &plan.swa)?;
            write_ids(&mut long.extra_ids, &plan.extra)?;
            long.ids_key = plan.key.clone();
        }
        let compressed = if plan.extra.is_empty() {
            None
        } else {
            Some((extra.ok_or("Pro BF16 prefill compressed arena is absent")?, &long.extra_ids, plan.extra.len()))
        };
        gather_staged_kv(bridge, owner, &mut long.kv, &mut device.status, *geometry, (swa, &long.swa_ids, plan.swa.len()), compressed)?;
        launch_rows(
            bridge, owner, borrowed, &mut device.output, (query, &long.kv, &long.indices, &device.lengths, sink),
            plan.lengths.len(), plan.extra.len() + plan.swa.len(), plan.width, *single_call_rows,
        )
    }

    /// Long geometry with the C128 device combine (`IG_PRO_LONG_C128_DEVICE`, on unless `0`):
    /// whether a C128 layer whose plan without indices is `ids` takes the on-demand workspace,
    /// as [`Self::attend`] sends a host plan past the resident workspace. Those layers get their
    /// index matrix and lengths from the device ([`Self::attend_c128_device`]); every other
    /// layer keeps its host plan.
    pub(super) fn c128_device_takes(&self, ids: &Bf16Gather) -> bool {
        let [indices, _, swa_ids, extra_ids] = self.device.resident_gather_parts();
        device_c128_takes(self.geometry, self.query_cap, self.long_block, [self.device.kv.bytes(), indices, swa_ids, extra_ids], ids)
    }

    /// Long geometry: [`Self::attend_long`] for a C128 layer whose index matrix and lengths
    /// SGLang's combine writes on the device from the step's `inputs`, once a step (the step's
    /// later C128 layers find them in place, by the plan's key). `ids` is the layer's plan without
    /// its indices; `host` (`IG_PRO_LONG_C128_DEVICE_CHECK=1`) the host plan of the same layer,
    /// compared after a drain.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend_c128_device(
        &mut self,
        ids: &Bf16Gather,
        inputs: &super::c128_device::C128Inputs,
        swa: &DevicePool,
        extra: Option<&DevicePool>,
        query: &DeviceBuf,
        sink: &DeviceBuf,
        host: Option<&Bf16Gather>,
    ) -> Result<&mut DeviceBuf> {
        self.owner.check()?;
        let rows = ids.rows;
        if !self.c128_device_takes(ids) || !ids.indices.is_empty() || rows * QUERY_ROW_BYTES != query.bytes()
            || inputs.rows != rows || inputs.width != ids.width || inputs.requests != ids.span_count
            || inputs.compressed_rows != ids.extra.len() || inputs.swa_rows != ids.swa.len()
        {
            return Err("Pro long C128 device plan differs from its gather ids or the workspace".into());
        }
        self.long_workspace_with(LongGatherBytes::for_device_indices(ids))?;
        let Self { bridge, owner, device, long, single_call_rows, geometry, borrowed, .. } = self;
        let long = long.as_mut().expect("reserved above");
        if !LongGatherWorkspace::holds(&long.indices_key, &ids.key) {
            long.indices_key = None;
            super::c128_device::combine(inputs, &long.indices)?;
            if let Some(host) = host {
                check_c128_device(&long.indices, ids, host)?;
            }
            long.indices_key = ids.key.clone();
        }
        let lengths = super::c128_device::lengths_view(rows)?;
        if !LongGatherWorkspace::holds(&long.ids_key, &ids.key) {
            long.ids_key = None;
            write_ids(&mut long.swa_ids, &ids.swa)?;
            write_ids(&mut long.extra_ids, &ids.extra)?;
            long.ids_key = ids.key.clone();
        }
        let compressed = if ids.extra.is_empty() {
            None
        } else {
            Some((extra.ok_or("Pro BF16 prefill compressed arena is absent")?, &long.extra_ids, ids.extra.len()))
        };
        gather_staged_kv(bridge, owner, &mut long.kv, &mut device.status, *geometry, (swa, &long.swa_ids, ids.swa.len()), compressed)?;
        launch_rows(
            bridge, owner, borrowed, &mut device.output, (query, &long.kv, &long.indices, &lengths, sink),
            rows, ids.extra.len() + ids.swa.len(), ids.width, *single_call_rows,
        )
    }

    pub(super) fn attend(
        &mut self,
        plan: &Bf16Gather,
        swa: &DevicePool,
        extra: Option<&DevicePool>,
        query: &DeviceBuf,
        sink: &DeviceBuf,
        resident: Option<usize>,
    ) -> Result<&mut DeviceBuf> {
        self.owner.check()?;
        if plan.lengths.len() * QUERY_ROW_BYTES == query.bytes() && !self.resident_admits(plan)
            && gather_admitted(plan, usize::MAX, self.query_cap, self.long_block)
        {
            return self.attend_long(plan, swa, extra, query, sink);
        }
        let device = &mut self.device;
        if !gather_admitted(plan, device.kv.bytes(), self.query_cap, self.long_block)
            || plan.lengths.len() * QUERY_ROW_BYTES != query.bytes()
        {
            return Err("Pro BF16 sparse prefill rows exceed the resident workspace".into());
        }
        // Item B4 (`resident`: the layer's compression ratio): the indices, lengths and
        // gather ids go up into one resident slot, each part at its fixed offset with only
        // its used bytes copied, through a pinned bank (no pageable copy); once per step for
        // the layers whose plan repeats (C128, SWA-only: same key), every layer otherwise.
        let views;
        let (indices, lengths) = if let Some(ratio) = resident {
            let parts = plan.resident_parts();
            let (base, offsets) = super::varlen::stage_resident_parts(
                &self.owner, super::varlen::ResidentKind::Gather, ratio, &device.resident_gather_parts(), &parts,
                plan.key.clone(),
            )?;
            let view = |index: usize| super::varlen::resident_view(base, offsets[index], parts[index].len());
            let [indices, lengths, swa_ids, extra_ids] = [view(0), view(1), view(2), view(3)];
            let compressed = if plan.extra.is_empty() {
                None
            } else {
                Some((extra.ok_or("Pro BF16 prefill compressed arena is absent")?, &extra_ids, plan.extra.len()))
            };
            gather_staged_kv(&self.bridge, &self.owner, &mut device.kv, &mut device.status, self.geometry,
                (swa, &swa_ids, plan.swa.len()), compressed)?;
            views = (indices, lengths);
            (&views.0, &views.1)
        } else {
            write_ids(&mut device.indices, &plan.indices)?;
            write_ids(&mut device.lengths, &plan.lengths)?;
            gather_kv(&self.bridge, &self.owner, device, self.geometry, swa, &plan.swa, extra, &plan.extra)?;
            (&device.indices, &device.lengths)
        };
        // Both launch modes share the full rebased KV union, index matrix and
        // output owner. The tiled path advances only the logical query interval.
        launch_rows(
            &self.bridge, &self.owner, &mut self.borrowed, &mut device.output, (query, &device.kv, indices, lengths, sink),
            plan.lengths.len(), plan.extra.len() + plan.swa.len(), plan.width, self.single_call_rows,
        )
    }

    /// Item B4: a device-selected C4 layer. The gather ids repeat across the step's C4
    /// layers and stay resident; SGLang's combine writes this layer's indices and lengths
    /// into the workspace from the device TopK; then the gather and the sparse prefill.
    /// `host` (the check): the host plan of the same layer, compared after a drain.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend_device(
        &mut self,
        plan: &Bf16Gather,
        swa: &DevicePool,
        extra: Option<&DevicePool>,
        query: &DeviceBuf,
        sink: &DeviceBuf,
        step: &super::c4_device::DeviceStep,
        host: Option<&Bf16Gather>,
    ) -> Result<&mut DeviceBuf> {
        self.owner.check()?;
        let rows = step.inputs.rows;
        let kv_rows = plan.extra.len() + plan.swa.len();
        let [_, _, swa_cap, extra_cap] = self.device.resident_gather_parts();
        let shape_ok = plan.width == super::c4_device::WIDTH
            && (1..=self.query_cap).contains(&rows)
            && rows * QUERY_ROW_BYTES == query.bytes();
        // Long geometry: a history past the resident workspace gathers into the on-demand one
        // (the combine's indices and lengths stay resident: C4 width, query rows).
        let long = shape_ok
            && (kv_rows * KV_ROW_BYTES > self.device.kv.bytes() || plan.swa.len() * 4 > swa_cap
                || plan.extra.len() * 4 > extra_cap);
        if long {
            self.long_workspace_for(plan)?;
        }
        let device = &mut self.device;
        let mut long_workspace = if long { self.long.as_mut() } else { None };
        if !shape_ok || (long_workspace.is_none() && kv_rows * KV_ROW_BYTES > device.kv.bytes()) {
            return Err("Pro device C4 sparse prefill rows exceed the resident workspace".into());
        }
        let (swa_ids, extra_ids) = if let Some(workspace) = long_workspace.as_mut() {
            if !LongGatherWorkspace::holds(&workspace.ids_key, &plan.key) {
                workspace.ids_key = None;
                write_ids(&mut workspace.swa_ids, &plan.swa)?;
                write_ids(&mut workspace.extra_ids, &plan.extra)?;
                workspace.ids_key = plan.key.clone();
            }
            (DeviceBuf::from_dev_ptr(workspace.swa_ids.ptr().cast_mut(), plan.swa.len() * 4),
             DeviceBuf::from_dev_ptr(workspace.extra_ids.ptr().cast_mut(), plan.extra.len() * 4))
        } else if super::varlen::resident_kind(super::varlen::ResidentKind::GatherIds) {
            // Long geometry too: here the ids fit the resident capacities (a plan past them took
            // the on-demand workspace above), which the long instance's workspace shares.
            // The step's C4 layers share these ids (same key): one upload a step, used bytes only.
            let parts = [ig_kernels::as_bytes(&plan.swa), ig_kernels::as_bytes(&plan.extra)];
            let (base, offsets) = super::varlen::stage_resident_parts(
                &self.owner, super::varlen::ResidentKind::GatherIds, 4, &[swa_cap, extra_cap], &parts, plan.key.clone(),
            )?;
            (super::varlen::resident_view(base, offsets[0], parts[0].len()),
             super::varlen::resident_view(base, offsets[1], parts[1].len()))
        } else {
            write_ids(&mut device.swa_ids, &plan.swa)?;
            write_ids(&mut device.extra_ids, &plan.extra)?;
            (DeviceBuf::from_dev_ptr(device.swa_ids.ptr().cast_mut(), plan.swa.len() * 4),
             DeviceBuf::from_dev_ptr(device.extra_ids.ptr().cast_mut(), plan.extra.len() * 4))
        };
        super::c4_device::combine(&step.inputs, step.base, step.source, &device.indices, &device.lengths)?;
        let compressed = if plan.extra.is_empty() {
            None
        } else {
            Some((extra.ok_or("Pro BF16 prefill compressed arena is absent")?, &extra_ids, plan.extra.len()))
        };
        let geometry = self.geometry;
        let kv = match long_workspace {
            Some(workspace) => &mut workspace.kv,
            None => &mut device.kv,
        };
        gather_staged_kv(&self.bridge, &self.owner, kv, &mut device.status, geometry,
            (swa, &swa_ids, plan.swa.len()), compressed)?;
        if let Some(host) = host {
            ig_kernels::sync_per_thread()?;
            let mut indices = vec![0u8; rows * plan.width * 4];
            let mut lengths = vec![0u8; rows * 4];
            device.indices.read(0, &mut indices)?;
            device.lengths.read(0, &mut lengths)?;
            let indices: Vec<i32> = indices.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let lengths: Vec<i32> = lengths.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            if host.swa != plan.swa || host.extra != plan.extra || host.lengths != lengths {
                return Err("Pro device C4 plan differs from the host plan (gather ids or lengths)".into());
            }
            if let Some(row) = (0..rows).find(|&row| {
                let live = lengths[row] as usize;
                indices[row * plan.width..row * plan.width + live] != host.indices[row * plan.width..row * plan.width + live]
            }) {
                return Err(format!("Pro device C4 indices differ from the host plan at row {row}").into());
            }
        }
        launch_rows(
            &self.bridge, &self.owner, &mut self.borrowed, &mut device.output,
            (query, kv, &device.indices, &device.lengths, sink), rows, kv_rows, plan.width, self.single_call_rows,
        )
    }
}

/// [`ProPackedBf16Prefill::c128_device_takes`] for a workspace of `geometry` and `query_cap` query
/// rows (`long_block`: the long prefill blocks' 8192-row varlen workspace, not the M8192 one)
/// whose resident parts hold `resident` bytes (KV staging, index matrix, SWA ids, compressed
/// ids): the rule [`ProPackedBf16Prefill::attend`] applies to the full host plan
/// (`!resident_admits` and admitted at any KV size), from the plan without its indices.
fn device_c128_takes(
    geometry: AttentionGeometry, query_cap: usize, long_block: bool, resident: [usize; 4], ids: &Bf16Gather,
) -> bool {
    let [kv, indices, swa_ids, extra_ids] = resident;
    let fits = (ids.extra.len() + ids.swa.len()) * KV_ROW_BYTES <= kv && ids.rows * ids.width * 4 <= indices
        && ids.swa.len() * 4 <= swa_ids && ids.extra.len() * 4 <= extra_ids;
    geometry == AttentionGeometry::Long && (query_cap != FULL_PREFILL_QUERY_ROWS || long_block)
        && (1..=query_cap).contains(&ids.rows) && !fits
}

/// `IG_PRO_LONG_C128_DEVICE_CHECK=1`: the device combine's index matrix (in `indices`) and
/// lengths against the host plan `host` of the same layer, every integer (it drains). The
/// gather ids of the plan without indices (`ids`) must be the host plan's too.
fn check_c128_device(indices: &DeviceBuf, ids: &Bf16Gather, host: &Bf16Gather) -> Result<()> {
    ig_kernels::sync_per_thread()?;
    let rows = ids.rows;
    let read = |buffer: &DeviceBuf, count: usize| -> Result<Vec<i32>> {
        let mut bytes = vec![0u8; count * 4];
        buffer.read(0, &mut bytes)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|word| i32::from_le_bytes(*word)).collect())
    };
    let device_indices = read(indices, rows * ids.width)?;
    let device_lengths = read(&super::c128_device::lengths_view(rows)?, rows)?;
    if host.swa != ids.swa || host.extra != ids.extra || host.width != ids.width || host.lengths.len() != rows {
        return Err("Pro long C128 device plan differs from the host plan (gather ids or shape)".into());
    }
    let width = ids.width;
    match super::c128_device::first_difference(width, (&device_indices, &device_lengths), (&host.indices, &host.lengths)) {
        None => {
            eprintln!("PRO_LONG_C128_DEVICE_CHECK_OK rows={rows} width={width} requests={}", ids.span_count);
            Ok(())
        }
        Some((row, Some(column))) => Err(format!(
            "Pro long C128 device indices differ from the host plan at row {row} column {column}: device {} host {}",
            device_indices[row * width + column], host.indices[row * width + column],
        ).into()),
        Some((row, None)) => Err(format!(
            "Pro long C128 device lengths differ from the host plan at row {row}: device {:?} host {:?}",
            device_lengths.get(row), host.lengths.get(row),
        ).into()),
    }
}

/// R2 E-3: `DS_PRO_FLASHMLA_ASYNC=1` (needs a FlashMLA bridge built with it).
pub(in crate::real) fn flashmla_async() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS_PRO_FLASHMLA_ASYNC").as_deref() == Ok("1"))
}

fn write_ids(out: &mut DeviceBuf, ids: &[i32]) -> Result<()> {
    let bytes = ig_kernels::as_bytes(ids);
    if bytes.len() > out.bytes() {
        return Err("Pro BF16 sparse prefill metadata exceeds its resident workspace".into());
    }
    if !bytes.is_empty() {
        out.write(0, bytes)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gather_kv(
    bridge: &FlashMlaV4PrefillBridge,
    owner: &ProOperatorOwner,
    device: &mut ResidentWorkspace,
    geometry: AttentionGeometry,
    swa: &DevicePool,
    swa_ids: &[i32],
    extra: Option<&DevicePool>,
    extra_ids: &[i32],
) -> Result<()> {
    write_ids(&mut device.swa_ids, swa_ids)?;
    write_ids(&mut device.extra_ids, extra_ids)?;
    let compressed = if extra_ids.is_empty() {
        None
    } else {
        Some((extra.ok_or("Pro BF16 prefill compressed arena is absent")?, &device.extra_ids, extra_ids.len()))
    };
    gather_staged_kv(bridge, owner, &mut device.kv, &mut device.status, geometry,
        (swa, &device.swa_ids, swa_ids.len()), compressed)
}

/// Gather `geometry`'s region of each arena: the short region for a short workspace, the
/// whole arena (short and long regions) for a long one.
fn gather_staged_kv(
    bridge: &FlashMlaV4PrefillBridge,
    owner: &ProOperatorOwner,
    kv: &mut DeviceBuf,
    status: &mut DeviceBuf,
    geometry: AttentionGeometry,
    (swa, swa_ids, swa_count): (&DevicePool, &DeviceBuf, usize),
    extra: Option<(&DevicePool, &DeviceBuf, usize)>,
) -> Result<()> {
    let offset = if let Some((pool, ids, count)) = extra {
        let (layout, bytes) = pool.region(geometry)?;
        // The bridge drains each gather before its status buffer can be reused.
        finish_borrowed_flash(unsafe {
            bridge.gather(layout, bytes, ids, count, kv, 0, status, owner.device, PER_THREAD_STREAM)
        })?;
        count
    } else {
        0
    };
    let (layout, bytes) = swa.region(geometry)?;
    finish_borrowed_flash(unsafe {
        bridge.gather(layout, bytes, swa_ids, swa_count, kv, offset, status, owner.device, PER_THREAD_STREAM)
    })
}

/// The sparse prefill launch's own admission of a gather plan: its KV union fits the
/// resident workspace and its query rows the workspace's query capacity.
/// `long_block`: the workspace of the long prefill blocks, whose 8192 query rows take any varlen
/// block (the M8192 full prefill workspace takes only its one complete prompt above 128 rows).
fn gather_admitted(plan: &Bf16Gather, kv_bytes: usize, query_cap: usize, long_block: bool) -> bool {
    (plan.extra.len() + plan.swa.len()) * KV_ROW_BYTES <= kv_bytes
        && (1..=query_cap).contains(&plan.lengths.len())
        && !(query_cap == FULL_PREFILL_QUERY_ROWS && !long_block
            && plan.lengths.len() > MAX_PACKED_BF16_PREFILL_ROWS
            && (plan.lengths.len() != FULL_PREFILL_QUERY_ROWS || plan.span_count != 1))
        && plan.indices.len() == plan.lengths.len() * plan.width
}

/// A rank-local prefill step's gather plan against the resident
/// workspace that `slots`, `context` and `query_cap` size (the launch's own admission).
#[cfg(test)]
pub(crate) fn replay_bf16_gather(
    pages: &PagedKv, step: StepId, ratio: Compression, inputs: &[ProPackedSequence<'_>],
    query_cap: usize,
) -> Result<usize> {
    let config = pages.config();
    let bytes = WorkspaceBytes::new(config.slots, static_context(config.max_context), query_cap)?;
    let plan = make_bf16_gather(pages, step, ratio, inputs)?;
    if !gather_admitted(&plan, bytes.kv, query_cap, false)
        || plan.indices.len() * 4 > bytes.indices
        || plan.lengths.len() * 4 > bytes.lengths
        || plan.swa.len() * 4 > bytes.swa_ids
        || plan.extra.len() * 4 > bytes.extra_ids
    {
        return Err("Pro BF16 sparse prefill rows exceed the resident workspace".into());
    }
    Ok(plan.lengths.len())
}

/// The long instance's workspace of the long prefill blocks holds the query-row parts (lengths,
/// output) of a block of `rows` rows, and its kind is the varlen one (no M8192 full dense cache,
/// no single-call M8192 launch rule).
#[cfg(test)]
pub(crate) fn replay_long_block_workspace(rows: usize) -> Result<()> {
    let bytes = WorkspaceBytes::for_kind(32, 9472, LONG_VARLEN_PREFILL_ROWS, true)?;
    if rows * 4 > bytes.lengths || rows * QUERY_ROW_BYTES > bytes.output || rows * FULL_C4_INDEX_ROW_BYTES > bytes.indices {
        return Err("Pro long block exceeds the long workspace's query rows".into());
    }
    Ok(())
}

/// Long prefill blocks: a long block's C128 layers against the long workspace (8192 query rows):
/// the plan without indices routes to the device combine exactly when the host plan would leave
/// the resident workspace, and SGLang's combine (its host arithmetic) gives the host plan's rows,
/// width and lengths when `compare` (it builds the host plan: at 1M 8192 x 8320 entries).
/// Returns (width, whether the device combine takes the layers).
#[cfg(test)]
pub(crate) fn replay_long_block_c128(
    pages: &PagedKv, step: StepId, inputs: &[ProPackedSequence<'_>], compare: bool,
) -> Result<(usize, bool)> {
    use super::c128_device::{combine_reference, first_difference, C128Inputs};
    let resident = WorkspaceBytes::for_kind(32, crate::pro_geometry::SHORT_MAX_CONTEXT, LONG_VARLEN_PREFILL_ROWS, true)?;
    let parts = [resident.kv, resident.indices, resident.swa_ids, resident.extra_ids];
    let ids = make_bf16_gather_ids(pages, step, Compression::C128, inputs)?;
    let takes = device_c128_takes(AttentionGeometry::Long, LONG_VARLEN_PREFILL_ROWS, true, parts, &ids);
    let fits = (ids.extra.len() + ids.swa.len()) * KV_ROW_BYTES <= resident.kv && ids.rows * ids.width * 4 <= resident.indices
        && ids.swa.len() * 4 <= resident.swa_ids && ids.extra.len() * 4 <= resident.extra_ids;
    if takes == fits {
        return Err("Pro long C128 device route differs from the host route".into());
    }
    let spans: Vec<SequenceSpan> = inputs.iter().map(|input| input.span.clone()).collect();
    let combine = C128Inputs::new(&spans, ids.rows())?;
    if (combine.rows, combine.width, combine.compressed_rows, combine.swa_rows, combine.requests)
        != (ids.rows, ids.width, ids.extra.len(), ids.swa.len(), ids.span_count)
    {
        return Err("Pro long C128 combine inputs differ from the plan's shape".into());
    }
    if compare {
        let host = make_bf16_gather(pages, step, Compression::C128, inputs)?;
        let (indices, lengths) = combine_reference(&combine);
        if host.width != ids.width || first_difference(ids.width, (&indices, &lengths), (&host.indices, &host.lengths)).is_some()
            || LongGatherBytes::for_device_indices(&ids) != LongGatherBytes::for_plan(&host)
        {
            return Err("Pro long C128 device combine differs from the host plan".into());
        }
    }
    Ok((ids.width, takes))
}

pub(super) fn make_bf16_gather(
    pages: &PagedKv,
    step: StepId,
    ratio: Compression,
    inputs: &[ProPackedSequence<'_>],
) -> Result<Bf16Gather> {
    let spans = inputs
        .iter()
        .zip(pages.dispatched_rows(step)?)
        .map(|(input, (span, pages))| GatherSpan {
            span,
            pages,
            selected: input.c4_selection,
        })
        .collect::<Vec<_>>();
    let mut plan = gather_plan(ratio, &spans)?;
    plan.key = super::varlen::resident_meta().then(|| gather_key(pages, step, ratio, true, inputs)).flatten();
    Ok(plan)
}

std::thread_local! {
    /// The current step's gather plans on this rank thread, one per compression and kind
    /// (with or without indices), for the step's later layers of the same plan.
    static GATHER_MEMO: std::cell::RefCell<Vec<(super::varlen::ResidentKey, std::rc::Rc<Bf16Gather>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// [`make_bf16_gather`] (`indices`) or [`make_bf16_gather_ids`] built once a step: the plan is a
/// function of its gather key ([`gather_key`]: the page book, the step, the compression, the kind
/// and the spans), so a later layer whose key matches shares the first layer's plan. On the long
/// geometry a C128 plan's index matrix grows with the history (2048 x 7,000 entries near 1M),
/// and each layer rebuilt it on the host. A plan without a key (a span with a host C4
/// selection) is built per layer as before.
pub(super) fn shared_bf16_gather(
    pages: &PagedKv,
    step: StepId,
    ratio: Compression,
    inputs: &[ProPackedSequence<'_>],
    indices: bool,
) -> Result<std::rc::Rc<Bf16Gather>> {
    let Some(key) = gather_key(pages, step, ratio, indices, inputs) else {
        let plan = if indices { make_bf16_gather(pages, step, ratio, inputs) } else { make_bf16_gather_ids(pages, step, ratio, inputs) };
        return plan.map(std::rc::Rc::new);
    };
    if let Some(plan) = GATHER_MEMO.with(|memo| {
        memo.borrow().iter().find(|(held, _)| *held == key).map(|(_, plan)| std::rc::Rc::clone(plan))
    }) {
        return Ok(plan);
    }
    let plan = std::rc::Rc::new(if indices {
        make_bf16_gather(pages, step, ratio, inputs)?
    } else {
        make_bf16_gather_ids(pages, step, ratio, inputs)?
    });
    GATHER_MEMO.with(|memo| {
        let mut memo = memo.borrow_mut();
        // Another step's plans go (the page book and the step are the key's first three words).
        memo.retain(|(held, _)| held.same_prefix(&key, 3));
        memo.push((key, std::rc::Rc::clone(&plan)));
    });
    Ok(plan)
}

/// Item B4: a device-selected layer's gather ids only (no host selection, no indices).
pub(super) fn make_bf16_gather_ids(
    pages: &PagedKv,
    step: StepId,
    ratio: Compression,
    inputs: &[ProPackedSequence<'_>],
) -> Result<Bf16Gather> {
    let spans = inputs
        .iter()
        .zip(pages.dispatched_rows(step)?)
        .map(|(input, (span, pages))| GatherSpan { span, pages, selected: input.c4_selection })
        .collect::<Vec<_>>();
    let mut plan = gather_plan_with(ratio, &spans, false)?;
    plan.key = super::varlen::resident_meta().then(|| gather_key(pages, step, ratio, false, inputs)).flatten();
    Ok(plan)
}

#[cfg(test)]
impl Bf16Gather {
    pub(super) fn verify_tiled_test_windows(
        &self, book: &PagedKv, step: StepId, spans: &[SequenceSpan], ratio: Compression,
    ) {
        let rows = self.lengths.len();
        assert_eq!(rows, 1024);
        assert_eq!(self.swa.len(), rows + SWA_WINDOW - 1);
        assert_eq!(query_launches(rows, None).count(), 8);
        for tile in query_launches(rows, None) {
            for row in tile {
                let span = spans.iter().find(|span| span.tokens.contains(&row)).unwrap();
                let pages = book.span_pages(step, span.request, span.slot).unwrap();
                let position = span.positions.start + row - span.tokens.start;
                let live = (position + 1).checked_div(ratio as usize).unwrap_or(0);
                let actual = &self.indices[row * self.width..row * self.width + self.lengths[row] as usize];
                let swa: Vec<_> = actual[live..].iter().rev()
                    .map(|&id| self.swa[id as usize - self.extra.len()]).collect();
                assert_eq!(swa, pages.swa_window(position).unwrap());
                if let Some(pool) = extra_pool(ratio) {
                    let logical = if ratio == Compression::C4 {
                        (0..live).rev().collect::<Vec<_>>()
                    } else {
                        (0..live).collect()
                    };
                    let expected: Vec<_> = logical.into_iter().map(|row| pages.row_id(pool, row).unwrap()).collect();
                    let extra: Vec<_> = actual[..live].iter().map(|&id| self.extra[id as usize]).collect();
                    assert_eq!(extra, expected);
                }
                assert!(self.indices[row * self.width + actual.len()..(row + 1) * self.width]
                    .iter().all(|&id| id == -1));
            }
        }
    }

    pub(super) fn verify_wide_test_windows(
        &self, pages: SpanPages<'_>, positions: std::ops::Range<usize>, ratio: Compression,
    ) {
        assert_eq!(self.swa.len(), positions.len() + SWA_WINDOW - 1);
        assert_eq!(self.lengths.len(), positions.len());
        for (row, position) in positions.enumerate() {
            let live_extra = (position + 1).checked_div(ratio as usize).unwrap_or(0);
            let active = &self.indices[row * self.width..row * self.width + self.lengths[row] as usize];
            // Sparse prefill uses chronological order; paged decode lists
            // the same physical rows from most recent to least recent.
            let actual = active[live_extra..].iter().rev()
                .map(|&id| self.swa[id as usize - self.extra.len()]).collect::<Vec<_>>();
            assert_eq!(actual, pages.swa_window(position).unwrap());
            assert!(self.indices[row * self.width + active.len()..(row + 1) * self.width]
                .iter().all(|&id| id == -1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::pro_paged_kv::Config as KvConfig;
    use crate::pro_schedule::{Config, ProScheduler, RankCompletion, SequenceCompletion, DP_OWNERS};

    /// R2 E-12: the cached path's per-step ids equal the full build on recycled slots.
    #[test]
    fn full_dense_ids_match_the_full_build() {
        let (owner, epoch, capacity, context) = (0, 23, MAX_PLANNER_SLOTS_PER_OWNER, 9472);
        let rows = FULL_PREFILL_QUERY_ROWS;
        let mut scheduler = ProScheduler::new(
            Config { slots_per_owner: capacity, max_waiting_per_owner: capacity, max_context: context,
                prefill_tokens_per_owner: rows }, epoch,
        ).unwrap();
        let config = KvConfig { owner, epoch, slots: capacity, max_context: context,
            prefill_tokens_per_owner: rows };
        let mut book = PagedKv::new(config).unwrap();
        let mut first: Option<(Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>)> = None;
        for max_output in [1, 1024, 1, 1] {
            scheduler.submit(owner, vec![17; rows], max_output).unwrap();
            let batch = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
            book.prepare(&batch).unwrap();
            book.mark_dispatched(batch.id).unwrap();
            let plan = FullDensePlan::build(&book, batch.id, owner).unwrap();
            let (step, swa, extra) = FullDensePlan::ids(&book, batch.id, owner).unwrap();
            assert_eq!(step, plan.step);
            assert_eq!(swa, plan.c0.swa);
            assert_eq!(extra, plan.c128.extra);
            assert!(FullDensePlan::ids(&book, batch.id, owner + 1).is_err());
            let fixed = (plan.c0.indices.clone(), plan.c0.lengths.clone(), plan.c128.indices.clone(),
                plan.c128.lengths.clone());
            match &first {
                None => first = Some(fixed),
                Some(template) => assert_eq!(template, &fixed),
            }
            let (span, _) = c128_full_prefill::fresh_span(&book, batch.id).unwrap();
            let (request, slot) = (span.request, span.slot);
            let completed = std::array::from_fn(|rank| RankCompletion {
                step: batch.id,
                owner: rank,
                sequences: if owner == rank {
                    vec![SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None, request, slot, positions: 0..rows, sampled_token: Some(8) }]
                } else { vec![] },
            });
            scheduler.mark_dispatched(batch.id).unwrap();
            book.commit_drained(&completed[owner]).unwrap();
            scheduler.complete_step(batch.id, &completed).unwrap();
            if max_output == 1 {
                book.retire(request, slot).unwrap();
            }
        }
    }

    /// R2 E-9 probe (CPU only, `--ignored`): host time of the per-step full-prefill
    /// dense metadata build that CUPTI shows as an 8 ms GPU idle gap after launch.
    #[test]
    #[ignore]
    fn e9_full_dense_plan_build_timing() {
        let (owner, epoch, capacity, context) = (0, 23, MAX_PLANNER_SLOTS_PER_OWNER, 9472);
        let rows = FULL_PREFILL_QUERY_ROWS;
        let mut scheduler = ProScheduler::new(
            Config { slots_per_owner: capacity, max_waiting_per_owner: capacity, max_context: context,
                prefill_tokens_per_owner: rows }, epoch,
        ).unwrap();
        let config = KvConfig { owner, epoch, slots: capacity, max_context: context,
            prefill_tokens_per_owner: rows };
        let mut book = PagedKv::new(config).unwrap();
        scheduler.submit(owner, vec![17; rows], 1024).unwrap();
        let batch = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        book.prepare(&batch).unwrap();
        book.mark_dispatched(batch.id).unwrap();
        let mut times = Vec::new();
        for _ in 0..20 {
            let start = std::time::Instant::now();
            let plan = FullDensePlan::build(&book, batch.id, owner).unwrap();
            times.push(start.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box(&plan);
        }
        times.sort_by(f64::total_cmp);
        let plan = FullDensePlan::build(&book, batch.id, owner).unwrap();
        eprintln!("E9_FULL_DENSE_BUILD_MS median {:.3} min {:.3} max {:.3} | c0 {}x{} c128 {}x{} swa {} extra {}",
            times[10], times[0], times[19], plan.c0.lengths.len(), plan.c0.width,
            plan.c128.lengths.len(), plan.c128.width, plan.c0.swa.len(), plan.c128.extra.len());
    }

    #[test]
    fn full_dense_metadata_preserves_fixed_geometry_after_recycling() {
        let (owner, epoch, capacity, context) = (0, 23, MAX_PLANNER_SLOTS_PER_OWNER, 9472);
        let rows = FULL_PREFILL_QUERY_ROWS;
        let mut scheduler = ProScheduler::new(
            Config { slots_per_owner: capacity, max_waiting_per_owner: capacity, max_context: context,
                prefill_tokens_per_owner: rows }, epoch,
        ).unwrap();
        let config = KvConfig { owner, epoch, slots: capacity, max_context: context,
            prefill_tokens_per_owner: rows };
        let mut book = PagedKv::new(config).unwrap();
        let mut other = PagedKv::new(config).unwrap();
        let mut previous: Option<(DenseStep, _, _, _, _)> = None;
        for max_output in [1, 1024, 1] {
            // The same prompt is intentionally submitted with different live reservations.
            scheduler.submit(owner, vec![17; rows], max_output).unwrap();
            let batch = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
            book.prepare(&batch).unwrap();
            other.prepare(&batch).unwrap();
            assert!(FullDensePlan::build(&book, batch.id, owner).is_err());
            book.mark_dispatched(batch.id).unwrap();
            other.mark_dispatched(batch.id).unwrap();
            assert!(FullDensePlan::build(&book, batch.id, owner + 1).is_err());
            assert!(FullDensePlan::build(&book, StepId { epoch: epoch - 1, ..batch.id }, owner).is_err());
            let plan = FullDensePlan::build(&book, batch.id, owner).unwrap();
            check_dense_step(Some(plan.step), &book, batch.id).unwrap();
            assert!(check_dense_step(Some(plan.step), &other, batch.id).is_err());
            let (span, span_pages) = c128_full_prefill::fresh_span(&book, batch.id).unwrap();
            assert_eq!(plan.step, DenseStep::from_span(&book, batch.id, span));
            assert_ne!(plan.step, DenseStep::from_span(&other, batch.id, span));
            for (ratio, got) in [(Compression::None, &plan.c0), (Compression::C128, &plan.c128)] {
                let legacy = make_bf16_gather(&book, batch.id, ratio,
                    &[ProPackedSequence { span, c4_selection: &[] }]).unwrap();
                assert_eq!((&got.swa, &got.extra), (&legacy.swa, &legacy.extra));
                assert_eq!((&got.indices, &got.lengths), (&legacy.indices, &legacy.lengths));
                for (pos, &length) in got.lengths.iter().enumerate() {
                    let live_extra = if ratio == Compression::C128 { (pos + 1) / 128 } else { 0 };
                    let row = &got.indices[pos * got.width..(pos + 1) * got.width];
                    assert!(row[..live_extra].iter().copied().eq(0..live_extra as i32));
                    let physical = row[live_extra..length as usize].iter().rev()
                        .map(|&index| got.swa[index as usize - got.extra.len()]).collect::<Vec<_>>();
                    assert_eq!(physical, span_pages.swa_window(pos).unwrap());
                    assert!(row[length as usize..].iter().all(|&index| index == -1));
                }
            }
            if let Some((prior, prior_swa, prior_extra, prior_c0, prior_c128)) = &previous {
                assert!(FullDensePlan::build(&book, prior.step, owner).is_err());
                assert!(check_dense_step(Some(*prior), &book, batch.id).is_err());
                assert!(check_dense_step(Some(*prior), &book, prior.step).is_err());
                assert_ne!(prior_swa, &plan.c0.swa);
                assert_eq!(prior_c0, &plan.c0.indices);
                assert_eq!(prior_c128, &plan.c128.indices);
                if max_output == 1024 {
                    assert_eq!(prior_extra, &plan.c128.extra);
                    assert_eq!(plan.step.slot.index, prior.slot.index);
                    assert_eq!(plan.step.slot.generation, prior.slot.generation + 1);
                } else {
                    assert_ne!(prior_extra, &plan.c128.extra);
                    assert_ne!(plan.step.slot.index, prior.slot.index);
                }
            }
            let (request, slot) = (span.request, span.slot);
            let completed = std::array::from_fn(|rank| RankCompletion {
                step: batch.id,
                owner: rank,
                sequences: if owner == rank {
                    vec![SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None, request, slot, positions: 0..rows, sampled_token: Some(8) }]
                } else { vec![] },
            });
            scheduler.mark_dispatched(batch.id).unwrap();
            book.commit_drained(&completed[owner]).unwrap();
            other.commit_drained(&completed[owner]).unwrap();
            scheduler.complete_step(batch.id, &completed).unwrap();
            if max_output == 1 {
                book.retire(request, slot).unwrap();
                other.retire(request, slot).unwrap();
            }
            previous = Some((plan.step, plan.c0.swa, plan.c128.extra, plan.c0.indices, plan.c128.indices));
        }
    }

    #[test]
    fn full_dense_metadata_accepts_only_the_full_rank_in_a_variable_wave() {
        use crate::pro_schedule::Phase;

        let epoch = 41;
        let rows = FULL_PREFILL_QUERY_ROWS;
        let slots = MAX_PLANNER_SLOTS_PER_OWNER;
        let mut scheduler = ProScheduler::new_full_prefill_8192(epoch, slots).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        scheduler.submit(0, vec![17; rows], 3).unwrap();
        scheduler.submit(1, vec![18; 67], 3).unwrap();
        scheduler.submit(2, vec![19; 1321], 3).unwrap();
        let batch = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        scheduler.mark_dispatched(batch.id).unwrap();

        for owner in 0..DP_OWNERS {
            let mut book = PagedKv::new(KvConfig {
                owner, epoch, slots, max_context: 9472, prefill_tokens_per_owner: rows,
            }).unwrap();
            book.prepare(&batch).unwrap();
            book.mark_dispatched(batch.id).unwrap();
            let rank = &batch.ranks[owner];
            let local_rows = rank.tokens.len();
            let dense = FullDensePlan::build(&book, batch.id, owner);
            match owner {
                0 => {
                    assert_eq!(batch.rank_modes[owner], Some(Phase::Prefill));
                    assert_eq!(local_rows, rows);
                    let dense = dense.unwrap();
                    check_dense_step(Some(dense.step), &book, batch.id).unwrap();
                }
                1 | 2 => {
                    assert_eq!(batch.rank_modes[owner], Some(Phase::Prefill));
                    assert!((1..=MAX_PACKED_BF16_PREFILL_ROWS).contains(&local_rows));
                    assert!(dense.is_err());
                    assert_eq!(query_launches(local_rows, None).collect::<Vec<_>>(), [0..local_rows]);
                    let sequences = rank.sequences.iter().map(|span|
                        ProPackedSequence { span, c4_selection: &[] }).collect::<Vec<_>>();
                    for ratio in [Compression::None, Compression::C128] {
                        let gather = make_bf16_gather(&book, batch.id, ratio, &sequences).unwrap();
                        assert_eq!(gather.lengths.len(), local_rows);
                    }
                }
                _ => {
                    assert_eq!(batch.rank_modes[owner], None);
                    assert_eq!(local_rows, 0);
                    assert!(dense.is_err());
                }
            }
        }
    }

    #[test]
    fn one_workspace_covers_any_admitted_layer_without_allocating_per_layer() {
        assert_eq!(workspace_rows(8, 9472, 32, false), (1048, 18944));
        let (swa, extra) = workspace_rows(32, 16384, 32, false);
        assert_eq!(swa + extra, 32 * (16384 / 4 + 128));
        assert_eq!(workspace_rows(32, 16384, 128, false), (32 * 127 + 128, 32 * (16384 / 4)));
    }

    #[test]
    fn m1024_workspace_owns_a_full_result_with_bounded_query_launches() {
        let bytes = WorkspaceBytes::new(32, 9472, 1024).unwrap();
        assert_eq!(bytes.output, 128 << 20);
        assert_eq!(bytes.indices, 4608 << 10);
        assert_eq!(bytes.kv, 80864 << 10);
        assert_eq!(bytes.total(), 222_068_612);
        let full = WorkspaceBytes::new(32, 9472, FULL_PREFILL_QUERY_ROWS).unwrap();
        assert_eq!(full.output, 1 << 30);
        assert_eq!(full.output, ProPackedFullQuery::BYTES);
        assert_eq!(full.indices, 36 << 20);
        assert_eq!(full.lengths, 32 << 10);
        assert_eq!(query_launches(8192, Some(8192)).collect::<Vec<_>>(), [0..8192]);
        assert_eq!(query_launches(128, Some(8192)).collect::<Vec<_>>(), [0..128]);
        assert!(WorkspaceBytes::new(32, 8064, FULL_PREFILL_QUERY_ROWS).is_err());
        assert!(WorkspaceBytes::new(32, 512, 1024).is_err());
        assert_eq!(query_launches(1024, None).collect::<Vec<_>>(), (0..8).map(|tile| tile * 128..(tile + 1) * 128).collect::<Vec<_>>());
        assert_eq!(query_launches(1024, Some(1024)).collect::<Vec<_>>(), [0..1024]);
        assert_eq!(query_launches(257, Some(1024)).collect::<Vec<_>>(), [0..128, 128..256, 256..257]);
        assert_eq!(query_launches(0, Some(1024)).count(), 0);
        // Whole-block launches: one over any block that fits, the tiles otherwise and without them.
        let block = Some(LONG_PREFILL_BLOCK_ROWS);
        for rows in [1, 100, 128, 129, 1000, 1024, 1500, 2048, 2049, 4096, 8192] {
            assert!(block_launches(rows, None, block).eq(std::iter::once(0..rows)));
            assert_eq!(block_launches(rows, None, None).collect::<Vec<_>>(),
                       query_launches(rows, None).collect::<Vec<_>>());
        }
        assert_eq!(block_launches(2048, None, None).count(), 16);
        assert!(block_launches(1024, Some(1024), None).eq(std::iter::once(0..1024)));
        assert_eq!(block_launches(8193, None, block).count(), 65);
        assert_eq!(block_launches(0, None, block).count(), 0);
        // A whole block returns the operator's own output only when it fills its varlen bucket
        // (the packed projection then reads it in place); a short block copies into the
        // resident output, which holds the bucket's rows.
        for rows in [8, 64, 128, 256, 512, 1024, 2048, 4096, 8192] {
            assert!(borrow_block_output(rows));
        }
        for rows in [0, 1, 7, 9, 100, 129, 1000, 1023, 1025, 1500, 2047, 2049, 4097, 8191] {
            assert!(!borrow_block_output(rows));
        }
    }

    /// Long geometry: the on-demand gather workspace covers each compression's plan of the
    /// step (the C4 plan's KV and ids exactly, the widest index matrix), from the spans alone.
    #[test]
    fn long_gather_bytes_cover_every_plan_of_the_step() {
        let (pages, _, step) = super::super::tests::prepared_mixed_chunks();
        let spans = &step.ranks[super::super::tests::OWNER].sequences;
        let selections: Vec<_> = spans.iter().map(super::super::tests::causal_c4_rows).collect();
        let positions: Vec<_> = spans.iter().map(|span| span.positions.clone()).collect();
        let rows = spans.iter().map(|span| span.tokens.len()).sum();
        let bytes = LongGatherBytes::for_step(rows, &positions);
        let mut plans = Vec::new();
        for ratio in [Compression::None, Compression::C4, Compression::C128] {
            let inputs: Vec<_> = spans.iter().zip(&selections).map(|(span, ids)| ProPackedSequence {
                span, c4_selection: if ratio == Compression::C4 { ids } else { &[] },
            }).collect();
            let plan = make_bf16_gather(&pages, step.id, ratio, &inputs).unwrap();
            assert!(bytes.covers(&LongGatherBytes::for_plan(&plan)), "{ratio:?}");
            plans.push(LongGatherBytes::for_plan(&plan));
        }
        assert_eq!(plans.iter().fold(LongGatherBytes::default(), |all, plan| all.max(plan)), bytes);
        assert_eq!(bytes, LongGatherBytes { kv: (268 + 98) * 1024, swa_ids: 268 * 4, extra_ids: 98 * 4, indices: 17 * 1152 * 4 });

        // One 1024-row chunk ending at 1,048,576 - 17 positions: the whole C4 history (262,139
        // rows, about 0.27 GB of KV staging) and the C128 layers' 8,320-wide index matrix.
        let end = crate::pro_geometry::LONG_MAX_CONTEXT - 17;
        let long = LongGatherBytes::for_step(1024, &[end - 1024..end]);
        assert_eq!(long, LongGatherBytes {
            kv: (1151 + 262_139) * 1024, swa_ids: 1151 * 4, extra_ids: 262_139 * 4, indices: 1024 * 8320 * 4,
        });
        assert_eq!(long.total(), 269_608_960 + 4604 + 1_048_556 + 34_078_720);
        // A short step's spans stay within the resident workspace of the short geometry.
        let resident = WorkspaceBytes::new(32, crate::pro_geometry::SHORT_MAX_CONTEXT, 1024).unwrap();
        let short = LongGatherBytes::for_step(1024, &[8448..9472]);
        assert!(short.kv <= resident.kv && short.extra_ids <= resident.extra_ids && short.indices <= resident.indices);
        // Reservations round each part up (1/16 of its power of two, at least 2 MiB) and only grow.
        let rounded = long.rounded();
        assert_eq!(rounded, LongGatherBytes { kv: 288 << 20, swa_ids: 2 << 20, extra_ids: 2 << 20, indices: 36 << 20 });
        assert_eq!(rounded.total(), 328 << 20);
        assert!(rounded.covers(&long) && rounded.max(&short) == rounded);
        assert_eq!(LongGatherBytes::default().rounded(), LongGatherBytes::default());
    }

    #[test]
    fn resident_gather_rebases_the_real_paged_chunk_for_all_three_ratios() {
        let (pages, _, step) = super::super::tests::prepared_mixed_chunks();
        let spans = &step.ranks[super::super::tests::OWNER].sequences;
        let selections: Vec<_> = spans
            .iter()
            .map(super::super::tests::causal_c4_rows)
            .collect();
        for (ratio, width, extra_rows, first) in [
            (Compression::None, 128, 0, 0),
            (Compression::C4, 1152, 98, 62),
            (Compression::C128, 256, 6, 0),
        ] {
            let inputs: Vec<_> = spans
                .iter()
                .zip(&selections)
                .map(|(span, ids)| ProPackedSequence {
                    span,
                    c4_selection: if ratio == Compression::C4 { ids } else { &[] },
                })
                .collect();
            let gather = make_bf16_gather(&pages, step.id, ratio, &inputs).unwrap();
            assert_eq!(gather.swa.len(), 268);
            assert_eq!(gather.extra.len(), extra_rows);
            assert_eq!(gather.width, width);
            assert_eq!(gather.lengths.len(), 17);
            assert_eq!(gather.indices[0], first);
            let positions = [252usize..260, 124..132, 0..1].into_iter().flatten();
            for (row, position) in positions.enumerate() {
                let compressed = (position + 1).checked_div(ratio as usize).unwrap_or(0);
                let swa = (position + 1).min(128);
                assert_eq!(gather.lengths[row] as usize, compressed + swa);
                let table = &gather.indices[row * width..(row + 1) * width];
                assert!(table[..compressed]
                    .iter()
                    .all(|&id| id >= 0 && (id as usize) < extra_rows));
                assert!(table[compressed..compressed + swa].iter().all(|&id| {
                    (extra_rows..extra_rows + gather.swa.len()).contains(&(id as usize))
                }));
                assert!(table[compressed + swa..].iter().all(|&id| id == -1));
            }
            if ratio == Compression::C128 {
                assert_eq!(gather.extra[3..], [0, 0, 0]);
                assert!(gather.indices.iter().all(|id| ![3, 4, 5].contains(id)));
            }
        }
    }

    /// Item B4: a gather plan built without per-layer selections has a repeat key that is
    /// the same for every layer of one compression in a step (so its resident copy goes up
    /// once a step) and differs with the step, the compression or the indices; a plan with a
    /// host C4 selection has none (its indices differ per layer).
    #[test]
    fn gather_keys_repeat_within_a_step_and_compression_only() {
        use super::super::tests::{causal_c4_rows, prepared_mixed_chunks, OWNER};
        let (pages, _, step) = prepared_mixed_chunks();
        let spans = &step.ranks[OWNER].sequences;
        let plain: Vec<_> = spans.iter().map(|span| ProPackedSequence { span, c4_selection: &[] }).collect();
        let key = |step: StepId, ratio, indices| gather_key(&pages, step, ratio, indices, &plain).unwrap();
        // Two layers of one compression in one step: equal keys (and equal bytes).
        assert_eq!(key(step.id, Compression::C128, true), key(step.id, Compression::C128, true));
        let (first, second) = (gather_plan_for(&pages, step.id, Compression::C128, &plain),
                               gather_plan_for(&pages, step.id, Compression::C128, &plain));
        assert_eq!(first.resident_parts(), second.resident_parts());
        // Another compression, the ids-only plan or another step: another key.
        assert_ne!(key(step.id, Compression::C128, true), key(step.id, Compression::None, true));
        assert_ne!(key(step.id, Compression::C4, true), key(step.id, Compression::C4, false));
        let later = StepId { epoch: step.id.epoch, ordinal: step.id.ordinal + 1 };
        assert_ne!(key(step.id, Compression::C128, true), key(later, Compression::C128, true));
        // A span changed (one more row): another key.
        let mut moved = spans.clone();
        moved[2].positions.end += 1;
        moved[2].tokens.end += 1;
        let moved: Vec<_> = moved.iter().map(|span| ProPackedSequence { span, c4_selection: &[] }).collect();
        assert_ne!(Some(key(step.id, Compression::C128, true)), gather_key(&pages, step.id, Compression::C128, true, &moved));
        // A host C4 selection: no key.
        let selections: Vec<_> = spans.iter().map(causal_c4_rows).collect();
        let selected: Vec<_> = spans.iter().zip(&selections)
            .map(|(span, ids)| ProPackedSequence { span, c4_selection: ids }).collect();
        assert_eq!(gather_key(&pages, step.id, Compression::C4, true, &selected), None);
        // The parts are the plan's own bytes in the resident order.
        let parts = first.resident_parts();
        assert_eq!(parts.map(<[u8]>::len), [first.indices.len() * 4, first.lengths.len() * 4, first.swa.len() * 4, first.extra.len() * 4]);
        // Off (the switch is not set in the tests): the builders carry no key.
        assert!(first.key.is_none() && !super::super::varlen::resident_meta());
    }

    /// Long geometry: SGLang's C128 combine (its arithmetic on the host, with the engine's inputs
    /// and stride-0 top-k row) gives the host plan's index matrix and lengths, every integer, on
    /// real long page books: the first long block (2,400 C4 keys, across 9,472), the block ending
    /// at 1,048,576 (the widest rows, 8,320) and a mixed block (a long request beside a short one
    /// and a fresh sampled one with padding rows). The plan without indices has the host plan's
    /// gather ids and sizes, and the device route takes exactly the plans the host path sends
    /// past the resident workspace (never on the short geometry).
    #[test]
    fn device_c128_combine_reproduces_the_host_plan_on_long_steps() {
        use super::super::c128_device::{combine_reference, first_difference, C128Inputs};
        use super::super::tests::{long_test_span as span, prepared_long_step, OWNER};
        let end = crate::pro_geometry::LONG_MAX_CONTEXT;
        let cap = BIG_VARLEN_PREFILL_ROWS;
        let resident = WorkspaceBytes::new(32, crate::pro_geometry::SHORT_MAX_CONTEXT, cap).unwrap();
        let parts = [resident.kv, resident.indices, resident.swa_ids, resident.extra_ids];
        let cases = [
            ("first long block", vec![7552], vec![span(0, 0..2048, 7552..9600)], 256, false),
            ("block ending at 1M", vec![end - 2048], vec![span(0, 0..2048, end - 2048..end)], 8320, true),
            ("mixed block", vec![262_144 - 1500, 300], vec![
                span(0, 0..1500, 262_144 - 1500..262_144),
                span(1, 1500..1600, 300..400),
                SequenceSpan { sample: true, ..span(2, 1600..1608, 0..5) },
            ], 2176, true),
        ];
        for (name, histories, spans, width, takes) in cases {
            let (pages, step) = prepared_long_step(&histories, spans);
            let spans = &step.ranks[OWNER].sequences;
            let inputs: Vec<_> = spans.iter().map(|span| ProPackedSequence { span, c4_selection: &[] }).collect();
            let host = make_bf16_gather(&pages, step.id, Compression::C128, &inputs).unwrap();
            let ids = make_bf16_gather_ids(&pages, step.id, Compression::C128, &inputs).unwrap();
            let rows = spans.last().unwrap().tokens.end;
            assert_eq!((host.width, ids.width, ids.rows, host.rows, host.lengths.len()), (width, width, rows, rows, rows), "{name}");
            assert!(ids.indices.is_empty() && ids.lengths.is_empty(), "{name}");
            assert!(host.swa == ids.swa && host.extra == ids.extra && host.span_count == ids.span_count, "{name}");
            let combine = C128Inputs::new(spans, ids.rows()).unwrap();
            assert_eq!((combine.width, combine.compressed_rows, combine.swa_rows, combine.requests),
                       (width, ids.extra.len(), ids.swa.len(), ids.span_count), "{name}");
            let (indices, lengths) = combine_reference(&combine);
            assert_eq!(first_difference(width, (&indices, &lengths), (&host.indices, &host.lengths)), None, "{name}");
            assert_eq!(LongGatherBytes::for_device_indices(&ids), LongGatherBytes::for_plan(&host), "{name}");
            // The host path's route of the full plan (`attend`), and the device route's.
            let resident_admits = gather_admitted(&host, resident.kv, cap, false) && host.indices.len() * 4 <= resident.indices
                && host.swa.len() * 4 <= resident.swa_ids && host.extra.len() * 4 <= resident.extra_ids;
            assert_eq!(!resident_admits && gather_admitted(&host, usize::MAX, cap, false), takes, "{name}");
            assert_eq!(device_c128_takes(AttentionGeometry::Long, cap, false, parts, &ids), takes, "{name}");
            assert!(!device_c128_takes(AttentionGeometry::Short, cap, false, parts, &ids), "{name}");
        }
    }

    /// Long prefill blocks: on the long workspace of 8192 query rows the C128 device combine
    /// still gives the host plan's index matrix and lengths, every integer: the first long block
    /// (8192 rows from position 2048, across 9,472; its plan fits the resident workspace, so the
    /// host route keeps it), the block ending at 1M (8192 rows of width 8320, about 272 MiB of
    /// indices in the on-demand workspace) and a block of a 1M tail beside a short span. The
    /// device route takes exactly what the host route sends past the resident workspace; an
    /// M8192 workspace of the same rows (not a long block) never takes it.
    #[test]
    fn device_c128_combine_reproduces_the_host_plan_on_long_8192_row_blocks() {
        use super::super::c128_device::{combine_reference, first_difference, C128Inputs};
        use super::super::tests::{long_test_span as span, prepared_long_step, OWNER};
        let end = crate::pro_geometry::LONG_MAX_CONTEXT;
        let cap = LONG_VARLEN_PREFILL_ROWS;
        let resident = WorkspaceBytes::for_kind(32, crate::pro_geometry::SHORT_MAX_CONTEXT, cap, true).unwrap();
        let parts = [resident.kv, resident.indices, resident.swa_ids, resident.extra_ids];
        let cases = [
            ("first long block", vec![2048], vec![span(0, 0..8192, 2048..10_240)], 256, false),
            ("block ending at 1M", vec![end - 8192], vec![span(0, 0..8192, end - 8192..end)], 8320, true),
            ("1M tail beside a short span", vec![end - 6000, 300], vec![
                span(0, 0..6000, end - 6000..end),
                span(1, 6000..6100, 300..400),
            ], 8320, true),
        ];
        for (name, histories, spans, width, takes) in cases {
            let (pages, step) = prepared_long_step(&histories, spans);
            let spans = &step.ranks[OWNER].sequences;
            let inputs: Vec<_> = spans.iter().map(|span| ProPackedSequence { span, c4_selection: &[] }).collect();
            let host = make_bf16_gather(&pages, step.id, Compression::C128, &inputs).unwrap();
            let ids = make_bf16_gather_ids(&pages, step.id, Compression::C128, &inputs).unwrap();
            let rows = spans.last().unwrap().tokens.end;
            assert_eq!((host.width, ids.width, ids.rows, host.lengths.len()), (width, width, rows, rows), "{name}");
            let combine = C128Inputs::new(spans, ids.rows()).unwrap();
            assert_eq!((combine.width, combine.compressed_rows, combine.swa_rows, combine.requests),
                       (width, ids.extra.len(), ids.swa.len(), ids.span_count), "{name}");
            let (indices, lengths) = combine_reference(&combine);
            assert_eq!(first_difference(width, (&indices, &lengths), (&host.indices, &host.lengths)), None, "{name}");
            assert_eq!(LongGatherBytes::for_device_indices(&ids), LongGatherBytes::for_plan(&host), "{name}");
            let resident_admits = gather_admitted(&host, resident.kv, cap, true) && host.indices.len() * 4 <= resident.indices
                && host.swa.len() * 4 <= resident.swa_ids && host.extra.len() * 4 <= resident.extra_ids;
            assert_eq!(!resident_admits && gather_admitted(&host, usize::MAX, cap, true), takes, "{name}");
            assert_eq!(device_c128_takes(AttentionGeometry::Long, cap, true, parts, &ids), takes, "{name}");
            assert!(!device_c128_takes(AttentionGeometry::Long, cap, false, parts, &ids), "{name}: the M8192 workspace");
            assert!(!device_c128_takes(AttentionGeometry::Short, cap, true, parts, &ids), "{name}");
        }
        // At 1M the device writes 8192 x 8320 indices (about 272 MiB) into the on-demand workspace.
        assert_eq!(8192 * 8320 * 4, 272_629_760);
    }

    fn gather_plan_for(pages: &PagedKv, step: StepId, ratio: Compression, inputs: &[ProPackedSequence<'_>]) -> Bf16Gather {
        make_bf16_gather(pages, step, ratio, inputs).unwrap()
    }
}
