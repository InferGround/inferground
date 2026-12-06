//! Paged compressor state (`[scheduler] paged_compressor_state`, `IG_PRO_PAGED_COMPRESSOR_STATE=1`):
//! the eager compressors read and write the decode graph's paged raw state
//! (C4: `B32_C4_RING` rows per SWA page, C128: `B32_C128_RING` rows per slot)
//! through the pinned SGLang c4_v2 / c128_v2 prefill reducers, instead of a
//! per-slot eager state. That layout is then the only state: the graph
//! handoffs (eager to graph reseed, graph to eager restore) have nothing to
//! copy, and no slot allocates eager state.

use super::{ProCompressor, ProCompressorState, C4_OVERLAP_ROWS};
use crate::pro_compress_prefill_plan::{plan_compress_prefill, PlanC, PlanSpan, PlanW, StateRing};
use crate::pro_flashmla_v4::FULL_PAGE_TOKENS;
use crate::pro_paged_kv::{B32_C128_RING, B32_C4_RING};
use crate::real::{DeviceBuf, ProF32Activation, Result};
use std::ffi::{c_int, c_void};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

/// `IG_PRO_PAGED_COMPRESSOR_STATE=1`. Unset: the eager state as before.
pub(in crate::real) fn paged_compressor_state() -> bool {
    crate::pro_host::settings::on("IG_PRO_PAGED_COMPRESSOR_STATE")
}

/// `pro_compress_prefill.h`.
#[repr(C)]
pub(in crate::real) struct DsProCompressPrefill {
    pub(in crate::real) kv_input_f32: *const f32,
    pub(in crate::real) raw_state_f32: *mut f32,
    pub(in crate::real) pooled_f32: *mut f32,
    pub(in crate::real) ape_f32: *const f32,
    pub(in crate::real) plan_c: *const c_void,
    pub(in crate::real) plan_w: *const c_void,
}

/// `ds_pro_compress_prefill(ratio, head, num_q, num_c, num_w, buffers, stream)`.
pub(in crate::real) type CompressPrefillFn =
    unsafe extern "C" fn(u32, u32, u32, u32, u32, *const DsProCompressPrefill, *mut c_void) -> c_int;

/// What the handoffs skipped because the paged state is already the graph's
/// state: `[reseed rows, restore rows, page-tail snapshots]`. The worker logs
/// them; with the switch on every handoff must read zero copied rows.
static SKIPPED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(in crate::real) fn skipped_handoffs() -> [u64; 3] {
    SKIPPED.each_ref().map(|count| count.load(Ordering::Relaxed))
}

pub(super) fn count_skipped(kind: usize, rows: usize) {
    SKIPPED[kind].fetch_add(rows as u64, Ordering::Relaxed);
}

/// The worker's evidence that a graph handoff copied nothing: one stderr
/// line for the first handoffs, then every 256th.
pub(in crate::real) fn log_handoff(event: &str) {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    if paged_compressor_state() && (call < 4 || call % 256 == 0) {
        let [reseed, restore, tails] = skipped_handoffs();
        eprintln!("[paged_compressor_state] {event} #{call}: copies skipped so far: reseed rows {reseed}, \
                   restore rows {restore}, page-tail snapshots {tails}; eager state bytes copied 0");
    }
}

/// One armed append of one compressor: where its paged raw state lives and
/// which SWA page holds each position. Built by the packed layer from the
/// step's page view right before the attention prepare; consumed by the
/// append it was armed for.
pub(in crate::real) struct PagedCompression {
    pub(in crate::real) launch: CompressPrefillFn,
    /// The layer's raw state for this role (`[rows, 2 * state_dim]` F32).
    pub(in crate::real) raw: *mut c_void,
    pub(in crate::real) raw_bytes: usize,
    pub(in crate::real) device: i32,
    pub(in crate::real) slot: usize,
    pub(in crate::real) positions: Range<usize>,
    /// Physical SWA page of logical page `first_page + i`; `None` when it is
    /// not resident in this step's page view.
    pub(in crate::real) first_page: usize,
    pub(in crate::real) swa_pages: Vec<Option<u32>>,
}

impl PagedCompression {
    fn swa_page(&self, position: usize) -> Option<u32> {
        let logical = position / FULL_PAGE_TOKENS;
        logical.checked_sub(self.first_page).and_then(|index| self.swa_pages.get(index).copied().flatten())
    }
}

/// The empty state of a paged compressor: no device buffers.
pub(super) fn empty_state() -> ProCompressorState {
    ProCompressorState {
        kv: DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 0),
        score: DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 0),
        unbiased_score: None,
        ring_blocks: None,
        next: 0,
        healthy: true,
        page_tail: None,
        paged: true,
        armed: None,
    }
}

fn state_ring(ratio: usize) -> Result<StateRing> {
    match ratio {
        4 => Ok(StateRing::SwaPaged { ring: B32_C4_RING }),
        128 => Ok(StateRing::Slot { ring: B32_C128_RING }),
        _ => Err("Pro paged compressor state needs ratio 4 or 128".into()),
    }
}

/// Every location a plan names lies inside the raw state of `raw_rows` rows:
/// write rows, and the `ratio`-row read pages of each compression.
fn plan_in_bounds(compress: &[PlanC], write: &[PlanW], ratio: usize, raw_rows: usize) -> bool {
    let page_ok = |page: i32| usize::try_from(page).is_ok_and(|page| (page + 1) * ratio <= raw_rows);
    write.iter().all(|row| usize::try_from(row.write_loc).is_ok_and(|loc| loc < raw_rows))
        && compress.iter().all(|row| row.buffer_len == 0 || (page_ok(row.read_page_0) && page_ok(row.read_page_1)))
}

impl ProCompressor {
    /// Turn this compressor's state into the paged layout's view: drop the
    /// eager buffers and keep only the cursor. Only between requests (fresh
    /// cursor) or for a compressor that never ran.
    pub(in crate::real) fn enter_paged_state(&mut self) -> Result<()> {
        self.weights.owner.check()?;
        if self.state.paged {
            return Ok(());
        }
        if self.state.next != 0 || !self.state.healthy || !matches!(self.weights.geometry.ratio, 4 | 128) {
            return Err("Pro paged compressor state needs a fresh C4 or C128 compressor".into());
        }
        self.state = empty_state();
        Ok(())
    }

    /// Allocate a slot whose state is the paged layout (nothing on the device).
    pub(in crate::real) fn allocate_paged_slot(&self) -> Result<Self> {
        if !matches!(self.weights.geometry.ratio, 4 | 128) {
            return Err("Pro paged compressor state needs ratio 4 or 128".into());
        }
        Ok(Self { weights: std::rc::Rc::clone(&self.weights), state: empty_state() })
    }

    /// Arm the next append (exactly `binding.positions`).
    pub(in crate::real) fn arm_paged(&mut self, binding: PagedCompression) -> Result<()> {
        self.ready()?;
        let width = self.weights.geometry.state_dim_with_limit(self.weights.state_limit)?;
        if !self.state.paged || binding.positions.start != self.state.next || binding.positions.is_empty()
            || binding.raw.is_null() || binding.device != self.weights.owner.device
            || !binding.raw_bytes.is_multiple_of(2 * width * size_of::<f32>())
        {
            return Err(format!(
                "{}: paged compressor arming differs (paged={}, next={}, positions={:?})",
                self.weights.context, self.state.paged, self.state.next, binding.positions
            ).into());
        }
        // A new arming replaces an unused one (that step ran as a graph).
        self.state.armed = Some(binding);
        Ok(())
    }

    /// The APE the pinned reducers add: C4 in the hotfix lane order.
    fn paged_ape(&self) -> Result<&DeviceBuf> {
        if self.weights.geometry.ratio == C4_OVERLAP_ROWS {
            self.weights.c4_reference_ape.as_ref().ok_or("Pinned C4 compressor APE is absent".into())
        } else {
            Ok(&self.weights.ape)
        }
    }

    /// Reduce the first `rows` projected rows of the append at `start` into
    /// the paged state with one prefill launch. The output is the compact
    /// compressed rows in window order (F32, or rounded to BF16).
    pub(super) fn reduce_paged(
        &mut self, kv: &ProF32Activation, score: &ProF32Activation, start: usize, output_f32: bool, rows: usize,
    ) -> Result<Option<(DeviceBuf, super::ProCompressionStep)>> {
        let geometry = self.weights.geometry;
        let dim = geometry.state_dim_with_limit(self.weights.state_limit)?;
        let row_bytes = dim * size_of::<f32>();
        let step = self.plan_append(start, rows, true)?;
        let binding = self.state.armed.take().ok_or_else(|| {
            format!("{}: paged compressor append at {start} was not armed", self.weights.context)
        })?;
        if binding.positions != (start..step.end) || binding.device != self.weights.owner.device {
            return Err(format!(
                "{}: paged compressor append {start}..{} differs from its arming {:?}",
                self.weights.context, step.end, binding.positions
            ).into());
        }
        let lookup = |position: usize| binding.swa_page(position);
        let span = PlanSpan { ragged_start: 0, positions: start..step.end, slot: binding.slot, swa_page: &lookup };
        let plan = plan_compress_prefill(geometry.ratio, state_ring(geometry.ratio)?, &[span])
            .map_err(|error| format!("{}: {error}", self.weights.context))?;
        let raw_rows = binding.raw_bytes / (2 * row_bytes);
        if plan.compress.len() != step.output_rows
            || !plan_in_bounds(&plan.compress, &plan.write, geometry.ratio, raw_rows)
        {
            return Err(format!("{}: paged compressor plan differs from its step or raw state", self.weights.context).into());
        }

        // The reducers' ragged input: per row `kv | score` (the same packing
        // the eager tiles used).
        let joined_bytes = rows * 2 * row_bytes;
        let pooled_bytes = step.output_rows.max(1) * geometry.dim * size_of::<f32>();
        let plan_c_bytes = ig_kernels::as_bytes(&plan.compress);
        let plan_w_bytes = ig_kernels::as_bytes(&plan.write);
        self.weights.owner.budget((joined_bytes + pooled_bytes + plan_c_bytes.len() + plan_w_bytes.len() + 32) as u64)?;
        let mut joined = DeviceBuf::alloc(joined_bytes)?;
        let kv_rows = DeviceBuf::from_dev_ptr(kv.buffer().ptr().cast_mut(), rows * row_bytes);
        let score_rows = DeviceBuf::from_dev_ptr(score.buffer().ptr().cast_mut(), rows * row_bytes);
        super::put_columns(&mut joined, &kv_rows, rows, dim, 0)?;
        super::put_columns(&mut joined, &score_rows, rows, dim, dim)?;
        let plan_c = (!plan.compress.is_empty()).then(|| super::upload(&self.weights.owner, plan_c_bytes)).transpose()?;
        let plan_w = (!plan.write.is_empty()).then(|| super::upload(&self.weights.owner, plan_w_bytes)).transpose()?;
        let pooled = DeviceBuf::alloc(pooled_bytes)?;
        let buffers = DsProCompressPrefill {
            kv_input_f32: joined.ptr().cast(),
            raw_state_f32: binding.raw.cast(),
            pooled_f32: pooled.ptr().cast_mut().cast(),
            ape_f32: self.paged_ape()?.ptr().cast(),
            plan_c: plan_c.as_ref().map_or(std::ptr::null(), DeviceBuf::ptr),
            plan_w: plan_w.as_ref().map_or(std::ptr::null(), DeviceBuf::ptr),
        };
        self.state.healthy = false;
        // SAFETY: every pointer is a live device allocation of this owner
        // (the raw state is the layer's, bounds-checked against the plan);
        // the plans and the joined input outlive the drain below.
        let status = unsafe {
            (binding.launch)(
                geometry.ratio as u32, geometry.dim as u32, rows as u32,
                plan.compress.len() as u32, plan.write.len() as u32, &buffers,
                crate::real::pro_megamoe_abi::pt_stream(),
            )
        };
        let drained = ig_kernels::sync_per_thread();
        if status != 0 {
            return Err(format!("{}: pinned compressor prefill launch failed ({status})", self.weights.context).into());
        }
        drained?;
        let output = if output_f32 || step.output_rows == 0 {
            pooled
        } else {
            ProF32Activation {
                data: pooled, rows: step.output_rows, cols: geometry.dim, owner: self.weights.owner.child(),
            }.round_bf16()?.data
        };
        self.state.next = step.end;
        self.state.healthy = true;
        Ok((step.output_rows != 0).then_some((output, step)))
    }
}

/// One span of a batched paged append (varlen prefill): its slot's compressor,
/// its first row in the packed projection, its first position and real rows.
pub(in crate::real) struct PagedSpanAppend<'c> {
    pub(in crate::real) compressor: &'c mut ProCompressor,
    pub(in crate::real) offset: usize,
    pub(in crate::real) start: usize,
    pub(in crate::real) real: usize,
}

/// The compact compressed rows of a batched append, in span then window order,
/// and each span's rows of it (with its compression step), `None` for a span
/// that completed no window.
pub(in crate::real) struct PagedBatchOutput {
    pub(in crate::real) pooled: DeviceBuf,
    pub(in crate::real) spans: Vec<Option<(Range<usize>, super::ProCompressionStep)>>,
}

/// Each span's pooled rows: consecutive ranges in span order.
fn pooled_ranges(windows: &[usize]) -> Vec<Range<usize>> {
    let mut next = 0;
    windows.iter().map(|&count| {
        let range = next..next + count;
        next += count;
        range
    }).collect()
}

/// The ragged extent a batched append needs: every span's real rows inside
/// the `rows` projected rows, in order and without overlap.
fn spans_fit(spans: &[(usize, usize)], rows: usize) -> bool {
    let mut next = 0;
    spans.iter().all(|&(offset, real)| {
        let fits = offset >= next && real > 0 && offset + real <= rows;
        next = offset + real;
        fits
    })
}

impl ProCompressor {
    /// Varlen prefill: this role's projection of the packed rows, once for all
    /// spans (the same GEMMs a packed append runs over one span's rows).
    pub(in crate::real) fn project_packed(
        &self, input: &crate::real::ProBf16Activation,
    ) -> Result<(ProF32Activation, ProF32Activation)> {
        self.project_with_path(input, true)
    }

    /// The first position of each window a step completed.
    pub(in crate::real) fn step_window_starts(&self, step: &super::ProCompressionStep) -> Vec<u32> {
        self.window_starts(step)
    }

    /// The compressed rows' norm (as `normalize` applies it).
    pub(in crate::real) fn compressed_norm(&self) -> &std::rc::Rc<crate::real::ProRmsNorm> {
        &self.weights.norm
    }

    /// Width of the compact compressed rows (the head dim).
    pub(in crate::real) fn compressed_cols(&self) -> usize {
        self.weights.geometry.dim
    }

    pub(in crate::real) fn compression_ratio(&self) -> usize {
        self.weights.geometry.ratio
    }

    /// Varlen prefill: reduce every span's real rows of one packed projection
    /// (`kv`, `score`: the layer's role projected once over the packed rows)
    /// into the paged state with one prefill launch. One plan covers all spans
    /// (each span's ragged rows start at its packed offset); each compressor's
    /// cursor then advances over its span. All spans share this layer's role
    /// (one weight set, one raw state).
    pub(in crate::real) fn reduce_paged_spans(
        appends: &mut [PagedSpanAppend<'_>], kv: &ProF32Activation, score: &ProF32Activation, output_f32: bool,
    ) -> Result<PagedBatchOutput> {
        let first = appends.first().ok_or("Pro batched paged append has no spans")?;
        let weights = std::rc::Rc::clone(&first.compressor.weights);
        let geometry = weights.geometry;
        let dim = geometry.state_dim_with_limit(weights.state_limit)?;
        let row_bytes = dim * size_of::<f32>();
        let rows = kv.rows;
        kv.owner.check()?;
        score.owner.check()?;
        if kv.cols != dim || score.cols != dim || score.rows != rows
            || kv.buffer().bytes() < rows * row_bytes || score.buffer().bytes() < rows * row_bytes
            || kv.buffer().device() != weights.owner.device || score.buffer().device() != weights.owner.device
            || !spans_fit(&appends.iter().map(|append| (append.offset, append.real)).collect::<Vec<_>>(), rows)
        {
            return Err(format!("{}: batched paged append input differs from its spans", weights.context).into());
        }
        let mut steps = Vec::with_capacity(appends.len());
        let mut bindings = Vec::with_capacity(appends.len());
        for append in appends.iter_mut() {
            let compressor = &mut *append.compressor;
            compressor.ready()?;
            if !std::rc::Rc::ptr_eq(&compressor.weights, &weights) || !compressor.state.paged {
                return Err(format!("{}: batched paged append mixes compressors", weights.context).into());
            }
            let step = compressor.plan_append(append.start, append.real, true)?;
            let binding = compressor.state.armed.take().ok_or_else(|| {
                format!("{}: paged compressor append at {} was not armed", weights.context, append.start)
            })?;
            if binding.positions != (append.start..step.end) || binding.device != weights.owner.device {
                return Err(format!(
                    "{}: paged compressor append {}..{} differs from its arming {:?}",
                    weights.context, append.start, step.end, binding.positions
                ).into());
            }
            if let Some(head) = bindings.first() {
                let head: &PagedCompression = head;
                if head.raw != binding.raw || head.raw_bytes != binding.raw_bytes
                    || head.launch as usize != binding.launch as usize
                {
                    return Err(format!("{}: batched paged append spans differ in raw state", weights.context).into());
                }
            }
            steps.push(step);
            bindings.push(binding);
        }
        let lookups = bindings.iter().map(|binding| move |position: usize| binding.swa_page(position)).collect::<Vec<_>>();
        let spans = appends.iter().zip(&bindings).zip(&lookups).map(|((append, binding), lookup)| PlanSpan {
            ragged_start: append.offset,
            positions: binding.positions.clone(),
            slot: binding.slot,
            swa_page: lookup as &dyn Fn(usize) -> Option<u32>,
        }).collect::<Vec<_>>();
        let plan = plan_compress_prefill(geometry.ratio, state_ring(geometry.ratio)?, &spans)
            .map_err(|error| format!("{}: {error}", weights.context))?;
        let windows = steps.iter().map(|step| step.output_rows).collect::<Vec<_>>();
        let total_windows = windows.iter().sum::<usize>();
        let head = &bindings[0];
        let raw_rows = head.raw_bytes / (2 * row_bytes);
        if plan.compress.len() != total_windows || !plan_in_bounds(&plan.compress, &plan.write, geometry.ratio, raw_rows) {
            return Err(format!("{}: batched paged plan differs from its steps or raw state", weights.context).into());
        }

        let joined_bytes = rows * 2 * row_bytes;
        let pooled_bytes = total_windows.max(1) * geometry.dim * size_of::<f32>();
        let plan_c_bytes = ig_kernels::as_bytes(&plan.compress);
        let plan_w_bytes = ig_kernels::as_bytes(&plan.write);
        weights.owner.budget((joined_bytes + pooled_bytes + plan_c_bytes.len() + plan_w_bytes.len() + 32) as u64)?;
        let mut joined = DeviceBuf::alloc(joined_bytes)?;
        let kv_rows = DeviceBuf::from_dev_ptr(kv.buffer().ptr().cast_mut(), rows * row_bytes);
        let score_rows = DeviceBuf::from_dev_ptr(score.buffer().ptr().cast_mut(), rows * row_bytes);
        // [kv | score] per row, as `put_columns` lays them out. H2a: both projections and
        // the joined rows are blocks of the stream-ordered pool, read on this stream only,
        // so a queued varlen layer needs no drain after the copies.
        let shape = ig_kernels::pro_copy_ops::ProF32RowCopy {
            rows, width: dim, src_pitch: dim, dst_pitch: 2 * dim, src_column: 0,
        };
        let copied = ig_kernels::pro_copy_ops::copy_row_words_async(&mut joined, 0, &kv_rows, shape)
            .and_then(|()| ig_kernels::pro_copy_ops::copy_row_words_async(&mut joined, dim, &score_rows, shape));
        let drained = crate::real::pro_packed_attention::varlen::layer_drain(copied.is_err());
        copied?;
        drained?;
        let plan_c = (!plan.compress.is_empty()).then(|| super::upload(&weights.owner, plan_c_bytes)).transpose()?;
        let plan_w = (!plan.write.is_empty()).then(|| super::upload(&weights.owner, plan_w_bytes)).transpose()?;
        let pooled = DeviceBuf::alloc(pooled_bytes)?;
        let ape = appends[0].compressor.paged_ape()?.ptr();
        let buffers = DsProCompressPrefill {
            kv_input_f32: joined.ptr().cast(),
            raw_state_f32: head.raw.cast(),
            pooled_f32: pooled.ptr().cast_mut().cast(),
            ape_f32: ape.cast(),
            plan_c: plan_c.as_ref().map_or(std::ptr::null(), DeviceBuf::ptr),
            plan_w: plan_w.as_ref().map_or(std::ptr::null(), DeviceBuf::ptr),
        };
        for append in appends.iter_mut() {
            append.compressor.state.healthy = false;
        }
        // SAFETY: every pointer is a live device allocation of this owner (the
        // raw state is the layer's, bounds-checked against the plan); the plans
        // and the joined input outlive the drain below (H2a: in a queued varlen layer,
        // until their reuse from the stream-ordered pool, behind this launch).
        let status = unsafe {
            (head.launch)(
                geometry.ratio as u32, geometry.dim as u32, rows as u32,
                plan.compress.len() as u32, plan.write.len() as u32, &buffers,
                crate::real::pro_megamoe_abi::pt_stream(),
            )
        };
        // The launcher reads `buffers` on the host and passes the kernels their arguments by
        // value; the raw state's later readers are on this stream.
        let drained = crate::real::pro_packed_attention::varlen::layer_drain(status != 0);
        if status != 0 {
            return Err(format!("{}: pinned compressor prefill launch failed ({status})", weights.context).into());
        }
        drained?;
        let pooled = if output_f32 || total_windows == 0 {
            pooled
        } else {
            ProF32Activation { data: pooled, rows: total_windows, cols: geometry.dim, owner: weights.owner.child() }
                .round_bf16()?.data
        };
        for (append, step) in appends.iter_mut().zip(&steps) {
            append.compressor.state.next = step.end;
            append.compressor.state.healthy = true;
        }
        let spans = pooled_ranges(&windows).into_iter().zip(steps)
            .map(|(range, step)| (!range.is_empty()).then_some((range, step)))
            .collect();
        Ok(PagedBatchOutput { pooled, spans })
    }
}

/// CPU plan replay of a varlen prefill step: the rank's spans form a varlen
/// block the dense operators admit, and for each ratio the one batched
/// compressor plan over the step's real SWA pages has exactly the rows of the
/// spans' own plans (batching changes the launch count only). Returns the
/// batched (compress, write) rows of the C4 and C128 plans.
#[cfg(test)]
pub(in crate::real) fn replay_varlen_compression(
    book: &crate::pro_paged_kv::PagedKv, step: crate::pro_schedule::StepId,
    spans: &[crate::pro_schedule::SequenceSpan],
) -> std::result::Result<[(usize, usize); 2], String> {
    use crate::pro_paged_kv::CachePool;
    let block = crate::real::pro_packed_attention::varlen::VarlenLayout::new(spans).map_err(|refusal| refusal.to_string())?;
    // Varlen 2048 runs 2048-row blocks, the long prefill blocks up to 8192 (the 1024-row
    // operators in pieces).
    if block.rows() > crate::real::pro_packed_attention::varlen::LONG_VARLEN_ROWS {
        return Err(format!("varlen block of {} rows", block.rows()));
    }
    let mut lookups = Vec::with_capacity(spans.len());
    for (span, rows) in spans.iter().zip(block.spans()) {
        let mapped = book.span_pages(step, span.request, span.slot).map_err(|error| format!("{error:?}"))?;
        let first = rows.start.saturating_sub(8);
        let first_page = first / FULL_PAGE_TOKENS;
        let last_page = (rows.start + rows.real - 1) / FULL_PAGE_TOKENS;
        let pages: Vec<Option<u32>> = (first_page..=last_page).map(|page| {
            mapped.row_id(CachePool::Swa, (page * FULL_PAGE_TOKENS).max(first)).ok()
                .and_then(|row| u32::try_from(row as usize / FULL_PAGE_TOKENS).ok())
        }).collect();
        lookups.push((first_page, pages, mapped.slot_index()));
    }
    let mut counts = [(0, 0); 2];
    for (index, ratio) in [4usize, 128].into_iter().enumerate() {
        let finders = lookups.iter().map(|(first_page, pages, _)| {
            move |position: usize| (position / FULL_PAGE_TOKENS).checked_sub(*first_page)
                .and_then(|page| pages.get(page).copied().flatten())
        }).collect::<Vec<_>>();
        let plan_spans = block.spans().iter().zip(&lookups).zip(&finders).map(|((rows, (_, _, slot)), find)| PlanSpan {
            ragged_start: rows.offset, positions: rows.positions(), slot: *slot,
            swa_page: find as &dyn Fn(usize) -> Option<u32>,
        }).collect::<Vec<_>>();
        let ring = state_ring(ratio).map_err(|error| error.to_string())?;
        let batched = plan_compress_prefill(ratio, ring, &plan_spans).map_err(|error| format!("C{ratio}: {error}"))?;
        let (mut compress, mut write) = (0, 0);
        for span in &plan_spans {
            let alone = PlanSpan { ragged_start: 0, positions: span.positions.clone(), slot: span.slot, swa_page: span.swa_page };
            let part = plan_compress_prefill(ratio, ring, std::slice::from_ref(&alone)).map_err(|error| format!("C{ratio}: {error}"))?;
            compress += part.compress.len();
            write += part.write.len();
        }
        if (batched.compress.len(), batched.write.len()) != (compress, write) {
            return Err(format!("C{ratio}: batched plan rows {}/{} differ from the spans' {compress}/{write}",
                               batched.compress.len(), batched.write.len()));
        }
        // The batched compressed rows' norm / key RoPE run at <= 128 rows or in
        // 256-row chunks; the rotary gather takes the same counts.
        let chunks_ok = |total: usize| {
            let mut left = total;
            while left > 0 {
                let rows = if left <= 128 { left } else { 256 };
                if !crate::real::pro_rotary_cache::compressed_rows_admitted(ratio, rows) {
                    return false;
                }
                left -= left.min(256);
            }
            true
        };
        if !chunks_ok(compress) {
            return Err(format!("C{ratio}: {compress} batched windows"));
        }
        counts[index] = (compress, write);
    }
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_spans_fit_in_order_and_split_the_pooled_rows() {
        assert!(spans_fit(&[(0, 300), (300, 1000), (1324, 1)], 2048));
        // Planner padding between spans is skipped, not reduced.
        assert!(spans_fit(&[(0, 200), (256, 64)], 512));
        assert!(!spans_fit(&[(0, 300), (299, 1)], 2048));
        assert!(!spans_fit(&[(0, 0)], 8));
        assert!(!spans_fit(&[(0, 8), (8, 1)], 8));
        assert_eq!(pooled_ranges(&[75, 0, 256, 1]), vec![0..75, 75..75, 75..331, 331..332]);
    }

    /// The batched plan of a varlen step (each span's ragged rows at its packed
    /// offset, planner padding between spans) is the spans' own plans laid end
    /// to end: the same compress and write rows per span, ragged ids shifted by
    /// the span's offset, and the stage-0 marker of a window the input holds
    /// naming the span. Batching changes the launch count only.
    #[test]
    fn batched_plan_is_the_per_span_plans_shifted_to_their_offsets() {
        let map = |base: u32| move |position: usize| Some(base + 3 * (position / FULL_PAGE_TOKENS) as u32);
        let maps = [map(5), map(40), map(90), map(200)];
        // (packed offset, first position, real rows, slot): mid-window and
        // mid-page starts, a span across pages, a padded span (gap after it),
        // a one-row tail.
        let layouts: [&[(usize, usize, usize, usize)]; 3] = [
            &[(0, 0, 300, 1), (300, 1024, 1024, 4), (1324, 4000, 1, 7)],
            &[(0, 37, 200, 2), (256, 255, 64, 3), (320, 1, 7, 9), (328, 8190, 130, 11)],
            &[(0, 0, 1, 0)],
        ];
        for spans in layouts {
            for (ratio, ring) in [(4, StateRing::SwaPaged { ring: B32_C4_RING }), (128, StateRing::Slot { ring: B32_C128_RING })] {
                let plan_spans = spans.iter().zip(&maps).map(|(&(offset, start, real, slot), lookup)| PlanSpan {
                    ragged_start: offset, positions: start..start + real, slot, swa_page: lookup as &dyn Fn(usize) -> Option<u32>,
                }).collect::<Vec<_>>();
                let batched = plan_compress_prefill(ratio, ring, &plan_spans).unwrap();
                let mut expected_c = Vec::new();
                let mut expected_w = Vec::new();
                for (index, span) in plan_spans.iter().enumerate() {
                    let alone = PlanSpan { ragged_start: 0, positions: span.positions.clone(), slot: span.slot, swa_page: span.swa_page };
                    let part = plan_compress_prefill(ratio, ring, std::slice::from_ref(&alone)).unwrap();
                    let windows = span.positions.clone().filter(|p| (p + 1) % ratio == 0).count();
                    assert_eq!(part.compress.len(), windows);
                    expected_c.extend(part.compress.into_iter().map(|mut row| {
                        row.ragged_id += span.ragged_start as u16;
                        if row.buffer_len == 0 {
                            row.read_page_1 = index as i32;
                        }
                        row
                    }));
                    expected_w.extend(part.write.into_iter().map(|mut row| {
                        row.ragged_id += span.ragged_start as u32;
                        row
                    }));
                }
                assert_eq!(batched.compress, expected_c, "ratio {ratio}: {spans:?}");
                assert_eq!(batched.write, expected_w, "ratio {ratio}: {spans:?}");
                let raw_rows = 1 << 20;
                assert!(plan_in_bounds(&batched.compress, &batched.write, ratio, raw_rows));
                // Every ragged row a plan names is a real row of its span.
                for row in &batched.write {
                    let id = row.ragged_id as usize;
                    assert!(spans.iter().any(|&(offset, _, real, _)| (offset..offset + real).contains(&id)));
                }
            }
        }
    }

    #[test]
    fn plan_bounds_cover_writes_and_both_read_pages() {
        let compress = |page_0, page_1, buffer_len| PlanC { seq_len: 8, ragged_id: 0, buffer_len, read_page_0: page_0, read_page_1: page_1 };
        let write = |loc| PlanW { ragged_id: 0, write_loc: loc };
        assert!(plan_in_bounds(&[compress(0, 3, 4)], &[write(15)], 4, 16));
        assert!(!plan_in_bounds(&[compress(0, 4, 4)], &[], 4, 16));
        assert!(!plan_in_bounds(&[], &[write(16)], 4, 16));
        assert!(!plan_in_bounds(&[], &[write(-1)], 4, 16));
        // A compression whose window the input holds reads no page.
        assert!(plan_in_bounds(&[compress(-1, 0, 0)], &[], 4, 16));
        assert!(plan_in_bounds(&[compress(1, 1, 64)], &[write(255)], 128, 256));
        assert!(!plan_in_bounds(&[compress(2, 1, 64)], &[], 128, 256));
    }

    #[test]
    fn swa_page_lookup_starts_at_the_first_page() {
        extern "C" fn never(_: u32, _: u32, _: u32, _: u32, _: u32, _: *const DsProCompressPrefill, _: *mut c_void) -> c_int {
            unreachable!()
        }
        let binding = PagedCompression {
            launch: never, raw: std::ptr::null_mut(), raw_bytes: 0, device: 0, slot: 3,
            positions: 2 * FULL_PAGE_TOKENS - 2..2 * FULL_PAGE_TOKENS + 5,
            first_page: 1, swa_pages: vec![Some(7), None],
        };
        assert_eq!(binding.swa_page(FULL_PAGE_TOKENS - 1), None);
        assert_eq!(binding.swa_page(2 * FULL_PAGE_TOKENS - 1), Some(7));
        assert_eq!(binding.swa_page(2 * FULL_PAGE_TOKENS), None);
        assert_eq!(binding.swa_page(3 * FULL_PAGE_TOKENS), None);
    }
}
