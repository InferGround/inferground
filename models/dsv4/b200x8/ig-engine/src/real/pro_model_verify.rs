//! R2 D-2: eager MTP verify (EAGLE 1-1-2) over one-row-per-slot passes.
//!
//! A verify span `[bonus, draft ..]` (positions p, p+1, ..) runs its attention
//! as one pass per row over the existing one-row-per-slot kernels: first every
//! span's bonus row at p, then every verify span's draft row at p+1, which
//! reads the KV the first pass wrote, and so on (R3 9.38: up to
//! `MTP_VERIFY_LANES` rows). MegaMoE then runs once over all rows in token
//! order. The same row layer serves the NextN draft-extend.
use super::packed_slots::{packed_attend, AttendedRows};
use super::*;
use crate::pro_paged_kv::PagedKv;
use crate::pro_schedule::{Phase, RankBatch, SequenceSpan, StepId};
use crate::{ProPackedAttentionLayer, ProPackedAttentionRank};
use std::ops::Range;

/// Rows of a verify span, one attention pass each.
pub(super) const LANES: usize = crate::pro_schedule::MTP_VERIFY_LANES;
const HC_COLS: usize = 28672;
const HC_ROW_BYTES: usize = HC_COLS * 2;

/// One local batch at row granularity.
pub(super) struct VerifyRows {
    /// Attention passes: [bonus rows of every span, first draft rows of the
    /// verify spans, ..], each a one-row span per slot with pass-local token rows.
    pub(super) passes: [Vec<SequenceSpan>; LANES],
    /// The token row of each pass entry.
    pub(super) order: [Vec<usize>; LANES],
    /// Row byte ranges of the packed FFN input in token order.
    pub(super) layout: (usize, Vec<Range<usize>>),
    /// Paged KV has row views for this step (some span has a draft row).
    pub(super) verify: bool,
    /// For each span: its first token row and width.
    pub(super) spans: Vec<(usize, usize)>,
}

impl VerifyRows {
    pub(super) fn new(batch: &RankBatch, phase: Option<Phase>) -> Result<Self> {
        let mut passes: [Vec<SequenceSpan>; LANES] = std::array::from_fn(|_| Vec::new());
        let mut order: [Vec<usize>; LANES] = std::array::from_fn(|_| Vec::new());
        let mut spans = Vec::with_capacity(batch.sequences.len());
        for span in &batch.sequences {
            let width = span.tokens.len();
            if phase != Some(Phase::Decode) || !(1..=LANES).contains(&width) || span.positions.len() != width {
                return Err("Pro MTP rows require decode spans of one row per verify lane at most".into());
            }
            spans.push((span.tokens.start, width));
            for row in 0..width {
                let pass = &mut passes[row];
                let index = pass.len();
                let start = span.positions.start + row;
                pass.push(SequenceSpan { tokens: index..index + 1, positions: start..start + 1, ..span.clone() });
                order[row].push(span.tokens.start + row);
            }
        }
        let rows = batch.tokens.len();
        let layout = (rows * HC_ROW_BYTES, (0..rows).map(|row| row * HC_ROW_BYTES..(row + 1) * HC_ROW_BYTES).collect());
        let verify = !passes[1].is_empty();
        Ok(Self { passes, order, layout, verify, spans })
    }

    pub(super) fn rows(&self) -> usize {
        self.layout.1.len()
    }
}

/// Split each span's activation into one-row activations in token order.
pub(super) fn split_rows(owner: &ProOperatorOwner, spans: Vec<ProBf16Activation>) -> Result<Vec<ProBf16Activation>> {
    let mut rows = Vec::new();
    for span in spans {
        if span.rows == 1 {
            rows.push(span);
            continue;
        }
        for row in 0..span.rows {
            let mut data = allocate(owner, HC_ROW_BYTES)?;
            ig_kernels::copy_d2d_async(&mut data, 0, span.buffer(), row * HC_ROW_BYTES, HC_ROW_BYTES)?;
            rows.push(ProBf16Activation { data, rows: 1, cols: HC_COLS, owner: owner.child() });
        }
    }
    ig_kernels::sync_per_thread()?;
    Ok(rows)
}

struct SubpassGuard<'a>(&'a PagedKv, StepId);

impl Drop for SubpassGuard<'_> {
    fn drop(&mut self) {
        let _ = self.0.select_verify_subpass(self.1, None);
    }
}

/// One layer over `residual` (one row each, token order): the attention
/// passes, then MegaMoE over every row. An owner without rows still joins
/// the MegaMoE collective.
#[allow(clippy::too_many_arguments)]
pub(super) fn rows_layer(
    block: &mut Block,
    layer: &mut ProPackedAttentionLayer,
    layer_id: usize,
    runtime: &ProPackedAttentionRank,
    context: &ProDeepGemmContext,
    owner: &ProOperatorOwner,
    pages: &PagedKv,
    id: StepId,
    experts: &mut ProMegaMoeRuntime,
    rows: &VerifyRows,
    tokens: &[i32],
    residual: &mut Vec<ProBf16Activation>,
) -> Result<()> {
    if residual.is_empty() {
        let weights = block.packed_experts.as_ref().ok_or("Pro MegaMoE layer absent")?;
        return block.ffn.run_packed_idle(|input, output| unsafe { experts.enqueue_packed(weights, input, output) });
    }
    if residual.len() != rows.rows() || tokens.len() != rows.rows() {
        return Err("Pro MTP rows differ from their residual or tokens".into());
    }
    let mut taken: Vec<Option<ProBf16Activation>> = residual.drain(..).map(Some).collect();
    let mut attended: Vec<Option<ProBf16Activation>> = (0..taken.len()).map(|_| None).collect();
    for pass in 0..LANES {
        if rows.passes[pass].is_empty() {
            continue;
        }
        let inputs = rows.order[pass].iter()
            .map(|&row| taken[row].take().ok_or("Pro MTP row reused in one pass".into()))
            .collect::<Result<Vec<_>>>()?;
        let guard = rows.verify.then(|| SubpassGuard(pages, id));
        if rows.verify {
            pages.select_verify_subpass(id, Some(pass))?;
        }
        let output = packed_attend(
            block, layer, runtime, context, owner, pages, id, layer_id, &rows.passes[pass], &inputs,
            None, &mut None, &mut None, None, &mut Vec::new(), None, &mut Vec::new(), None, None, None,
        );
        drop(guard);
        let AttendedRows::Sequences(output) = output? else {
            return Err("Pro MTP attention pass returned a compact batch".into());
        };
        for ((&row, input), value) in rows.order[pass].iter().zip(inputs).zip(output) {
            taken[row] = Some(input);
            attended[row] = Some(value);
        }
    }
    *residual = taken.into_iter().map(|row| row.ok_or("Pro MTP residual row lost".into())).collect::<Result<_>>()?;
    let attended = attended.into_iter().map(|row| row.ok_or("Pro MTP attention row absent".into()))
        .collect::<Result<Vec<_>>>()?;
    let (packed_bytes, ranges) = &rows.layout;
    let mut staging = ProBf16Activation {
        data: allocate(owner, *packed_bytes)?, rows: rows.rows(), cols: HC_COLS, owner: owner.child(),
    };
    let copied = attended.iter().zip(ranges).try_for_each(|(input, range)| {
        ig_kernels::copy_d2d_async(&mut staging.data, range.start, input.buffer(), 0, range.len())
    });
    let drained = ig_kernels::sync_per_thread();
    copied?;
    drained?;
    let weights = block.packed_experts.as_ref().ok_or("Pro MegaMoE layer absent")?;
    let prepared = block.ffn.prepare_packed(&staging, tokens)?;
    let output = block.ffn.run_packed(context, &prepared, experts.output_kind(), |input, output| {
        // The packed boundary drains this stream before returning.
        unsafe { experts.enqueue_packed(weights, input, output) }
    })?;
    let copied = residual.iter_mut().zip(ranges).try_for_each(|(dest, range)| {
        ig_kernels::copy_d2d_async(&mut dest.data, 0, output.residual.buffer(), range.start, range.len())
    });
    let drained = ig_kernels::sync_per_thread();
    copied?;
    drained?;
    Ok(())
}
