//! Compressor prefill plans for the paged state layout the decode graph uses.
//!
//! The pinned SGLang C4 / C128 reducers (`deepseek_v4/c4_v2.cuh`,
//! `c128_v2.cuh`) read and write one F32 `kv | score` state buffer. Decode
//! addresses it through `DecodePlan` rows; prefill through two plan arrays:
//! one `CompressPlan` per compressed output row and one `WritePlan` per raw
//! row that stays resident for later windows. SGLang builds them in two
//! stages (`plan_compress_prefill_kernel0` on the token layout, then
//! `plan_compress_prefill_kernel_1` turning batch ids and positions into
//! state-pool locations). The host planner already knows every span's pages,
//! so this module emits the final (stage 1) form directly.
//!
//! State locations follow SGLang's speculative layout (`B32_C4_RING`,
//! `B32_C128_RING`): C4 rows live with the SWA page that holds the position
//! (`swa_page * ring + position % ring`), C128 rows in a per-slot ring
//! (`slot * ring + position % ring`). A read page is a location divided by the
//! ratio (the reducers' page is `ratio` rows).

use std::ops::Range;

use crate::pro_flashmla_v4::FULL_PAGE_TOKENS;

/// SGLang `device::compress::CompressPlan`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlanC {
    pub(crate) seq_len: u32,
    pub(crate) ragged_id: u16,
    pub(crate) buffer_len: u16,
    pub(crate) read_page_0: i32,
    pub(crate) read_page_1: i32,
}

/// SGLang `device::compress::WritePlan`.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlanW {
    pub(crate) ragged_id: u32,
    pub(crate) write_loc: i32,
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<PlanC>() == 16 && align_of::<PlanC>() == 16);
    assert!(offset_of!(PlanC, seq_len) == 0 && offset_of!(PlanC, ragged_id) == 4);
    assert!(offset_of!(PlanC, buffer_len) == 6 && offset_of!(PlanC, read_page_0) == 8);
    assert!(offset_of!(PlanC, read_page_1) == 12);
    assert!(size_of::<PlanW>() == 8 && align_of::<PlanW>() == 8);
    assert!(offset_of!(PlanW, ragged_id) == 0 && offset_of!(PlanW, write_loc) == 4);
};

/// Where a compressor's state rows live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StateRing {
    /// C4: `ring` rows per SWA page (SGLang `use_req_ring = false`).
    SwaPaged { ring: usize },
    /// C128: `ring` rows per request slot (SGLang's C128 path).
    Slot { ring: usize },
}

impl StateRing {
    fn ring(self) -> usize {
        match self {
            Self::SwaPaged { ring } | Self::Slot { ring } => ring,
        }
    }
}

/// One prefill span of a step: its rows `ragged_start..` in the step's ragged
/// input (the joined projection), the positions they hold, and how to find
/// state rows (the span's slot, or the physical SWA page of a position;
/// `None` when that page is not resident).
pub(crate) struct PlanSpan<'a> {
    pub(crate) ragged_start: usize,
    pub(crate) positions: Range<usize>,
    pub(crate) slot: usize,
    pub(crate) swa_page: &'a dyn Fn(usize) -> Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PlanError {
    /// The reducers read a position whose SWA page is not resident.
    UnmappedRead { span: usize, position: usize },
    /// Ragged ids are 16 bits in `CompressPlan`.
    RaggedOverflow,
    Geometry,
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnmappedRead { span, position } => {
                write!(f, "compressor prefill plan: span {span} reads position {position} without a resident SWA page")
            }
            Self::RaggedOverflow => f.write_str("compressor prefill plan: more than 65536 ragged rows"),
            Self::Geometry => f.write_str("compressor prefill plan: unsupported ratio or ring"),
        }
    }
}

impl std::error::Error for PlanError {}

/// The step's plans for one compressor (ratio 4 or 128).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrefillPlan {
    pub(crate) compress: Vec<PlanC>,
    pub(crate) write: Vec<PlanW>,
}

/// SGLang `get_compress_state_write_pad`: trailing positions kept resident
/// beyond the last window so a rejected draft never drops a row a later
/// compression reads.
pub(crate) fn write_pad(ratio: usize, ring: usize) -> usize {
    let window = ratio * if ratio == 4 { 2 } else { 1 };
    if ring > window { ring - window + 2 } else { 0 }
}

/// Build the stage-1 plans of `spans` for a compressor of `ratio` whose state
/// rows live in `state`. Output rows are ordered by ragged id (SGLang's
/// atomic slot order differs, and neither reducer depends on the order).
pub(crate) fn plan_compress_prefill(ratio: usize, state: StateRing, spans: &[PlanSpan<'_>]) -> Result<PrefillPlan, PlanError> {
    let ring = state.ring();
    match (ratio, state) {
        (4, StateRing::SwaPaged { .. }) if FULL_PAGE_TOKENS % ring == 0 && ring >= 8 => {}
        (128, StateRing::Slot { .. }) if ring >= 128 => {}
        _ => return Err(PlanError::Geometry),
    }
    let overlap = ratio == 4;
    let window = ratio * if overlap { 2 } else { 1 };
    let pad = write_pad(ratio, ring) as isize;
    let mut plan = PrefillPlan::default();
    for (index, span) in spans.iter().enumerate() {
        let location = |position: usize| -> Option<i32> {
            let row = match state {
                StateRing::SwaPaged { .. } => (span.swa_page)(position)? as usize * ring + position % ring,
                StateRing::Slot { .. } => span.slot * ring + position % ring,
            };
            i32::try_from(row).ok()
        };
        let (start, end) = (span.positions.start, span.positions.end);
        if span.ragged_start + (end - start) > usize::from(u16::MAX) + 1 {
            return Err(PlanError::RaggedOverflow);
        }
        let last_window_end = (end / ratio * ratio) as isize;
        let first_write = (last_window_end - if overlap { ratio as isize } else { 0 }).min(end as isize - pad);
        for (offset, position) in (start..end).enumerate() {
            let ragged = span.ragged_start + offset;
            if (position + 1) % ratio == 0 {
                // Raw rows of this window (and the C4 overlap window) the
                // span's own input does not hold come from the state.
                let buffer_len = window - (offset + 1).min(window);
                let (read_page_0, read_page_1) = if buffer_len > 0 {
                    let newer = position;
                    let older = position.saturating_sub(ratio);
                    let read = |p: usize| {
                        location(p).map(|loc| loc / ratio as i32).ok_or(PlanError::UnmappedRead { span: index, position: p })
                    };
                    (read(older)?, read(newer)?)
                } else {
                    // Stage 0's values, which stage 1 leaves in place.
                    (-1, index as i32)
                };
                plan.compress.push(PlanC {
                    seq_len: (position + 1) as u32,
                    ragged_id: ragged as u16,
                    buffer_len: buffer_len as u16,
                    read_page_0,
                    read_page_1,
                });
            }
            let page_tail = overlap && position % FULL_PAGE_TOKENS >= FULL_PAGE_TOKENS - ratio;
            if position as isize >= first_write || page_tail {
                // A page-tail row whose SWA page is gone has nothing to keep:
                // that boundary can never be a prefix hit.
                match location(position) {
                    Some(write_loc) => plan.write.push(PlanW { ragged_id: ragged as u32, write_loc }),
                    None if position as isize >= first_write => {
                        return Err(PlanError::UnmappedRead { span: index, position });
                    }
                    None => {}
                }
            }
        }
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pro_paged_kv::{b32_live_compression_rows, B32_C128_RING, B32_C4_RING};

    const C4: StateRing = StateRing::SwaPaged { ring: B32_C4_RING };
    const C128: StateRing = StateRing::Slot { ring: B32_C128_RING };

    /// SWA pages for logical pages: page `p` maps to `base + 3 * p` (any
    /// non-identity map), resident from logical page `first` on.
    fn pages(base: u32, first: usize) -> impl Fn(usize) -> Option<u32> {
        move |position| {
            let logical = position / FULL_PAGE_TOKENS;
            (logical >= first).then_some(base + 3 * logical as u32)
        }
    }

    /// A literal port of SGLang's two stages for one span (stage 0's token
    /// sweep, then stage 1's location fill), as the reference.
    fn sglang_reference(ratio: usize, state: StateRing, span: &PlanSpan<'_>) -> PrefillPlan {
        let ring = state.ring() as i64;
        let cr = ratio as i64;
        let sps = FULL_PAGE_TOKENS as i64;
        let overlap = ratio == 4;
        let window = cr * if overlap { 2 } else { 1 };
        let mtp_pad = write_pad(ratio, state.ring()) as i64;
        let (pl, sl) = (span.positions.start as i64, span.positions.end as i64);
        let last_c_pos = (sl / cr) * cr;
        let first_w_pos = (last_c_pos - if overlap { cr } else { 0 }).min(sl - mtp_pad);
        let loc = |position: i64| -> i64 {
            match state {
                StateRing::SwaPaged { .. } => {
                    let swa_loc = (span.swa_page)(position as usize).unwrap() as i64 * sps + position % sps;
                    swa_loc / sps * ring + swa_loc % ring
                }
                StateRing::Slot { .. } => span.slot as i64 * ring + position % ring,
            }
        };
        let mut plan = PrefillPlan::default();
        for j in 0..sl - pl {
            let position = pl + j;
            let ragged = span.ragged_start as i64 + j;
            if (position + 1) % cr == 0 {
                let buffer_len = window - (j + 1).min(window);
                let mut c = PlanC { seq_len: (position + 1) as u32, ragged_id: ragged as u16, buffer_len: buffer_len as u16, read_page_0: -1, read_page_1: 0 };
                if buffer_len > 0 {
                    let p1 = position;
                    let p0 = (p1 - cr).max(0);
                    c.read_page_0 = (loc(p0) / cr) as i32;
                    c.read_page_1 = (loc(p1) / cr) as i32;
                }
                plan.compress.push(c);
            }
            let mut write = position >= first_w_pos;
            if !write && overlap {
                write = position % sps >= sps - cr;
            }
            if write {
                plan.write.push(PlanW { ragged_id: ragged as u32, write_loc: loc(position) as i32 });
            }
        }
        plan
    }

    fn one(ratio: usize, state: StateRing, positions: Range<usize>, ragged_start: usize) -> (PrefillPlan, PrefillPlan) {
        let map = pages(7, 0);
        let span = PlanSpan { ragged_start, positions, slot: 5, swa_page: &map };
        let ours = plan_compress_prefill(ratio, state, std::slice::from_ref(&span)).unwrap();
        (ours, sglang_reference(ratio, state, &span))
    }

    #[test]
    fn plans_match_the_sglang_two_stage_reference() {
        for (ratio, state) in [(4, C4), (128, C128)] {
            for positions in [0..1, 0..3, 0..4, 0..7, 0..8, 3..9, 5..5 + 128, 0..1024, 250..262, 4093..5000, 8000..8192, 1..2, 255..256] {
                let (mut ours, reference) = one(ratio, state, positions.clone(), 11);
                // Stage 0 leaves read_page_1 = batch id when nothing is read.
                for (c, r) in ours.compress.iter_mut().zip(&reference.compress) {
                    if c.buffer_len == 0 {
                        assert_eq!((c.read_page_0, c.read_page_1), (-1, 0));
                        c.read_page_1 = r.read_page_1;
                    }
                }
                assert_eq!(ours, reference, "ratio {ratio} positions {positions:?}");
            }
        }
    }

    #[test]
    fn a_one_row_extend_reads_like_the_pinned_decode_plan() {
        // decode_row (pro_packed_compress_b32): write at ring_row(current, start),
        // read pages ring_row(preceding, start - ratio) / ratio and the write row / ratio.
        let map = pages(7, 0);
        for start in [3usize, 7, 255, 259, 511, 1023, 4095] {
            let span = PlanSpan { ragged_start: 0, positions: start..start + 1, slot: 2, swa_page: &map };
            let plan = plan_compress_prefill(4, C4, std::slice::from_ref(&span)).unwrap();
            let ring_row = |page: u32, position: usize| page as usize * B32_C4_RING + position % B32_C4_RING;
            let next = ring_row(map(start).unwrap(), start);
            // SGLang reads max(position - ratio, 0).
            let older = start.saturating_sub(4);
            let previous = ring_row(map(older).unwrap(), older);
            assert_eq!(plan.compress, vec![PlanC {
                seq_len: start as u32 + 1, ragged_id: 0, buffer_len: 7,
                read_page_0: (previous / 4) as i32, read_page_1: (next / 4) as i32,
            }]);
            assert_eq!(plan.write, vec![PlanW { ragged_id: 0, write_loc: next as i32 }]);
        }
    }

    #[test]
    fn the_resident_tail_covers_the_rows_the_graph_reseed_copies() {
        // b32_live_compression_rows: the rows a later decode reads, at the
        // page-scoped ring rows the reseed (CompressionResumeRow) targets.
        let map = pages(7, 0);
        for end in [9usize, 256, 257, 1000, 4096, 8191] {
            for (ratio, state) in [(4, C4), (128, C128)] {
                let span = PlanSpan { ragged_start: 0, positions: 0..end, slot: 9, swa_page: &map };
                let plan = plan_compress_prefill(ratio, state, std::slice::from_ref(&span)).unwrap();
                for position in b32_live_compression_rows(end, ratio) {
                    let row = match state {
                        StateRing::SwaPaged { ring } => map(position).unwrap() as usize * ring + position % ring,
                        StateRing::Slot { ring } => 9 * ring + position % ring,
                    };
                    assert!(plan.write.contains(&PlanW { ragged_id: position as u32, write_loc: row as i32 }),
                            "ratio {ratio} end {end} position {position}");
                }
            }
        }
    }

    #[test]
    fn c4_keeps_every_resident_page_tail_and_skips_released_ones() {
        // A span from 512 keeps the window before it (logical page 1) resident;
        // page 0 is gone.
        let map = pages(40, 1);
        let span = PlanSpan { ragged_start: 0, positions: 512..1100, slot: 0, swa_page: &map };
        let plan = plan_compress_prefill(4, C4, std::slice::from_ref(&span)).unwrap();
        let tails: Vec<usize> = plan.write.iter().map(|w| 512 + w.ragged_id as usize)
            .filter(|p| p % FULL_PAGE_TOKENS >= FULL_PAGE_TOKENS - 4).collect();
        assert_eq!(tails, vec![764, 765, 766, 767, 1020, 1021, 1022, 1023]);
        // A span from position 0 reads the state only for its first window
        // (position 3: the overlap rows before 0, on logical page 0); its page
        // tails on released pages are skipped, not errors.
        let early_pages = |position: usize| (position < FULL_PAGE_TOKENS || position >= 512).then_some(9u32);
        let early = PlanSpan { ragged_start: 0, positions: 0..600, slot: 0, swa_page: &early_pages };
        let plan = plan_compress_prefill(4, C4, std::slice::from_ref(&early)).unwrap();
        let reads: Vec<u32> = plan.compress.iter().filter(|c| c.buffer_len > 0).map(|c| c.seq_len).collect();
        assert_eq!(reads, vec![4]);
        let tails: Vec<u32> = plan.write.iter().map(|w| w.ragged_id).filter(|&p| p < 590).collect();
        assert_eq!(tails, vec![252, 253, 254, 255]);
    }

    #[test]
    fn spans_share_one_ragged_input_and_keep_their_own_state() {
        let a = pages(7, 0);
        let b = pages(100, 0);
        let spans = [
            PlanSpan { ragged_start: 0, positions: 0..37, slot: 1, swa_page: &a },
            PlanSpan { ragged_start: 37, positions: 300..410, slot: 4, swa_page: &b },
        ];
        for (ratio, state) in [(4, C4), (128, C128)] {
            let joint = plan_compress_prefill(ratio, state, &spans).unwrap();
            let mut parts = PrefillPlan::default();
            for (index, span) in spans.iter().enumerate() {
                let mut part = plan_compress_prefill(ratio, state, std::slice::from_ref(span)).unwrap();
                for c in &mut part.compress {
                    if c.buffer_len == 0 {
                        c.read_page_1 = index as i32;
                    }
                }
                parts.compress.extend(part.compress);
                parts.write.extend(part.write);
            }
            assert_eq!(joint, parts);
        }
    }

    /// Replay one request's appends against a model of the state rows: every
    /// row a compression reads from the state was written by an earlier
    /// append's write plan for exactly that position, and sits in the read page
    /// the plan names. The appends mix variable prefill chunks, one-row decode
    /// steps and MTP verify spans whose draft row is rejected (the next append
    /// rewrites it in place).
    fn replay(ratio: usize, state: StateRing, appends: &[(Range<usize>, usize)]) {
        use std::collections::HashMap;
        let map = pages(7, 0);
        let window = ratio * if ratio == 4 { 2 } else { 1 };
        let mut rows: HashMap<i32, usize> = HashMap::new();
        let mut next = 0;
        for (index, (positions, kept)) in appends.iter().enumerate() {
            assert_eq!(positions.start, next, "append {index} starts at the cursor");
            let span = PlanSpan { ragged_start: 0, positions: positions.clone(), slot: 6, swa_page: &map };
            let plan = plan_compress_prefill(ratio, state, std::slice::from_ref(&span)).unwrap();
            let location = |position: usize| match state {
                StateRing::SwaPaged { ring } => map(position).unwrap() as usize * ring + position % ring,
                StateRing::Slot { ring } => 6 * ring + position % ring,
            } as i32;
            assert_eq!(plan.compress.len(), positions.clone().filter(|p| (p + 1) % ratio == 0).count());
            for c in &plan.compress {
                let end = c.seq_len as usize;
                let first = end as isize - window as isize;
                for offset in 0..c.buffer_len as isize {
                    let Ok(q) = usize::try_from(first + offset) else { continue };
                    assert!(q < positions.start, "append {index}: state read {q} lies in the input");
                    let loc = location(q);
                    let page = if q + ratio < end { c.read_page_0 } else { c.read_page_1 };
                    assert_eq!(loc / ratio as i32, page, "append {index}: row {q} read page");
                    assert_eq!(rows.get(&loc), Some(&q), "append {index} (ratio {ratio}): row {q} not resident");
                }
            }
            for w in &plan.write {
                rows.insert(w.write_loc, positions.start + w.ragged_id as usize);
            }
            next = positions.start + kept;
        }
    }

    #[test]
    fn replayed_appends_find_every_state_row_they_read() {
        let mut appends = vec![(0..1024, 1024), (1024..2048, 1024), (2048..2301, 253)];
        let mut position = 2301;
        // Decode rows, then MTP verify spans of two rows, alternating accepted
        // (both kept) and rejected (bonus row kept, draft rewritten).
        for _ in 0..140 {
            appends.push((position..position + 1, 1));
            position += 1;
        }
        for step in 0..300 {
            let kept = if step % 3 == 0 { 1 } else { 2 };
            appends.push((position..position + 2, kept));
            position += kept;
        }
        // A later prefill chunk after decode (a continued request).
        appends.push((position..position + 700, 700));
        for (ratio, state) in [(4, C4), (128, C128)] {
            replay(ratio, state, &appends);
        }
    }

    #[test]
    fn a_read_of_a_released_page_is_an_error() {
        // The span starts mid-window at 258: the window ending at 259 reads
        // 252..257, and positions 252..255 sit on logical page 0.
        let map = pages(7, 1);
        let span = PlanSpan { ragged_start: 0, positions: 258..300, slot: 0, swa_page: &map };
        assert!(matches!(plan_compress_prefill(4, C4, std::slice::from_ref(&span)),
                         Err(PlanError::UnmappedRead { span: 0, .. })));
        assert_eq!(plan_compress_prefill(4, C128, &[]), Err(PlanError::Geometry));
    }
}
