//! Host metadata for a CP=1, YoCo-off V4 prefill dispatch.
//!
//! The layout follows DeepInfer's prepare_prompt_v4 and BlockLoadPlanBuilder.
//! The caller owns the page allocations, and supplies one disjoint page table
//! and SWA state block for each scheduled request, in dispatch order.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

const MAX_REQUESTS: usize = 32;
/// Rows of one dispatch, up to the packed prefill capacity.
fn max_new_tokens() -> usize {
    crate::layer0::r11_prefill_capacity()
}

pub(super) struct PrefillSegment<'a> {
    /// Absolute, uncompressed positions from the scheduler's PrefillRow.
    pub tokens: Range<usize>,
    pub state_block: usize,
    pub swa_valid_start: usize,
    pub page_table: &'a [i32],
}

pub(super) struct PrefillGeometry<'a> {
    pub page_rows: usize,
    pub page_count: usize,
    pub state_count: usize,
    pub swa_ring: usize,
    pub swa_window: usize,
    pub dense_ratios: &'a [usize],
    pub sparse_ratios: &'a [usize],
}

/// [src_block_id, src_begin, src_end, dst_offset], with -1 for zero fill.
type LoadSegment = [i32; 4];

#[derive(Debug, Default)]
pub(super) struct LoadPlan {
    pub segments: Vec<LoadSegment>,
    pub total_k: i32,
}

impl LoadPlan {
    fn push(&mut self, block: i32, begin: usize, end: usize) {
        self.segments
            .push([block, begin as i32, end as i32, self.total_k]);
        self.total_k += (end - begin) as i32;
    }

    fn push_ring(&mut self, block: i32, mut start: usize, end: usize, ring: usize) {
        while start < end {
            let slot = start % ring;
            let count = (ring - slot).min(end - start);
            self.push(block, slot, slot + count);
            start += count;
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct SparseBounds {
    pub ks: Vec<i32>,
    pub ke: Vec<i32>,
}

#[derive(Debug)]
pub(super) struct CompressedPrefillMetadata {
    pub cu_compressed_seqlens_q: Vec<i32>,
    pub positions_c: Vec<i32>,
    pub slot_mapping_store_ca: Vec<i32>,
    pub gather: LoadPlan,
    pub sparse: Option<SparseBounds>,
    /// [gathered offset, visible count] for dense compressed attention.
    pub kv_ca_index_offset_len: Option<Vec<[i32; 2]>>,
}

#[derive(Debug)]
pub(super) struct PrefillBatchMetadata {
    pub cu_seqlens_q: Vec<i32>,
    pub cu_seqlens_k: Vec<i32>,
    pub positions: Vec<i32>,
    pub state_block_idx: Vec<i32>,
    pub slot_mapping_store_swa: Vec<i32>,
    pub swa_history: LoadPlan,
    /// [history offset, count, new-token offset, count] in the gathered SWA.
    pub kv_swa_full_index_pivots: Vec<[i32; 4]>,
    pub by_ratio: BTreeMap<usize, CompressedPrefillMetadata>,
}

fn checked_geometry(
    requests: &[PrefillSegment<'_>],
    geometry: &PrefillGeometry<'_>,
) -> Result<(), String> {
    let fits_i32 = |left: usize, right: usize| {
        left.checked_mul(right)
            .is_some_and(|count| i32::try_from(count).is_ok())
    };
    if requests.is_empty()
        || requests.len() > MAX_REQUESTS
        || geometry.page_rows == 0
        || geometry.swa_window == 0
        || geometry.swa_window > geometry.swa_ring
        || !fits_i32(geometry.page_rows, geometry.page_count)
        || !fits_i32(geometry.swa_ring, geometry.state_count)
        || geometry
            .swa_window
            .checked_mul(requests.len())
            .and_then(|count| count.checked_add(max_new_tokens()))
            .is_none_or(|count| i32::try_from(count).is_err())
    {
        return Err("Invalid V4 prefill page, state or SWA geometry".into());
    }

    let mut states = BTreeSet::new();
    let mut pages = BTreeSet::new();
    let mut total_q = 0;
    for request in requests {
        let range = &request.tokens;
        if range.start >= range.end
            || range.end > crate::layer0::model_context_limit()
            || request.swa_valid_start > range.start
            || request.state_block >= geometry.state_count
            || !states.insert(request.state_block)
        {
            return Err("Invalid or aliased V4 prefill request state".into());
        }
        let needed_pages = range.end.div_ceil(geometry.page_rows);
        if request.page_table.len() < needed_pages
            || request.page_table.iter().any(|&page| {
                page < 0 || page as usize >= geometry.page_count || !pages.insert(page)
            })
        {
            return Err("Invalid or aliased V4 prefill request page table".into());
        }
        total_q += range.len();
    }
    if total_q > max_new_tokens() {
        return Err("V4 prefill dispatch exceeds the 1024-token budget".into());
    }
    Ok(())
}

/// SWA pivots for the YOCO consumer layers, in the layout of
/// `kv_swa_full_index_pivots`. DeepInfer's compact truncation (`yoco_swa_visibility`,
/// `prepare_tensor_input_v4.cpp:149-168`) bounds each row's visible window below by its
/// request's keep-rectangle start `rect_lo` as well as by the window and `swa_valid_start`.
/// With every `rect_lo` at 0 the result equals the full pivots. A row before its rectangle
/// (the tail's alignment rows) attends only to itself; no kept row reads it.
pub(super) fn yoco_consumer_swa_pivots(
    requests: &[PrefillSegment<'_>],
    window: usize,
    rect_lo: &[usize],
) -> Result<Vec<[i32; 4]>, String> {
    if rect_lo.len() != requests.len()
        || requests.iter().zip(rect_lo).any(|(request, &lo)| lo >= request.tokens.end)
    {
        return Err("YOCO consumer rectangle must start before each request's last row".into());
    }
    let mut pivots = Vec::new();
    let mut q_base = 0;
    for (seq, (request, &lo)) in requests.iter().zip(rect_lo).enumerate() {
        let q = &request.tokens;
        let history_base = seq * window;
        let new_base = requests.len() * window + q_base;
        for pos in q.clone() {
            let visible_begin = request
                .swa_valid_start
                .max((pos + 1).saturating_sub(window))
                .max(lo)
                .min(pos);
            let history_count = q.start - visible_begin.min(q.start);
            let new_begin = visible_begin.saturating_sub(q.start);
            pivots.push([
                (history_base + window - history_count) as i32,
                history_count as i32,
                (new_base + new_begin) as i32,
                (pos + 1 - q.start - new_begin) as i32,
            ]);
        }
        q_base += q.len();
    }
    Ok(pivots)
}

pub(super) fn prepare_prefill_batch(
    requests: &[PrefillSegment<'_>],
    geometry: &PrefillGeometry<'_>,
) -> Result<PrefillBatchMetadata, String> {
    checked_geometry(requests, geometry)?;
    let ratios: BTreeSet<_> = geometry
        .dense_ratios
        .iter()
        .chain(geometry.sparse_ratios)
        .copied()
        .collect();
    let mut by_ratio = BTreeMap::new();
    for ratio in ratios {
        if ratio == 0 || geometry.page_rows % ratio != 0 {
            return Err("V4 prefill compression ratio must divide page rows".into());
        }
        by_ratio.insert(
            ratio,
            CompressedPrefillMetadata {
                cu_compressed_seqlens_q: vec![0],
                positions_c: Vec::new(),
                slot_mapping_store_ca: Vec::new(),
                gather: LoadPlan::default(),
                sparse: geometry
                    .sparse_ratios
                    .contains(&ratio)
                    .then(SparseBounds::default),
                kv_ca_index_offset_len: geometry.dense_ratios.contains(&ratio).then(Vec::new),
            },
        );
    }

    let mut result = PrefillBatchMetadata {
        cu_seqlens_q: vec![0],
        cu_seqlens_k: vec![0],
        positions: Vec::new(),
        state_block_idx: Vec::new(),
        slot_mapping_store_swa: Vec::new(),
        swa_history: LoadPlan::default(),
        kv_swa_full_index_pivots: Vec::new(),
        by_ratio,
    };
    let window = geometry.swa_window;
    let ring = geometry.swa_ring;
    for (seq, request) in requests.iter().enumerate() {
        let q = &request.tokens;
        let q_base = result.positions.len();
        let k_end = result.cu_seqlens_k.last().copied().unwrap() + q.end as i32;
        result.cu_seqlens_k.push(k_end);
        result.cu_seqlens_q.push((q_base + q.len()) as i32);
        result.state_block_idx.push(request.state_block as i32);
        let history_begin = request.swa_valid_start.max(q.start.saturating_sub(window));
        let zero_rows = window - (q.start - history_begin);
        if zero_rows != 0 {
            result.swa_history.push(-1, 0, zero_rows);
        }
        result
            .swa_history
            .push_ring(request.state_block as i32, history_begin, q.start, ring);
        let history_base = seq * window;
        let new_base = requests.len() * window + q_base;
        let first_store = q.end.saturating_sub(ring);
        for pos in q.clone() {
            result.positions.push(pos as i32);
            let slot = if pos >= first_store {
                (request.state_block * ring + pos % ring) as i32
            } else {
                -1
            };
            result.slot_mapping_store_swa.push(slot);

            let visible_begin = request
                .swa_valid_start
                .max((pos + 1).saturating_sub(window));
            let history_count = q.start - visible_begin.min(q.start);
            let new_begin = visible_begin.saturating_sub(q.start);
            result.kv_swa_full_index_pivots.push([
                (history_base + window - history_count) as i32,
                history_count as i32,
                (new_base + new_begin) as i32,
                (pos + 1 - q.start - new_begin) as i32,
            ]);
        }
        for (&ratio, metadata) in &mut result.by_ratio {
            let page_rows = geometry.page_rows / ratio;
            let start = q.start / ratio;
            let end = q.end / ratio;
            for compressed in start..end {
                let page = request.page_table[compressed / page_rows];
                metadata.positions_c.push((compressed * ratio) as i32);
                metadata
                    .slot_mapping_store_ca
                    .push(page * page_rows as i32 + (compressed % page_rows) as i32);
            }
            if start == end {
                metadata.positions_c.push(0);
                metadata.slot_mapping_store_ca.push(-1);
            }
            metadata
                .cu_compressed_seqlens_q
                .push(metadata.positions_c.len() as i32);

            let k_base = metadata.gather.total_k;
            for pos in q.clone() {
                let visible = ((pos + 1) / ratio) as i32;
                if let Some(bounds) = &mut metadata.sparse {
                    bounds.ks.push(k_base);
                    bounds.ke.push(k_base + visible);
                }
                if let Some(dense) = &mut metadata.kv_ca_index_offset_len {
                    dense.push([k_base, visible]);
                }
            }
            if end == 0 {
                metadata.gather.push(-1, 0, 1);
            } else {
                for (logical, &page) in request
                    .page_table
                    .iter()
                    .take(end.div_ceil(page_rows))
                    .enumerate()
                {
                    let rows = page_rows.min(end - logical * page_rows);
                    metadata.gather.push(page, 0, rows);
                }
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry() -> PrefillGeometry<'static> {
        PrefillGeometry {
            page_rows: 128,
            page_count: 8,
            state_count: 8,
            swa_ring: 129,
            swa_window: 128,
            dense_ratios: &[1, 2],
            sparse_ratios: &[2],
        }
    }

    #[test]
    fn gathers_wrapped_history_and_builds_per_request_causal_bounds() {
        let requests = [
            PrefillSegment {
                tokens: 130..134,
                state_block: 5,
                swa_valid_start: 4,
                page_table: &[7, 3],
            },
            PrefillSegment {
                tokens: 0..1,
                state_block: 2,
                swa_valid_start: 0,
                page_table: &[5],
            },
            PrefillSegment {
                tokens: 2..4,
                state_block: 3,
                swa_valid_start: 0,
                page_table: &[4],
            },
        ];
        let meta = prepare_prefill_batch(&requests, &geometry()).unwrap();
        assert_eq!(meta.cu_seqlens_q, [0, 4, 5, 7]);
        assert_eq!(meta.cu_seqlens_k, [0, 134, 135, 139]);
        assert_eq!(meta.positions, [130, 131, 132, 133, 0, 2, 3]);
        assert_eq!(meta.state_block_idx, [5, 2, 3]);
        assert_eq!(
            meta.slot_mapping_store_swa,
            [646, 647, 648, 649, 258, 389, 390]
        );
        assert_eq!(meta.swa_history.total_k, 384);
        assert_eq!(
            meta.swa_history.segments,
            [
                [-1, 0, 2, 0],
                [5, 4, 129, 2],
                [5, 0, 1, 127],
                [-1, 0, 128, 128],
                [-1, 0, 126, 256],
                [3, 0, 2, 382],
            ]
        );
        assert_eq!(
            meta.kv_swa_full_index_pivots,
            [
                [2, 126, 384, 1],
                [2, 126, 384, 2],
                [3, 125, 384, 3],
                [4, 124, 384, 4],
                [256, 0, 388, 1],
                [382, 2, 389, 1],
                [382, 2, 389, 2],
            ]
        );

        let ratio1 = &meta.by_ratio[&1];
        assert_eq!(ratio1.gather.total_k, 139);
        assert_eq!(ratio1.cu_compressed_seqlens_q, [0, 4, 5, 7]);
        assert_eq!(
            ratio1.slot_mapping_store_ca,
            [386, 387, 388, 389, 640, 514, 515]
        );
        assert!(ratio1.sparse.is_none());

        let ratio2 = &meta.by_ratio[&2];
        assert_eq!(ratio2.cu_compressed_seqlens_q, [0, 2, 3, 4]);
        assert_eq!(ratio2.positions_c, [130, 132, 0, 2]);
        assert_eq!(ratio2.slot_mapping_store_ca, [193, 194, -1, 257]);
        assert_eq!(ratio2.gather.total_k, 70);
        assert_eq!(
            ratio2.gather.segments,
            [[7, 0, 64, 0], [3, 0, 3, 64], [-1, 0, 1, 67], [4, 0, 2, 68]]
        );
        assert_eq!(ratio2.sparse.as_ref().unwrap().ks, [0, 0, 0, 0, 67, 68, 68]);
        assert_eq!(
            ratio2.sparse.as_ref().unwrap().ke,
            [65, 66, 66, 67, 67, 69, 70]
        );
        assert_eq!(
            ratio2.kv_ca_index_offset_len.as_ref().unwrap(),
            &[
                [0, 65],
                [0, 66],
                [0, 66],
                [0, 67],
                [67, 0],
                [68, 1],
                [68, 2],
            ]
        );
    }

    #[test]
    fn long_chunk_stores_only_the_last_writer_to_each_ring_slot() {
        let requests = [PrefillSegment {
            tokens: 0..260,
            state_block: 1,
            swa_valid_start: 0,
            page_table: &[7, 3, 2],
        }];
        let meta = prepare_prefill_batch(&requests, &geometry()).unwrap();
        assert!(meta.slot_mapping_store_swa[..131]
            .iter()
            .all(|&slot| slot == -1));
        let retained: BTreeSet<_> = meta.slot_mapping_store_swa[131..].iter().copied().collect();
        assert_eq!(retained, (129..258).collect());
        assert_eq!(meta.kv_swa_full_index_pivots[259], [128, 0, 260, 128]);
    }

    #[test]
    fn rejects_page_and_state_aliases_and_bad_continuation() {
        let mut requests = [
            PrefillSegment {
                tokens: 0..128,
                state_block: 2,
                swa_valid_start: 0,
                page_table: &[1],
            },
            PrefillSegment {
                tokens: 0..128,
                state_block: 3,
                swa_valid_start: 0,
                page_table: &[1],
            },
        ];
        assert!(prepare_prefill_batch(&requests, &geometry()).is_err());
        requests[1].page_table = &[2];
        requests[1].state_block = 2;
        assert!(prepare_prefill_batch(&requests, &geometry()).is_err());
        requests[1].state_block = 3;
        requests[1].swa_valid_start = 1;
        assert!(prepare_prefill_batch(&requests, &geometry()).is_err());
        requests[1].swa_valid_start = 0;
        requests[1].tokens = 128..256;
        assert!(prepare_prefill_batch(&requests, &geometry()).is_err());
        requests[1].page_table = &[2, 3];
        assert!(prepare_prefill_batch(&requests, &geometry()).is_ok());
    }

    #[test]
    fn r11_yoco_consumer_pivots_bound_the_window_by_the_keep_rectangle() {
        let requests = [
            PrefillSegment { tokens: 300..440, state_block: 1, swa_valid_start: 0, page_table: &[0, 1, 2, 3] },
            PrefillSegment { tokens: 0..100, state_block: 2, swa_valid_start: 0, page_table: &[4] },
        ];
        let meta = prepare_prefill_batch(&requests, &geometry()).unwrap();
        let window = 128;
        // No rectangle: identical to the full pivots.
        assert_eq!(yoco_consumer_swa_pivots(&requests, window, &[0, 0]).unwrap(), meta.kv_swa_full_index_pivots);
        // Tail chunk whose rectangle starts at the chunk start: no history, in-chunk window only.
        let tail = yoco_consumer_swa_pivots(&requests, window, &[300, 0]).unwrap();
        let new_base = 2 * window;
        assert_eq!(tail[0], [window as i32, 0, new_base as i32, 1]);
        assert_eq!(tail[127], [window as i32, 0, new_base as i32, 128]);
        assert_eq!(tail[128], [window as i32, 0, new_base as i32 + 1, 128]);
        assert_eq!(tail[139], [window as i32, 0, new_base as i32 + 12, 128]);
        assert_eq!(&tail[140..], &meta.kv_swa_full_index_pivots[140..]);
        // Rows before the rectangle attend only to themselves.
        let aligned = yoco_consumer_swa_pivots(&requests, window, &[304, 0]).unwrap();
        for j in 0..4 {
            assert_eq!(aligned[j], [window as i32, 0, (new_base + j) as i32, 1]);
        }
        assert_eq!(aligned[4], [window as i32, 0, new_base as i32 + 4, 1]);
        assert_eq!(aligned[131], [window as i32, 0, new_base as i32 + 4, 128]);
        assert_eq!(aligned[139], [window as i32, 0, new_base as i32 + 12, 128]);
        // A rectangle inside the history limits the history section only.
        let partial = yoco_consumer_swa_pivots(&requests, window, &[250, 0]).unwrap();
        assert_eq!(partial[0], [window as i32 - 50, 50, new_base as i32, 1]);
        assert!(yoco_consumer_swa_pivots(&requests, window, &[440, 0]).is_err());
    }

}
