//! Host geometry and slot metadata for the legacy FlashMLA DeepSeek-V4 cache.
//! A future device writer and launcher consume this layout on one owner stream.

use crate::pro_schedule::{
    Phase, RequestId, SequenceSpan, SlotId, StepPlan, DP_OWNERS, MAX_SLOTS_PER_OWNER,
};
use std::{fmt, mem::size_of};

pub(crate) const FULL_PAGE_TOKENS: usize = 256;
pub(crate) const SWA_WINDOW: usize = 128;
const C4_TOPK: usize = 1024;
const INDEX_ALIGNMENT: usize = 64;
const DATA_BYTES: usize = 576;
const NOPE_BYTES: usize = 448;
const ROPE_BYTES: usize = 128;
const SCALE_BYTES: usize = 8;
const PACKED_BYTES: usize = DATA_BYTES + SCALE_BYTES;
const HEADS: u32 = 128;
const HEAD_DIM: u32 = 512;
const SOFTMAX_SCALE: f64 = 0.04419417382415922;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlashMlaV4Error {
    Geometry,
    SlotIdentity,
    UnpublishedRows,
    InvalidSelection,
}

impl fmt::Display for FlashMlaV4Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Pro FlashMLA V4 layout: {self:?}")
    }
}

impl std::error::Error for FlashMlaV4Error {}

type Result<T> = std::result::Result<T, FlashMlaV4Error>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Compression {
    None = 0,
    C4 = 4,
    C128 = 128,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PoolLayout {
    pub pages: u32,
    pub page_tokens: u32,
    pub page_stride_bytes: u32,
    pub view_token_bytes: u32,
    pub data_stride_bytes: u32,
    pub scale_base_bytes: u32,
    pub scale_stride_bytes: u32,
    pub reserved: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct DecodeLayout {
    pub abi_version: u32,
    pub struct_bytes: u32,
    pub batch: u32,
    pub query_tokens: u32,
    pub query_heads: u32,
    pub kv_heads: u32,
    pub qk_dim: u32,
    pub value_dim: u32,
    pub swa_width: u32,
    pub extra_width: u32,
    pub extra_ratio: u32,
    pub reserved: u32,
    pub softmax_scale: f64,
    pub swa: PoolLayout,
    pub extra: PoolLayout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowOffsets {
    pub data: usize,
    pub scale: usize,
}

impl PoolLayout {
    pub(crate) fn new(pages: usize, page_tokens: usize) -> Self {
        Self {
            pages: pages as u32,
            page_tokens: page_tokens as u32,
            page_stride_bytes: ((page_tokens * PACKED_BYTES).div_ceil(DATA_BYTES) * DATA_BYTES)
                as u32,
            view_token_bytes: PACKED_BYTES as u32,
            data_stride_bytes: DATA_BYTES as u32,
            scale_base_bytes: (page_tokens * DATA_BYTES) as u32,
            scale_stride_bytes: SCALE_BYTES as u32,
            reserved: 0,
        }
    }

    pub fn allocation_bytes(&self) -> usize {
        self.pages as usize * self.page_stride_bytes as usize
    }

    pub fn offsets(&self, id: i32) -> Result<RowOffsets> {
        let tokens = self.page_tokens as usize;
        let id = usize::try_from(id).map_err(|_| FlashMlaV4Error::Geometry)?;
        if tokens == 0 || id >= self.pages as usize * tokens {
            return Err(FlashMlaV4Error::Geometry);
        }
        let page = id / tokens * self.page_stride_bytes as usize;
        let slot = id % tokens;
        Ok(RowOffsets {
            data: page + slot * self.data_stride_bytes as usize,
            scale: page + self.scale_base_bytes as usize + slot * self.scale_stride_bytes as usize,
        })
    }

    /// CPU fixture writer for already quantized components, using block-split
    /// storage. RoPE bytes are the little-endian bits of 64 BF16 values.
    pub fn write_encoded_row(
        &self,
        pool: &mut [u8],
        id: i32,
        nope: &[u8; NOPE_BYTES],
        rope: &[u8; ROPE_BYTES],
        scales: &[u8; SCALE_BYTES - 1],
    ) -> Result<()> {
        if pool.len() != self.allocation_bytes() {
            return Err(FlashMlaV4Error::Geometry);
        }
        let at = self.offsets(id)?;
        let rope_start = at
            .data
            .checked_add(NOPE_BYTES)
            .ok_or(FlashMlaV4Error::Geometry)?;
        let data_end = rope_start
            .checked_add(ROPE_BYTES)
            .ok_or(FlashMlaV4Error::Geometry)?;
        let scale_end = at
            .scale
            .checked_add(SCALE_BYTES)
            .ok_or(FlashMlaV4Error::Geometry)?;
        if data_end > at.scale || scale_end > pool.len() {
            return Err(FlashMlaV4Error::Geometry);
        }
        pool[at.data..rope_start].copy_from_slice(nope);
        pool[rope_start..data_end].copy_from_slice(rope);
        pool[at.scale..scale_end - 1].copy_from_slice(scales);
        pool[scale_end - 1] = 0;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteLocations {
    pub swa: i32,
    /// A newly compressed row is published at a window boundary.
    pub extra: Option<i32>,
}

/// This is supplied by the future packed writer after recording its writes on
/// the same owner stream. It is distinct from the scheduler's pre-step cursor.
pub struct PublishedRow<'a> {
    pub request: RequestId,
    pub slot: SlotId,
    pub end: usize,
    pub compressed_rows: usize,
    /// C4 only: logical compressed indices in indexer order, with -1 padding.
    pub c4_selected: &'a [i32],
}

#[derive(Clone)]
pub struct DecodeMetadata {
    pub layout: DecodeLayout,
    /// Row-major [batch, 1, width] indices into each rank-local physical pool.
    pub swa_indices: Vec<i32>,
    pub swa_lengths: Vec<i32>,
    pub extra_indices: Vec<i32>,
    pub extra_lengths: Vec<i32>,
}

/// A first native per-layer allocation. Each slot gets a disjoint SWA ring
/// and a disjoint compressed-page range inside the rank's shared pool.
pub struct ArenaLayout {
    owner: usize,
    slot_count: usize,
    max_context: usize,
    compression: Compression,
    full_pages_per_slot: usize,
    swa: PoolLayout,
    extra: PoolLayout,
}

impl ArenaLayout {
    pub fn new(
        owner: usize,
        slot_count: usize,
        max_context: usize,
        compression: Compression,
    ) -> Result<Self> {
        if owner >= DP_OWNERS
            || !(1..=MAX_SLOTS_PER_OWNER).contains(&slot_count)
            || !(128..=16384).contains(&max_context)
            || !max_context.is_multiple_of(128)
        {
            return Err(FlashMlaV4Error::Geometry);
        }
        let full_pages_per_slot = max_context.div_ceil(FULL_PAGE_TOKENS);
        let extra = match compression {
            Compression::None => PoolLayout::default(),
            ratio => PoolLayout::new(
                slot_count * full_pages_per_slot,
                FULL_PAGE_TOKENS / ratio as usize,
            ),
        };
        Ok(Self {
            owner,
            slot_count,
            max_context,
            compression,
            full_pages_per_slot,
            swa: PoolLayout::new(slot_count, FULL_PAGE_TOKENS),
            extra,
        })
    }

    pub fn pools(&self) -> (PoolLayout, PoolLayout) {
        (self.swa, self.extra)
    }

    fn check_span(&self, span: &SequenceSpan) -> Result<()> {
        if span.slot.owner != self.owner
            || span.slot.index >= self.slot_count
            || span.slot.generation == 0
            || span.request.epoch == 0
            || span.request.ordinal == 0
            || span.positions.start.checked_add(1) != Some(span.positions.end)
            || span.positions.end > self.max_context
        {
            return Err(FlashMlaV4Error::SlotIdentity);
        }
        Ok(())
    }

    fn swa_id(&self, slot: usize, position: usize) -> i32 {
        (slot * FULL_PAGE_TOKENS + position % FULL_PAGE_TOKENS) as i32
    }

    fn extra_id(&self, slot: usize, position: usize) -> i32 {
        (slot * self.full_pages_per_slot * self.extra.page_tokens as usize + position) as i32
    }

    pub fn write_locations(&self, span: &SequenceSpan) -> Result<WriteLocations> {
        self.check_span(span)?;
        let extra = match self.compression {
            Compression::None => None,
            ratio => {
                let ratio = ratio as usize;
                let end = span.positions.end;
                end.is_multiple_of(ratio)
                    .then(|| self.extra_id(span.slot.index, end / ratio - 1))
            }
        };
        Ok(WriteLocations {
            swa: self.swa_id(span.slot.index, span.positions.start),
            extra,
        })
    }

    pub fn decode(
        &self,
        plan: &StepPlan,
        published: &[PublishedRow<'_>],
    ) -> Result<Option<DecodeMetadata>> {
        let rank = &plan.ranks[self.owner];
        let batch = rank.sequences.len();
        if plan.phase != Phase::Decode
            || plan.id.epoch == 0
            || plan.id.ordinal == 0
            || batch > self.slot_count
            || batch != rank.tokens.len()
            || batch != published.len()
        {
            return Err(FlashMlaV4Error::Geometry);
        }
        if batch == 0 {
            return Ok(None);
        }
        let extra_width = match self.compression {
            Compression::None => 0,
            Compression::C4 => C4_TOPK,
            Compression::C128 => {
                (self.full_pages_per_slot * self.extra.page_tokens as usize)
                    .div_ceil(INDEX_ALIGNMENT)
                    * INDEX_ALIGNMENT
            }
        };
        let mut metadata = DecodeMetadata {
            layout: DecodeLayout {
                abi_version: 1,
                struct_bytes: size_of::<DecodeLayout>() as u32,
                batch: batch as u32,
                query_tokens: 1,
                query_heads: HEADS,
                kv_heads: 1,
                qk_dim: HEAD_DIM,
                value_dim: HEAD_DIM,
                swa_width: SWA_WINDOW as u32,
                extra_width: extra_width as u32,
                extra_ratio: self.compression as u32,
                reserved: 0,
                softmax_scale: SOFTMAX_SCALE,
                swa: self.swa,
                extra: self.extra,
            },
            swa_indices: vec![-1; batch * SWA_WINDOW],
            swa_lengths: Vec::with_capacity(batch),
            extra_indices: vec![-1; batch * extra_width],
            extra_lengths: Vec::with_capacity(if extra_width == 0 { 0 } else { batch }),
        };
        let mut seen_slots = [false; MAX_SLOTS_PER_OWNER];
        let mut seen_requests = Vec::with_capacity(batch);
        for (row, (span, record)) in rank.sequences.iter().zip(published).enumerate() {
            self.check_span(span)?;
            if span.request.epoch != plan.id.epoch
                || span.tokens != (row..row + 1)
                || span.positions.start == 0
                || !span.sample
                || seen_slots[span.slot.index]
                || seen_requests.contains(&span.request)
            {
                return Err(FlashMlaV4Error::SlotIdentity);
            }
            seen_slots[span.slot.index] = true;
            seen_requests.push(span.request);
            let end = span.positions.end;
            let live_extra = match self.compression {
                Compression::None => 0,
                ratio => end / ratio as usize,
            };
            if record.request != span.request
                || record.slot != span.slot
                || record.end != end
                || record.compressed_rows != live_extra
            {
                return Err(FlashMlaV4Error::UnpublishedRows);
            }
            let swa_len = end.min(SWA_WINDOW);
            for (index, position) in ((end - swa_len)..end).rev().enumerate() {
                metadata.swa_indices[row * SWA_WINDOW + index] =
                    self.swa_id(span.slot.index, position);
            }
            metadata.swa_lengths.push(swa_len as i32);

            let extra = &mut metadata.extra_indices[row * extra_width..(row + 1) * extra_width];
            let extra_len = match self.compression {
                Compression::C4 => {
                    self.c4_indices(span.slot.index, live_extra, record.c4_selected, extra)?
                }
                Compression::C128 => {
                    if !record.c4_selected.is_empty() {
                        return Err(FlashMlaV4Error::InvalidSelection);
                    }
                    for (position, dest) in extra[..live_extra].iter_mut().enumerate() {
                        *dest = self.extra_id(span.slot.index, position);
                    }
                    live_extra
                }
                Compression::None => {
                    if !record.c4_selected.is_empty() {
                        return Err(FlashMlaV4Error::InvalidSelection);
                    }
                    continue;
                }
            };
            metadata.extra_lengths.push(extra_len.max(1) as i32);
        }
        Ok(Some(metadata))
    }

    fn c4_indices(
        &self,
        slot: usize,
        live: usize,
        selected: &[i32],
        out: &mut [i32],
    ) -> Result<usize> {
        if selected.len() > C4_TOPK {
            return Err(FlashMlaV4Error::InvalidSelection);
        }
        let mut used = vec![false; live];
        let mut written = 0;
        let mut padding = false;
        for &id in selected {
            if id == -1 {
                padding = true;
                continue;
            }
            let position = usize::try_from(id).map_err(|_| FlashMlaV4Error::InvalidSelection)?;
            if padding || position >= live || used[position] {
                return Err(FlashMlaV4Error::InvalidSelection);
            }
            used[position] = true;
            out[written] = self.extra_id(slot, position);
            written += 1;
        }
        if written != live.min(C4_TOPK) {
            return Err(FlashMlaV4Error::InvalidSelection);
        }
        Ok(written)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pro_schedule::{RankBatch, StepId};
    use std::mem::{align_of, offset_of};

    fn plan(ends: [usize; 2]) -> StepPlan {
        let mut ranks = std::array::from_fn(|_| RankBatch::default());
        ranks[3].tokens = vec![17, 23];
        ranks[3].sequences = ends
            .into_iter()
            .enumerate()
            .map(|(index, end)| SequenceSpan {
                request: RequestId {
                    epoch: 7,
                    ordinal: 10 + index as u64,
                },
                slot: SlotId {
                    owner: 3,
                    index,
                    generation: 2 + index as u64,
                },
                tokens: index..index + 1,
                positions: end - 1..end,
                sample: true,
            })
            .collect();
        StepPlan {
            id: StepId {
                epoch: 7,
                ordinal: 19,
            },
            phase: Phase::Decode,
            ranks,
            global_token_offsets: [0, 0, 0, 0, 2, 2, 2, 2, 2],
        }
    }

    fn published<'a>(step: &StepPlan, ratio: usize, c4: [&'a [i32]; 2]) -> [PublishedRow<'a>; 2] {
        std::array::from_fn(|index| {
            let span = &step.ranks[3].sequences[index];
            PublishedRow {
                request: span.request,
                slot: span.slot,
                end: span.positions.end,
                compressed_rows: span.positions.end.checked_div(ratio).unwrap_or(0),
                c4_selected: c4[index],
            }
        })
    }

    #[test]
    fn abi_matches_c_layout_and_production_page_geometry() {
        assert_eq!(size_of::<PoolLayout>(), 32);
        assert_eq!(size_of::<DecodeLayout>(), 120);
        assert_eq!(align_of::<DecodeLayout>(), 8);
        assert_eq!(offset_of!(DecodeLayout, softmax_scale), 48);
        assert_eq!(offset_of!(DecodeLayout, swa), 56);
        assert_eq!(offset_of!(DecodeLayout, extra), 88);
        assert_eq!(SOFTMAX_SCALE.to_bits(), 0x3fa6_a09e_667f_3bcd);
        let (swa, c4) = ArenaLayout::new(3, 2, 9216, Compression::C4)
            .unwrap()
            .pools();
        let (_, c128) = ArenaLayout::new(3, 2, 9216, Compression::C128)
            .unwrap()
            .pools();
        assert_eq!(
            (swa.page_tokens, swa.page_stride_bytes, swa.pages),
            (256, 149760, 2)
        );
        assert_eq!(
            (c4.page_tokens, c4.page_stride_bytes, c4.pages),
            (64, 37440, 72)
        );
        assert_eq!(
            (c128.page_tokens, c128.page_stride_bytes, c128.pages),
            (2, 1728, 72)
        );
        for pool in [swa, c4, c128] {
            assert_eq!(pool.view_token_bytes, 584);
            assert_eq!(pool.data_stride_bytes, 576);
            assert_eq!(pool.scale_stride_bytes, 8);
            assert_eq!(pool.scale_base_bytes, pool.page_tokens * 576);
            assert_eq!(
                pool.offsets(pool.page_tokens as i32).unwrap().data,
                pool.page_stride_bytes as usize
            );
        }
        assert_eq!(PoolLayout::new(1, 128).page_stride_bytes, 74880);
    }

    #[test]
    fn block_split_writer_preserves_neighbor_rows_and_page_padding() {
        let (_, pool) = ArenaLayout::new(3, 2, 256, Compression::C128)
            .unwrap()
            .pools();
        let mut bytes = vec![0xA5; pool.allocation_bytes()];
        let at = pool.offsets(3).unwrap();
        pool.write_encoded_row(&mut bytes, 3, &[0x22; 448], &[0x33; 128], &[0x44; 7])
            .unwrap();
        assert_eq!(
            at,
            RowOffsets {
                data: 2304,
                scale: 2888
            }
        );
        assert_eq!(&bytes[at.data..at.data + 448], &[0x22; 448]);
        assert_eq!(&bytes[at.data + 448..at.data + 576], &[0x33; 128]);
        assert_eq!(
            &bytes[at.scale..at.scale + 8],
            &[0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0x44, 0]
        );
        assert_eq!(bytes[at.data - 1], 0xA5);
        assert_eq!(bytes[at.scale - 1], 0xA5);
        assert_eq!(bytes[at.scale + 8], 0xA5);
        assert!(pool.offsets(-1).is_err());
        assert!(pool.offsets(4).is_err());
    }

    #[test]
    fn two_slots_have_independent_swa_ring_and_c4_index_maps() {
        let arena = ArenaLayout::new(3, 2, 9216, Compression::C4).unwrap();
        let step = plan([257, 12]);
        let selected = (0..64).rev().collect::<Vec<_>>();
        let records = published(&step, 4, [&selected, &[2, 0, 1, -1]]);
        let metadata = arena.decode(&step, &records).unwrap().unwrap();
        assert_eq!(metadata.layout.batch, 2);
        assert_eq!(metadata.swa_lengths, [128, 12]);
        assert_eq!(&metadata.swa_indices[..4], &[0, 255, 254, 253]);
        assert_eq!(&metadata.swa_indices[128..132], &[267, 266, 265, 264]);
        assert!(metadata.swa_indices[140..].iter().all(|id| *id == -1));
        assert_eq!(metadata.extra_lengths, [64, 3]);
        assert_eq!(&metadata.extra_indices[..4], &[63, 62, 61, 60]);
        assert_eq!(&metadata.extra_indices[1024..1028], &[2306, 2304, 2305, -1]);
        assert_eq!(
            arena.write_locations(&step.ranks[3].sequences[0]).unwrap(),
            WriteLocations {
                swa: 0,
                extra: None
            }
        );
        assert_eq!(
            arena.write_locations(&step.ranks[3].sequences[1]).unwrap(),
            WriteLocations {
                swa: 267,
                extra: Some(2306)
            }
        );
    }

    #[test]
    fn c128_uses_every_completed_window_and_clamps_empty_length() {
        let step = plan([127, 128]);
        let arena = ArenaLayout::new(3, 2, 9216, Compression::C128).unwrap();
        let metadata = arena
            .decode(&step, &published(&step, 128, [&[], &[]]))
            .unwrap()
            .unwrap();
        assert_eq!(metadata.layout.extra_width, 128);
        assert_eq!(metadata.extra_lengths, [1, 1]);
        assert!(metadata.extra_indices[..128].iter().all(|id| *id == -1));
        assert_eq!(&metadata.extra_indices[128..131], &[72, -1, -1]);
        assert_eq!(
            arena
                .write_locations(&step.ranks[3].sequences[1])
                .unwrap()
                .extra,
            Some(72)
        );
        let arena = ArenaLayout::new(3, 2, 9216, Compression::None).unwrap();
        let c0 = arena
            .decode(&step, &published(&step, 0, [&[], &[]]))
            .unwrap()
            .unwrap();
        assert_eq!(c0.layout.extra, PoolLayout::default());
        assert!(c0.extra_lengths.is_empty() && c0.extra_indices.is_empty());
    }

    #[test]
    fn stale_generation_unpublished_rows_and_future_or_duplicate_c4_fail() {
        let step = plan([12, 16]);
        let arena = ArenaLayout::new(3, 2, 9216, Compression::C4).unwrap();
        let mut records = published(&step, 4, [&[0, 1, 2], &[3, 0, 1, 2]]);
        records[0].slot.generation -= 1;
        assert!(matches!(
            arena.decode(&step, &records),
            Err(FlashMlaV4Error::UnpublishedRows)
        ));
        let mut records = published(&step, 4, [&[0, 1, 2], &[3, 0, 1, 2]]);
        records[1].compressed_rows -= 1;
        assert!(matches!(
            arena.decode(&step, &records),
            Err(FlashMlaV4Error::UnpublishedRows)
        ));
        for bad in [&[0, 1, 3][..], &[0, 1, 1], &[0, -1, 1, 2], &[0, 1, -2]] {
            let records = published(&step, 4, [bad, &[3, 0, 1, 2]]);
            assert!(matches!(
                arena.decode(&step, &records),
                Err(FlashMlaV4Error::InvalidSelection)
            ));
        }
        let idle = ArenaLayout::new(5, 2, 9216, Compression::C4).unwrap();
        assert!(idle.decode(&step, &[]).unwrap().is_none());
    }
}
