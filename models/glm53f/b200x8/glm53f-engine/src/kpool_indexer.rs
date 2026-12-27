//! GLM-5.3-Flash Compressed Indexer (`kpool=4`) dense paged group cache and 16-slot tail ring.
//!
//! Layout across all 12 DSA layers (11 trunk `[3,7,11,15,19,23,27,31,35,39,43]` + MTP Layer 45):
//! - Dense paged group cache: `POOL_PAGE_GROUPS = 64` groups per page (= 256 tokens/page).
//!   Matches `native/capacity/mqa_paged.cu` (`page=64`, `page_bytes=8448 = 64*128 FP8 + 64*4 F32`).
//!   At 1M context: `4096` pages/layer * `12` layers * `8448` B = `415,236,096 B` (~396 MiB)!
//! - Per-request circular tail ring: `TAIL_RING_SLOTS = 16` uncommitted token keys (`[128]` BF16)
//!   and uncommitted gate vectors (`[128]` BF16) so MTP draft rejection never overwrites uncommitted
//!   tokens belonging to the current incomplete 4-token compression group.
//! - Top-k selection output width: `INDEX_TOPK_BUF = 2176` (512 groups * 4 = 2048 + 0..3 tail
//!   tokens = max 2051 valid indices, 128-aligned to 2176, divisible by 4 for `fp8_sparse_mla`).

use std::collections::BTreeMap;

use crate::flash_contract::{
    INDEX_COMPRESS_RATIO, INDEX_HEAD_DIM, TOTAL_DSA_LAYERS,
};
use crate::{Error, Result};

pub const DSA_LAYERS: usize = TOTAL_DSA_LAYERS; // 11 trunk + 1 MTP = 12
pub const COMPRESS_RATIO: usize = INDEX_COMPRESS_RATIO; // 4
pub const POOL_PAGE_GROUPS: usize = 64;
pub const POOL_PAGE_TOKENS: usize = POOL_PAGE_GROUPS * COMPRESS_RATIO; // 256
pub const TAIL_RING_SLOTS: usize = 16;
pub const GROUP_BYTES_FP8: usize = INDEX_HEAD_DIM; // 128
pub const GROUP_BYTES_SCALE: usize = 4;
pub const GROUP_BYTES_TOTAL: usize = GROUP_BYTES_FP8 + GROUP_BYTES_SCALE; // 132
pub const PAGE_BYTES_TOTAL: usize = POOL_PAGE_GROUPS * GROUP_BYTES_TOTAL; // 8448

/// Per-request Compressed Indexer (`kpool=4`) group page table and circular tail-ring cursor.
#[derive(Debug, Clone, Default)]
pub struct ReqKpoolState {
    /// Physical group page IDs indexing `[num_pages, 8448]` (64 FP8 keys + 64 F32 scales).
    pub group_pages: Vec<i32>,
    /// Number of committed tokens in this request (`committed_groups = committed_tokens / 4`).
    pub committed_tokens: usize,
    /// Circular tail ring token positions (`tail_positions[pos % 16] == pos`).
    pub tail_positions: [i32; TAIL_RING_SLOTS],
}

impl ReqKpoolState {
    pub fn new() -> Self {
        Self { group_pages: Vec::new(), committed_tokens: 0, tail_positions: [-1; TAIL_RING_SLOTS] }
    }

    #[inline]
    pub fn committed_groups(&self) -> usize {
        self.committed_tokens / COMPRESS_RATIO
    }

    /// Physical group slot for logical group `g`.
    pub fn group_physical_slot(&self, g: usize) -> Result<i32> {
        let page = g / POOL_PAGE_GROUPS;
        let off = g % POOL_PAGE_GROUPS;
        let phys_page = *self
            .group_pages
            .get(page)
            .ok_or_else(|| Error::new(format!("kpool: logical group {g} outside allocated pages")))?;
        Ok(phys_page * (POOL_PAGE_GROUPS as i32) + off as i32)
    }

    #[inline]
    pub const fn tail_slot(pos: usize) -> usize {
        pos % TAIL_RING_SLOTS
    }

    /// Guard for `mqa_paged` group count: when `seq_len < 4`, pass 1 group to avoid zero-length
    /// launch UB; `glm53f_kpool_expand_topk` takes the short-seq fast path (`seq_len <= 2048`)
    /// and never reads MQA scores.
    #[inline]
    pub const fn mqa_score_groups(seq_len: usize) -> i32 {
        let g = seq_len / COMPRESS_RATIO;
        if g == 0 { 1 } else { g as i32 }
    }
}

/// Free-list allocator for 64-group IndexPool pages (shared across all 12 DSA layers).
#[derive(Debug)]
pub struct KpoolAllocator {
    total_pages: usize,
    free_pages: Vec<i32>,
    requests: BTreeMap<u64, ReqKpoolState>,
}

impl KpoolAllocator {
    pub fn new(total_pages: usize) -> Self {
        let free_pages = (0..total_pages as i32).rev().collect();
        Self { total_pages, free_pages, requests: BTreeMap::new() }
    }

    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }

    pub fn total_pages(&self) -> usize {
        self.total_pages
    }

    pub fn ensure_capacity(&mut self, req_id: u64, new_total_tokens: usize) -> Result<&ReqKpoolState> {
        let needed_groups = new_total_tokens.div_ceil(COMPRESS_RATIO);
        let needed_pages = needed_groups.div_ceil(POOL_PAGE_GROUPS);
        let entry = self.requests.entry(req_id).or_insert_with(ReqKpoolState::new);
        while entry.group_pages.len() < needed_pages {
            let page = self
                .free_pages
                .pop()
                .ok_or_else(|| Error::new("kpool: out of 64-group pages"))?;
            entry.group_pages.push(page);
        }
        Ok(entry)
    }

    pub fn get(&self, req_id: u64) -> Option<&ReqKpoolState> {
        self.requests.get(&req_id)
    }

    pub fn get_mut(&mut self, req_id: u64) -> Option<&mut ReqKpoolState> {
        self.requests.get_mut(&req_id)
    }

    pub fn release(&mut self, req_id: u64) {
        if let Some(state) = self.requests.remove(&req_id) {
            self.free_pages.extend(state.group_pages);
        }
    }

    /// Total device bytes needed across all 12 DSA layers (11 trunk + 1 MTP).
    pub const fn device_bytes(total_pages: usize) -> usize {
        DSA_LAYERS * total_pages * PAGE_BYTES_TOTAL
    }
}

/// Device weight addresses for one Compressed Indexer layer (`self_attn.indexer.*`).
#[derive(Debug, Clone, Copy)]
pub struct KpoolLayerWeights {
    /// BF16 `[4096, 1536]`.
    pub wq_b: u64,
    /// BF16 `[128, 4096]`.
    pub wk: u64,
    /// BF16 `[32, 4096]` (computed with FP32 output!).
    pub weights_proj: u64,
    /// BF16 `[128]`.
    pub k_norm_weight: u64,
    /// BF16 `[128]`.
    pub k_norm_bias: u64,
    /// BF16 `[128, 4096]`.
    pub compress_gate: u64,
    /// F32 `[4, 128]` promoted from BF16 `index_kpool_compress_ape [4, 128]`.
    pub compress_ape_f32: u64,
}

/// Suffixes retained for every DSA layer's compressed indexer (layers in `FULL_LAYERS` + Layer 45).
pub const KPOOL_INDEXER_SUFFIXES: [&str; 7] = [
    "self_attn.indexer.wq_b.weight",
    "self_attn.indexer.wk.weight",
    "self_attn.indexer.weights_proj.weight",
    "self_attn.indexer.k_norm.weight",
    "self_attn.indexer.k_norm.bias",
    "self_attn.indexer.index_kpool_compress_gate",
    "self_attn.indexer.index_kpool_compress_ape",
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_contract::INDEX_TOPK_BUF;

    #[test]
    fn one_million_context_kpool_fits_under_420_mib() {
        let pages_1m = (1_048_576usize).div_ceil(POOL_PAGE_TOKENS);
        assert_eq!(pages_1m, 4096);
        assert_eq!(PAGE_BYTES_TOTAL, 8448);
        assert_eq!(INDEX_TOPK_BUF, 2176);
        assert_eq!(INDEX_TOPK_BUF % 128, 0);
        let bytes = KpoolAllocator::device_bytes(pages_1m);
        // 12 layers * 4096 pages * 8448 B = 415,236,096 B (~396 MiB)
        assert_eq!(bytes, 12 * 4096 * 8448);
        assert!(bytes < (420usize << 20));
    }

    #[test]
    fn mqa_zero_group_guard_returns_one() {
        for len in 0..4 {
            assert_eq!(ReqKpoolState::mqa_score_groups(len), 1);
        }
        assert_eq!(ReqKpoolState::mqa_score_groups(4), 1);
        assert_eq!(ReqKpoolState::mqa_score_groups(8), 2);
        assert_eq!(ReqKpoolState::mqa_score_groups(2051), 512);
    }
}
