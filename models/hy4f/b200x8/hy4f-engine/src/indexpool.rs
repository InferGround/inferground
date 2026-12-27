//! Hy4f Compressed Indexer (IndexPool) 4x dense paged group cache and 16-slot circular tail ring.
//!
//! Layout per DSA layer (12 layers: `[0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]`):
//! - Dense paged group cache: `POOL_PAGE_GROUPS = 64` groups per page (= 256 tokens/page).
//!   Each group holds 128 FP8 E4M3 bytes + 1 F32 scale = 132 bytes/group (33 B/tok/layer,
//!   396 B/tok across all 12 DSA layers -> 0.39 GiB at 1M context!).
//! - Per-request circular tail ring: `TAIL_RING_SLOTS = 16` uncommitted token keys (`[128]` BF16)
//!   so DFly2 block-6 draft rejection never overwrites uncommitted tokens belonging to the
//!   current incomplete 4-token group.

use std::collections::BTreeMap;

use crate::{Error, Result};

pub const DSA_LAYERS: usize = crate::hy4f_contract::FULL_LAYERS.len();
pub const COMPRESS_RATIO: usize = crate::hy4f_contract::INDEX_COMPRESS_RATIO as usize;
pub const POOL_PAGE_GROUPS: usize = 64;
pub const POOL_PAGE_TOKENS: usize = POOL_PAGE_GROUPS * COMPRESS_RATIO;
pub const TAIL_RING_SLOTS: usize = 16;
pub const GROUP_BYTES_FP8: usize = 128;
pub const GROUP_BYTES_SCALE: usize = 4;
pub const GROUP_BYTES_TOTAL: usize = GROUP_BYTES_FP8 + GROUP_BYTES_SCALE;

/// Per-request IndexPool group page table and circular tail-ring cursor.
#[derive(Debug, Clone, Default)]
pub struct ReqIndexPoolState {
    /// Physical group page IDs (`page_id` indexes `[num_pages, 64, 128]` FP8 & `[num_pages, 64]` F32).
    pub group_pages: Vec<i32>,
    /// Number of committed tokens in this request (`committed_groups = committed_tokens / 4`).
    pub committed_tokens: usize,
    /// Circular tail ring token positions (`tail_pos[pos % 16] == pos` for uncommitted tokens).
    pub tail_positions: [i32; TAIL_RING_SLOTS],
}

impl ReqIndexPoolState {
    pub fn new() -> Self {
        Self { group_pages: Vec::new(), committed_tokens: 0, tail_positions: [-1; TAIL_RING_SLOTS] }
    }

    #[inline]
    pub fn committed_groups(&self) -> usize {
        self.committed_tokens / COMPRESS_RATIO
    }

    /// Physical group slot for logical group `g` (`0 <= g < group_pages.len() * 64`).
    pub fn group_physical_slot(&self, g: usize) -> Result<i32> {
        let page = g / POOL_PAGE_GROUPS;
        let off = g % POOL_PAGE_GROUPS;
        let phys_page = *self
            .group_pages
            .get(page)
            .ok_or_else(|| Error::new(format!("indexpool: logical group {g} outside allocated pages")))?;
        Ok(phys_page * (POOL_PAGE_GROUPS as i32) + off as i32)
    }

    /// Tail ring slot index `0..16` for token at logical position `pos`.
    #[inline]
    pub fn tail_slot(pos: usize) -> usize {
        pos % TAIL_RING_SLOTS
    }

    /// DeepGEMM `score_lengths` guard: when `pos < 4` (`upper = 0`), pass `1` to DeepGEMM to
    /// avoid zero-length undefined behavior; `select_expand_2048` ignores scores when `pos < 2048`.
    #[inline]
    pub fn deepgemm_score_groups(pos: usize) -> i32 {
        let upper = pos / COMPRESS_RATIO;
        if upper == 0 { 1 } else { upper as i32 }
    }
}

/// Free-list allocator for 64-group IndexPool pages (shared across all 12 DSA layers).
#[derive(Debug)]
pub struct IndexPoolAllocator {
    total_pages: usize,
    free_pages: Vec<i32>,
    requests: BTreeMap<u64, ReqIndexPoolState>,
}

impl IndexPoolAllocator {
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

    /// Ensure `req_id` has enough 64-group pages to hold tokens up to `new_total_tokens`.
    pub fn ensure_capacity(&mut self, req_id: u64, new_total_tokens: usize) -> Result<&ReqIndexPoolState> {
        let needed_groups = new_total_tokens.div_ceil(COMPRESS_RATIO);
        let needed_pages = needed_groups.div_ceil(POOL_PAGE_GROUPS);
        let entry = self.requests.entry(req_id).or_insert_with(ReqIndexPoolState::new);
        while entry.group_pages.len() < needed_pages {
            let page = self
                .free_pages
                .pop()
                .ok_or_else(|| Error::new("indexpool: out of 64-group pages"))?;
            entry.group_pages.push(page);
        }
        Ok(entry)
    }

    pub fn get(&self, req_id: u64) -> Option<&ReqIndexPoolState> {
        self.requests.get(&req_id)
    }

    pub fn get_mut(&mut self, req_id: u64) -> Option<&mut ReqIndexPoolState> {
        self.requests.get_mut(&req_id)
    }

    pub fn release(&mut self, req_id: u64) {
        if let Some(state) = self.requests.remove(&req_id) {
            self.free_pages.extend(state.group_pages);
        }
    }

    /// Total device bytes needed across all 12 DSA layers for `total_pages` 64-group pages.
    pub fn device_bytes(total_pages: usize) -> usize {
        DSA_LAYERS * total_pages * POOL_PAGE_GROUPS * GROUP_BYTES_TOTAL
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_million_context_indexpool_fits_under_420_mib() {
        let pages_1m = (1_048_576usize).div_ceil(POOL_PAGE_TOKENS);
        assert_eq!(pages_1m, 4096);
        let bytes = IndexPoolAllocator::device_bytes(pages_1m);
        // 12 layers * 262,144 groups * 132 B = 415,236,096 B (~396 MiB)
        assert_eq!(bytes, 12 * 262_144 * 132);
        assert!(bytes < 420 << 20);
    }

    #[test]
    fn deepgemm_zero_group_guard_returns_one() {
        for pos in 0..4 {
            assert_eq!(ReqIndexPoolState::deepgemm_score_groups(pos), 1);
        }
        assert_eq!(ReqIndexPoolState::deepgemm_score_groups(4), 1);
        assert_eq!(ReqIndexPoolState::deepgemm_score_groups(8), 2);
    }
}
