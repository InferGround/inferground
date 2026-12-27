//! Hy4f Sliding-Window Attention (SWA, 30 layers, 64H, window=512) 576-slot circular ring
//! buffer allocator.
//!
//! Instead of allocating 1M-token paged KV across 30 SWA layers (~17.3 GiB/req), every active
//! request receives exactly 9 x 64-token pages = 576 raw576 FP8 slots per SWA layer
//! (`30 * 576 * 576 B = 9.95 MiB/req`, a >1000x memory reduction at 1M context!).
//! The 64-slot margin (`576 - 512 = 64`) guarantees DFly2 block-6 draft/verify never overwrites
//! any committed token in the active 512-token causal window.

use std::collections::BTreeMap;

use hy4f_kernels::swa_ring::{PAGE_TOKENS, SWA_RING_PAGES, SWA_RING_SLOTS, SWA_WINDOW};

use crate::{Error, Result};

/// Number of SWA layers in Hy4f (`42 - 12 = 30`).
pub const SWA_LAYERS: usize = (crate::hy4f_contract::LAYERS as usize) - crate::hy4f_contract::FULL_LAYERS.len();
/// Raw FP8 KV bytes per token (`512 latent + 64 rope = 576 B`).
pub const RAW576_BYTES: usize = 576;

/// Per-request ring page allocation (9 contiguous or scattered 64-token physical pages).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReqSwaRing {
    pub pages: [i32; SWA_RING_PAGES],
    pub committed_tokens: usize,
}

impl ReqSwaRing {
    #[inline]
    pub fn write_slot(&self, logical_pos: i32) -> i32 {
        hy4f_kernels::swa_ring::ring_physical_slot_host(&self.pages, logical_pos)
    }

    #[inline]
    pub fn window_indices(&self, logical_pos: i32) -> [i32; SWA_WINDOW] {
        hy4f_kernels::swa_ring::swa_window_indices_host(&self.pages, logical_pos)
    }
}

/// Free-list allocator of 576-slot SWA rings (`max_concurrent_reqs * 9` pages total).
#[derive(Debug)]
pub struct SwaRingAllocator {
    max_requests: usize,
    free_rings: Vec<[i32; SWA_RING_PAGES]>,
    active: BTreeMap<u64, ReqSwaRing>,
}

impl SwaRingAllocator {
    pub fn new(max_requests: usize) -> Self {
        let mut free_rings = Vec::with_capacity(max_requests);
        for req_slot in (0..max_requests).rev() {
            let base = (req_slot * SWA_RING_PAGES) as i32;
            let mut pages = [0i32; SWA_RING_PAGES];
            for (i, p) in pages.iter_mut().enumerate() {
                *p = base + i as i32;
            }
            free_rings.push(pages);
        }
        Self { max_requests, free_rings, active: BTreeMap::new() }
    }

    pub fn acquire(&mut self, req_id: u64) -> Result<ReqSwaRing> {
        if let Some(&existing) = self.active.get(&req_id) {
            return Ok(existing);
        }
        let pages = self
            .free_rings
            .pop()
            .ok_or_else(|| Error::new(format!("swa_ring: capacity of {} active requests exhausted", self.max_requests)))?;
        let ring = ReqSwaRing { pages, committed_tokens: 0 };
        self.active.insert(req_id, ring);
        Ok(ring)
    }

    pub fn get(&self, req_id: u64) -> Option<&ReqSwaRing> {
        self.active.get(&req_id)
    }

    pub fn commit(&mut self, req_id: u64, new_committed_tokens: usize) -> Result<()> {
        let ring = self
            .active
            .get_mut(&req_id)
            .ok_or_else(|| Error::new(format!("swa_ring: unknown request {req_id}")))?;
        ring.committed_tokens = new_committed_tokens;
        Ok(())
    }

    pub fn release(&mut self, req_id: u64) {
        if let Some(ring) = self.active.remove(&req_id) {
            self.free_rings.push(ring.pages);
        }
    }

    /// Total FP8 raw576 device bytes across all 30 SWA layers for `max_requests` rings.
    pub fn device_bytes_fp8(max_requests: usize) -> usize {
        SWA_LAYERS * max_requests * SWA_RING_SLOTS * RAW576_BYTES
    }

    /// Total 64-token pages per SWA layer.
    pub fn total_pages_per_layer(&self) -> usize {
        self.max_requests * SWA_RING_PAGES
    }

    /// Total slots per SWA layer (`total_pages_per_layer * 64`).
    pub fn total_slots_per_layer(&self) -> usize {
        self.total_pages_per_layer() * PAGE_TOKENS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swa_ring_memory_is_under_10_mib_per_request() {
        let per_req = SwaRingAllocator::device_bytes_fp8(1);
        assert_eq!(per_req, 30 * 576 * 576);
        assert!(per_req < 10 << 20);
        // 256 concurrent requests across all 30 SWA layers: ~2.43 GiB total!
        let c256 = SwaRingAllocator::device_bytes_fp8(256);
        assert!(c256 < (3u64 << 30) as usize);
    }

    #[test]
    fn acquire_and_release_recycles_rings_cleanly() {
        let mut alloc = SwaRingAllocator::new(2);
        let r1 = alloc.acquire(100).unwrap();
        let r2 = alloc.acquire(200).unwrap();
        assert_ne!(r1.pages[0], r2.pages[0]);
        assert!(alloc.acquire(300).is_err());
        alloc.release(100);
        let r3 = alloc.acquire(300).unwrap();
        assert_eq!(r3.pages, r1.pages);
    }
}
