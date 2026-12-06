// Copyright 2023-2026 SGLang Team
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Ported from sglang `python/sglang/srt/mem_cache/pool_host/base.py`
// (`HostKVCache` sizing, `clear`, `alloc`, `free`, `available_size`) at
// v0.5.22 (commit baa9befa381511cd4d56f83980951e5a45fffc6d). Python -> Rust;
// see UPSTREAM.md.

//! Host-tier slot bookkeeping: which host token slots are free.
//!
//! Slots are token-granular but always handed out in whole pages, so a page's
//! slots stay contiguous and page-aligned (the free list starts as `0..size`
//! and every free returns page-multiples). The pinned buffer itself belongs
//! to the backend; this type only tracks indices.

use parking_lot::Mutex;

use crate::radix::tensor::{Device, Kind, Tensor};

/// Host pool sizing (upstream `HostKVCache.__init__`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostPoolGeometry {
    /// Token slots per page.
    pub page_size: usize,
    /// Pages in the pool.
    pub page_num: usize,
    /// Token slots in the pool (`page_num * page_size`).
    pub size: usize,
    /// Bytes one token slot occupies across all layers of the pool.
    pub size_per_token: usize,
}

impl HostPoolGeometry {
    /// Size the pool from a byte budget (`--kv-host-cache-size`), or, when
    /// `host_bytes == 0`, from `device_capacity_tokens * host_to_device_ratio`.
    ///
    /// Upstream rounds `size // page_size` down and adds one page, so the pool
    /// always holds at least one page more than the floor.
    pub fn new(
        host_bytes: u64,
        size_per_token: usize,
        page_size: usize,
        device_capacity_tokens: usize,
        host_to_device_ratio: f64,
    ) -> Self {
        assert!(page_size > 0 && size_per_token > 0);
        let size = if host_bytes > 0 {
            (host_bytes / size_per_token as u64) as usize
        } else {
            (device_capacity_tokens as f64 * host_to_device_ratio) as usize
        };
        let page_num = size / page_size + 1;
        HostPoolGeometry {
            page_size,
            page_num,
            size: page_num * page_size,
            size_per_token,
        }
    }

    /// A pool of exactly `page_num` pages. `size_per_token == 0` describes a
    /// logical anchor (upstream `LogicalHostPool`): it owns page indices that
    /// side pools ride, but no bytes. Size such a pool with
    /// `pages_for_budget` over the bytes of every pool that rides it.
    pub fn from_pages(page_num: usize, page_size: usize, size_per_token: usize) -> Self {
        assert!(page_size > 0 && page_num > 0);
        HostPoolGeometry {
            page_size,
            page_num,
            size: page_num * page_size,
            size_per_token,
        }
    }

    /// Pages a byte budget buys when one page costs `bytes_per_page` across
    /// every pool sharing the page index space.
    pub fn pages_for_budget(host_bytes: u64, bytes_per_page: u64) -> usize {
        assert!(bytes_per_page > 0, "a page must cost bytes in some pool");
        (host_bytes / bytes_per_page) as usize
    }

    /// Bytes of pinned memory the pool needs.
    pub fn host_bytes(&self) -> u64 {
        self.size as u64 * self.size_per_token as u64
    }
}

struct SlotState {
    /// Free slots in allocation order; `free_slots[head..]` are live.
    free_slots: Vec<u32>,
    head: usize,
    /// Freed chunks kept aside and merged lazily on demand.
    release_slots: Vec<Vec<u32>>,
    num_release_slots: usize,
    /// `slot_used[k]`: slot k is allocated (double-alloc/free detection).
    slot_used: Vec<bool>,
}

/// Errors that upstream raises as assertions.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum HostAllocError {
    #[error("requested size {need} is not a multiple of the page size {page_size}")]
    NotPageMultiple { need: usize, page_size: usize },
    #[error("double free: slots not currently allocated: {0:?}")]
    DoubleFree(Vec<u32>),
}

/// Thread-safe host slot allocator (upstream methods are `@synchronized`).
pub struct HostSlotAllocator {
    geometry: HostPoolGeometry,
    state: Mutex<SlotState>,
}

impl HostSlotAllocator {
    pub fn new(geometry: HostPoolGeometry) -> Self {
        assert!(
            geometry.size <= u32::MAX as usize + 1,
            "host slots must be addressable as u32"
        );
        let allocator = HostSlotAllocator {
            geometry,
            state: Mutex::new(SlotState {
                free_slots: Vec::new(),
                head: 0,
                release_slots: Vec::new(),
                num_release_slots: 0,
                slot_used: Vec::new(),
            }),
        };
        allocator.clear();
        allocator
    }

    pub fn geometry(&self) -> &HostPoolGeometry {
        &self.geometry
    }

    pub fn page_size(&self) -> usize {
        self.geometry.page_size
    }

    /// Reset every slot to free.
    pub fn clear(&self) {
        let mut s = self.state.lock();
        let size = self.geometry.size;
        s.free_slots = (0..size as u32).collect();
        s.head = 0;
        s.release_slots.clear();
        s.num_release_slots = 0;
        s.slot_used = vec![false; size];
    }

    pub fn available_size(&self) -> usize {
        let s = self.state.lock();
        s.free_slots.len() - s.head + s.num_release_slots
    }

    fn merge_release_slots(s: &mut SlotState) {
        if s.num_release_slots == 0 {
            return;
        }
        let live = s.free_slots.len() - s.head;
        if live == 0 && s.release_slots.len() == 1 {
            s.free_slots = s.release_slots.pop().expect("one release chunk");
        } else {
            let mut merged = Vec::with_capacity(live + s.num_release_slots);
            merged.extend_from_slice(&s.free_slots[s.head..]);
            for chunk in s.release_slots.drain(..) {
                merged.extend(chunk);
            }
            s.free_slots = merged;
        }
        s.head = 0;
        s.release_slots.clear();
        s.num_release_slots = 0;
    }

    /// Take `need_size` slots (a page multiple); `Ok(None)` when not enough
    /// are free.
    pub fn alloc(&self, need_size: usize) -> Result<Option<Tensor>, HostAllocError> {
        let page_size = self.geometry.page_size;
        if !need_size.is_multiple_of(page_size) {
            return Err(HostAllocError::NotPageMultiple {
                need: need_size,
                page_size,
            });
        }
        let mut s = self.state.lock();
        if need_size > s.free_slots.len() - s.head + s.num_release_slots {
            return Ok(None);
        }
        if need_size > s.free_slots.len() - s.head {
            Self::merge_release_slots(&mut s);
        }
        let start = s.head;
        let selected: Vec<u32> = s.free_slots[start..start + need_size].to_vec();
        s.head += need_size;
        // Compact occasionally so the consumed prefix does not pin memory.
        if s.head > s.free_slots.len() / 2 && s.head > 4096 {
            let head = s.head;
            s.free_slots.drain(..head);
            s.head = 0;
        }
        for &slot in &selected {
            let used = &mut s.slot_used[slot as usize];
            assert!(!*used, "double alloc detected: slot {slot} already allocated");
            *used = true;
        }
        Ok(Some(Tensor::from_indices(selected, (Kind::Int64, Device::Cpu))))
    }

    /// Return slots; returns how many were freed.
    pub fn free(&self, indices: &Tensor) -> Result<usize, HostAllocError> {
        if indices.numel() == 0 {
            return Ok(0);
        }
        let slots = indices.to_vec();
        let mut s = self.state.lock();
        let not_used: Vec<u32> = slots
            .iter()
            .copied()
            .filter(|&k| !s.slot_used[k as usize])
            .collect();
        if !not_used.is_empty() {
            return Err(HostAllocError::DoubleFree(not_used));
        }
        for &k in &slots {
            s.slot_used[k as usize] = false;
        }
        s.num_release_slots += slots.len();
        s.release_slots.push(slots);
        Ok(indices.numel())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(pages: usize, page_size: usize) -> HostSlotAllocator {
        // host_bytes chosen so `size // page_size + 1 == pages`.
        let size_per_token = 8;
        let geometry = HostPoolGeometry::new(
            ((pages - 1) * page_size * size_per_token) as u64,
            size_per_token,
            page_size,
            0,
            0.0,
        );
        assert_eq!(geometry.page_num, pages);
        HostSlotAllocator::new(geometry)
    }

    #[test]
    fn geometry_matches_upstream_rounding() {
        let g = HostPoolGeometry::new(1000, 10, 16, 0, 0.0);
        // size = 100, page_num = 100 // 16 + 1 = 7, size = 112.
        assert_eq!((g.page_num, g.size), (7, 112));
        let g = HostPoolGeometry::new(0, 10, 16, 64, 2.0);
        assert_eq!((g.page_num, g.size), (9, 144));
        assert_eq!(g.host_bytes(), 1440);
    }

    #[test]
    fn logical_anchor_has_slots_but_no_bytes() {
        let pages = HostPoolGeometry::pages_for_budget(10_000, 1_000);
        let g = HostPoolGeometry::from_pages(pages, 4, 0);
        assert_eq!((g.page_num, g.size, g.host_bytes()), (10, 40, 0));
        let p = HostSlotAllocator::new(g);
        assert_eq!(p.alloc(8).unwrap().unwrap().to_vec(), (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn alloc_is_page_aligned_and_reuses_freed_pages() {
        let p = pool(4, 4);
        let a = p.alloc(8).unwrap().unwrap();
        assert_eq!(a.to_vec(), (0..8).collect::<Vec<_>>());
        let b = p.alloc(8).unwrap().unwrap();
        assert_eq!(p.available_size(), 0);
        assert!(p.alloc(4).unwrap().is_none());
        assert_eq!(p.free(&a).unwrap(), 8);
        assert_eq!(p.available_size(), 8);
        let c = p.alloc(4).unwrap().unwrap();
        assert_eq!(c.to_vec(), vec![0, 1, 2, 3]);
        assert_eq!(p.free(&b).unwrap(), 8);
        assert_eq!(p.available_size(), 12);
    }

    #[test]
    fn rejects_partial_pages_and_double_free() {
        let p = pool(2, 4);
        assert!(matches!(
            p.alloc(3),
            Err(HostAllocError::NotPageMultiple {
                need: 3,
                page_size: 4
            })
        ));
        let a = p.alloc(4).unwrap().unwrap();
        p.free(&a).unwrap();
        assert!(matches!(p.free(&a), Err(HostAllocError::DoubleFree(_))));
    }

    #[test]
    fn clear_resets_everything() {
        let p = pool(3, 2);
        let _ = p.alloc(6).unwrap().unwrap();
        p.clear();
        assert_eq!(p.available_size(), 6);
        assert_eq!(p.alloc(2).unwrap().unwrap().to_vec(), vec![0, 1]);
    }
}
