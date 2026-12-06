//! The KV arena of a long-context tier (host only).
//!
//! The engine addresses a slot's KV pages as `slot * pages_per_slot + page` in every paged
//! buffer (each source layer's main pages and index-K pages): block tables, the prefill
//! writers' direct views, seed copies and slot clears all rely on it. Instead of changing those
//! addresses, every paged buffer keeps its full contiguous range as *virtual* memory, and
//! physical memory is one pool of fixed-size chunks created at start-up from the free device
//! memory. A slot maps the chunks its pages touch as its request grows and gives them back
//! after it retires, so kernels, block tables and CUDA graphs see exactly the addresses of the
//! static layout.
//!
//! Page strides (114,048, 36,864, 18,432 bytes) do not divide the 2 MiB allocation granularity,
//! so neighbouring slots share the chunk on their boundary. Chunks are reference counted per
//! position: mapped when the first slot needs them, unmapped (after a device synchronisation)
//! only when the pool runs short and no slot needs them. The scheduler's account
//! ([`crate::decode40::decode_scheduler::KvBudget::need`]) counts one extra chunk per buffer
//! for that sharing, so the mapping never exceeds it and [`KvArena::grow`] cannot fail for an
//! admitted request.

use crate::layer0::Buffer;

/// One paged buffer: a contiguous virtual range of `slots * pages_per_slot * page_bytes`.
struct Region {
    base: usize,
    bytes: usize,
    page_bytes: usize,
    /// Physical chunk mapped at each chunk position of the range.
    mapped: Vec<Option<u64>>,
    /// Slots whose pages touch each chunk position.
    refs: Vec<u32>,
}

pub(crate) struct KvArena {
    chunk: usize,
    pages_per_slot: usize,
    slots: usize,
    free: Vec<u64>,
    chunks: usize,
    regions: Vec<Region>,
    /// Pages mapped for each slot (the same in every region).
    slot_pages: Vec<usize>,
    /// Chunk positions no slot references any more but still mapped: reclaimed in one batch
    /// (behind one device synchronisation) when the pool runs short.
    idle: Vec<(usize, usize)>,
    device: imp::Device,
}

impl KvArena {
    /// Creates `chunks` physical chunks of `chunk_bytes` (a multiple of the device's
    /// allocation granularity) for `slots` slots of `pages_per_slot` pages.
    pub(crate) fn new(chunk_bytes: usize, chunks: usize, slots: usize, pages_per_slot: usize) -> Result<Self, String> {
        let device = imp::Device::current()?;
        let granularity = device.granularity()?;
        if chunk_bytes == 0 || !chunk_bytes.is_multiple_of(granularity) || chunks == 0 || slots == 0 || pages_per_slot == 0 {
            return Err(format!("KV arena: chunk {chunk_bytes} B (granularity {granularity}), {chunks} chunks, {slots} slots, {pages_per_slot} pages"));
        }
        let mut free = Vec::with_capacity(chunks);
        for _ in 0..chunks {
            free.push(device.create(chunk_bytes)?);
        }
        Ok(Self {
            chunk: chunk_bytes, pages_per_slot, slots, free, chunks, regions: Vec::new(),
            slot_pages: vec![0; slots], idle: Vec::new(), device,
        })
    }

    /// The device's allocation granularity.
    pub(crate) fn granularity() -> Result<usize, String> {
        imp::Device::current()?.granularity()
    }

    pub(crate) fn chunk_bytes(&self) -> usize {
        self.chunk
    }

    pub(crate) fn chunks(&self) -> usize {
        self.chunks
    }

    /// Reserves one paged buffer of `page_bytes` per page and returns its device view of
    /// `shape` (whose bytes must be the whole range). Nothing is mapped yet.
    pub(crate) fn reserve(&mut self, page_bytes: usize, shape: &[usize], dtype: i32) -> Result<Buffer, String> {
        let bytes = self.slots * self.pages_per_slot * page_bytes;
        let view = shape.iter().product::<usize>() * crate::layer0::element_size(dtype);
        if view != bytes {
            return Err(format!("KV arena: a {shape:?} view is {view} B, the range {bytes} B"));
        }
        let positions = bytes.div_ceil(self.chunk);
        let base = self.device.reserve(positions * self.chunk, self.chunk)?;
        self.regions.push(Region { base, bytes, page_bytes, mapped: vec![None; positions], refs: vec![0; positions] });
        Ok(Buffer::external_device(base as *mut core::ffi::c_void, shape, dtype))
    }

    /// Bytes of one page in every reserved buffer (the scheduler's account).
    pub(crate) fn page_bytes(&self) -> Vec<usize> {
        self.regions.iter().map(|region| region.page_bytes).collect()
    }

    fn span(&self, region: &Region, slot: usize, pages: usize) -> std::ops::Range<usize> {
        let start = slot * self.pages_per_slot * region.page_bytes;
        let end = (start + pages * region.page_bytes).min(region.bytes);
        if pages == 0 { start / self.chunk..start / self.chunk } else { start / self.chunk..end.div_ceil(self.chunk) }
    }

    /// Maps `slot`'s first `pages` pages in every buffer (no-op for pages already mapped).
    /// Newly mapped chunks are zeroed, as the static layout's buffers start zeroed.
    ///
    /// Each new chunk is mapped on its own (`cuMemMap` takes one physical handle), but the access
    /// rights and the clear go once over every contiguous run of newly mapped chunks: the access
    /// call is the expensive one, a median of 0.13 ms but with a tail of tens of milliseconds
    /// blocked in the driver, and a rank's first 1M-token request made 2,132 of them, 9.1 of its
    /// 10.6 extra seconds. A run's access call covers several mappings, which the
    /// driver allows for a fully mapped range.
    pub(crate) fn grow(&mut self, slot: usize, pages: usize) -> Result<(), String> {
        let pages = pages.min(self.pages_per_slot);
        let have = self.slot_pages[slot];
        if pages <= have {
            return Ok(());
        }
        for index in 0..self.regions.len() {
            let old = self.span(&self.regions[index], slot, have);
            let new = self.span(&self.regions[index], slot, pages);
            let mut fresh = Vec::new();
            for position in new.start.max(old.end)..new.end {
                if self.regions[index].refs[position] == 0 && self.regions[index].mapped[position].is_none() {
                    let handle = self.take_chunk()?;
                    let address = self.regions[index].base + position * self.chunk;
                    self.device.map(address, self.chunk, handle)?;
                    self.regions[index].mapped[position] = Some(handle);
                    fresh.push(position);
                } else if self.regions[index].refs[position] == 0 {
                    self.idle.retain(|&item| item != (index, position));
                }
                self.regions[index].refs[position] += 1;
            }
            for (start, end) in contiguous_runs(&fresh) {
                let address = self.regions[index].base + start * self.chunk;
                let bytes = (end - start) * self.chunk;
                self.device.set_access(address, bytes)?;
                crate::cudamem::memset(address as *mut core::ffi::c_void, 0, bytes)?;
            }
        }
        self.slot_pages[slot] = pages;
        Ok(())
    }

    /// Gives back `slot`'s chunks once its request has retired. They stay mapped until the
    /// pool runs short (a slot that takes the same positions again reuses them).
    pub(crate) fn release(&mut self, slot: usize) {
        let pages = std::mem::take(&mut self.slot_pages[slot]);
        for index in 0..self.regions.len() {
            for position in self.span(&self.regions[index], slot, pages) {
                let refs = &mut self.regions[index].refs[position];
                *refs -= 1;
                if *refs == 0 {
                    self.idle.push((index, position));
                }
            }
        }
    }

    fn take_chunk(&mut self) -> Result<u64, String> {
        if self.free.is_empty() && !self.idle.is_empty() {
            // The idle chunks may still be read by kernels in flight for their last request.
            crate::cudamem::device_sync()?;
            for (index, position) in std::mem::take(&mut self.idle) {
                let region = &mut self.regions[index];
                if let Some(handle) = region.mapped[position].take() {
                    self.device.unmap(region.base + position * self.chunk, self.chunk)?;
                    self.free.push(handle);
                }
            }
        }
        self.free.pop().ok_or_else(|| "KV arena exhausted: the scheduler admitted more than the pool".into())
    }

}

/// The ascending `positions` as half-open runs of consecutive positions.
fn contiguous_runs(positions: &[usize]) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &position in positions {
        match runs.last_mut() {
            Some((_, end)) if *end == position => *end += 1,
            _ => runs.push((position, position + 1)),
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::contiguous_runs;

    #[test]
    fn newly_mapped_chunks_get_one_access_call_per_contiguous_run() {
        assert!(contiguous_runs(&[]).is_empty());
        assert_eq!(contiguous_runs(&[7]), [(7, 8)]);
        assert_eq!(contiguous_runs(&[3, 4, 5, 6]), [(3, 7)]);
        assert_eq!(contiguous_runs(&[0, 1, 3, 4, 9]), [(0, 2), (3, 5), (9, 10)]);
    }
}

#[cfg(feature = "cuda-mem")]
mod imp {
    use core::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Location {
        kind: u32,
        id: i32,
    }

    #[repr(C)]
    struct AllocationProp {
        kind: u32,
        requested_handle_types: u32,
        location: Location,
        win32_handle_meta_data: *mut c_void,
        compression_type: u8,
        gpu_direct_rdma_capable: u8,
        usage: u16,
        reserved: [u8; 4],
    }

    #[repr(C)]
    struct AccessDesc {
        location: Location,
        flags: u32,
    }

    const ALLOCATION_TYPE_PINNED: u32 = 1;
    const LOCATION_TYPE_DEVICE: u32 = 1;
    const ACCESS_READ_WRITE: u32 = 3;
    const GRANULARITY_MINIMUM: u32 = 0;

    extern "C" {
        fn cudaGetDevice(device: *mut i32) -> i32;
        fn cuMemGetAllocationGranularity(granularity: *mut usize, prop: *const AllocationProp, option: u32) -> i32;
        fn cuMemCreate(handle: *mut u64, size: usize, prop: *const AllocationProp, flags: u64) -> i32;
        fn cuMemAddressReserve(ptr: *mut u64, size: usize, alignment: usize, addr: u64, flags: u64) -> i32;
        fn cuMemMap(ptr: u64, size: usize, offset: usize, handle: u64, flags: u64) -> i32;
        fn cuMemUnmap(ptr: u64, size: usize) -> i32;
        fn cuMemSetAccess(ptr: u64, size: usize, desc: *const AccessDesc, count: usize) -> i32;
    }

    fn check(what: &str, code: i32) -> Result<(), String> {
        if code == 0 { Ok(()) } else { Err(format!("KV arena: {what} failed ({code})")) }
    }

    pub(super) struct Device {
        id: i32,
    }

    impl Device {
        pub(super) fn current() -> Result<Self, String> {
            let mut id = 0;
            check("cudaGetDevice", unsafe { cudaGetDevice(&mut id) })?;
            Ok(Self { id })
        }

        fn prop(&self) -> AllocationProp {
            AllocationProp {
                kind: ALLOCATION_TYPE_PINNED, requested_handle_types: 0,
                location: Location { kind: LOCATION_TYPE_DEVICE, id: self.id },
                win32_handle_meta_data: core::ptr::null_mut(),
                compression_type: 0, gpu_direct_rdma_capable: 0, usage: 0, reserved: [0; 4],
            }
        }

        pub(super) fn granularity(&self) -> Result<usize, String> {
            let mut granularity = 0;
            // SAFETY: the property struct follows CUmemAllocationProp and lives across the call.
            check("cuMemGetAllocationGranularity", unsafe {
                cuMemGetAllocationGranularity(&mut granularity, &self.prop(), GRANULARITY_MINIMUM)
            })?;
            Ok(granularity)
        }

        pub(super) fn create(&self, bytes: usize) -> Result<u64, String> {
            let mut handle = 0;
            // SAFETY: as above; the handle is owned by the arena for the process's life.
            check("cuMemCreate", unsafe { cuMemCreate(&mut handle, bytes, &self.prop(), 0) })?;
            Ok(handle)
        }

        pub(super) fn reserve(&self, bytes: usize, alignment: usize) -> Result<usize, String> {
            let mut base = 0;
            // SAFETY: reserves virtual address space only; the arena never frees it.
            check("cuMemAddressReserve", unsafe { cuMemAddressReserve(&mut base, bytes, alignment, 0, 0) })?;
            Ok(base as usize)
        }

        pub(super) fn map(&self, address: usize, bytes: usize, handle: u64) -> Result<(), String> {
            // SAFETY: `address..address + bytes` is an unmapped, chunk-aligned part of a range
            // this arena reserved, and `handle` is a free chunk of exactly `bytes`.
            check("cuMemMap", unsafe { cuMemMap(address as u64, bytes, 0, handle, 0) })
        }

        /// Read-write access for this device over `address..address + bytes`, a range of
        /// chunks `map` has just mapped (one call may cover several mappings).
        pub(super) fn set_access(&self, address: usize, bytes: usize) -> Result<(), String> {
            let access = AccessDesc { location: Location { kind: LOCATION_TYPE_DEVICE, id: self.id }, flags: ACCESS_READ_WRITE };
            // SAFETY: the range is fully mapped (every chunk of it went through `map`).
            check("cuMemSetAccess", unsafe { cuMemSetAccess(address as u64, bytes, &access, 1) })
        }

        pub(super) fn unmap(&self, address: usize, bytes: usize) -> Result<(), String> {
            // SAFETY: the range was mapped by `map` and the device has been synchronised.
            check("cuMemUnmap", unsafe { cuMemUnmap(address as u64, bytes) })
        }
    }
}

#[cfg(not(feature = "cuda-mem"))]
mod imp {
    const REFUSED: &str = "The KV arena requires a cuda-mem build";

    pub(super) struct Device;

    impl Device {
        pub(super) fn current() -> Result<Self, String> {
            Err(REFUSED.into())
        }
        pub(super) fn granularity(&self) -> Result<usize, String> {
            Err(REFUSED.into())
        }
        pub(super) fn create(&self, _bytes: usize) -> Result<u64, String> {
            Err(REFUSED.into())
        }
        pub(super) fn reserve(&self, _bytes: usize, _alignment: usize) -> Result<usize, String> {
            Err(REFUSED.into())
        }
        pub(super) fn map(&self, _address: usize, _bytes: usize, _handle: u64) -> Result<(), String> {
            Err(REFUSED.into())
        }
        pub(super) fn set_access(&self, _address: usize, _bytes: usize) -> Result<(), String> {
            Err(REFUSED.into())
        }
        pub(super) fn unmap(&self, _address: usize, _bytes: usize) -> Result<(), String> {
            Err(REFUSED.into())
        }
    }
}
