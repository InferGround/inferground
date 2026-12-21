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
//!
//! The first chunk of every buffer is the exception: [`KvArena::reserve`] maps it from a chunk
//! of its own, outside the pool (so the scheduler's account does not change), and keeps one
//! reference on it for good, so no reclaim unmaps it. Kernels read page 0 of a buffer whichever
//! slot they work for: DeepGEMM's paged MQA logits (the indexer) load every page of a KV split
//! and send the pages past a row's length to page 0, which is slot 0's first page. With slot 0
//! free and its chunks reclaimed, those loads hit an unmapped address (CUDA error 700 under a
//! long multi-turn load). The pin plays the part of vLLM's null block (block 0 of its pool,
//! never freed, the target of padded block-table entries) without moving slot 0 off the start
//! of the range.

use crate::layer0::Buffer;
use std::cell::Cell;
use std::time::Instant;

/// Host time this thread (one serving rank's) spent on KV memory work, summed since the thread
/// started: the arena's chunk mapping and reclaiming, and the prefix cache's copy submissions
/// (installs, captures, ring snapshots). The serving loop reads it around its phases
/// ([`host_cost`], [`HostCost::since`]) to log where a step's host time went.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HostCost {
    /// Chunks [`KvArena::grow`] mapped, and its time (mapping, access rights, clears and any
    /// reclaim it triggered).
    pub(crate) chunks: u64,
    pub(crate) map_ns: u64,
    /// [`KvArena::reclaim_idle`] runs that unmapped chunks, and their time (a device
    /// synchronisation, then the unmapping).
    pub(crate) reclaims: u64,
    pub(crate) reclaim_ns: u64,
    /// Copy submissions of the prefix cache: calls, entries (one per run of consecutive pages per
    /// buffer, and one per ring) and the time of building and submitting them.
    pub(crate) calls: u64,
    pub(crate) entries: u64,
    pub(crate) copy_ns: u64,
}

impl HostCost {
    const ZERO: Self = Self { chunks: 0, map_ns: 0, reclaims: 0, reclaim_ns: 0, calls: 0, entries: 0, copy_ns: 0 };

    /// What was added since the totals were `before`.
    pub(crate) fn since(self, before: Self) -> Self {
        Self {
            chunks: self.chunks.saturating_sub(before.chunks),
            map_ns: self.map_ns.saturating_sub(before.map_ns),
            reclaims: self.reclaims.saturating_sub(before.reclaims),
            reclaim_ns: self.reclaim_ns.saturating_sub(before.reclaim_ns),
            calls: self.calls.saturating_sub(before.calls),
            entries: self.entries.saturating_sub(before.entries),
            copy_ns: self.copy_ns.saturating_sub(before.copy_ns),
        }
    }

    /// The sum of two spans' costs.
    pub(crate) fn plus(self, other: Self) -> Self {
        Self {
            chunks: self.chunks + other.chunks,
            map_ns: self.map_ns + other.map_ns,
            reclaims: self.reclaims + other.reclaims,
            reclaim_ns: self.reclaim_ns + other.reclaim_ns,
            calls: self.calls + other.calls,
            entries: self.entries + other.entries,
            copy_ns: self.copy_ns + other.copy_ns,
        }
    }

    pub(crate) fn is_zero(&self) -> bool {
        *self == Self::ZERO
    }
}

thread_local! {
    static HOST_COST: Cell<HostCost> = const { Cell::new(HostCost::ZERO) };
}

/// This thread's totals so far.
pub(crate) fn host_cost() -> HostCost {
    HOST_COST.with(Cell::get)
}

/// Adds to this thread's totals.
pub(crate) fn note_host_cost(add: impl FnOnce(&mut HostCost)) {
    HOST_COST.with(|cell| {
        let mut totals = cell.get();
        add(&mut totals);
        cell.set(totals);
    });
}

fn elapsed_ns(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// The driver calls the arena makes. The CUDA implementation is `imp::Device`; the tests keep
/// the books of a device instead, so the mapping rules can be checked without one.
pub(crate) trait ChunkDevice {
    fn granularity(&self) -> Result<usize, String>;
    /// One physical chunk of `bytes`.
    fn create(&self, bytes: usize) -> Result<u64, String>;
    /// A virtual range of `bytes` aligned to `alignment`; nothing is mapped.
    fn reserve(&self, bytes: usize, alignment: usize) -> Result<usize, String>;
    fn map(&self, address: usize, bytes: usize, handle: u64) -> Result<(), String>;
    /// Read-write access over a range of chunks `map` has mapped (one call may cover several).
    fn set_access(&self, address: usize, bytes: usize) -> Result<(), String>;
    fn unmap(&self, address: usize, bytes: usize) -> Result<(), String>;
    /// Zeroes a mapped range.
    fn clear(&self, address: usize, bytes: usize) -> Result<(), String>;
    /// Waits for the device: kernels in flight may still read chunks about to be unmapped.
    fn sync(&self) -> Result<(), String>;
}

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

pub(crate) struct KvArena<D: ChunkDevice = imp::Device> {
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
    /// Whether `reserve` pins page 0 (see the module notes). Off only for the diagnostic
    /// `DS41F_KV_ARENA_PIN=0`, which brings back the unpinned arena as a negative control.
    pin: bool,
    device: D,
}

impl KvArena {
    /// Creates `chunks` physical chunks of `chunk_bytes` (a multiple of the device's
    /// allocation granularity) for `slots` slots of `pages_per_slot` pages.
    pub(crate) fn new(chunk_bytes: usize, chunks: usize, slots: usize, pages_per_slot: usize) -> Result<Self, String> {
        let pin = std::env::var("DS41F_KV_ARENA_PIN").as_deref() != Ok("0");
        Self::with_device(imp::Device::current()?, chunk_bytes, chunks, slots, pages_per_slot, pin)
    }

    /// The device's allocation granularity.
    pub(crate) fn granularity() -> Result<usize, String> {
        imp::Device::current()?.granularity()
    }
}

impl<D: ChunkDevice> KvArena<D> {
    fn with_device(device: D, chunk_bytes: usize, chunks: usize, slots: usize, pages_per_slot: usize, pin: bool) -> Result<Self, String> {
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
            slot_pages: vec![0; slots], idle: Vec::new(), pin, device,
        })
    }

    pub(crate) fn chunk_bytes(&self) -> usize {
        self.chunk
    }

    pub(crate) fn chunks(&self) -> usize {
        self.chunks
    }

    /// Reserves one paged buffer of `page_bytes` per page and returns its device view of
    /// `shape` (whose bytes must be the whole range). Only the first chunk is mapped, for good
    /// (see the module notes); slots map the rest as they grow.
    pub(crate) fn reserve(&mut self, page_bytes: usize, shape: &[usize], dtype: i32) -> Result<Buffer, String> {
        let bytes = self.slots * self.pages_per_slot * page_bytes;
        let view = shape.iter().product::<usize>() * crate::layer0::element_size(dtype);
        if bytes == 0 || view != bytes {
            return Err(format!("KV arena: a {shape:?} view is {view} B, the range {bytes} B"));
        }
        if page_bytes > self.chunk {
            // The pin below covers page 0 only if the page fits in the first chunk.
            return Err(format!("KV arena: a {page_bytes} B page is larger than a {} B chunk", self.chunk));
        }
        let positions = bytes.div_ceil(self.chunk);
        let base = self.device.reserve(positions * self.chunk, self.chunk)?;
        let mut region = Region { base, bytes, page_bytes, mapped: vec![None; positions], refs: vec![0; positions] };
        if self.pin {
            // Page 0 is where kernels send padded page lookups: its chunk comes from outside the
            // pool and holds a reference no slot releases, so `release` never makes it idle.
            let pinned = self.device.create(self.chunk)?;
            self.device.map(base, self.chunk, pinned)?;
            self.device.set_access(base, self.chunk)?;
            self.device.clear(base, self.chunk)?;
            region.mapped[0] = Some(pinned);
            region.refs[0] = 1;
        }
        // The range, so a device fault's address can be placed in a buffer and a chunk.
        eprintln!("DS41F-KV-ARENA-REGION index={} base={base:#x} bytes={bytes} page_bytes={page_bytes} chunks={positions} \
                   pinned={}", self.regions.len(), u8::from(self.pin));
        self.regions.push(region);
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
        let started = Instant::now();
        let mut mapped = 0u64;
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
                    mapped += 1;
                } else if self.regions[index].refs[position] == 0 {
                    self.idle.retain(|&item| item != (index, position));
                }
                self.regions[index].refs[position] += 1;
            }
            for (start, end) in contiguous_runs(&fresh) {
                let address = self.regions[index].base + start * self.chunk;
                let bytes = (end - start) * self.chunk;
                self.device.set_access(address, bytes)?;
                self.device.clear(address, bytes)?;
            }
        }
        self.slot_pages[slot] = pages;
        note_host_cost(|cost| {
            cost.chunks += mapped;
            cost.map_ns += elapsed_ns(started);
        });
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
        if self.free.is_empty() {
            self.reclaim_idle()?;
        }
        self.free.pop().ok_or_else(|| "KV arena exhausted: the scheduler admitted more than the pool".into())
    }

    /// Unmaps every idle chunk into the free pool, behind one device synchronisation. The pool
    /// does this when it runs short; the diagnostic `DS41F_KV_ARENA_EAGER_RECLAIM=1` does it before
    /// every step, so a free slot's chunks are gone at the next step instead of whenever the pool
    /// happens to run dry.
    pub(crate) fn reclaim_idle(&mut self) -> Result<(), String> {
        if self.idle.is_empty() {
            return Ok(());
        }
        let started = Instant::now();
        // The idle chunks may still be read by kernels in flight for their last request.
        self.device.sync()?;
        for (index, position) in std::mem::take(&mut self.idle) {
            let region = &mut self.regions[index];
            if let Some(handle) = region.mapped[position].take() {
                self.device.unmap(region.base + position * self.chunk, self.chunk)?;
                self.free.push(handle);
            }
        }
        note_host_cost(|cost| {
            cost.reclaims += 1;
            cost.reclaim_ns += elapsed_ns(started);
        });
        Ok(())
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
    use super::{contiguous_runs, host_cost, note_host_cost, ChunkDevice, HostCost, KvArena};
    use ds41f_sys::abi::dtype;
    use std::cell::{Cell, RefCell};
    use std::collections::BTreeMap;

    const CHUNK: usize = 2 << 20;
    /// The interleaved index-K page stride (compact pages are smaller) and the smallest main-KV
    /// page stride of the engine.
    const INDEX_PAGE: usize = 114_048;
    const MAIN_PAGE: usize = 18_432;
    const PAGES_PER_SLOT: usize = 64;
    const SLOTS: usize = 4;

    /// A device that only keeps the books: which chunk is mapped at which address. Every call
    /// checks what the CUDA driver would refuse or fault on (mapping twice, access or a clear
    /// over an unmapped chunk, unmapping what is not mapped).
    struct Books {
        next_base: Cell<usize>,
        created: Cell<u64>,
        bases: RefCell<Vec<usize>>,
        mapped: RefCell<BTreeMap<usize, u64>>,
        unmaps: Cell<usize>,
        syncs: Cell<usize>,
        maps: Cell<usize>,
    }

    impl Books {
        fn new() -> Self {
            Self {
                next_base: Cell::new(1 << 40), created: Cell::new(0), bases: RefCell::new(Vec::new()),
                mapped: RefCell::new(BTreeMap::new()), unmaps: Cell::new(0), syncs: Cell::new(0), maps: Cell::new(0),
            }
        }

        fn is_mapped(&self, address: usize) -> bool {
            self.mapped.borrow().contains_key(&(address / CHUNK * CHUNK))
        }

        fn all_mapped(&self, address: usize, bytes: usize) -> bool {
            (address..address + bytes).step_by(CHUNK).all(|chunk| self.is_mapped(chunk))
        }

        /// Page 0 of every reserved buffer, where the indexer sends padded page lookups.
        fn assert_page_zero_mapped(&self, after: &str) {
            for &base in self.bases.borrow().iter() {
                assert!(self.all_mapped(base, INDEX_PAGE.max(MAIN_PAGE)),
                        "after {after}: page 0 of the buffer at {base:#x} is not mapped");
            }
        }
    }

    impl ChunkDevice for &Books {
        fn granularity(&self) -> Result<usize, String> {
            Ok(CHUNK)
        }
        fn create(&self, bytes: usize) -> Result<u64, String> {
            assert_eq!(bytes, CHUNK);
            self.created.set(self.created.get() + 1);
            Ok(self.created.get())
        }
        fn reserve(&self, bytes: usize, alignment: usize) -> Result<usize, String> {
            let base = self.next_base.get().next_multiple_of(alignment);
            self.next_base.set(base + bytes + CHUNK);
            self.bases.borrow_mut().push(base);
            Ok(base)
        }
        fn map(&self, address: usize, bytes: usize, handle: u64) -> Result<(), String> {
            assert_eq!((address % CHUNK, bytes), (0, CHUNK));
            assert!(self.mapped.borrow_mut().insert(address, handle).is_none(), "{address:#x} mapped twice");
            self.maps.set(self.maps.get() + 1);
            Ok(())
        }
        fn set_access(&self, address: usize, bytes: usize) -> Result<(), String> {
            assert!(self.all_mapped(address, bytes), "access over an unmapped chunk at {address:#x}");
            Ok(())
        }
        fn unmap(&self, address: usize, bytes: usize) -> Result<(), String> {
            assert_eq!(bytes, CHUNK);
            assert!(self.mapped.borrow_mut().remove(&address).is_some(), "{address:#x} unmapped twice");
            self.unmaps.set(self.unmaps.get() + 1);
            Ok(())
        }
        fn clear(&self, address: usize, bytes: usize) -> Result<(), String> {
            assert!(self.all_mapped(address, bytes), "clear over an unmapped chunk at {address:#x}");
            Ok(())
        }
        fn sync(&self) -> Result<(), String> {
            self.syncs.set(self.syncs.get() + 1);
            Ok(())
        }
    }

    fn arena(books: &Books, chunks: usize, pin: bool) -> KvArena<&Books> {
        let mut arena = KvArena::with_device(books, CHUNK, chunks, SLOTS, PAGES_PER_SLOT, pin).unwrap();
        for page in [INDEX_PAGE, MAIN_PAGE] {
            arena.reserve(page, &[SLOTS * PAGES_PER_SLOT * page], dtype::U8).unwrap();
        }
        arena
    }

    /// The failing sequence, up to the reclaim: slot 0's request retires, nobody takes slot 0,
    /// the pool runs dry and slot 3's growth reclaims the idle chunks. 14 chunks fit it with the
    /// pin and without it (slot 0 then takes two more): slots 0-2 fit, slot 3 reclaims.
    fn retire_slot_0_then_reclaim(books: &Books, pin: bool) -> KvArena<&Books> {
        let mut arena = arena(books, 14, pin);
        for slot in 0..2 {
            arena.grow(slot, PAGES_PER_SLOT).unwrap();
            books.assert_page_zero_mapped("a slot grew");
        }
        arena.release(0);
        books.assert_page_zero_mapped("slot 0 retired");
        arena.grow(2, PAGES_PER_SLOT).unwrap();
        assert_eq!(books.unmaps.get(), 0, "slot 2 fits without a reclaim");
        arena.grow(3, PAGES_PER_SLOT).unwrap();
        assert!(books.unmaps.get() > 0 && books.syncs.get() == 1, "slot 3 reclaims the idle chunks behind one sync");
        assert!(!books.is_mapped(books.bases.borrow()[0] + CHUNK), "the reclaim unmapped slot 0's second chunk");
        arena
    }

    #[test]
    fn newly_mapped_chunks_get_one_access_call_per_contiguous_run() {
        assert!(contiguous_runs(&[]).is_empty());
        assert_eq!(contiguous_runs(&[7]), [(7, 8)]);
        assert_eq!(contiguous_runs(&[3, 4, 5, 6]), [(3, 7)]);
        assert_eq!(contiguous_runs(&[0, 1, 3, 4, 9]), [(0, 2), (3, 5), (9, 10)]);
    }

    /// Page 0 (slot 0's first page, where padded lookups land) stays mapped through the reclaim,
    /// when slot 0 comes back and when every slot has retired.
    #[test]
    fn page_zero_stays_mapped_through_a_reclaim_while_slot_0_is_free() {
        let books = Books::new();
        let mut arena = retire_slot_0_then_reclaim(&books, true);
        books.assert_page_zero_mapped("the reclaim");
        arena.release(3);
        arena.grow(0, PAGES_PER_SLOT).unwrap();
        books.assert_page_zero_mapped("slot 0 came back");
        arena.release(0);
        arena.release(1);
        arena.release(2);
        books.assert_page_zero_mapped("every slot retired");
    }

    /// The negative control (`DS41F_KV_ARENA_PIN=0`, the arena before the pin): the same
    /// sequence leaves page 0 of the index buffer unmapped, the state the indexer's padded loads
    /// faulted on.
    #[test]
    fn without_the_pin_the_reclaim_unmaps_page_zero_while_slot_0_is_free() {
        let books = Books::new();
        let _arena = retire_slot_0_then_reclaim(&books, false);
        assert!(!books.is_mapped(books.bases.borrow()[0]), "page 0 of the index buffer is unmapped");
        assert_eq!(books.created.get(), 14, "no chunk beside the pool");
    }

    /// The eager reclaim (`DS41F_KV_ARENA_EAGER_RECLAIM=1`) unmaps a retired slot's chunks at once,
    /// pinned page 0 aside, and costs nothing (no synchronisation) when nothing is idle.
    #[test]
    fn eager_reclaim_unmaps_a_free_slot_at_once_but_not_page_zero() {
        for pin in [true, false] {
            let books = Books::new();
            let mut arena = arena(&books, 14, pin);
            arena.grow(0, PAGES_PER_SLOT).unwrap();
            arena.grow(1, PAGES_PER_SLOT).unwrap();
            arena.reclaim_idle().unwrap();
            assert_eq!((books.syncs.get(), books.unmaps.get()), (0, 0), "nothing idle, nothing to do");
            arena.release(0);
            arena.reclaim_idle().unwrap();
            assert_eq!(books.syncs.get(), 1);
            let index_base = books.bases.borrow()[0];
            assert!(!books.is_mapped(index_base + CHUNK), "slot 0's second chunk is gone");
            assert_eq!(books.is_mapped(index_base), pin, "page 0 is mapped exactly when pinned");
        }
    }

    /// The host-cost totals count the chunks a growth maps and each reclaim that unmapped
    /// something, on this thread only; a growth that maps nothing adds no chunk and no reclaim.
    #[test]
    fn host_cost_counts_mapped_chunks_and_reclaims() {
        let books = Books::new();
        let mut first = arena(&books, 14, true);
        let (maps, before) = (books.maps.get(), host_cost());
        for slot in 0..2 {
            first.grow(slot, PAGES_PER_SLOT).unwrap();
        }
        first.release(0);
        first.grow(2, PAGES_PER_SLOT).unwrap();
        first.grow(3, PAGES_PER_SLOT).unwrap();
        let cost = host_cost().since(before);
        assert_eq!(cost.chunks, (books.maps.get() - maps) as u64, "every chunk the growths mapped");
        assert_eq!(cost.reclaims, 1, "slot 3's growth reclaimed once");
        assert!(cost.map_ns >= cost.reclaim_ns, "the growth's time includes the reclaim it triggered");
        assert_eq!((cost.calls, cost.entries), (0, 0), "no copy was submitted");
        let books = Books::new();
        let mut second = arena(&books, 14, true);
        let again = host_cost();
        second.grow(1, 8).unwrap();
        let mapped = host_cost().since(again).chunks;
        second.grow(1, 8).unwrap();
        assert_eq!(host_cost().since(again).chunks, mapped, "the same pages again map nothing");
        assert_eq!(host_cost().since(again).reclaims, 0);
        let other = std::thread::spawn(host_cost).join().unwrap();
        assert!(other.is_zero(), "another thread's totals are its own");
        let mut copy = HostCost::default();
        note_host_cost(|cost| {
            cost.calls += 2;
            cost.entries += 9;
            cost.copy_ns += 5;
        });
        copy.calls = 2;
        copy.entries = 9;
        copy.copy_ns = 5;
        let latest = host_cost().since(again);
        assert_eq!((latest.calls, latest.entries, latest.copy_ns), (2, 9, 5));
        assert_eq!(copy.plus(copy).entries, 18);
    }

    /// The pinned chunks come from outside the pool, so the scheduler's account (the pool's
    /// chunk count) and the chunks slots can take are what they were.
    #[test]
    fn pinned_chunks_come_from_outside_the_pool() {
        let books = Books::new();
        let mut arena = arena(&books, 13, true);
        books.assert_page_zero_mapped("reserve");
        assert_eq!(arena.chunks(), 13);
        assert_eq!(books.created.get(), 13 + 2, "one pinned chunk per buffer beside the pool");
        // Every slot at full length maps all positions but the two pinned ones from the pool:
        // 14 positions in the index buffer and 3 in the main one, 15 from the pool of 13. The
        // first three slots take 11 of them; the last needs 4 more and finds 2.
        for slot in 0..SLOTS - 1 {
            arena.grow(slot, PAGES_PER_SLOT).unwrap();
        }
        let err = arena.grow(SLOTS - 1, PAGES_PER_SLOT).unwrap_err();
        assert!(err.contains("KV arena exhausted"), "{err}");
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

    pub(crate) struct Device {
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
    }

    impl super::ChunkDevice for Device {
        fn granularity(&self) -> Result<usize, String> {
            let mut granularity = 0;
            // SAFETY: the property struct follows CUmemAllocationProp and lives across the call.
            check("cuMemGetAllocationGranularity", unsafe {
                cuMemGetAllocationGranularity(&mut granularity, &self.prop(), GRANULARITY_MINIMUM)
            })?;
            Ok(granularity)
        }

        fn create(&self, bytes: usize) -> Result<u64, String> {
            let mut handle = 0;
            // SAFETY: as above; the handle is owned by the arena for the process's life.
            check("cuMemCreate", unsafe { cuMemCreate(&mut handle, bytes, &self.prop(), 0) })?;
            Ok(handle)
        }

        fn reserve(&self, bytes: usize, alignment: usize) -> Result<usize, String> {
            let mut base = 0;
            // SAFETY: reserves virtual address space only; the arena never frees it.
            check("cuMemAddressReserve", unsafe { cuMemAddressReserve(&mut base, bytes, alignment, 0, 0) })?;
            Ok(base as usize)
        }

        fn map(&self, address: usize, bytes: usize, handle: u64) -> Result<(), String> {
            // SAFETY: `address..address + bytes` is an unmapped, chunk-aligned part of a range
            // this arena reserved, and `handle` is a free chunk of exactly `bytes`.
            check("cuMemMap", unsafe { cuMemMap(address as u64, bytes, 0, handle, 0) })
        }

        /// Read-write access for this device over `address..address + bytes`, a range of
        /// chunks `map` has just mapped (one call may cover several mappings).
        fn set_access(&self, address: usize, bytes: usize) -> Result<(), String> {
            let access = AccessDesc { location: Location { kind: LOCATION_TYPE_DEVICE, id: self.id }, flags: ACCESS_READ_WRITE };
            // SAFETY: the range is fully mapped (every chunk of it went through `map`).
            check("cuMemSetAccess", unsafe { cuMemSetAccess(address as u64, bytes, &access, 1) })
        }

        fn unmap(&self, address: usize, bytes: usize) -> Result<(), String> {
            // SAFETY: the range was mapped by `map` and the device has been synchronised.
            check("cuMemUnmap", unsafe { cuMemUnmap(address as u64, bytes) })
        }

        fn clear(&self, address: usize, bytes: usize) -> Result<(), String> {
            crate::cudamem::memset(address as *mut c_void, 0, bytes)
        }

        fn sync(&self) -> Result<(), String> {
            crate::cudamem::device_sync()
        }
    }
}

#[cfg(not(feature = "cuda-mem"))]
mod imp {
    const REFUSED: &str = "The KV arena requires a cuda-mem build";

    pub(crate) struct Device;

    impl Device {
        pub(super) fn current() -> Result<Self, String> {
            Err(REFUSED.into())
        }
    }

    impl super::ChunkDevice for Device {
        fn granularity(&self) -> Result<usize, String> {
            Err(REFUSED.into())
        }
        fn create(&self, _bytes: usize) -> Result<u64, String> {
            Err(REFUSED.into())
        }
        fn reserve(&self, _bytes: usize, _alignment: usize) -> Result<usize, String> {
            Err(REFUSED.into())
        }
        fn map(&self, _address: usize, _bytes: usize, _handle: u64) -> Result<(), String> {
            Err(REFUSED.into())
        }
        fn set_access(&self, _address: usize, _bytes: usize) -> Result<(), String> {
            Err(REFUSED.into())
        }
        fn unmap(&self, _address: usize, _bytes: usize) -> Result<(), String> {
            Err(REFUSED.into())
        }
        fn clear(&self, _address: usize, _bytes: usize) -> Result<(), String> {
            Err(REFUSED.into())
        }
        fn sync(&self) -> Result<(), String> {
            Err(REFUSED.into())
        }
    }
}
