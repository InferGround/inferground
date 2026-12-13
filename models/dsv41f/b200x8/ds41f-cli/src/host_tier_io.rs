//! Host-tier I/O of the prefix cache (interface E): what the serving layer's L2 backend needs to copy
//! the engine's prefix-cache pages and snapshot slots to page-locked host memory and back.
//!
//! The engine owns the device side (`decode_batch.rs`, the prefix cache store): per KV source
//! layer one main-KV buffer and one index-K buffer of cache pages, and per producer layer one
//! buffer of SWA ring snapshots. [`PrefixCacheRegions`] describes those buffers as base addresses
//! and strides, so a host page (one cache page of every region, back to back) and a host snapshot
//! slot (one snapshot of every ring, back to back) can be copied with [`hd_copy`].
//!
//! The copies are submitted as SGLang's direct page-first host tier submits them: a load-back as
//! one `cudaMemcpyBatchAsync` per layer on a load stream, a backup as one batch of every layer on a
//! backup stream, both with the host and device location hints. One batch of every layer's
//! load-back copies on the engine's own stream (tens of thousands of copies a call with compact
//! index-K pages) crashed inside the driver's `cuMemcpyBatchAsync` under a long agent load; SGLang's
//! submission ran the same load without it.
//!
//! Each side stream is fenced on both ends against the stream the engine's install and capture
//! copies run on ([`PrefixCacheRegions::stream`]), so the order there is as before: a write-through
//! backup is ordered after the capture copy that filled its page, and an install after the
//! load-back that filled its page. The completion of a copy is asked with an event recorded on that
//! stream ([`HostTierEvent`]); nothing here synchronizes a stream itself.

use core::ffi::c_void;

use crate::cudamem;

/// Which engine buffer a region is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CachePoolKind {
    /// Main-KV pages of one KV source layer.
    MainKv,
    /// Index-K pages of one KV source layer.
    IndexK,
    /// SWA ring snapshots of one producer layer.
    Ring,
}

/// One device buffer of the prefix cache: item `i` (a cache page, or a snapshot slot for
/// [`CachePoolKind::Ring`]) is `stride` bytes at `base + i * stride`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheRegion {
    pub pool: CachePoolKind,
    /// The KV source layer (main-KV, index-K) or the producer layer (ring).
    pub layer: u32,
    /// Device address of item 0.
    pub base: u64,
    pub stride: usize,
}

/// One host-tier copy: destination, source, bytes.
pub type HdCopy = (u64, u64, usize);

/// A stream handle the host tier copies and records on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaStream(pub(crate) *mut c_void);

// SAFETY: a stream handle is an opaque driver handle; the engine's worker thread is the only one
// that enqueues on it, the serving layer only carries it between calls on that thread.
unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

/// The prefix cache's device layout, in transfer order: per KV source layer (ascending) its main-KV
/// region then its index-K region, then the rings of producer layers 0, 1, ...
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixCacheRegions {
    /// Cache pages of 128 tokens.
    pub pages: usize,
    /// Snapshot slots.
    pub state_slots: usize,
    pub page_regions: Vec<CacheRegion>,
    pub ring_regions: Vec<CacheRegion>,
    /// Bytes of one host page: the page regions' strides summed.
    pub page_bytes: usize,
    /// Bytes of one host snapshot slot: the ring regions' strides summed.
    pub state_slot_bytes: usize,
    /// The stream of the engine's install and capture copies.
    pub stream: CudaStream,
}

impl PrefixCacheRegions {
    /// Copies of whole items between device items and host items, one triple per region and run
    /// of consecutive items: `pairs[i] = (device item, host item)`, the device items being cache
    /// pages for `rings == false` and snapshot slots for `rings == true`. `host_base` is the host
    /// address of item 0 of the host pool; a host item holds every region's item back to back in
    /// transfer order. `to_host` gives the direction: `(dst, src, bytes)` triples.
    pub fn copies(
        &self, pairs: &[(u32, u32)], rings: bool, host_base: u64, to_host: bool,
    ) -> Result<Vec<HdCopy>, String> {
        Ok(self.region_copies(pairs, rings, host_base, to_host)?.into_iter().map(|(_, copy)| copy).collect())
    }

    /// The copies of [`copies`](Self::copies) grouped by layer (the regions' `layer`, in transfer
    /// order): a KV source layer's main-KV and index-K copies, or one producer layer's ring copies.
    pub fn copies_by_layer(
        &self, pairs: &[(u32, u32)], rings: bool, host_base: u64, to_host: bool,
    ) -> Result<Vec<Vec<HdCopy>>, String> {
        let regions = if rings { &self.ring_regions } else { &self.page_regions };
        let mut layers: Vec<u32> = Vec::new();
        for region in regions {
            if !layers.contains(&region.layer) {
                layers.push(region.layer);
            }
        }
        let mut groups = vec![Vec::new(); layers.len()];
        for (region, copy) in self.region_copies(pairs, rings, host_base, to_host)? {
            let layer = regions[region].layer;
            groups[layers.iter().position(|&l| l == layer).expect("listed above")].push(copy);
        }
        Ok(groups)
    }

    /// Every copy of [`copies`](Self::copies) with the index of its region.
    fn region_copies(
        &self, pairs: &[(u32, u32)], rings: bool, host_base: u64, to_host: bool,
    ) -> Result<Vec<(usize, HdCopy)>, String> {
        let (regions, items, host_item) = if rings {
            (&self.ring_regions, self.state_slots, self.state_slot_bytes)
        } else {
            (&self.page_regions, self.pages, self.page_bytes)
        };
        if let Some(&(device, _)) = pairs.iter().find(|&&(device, _)| device as usize >= items) {
            return Err(format!("host tier: device item {device} outside the {items} the engine holds"));
        }
        let mut copies = Vec::new();
        let mut i = 0;
        while i < pairs.len() {
            // A run: device and host items both consecutive.
            let mut run = 1;
            while i + run < pairs.len()
                && pairs[i + run].0 == pairs[i].0 + run as u32
                && pairs[i + run].1 == pairs[i].1 + run as u32
            {
                run += 1;
            }
            let (device, host) = (pairs[i].0 as u64, pairs[i].1 as u64);
            let mut offset = 0u64;
            for (index, region) in regions.iter().enumerate() {
                let stride = region.stride as u64;
                if run == 1 || host_item as u64 == stride {
                    // One region's bytes are contiguous on both sides for the whole run only when
                    // the host item holds that region alone; otherwise one copy per item.
                    let d = region.base + device * stride;
                    let h = host_base + host * host_item as u64 + offset;
                    let len = run * region.stride;
                    copies.push((index, if to_host { (h, d, len) } else { (d, h, len) }));
                } else {
                    for k in 0..run as u64 {
                        let d = region.base + (device + k) * stride;
                        let h = host_base + (host + k) * host_item as u64 + offset;
                        copies.push((index, if to_host { (h, d, region.stride) } else { (d, h, region.stride) }));
                    }
                }
                offset += stride;
            }
            i += run;
        }
        Ok(copies)
    }
}

/// Page-locked host memory for the host tier (`cudaHostAlloc`), released on drop. Its host address
/// is valid for CPU reads and writes (the disk tier's page I/O) and for [`hd_copy`].
pub struct PinnedHost {
    ptr: *mut c_void,
    len: usize,
}

// SAFETY: the block is plain page-locked memory owned by this value; access is through `&`/`&mut`.
unsafe impl Send for PinnedHost {}
unsafe impl Sync for PinnedHost {}

impl PinnedHost {
    /// The host address of byte 0.
    pub fn base(&self) -> u64 {
        self.ptr as u64
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` points at `len` bytes owned by `self` for its lifetime.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, and `&mut self` makes the access exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) }
    }
}

impl Drop for PinnedHost {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = cudamem::host_free(self.ptr);
        }
    }
}

/// Page-locked host memory of `bytes` bytes. `Err` when the driver refuses (not enough memory that
/// can be locked): the caller shrinks the host tier or runs the device tier alone, it never fails
/// the start-up for it.
pub fn alloc_pinned_host(bytes: usize) -> Result<PinnedHost, String> {
    if bytes == 0 {
        return Err("host tier: a pinned block of 0 bytes".into());
    }
    let ptr = cudamem::host_alloc(bytes)?;
    Ok(PinnedHost { ptr, len: bytes })
}

/// The host tier's copy of `pairs` (see [`PrefixCacheRegions::copies`]) between the device regions
/// and the pinned host pool at `host_base`, ordered on `stream` (the engine's install and capture
/// stream) as one submission there would be. A load-back goes as one batch per layer on the load
/// stream, a backup as one batch on the backup stream (see the module notes).
pub fn hd_copy(
    regions: &PrefixCacheRegions, pairs: &[(u32, u32)], rings: bool, host_base: u64, to_host: bool,
    stream: CudaStream,
) -> Result<(), String> {
    use cudamem::{BatchHint, SideStream};
    if to_host {
        let copies = regions.copies(pairs, rings, host_base, true)?;
        cudamem::on_side_stream(stream.0, SideStream::Backup, |side| {
            hd_batch_async(&copies, true, side, BatchHint::DeviceToHost)
        })
    } else {
        let layers = regions.copies_by_layer(pairs, rings, host_base, false)?;
        cudamem::on_side_stream(stream.0, SideStream::Load, |side| {
            layers.iter().try_for_each(|layer| hd_batch_async(layer, false, side, BatchHint::HostToDevice))
        })
    }
}

/// One batched submission of independent `(dst, src, bytes)` copies between the engine's device
/// regions and pinned host memory, on `stream` (`cudaMemcpyBatchAsync`, which takes the direction
/// from the addresses), with the location hints `hint`. Copies that are not independent, or a
/// single copy, go one by one in list order with the direction `to_host` names.
fn hd_batch_async(copies: &[HdCopy], to_host: bool, stream: *mut c_void, hint: cudamem::BatchHint) -> Result<(), String> {
    let list: Vec<(usize, usize, usize)> =
        copies.iter().filter(|&&(_, _, len)| len != 0).map(|&(d, s, len)| (d as usize, s as usize, len)).collect();
    if list.len() > 1 && cudamem::copies_independent(&list) {
        return cudamem::batch_async_hinted(&list, stream, hint);
    }
    for &(dst, src, len) in &list {
        if to_host {
            cudamem::d2h_async(dst as *mut c_void, src as *const c_void, len, stream)?;
        } else {
            cudamem::h2d_async(dst as *mut c_void, src as *const c_void, len, stream)?;
        }
    }
    Ok(())
}

/// An event the host tier records on [`PrefixCacheRegions::stream`] after a submission, to ask
/// whether the copies before it finished. Released on drop.
pub struct HostTierEvent(*mut c_void);

// SAFETY: an opaque driver handle, used from the worker thread.
unsafe impl Send for HostTierEvent {}
unsafe impl Sync for HostTierEvent {}

impl HostTierEvent {
    pub fn new() -> Result<Self, String> {
        Ok(Self(cudamem::event_new()?))
    }

    /// Records the event on `stream`: it completes once every copy enqueued before it did.
    pub fn record(&self, stream: CudaStream) -> Result<(), String> {
        cudamem::event_record(self.0, stream.0)
    }

    /// True when the copies before the last `record` finished.
    pub fn query(&self) -> Result<bool, String> {
        cudamem::event_query(self.0)
    }

    /// Blocks the calling thread until the event completed (flush and shutdown only).
    pub fn synchronize(&self) -> Result<(), String> {
        cudamem::event_sync(self.0)
    }
}

impl Drop for HostTierEvent {
    fn drop(&mut self) {
        if !self.0.is_null() {
            cudamem::event_free(self.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regions() -> PrefixCacheRegions {
        PrefixCacheRegions {
            pages: 8,
            state_slots: 2,
            page_regions: vec![
                CacheRegion { pool: CachePoolKind::MainKv, layer: 2, base: 0x10_000, stride: 100 },
                CacheRegion { pool: CachePoolKind::IndexK, layer: 2, base: 0x20_000, stride: 10 },
            ],
            ring_regions: vec![
                CacheRegion { pool: CachePoolKind::Ring, layer: 0, base: 0x30_000, stride: 7 },
                CacheRegion { pool: CachePoolKind::Ring, layer: 1, base: 0x40_000, stride: 7 },
            ],
            page_bytes: 110,
            state_slot_bytes: 14,
            stream: CudaStream(core::ptr::null_mut()),
        }
    }

    /// Grouping by layer keeps every copy and its bytes, a KV layer's main-KV and index-K copies in
    /// one group, each producer layer's ring copies in their own.
    #[test]
    fn copies_by_layer_are_the_copies_split_at_layers() {
        let mut r = regions();
        r.page_regions.push(CacheRegion { pool: CachePoolKind::MainKv, layer: 5, base: 0x50_000, stride: 30 });
        r.page_regions.push(CacheRegion { pool: CachePoolKind::IndexK, layer: 5, base: 0x60_000, stride: 3 });
        r.page_bytes = 143;
        let pairs = [(0, 4), (1, 5), (2, 6), (6, 7)];
        for to_host in [false, true] {
            let all = r.copies(&pairs, false, 0x100_000, to_host).unwrap();
            let groups = r.copies_by_layer(&pairs, false, 0x100_000, to_host).unwrap();
            assert_eq!(groups.len(), 2);
            let device = |&(d, s, _): &HdCopy| if to_host { s } else { d };
            assert!(groups[0].iter().all(|c| device(c) < 0x30_000), "layer 2 holds the first two regions");
            assert!(groups[1].iter().all(|c| device(c) >= 0x50_000), "layer 5 holds the last two");
            let mut flat: Vec<_> = groups.concat();
            let mut sorted = all.clone();
            flat.sort_unstable();
            sorted.sort_unstable();
            assert_eq!(flat, sorted);
        }
        let rings = r.copies_by_layer(&[(1, 0)], true, 0x5000, true).unwrap();
        assert_eq!(rings, vec![vec![(0x5000, 0x30_007, 7)], vec![(0x5007, 0x40_007, 7)]]);
    }

    /// SGLang's submission on the fake device: a load-back is one hinted batch per layer on the load
    /// stream, a backup one hinted batch on the backup stream; each side stream first waits for the
    /// engine's stream and the engine's stream then waits for it; the bytes are those of the
    /// copies.
    #[test]
    fn a_load_goes_per_layer_and_a_backup_whole_on_their_fenced_streams() {
        use crate::cudamem::{fake, BatchHint};
        let _guard = fake::enter_device();
        let alloc = |bytes: usize| (cudamem::ops().malloc)(bytes).unwrap() as u64;
        // Two KV layers (main and index-K each) of 4 pages, and a "host" pool of 4 host pages.
        let (strides, pages) = ([96usize, 16, 48, 8], 4usize);
        let bases: Vec<u64> = strides.iter().map(|&s| alloc(s * pages)).collect();
        let page_bytes: usize = strides.iter().sum();
        let host = alloc(page_bytes * pages);
        let main = 0x5_0000 as *mut c_void;
        let regions = PrefixCacheRegions {
            pages,
            state_slots: 0,
            page_regions: vec![
                CacheRegion { pool: CachePoolKind::MainKv, layer: 1, base: bases[0], stride: strides[0] },
                CacheRegion { pool: CachePoolKind::IndexK, layer: 1, base: bases[1], stride: strides[1] },
                CacheRegion { pool: CachePoolKind::MainKv, layer: 3, base: bases[2], stride: strides[2] },
                CacheRegion { pool: CachePoolKind::IndexK, layer: 3, base: bases[3], stride: strides[3] },
            ],
            ring_regions: Vec::new(),
            page_bytes,
            state_slot_bytes: 0,
            stream: CudaStream(main),
        };
        // Host pages 0..4 hold a pattern; load host pages 2, 3, 0 into device pages 0, 1, 3.
        let pattern: Vec<u8> = (0..page_bytes * pages).map(|i| (i * 7 + 3) as u8).collect();
        cudamem::upload_raw(host as *mut c_void, &pattern).unwrap();
        let pairs = [(0, 2), (1, 3), (3, 0)];
        hd_copy(&regions, &pairs, false, host, false, regions.stream).unwrap();
        let calls = fake::batch_log();
        assert_eq!(calls.len(), 2, "one batch per layer: {calls:?}");
        assert!(calls.iter().all(|c| c.hint == BatchHint::HostToDevice && c.stream != main as usize));
        assert_eq!(calls[0].stream, calls[1].stream, "both layers on the load stream");
        assert_eq!(calls.iter().map(|c| c.copies).sum::<usize>(), 2 * 3 + 2 * 3, "4 regions x 3 pages");
        let load = calls[0].stream;
        let waits = fake::waits();
        assert_eq!((waits[0].stream, waits[1].stream), (load, main as usize), "fenced on both ends");
        for (region, (&base, &stride)) in bases.iter().zip(&strides).enumerate() {
            let offset: usize = strides[..region].iter().sum();
            let mut got = vec![0u8; stride * pages];
            cudamem::download_raw(&mut got, base as *const c_void).unwrap();
            for &(device, h) in &pairs {
                let want = &pattern[h as usize * page_bytes + offset..][..stride];
                assert_eq!(&got[device as usize * stride..][..stride], want, "region {region} page {device}");
            }
        }
        // Back up device pages 0 and 1 into host pages 1 and 2: one batch on the backup stream.
        hd_copy(&regions, &[(0, 1), (1, 2)], false, host, true, regions.stream).unwrap();
        let backup = fake::batch_log()[2];
        assert_eq!((backup.hint, backup.copies), (BatchHint::DeviceToHost, 8));
        assert!(backup.stream != main as usize && backup.stream != load, "its own stream");
        let mut back = vec![0u8; page_bytes * pages];
        cudamem::download_raw(&mut back, host as *const c_void).unwrap();
        assert_eq!(&back[page_bytes..3 * page_bytes], &pattern[2 * page_bytes..4 * page_bytes], "pages 2, 3 went round trip");
    }

    #[test]
    fn page_copies_place_every_region_at_its_offset_in_the_host_page() {
        let r = regions();
        // Device page 3 to host page 5, device page 4 to host page 6: one run of two items, so one
        // copy per region per item (each host page interleaves the regions).
        let to_host = r.copies(&[(3, 5), (4, 6)], false, 0x9000_0000, true).unwrap();
        assert_eq!(to_host, vec![
            (0x9000_0000 + 5 * 110, 0x10_000 + 3 * 100, 100),
            (0x9000_0000 + 6 * 110, 0x10_000 + 4 * 100, 100),
            (0x9000_0000 + 5 * 110 + 100, 0x20_000 + 3 * 10, 10),
            (0x9000_0000 + 6 * 110 + 100, 0x20_000 + 4 * 10, 10),
        ]);
        // The load-back is the same triples reversed.
        let to_device = r.copies(&[(3, 5), (4, 6)], false, 0x9000_0000, false).unwrap();
        let swapped: Vec<_> = to_host.iter().map(|&(h, d, len)| (d, h, len)).collect();
        assert_eq!(to_device, swapped);
    }

    #[test]
    fn snapshot_copies_cover_every_ring_and_reject_slots_outside_the_engine() {
        let r = regions();
        let copies = r.copies(&[(1, 0)], true, 0x5000, true).unwrap();
        assert_eq!(copies, vec![(0x5000, 0x30_000 + 7, 7), (0x5000 + 7, 0x40_000 + 7, 7)]);
        assert_eq!(copies.iter().map(|c| c.2).sum::<usize>(), r.state_slot_bytes);
        assert!(r.copies(&[(2, 0)], true, 0x5000, true).is_err());
        assert!(r.copies(&[(8, 0)], false, 0x5000, true).is_err());
    }

    #[test]
    fn a_single_region_host_item_coalesces_a_run_into_one_copy() {
        let mut r = regions();
        r.page_regions.truncate(1);
        r.page_bytes = 100;
        let copies = r.copies(&[(0, 4), (1, 5), (2, 6), (6, 7)], false, 0x100_000, true).unwrap();
        assert_eq!(copies, vec![(0x100_000 + 4 * 100, 0x10_000, 300), (0x100_000 + 7 * 100, 0x10_000 + 600, 100)]);
    }
}
