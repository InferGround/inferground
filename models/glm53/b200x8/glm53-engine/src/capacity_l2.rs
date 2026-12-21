//! The worker's host-tier (L2) backend for GLM-5.3's prefix cache.
//!
//! Adapted from DeepSeek-V4-Pro's `pro_l2_backend.rs` (a copy, per the model isolation
//! rule; nothing here links to another model's code). The controller (inferground-cache
//! `HiCacheController`, SGLang's `HiCacheController`) hands the backend token-slot
//! tensors in whole 128-token pages. GLM-5.3 caches one tree pool (`PoolName::Kv`), whose
//! device page is one arena block across every KV layer: the 79 MLA layers (78 trunk
//! layers and the MTP layer, 576 FP8 bytes per token) and the 22 indexer-key layers
//! (21 full indexer layers and the MTP layer, 132 bytes per token). A host page holds the
//! same bytes, so the backend reports one host "layer" per pool: a backup or a load moves
//! whole pages, every layer at once. Steps go on while a load is in flight; the next step
//! with prompt rows waits for the whole load.
//!
//! [`GlmL2Backend`] turns a transfer into `(device page, host page)` pairs and asks its
//! [`PageCopier`] to copy them: the CUDA copier ([`cuda::CudaCopier`]) hands them to the
//! copy engines on the controller's side streams, from a thread of its own; the tests copy
//! in memory.

use inferground_cache::hicache::{BackendError, L2Backend, L2Transfer};
use inferground_cache::radix::tensor::Tensor;
use inferground_cache::PoolName;

/// Tree page tokens (one arena block).
pub(crate) const PAGE: u32 = 128;

/// The device side of page copies: streams, events and whole-page copies.
pub trait PageCopier: Send + Sync + 'static {
    type Stream: Send + Sync;
    type Event: Send + Sync;
    fn new_stream(&self) -> Self::Stream;
    fn new_event(&self, enable_timing: bool) -> Self::Event;
    /// `None`: the forward stream, the one that writes the KV.
    fn record(&self, event: &Self::Event, stream: Option<&Self::Stream>);
    fn wait_event(&self, stream: Option<&Self::Stream>, event: &Self::Event);
    fn query(&self, event: &Self::Event) -> bool;
    fn synchronize(&self, stream: &Self::Stream);
    fn synchronize_event(&self, event: &Self::Event);
    /// Copy whole pages, every layer, on `stream`: `pairs[i] = (device page, host page)`,
    /// device to host when `to_host`.
    fn copy_pages(&self, stream: &Self::Stream, to_host: bool, pairs: &[(u32, u32)]) -> Result<(), String>;
}

/// A copier's stream or event behind one type, so the cache has one backend type whatever
/// copies its pages ([`AnyCopier`]).
pub struct Opaque(Box<dyn std::any::Any + Send + Sync>);

impl Opaque {
    fn of<T: Send + Sync + 'static>(value: T) -> Self {
        Self(Box::new(value))
    }
    fn get<T: 'static>(&self) -> &T {
        self.0.downcast_ref::<T>().expect("a stream or event of another page copier")
    }
}

trait ErasedCopier: Send + Sync {
    fn new_stream(&self) -> Opaque;
    fn new_event(&self, enable_timing: bool) -> Opaque;
    fn record(&self, event: &Opaque, stream: Option<&Opaque>);
    fn wait_event(&self, stream: Option<&Opaque>, event: &Opaque);
    fn query(&self, event: &Opaque) -> bool;
    fn synchronize(&self, stream: &Opaque);
    fn synchronize_event(&self, event: &Opaque);
    fn copy_pages(&self, stream: &Opaque, to_host: bool, pairs: &[(u32, u32)]) -> Result<(), String>;
}

impl<C: PageCopier> ErasedCopier for C
where
    C::Stream: 'static,
    C::Event: 'static,
{
    fn new_stream(&self) -> Opaque {
        Opaque::of(PageCopier::new_stream(self))
    }
    fn new_event(&self, enable_timing: bool) -> Opaque {
        Opaque::of(PageCopier::new_event(self, enable_timing))
    }
    fn record(&self, event: &Opaque, stream: Option<&Opaque>) {
        PageCopier::record(self, event.get(), stream.map(Opaque::get))
    }
    fn wait_event(&self, stream: Option<&Opaque>, event: &Opaque) {
        PageCopier::wait_event(self, stream.map(Opaque::get), event.get())
    }
    fn query(&self, event: &Opaque) -> bool {
        PageCopier::query(self, event.get())
    }
    fn synchronize(&self, stream: &Opaque) {
        PageCopier::synchronize(self, stream.get())
    }
    fn synchronize_event(&self, event: &Opaque) {
        PageCopier::synchronize_event(self, event.get())
    }
    fn copy_pages(&self, stream: &Opaque, to_host: bool, pairs: &[(u32, u32)]) -> Result<(), String> {
        PageCopier::copy_pages(self, stream.get(), to_host, pairs)
    }
}

/// Any [`PageCopier`] behind one type.
pub struct AnyCopier(std::sync::Arc<dyn ErasedCopier>);

impl AnyCopier {
    pub fn new<C: PageCopier>(copier: std::sync::Arc<C>) -> Self
    where
        C::Stream: 'static,
        C::Event: 'static,
    {
        Self(copier)
    }
}

impl PageCopier for AnyCopier {
    type Stream = Opaque;
    type Event = Opaque;
    fn new_stream(&self) -> Opaque {
        self.0.new_stream()
    }
    fn new_event(&self, enable_timing: bool) -> Opaque {
        self.0.new_event(enable_timing)
    }
    fn record(&self, event: &Opaque, stream: Option<&Opaque>) {
        self.0.record(event, stream)
    }
    fn wait_event(&self, stream: Option<&Opaque>, event: &Opaque) {
        self.0.wait_event(stream, event)
    }
    fn query(&self, event: &Opaque) -> bool {
        self.0.query(event)
    }
    fn synchronize(&self, stream: &Opaque) {
        self.0.synchronize(stream)
    }
    fn synchronize_event(&self, event: &Opaque) {
        self.0.synchronize_event(event)
    }
    fn copy_pages(&self, stream: &Opaque, to_host: bool, pairs: &[(u32, u32)]) -> Result<(), String> {
        self.0.copy_pages(stream, to_host, pairs)
    }
}

/// A copier for a cache without a host tier: the controller is absent, so it is never
/// asked to copy (a call is an error, never a silent success).
pub struct NoCopier;

impl PageCopier for NoCopier {
    type Stream = ();
    type Event = ();
    fn new_stream(&self) {}
    fn new_event(&self, _enable_timing: bool) {}
    fn record(&self, _event: &(), _stream: Option<&()>) {}
    fn wait_event(&self, _stream: Option<&()>, _event: &()) {}
    fn query(&self, _event: &()) -> bool {
        true
    }
    fn synchronize(&self, _stream: &()) {}
    fn synchronize_event(&self, _event: &()) {}
    fn copy_pages(&self, _stream: &(), _to_host: bool, _pairs: &[(u32, u32)]) -> Result<(), String> {
        Err("the device-only GLM-5.3 prefix cache has no host tier".into())
    }
}

/// The worker cache's backend type.
pub type WorkerL2 = GlmL2Backend<AnyCopier>;

/// The worker's [`L2Backend`] over a [`PageCopier`].
pub struct GlmL2Backend<C> {
    copier: C,
    /// Whether the copier backs a host tier (else every copy is refused).
    host: bool,
}

impl<C: PageCopier> GlmL2Backend<C> {
    pub fn new(copier: C, host: bool) -> Self {
        Self { copier, host }
    }

    /// The transfer's `(device page, host page)` pairs.
    fn pairs(transfer: &L2Transfer) -> Result<Vec<(u32, u32)>, BackendError> {
        if transfer.pool != PoolName::Kv {
            return Err(BackendError(format!("GLM-5.3 caches one pool, not {:?}", transfer.pool)));
        }
        if transfer.draft_depth.is_some() {
            return Err(BackendError("GLM-5.3 has no packed draft pool (its MTP layer is a KV layer)".into()));
        }
        let device = transfer.device_indices.to_vec();
        let host = transfer.host_indices.to_vec();
        if device.len() != host.len() {
            return Err(BackendError(format!("{} device slots against {} host slots", device.len(), host.len())));
        }
        if !device.len().is_multiple_of(PAGE as usize) {
            return Err(BackendError(format!("{} slots are not whole pages", device.len())));
        }
        let page_of = |slots: &[u32]| -> Option<u32> {
            let page = slots[0] / PAGE;
            slots.iter().enumerate().all(|(i, &slot)| slot == page * PAGE + i as u32).then_some(page)
        };
        device
            .chunks(PAGE as usize)
            .zip(host.chunks(PAGE as usize))
            .map(|(d, h)| match (page_of(d), page_of(h)) {
                (Some(d), Some(h)) => Ok((d, h)),
                _ => Err(BackendError("a transfer page is not one pool page".into())),
            })
            .collect()
    }

    fn copy(&self, stream: &C::Stream, to_host: bool, transfer: &L2Transfer) -> Result<(), BackendError> {
        let pairs = Self::pairs(transfer)?;
        if pairs.is_empty() {
            return Ok(());
        }
        self.copier.copy_pages(stream, to_host, &pairs).map_err(BackendError)
    }
}

impl<C: PageCopier> L2Backend for GlmL2Backend<C> {
    type Stream = C::Stream;
    type Event = C::Event;

    fn new_stream(&self) -> Self::Stream {
        self.copier.new_stream()
    }
    fn new_event(&self, enable_timing: bool) -> Self::Event {
        self.copier.new_event(enable_timing)
    }
    fn record(&self, event: &Self::Event, stream: Option<&Self::Stream>) {
        self.copier.record(event, stream)
    }
    fn wait_event(&self, stream: Option<&Self::Stream>, event: &Self::Event) {
        self.copier.wait_event(stream, event)
    }
    fn query(&self, event: &Self::Event) -> bool {
        self.copier.query(event)
    }
    fn synchronize(&self, stream: &Self::Stream) {
        self.copier.synchronize(stream)
    }
    fn synchronize_event(&self, event: &Self::Event) {
        self.copier.synchronize_event(event)
    }

    fn backup_from_device_all_layer(&self, stream: &Self::Stream, transfer: &L2Transfer) -> Result<(), BackendError> {
        self.copy(stream, true, transfer)
    }

    /// The host page is one layer: layer 0 moves every KV layer of the pages.
    fn load_to_device_per_layer(&self, stream: &Self::Stream, transfer: &L2Transfer, layer: u32) -> Result<(), BackendError> {
        if layer != 0 {
            return Ok(());
        }
        self.copy(stream, false, transfer)
    }

    fn host_layer_num(&self, pool: PoolName) -> u32 {
        u32::from(self.host && pool == PoolName::Kv)
    }
}

/// Tensor of the token slots of whole pages (test and caller helper).
pub fn page_slots(pages: &[u32]) -> Tensor {
    let slots: Vec<u32> = pages.iter().flat_map(|&page| (0..PAGE).map(move |i| page * PAGE + i)).collect();
    Tensor::from_slice(&slots)
}

/// Test copier: device and host pages as one value per page; copies complete at once and
/// are logged.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct MemoryCopier {
    pub(crate) device: std::sync::Mutex<std::collections::HashMap<u32, u64>>,
    pub(crate) host: std::sync::Mutex<std::collections::HashMap<u32, u64>>,
    /// `(to_host, pages)` per copy.
    pub(crate) log: std::sync::Mutex<Vec<(bool, usize)>>,
    /// While set, the copies recorded meanwhile do not complete (`query` is false for their
    /// events): they stay in flight until it is cleared.
    pub(crate) hold: std::sync::atomic::AtomicBool,
    /// While on, copies wait in `queue`, in order, until something waits for one of them.
    lazy: std::sync::atomic::AtomicBool,
    queue: std::sync::Mutex<Vec<QueuedCopy>>,
}

/// `(to_host, (device page, host page) pairs)` of a copy waiting in [`MemoryCopier`]'s queue.
#[cfg(test)]
type QueuedCopy = (bool, Vec<(u32, u32)>);

#[cfg(test)]
impl MemoryCopier {
    /// What a device page holds before anything wrote it: a value only that page has, so a
    /// load-back into another page shows where its bytes came from.
    pub(crate) fn seed(page: u32) -> u64 {
        0x6c6d_0000_0000_0000 | u64::from(page)
    }
    /// Turn lazy copies on, or land those still queued and turn them off.
    pub(crate) fn set_lazy(&self, on: bool) {
        self.land();
        self.lazy.store(on, std::sync::atomic::Ordering::Relaxed);
    }
    pub(crate) fn write(&self, page: u32, value: u64) {
        self.device.lock().unwrap().insert(page, value);
    }
    pub(crate) fn read(&self, page: u32) -> u64 {
        self.device.lock().unwrap().get(&page).copied().unwrap_or_else(|| MemoryCopier::seed(page))
    }
    fn land(&self) {
        for (to_host, pairs) in std::mem::take(&mut *self.queue.lock().unwrap()) {
            self.run(to_host, &pairs).unwrap();
        }
    }
    fn run(&self, to_host: bool, pairs: &[(u32, u32)]) -> Result<(), String> {
        let (mut device, mut host) = (self.device.lock().unwrap(), self.host.lock().unwrap());
        for &(d, h) in pairs {
            if to_host {
                let value = device.get(&d).copied().unwrap_or_else(|| MemoryCopier::seed(d));
                host.insert(h, value);
            } else {
                let value = *host.get(&h).ok_or(format!("load of unbacked host page {h}"))?;
                device.insert(d, value);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
impl PageCopier for MemoryCopier {
    type Stream = ();
    /// Recorded while `hold` was set (it completes once `hold` is cleared).
    type Event = std::sync::atomic::AtomicBool;
    fn new_stream(&self) {}
    fn new_event(&self, _enable_timing: bool) -> Self::Event {
        std::sync::atomic::AtomicBool::new(false)
    }
    fn record(&self, event: &Self::Event, _stream: Option<&()>) {
        use std::sync::atomic::Ordering::Relaxed;
        event.store(self.hold.load(Relaxed) || !self.queue.lock().unwrap().is_empty(), Relaxed);
    }
    fn wait_event(&self, stream: Option<&()>, event: &Self::Event) {
        // The forward stream's later work runs after the copy; the copy streams keep the order
        // of the queue as it is.
        if stream.is_none() && event.load(std::sync::atomic::Ordering::Relaxed) {
            self.land();
        }
    }
    fn query(&self, event: &Self::Event) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        !(event.load(Relaxed) && (self.hold.load(Relaxed) || !self.queue.lock().unwrap().is_empty()))
    }
    fn synchronize(&self, _stream: &()) {
        self.land();
    }
    fn synchronize_event(&self, _event: &Self::Event) {
        self.land();
    }
    fn copy_pages(&self, _stream: &(), to_host: bool, pairs: &[(u32, u32)]) -> Result<(), String> {
        if self.lazy.load(std::sync::atomic::Ordering::Relaxed) {
            self.queue.lock().unwrap().push((to_host, pairs.to_vec()));
        } else {
            self.run(to_host, pairs)?;
        }
        self.log.lock().unwrap().push((to_host, pairs.len()));
        Ok(())
    }
}

/// [`MemoryCopier`] behind copy threads, each copy after a short delay: what a page holds
/// depends on the events being waited for.
#[cfg(test)]
pub(crate) struct SlowCopier(pub(crate) std::sync::Arc<MemoryCopier>, pub(crate) std::time::Duration);

#[cfg(test)]
impl crate::forward_device::capacity_copy_thread::CopyDevice for SlowCopier {
    type Stream = ();
    type Event = ();
    fn attach(&self) -> Result<(), String> {
        Ok(())
    }
    fn new_stream(&self) -> Result<(), String> {
        Ok(())
    }
    fn new_event(&self) -> Result<(), String> {
        Ok(())
    }
    fn record(&self, _event: &(), _stream: Option<&()>) -> Result<(), String> {
        Ok(())
    }
    fn wait_event(&self, _stream: Option<&()>, _event: &()) -> Result<(), String> {
        Ok(())
    }
    fn query(&self, _event: &()) -> Result<bool, String> {
        Ok(true)
    }
    fn synchronize_event(&self, _event: &()) -> Result<(), String> {
        Ok(())
    }
    fn synchronize(&self, _stream: &()) -> Result<(), String> {
        Ok(())
    }
    fn check(&self, _pairs: &[(u32, u32)]) -> Result<(), String> {
        Ok(())
    }
    fn copy_pages(&self, _stream: &(), to_host: bool, pairs: &[(u32, u32)]) -> Result<(), String> {
        std::thread::sleep(self.1);
        PageCopier::copy_pages(&*self.0, &(), to_host, pairs)
    }
}

/// The test copier's host pages for the disk tier: one u64 per page.
#[cfg(test)]
pub(crate) struct MemoryHostIo(pub(crate) std::sync::Arc<MemoryCopier>);

#[cfg(test)]
impl inferground_cache::storage::HostPageIo for MemoryHostIo {
    fn page_bytes(&self, pool: PoolName) -> usize {
        if pool == PoolName::Kv { 8 } else { 0 }
    }
    fn read_page(&self, _pool: PoolName, slot: u32, dst: &mut [u8]) {
        let value = self.0.host.lock().unwrap().get(&(slot / PAGE)).copied().unwrap_or(0);
        dst.copy_from_slice(&value.to_le_bytes());
    }
    fn write_page(&self, _pool: PoolName, slot: u32, src: &[u8]) {
        self.0.host.lock().unwrap().insert(slot / PAGE, u64::from_le_bytes(src.try_into().unwrap()));
    }
}

/// The CUDA copier: the copy engines move whole pages between the rank's resident KV layers
/// and pinned host pools, on the controller's side streams. A copy kernel is no faster over
/// PCIe and would hold the SMs meanwhile: the MoE kernel needs every SM at once, nearly all of
/// its shared memory included, so decode steps would stop for as long as the copy runs.
pub mod cuda {
    use std::sync::Arc;

    use glm53_kernels::{DeviceBuf, Event as XEvent, HostCopies, Stream as XStream};
    use inferground_cache::PoolName;

    use super::PAGE;
    use crate::forward_device::capacity_copy_thread::{runs, CopyDevice, ThreadedCopier};

    /// Copies handed to the driver in one call (one far larger call runs at half the rate).
    const COPIES_A_CALL: usize = 1024;

    /// One group of same-sized KV layers (MLA rows or indexer-key rows).
    pub struct LayerGroup {
        /// Device base address of each layer (row `slot` at `base + slot * row_bytes`).
        pub bases: Vec<u64>,
        /// Bytes per token of one layer.
        pub row_bytes: u32,
    }

    /// The device side of the rank's KV: the layer groups and the stream that writes them.
    pub struct DeviceKv {
        pub groups: Vec<LayerGroup>,
        /// Arena pages (blocks) every layer holds.
        pub pages: u32,
        /// The forward stream (raw `cudaStream_t`), which writes the KV.
        pub forward: usize,
    }

    /// A CUDA stream used by its copy thread (CUDA stream handles are thread-safe).
    pub struct Stream(XStream);
    // SAFETY: CUDA stream handles may be used from any host thread.
    unsafe impl Sync for Stream {}

    pub struct Event(XEvent);
    // SAFETY: CUDA event handles may be used from any host thread.
    unsafe impl Sync for Event {}

    struct Group {
        /// Each layer's device address.
        bases: Vec<u64>,
        item_bytes: usize,
        /// `[layer][host page][item]`, pinned.
        _host: DeviceBuf,
        host_addr: usize,
    }

    /// The rank's host pools and the CUDA calls that copy into and out of them.
    pub struct HostPools {
        groups: Vec<Group>,
        device: i32,
        device_pages: u32,
        host_pages: u32,
        forward: usize,
    }

    // SAFETY: the pools are never resized, and are only read and written by enqueued copies
    // and the disk tier, which the controller keeps apart.
    unsafe impl Sync for HostPools {}
    unsafe impl Send for HostPools {}

    /// The rank's page copier: [`HostPools`] behind copy threads.
    pub type CudaCopier = ThreadedCopier<HostPools>;

    fn err(context: &str, value: impl std::fmt::Display) -> String {
        format!("GLM-5.3 host tier: {context}: {value}")
    }

    impl HostPools {
        /// Bytes of one host page (every layer of one 128-token block).
        pub fn page_bytes(kv: &DeviceKv) -> u64 {
            kv.groups.iter().map(|g| g.bases.len() as u64 * u64::from(g.row_bytes) * u64::from(PAGE)).sum()
        }

        /// Pin `host_pages` host pages of every layer group (allocated once, here). Each
        /// group's pool is mapped and filled first, then registered with CUDA, the way
        /// SGLang allocates its host pool: with every GPU pinning a few hundred GiB at
        /// once that is several times faster than `cudaHostAlloc`.
        pub fn new(kv: &DeviceKv, host_pages: u32) -> Result<Self, String> {
            if host_pages == 0 {
                return Err(err("host pages", "none"));
            }
            let mut groups = Vec::new();
            for g in &kv.groups {
                let item_bytes = g.row_bytes as usize * PAGE as usize;
                if item_bytes == 0 || g.bases.is_empty() {
                    return Err(err("layer group", format!("{} layers of {} bytes", g.bases.len(), g.row_bytes)));
                }
                let host_bytes = usize::try_from(g.bases.len() as u64 * u64::from(host_pages) * item_bytes as u64)
                    .map_err(|e| err("host bytes", e))?;
                let host = DeviceBuf::alloc_host_registered(host_bytes).map_err(|e| err("pinned host pool", e))?;
                let host_addr = host.host_bytes().ok_or_else(|| err("pinned host pool", "no host view"))?.as_ptr() as usize;
                groups.push(Group { bases: g.bases.clone(), item_bytes, _host: host, host_addr });
            }
            Ok(Self {
                groups,
                device: glm53_kernels::current_device_index(),
                device_pages: kv.pages,
                host_pages,
                forward: kv.forward,
            })
        }

        /// A copier over these pools.
        pub fn copier(self: &Arc<Self>) -> CudaCopier {
            ThreadedCopier::new(Arc::clone(self))
        }

        fn stream(&self, stream: Option<&Stream>) -> XStream {
            match stream {
                Some(stream) => XStream::from_raw(stream.0.as_raw()),
                None => XStream::from_raw(self.forward as *mut std::ffi::c_void),
            }
        }

        /// Address of `layer`'s part of host page `page`.
        fn host_at(&self, g: &Group, layer: usize, page: usize) -> usize {
            g.host_addr + (layer * self.host_pages as usize + page) * g.item_bytes
        }

        /// The copies of checked `pairs`: one per layer and run of pages.
        fn copies(&self, to_host: bool, pairs: &[(u32, u32)]) -> HostCopies {
            let runs = runs(pairs);
            let mut copies = HostCopies::default();
            for g in &self.groups {
                for (layer, &base) in g.bases.iter().enumerate() {
                    for &(device, host, pages) in &runs {
                        let device = base as usize + device as usize * g.item_bytes;
                        let host = self.host_at(g, layer, host as usize);
                        let (dst, src) = if to_host { (host, device) } else { (device, host) };
                        copies.push(dst, src, pages as usize * g.item_bytes);
                    }
                }
            }
            copies
        }

        #[cfg(test)]
        pub(crate) fn host_address(&self, group: usize, layer: usize, page: u32) -> usize {
            self.host_at(&self.groups[group], layer, page as usize)
        }
        /// `(dst, src, bytes)` of each copy.
        #[cfg(test)]
        pub(crate) fn copy_list(&self, to_host: bool, pairs: &[(u32, u32)]) -> Vec<(usize, usize, usize)> {
            self.copies(to_host, pairs).list()
        }

        fn locate(&self, slot: u32, len: usize) -> usize {
            let page = (slot / PAGE) as usize;
            let expected: usize = self.groups.iter().map(|g| g.bases.len() * g.item_bytes).sum();
            assert!(page < self.host_pages as usize && len == expected, "a host page outside its pool");
            page
        }
    }

    /// The disk tier reads and writes whole host pages: every layer of group 0, then of
    /// group 1, layer after layer.
    impl inferground_cache::storage::HostPageIo for HostPools {
        fn page_bytes(&self, pool: PoolName) -> usize {
            if pool != PoolName::Kv {
                return 0;
            }
            self.groups.iter().map(|g| g.bases.len() * g.item_bytes).sum()
        }
        fn read_page(&self, _pool: PoolName, slot: u32, dst: &mut [u8]) {
            let page = self.locate(slot, dst.len());
            let mut at = 0;
            for g in &self.groups {
                for layer in 0..g.bases.len() {
                    let src = self.host_at(g, layer, page);
                    // SAFETY: inside the pinned pool; the controller never moves a page to or
                    // from storage while a device copy uses it.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst[at..].as_mut_ptr(), g.item_bytes) };
                    at += g.item_bytes;
                }
            }
        }
        fn write_page(&self, _pool: PoolName, slot: u32, src: &[u8]) {
            let page = self.locate(slot, src.len());
            let mut at = 0;
            for g in &self.groups {
                for layer in 0..g.bases.len() {
                    let dst = self.host_at(g, layer, page);
                    // SAFETY: as `read_page`.
                    unsafe { std::ptr::copy_nonoverlapping(src[at..].as_ptr(), dst as *mut u8, g.item_bytes) };
                    at += g.item_bytes;
                }
            }
        }
    }

    impl CopyDevice for HostPools {
        type Stream = Stream;
        type Event = Event;

        fn attach(&self) -> Result<(), String> {
            glm53_kernels::set_device(self.device).map_err(|e| err("copy thread", e))
        }
        fn new_stream(&self) -> Result<Stream, String> {
            XStream::new_nonblocking().map(Stream).map_err(|e| err("copy stream", e))
        }
        fn new_event(&self) -> Result<Event, String> {
            XEvent::new_disable_timing().map(Event).map_err(|e| err("copy event", e))
        }
        fn record(&self, event: &Event, stream: Option<&Stream>) -> Result<(), String> {
            event.0.record(&self.stream(stream)).map_err(|e| err("record a copy event", e))
        }
        fn wait_event(&self, stream: Option<&Stream>, event: &Event) -> Result<(), String> {
            event.0.wait_on(&self.stream(stream)).map_err(|e| err("wait on a copy event", e))
        }
        fn query(&self, event: &Event) -> Result<bool, String> {
            event.0.query().map_err(|e| err("query a copy event", e))
        }
        fn synchronize_event(&self, event: &Event) -> Result<(), String> {
            event.0.sync().map_err(|e| err("wait for a copy event", e))
        }
        fn synchronize(&self, stream: &Stream) -> Result<(), String> {
            XEvent::new_disable_timing()
                .and_then(|e| e.record(&stream.0).and_then(|()| e.sync()))
                .map_err(|e| err("drain a copy stream", e))
        }
        fn check(&self, pairs: &[(u32, u32)]) -> Result<(), String> {
            if pairs.iter().any(|&(d, h)| d >= self.device_pages || h >= self.host_pages) {
                return Err(err("copy outside the pools", format!("{} pairs", pairs.len())));
            }
            Ok(())
        }
        fn copy_pages(&self, stream: &Stream, to_host: bool, pairs: &[(u32, u32)]) -> Result<(), String> {
            let copies = self.copies(to_host, pairs);
            for start in (0..copies.len()).step_by(COPIES_A_CALL) {
                let end = (start + COPIES_A_CALL).min(copies.len());
                // SAFETY: the device layers and the pinned pools live as long as the copier, and
                // the stream is drained before they go; the controller gives a transfer distinct
                // pages and keeps them until its event completes.
                unsafe { copies.enqueue(start..end, to_host, &stream.0) }.map_err(|e| err("page copies", e))?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inferground_cache::radix::tensor::Tensor;

    fn transfer(device: &[u32], host: &[u32]) -> L2Transfer {
        L2Transfer {
            pool: PoolName::Kv,
            device_indices: page_slots(device),
            host_indices: page_slots(host),
            layer_mapper: None,
            draft_depth: None,
        }
    }

    #[test]
    fn whole_pages_move_in_one_copy_and_other_layers_are_no_ops() {
        let backend = GlmL2Backend::new(MemoryCopier::default(), true);
        assert_eq!(backend.host_layer_num(PoolName::Kv), 1);
        assert_eq!(backend.host_layer_num(PoolName::Swa), 0);
        backend.backup_from_device_all_layer(&(), &transfer(&[3, 5], &[0, 1])).unwrap();
        backend.load_to_device_per_layer(&(), &transfer(&[7, 8], &[0, 1]), 0).unwrap();
        backend.load_to_device_per_layer(&(), &transfer(&[7, 8], &[0, 1]), 1).unwrap();
        let device = backend.copier.device.lock().unwrap().clone();
        assert_eq!(device[&7], MemoryCopier::seed(3));
        assert_eq!(device[&8], MemoryCopier::seed(5));
        assert_eq!(*backend.copier.log.lock().unwrap(), vec![(true, 2), (false, 2)]);
    }

    #[test]
    fn partial_pages_and_other_pools_are_refused() {
        let backend = GlmL2Backend::new(MemoryCopier::default(), true);
        let mut t = transfer(&[3], &[0]);
        t.device_indices = Tensor::from_slice(&(384..500).collect::<Vec<u32>>());
        t.host_indices = Tensor::from_slice(&(0..116).collect::<Vec<u32>>());
        assert!(backend.backup_from_device_all_layer(&(), &t).is_err());
        let mut t = transfer(&[3], &[0]);
        t.pool = PoolName::Swa;
        assert!(backend.backup_from_device_all_layer(&(), &t).is_err());
        let mut slots = page_slots(&[3]).to_vec();
        slots.swap(0, 1);
        let mut t = transfer(&[3], &[0]);
        t.device_indices = Tensor::from_slice(&slots);
        assert!(backend.backup_from_device_all_layer(&(), &t).is_err());
    }

    #[test]
    fn without_a_host_tier_nothing_is_copied() {
        let backend = GlmL2Backend::new(NoCopier, false);
        assert_eq!(backend.host_layer_num(PoolName::Kv), 0);
        assert!(backend.backup_from_device_all_layer(&(), &transfer(&[1], &[0])).is_err());
    }

    /// The batched copies move exactly the bytes of each page's layers, whatever runs the
    /// pages form.
    #[test]
    fn the_batched_copies_are_the_pages_layer_by_layer() {
        use super::cuda::{DeviceKv, HostPools, LayerGroup};
        if !glm53_kernels::is_stub_build() {
            return; // pins memory
        }
        let kv = DeviceKv {
            groups: vec![
                LayerGroup { bases: vec![1 << 40, 5 << 40, 3 << 40], row_bytes: 576 },
                LayerGroup { bases: vec![7 << 40, 9 << 40], row_bytes: 132 },
            ],
            pages: 64,
            forward: 0,
        };
        let pools = HostPools::new(&kv, 32).unwrap();
        assert_eq!(HostPools::page_bytes(&kv), 128 * (3 * 576 + 2 * 132));
        let pairs = [(9, 4), (7, 2), (8, 3), (20, 5), (1, 31), (63, 0)];
        for to_host in [true, false] {
            let mut want: Vec<(u64, usize, usize)> = Vec::new();
            for (g, group) in kv.groups.iter().enumerate() {
                let item = group.row_bytes as usize * 128;
                for (layer, base) in group.bases.iter().enumerate() {
                    for &(d, h) in &pairs {
                        want.push((base + u64::from(d) * item as u64, pools.host_address(g, layer, h), item));
                    }
                }
            }
            let mut got: Vec<(u64, usize, usize)> = Vec::new();
            let copies = pools.copy_list(to_host, &pairs);
            assert_eq!(copies.len(), (3 + 2) * 4, "four runs");
            for (dst, src, bytes) in copies {
                let (device, host) = if to_host { (src, dst) } else { (dst, src) };
                let item = if kv.groups[0].bases.iter().any(|b| (*b..*b + (1 << 40)).contains(&(device as u64))) { 576 * 128 } else { 132 * 128 };
                assert_eq!(bytes % item, 0);
                got.extend((0..bytes / item).map(|i| ((device + i * item) as u64, host + i * item, item)));
            }
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(got, want);
        }
    }
}
