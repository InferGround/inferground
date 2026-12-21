//! The worker's host-tier (L2) backend for HY4's prefix cache.
//!
//! Copied from GLM-5.3's `capacity_l2.rs` (itself adapted from
//! DeepSeek-V4-Pro's `pro_l2_backend.rs`), per the model isolation rule: nothing here links
//! to another model's code. The controller (inferground-cache `HiCacheController`, SGLang's
//! `HiCacheController`) hands the backend token-slot tensors in whole 128-token pages. HY4
//! caches one tree pool (`PoolName::Kv`), whose device page is one arena block across every
//! KV layer: the 78 MLA layers (576 FP8 bytes per token) and the 21 indexer-key layers (132
//! bytes per token), 79 and 22 with the MTP head. The DFly2 drafter keeps no per-token KV of
//! its own (it attends over the target layers' slots), so these are all the bytes a page
//! holds. A host page holds the same bytes, so the backend
//! reports one host "layer" per pool: a backup or a load moves whole pages, every layer at
//! once, and the forward waits for the whole load before the request's prefill.
//!
//! [`Hy4L2Backend`] turns a transfer into `(device page, host page)` pairs and asks its
//! [`PageCopier`] to copy them: the CUDA copier ([`cuda::CudaCopier`]) issues
//! `hy4-kvio-cuda::transfer_items` on the controller's side streams; the tests copy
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
#[cfg_attr(not(test), allow(dead_code))]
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
        Err("the device-only HY4 prefix cache has no host tier".into())
    }
}

/// The worker cache's backend type.
pub type WorkerL2 = Hy4L2Backend<AnyCopier>;

/// The worker's [`L2Backend`] over a [`PageCopier`].
pub struct Hy4L2Backend<C> {
    copier: C,
    /// Whether the copier backs a host tier (else every copy is refused).
    host: bool,
}

impl<C: PageCopier> Hy4L2Backend<C> {
    pub fn new(copier: C, host: bool) -> Self {
        Self { copier, host }
    }

    /// The transfer's `(device page, host page)` pairs.
    fn pairs(transfer: &L2Transfer) -> Result<Vec<(u32, u32)>, BackendError> {
        if transfer.pool != PoolName::Kv {
            return Err(BackendError(format!("HY4 caches one pool, not {:?}", transfer.pool)));
        }
        if transfer.draft_depth.is_some() {
            return Err(BackendError("HY4 has no packed draft pool (its MTP layer is a KV layer; DFly2 keeps no KV)".into()));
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

impl<C: PageCopier> L2Backend for Hy4L2Backend<C> {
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
#[cfg_attr(not(test), allow(dead_code))]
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
    /// When set, waiting for an event recorded under `hold` blocks until `hold` is cleared
    /// (another thread clears it: a slow device copy) instead of returning at once.
    pub(crate) block_on_sync: std::sync::atomic::AtomicBool,
}

#[cfg(test)]
impl MemoryCopier {
    /// What a device page holds before anything wrote it: a value only that page has, so a
    /// load-back into another page shows where its bytes came from.
    pub(crate) fn seed(page: u32) -> u64 {
        0x6879_0000_0000_0000 | u64::from(page)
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
        event.store(self.hold.load(Relaxed), Relaxed);
    }
    fn wait_event(&self, _stream: Option<&()>, _event: &Self::Event) {}
    fn query(&self, event: &Self::Event) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        !(event.load(Relaxed) && self.hold.load(Relaxed))
    }
    fn synchronize(&self, _stream: &()) {}
    fn synchronize_event(&self, event: &Self::Event) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.block_on_sync.load(Relaxed) {
            while !PageCopier::query(self, event) {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }
    fn copy_pages(&self, _stream: &(), to_host: bool, pairs: &[(u32, u32)]) -> Result<(), String> {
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
        self.log.lock().unwrap().push((to_host, pairs.len()));
        Ok(())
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

/// The CUDA copier: kvio's whole-item kernel (`transfer_items`, one warp per item) between
/// the rank's resident KV layers and pinned, mapped host pools, on the controller's side
/// streams.
pub mod cuda {
    use std::sync::Mutex;

    use hy4_kernels::{DeviceBuf, Event as XEvent, Stream as XStream};
    use inferground_cache::PoolName;
    use hy4_kvio_cuda::{transfer_items, ItemAddr, Items};

    use super::{PageCopier, PAGE};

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

    /// A CUDA stream the copier shares across threads (the cache runs on the worker's step
    /// thread; CUDA stream handles are thread-safe).
    pub struct Stream(XStream);
    // SAFETY: CUDA stream handles may be used from any host thread.
    unsafe impl Sync for Stream {}

    pub struct Event(XEvent);
    // SAFETY: CUDA event handles may be used from any host thread.
    unsafe impl Sync for Event {}

    struct Group {
        layers: u32,
        item_bytes: i64,
        /// Device array of each layer's base address.
        table: DeviceBuf,
        /// `[layer][host page][item]`, pinned and mapped.
        host: DeviceBuf,
        /// Its host address, for the disk tier's page reads and writes.
        host_addr: usize,
    }

    /// Index arrays of copies in flight, reused once their event completes.
    struct InFlight {
        done: XEvent,
        indices: DeviceBuf,
    }

    pub struct CudaCopier {
        groups: Vec<Group>,
        device_pages: u32,
        host_pages: u32,
        forward: usize,
        in_flight: Mutex<Vec<InFlight>>,
        /// Pinned index arrays of finished copies, kept for reuse (freeing pinned memory
        /// synchronizes the device).
        spare: Mutex<Vec<DeviceBuf>>,
    }

    // SAFETY: the device tables and host pools are only read by enqueued kernels and never
    // resized; the index arrays are behind mutexes.
    unsafe impl Sync for CudaCopier {}
    unsafe impl Send for CudaCopier {}
    unsafe impl Sync for InFlight {}

    fn err(context: &str, value: impl std::fmt::Display) -> String {
        format!("HY4 host tier: {context}: {value}")
    }

    impl CudaCopier {
        /// Bytes of one host page (every layer of one 128-token block).
        pub fn page_bytes(kv: &DeviceKv) -> u64 {
            kv.groups.iter().map(|g| g.bases.len() as u64 * u64::from(g.row_bytes) * u64::from(PAGE)).sum()
        }

        /// Pin `host_pages` host pages of every layer group (allocated once, here).
        pub fn new(kv: &DeviceKv, host_pages: u32) -> Result<Self, String> {
            if host_pages == 0 {
                return Err(err("host pages", "none"));
            }
            let mut groups = Vec::new();
            for g in &kv.groups {
                let item_bytes = i64::from(g.row_bytes) * i64::from(PAGE);
                if item_bytes % 8 != 0 || g.bases.is_empty() {
                    return Err(err("layer group", format!("{} layers of {} bytes", g.bases.len(), g.row_bytes)));
                }
                let bases: Vec<u8> = g.bases.iter().flat_map(|base| base.to_le_bytes()).collect();
                let mut table = DeviceBuf::alloc(bases.len()).map_err(|e| err("layer table", e))?;
                table.write(0, &bases).map_err(|e| err("layer table", e))?;
                let host_bytes = usize::try_from(g.bases.len() as u64 * u64::from(host_pages) * item_bytes as u64)
                    .map_err(|e| err("host bytes", e))?;
                let host = DeviceBuf::alloc_pinned(host_bytes).map_err(|e| err("pinned host pool", e))?;
                let host_addr = host.host_bytes().ok_or_else(|| err("pinned host pool", "no host view"))?.as_ptr() as usize;
                groups.push(Group { layers: g.bases.len() as u32, item_bytes, table, host, host_addr });
            }
            Ok(Self {
                groups,
                device_pages: kv.pages,
                host_pages,
                forward: kv.forward,
                in_flight: Mutex::new(Vec::new()),
                spare: Mutex::new(Vec::new()),
            })
        }

        /// Move the index arrays of finished copies to the spares.
        fn reap(&self) {
            let mut in_flight = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            let mut spare = self.spare.lock().unwrap_or_else(|e| e.into_inner());
            let mut i = 0;
            while i < in_flight.len() {
                if matches!(in_flight[i].done.query(), Ok(true)) {
                    spare.push(in_flight.swap_remove(i).indices);
                } else {
                    i += 1;
                }
            }
        }

        /// A pinned array of at least `bytes` (a spare when one is large enough).
        fn indices(&self, bytes: usize) -> Result<DeviceBuf, String> {
            let mut spare = self.spare.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(at) = spare.iter().position(|b| b.bytes() >= bytes) {
                return Ok(spare.swap_remove(at));
            }
            DeviceBuf::alloc_pinned(bytes.next_power_of_two().max(64 << 10)).map_err(|e| err("index arrays", e))
        }

        fn forward(&self) -> XStream {
            XStream::from_raw(self.forward as *mut std::ffi::c_void)
        }

        fn locate(&self, slot: u32, len: usize) -> usize {
            let page = (slot / PAGE) as usize;
            let expected: usize = self.groups.iter().map(|g| g.layers as usize * g.item_bytes as usize).sum();
            assert!(page < self.host_pages as usize && len == expected, "a host page outside its pool");
            page
        }
    }

    /// The disk tier reads and writes whole host pages: every layer of group 0, then of
    /// group 1, layer after layer.
    impl inferground_cache::storage::HostPageIo for CudaCopier {
        fn page_bytes(&self, pool: PoolName) -> usize {
            if pool != PoolName::Kv {
                return 0;
            }
            self.groups.iter().map(|g| g.layers as usize * g.item_bytes as usize).sum()
        }
        fn read_page(&self, _pool: PoolName, slot: u32, dst: &mut [u8]) {
            let page = self.locate(slot, dst.len());
            let mut at = 0;
            for g in &self.groups {
                let item = g.item_bytes as usize;
                for layer in 0..g.layers as usize {
                    let src = g.host_addr + (layer * self.host_pages as usize + page) * item;
                    // SAFETY: inside the pinned pool; the controller never moves a page to or
                    // from storage while a device copy uses it.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst[at..].as_mut_ptr(), item) };
                    at += item;
                }
            }
        }
        fn write_page(&self, _pool: PoolName, slot: u32, src: &[u8]) {
            let page = self.locate(slot, src.len());
            let mut at = 0;
            for g in &self.groups {
                let item = g.item_bytes as usize;
                for layer in 0..g.layers as usize {
                    let dst = g.host_addr + (layer * self.host_pages as usize + page) * item;
                    // SAFETY: as `read_page`.
                    unsafe { std::ptr::copy_nonoverlapping(src[at..].as_ptr(), dst as *mut u8, item) };
                    at += item;
                }
            }
        }
    }

    impl PageCopier for CudaCopier {
        type Stream = Stream;
        type Event = Event;

        fn new_stream(&self) -> Stream {
            Stream(XStream::new_nonblocking().expect("HY4 host tier: a copy stream"))
        }
        fn new_event(&self, _enable_timing: bool) -> Event {
            Event(XEvent::new_disable_timing().expect("HY4 host tier: a copy event"))
        }
        /// `None`: the forward stream, which wrote the KV a backup reads and may still read
        /// pages a load-back reuses.
        fn record(&self, event: &Event, stream: Option<&Stream>) {
            let done = match stream {
                Some(stream) => event.0.record(&stream.0),
                None => event.0.record(&self.forward()),
            };
            done.expect("HY4 host tier: record a copy event");
        }
        fn wait_event(&self, stream: Option<&Stream>, event: &Event) {
            let done = match stream {
                Some(stream) => event.0.wait_on(&stream.0),
                None => event.0.wait_on(&self.forward()),
            };
            done.expect("HY4 host tier: wait on a copy event");
        }
        fn query(&self, event: &Event) -> bool {
            event.0.query().unwrap_or(false)
        }
        fn synchronize(&self, stream: &Stream) {
            let done = XEvent::new_disable_timing().and_then(|e| e.record(&stream.0).and_then(|()| e.sync()));
            done.expect("HY4 host tier: drain a copy stream");
            self.reap();
        }
        fn synchronize_event(&self, event: &Event) {
            event.0.sync().expect("HY4 host tier: wait for a copy event");
            self.reap();
        }

        fn copy_pages(&self, stream: &Stream, to_host: bool, pairs: &[(u32, u32)]) -> Result<(), String> {
            if pairs.iter().any(|&(d, h)| d >= self.device_pages || h >= self.host_pages) {
                return Err(err("copy outside the pools", format!("{} pairs", pairs.len())));
            }
            self.reap();
            // Index arrays in mapped pinned memory: [device pages | host pages] as i64.
            let n = pairs.len();
            let mut bytes = Vec::with_capacity(16 * n);
            bytes.extend(pairs.iter().flat_map(|&(d, _)| i64::from(d).to_le_bytes()));
            bytes.extend(pairs.iter().flat_map(|&(_, h)| i64::from(h).to_le_bytes()));
            let mut indices = self.indices(bytes.len())?;
            indices.write(0, &bytes).map_err(|e| err("index arrays", e))?;
            let device_indices = indices.ptr() as u64;
            let host_indices = device_indices + 8 * n as u64;
            for g in &self.groups {
                let device = ItemAddr::Table { k_table: g.table.ptr() as u64, v_table: None };
                let host = ItemAddr::LayerFirst {
                    k: g.host.ptr() as u64,
                    v: None,
                    layer_dim_bytes: i64::from(self.host_pages) * g.item_bytes,
                };
                let (src, dst, src_indices, dst_indices) =
                    if to_host { (device, host, device_indices, host_indices) } else { (host, device, host_indices, device_indices) };
                let items = Items {
                    src,
                    dst,
                    src_indices,
                    dst_indices,
                    num_items: n as i64,
                    item_bytes: g.item_bytes,
                    start_layer: 0,
                    num_layers: i64::from(g.layers),
                };
                // SAFETY: the layer tables, the device layers and the host pools live as long
                // as the copier; the index arrays stay in `in_flight` until the event recorded
                // after the copies completes.
                unsafe { transfer_items(&items, stream.0.as_raw()) }.map_err(|e| err("transfer_items", e))?;
            }
            let done = XEvent::new_disable_timing().map_err(|e| err("copy event", e))?;
            done.record(&stream.0).map_err(|e| err("copy event", e))?;
            self.in_flight.lock().unwrap_or_else(|e| e.into_inner()).push(InFlight { done, indices });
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
        let backend = Hy4L2Backend::new(MemoryCopier::default(), true);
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
        let backend = Hy4L2Backend::new(MemoryCopier::default(), true);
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
        let backend = Hy4L2Backend::new(NoCopier, false);
        assert_eq!(backend.host_layer_num(PoolName::Kv), 0);
        assert!(backend.backup_from_device_all_layer(&(), &transfer(&[1], &[0])).is_err());
    }
}
