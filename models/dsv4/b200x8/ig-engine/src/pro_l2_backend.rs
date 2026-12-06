//! The worker's host-tier (L2) backend.
//!
//! The controller (inferground-cache `HiCacheController`, SGLang 297e's
//! `HiCacheController`) hands the backend token-slot index tensors in whole
//! 256-token pages; Pro's pools are declared with one physical row per tree
//! page (or 16 state rows per SWA page), so every copy moves whole pages.
//! [`ProL2Backend`] turns a transfer into `(device page, host page)` pairs and
//! asks its [`PageCopier`] to copy them, one pool layer at a time: the CUDA
//! copier (integration) issues `inferground-kvio-cuda::transfer_items` on a
//! side stream; the tests copy in memory.
//!
//! Pro's Full anchor (`PoolName::Kv`) owns no bytes (its KV lives in the C4,
//! indexer and C128 sidecars), so its transfers copy nothing.

use std::collections::HashMap;

use inferground_cache::hicache::{BackendError, L2Backend, L2Transfer};
use inferground_cache::radix::tensor::Tensor;
use inferground_cache::PoolName;

/// Tree page tokens.
const PAGE: u32 = 256;

/// The device side of page copies: streams, events and whole-page copies of
/// one pool layer.
pub trait PageCopier: Send + Sync + 'static {
    type Stream: Send + Sync;
    type Event: Send + Sync;
    fn new_stream(&self) -> Self::Stream;
    fn new_event(&self, enable_timing: bool) -> Self::Event;
    /// `None`: the forward stream (see `L2Backend::record`).
    fn record(&self, event: &Self::Event, stream: Option<&Self::Stream>);
    fn wait_event(&self, stream: Option<&Self::Stream>, event: &Self::Event);
    fn query(&self, event: &Self::Event) -> bool;
    fn synchronize(&self, stream: &Self::Stream);
    fn synchronize_event(&self, event: &Self::Event);
    /// Copy pool `pool`'s layer `layer` page by page on `stream`:
    /// `pairs[i] = (device page, host page)`, device to host when `to_host`.
    fn copy_pages(
        &self,
        stream: &Self::Stream,
        to_host: bool,
        pool: PoolName,
        layer: u32,
        pairs: &[(u32, u32)],
    ) -> Result<(), String>;
}

/// A copier's stream or event behind one type, so the worker's cache has one
/// backend type whatever copies its pages ([`AnyCopier`]).
pub struct Opaque(Box<dyn std::any::Any + Send + Sync>);

impl Opaque {
    fn of<T: Send + Sync + 'static>(value: T) -> Self {
        Self(Box::new(value))
    }
    fn get<T: 'static>(&self) -> &T {
        self.0
            .downcast_ref::<T>()
            .expect("a stream or event of another page copier")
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
    fn copy_pages(
        &self,
        stream: &Opaque,
        to_host: bool,
        pool: PoolName,
        layer: u32,
        pairs: &[(u32, u32)],
    ) -> Result<(), String>;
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
    fn copy_pages(
        &self,
        stream: &Opaque,
        to_host: bool,
        pool: PoolName,
        layer: u32,
        pairs: &[(u32, u32)],
    ) -> Result<(), String> {
        PageCopier::copy_pages(self, stream.get(), to_host, pool, layer, pairs)
    }
}

/// Any [`PageCopier`] as one type.
pub struct AnyCopier(Box<dyn ErasedCopier>);

impl AnyCopier {
    pub fn new<C: PageCopier>(copier: C) -> Self
    where
        C::Stream: 'static,
        C::Event: 'static,
    {
        Self(Box::new(copier))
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
    fn copy_pages(
        &self,
        stream: &Opaque,
        to_host: bool,
        pool: PoolName,
        layer: u32,
        pairs: &[(u32, u32)],
    ) -> Result<(), String> {
        self.0.copy_pages(stream, to_host, pool, layer, pairs)
    }
}

/// A shared copier: the cache owns its copier, and one copier (its pinned
/// host pools) outlives the slot epochs that build a tree over it.
impl<C: PageCopier> PageCopier for std::sync::Arc<C> {
    type Stream = C::Stream;
    type Event = C::Event;
    fn new_stream(&self) -> Self::Stream {
        (**self).new_stream()
    }
    fn new_event(&self, enable_timing: bool) -> Self::Event {
        (**self).new_event(enable_timing)
    }
    fn record(&self, event: &Self::Event, stream: Option<&Self::Stream>) {
        (**self).record(event, stream)
    }
    fn wait_event(&self, stream: Option<&Self::Stream>, event: &Self::Event) {
        (**self).wait_event(stream, event)
    }
    fn query(&self, event: &Self::Event) -> bool {
        (**self).query(event)
    }
    fn synchronize(&self, stream: &Self::Stream) {
        (**self).synchronize(stream)
    }
    fn synchronize_event(&self, event: &Self::Event) {
        (**self).synchronize_event(event)
    }
    fn copy_pages(&self, stream: &Self::Stream, to_host: bool, pool: PoolName, layer: u32, pairs: &[(u32, u32)]) -> Result<(), String> {
        (**self).copy_pages(stream, to_host, pool, layer, pairs)
    }
}

/// A copier for a cache with no host tier: the controller is absent, so it is
/// never asked to copy (a call is an error, never a silent success).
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
    fn copy_pages(
        &self,
        _stream: &(),
        _to_host: bool,
        pool: PoolName,
        _layer: u32,
        _pairs: &[(u32, u32)],
    ) -> Result<(), String> {
        Err(format!("the device-only Pro prefix cache has no host tier ({pool:?})"))
    }
}

/// The worker cache's backend type.
pub type WorkerL2 = ProL2Backend<AnyCopier>;

/// The worker's [`L2Backend`] over a [`PageCopier`].
pub struct ProL2Backend<C> {
    copier: C,
    /// Layers each pool holds (on the device and the host alike).
    layers: HashMap<PoolName, u32>,
}

impl<C: PageCopier> ProL2Backend<C> {
    /// `layers`: every cached pool and its layer count (the spec's
    /// `PoolLayout::layers`).
    pub fn new(copier: C, layers: impl IntoIterator<Item = (PoolName, u32)>) -> Self {
        Self {
            copier,
            layers: layers.into_iter().collect(),
        }
    }

    pub fn copier(&self) -> &C {
        &self.copier
    }

    /// The transfer's `(device page, host page)` pairs.
    fn pairs(transfer: &L2Transfer) -> Result<Vec<(u32, u32)>, BackendError> {
        if transfer.draft_depth.is_some() {
            return Err(BackendError(
                "Pro has no packed draft pool (its NextN SWA is a sidecar)".into(),
            ));
        }
        let device = transfer.device_indices.to_vec();
        let host = transfer.host_indices.to_vec();
        if device.len() != host.len() {
            return Err(BackendError(format!(
                "{:?}: {} device slots against {} host slots",
                transfer.pool,
                device.len(),
                host.len()
            )));
        }
        let page_of = |slots: &[u32]| -> Option<u32> {
            let page = slots[0] / PAGE;
            slots
                .iter()
                .enumerate()
                .all(|(i, &slot)| slot == page * PAGE + i as u32)
                .then_some(page)
        };
        if !device.len().is_multiple_of(PAGE as usize) {
            return Err(BackendError(format!(
                "{:?}: {} slots are not whole pages",
                transfer.pool,
                device.len()
            )));
        }
        device
            .chunks(PAGE as usize)
            .zip(host.chunks(PAGE as usize))
            .map(|(d, h)| match (page_of(d), page_of(h)) {
                (Some(d), Some(h)) => Ok((d, h)),
                _ => Err(BackendError(format!(
                    "{:?}: a transfer page is not one pool page",
                    transfer.pool
                ))),
            })
            .collect()
    }

    fn layer(&self, transfer: &L2Transfer, layer: u32) -> Option<u32> {
        match &transfer.layer_mapper {
            Some(map) => map(layer),
            None => Some(layer),
        }
    }

    fn copy(
        &self,
        stream: &C::Stream,
        to_host: bool,
        transfer: &L2Transfer,
        layers: std::ops::Range<u32>,
    ) -> Result<(), BackendError> {
        if transfer.pool == PoolName::Kv {
            return Ok(());
        }
        let pairs = Self::pairs(transfer)?;
        if pairs.is_empty() {
            return Ok(());
        }
        let owned = self.host_layer_num(transfer.pool);
        for layer in layers {
            let Some(local) = self.layer(transfer, layer).filter(|&l| l < owned) else {
                continue;
            };
            self.copier
                .copy_pages(stream, to_host, transfer.pool, local, &pairs)
                .map_err(BackendError)?;
        }
        Ok(())
    }
}

impl<C: PageCopier> L2Backend for ProL2Backend<C> {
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
        let layers = self.host_layer_num(transfer.pool);
        self.copy(stream, true, transfer, 0..layers)
    }

    fn load_to_device_per_layer(
        &self,
        stream: &Self::Stream,
        transfer: &L2Transfer,
        layer: u32,
    ) -> Result<(), BackendError> {
        self.copy(stream, false, transfer, layer..layer + 1)
    }

    fn host_layer_num(&self, pool: PoolName) -> u32 {
        self.layers.get(&pool).copied().unwrap_or(0)
    }
}

/// Tensor of the token slots of whole pages (test and caller helper).
pub fn page_slots(pages: &[u32]) -> Tensor {
    let slots: Vec<u32> = pages
        .iter()
        .flat_map(|&page| (0..PAGE).map(move |i| page * PAGE + i))
        .collect();
    Tensor::from_slice(&slots)
}

/// Test copier: device and host pages as one value per (pool, layer, page);
/// copies complete at once and are logged.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct MemoryCopier {
    pub(crate) device: std::sync::Mutex<HashMap<(PoolName, u32, u32), u64>>,
    pub(crate) host: std::sync::Mutex<HashMap<(PoolName, u32, u32), u64>>,
    pub(crate) log: std::sync::Mutex<Vec<(bool, PoolName, u32, usize)>>,
}

/// The test copier's host pages for the disk tier: one u64 per layer.
#[cfg(test)]
pub(crate) struct MemoryHostIo {
    pub(crate) memory: std::sync::Arc<MemoryCopier>,
    pub(crate) layers: HashMap<PoolName, u32>,
}

#[cfg(test)]
impl inferground_cache::storage::HostPageIo for MemoryHostIo {
    fn page_bytes(&self, pool: PoolName) -> usize {
        self.layers.get(&pool).map_or(0, |&layers| layers as usize * 8)
    }
    fn read_page(&self, pool: PoolName, slot: u32, dst: &mut [u8]) {
        let host = self.memory.host.lock().unwrap();
        for (layer, chunk) in dst.chunks_exact_mut(8).enumerate() {
            let value = host.get(&(pool, layer as u32, slot / PAGE)).copied().unwrap_or(0);
            chunk.copy_from_slice(&value.to_le_bytes());
        }
    }
    fn write_page(&self, pool: PoolName, slot: u32, src: &[u8]) {
        let mut host = self.memory.host.lock().unwrap();
        for (layer, chunk) in src.chunks_exact(8).enumerate() {
            host.insert((pool, layer as u32, slot / PAGE), u64::from_le_bytes(chunk.try_into().unwrap()));
        }
    }
}

#[cfg(test)]
impl MemoryCopier {
    /// What a device page holds before anything wrote it: a value only that
    /// (pool, layer, page) has, so a load-back into another page shows where
    /// its bytes came from.
    pub(crate) fn seed(pool: PoolName, layer: u32, page: u32) -> u64 {
        let pool = match pool {
            PoolName::Kv => 0,
            PoolName::Swa => 1,
            PoolName::Sidecar(id) => 8 + u64::from(id),
            _ => 2,
        };
        (pool << 48) | (u64::from(layer) << 32) | u64::from(page)
    }
}


#[cfg(test)]
impl PageCopier for MemoryCopier {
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
    fn copy_pages(
        &self,
        _stream: &(),
        to_host: bool,
        pool: PoolName,
        layer: u32,
        pairs: &[(u32, u32)],
    ) -> Result<(), String> {
        let (mut device, mut host) = (self.device.lock().unwrap(), self.host.lock().unwrap());
        for &(d, h) in pairs {
            if to_host {
                let value = device.get(&(pool, layer, d)).copied().unwrap_or_else(|| MemoryCopier::seed(pool, layer, d));
                host.insert((pool, layer, h), value);
            } else {
                let value = *host
                    .get(&(pool, layer, h))
                    .ok_or(format!("load of unbacked {pool:?} layer {layer} page {h}"))?;
                device.insert((pool, layer, d), value);
            }
        }
        self.log.lock().unwrap().push((to_host, pool, layer, pairs.len()));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transfer(pool: PoolName, device: &[u32], host: &[u32]) -> L2Transfer {
        L2Transfer {
            pool,
            host_indices: page_slots(host),
            device_indices: page_slots(device),
            layer_mapper: None,
            draft_depth: None,
        }
    }

    #[test]
    fn a_backup_and_its_load_back_move_whole_pages_of_every_layer() {
        let (c4, swa) = (PoolName::Sidecar(1), PoolName::Swa);
        let backend = ProL2Backend::new(MemoryCopier::default(), [(PoolName::Kv, 61), (c4, 3), (swa, 2)]);
        {
            let mut device = backend.copier().device.lock().unwrap();
            for layer in 0..3 {
                for page in [5, 9] {
                    device.insert((c4, layer, page), u64::from(layer * 100 + page));
                }
            }
            for layer in 0..2 {
                device.insert((swa, layer, 4), u64::from(1000 + layer));
            }
        }
        // Device pages 5, 9 back up to host pages 0, 1; SWA page 4 to host page 7.
        backend
            .backup_from_device_all_layer(&(), &transfer(c4, &[5, 9], &[0, 1]))
            .unwrap();
        backend
            .backup_from_device_all_layer(&(), &transfer(swa, &[4], &[7]))
            .unwrap();
        // The anchor owns no bytes: nothing is copied for it.
        backend
            .backup_from_device_all_layer(&(), &transfer(PoolName::Kv, &[5, 9], &[0, 1]))
            .unwrap();
        assert_eq!(
            backend.copier().log.lock().unwrap().len(),
            5,
            "three C4 layers and two SWA layers"
        );
        // Load back into other device pages, layer by layer; a layer the pool
        // does not own is skipped.
        for layer in 0..4 {
            backend
                .load_to_device_per_layer(&(), &transfer(c4, &[20, 21], &[0, 1]), layer)
                .unwrap();
            backend
                .load_to_device_per_layer(&(), &transfer(swa, &[30], &[7]), layer)
                .unwrap();
        }
        let device = backend.copier().device.lock().unwrap();
        for layer in 0..3 {
            assert_eq!(device[&(c4, layer, 20)], u64::from(layer * 100 + 5));
            assert_eq!(device[&(c4, layer, 21)], u64::from(layer * 100 + 9));
        }
        assert_eq!((device[&(swa, 0, 30)], device[&(swa, 1, 30)]), (1000, 1001));
        assert!(!device.contains_key(&(c4, 3, 20)), "C4 owns three layers");
    }

    #[test]
    fn partial_pages_draft_pools_and_mismatched_sides_are_refused() {
        let pool = PoolName::Sidecar(1);
        let backend = ProL2Backend::new(MemoryCopier::default(), [(pool, 1)]);
        let mut partial = transfer(pool, &[1], &[2]);
        partial.device_indices = Tensor::from_slice(&(256..300).collect::<Vec<u32>>());
        partial.host_indices = Tensor::from_slice(&(512..556).collect::<Vec<u32>>());
        assert!(backend.backup_from_device_all_layer(&(), &partial).is_err());
        let mut draft = transfer(pool, &[1], &[2]);
        draft.draft_depth = Some(0);
        assert!(backend.load_to_device_per_layer(&(), &draft, 0).is_err());
        assert!(backend
            .backup_from_device_all_layer(&(), &transfer(pool, &[1, 2], &[3]))
            .is_err());
        let mut shifted = transfer(pool, &[1], &[2]);
        shifted.device_indices = Tensor::from_slice(&(257..513).collect::<Vec<u32>>());
        assert!(backend.backup_from_device_all_layer(&(), &shifted).is_err());
    }

    #[test]
    fn a_layer_mapper_picks_the_pool_local_layer() {
        let pool = PoolName::Sidecar(2);
        let backend = ProL2Backend::new(MemoryCopier::default(), [(pool, 2)]);
        backend.copier().host.lock().unwrap().insert((pool, 1, 3), 42);
        let mut mapped = transfer(pool, &[8], &[3]);
        // Model layer 7 is the pool's local layer 1; others are not in the pool.
        mapped.layer_mapper = Some(std::sync::Arc::new(|layer| (layer == 7).then_some(1)));
        for layer in 0..10 {
            backend.load_to_device_per_layer(&(), &mapped, layer).unwrap();
        }
        assert_eq!(backend.copier().device.lock().unwrap()[&(pool, 1, 8)], 42);
        assert_eq!(backend.copier().log.lock().unwrap().len(), 1);
    }
}

/// The CUDA copier: kvio's whole-item kernel (`transfer_items`, one warp per
/// item, as SGLang's `DeepSeekV4PagedHostPool`) between the worker's resident
/// device pools and pinned, mapped host pools, on side streams.
pub mod cuda {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use inferground_cache::spec::{DevicePoolView, PoolDecl};
    use inferground_cache::PoolName;
    use inferground_kvio_cuda::{transfer_items, ItemAddr, Items};
    use ig_kernels::{DeviceBuf, SideStream, XEvent};

    use super::PageCopier;

    /// A CUDA stream handle the copier shares across threads (the cache runs
    /// on the worker's step thread; CUDA stream handles are thread-safe).
    pub struct Stream(SideStream);
    // SAFETY: CUDA stream handles may be used from any host thread.
    unsafe impl Sync for Stream {}

    /// A CUDA event destroyed when dropped. `XEvent` is released only by an
    /// explicit `destroy`, and the host tier makes an event for every copy
    /// (its own per pool and layer, and the cache controller's per
    /// operation): merely dropped, each one stayed in the driver, so the
    /// worker's host memory grew with every backup and load-back.
    struct OwnedEvent(Option<XEvent>);

    impl OwnedEvent {
        fn new() -> Result<Self, String> {
            XEvent::new().map(|event| Self(Some(event))).map_err(|e| err("copy event", e))
        }

        fn get(&self) -> &XEvent {
            self.0.as_ref().expect("a live copy event")
        }
    }

    impl Drop for OwnedEvent {
        fn drop(&mut self) {
            if let Some(event) = self.0.take() {
                // An event recorded but not yet complete is released once
                // the device completes it.
                if let Err(error) = event.destroy() {
                    eprintln!("Pro host tier: could not destroy a copy event: {error}");
                }
            }
        }
    }

    pub struct Event(OwnedEvent);
    // SAFETY: CUDA event handles may be used from any host thread.
    unsafe impl Sync for Event {}

    struct Pool {
        layers: u32,
        item_bytes: i64,
        device_pages: u32,
        /// Device array of each layer's base address.
        table: DeviceBuf,
        host_pages: u32,
        /// `[layer][host page][item]`, pinned and mapped.
        host: DeviceBuf,
        /// Its host address, for the disk tier's page reads and writes.
        host_addr: usize,
    }

    /// Index arrays of copies in flight, released once their event completes.
    struct InFlight {
        done: OwnedEvent,
        /// Held (never read) until `done` completes.
        _indices: DeviceBuf,
    }
    // SAFETY: as `Event`; the buffer is pinned host memory nothing else aliases.
    unsafe impl Sync for InFlight {}

    pub struct CudaCopier {
        pools: HashMap<PoolName, Pool>,
        in_flight: Mutex<Vec<InFlight>>,
    }

    // SAFETY: the pools' device buffers are only read by enqueued kernels and
    // never resized; `in_flight` is behind a mutex.
    unsafe impl Sync for CudaCopier {}

    fn err(context: &str, value: impl std::fmt::Display) -> String {
        format!("Pro host tier: {context}: {value}")
    }

    impl CudaCopier {
        /// `decls`: the shared pool declarations; `views`: the worker's
        /// resident device buffers of the same pools; `host_pages`: each
        /// pool's host pages (its anchor's count). A pool's device rows must
        /// be laid out as its declaration says: whole pages of
        /// `rows_per_page * row_bytes` bytes, page after page.
        pub fn new(decls: &[PoolDecl], views: &[DevicePoolView], host_pages: impl Fn(PoolName) -> u32) -> Result<Self, String> {
            let mut pools = HashMap::new();
            for decl in decls.iter().filter(|decl| decl.name != PoolName::Kv) {
                let view = views.iter().find(|view| view.name == decl.name)
                    .ok_or_else(|| err("no device view", format!("{:?}", decl.name)))?;
                let layout = decl.layout;
                if layout.split_kv || view.layer_bases.len() != layout.layers as usize || view.layer_bases.iter().any(|(_, v)| v.is_some()) {
                    return Err(err("device layers differ from the declaration", format!("{:?}", decl.name)));
                }
                let item_bytes = i64::from(layout.rows_per_page) * i64::from(layout.row_bytes);
                // Whole-page pools declare one row per page (its stride);
                // state pools declare their rows. Either way rows are packed.
                if view.row_stride_bytes != u64::from(layout.row_bytes) || item_bytes % 8 != 0 {
                    return Err(err("device rows are not the declared rows", format!(
                        "{:?}: stride {} against {} bytes", decl.name, view.row_stride_bytes, layout.row_bytes)));
                }
                let device_pages = u32::try_from(view.num_rows / u64::from(layout.rows_per_page)).map_err(|e| err("device pages", e))?;
                let bases: Vec<u8> = view.layer_bases.iter().flat_map(|(base, _)| base.to_le_bytes()).collect();
                let mut table = DeviceBuf::alloc(bases.len()).map_err(|e| err("layer table", e))?;
                table.write(0, &bases).map_err(|e| err("layer table", e))?;
                let pages = host_pages(decl.name).max(1);
                let host_bytes = usize::try_from(u64::from(layout.layers) * u64::from(pages) * item_bytes as u64)
                    .map_err(|e| err("host bytes", e))?;
                let host = DeviceBuf::alloc_pinned(host_bytes).map_err(|e| err("pinned host pool", e))?;
                let host_addr = host.host_bytes(host_bytes).ok_or_else(|| err("pinned host pool", "no host view"))?.as_ptr() as usize;
                pools.insert(decl.name, Pool { layers: layout.layers, item_bytes, device_pages, table, host_pages: pages, host, host_addr });
            }
            Ok(Self { pools, in_flight: Mutex::new(Vec::new()) })
        }

        /// Release the index arrays of finished copies.
        fn reap(&self) {
            let mut in_flight = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            in_flight.retain(|entry| !matches!(entry.done.get().query_ready(), Ok(true)));
        }
    }

    /// The disk tier reads and writes whole host pages (every
    /// layer of one page, layer after layer).
    impl inferground_cache::storage::HostPageIo for CudaCopier {
        fn page_bytes(&self, pool: PoolName) -> usize {
            self.pools.get(&pool).map_or(0, |p| p.layers as usize * p.item_bytes as usize)
        }
        fn read_page(&self, pool: PoolName, slot: u32, dst: &mut [u8]) {
            let Some(p) = self.pools.get(&pool) else { return };
            let (page, item) = ((slot / 256) as usize, p.item_bytes as usize);
            assert!(page < p.host_pages as usize && dst.len() == p.layers as usize * item, "a host page outside its pool");
            for (layer, chunk) in dst.chunks_exact_mut(item).enumerate() {
                let at = p.host_addr + (layer * p.host_pages as usize + page) * item;
                // SAFETY: inside the pinned pool; the controller never moves a
                // page to or from storage while a device copy uses it.
                unsafe { std::ptr::copy_nonoverlapping(at as *const u8, chunk.as_mut_ptr(), item) };
            }
        }
        fn write_page(&self, pool: PoolName, slot: u32, src: &[u8]) {
            let Some(p) = self.pools.get(&pool) else { return };
            let (page, item) = ((slot / 256) as usize, p.item_bytes as usize);
            assert!(page < p.host_pages as usize && src.len() == p.layers as usize * item, "a host page outside its pool");
            for (layer, chunk) in src.chunks_exact(item).enumerate() {
                let at = p.host_addr + (layer * p.host_pages as usize + page) * item;
                // SAFETY: as `read_page`.
                unsafe { std::ptr::copy_nonoverlapping(chunk.as_ptr(), at as *mut u8, item) };
            }
        }
    }

    impl PageCopier for CudaCopier {
        type Stream = Stream;
        type Event = Event;

        fn new_stream(&self) -> Stream {
            Stream(SideStream::new().expect("Pro host tier: a copy stream"))
        }
        fn new_event(&self, _enable_timing: bool) -> Event {
            Event(OwnedEvent::new().expect("Pro host tier: a copy event"))
        }
        /// `None`: the worker's forward stream (the per-thread default stream).
        fn record(&self, event: &Event, stream: Option<&Stream>) {
            let done = match stream {
                Some(stream) => event.0.get().record_on(&stream.0),
                None => event.0.get().record(),
            };
            done.expect("Pro host tier: record a copy event");
        }
        fn wait_event(&self, stream: Option<&Stream>, event: &Event) {
            let done = match stream {
                Some(stream) => event.0.get().wait_on(&stream.0),
                None => event.0.get().wait(),
            };
            done.expect("Pro host tier: wait on a copy event");
        }
        fn query(&self, event: &Event) -> bool {
            event.0.get().query_ready().unwrap_or(false)
        }
        fn synchronize(&self, stream: &Stream) {
            stream.0.synchronize().expect("Pro host tier: drain a copy stream");
            self.reap();
        }
        fn synchronize_event(&self, event: &Event) {
            event.0.get().sync().expect("Pro host tier: wait for a copy event");
            self.reap();
        }

        fn copy_pages(&self, stream: &Stream, to_host: bool, pool: PoolName, layer: u32, pairs: &[(u32, u32)]) -> Result<(), String> {
            let p = self.pools.get(&pool).ok_or_else(|| err("copy of an undeclared pool", format!("{pool:?}")))?;
            if layer >= p.layers || pairs.iter().any(|&(d, h)| d >= p.device_pages || h >= p.host_pages) {
                return Err(err("copy outside the pool", format!("{pool:?} layer {layer}")));
            }
            self.reap();
            // Index arrays in mapped pinned memory: [device pages | host pages] as i64.
            let n = pairs.len();
            let mut bytes = Vec::with_capacity(16 * n);
            bytes.extend(pairs.iter().flat_map(|&(d, _)| i64::from(d).to_le_bytes()));
            bytes.extend(pairs.iter().flat_map(|&(_, h)| i64::from(h).to_le_bytes()));
            let mut indices = DeviceBuf::alloc_pinned(bytes.len()).map_err(|e| err("index arrays", e))?;
            indices.write(0, &bytes).map_err(|e| err("index arrays", e))?;
            let device_indices = indices.ptr() as u64;
            let host_indices = device_indices + 8 * n as u64;
            let device = ItemAddr::Table { k_table: p.table.ptr() as u64, v_table: None };
            let host = ItemAddr::LayerFirst { k: p.host.ptr() as u64, v: None, layer_dim_bytes: i64::from(p.host_pages) * p.item_bytes };
            let (src, dst, src_indices, dst_indices) = if to_host {
                (device, host, device_indices, host_indices)
            } else {
                (host, device, host_indices, device_indices)
            };
            let items = Items {
                src, dst, src_indices, dst_indices,
                num_items: n as i64, item_bytes: p.item_bytes, start_layer: i64::from(layer), num_layers: 1,
            };
            // SAFETY: the layer table, the device pools and the host pool
            // live as long as the copier; the index arrays stay alive in
            // `in_flight` until the event recorded after the copy completes.
            unsafe { transfer_items(&items, stream.0.raw()) }.map_err(|e| err("transfer_items", e))?;
            let done = OwnedEvent::new()?;
            done.get().record_on(&stream.0).map_err(|e| err("copy event", e))?;
            self.in_flight.lock().unwrap_or_else(|e| e.into_inner()).push(InFlight { done, _indices: indices });
            Ok(())
        }
    }

    /// GPU only (`cargo test -- --ignored`): a whole-page pool and a state
    /// pool, two layers each; pages backed up to the host and loaded into
    /// other device pages carry their bytes, and a stride the declaration
    /// does not describe is refused.
    #[cfg(test)]
    mod gpu_tests {
        use super::*;
        use inferground_cache::spec::{PoolLayout, PoolRole, TreeComponent};

        fn decl(name: PoolName, rows_per_page: u32, row_bytes: u32) -> PoolDecl {
            PoolDecl {
                name,
                label: "test",
                role: PoolRole::Primary(TreeComponent::Full),
                layout: PoolLayout { layers: 2, rows_per_page, row_bytes, split_kv: false },
            }
        }

        fn pattern(layer: u32, page: u32, bytes: usize) -> Vec<u8> {
            (0..bytes).map(|i| (i as u32).wrapping_mul(31).wrapping_add(layer * 7 + page * 13) as u8).collect()
        }

        #[test]
        #[ignore = "needs a GPU"]
        fn pages_round_trip_through_pinned_host_pools() {
            let pages = 10u32;
            let decls = [decl(PoolName::Swa, 1, 37_440), decl(PoolName::Sidecar(4), 16, 2_048)];
            let mut buffers = Vec::new();
            let mut views = Vec::new();
            for d in &decls {
                let item = (d.layout.rows_per_page * d.layout.row_bytes) as usize;
                let mut bases = Vec::new();
                for layer in 0..d.layout.layers {
                    let mut buf = DeviceBuf::alloc(item * pages as usize).unwrap();
                    for page in 0..pages {
                        buf.write(page as usize * item, &pattern(layer, page, item)).unwrap();
                    }
                    bases.push((buf.ptr() as u64, None));
                    buffers.push((d.name, layer, buf));
                }
                views.push(DevicePoolView {
                    name: d.name,
                    layer_bases: bases,
                    row_stride_bytes: u64::from(d.layout.row_bytes),
                    num_rows: u64::from(pages * d.layout.rows_per_page),
                });
            }
            let copier = CudaCopier::new(&decls, &views, |_| 4).unwrap();
            let stream = copier.new_stream();
            for d in &decls {
                for layer in 0..2 {
                    copier.copy_pages(&stream, true, d.name, layer, &[(3, 0), (5, 1)]).unwrap();
                    copier.copy_pages(&stream, false, d.name, layer, &[(7, 0), (8, 1)]).unwrap();
                }
            }
            copier.synchronize(&stream);
            for (name, layer, buf) in &buffers {
                let d = decls.iter().find(|d| d.name == *name).unwrap();
                let item = (d.layout.rows_per_page * d.layout.row_bytes) as usize;
                for (to, from) in [(7, 3), (8, 5)] {
                    let mut got = vec![0u8; item];
                    buf.read(to as usize * item, &mut got).unwrap();
                    assert_eq!(got, pattern(*layer, from, item), "{name:?} layer {layer} page {to}");
                }
            }
            // Out of range and a mismatched stride are refused.
            assert!(copier.copy_pages(&stream, true, PoolName::Swa, 2, &[(0, 0)]).is_err());
            assert!(copier.copy_pages(&stream, true, PoolName::Swa, 0, &[(pages, 0)]).is_err());
            let mut wrong = views.clone();
            wrong[1].row_stride_bytes += 16;
            assert!(CudaCopier::new(&decls, &wrong, |_| 4).is_err());
        }

        fn resident_kib() -> u64 {
            let statm = std::fs::read_to_string("/proc/self/statm").unwrap();
            statm.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() * 4
        }

        /// Every copy, and every event the cache controller asks for,
        /// releases its CUDA event: 40,000 of each leave the process's
        /// resident memory within 4 MiB of where it started. Each one used
        /// to stay in the driver, so a worker with a host tier grew with
        /// every backup and load-back.
        #[test]
        #[ignore = "needs a GPU"]
        fn copies_and_events_release_their_cuda_events() {
            let decls = [decl(PoolName::Swa, 1, 64)];
            let buf = DeviceBuf::alloc(64 * 4).unwrap();
            let views = [DevicePoolView {
                name: PoolName::Swa,
                layer_bases: vec![(buf.ptr() as u64, None), (buf.ptr() as u64, None)],
                row_stride_bytes: 64,
                num_rows: 4,
            }];
            let copier = CudaCopier::new(&decls, &views, |_| 4).unwrap();
            let stream = copier.new_stream();
            let round = |n: usize| {
                for i in 0..n {
                    copier.copy_pages(&stream, true, PoolName::Swa, (i % 2) as u32, &[(1, 2)]).unwrap();
                    let event = copier.new_event(false);
                    copier.record(&event, Some(&stream));
                    if i % 64 == 63 {
                        copier.synchronize(&stream);
                    }
                }
                copier.synchronize(&stream);
            };
            // The driver's and the allocator's own pools fill first.
            round(4_000);
            let before = resident_kib();
            round(40_000);
            let grown = resident_kib().saturating_sub(before);
            assert!(grown < 4 << 10, "resident memory grew {grown} KiB over 40,000 copies and events");
        }
    }

}
