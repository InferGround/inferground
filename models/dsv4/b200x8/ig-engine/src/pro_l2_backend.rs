//! The worker's host-tier (L2) backend.
//!
//! The controller (inferground-cache `HiCacheController`, SGLang 297e's
//! `HiCacheController`) hands the backend token-slot index tensors in whole
//! 256-token pages; Pro's pools are declared with one physical row per tree
//! page (or 16 state rows per SWA page), so every copy moves whole pages.
//! [`ProL2Backend`] turns a transfer into `(device page, host page)` pairs and
//! asks its [`PageCopier`] to copy them, one pool layer at a time: the CUDA
//! copier (integration) issues `dsv4pro-kvio-cuda::transfer_items` on a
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
/// copies complete at once and are logged. With `hold` set, no copy reports done (its event's
/// query is false), as a copy still in flight on the device.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct MemoryCopier {
    pub(crate) device: std::sync::Mutex<HashMap<(PoolName, u32, u32), u64>>,
    pub(crate) host: std::sync::Mutex<HashMap<(PoolName, u32, u32), u64>>,
    pub(crate) log: std::sync::Mutex<Vec<(bool, PoolName, u32, usize)>>,
    pub(crate) hold: std::sync::atomic::AtomicBool,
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
        !self.hold.load(std::sync::atomic::Ordering::SeqCst)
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

/// The CUDA copier: kvio's item kernel (`transfer_items`, one warp per item,
/// as SGLang's `DeepSeekV4PagedHostPool`) between the worker's resident
/// device pools and pinned, mapped host pools, on side streams. Each copy's
/// items are split into pieces and dealt over several streams, so a pool
/// with one item per copy (a window or a state page) is not left to one warp.
pub mod cuda {
    use std::collections::{HashMap, VecDeque};
    use std::sync::Mutex;

    use inferground_cache::spec::{DevicePoolView, PoolDecl};
    use inferground_cache::PoolName;
    use dsv4pro_kvio_cuda::{transfer_items, ItemAddr, Items};
    use ig_kernels::{DeviceBuf, SideStream, XEvent};

    use super::PageCopier;

    /// Streams each copy's items are dealt over. `transfer_items` launches
    /// at most two blocks of 32 warps, and a warp moves one 8-byte word per
    /// lane per round trip: a load-back reads pinned host memory over PCIe,
    /// so one launch holds too few reads in flight to fill the link.
    const LANES: usize = 8;
    /// Warps of one lane's launch: a copy is split into at least this many
    /// items per lane it uses.
    const WARPS_PER_LAUNCH: usize = 64;

    /// A copy stream: the stream the cache controller orders its work on,
    /// and the lanes a copy's items are dealt over, forked from it before
    /// the copy and joined back after it, so a copy is ordered on the stream
    /// as one launch on it would be. The cache shares it across threads (it
    /// runs on the worker's step thread; CUDA stream handles are
    /// thread-safe), but copies on one stream come from one thread at a time.
    pub struct Stream {
        main: SideStream,
        lanes: Vec<SideStream>,
        fork: OwnedEvent,
        joins: Vec<OwnedEvent>,
    }
    // SAFETY: CUDA stream and event handles may be used from any host thread.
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

    /// A copy's index arrays (pinned and mapped), reused once the event
    /// recorded after the copy completes. Allocating and releasing pinned
    /// memory per copy made the host wait on the device.
    struct IndexSlot {
        buf: DeviceBuf,
        done: OwnedEvent,
    }

    /// Index slots by size class (power-of-two bytes), oldest first.
    #[derive(Default)]
    struct IndexSlots(Vec<VecDeque<IndexSlot>>);

    impl IndexSlots {
        fn class(bytes: usize) -> usize {
            bytes.next_power_of_two().max(4096).trailing_zeros() as usize
        }

        /// The oldest slot of the class if its copy completed, else a new one.
        fn take(&mut self, bytes: usize) -> Result<IndexSlot, String> {
            let class = Self::class(bytes);
            if self.0.len() <= class {
                self.0.resize_with(class + 1, VecDeque::new);
            }
            if let Some(slot) = self.0[class].pop_front_if(|slot| matches!(slot.done.get().query_ready(), Ok(true))) {
                return Ok(slot);
            }
            Ok(IndexSlot {
                buf: DeviceBuf::alloc_pinned(1 << class).map_err(|e| err("index arrays", e))?,
                done: OwnedEvent::new()?,
            })
        }

        fn give(&mut self, slot: IndexSlot) {
            let class = slot.buf.bytes().trailing_zeros() as usize;
            self.0[class].push_back(slot);
        }
    }

    pub struct CudaCopier {
        pools: HashMap<PoolName, Pool>,
        indices: Mutex<IndexSlots>,
    }

    // SAFETY: the pools' device buffers are only read by enqueued kernels and
    // never resized; `indices` is behind a mutex.
    unsafe impl Sync for CudaCopier {}

    fn err(context: &str, value: impl std::fmt::Display) -> String {
        format!("Pro host tier: {context}: {value}")
    }

    /// Pieces each of a copy's `n` items is split into: enough for `target`
    /// items in all, each a whole number of 8-byte words and at least 256
    /// bytes (one pass of a warp), a multiple of 256 bytes where the item
    /// allows it. The pieces of an item are contiguous, so piece `j` of page
    /// `p` is item `p * pieces + j` of size `item_bytes / pieces` on both
    /// sides (a layer-first host pool and a device layer table alike).
    fn pieces(item_bytes: i64, n: usize, target: usize) -> i64 {
        let want = target.div_ceil(n.max(1)) as i64;
        if want <= 1 {
            return 1;
        }
        if item_bytes % 256 == 0 {
            let units = item_bytes / 256;
            return (want..=units).find(|&k| units % k == 0).unwrap_or(units);
        }
        (1..=want.min(item_bytes / 256)).rev().find(|&k| item_bytes % (8 * k) == 0).unwrap_or(1)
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
            Ok(Self { pools, indices: Mutex::new(IndexSlots::default()) })
        }

        fn indices(&self) -> std::sync::MutexGuard<'_, IndexSlots> {
            self.indices.lock().unwrap_or_else(|e| e.into_inner())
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
            let stream = || SideStream::new().expect("Pro host tier: a copy stream");
            let event = || OwnedEvent::new().expect("Pro host tier: a copy event");
            Stream {
                main: stream(),
                lanes: (0..LANES).map(|_| stream()).collect(),
                fork: event(),
                joins: (0..LANES).map(|_| event()).collect(),
            }
        }
        fn new_event(&self, _enable_timing: bool) -> Event {
            Event(OwnedEvent::new().expect("Pro host tier: a copy event"))
        }
        /// `None`: the worker's forward stream (the per-thread default stream).
        fn record(&self, event: &Event, stream: Option<&Stream>) {
            let done = match stream {
                Some(stream) => event.0.get().record_on(&stream.main),
                None => event.0.get().record(),
            };
            done.expect("Pro host tier: record a copy event");
        }
        fn wait_event(&self, stream: Option<&Stream>, event: &Event) {
            let done = match stream {
                Some(stream) => event.0.get().wait_on(&stream.main),
                None => event.0.get().wait(),
            };
            done.expect("Pro host tier: wait on a copy event");
        }
        fn query(&self, event: &Event) -> bool {
            event.0.get().query_ready().unwrap_or(false)
        }
        fn synchronize(&self, stream: &Stream) {
            stream.main.synchronize().expect("Pro host tier: drain a copy stream");
        }
        fn synchronize_event(&self, event: &Event) {
            event.0.get().sync().expect("Pro host tier: wait for a copy event");
        }

        fn copy_pages(&self, stream: &Stream, to_host: bool, pool: PoolName, layer: u32, pairs: &[(u32, u32)]) -> Result<(), String> {
            let p = self.pools.get(&pool).ok_or_else(|| err("copy of an undeclared pool", format!("{pool:?}")))?;
            if layer >= p.layers || pairs.iter().any(|&(d, h)| d >= p.device_pages || h >= p.host_pages) {
                return Err(err("copy outside the pool", format!("{pool:?} layer {layer}")));
            }
            if pairs.is_empty() {
                return Ok(());
            }
            let k = pieces(p.item_bytes, pairs.len(), WARPS_PER_LAUNCH * LANES);
            let n = pairs.len() * k as usize;
            let lanes = n.div_ceil(WARPS_PER_LAUNCH).clamp(1, stream.lanes.len().max(1));
            // Index arrays: [device items | host items] as i64.
            let mut bytes = Vec::with_capacity(16 * n);
            let items = |page: u32| (0..k).map(move |j| i64::from(page) * k + j);
            bytes.extend(pairs.iter().flat_map(|&(d, _)| items(d)).flat_map(i64::to_le_bytes));
            bytes.extend(pairs.iter().flat_map(|&(_, h)| items(h)).flat_map(i64::to_le_bytes));
            let mut slot = self.indices().take(bytes.len())?;
            let launched = (|| {
                slot.buf.write(0, &bytes).map_err(|e| err("index arrays", e))?;
                let device_indices = slot.buf.ptr() as u64;
                let host_indices = device_indices + 8 * n as u64;
                let device = ItemAddr::Table { k_table: p.table.ptr() as u64, v_table: None };
                let host = ItemAddr::LayerFirst { k: p.host.ptr() as u64, v: None, layer_dim_bytes: i64::from(p.host_pages) * p.item_bytes };
                let (src, dst, src_indices, dst_indices) = if to_host {
                    (device, host, device_indices, host_indices)
                } else {
                    (host, device, host_indices, device_indices)
                };
                if lanes > 1 {
                    stream.fork.get().record_on(&stream.main).map_err(|e| err("copy fork", e))?;
                }
                for lane in 0..lanes {
                    let (first, end) = (n * lane / lanes, n * (lane + 1) / lanes);
                    let on = if lanes > 1 { &stream.lanes[lane] } else { &stream.main };
                    if lanes > 1 {
                        stream.fork.get().wait_on(on).map_err(|e| err("copy fork", e))?;
                    }
                    let part = Items {
                        src, dst,
                        src_indices: src_indices + 8 * first as u64,
                        dst_indices: dst_indices + 8 * first as u64,
                        num_items: (end - first) as i64, item_bytes: p.item_bytes / k,
                        start_layer: i64::from(layer), num_layers: 1,
                    };
                    // SAFETY: the layer table, the device pools and the host
                    // pool live as long as the copier; the index arrays are
                    // not reused before the event recorded after the copy.
                    unsafe { transfer_items(&part, on.raw()) }.map_err(|e| err("transfer_items", e))?;
                    if lanes > 1 {
                        let join = stream.joins[lane].get();
                        join.record_on(on).map_err(|e| err("copy join", e))?;
                        join.wait_on(&stream.main).map_err(|e| err("copy join", e))?;
                    }
                }
                slot.done.get().record_on(&stream.main).map_err(|e| err("copy event", e))
            })();
            match launched {
                Ok(()) => {
                    self.indices().give(slot);
                    Ok(())
                }
                Err(error) => {
                    // Whatever was launched may still read the slot: keep it
                    // out of reuse until the stream drains, then let it go.
                    let _ = stream.main.synchronize();
                    stream.lanes.iter().for_each(|lane| drop(lane.synchronize()));
                    drop(slot);
                    Err(error)
                }
            }
        }
    }

    #[cfg(test)]
    mod piece_tests {
        use super::pieces;

        #[test]
        fn pieces_fill_the_launches_in_whole_words() {
            // One window item per copy: 256-byte pieces, enough for 512 warps or all it has.
            assert_eq!(pieces(149_760, 1, 512), 585);
            assert_eq!(pieces(131_072, 1, 512), 512);
            assert_eq!(pieces(32_768, 1, 512), 128);
            // Full pages: a copy of 500 items needs few pieces.
            assert_eq!(pieces(37_440, 500, 512), 2);
            assert_eq!(pieces(8_448, 500, 512), 3);
            assert_eq!(pieces(1_728, 500, 512), 2);
            // Enough items already, or items too small to split.
            assert_eq!(pieces(37_440, 512, 512), 1);
            assert_eq!(pieces(64, 1, 512), 1);
            for (bytes, n) in [(149_760, 1), (37_440, 2), (37_440, 10), (8_448, 7), (1_728, 3), (24, 1)] {
                let k = pieces(bytes, n, 512);
                assert!(k >= 1 && bytes % (8 * k) == 0, "{bytes} B in {k} pieces");
                assert!(k == 1 || bytes / k >= 256, "{bytes} B in {k} pieces");
            }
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

        fn env_number(name: &str, default: u64) -> u64 {
            match std::env::var(name) {
                Ok(text) => text.trim().parse().unwrap_or_else(|_| panic!("{name}={text} is not a number")),
                Err(_) => default,
            }
        }

        /// The process's resident memory per NUMA node, in GiB (`/proc/self/numa_maps`).
        fn numa_gib() -> Vec<(u32, f64)> {
            let mut by_node = std::collections::BTreeMap::<u32, f64>::new();
            for line in std::fs::read_to_string("/proc/self/numa_maps").unwrap_or_default().lines() {
                let page_kib = line.split_whitespace().find_map(|f| f.strip_prefix("kernelpagesize_kB="))
                    .and_then(|v| v.parse::<f64>().ok()).unwrap_or(4.0);
                for field in line.split_whitespace() {
                    let Some((node, pages)) = field.strip_prefix('N').and_then(|f| f.split_once('=')) else { continue };
                    if let (Ok(node), Ok(pages)) = (node.parse::<u32>(), pages.parse::<f64>()) {
                        *by_node.entry(node).or_default() += pages * page_kib / f64::from(1u32 << 20);
                    }
                }
            }
            by_node.into_iter().map(|(node, gib)| (node, (gib * 10.0).round() / 10.0)).collect()
        }

        /// GPU only, a measurement for the host tier's G0 run (no speed is
        /// asserted): the copy bandwidth of Pro's own pools at Pro's page
        /// sizes. The model's `config.json` (`PRO_G0_MODEL`) gives the layer
        /// roles; `PRO_G0_HOST_GIB` GiB of pinned host pools are split as the
        /// long tree splits them. Once every one of `PRO_G0_RANKS` processes
        /// has pinned (marker files in `PRO_G0_BARRIER`), it alternates
        /// load-backs and backups of `PRO_G0_PAGES` Full pages for
        /// `PRO_G0_SECONDS`: one `copy_pages` call per Full-anchored pool and
        /// layer with that many pages, one per Swa-anchored pool and layer
        /// with one page, each pass timed to the end of the copy stream.
        /// Prints one `PRO_G0` line.
        #[test]
        #[ignore = "needs a GPU: a measurement the host tier's G0 run makes"]
        fn host_tier_copy_bandwidth() {
            use crate::pro_host_tier::cache_spec::{LayerRoles, ProCacheSpec};
            use inferground_cache::spec::{Anchor, ModelCacheSpec, SidecarSpec};
            use std::time::{Duration, Instant};

            let model = std::env::var("PRO_G0_MODEL").expect("PRO_G0_MODEL: the model directory");
            let config: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(format!("{model}/config.json")).unwrap()).unwrap();
            let spec = ProCacheSpec::new(LayerRoles::from_config(&config).unwrap(), true);
            let host_gib = env_number("PRO_G0_HOST_GIB", 64);
            let batch = u32::try_from(env_number("PRO_G0_PAGES", 500)).unwrap();
            let seconds = env_number("PRO_G0_SECONDS", 30);
            let ranks = env_number("PRO_G0_RANKS", 1);
            let split = spec.host_pages_long(host_gib << 30);
            let decls: Vec<PoolDecl> = spec.pools().into_iter().filter(|d| d.name != PoolName::Kv).collect();
            let full_anchored = |d: &PoolDecl| matches!(d.role, PoolRole::Sidecar(SidecarSpec { anchor: Anchor::Full, .. }));
            let item_bytes = |d: &PoolDecl| u64::from(d.layout.rows_per_page * d.layout.row_bytes);

            // Device pools: one batch of pages on the Full-anchored pools, a few on the others.
            let mut buffers = Vec::new();
            let mut views = Vec::new();
            for d in &decls {
                let pages = if full_anchored(d) { batch } else { 8 };
                let mut bases = Vec::new();
                for _ in 0..d.layout.layers {
                    let buf = DeviceBuf::alloc((item_bytes(d) * u64::from(pages)) as usize).unwrap();
                    bases.push((buf.ptr() as u64, None));
                    buffers.push(buf);
                }
                views.push(DevicePoolView {
                    name: d.name,
                    layer_bases: bases,
                    row_stride_bytes: u64::from(d.layout.row_bytes),
                    num_rows: u64::from(pages * d.layout.rows_per_page),
                });
            }
            let host_pages = |name: PoolName| {
                let d = decls.iter().find(|d| d.name == name).unwrap();
                u32::try_from(if full_anchored(d) { split.full } else { split.swa }).unwrap()
            };
            let started = Instant::now();
            let copier = CudaCopier::new(&decls, &views, host_pages).expect("pin the host pools");
            let pin_s = started.elapsed().as_secs_f64();

            let waited = Instant::now();
            if let Ok(dir) = std::env::var("PRO_G0_BARRIER") {
                let me = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
                std::fs::write(format!("{dir}/pinned.{me}.{}", std::process::id()), b"").unwrap();
                let pinned = || std::fs::read_dir(&dir).unwrap().flatten()
                    .filter(|e| e.file_name().to_string_lossy().starts_with("pinned.")).count() as u64;
                while pinned() < ranks {
                    assert!(waited.elapsed() < Duration::from_secs(900), "the other processes did not pin within 900 s");
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
            let barrier_s = waited.elapsed().as_secs_f64();

            // Host pages spread over the whole pool, shifted every pass.
            let step = (split.full / u64::from(batch)).max(1);
            let pairs_of = |d: &PoolDecl, pass: u64| -> Vec<(u32, u32)> {
                if full_anchored(d) {
                    (0..batch).map(|i| (i, ((u64::from(i) * step + pass) % split.full) as u32)).collect()
                } else {
                    vec![(0, (pass % split.swa.max(1)) as u32)]
                }
            };
            let bytes: u64 = decls.iter().map(|d| u64::from(d.layout.layers) * item_bytes(d) * pairs_of(d, 0).len() as u64).sum();
            let calls: u32 = decls.iter().map(|d| d.layout.layers).sum();
            let stream = copier.new_stream();
            let pass = |to_host: bool, n: u64| -> (f64, f64) {
                let t = Instant::now();
                for d in &decls {
                    let pairs = pairs_of(d, n);
                    for layer in 0..d.layout.layers {
                        copier.copy_pages(&stream, to_host, d.name, layer, &pairs).unwrap();
                    }
                }
                let issued = t.elapsed().as_secs_f64();
                copier.synchronize(&stream);
                (issued, t.elapsed().as_secs_f64())
            };
            pass(false, 0);
            pass(true, 0);
            let (mut load, mut backup) = (Vec::new(), Vec::new());
            let measuring = Instant::now();
            let mut n = 1;
            while measuring.elapsed() < Duration::from_secs(seconds) || n < 4 {
                load.push(pass(false, n));
                backup.push(pass(true, n));
                n += 1;
            }
            let sorted = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); v };
            let gbps = |v: &[(f64, f64)]| sorted(v.iter().map(|&(_, t)| bytes as f64 / t / 1e9).collect());
            let issue_ms = |v: &[(f64, f64)]| sorted(v.iter().map(|&(i, _)| i * 1e3).collect());
            let (lg, bg, li, bi) = (gbps(&load), gbps(&backup), issue_ms(&load), issue_ms(&backup));
            let med = |v: &[f64]| v[v.len() / 2];
            println!(
                "PRO_G0 gpu={} host_gib={host_gib} pin_s={pin_s:.2} barrier_s={barrier_s:.2} host_full_pages={} host_swa_pages={} \
                 pages_per_load={batch} calls_per_load={calls} bytes_per_load={bytes} passes={} \
                 load_gbps_med={:.2} load_gbps_min={:.2} load_gbps_max={:.2} backup_gbps_med={:.2} backup_gbps_min={:.2} \
                 backup_gbps_max={:.2} load_issue_ms_med={:.3} load_issue_ms_max={:.3} backup_issue_ms_med={:.3} \
                 backup_issue_ms_max={:.3} numa_gib={:?}",
                std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default(), split.full, split.swa, load.len(),
                med(&lg), lg[0], lg[lg.len() - 1], med(&bg), bg[0], bg[bg.len() - 1],
                med(&li), li[li.len() - 1], med(&bi), bi[bi.len() - 1], numa_gib(),
            );
        }

        /// GPU only, the diagnosis after G0 (no speed is asserted): the same
        /// load-backs and backups as `host_tier_copy_bandwidth` along several
        /// copy routes. Each pass is timed twice: the host's time to issue it,
        /// and the GPU's time between timing events recorded before and after
        /// it on the copy stream. Routes (`PRO_G0D_ROUTES`, comma separated;
        /// all by default):
        ///
        /// - `copier`: `CudaCopier::copy_pages` per pool and layer, as the
        ///   host tier issues them;
        /// - `ring`: `transfer_items` per pool and layer with index arrays
        ///   (pinned and mapped, as the copier's) built before timing: the
        ///   copier without its per-call allocation, release and event;
        /// - `ring_dev`: as `ring`, the index arrays in device memory;
        /// - `layers`: as `ring`, one call per pool for all of its layers;
        /// - `streams`: as `ring`, the calls dealt over `PRO_G0D_STREAMS`
        ///   streams forked from and joined back to the copy stream;
        /// - `batch`: one `cudaMemcpyBatchAsync` per pass, one copy per item;
        /// - `bulk`: one `cudaMemcpyAsync` of a pass's bytes between a
        ///   contiguous part of a host pool and a device buffer (the link's
        ///   ceiling, not a route the tier could take).
        ///
        /// Before the barrier, every route but `bulk` moves one pass of
        /// patterned items each way and compares them. After it, the routes
        /// run in a schedule of `PRO_G0D_SECONDS` per route and direction
        /// that starts at the same wall-clock time in every process. Prints a
        /// `PRO_G0D_SETUP` line, a `PRO_G0D` line per route and direction,
        /// and `PRO_G0D_POOL` lines (per pool, the `ring` route's last pass).
        #[test]
        #[ignore = "needs a GPU: a measurement the host tier's G0 diagnosis makes"]
        fn host_tier_copy_routes() {
            use crate::pro_host_tier::cache_spec::{LayerRoles, ProCacheSpec};
            use ig_kernels::XTimeEvent;
            use inferground_cache::spec::{Anchor, ModelCacheSpec, SidecarSpec};
            use std::ffi::c_void;
            use std::time::{Duration, Instant, SystemTime};

            #[repr(C)]
            struct MemcpyAttributes {
                src_access_order: i32,
                src_loc: [i32; 2],
                dst_loc: [i32; 2],
                flags: u32,
            }
            extern "C" {
                fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32, stream: *mut c_void) -> i32;
                fn cudaMemcpyBatchAsync(
                    dsts: *const *mut c_void, srcs: *const *const c_void, sizes: *const usize, count: usize,
                    attrs: *mut c_void, attr_indices: *mut usize, attr_count: usize, stream: *mut c_void,
                ) -> i32;
            }
            const ROUTES: [&str; 7] = ["copier", "ring", "ring_dev", "layers", "streams", "batch", "bulk"];
            const SLOTS: u64 = 4;
            const MEMCPY_DEFAULT: i32 = 4;

            let model = std::env::var("PRO_G0D_MODEL").expect("PRO_G0D_MODEL: the model directory");
            let config: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(format!("{model}/config.json")).unwrap()).unwrap();
            let spec = ProCacheSpec::new(LayerRoles::from_config(&config).unwrap(), true);
            let host_gib = env_number("PRO_G0D_HOST_GIB", 16);
            let batch = u32::try_from(env_number("PRO_G0D_PAGES", 500)).unwrap();
            let seconds = env_number("PRO_G0D_SECONDS", 5) as f64;
            let ranks = env_number("PRO_G0D_RANKS", 1);
            let lanes = usize::try_from(env_number("PRO_G0D_STREAMS", 8)).unwrap().max(1);
            let routes: Vec<String> = match std::env::var("PRO_G0D_ROUTES") {
                Ok(list) => list.split(',').map(str::to_owned).collect(),
                Err(_) => ROUTES.iter().map(|r| r.to_string()).collect(),
            };
            assert!(routes.iter().all(|r| ROUTES.contains(&r.as_str())), "PRO_G0D_ROUTES {routes:?}: the routes are {ROUTES:?}");
            let gpu = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
            let phase = std::env::var("PRO_G0D_PHASE").unwrap_or_else(|_| "-".to_owned());

            let split = spec.host_pages_long(host_gib << 30);
            let decls: Vec<PoolDecl> = spec.pools().into_iter().filter(|d| d.name != PoolName::Kv).collect();
            let full_anchored = |d: &PoolDecl| matches!(d.role, PoolRole::Sidecar(SidecarSpec { anchor: Anchor::Full, .. }));
            let item_bytes = |d: &PoolDecl| u64::from(d.layout.rows_per_page * d.layout.row_bytes);

            // Device pools: one pass of pages on the Full-anchored pools, a few on the others.
            let mut buffers = Vec::new();
            let mut first_buffer = Vec::new();
            let mut views = Vec::new();
            for d in &decls {
                let pages = if full_anchored(d) { batch } else { 8 };
                first_buffer.push(buffers.len());
                let mut bases = Vec::new();
                for _ in 0..d.layout.layers {
                    let buf = DeviceBuf::alloc((item_bytes(d) * u64::from(pages)) as usize).unwrap();
                    bases.push((buf.ptr() as u64, None));
                    buffers.push(buf);
                }
                views.push(DevicePoolView {
                    name: d.name,
                    layer_bases: bases,
                    row_stride_bytes: u64::from(d.layout.row_bytes),
                    num_rows: u64::from(pages * d.layout.rows_per_page),
                });
            }
            let host_pages = |name: PoolName| {
                let d = decls.iter().find(|d| d.name == name).unwrap();
                u32::try_from(if full_anchored(d) { split.full } else { split.swa }).unwrap()
            };
            let started = Instant::now();
            let copier = CudaCopier::new(&decls, &views, host_pages).expect("pin the host pools");
            let pin_s = started.elapsed().as_secs_f64();
            let pools: Vec<&Pool> = decls.iter().map(|d| &copier.pools[&d.name]).collect();

            // Pairs per slot and pool: host pages spread over the whole pool, shifted per slot.
            let step = (split.full / u64::from(batch)).max(1);
            let pairs: Vec<Vec<Vec<(u32, u32)>>> = (0..SLOTS)
                .map(|slot| decls.iter().map(|d| if full_anchored(d) {
                    (0..batch).map(|i| (i, ((u64::from(i) * step + slot) % split.full) as u32)).collect()
                } else {
                    vec![(0, (slot % split.swa.max(1)) as u32)]
                }).collect())
                .collect();
            let bytes: u64 = decls.iter().zip(&pairs[0]).map(|(d, p)| u64::from(d.layout.layers) * item_bytes(d) * p.len() as u64).sum();
            let items: u64 = decls.iter().zip(&pairs[0]).map(|(d, p)| u64::from(d.layout.layers) * p.len() as u64).sum();
            let calls: u32 = decls.iter().map(|d| d.layout.layers).sum();

            // Index arrays per slot and pool, [device pages | host pages] as i64:
            // pinned and mapped (as the copier's), and in device memory.
            let mut pinned_index = Vec::new();
            let mut device_index = Vec::new();
            for slot_pairs in &pairs {
                let (mut on_host, mut on_device) = (Vec::new(), Vec::new());
                for p in slot_pairs {
                    let mut raw = Vec::with_capacity(16 * p.len());
                    raw.extend(p.iter().flat_map(|&(d, _)| i64::from(d).to_le_bytes()));
                    raw.extend(p.iter().flat_map(|&(_, h)| i64::from(h).to_le_bytes()));
                    let mut mapped = DeviceBuf::alloc_pinned(raw.len()).unwrap();
                    mapped.write(0, &raw).unwrap();
                    let mut resident = DeviceBuf::alloc(raw.len()).unwrap();
                    resident.write(0, &raw).unwrap();
                    on_host.push(mapped);
                    on_device.push(resident);
                }
                pinned_index.push(on_host);
                device_index.push(on_device);
            }
            let items_of = |i: usize, to_host: bool, layer: u32, layers: u32, index: &DeviceBuf| -> Items {
                let p = pools[i];
                let n = pairs[0][i].len();
                let device_indices = index.ptr() as u64;
                let host_indices = device_indices + 8 * n as u64;
                let device = ItemAddr::Table { k_table: p.table.ptr() as u64, v_table: None };
                let host = ItemAddr::LayerFirst { k: p.host.ptr() as u64, v: None, layer_dim_bytes: i64::from(p.host_pages) * p.item_bytes };
                let (src, dst, src_indices, dst_indices) =
                    if to_host { (device, host, device_indices, host_indices) } else { (host, device, host_indices, device_indices) };
                Items {
                    src, dst, src_indices, dst_indices,
                    num_items: n as i64, item_bytes: p.item_bytes, start_layer: i64::from(layer), num_layers: i64::from(layers),
                }
            };
            let item_device = |i: usize, layer: u32, page: u32| views[i].layer_bases[layer as usize].0 + u64::from(page) * pools[i].item_bytes as u64;
            let item_host = |i: usize, layer: u32, page: u32| {
                let p = pools[i];
                p.host_addr as u64 + (u64::from(layer) * u64::from(p.host_pages) + u64::from(page)) * p.item_bytes as u64
            };
            // A pass's item copies as extents per slot: device addresses, host addresses, sizes.
            let mut extents: Vec<[Vec<*mut c_void>; 2]> = Vec::new();
            let mut sizes: Vec<Vec<usize>> = Vec::new();
            for slot_pairs in &pairs {
                let (mut dev, mut host, mut size) = (Vec::new(), Vec::new(), Vec::new());
                for (i, d) in decls.iter().enumerate() {
                    for layer in 0..d.layout.layers {
                        for &(dp, hp) in &slot_pairs[i] {
                            dev.push(item_device(i, layer, dp) as *mut c_void);
                            host.push(item_host(i, layer, hp) as *mut c_void);
                            size.push(pools[i].item_bytes as usize);
                        }
                    }
                }
                extents.push([dev, host]);
                sizes.push(size);
            }
            let bulk = DeviceBuf::alloc(bytes as usize).unwrap();
            let host_size = |p: &Pool| u64::from(p.layers) * u64::from(p.host_pages) * p.item_bytes as u64;
            let roomy = pools.iter().copied().max_by_key(|p| host_size(p)).unwrap();
            assert!(host_size(roomy) >= bytes, "no host pool holds one pass");

            let copy = copier.new_stream();
            let lane_streams: Vec<SideStream> = (0..lanes).map(|_| SideStream::new().unwrap()).collect();
            let fork = XEvent::new().unwrap();
            let joins: Vec<XEvent> = (0..lanes).map(|_| XEvent::new().unwrap()).collect();

            // One pass of `route` (slot `slot`); the `ring` route marks each pool's end.
            let issue = |route: &str, to_host: bool, slot: usize| -> Vec<XTimeEvent> {
                let mut marks = Vec::new();
                match route {
                    "copier" => {
                        for (i, d) in decls.iter().enumerate() {
                            for layer in 0..d.layout.layers {
                                copier.copy_pages(&copy, to_host, d.name, layer, &pairs[slot][i]).unwrap();
                            }
                        }
                    }
                    "batch" => {
                        let [dev, host] = &extents[slot];
                        let (dsts, srcs) = if to_host { (host, dev) } else { (dev, host) };
                        let mut attrs = MemcpyAttributes { src_access_order: 1, src_loc: [0; 2], dst_loc: [0; 2], flags: 0 };
                        let mut first = 0usize;
                        // SAFETY: every extent lies inside a live pool, and nothing writes the
                        // sources until the copy stream passes the batch.
                        let code = unsafe {
                            cudaMemcpyBatchAsync(dsts.as_ptr(), srcs.as_ptr().cast(), sizes[slot].as_ptr(), sizes[slot].len(),
                                (&mut attrs as *mut MemcpyAttributes).cast(), &mut first, 1, copy.main.raw())
                        };
                        assert_eq!(code, 0, "cudaMemcpyBatchAsync: CUDA error {code}");
                    }
                    "bulk" => {
                        let (host, device) = (roomy.host_addr as *mut c_void, bulk.ptr() as *mut c_void);
                        let (dst, src) = if to_host { (host, device) } else { (device, host) };
                        // SAFETY: both regions hold a pass's bytes and outlive the copy.
                        let code = unsafe { cudaMemcpyAsync(dst, src, bytes as usize, MEMCPY_DEFAULT, copy.main.raw()) };
                        assert_eq!(code, 0, "cudaMemcpyAsync: CUDA error {code}");
                    }
                    _ => {
                        let spread = route == "streams";
                        if spread {
                            fork.record_on(&copy.main).unwrap();
                            lane_streams.iter().for_each(|lane| fork.wait_on(lane).unwrap());
                        }
                        let mut k = 0;
                        for (i, d) in decls.iter().enumerate() {
                            let index = if route == "ring_dev" { &device_index[slot][i] } else { &pinned_index[slot][i] };
                            let spans: Vec<(u32, u32)> =
                                if route == "layers" { vec![(0, d.layout.layers)] } else { (0..d.layout.layers).map(|l| (l, 1)).collect() };
                            for (layer, layers) in spans {
                                let stream = if spread { lane_streams[k % lanes].raw() } else { copy.main.raw() };
                                // SAFETY: the pools, their layer tables and the index arrays
                                // outlive the pass, which the caller waits for.
                                unsafe { transfer_items(&items_of(i, to_host, layer, layers, index), stream) }.unwrap();
                                k += 1;
                            }
                            if route == "ring" {
                                let mark = XTimeEvent::new().unwrap();
                                mark.record_on(&copy.main).unwrap();
                                marks.push(mark);
                            }
                        }
                        if spread {
                            for (lane, join) in lane_streams.iter().zip(&joins) {
                                join.record_on(lane).unwrap();
                                join.wait_on(&copy.main).unwrap();
                            }
                        }
                    }
                }
                marks
            };
            // ((issue s, GPU s, wall s), the `ring` route's GPU µs per pool).
            let pass = |route: &str, to_host: bool, n: u64| -> ((f64, f64, f64), Vec<f64>) {
                let (start, end) = (XTimeEvent::new().unwrap(), XTimeEvent::new().unwrap());
                let t = Instant::now();
                start.record_on(&copy.main).unwrap();
                let marks = issue(route, to_host, (n % SLOTS) as usize);
                let issued = t.elapsed().as_secs_f64();
                end.record_on(&copy.main).unwrap();
                end.synchronize().unwrap();
                let wall = t.elapsed().as_secs_f64();
                let gpu_s = end.elapsed(&start).unwrap() / 1e6;
                let mut last = &start;
                let mut per_pool = Vec::new();
                for mark in &marks {
                    per_pool.push(mark.elapsed(last).unwrap());
                    last = mark;
                }
                ((issued, gpu_s, wall), per_pool)
            };

            // Each route but `bulk` moves pair 0 of every pool and layer with a pattern, both ways.
            let pattern = |seed: u64, len: usize| -> Vec<u8> {
                let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                (0..len).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 24) as u8 }).collect()
            };
            let mut verified = Vec::new();
            for (r, route) in routes.iter().enumerate().filter(|(_, r)| r.as_str() != "bulk") {
                for to_host in [false, true] {
                    let mut wanted = Vec::new();
                    for (i, d) in decls.iter().enumerate() {
                        let (dp, hp) = pairs[0][i][0];
                        let item = pools[i].item_bytes as usize;
                        for layer in 0..d.layout.layers {
                            let data = pattern(((r as u64) << 40) ^ ((i as u64) << 20) ^ (u64::from(layer) << 1) ^ u64::from(to_host), item);
                            if to_host {
                                buffers[first_buffer[i] + layer as usize].write(dp as usize * item, &data).unwrap();
                            } else {
                                // SAFETY: the item lies inside the pinned host pool and no copy is in flight.
                                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), item_host(i, layer, hp) as *mut u8, item) };
                            }
                            wanted.push((i, layer, dp, hp, data));
                        }
                    }
                    pass(route, to_host, 0);
                    let mut ok = true;
                    for (i, layer, dp, hp, data) in wanted {
                        let mut got = vec![0u8; data.len()];
                        if to_host {
                            // SAFETY: as above; the pass has completed.
                            unsafe { std::ptr::copy_nonoverlapping(item_host(i, layer, hp) as *const u8, got.as_mut_ptr(), got.len()) };
                        } else {
                            buffers[first_buffer[i] + layer as usize].read(dp as usize * data.len(), &mut got).unwrap();
                        }
                        ok &= got == data;
                    }
                    verified.push(format!("{route}:{}={}", if to_host { "backup" } else { "load" }, if ok { "ok" } else { "FAIL" }));
                }
            }

            let waited = Instant::now();
            let origin = match std::env::var("PRO_G0D_BARRIER") {
                Ok(dir) => {
                    std::fs::write(format!("{dir}/ready.{gpu}.{}", std::process::id()), b"").unwrap();
                    let ready = || -> Vec<SystemTime> {
                        std::fs::read_dir(&dir).unwrap().flatten()
                            .filter(|e| e.file_name().to_string_lossy().starts_with("ready."))
                            .filter_map(|e| e.metadata().ok()?.modified().ok())
                            .collect()
                    };
                    while (ready().len() as u64) < ranks {
                        assert!(waited.elapsed() < Duration::from_secs(900), "the other processes were not ready within 900 s");
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    ready().into_iter().max().unwrap() + Duration::from_secs(2)
                }
                Err(_) => SystemTime::now() + Duration::from_secs(1),
            };
            let barrier_s = waited.elapsed().as_secs_f64();
            println!(
                "PRO_G0D_SETUP gpu={gpu} phase={phase} host_gib={host_gib} pin_s={pin_s:.2} barrier_s={barrier_s:.2} \
                 host_full_pages={} host_swa_pages={} pages_per_pass={batch} bytes_per_pass={bytes} items_per_pass={items} \
                 calls_per_pass={calls} streams={lanes} numa_gib={:?} verify={}",
                split.full, split.swa, numa_gib(), verified.join(","),
            );

            let sorted = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); v };
            let med = |v: &[f64]| v[v.len() / 2];
            let mut segment = 0u32;
            for route in &routes {
                for to_host in [false, true] {
                    let begin = origin + Duration::from_secs_f64(seconds * f64::from(segment));
                    let finish = begin + Duration::from_secs_f64(seconds);
                    segment += 1;
                    while SystemTime::now() < begin {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    let (mut rows, mut pool_us) = (Vec::new(), Vec::new());
                    let mut n = 1;
                    while SystemTime::now() < finish || rows.len() < 3 {
                        let (row, per_pool) = pass(route, to_host, n);
                        rows.push(row);
                        pool_us = per_pool;
                        n += 1;
                    }
                    let late_s = SystemTime::now().duration_since(finish).map_or(0.0, |d| d.as_secs_f64());
                    let wall_gbps = sorted(rows.iter().map(|r| bytes as f64 / r.2 / 1e9).collect());
                    let gpu_gbps = sorted(rows.iter().map(|r| bytes as f64 / r.1 / 1e9).collect());
                    let issue_ms = sorted(rows.iter().map(|r| r.0 * 1e3).collect());
                    let gpu_ms = sorted(rows.iter().map(|r| r.1 * 1e3).collect());
                    let wall_ms = sorted(rows.iter().map(|r| r.2 * 1e3).collect());
                    let dir = if to_host { "backup" } else { "load" };
                    let calls_here = match route.as_str() {
                        "layers" => decls.len() as u32,
                        "batch" | "bulk" => 1,
                        _ => calls,
                    };
                    println!(
                        "PRO_G0D gpu={gpu} phase={phase} route={route} dir={dir} passes={} bytes_per_pass={bytes} calls_per_pass={calls_here} \
                         wall_gbps_med={:.2} wall_gbps_min={:.2} wall_gbps_max={:.2} gpu_gbps_med={:.2} gpu_gbps_max={:.2} \
                         issue_ms_med={:.3} issue_ms_max={:.3} gpu_ms_med={:.3} wall_ms_med={:.3} late_s={late_s:.2}",
                        rows.len(), med(&wall_gbps), wall_gbps[0], wall_gbps[wall_gbps.len() - 1], med(&gpu_gbps),
                        gpu_gbps[gpu_gbps.len() - 1], med(&issue_ms), issue_ms[issue_ms.len() - 1], med(&gpu_ms), med(&wall_ms),
                    );
                    for (i, us) in pool_us.iter().enumerate() {
                        let d = &decls[i];
                        let pool_bytes = u64::from(d.layout.layers) * item_bytes(d) * pairs[0][i].len() as u64;
                        println!(
                            "PRO_G0D_POOL gpu={gpu} phase={phase} dir={dir} pool={:?} layers={} items_per_call={} item_bytes={} \
                             gpu_us={us:.1} gbps={:.2}",
                            d.name, d.layout.layers, pairs[0][i].len(), item_bytes(d), pool_bytes as f64 / (us * 1e-6) / 1e9,
                        );
                    }
                }
            }
        }
    }

}
