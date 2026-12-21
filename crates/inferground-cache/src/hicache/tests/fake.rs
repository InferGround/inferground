//! Recording fake device backend and allocators shared by the host-tier and
//! cache tests, exported with the `testing` feature so a model can test its
//! cache wiring on the CPU: copies only log, events complete when recorded
//! (unless held), allocators hand out token slots in whole pages and panic
//! on double frees.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use parking_lot::Mutex;

use crate::hicache::backend::{
    BackendError, DeviceKvAllocator, L2Backend, L2Transfer, TransferDirection,
};
use crate::radix::tensor::{Device, Kind, Tensor};
use crate::spec::PoolName;

/// An event: `done` flips when recorded unless the backend holds completions.
pub struct FakeEvent {
    pub id: usize,
    pub done: AtomicBool,
}

#[derive(Default)]
pub struct FakeBackend {
    pub next_id: AtomicUsize,
    pub next_stream: AtomicUsize,
    /// When set, recorded events stay pending until `release_all`.
    pub hold: AtomicBool,
    /// When set, `synchronize_event` on a pending event blocks until another
    /// thread completes it (a slow device copy), instead of failing the test.
    pub block_on_sync: AtomicBool,
    pub pending: Mutex<Vec<Arc<FakeEvent>>>,
    /// Pools with no host layers (logical anchors).
    pub logical: Mutex<Vec<PoolName>>,
    pub log: Mutex<Vec<String>>,
}

#[derive(Clone)]
pub struct FakeEventHandle(Arc<FakeEvent>);

pub struct FakeStream(usize);

impl FakeBackend {
    pub fn log(&self) -> Vec<String> {
        self.log.lock().clone()
    }

    pub fn clear_log(&self) {
        self.log.lock().clear();
    }

    pub fn release_all(&self) {
        for e in self.pending.lock().drain(..) {
            e.done.store(true, Ordering::SeqCst);
        }
    }

    fn stream_name(s: Option<&FakeStream>) -> String {
        match s {
            None => "fwd".into(),
            Some(FakeStream(1)) => "d2h".into(),
            Some(FakeStream(2)) => "h2d".into(),
            Some(FakeStream(n)) => format!("s{n}"),
        }
    }

    fn fmt_idx(t: &Tensor) -> String {
        format!("{:?}", t.to_vec())
    }
}

impl L2Backend for FakeBackend {
    type Stream = FakeStream;
    type Event = FakeEventHandle;

    fn new_stream(&self) -> FakeStream {
        // Streams are created d2h first, then h2d (L2TransferEngine::new).
        FakeStream(self.next_stream.fetch_add(1, Ordering::SeqCst) + 1)
    }

    fn new_event(&self, _enable_timing: bool) -> FakeEventHandle {
        FakeEventHandle(Arc::new(FakeEvent {
            id: 100 + self.next_id.fetch_add(1, Ordering::SeqCst),
            // A never-recorded CUDA event queries as complete.
            done: AtomicBool::new(true),
        }))
    }

    fn record(&self, event: &FakeEventHandle, stream: Option<&FakeStream>) {
        self.log
            .lock()
            .push(format!("record e{} {}", event.0.id, Self::stream_name(stream)));
        if self.hold.load(Ordering::SeqCst) {
            event.0.done.store(false, Ordering::SeqCst);
            self.pending.lock().push(Arc::clone(&event.0));
        } else {
            event.0.done.store(true, Ordering::SeqCst);
        }
    }

    fn wait_event(&self, stream: Option<&FakeStream>, event: &FakeEventHandle) {
        self.log
            .lock()
            .push(format!("wait {} e{}", Self::stream_name(stream), event.0.id));
    }

    fn query(&self, event: &FakeEventHandle) -> bool {
        event.0.done.load(Ordering::SeqCst)
    }

    fn synchronize(&self, _stream: &FakeStream) {}

    fn synchronize_event(&self, event: &FakeEventHandle) {
        if self.block_on_sync.load(Ordering::SeqCst) {
            let started = std::time::Instant::now();
            while !self.query(event) {
                assert!(
                    started.elapsed() < std::time::Duration::from_secs(10),
                    "test synchronized on an event nothing completes"
                );
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        }
        assert!(self.query(event), "test synchronized on a pending event");
    }

    fn backup_from_device_all_layer(
        &self,
        _stream: &FakeStream,
        t: &L2Transfer,
    ) -> Result<(), BackendError> {
        self.log.lock().push(format!(
            "d2h {:?} host={} dev={}",
            t.pool,
            Self::fmt_idx(&t.host_indices),
            Self::fmt_idx(&t.device_indices)
        ));
        Ok(())
    }

    fn load_to_device_per_layer(
        &self,
        _stream: &FakeStream,
        t: &L2Transfer,
        layer: u32,
    ) -> Result<(), BackendError> {
        let draft = t.draft_depth.map_or(String::new(), |d| format!(" draft{d}"));
        self.log
            .lock()
            .push(format!("h2d {:?}{draft} L{layer}", t.pool));
        Ok(())
    }

    fn host_layer_num(&self, pool: PoolName) -> u32 {
        if self.logical.lock().contains(&pool) {
            return 0;
        }
        match pool {
            PoolName::Sidecar(_) => 1,
            _ => 2,
        }
    }
}

/// Device allocator handing out consecutive slots.
#[derive(Default)]
pub struct FakeDeviceAlloc {
    pub next: AtomicUsize,
    pub capacity: usize,
    pub freed: Mutex<Vec<Vec<u32>>>,
    pub done_events: Mutex<Vec<TransferDirection>>,
}

impl DeviceKvAllocator<FakeBackend> for FakeDeviceAlloc {
    fn alloc(&self, n: usize) -> Option<Tensor> {
        let start = self.next.fetch_add(n, Ordering::SeqCst);
        if start + n > self.capacity {
            self.next.fetch_sub(n, Ordering::SeqCst);
            return None;
        }
        Some(Tensor::from_indices(
            (start as u32..(start + n) as u32).collect(),
            (Kind::Int64, Device::Cpu),
        ))
    }

    fn free(&self, indices: &Tensor) {
        self.freed.lock().push(indices.to_vec());
    }

    fn available_size(&self) -> usize {
        self.capacity - self.next.load(Ordering::SeqCst)
    }

    fn set_transfer_done_event(&self, direction: TransferDirection, _finish: &FakeEventHandle) {
        self.done_events.lock().push(direction);
    }
}


/// A device slot allocator with a real free list that panics on a double free
/// or on freeing a slot it never handed out.
pub struct FakeSlotAllocator {
    state: Mutex<SlotState>,
    pub frees: Mutex<Vec<Vec<u32>>>,
}

struct SlotState {
    free: std::collections::VecDeque<u32>,
    in_use: Vec<bool>,
}

impl FakeSlotAllocator {
    pub fn new(capacity: usize) -> Self {
        FakeSlotAllocator {
            state: Mutex::new(SlotState {
                free: (0..capacity as u32).collect(),
                in_use: vec![false; capacity],
            }),
            frees: Mutex::new(Vec::new()),
        }
    }

    /// Slots currently handed out.
    pub fn in_use(&self) -> usize {
        self.state.lock().in_use.iter().filter(|&&u| u).count()
    }
}

impl DeviceKvAllocator<FakeBackend> for FakeSlotAllocator {
    fn alloc(&self, n: usize) -> Option<Tensor> {
        let mut s = self.state.lock();
        if s.free.len() < n {
            return None;
        }
        let slots: Vec<u32> = s.free.drain(..n).collect();
        for &k in &slots {
            s.in_use[k as usize] = true;
        }
        Some(Tensor::from_indices(slots, (Kind::Int64, Device::Cpu)))
    }

    fn free(&self, indices: &Tensor) {
        let mut s = self.state.lock();
        for k in indices.iter() {
            assert!(s.in_use[k as usize], "double free or foreign slot {k}");
            s.in_use[k as usize] = false;
            s.free.push_back(k);
        }
        self.frees.lock().push(indices.to_vec());
    }

    fn available_size(&self) -> usize {
        self.state.lock().free.len()
    }

    fn set_transfer_done_event(&self, _direction: TransferDirection, _finish: &FakeEventHandle) {}
}

/// Full + SWA allocator in the shape of upstream `SWATokenToKVPoolAllocator`:
/// allocating Full slots also allocates and maps SWA slots; freeing Full
/// frees the mapped SWA; every side panics on a double free.
pub struct FakeSwaAllocator {
    pub full: FakeSlotAllocator,
    swa: Mutex<SwaSide>,
}

struct SwaSide {
    free: std::collections::VecDeque<u32>,
    /// Indexed by `slot - SWA_SLOT_BASE`.
    in_use: Vec<bool>,
    /// full slot -> swa slot.
    map: std::collections::HashMap<u32, u32>,
}

/// SWA slot ids start here, so a Full slot id passed where an SWA slot id
/// belongs (or the reverse) is caught instead of aliasing a live slot.
pub const SWA_SLOT_BASE: u32 = 10_000;

impl FakeSwaAllocator {
    pub fn new(full: usize, swa: usize) -> Self {
        assert!(full <= SWA_SLOT_BASE as usize, "Full ids must stay below the SWA base");
        FakeSwaAllocator {
            full: FakeSlotAllocator::new(full),
            swa: Mutex::new(SwaSide {
                free: (SWA_SLOT_BASE..SWA_SLOT_BASE + swa as u32).collect(),
                in_use: vec![false; swa],
                map: std::collections::HashMap::new(),
            }),
        }
    }

    /// SWA-side slots with no Full mapping (upstream
    /// `swa_attn_allocator.alloc`): the SWA host pool's device hook.
    pub fn alloc_swa(&self, n: usize) -> Option<Tensor> {
        let mut s = self.swa.lock();
        if s.free.len() < n {
            return None;
        }
        let v: Vec<u32> = (0..n)
            .map(|_| {
                let k = s.free.pop_front().expect("checked above");
                s.in_use[(k - SWA_SLOT_BASE) as usize] = true;
                k
            })
            .collect();
        Some(Tensor::from_indices(v, (Kind::Int64, Device::Cpu)))
    }

    /// Free SWA slots by their own ids, mapped or not (upstream
    /// `swa_attn_allocator.free`): the SWA host pool's device hook, whose
    /// slots come from `alloc_swa` and may not be mapped yet.
    pub fn free_swa_slots(&self, swa: &Tensor) {
        let mut s = self.swa.lock();
        for k in swa.iter() {
            assert!(!s.map.values().any(|&v| v == k), "SWA slot {k} is still mapped; free it through free_swa");
            Self::release_swa_slot(&mut s, k);
        }
    }

    pub fn swa_in_use(&self) -> usize {
        self.swa.lock().in_use.iter().filter(|&&u| u).count()
    }

    pub fn mapped(&self) -> usize {
        self.swa.lock().map.len()
    }

    /// The backend's own out-of-window release (upstream
    /// `free_swa_out_of_window_slots`, common.py:111-118): the request's Full
    /// slots go to `free_swa`, which frees their SWA peers.
    pub fn release_window(&self, full: &Tensor) {
        crate::hicache::SwaKvOps::free_swa(self, full);
    }

    fn release_swa_slot(s: &mut SwaSide, k: u32) {
        let i = k.checked_sub(SWA_SLOT_BASE).map(|i| i as usize).filter(|&i| i < s.in_use.len());
        let i = i.unwrap_or_else(|| panic!("{k} is not an SWA slot id"));
        assert!(s.in_use[i], "SWA double free of slot {k}");
        s.in_use[i] = false;
        s.free.push_back(k);
    }
}

impl DeviceKvAllocator<FakeBackend> for FakeSwaAllocator {
    fn alloc(&self, n: usize) -> Option<Tensor> {
        let mut s = self.swa.lock();
        if s.free.len() < n {
            return None;
        }
        let full = self.full.alloc(n)?;
        for f in full.iter() {
            let k = s.free.pop_front().expect("checked above");
            s.in_use[(k - SWA_SLOT_BASE) as usize] = true;
            let stale = s.map.insert(f, k);
            assert!(stale.is_none(), "Full slot {f} was reallocated still mapped to SWA slot {stale:?} (leaked)");
        }
        Some(full)
    }

    fn free(&self, indices: &Tensor) {
        // Upstream `free`: the SWA side first (it reads the mapping), then Full.
        crate::hicache::SwaKvOps::free_swa(self, indices);
        self.full.free(indices);
    }

    fn available_size(&self) -> usize {
        self.full.available_size()
    }

    fn set_transfer_done_event(&self, _direction: TransferDirection, _finish: &FakeEventHandle) {}

    fn swa_ops(&self) -> Option<&dyn crate::hicache::SwaKvOps> {
        Some(self)
    }
}

impl crate::hicache::SwaKvOps for FakeSwaAllocator {
    fn swa_available_size(&self) -> usize {
        self.swa.lock().free.len()
    }

    fn translate_full_to_swa(&self, full: &Tensor) -> Tensor {
        let s = self.swa.lock();
        let v: Vec<u32> = full
            .iter()
            .map(|f| *s.map.get(&f).unwrap_or_else(|| panic!("full slot {f} has no SWA mapping")))
            .collect();
        Tensor::from_indices(v, (Kind::Int64, Device::Cpu))
    }

    fn set_full_to_swa_mapping(&self, full: &Tensor, swa: &Tensor) {
        let mut s = self.swa.lock();
        for (f, k) in full.iter().zip(swa.iter()) {
            s.map.insert(f, k);
        }
    }

    fn clear_full_to_swa_mapping(&self, full: &Tensor) {
        let mut s = self.swa.lock();
        for f in full.iter() {
            s.map.remove(&f);
        }
    }

    fn free_swa(&self, full: &Tensor) {
        let mut s = self.swa.lock();
        for f in full.iter() {
            assert!(f < SWA_SLOT_BASE, "free_swa takes Full slots, got SWA slot {f}");
            if let Some(k) = s.map.remove(&f) {
                Self::release_swa_slot(&mut s, k);
            }
        }
    }

    fn alloc_full_only(&self, n: usize) -> Option<Tensor> {
        let full = self.full.alloc(n)?;
        let s = self.swa.lock();
        for f in full.iter() {
            assert!(!s.map.contains_key(&f), "Full slot {f} was reallocated still mapped (leaked SWA peer)");
        }
        Some(full)
    }

    fn free_full_only(&self, full: &Tensor) {
        // Upstream `full_attn_allocator.free`: the mapping stays, so a
        // `free_swa` of the same Full slots after this still finds the peers.
        self.full.free(full);
    }
}

/// Full allocator with a per-request SWA ring (upstream `swa_req_ring`): no
/// paged SWA slots, the mapping stays unwritten (placeholder slot 0), SWA
/// frees do nothing.
pub struct FakeRingAllocator {
    pub full: FakeSlotAllocator,
    /// Free request slots times the ring cost.
    pub ring_capacity: usize,
    /// Ring snapshot slots, for a `State` component.
    pub states: Option<FakeSlotAllocator>,
}

impl FakeRingAllocator {
    pub fn new(full: usize, ring_capacity: usize) -> Self {
        FakeRingAllocator {
            full: FakeSlotAllocator::new(full),
            ring_capacity,
            states: None,
        }
    }

    pub fn with_states(full: usize, ring_capacity: usize, states: usize) -> Self {
        FakeRingAllocator {
            states: Some(FakeSlotAllocator::new(states)),
            ..Self::new(full, ring_capacity)
        }
    }
}

impl crate::hicache::StateSlotOps for FakeRingAllocator {
    fn alloc(&self, n: usize) -> Option<Tensor> {
        DeviceKvAllocator::alloc(self.states.as_ref().expect("state slots"), n)
    }

    fn free(&self, slots: &Tensor) {
        DeviceKvAllocator::free(self.states.as_ref().expect("state slots"), slots);
    }

    fn available_size(&self) -> usize {
        DeviceKvAllocator::available_size(self.states.as_ref().expect("state slots"))
    }
}

impl DeviceKvAllocator<FakeBackend> for FakeRingAllocator {
    fn alloc(&self, n: usize) -> Option<Tensor> {
        self.full.alloc(n)
    }

    fn free(&self, indices: &Tensor) {
        self.full.free(indices);
    }

    fn available_size(&self) -> usize {
        self.full.available_size()
    }

    fn set_transfer_done_event(&self, _direction: TransferDirection, _finish: &FakeEventHandle) {}

    fn swa_ops(&self) -> Option<&dyn crate::hicache::SwaKvOps> {
        Some(self)
    }

    fn state_ops(&self) -> Option<&dyn crate::hicache::StateSlotOps> {
        self.states.as_ref().map(|_| self as &dyn crate::hicache::StateSlotOps)
    }
}

impl crate::hicache::SwaKvOps for FakeRingAllocator {
    fn swa_available_size(&self) -> usize {
        self.ring_capacity
    }

    fn translate_full_to_swa(&self, full: &Tensor) -> Tensor {
        Tensor::from_indices(vec![0; full.numel()], (Kind::Int64, Device::Cpu))
    }

    fn set_full_to_swa_mapping(&self, _full: &Tensor, _swa: &Tensor) {}

    fn clear_full_to_swa_mapping(&self, _full: &Tensor) {}

    fn free_swa(&self, _full: &Tensor) {}

    fn alloc_full_only(&self, n: usize) -> Option<Tensor> {
        self.full.alloc(n)
    }

    fn free_full_only(&self, full: &Tensor) {
        self.full.free(full);
    }
}

/// Full allocator plus a pool of state snapshot slots.
pub struct FakeStateAllocator {
    pub full: FakeSlotAllocator,
    pub states: FakeSlotAllocator,
}

impl FakeStateAllocator {
    pub fn new(full: usize, states: usize) -> Self {
        FakeStateAllocator {
            full: FakeSlotAllocator::new(full),
            states: FakeSlotAllocator::new(states),
        }
    }
}

impl DeviceKvAllocator<FakeBackend> for FakeStateAllocator {
    fn alloc(&self, n: usize) -> Option<Tensor> {
        self.full.alloc(n)
    }

    fn free(&self, indices: &Tensor) {
        self.full.free(indices);
    }

    fn available_size(&self) -> usize {
        self.full.available_size()
    }

    fn set_transfer_done_event(&self, _direction: TransferDirection, _finish: &FakeEventHandle) {}

    fn state_ops(&self) -> Option<&dyn crate::hicache::StateSlotOps> {
        Some(self)
    }
}

impl crate::hicache::StateSlotOps for FakeStateAllocator {
    fn alloc(&self, n: usize) -> Option<Tensor> {
        DeviceKvAllocator::alloc(&self.states, n)
    }

    fn free(&self, slots: &Tensor) {
        DeviceKvAllocator::free(&self.states, slots);
    }

    fn available_size(&self) -> usize {
        DeviceKvAllocator::available_size(&self.states)
    }
}

/// Host page bytes in memory, keyed by pool and first host slot: a
/// [`crate::storage::HostPageIo`] for CPU tests of the disk tier. A page
/// never written reads as zeros of `page_bytes`.
pub struct MemHostPages {
    page_bytes: usize,
    pages: Mutex<std::collections::HashMap<(PoolName, u32), Vec<u8>>>,
}

impl MemHostPages {
    /// Every pool's host page is `page_bytes` long.
    pub fn new(page_bytes: usize) -> Self {
        Self { page_bytes, pages: Mutex::new(std::collections::HashMap::new()) }
    }

    /// Store `bytes` as the host page of `pool` at `slot`, as a device-to-host
    /// copy would.
    pub fn put(&self, pool: PoolName, slot: u32, bytes: &[u8]) {
        assert_eq!(bytes.len(), self.page_bytes, "one whole page");
        self.pages.lock().insert((pool, slot), bytes.to_vec());
    }

    /// The host page of `pool` at `slot`, if it was written.
    pub fn get(&self, pool: PoolName, slot: u32) -> Option<Vec<u8>> {
        self.pages.lock().get(&(pool, slot)).cloned()
    }
}

impl crate::storage::HostPageIo for MemHostPages {
    fn page_bytes(&self, _pool: PoolName) -> usize {
        self.page_bytes
    }
    fn read_page(&self, pool: PoolName, slot: u32, dst: &mut [u8]) {
        match self.pages.lock().get(&(pool, slot)) {
            Some(p) => dst.copy_from_slice(p),
            None => dst.fill(0),
        }
    }
    fn write_page(&self, pool: PoolName, slot: u32, src: &[u8]) {
        self.pages.lock().insert((pool, slot), src.to_vec());
    }
}
