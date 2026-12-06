//! Controller tests against a recording fake backend.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;

use super::*;
use crate::hicache::fake::*;
use crate::hicache::host_alloc::HostPoolGeometry;

const PAGE: usize = 2;

fn host_alloc(pages: usize) -> Arc<HostSlotAllocator> {
    // page_num = size // page + 1, so ask for (pages - 1) pages of bytes.
    let g = HostPoolGeometry::new(((pages - 1) * PAGE * 4) as u64, 4, PAGE, 0, 0.0);
    Arc::new(HostSlotAllocator::new(g))
}

fn entry(name: PoolName, allocator: Option<Arc<HostSlotAllocator>>, size_per_token: usize) -> HostPoolEntry {
    HostPoolEntry {
        name,
        allocator,
        size_per_token,
        layer_mapper: None,
        host_evict: None,
        device: None,
        packed_draft_depths: 0,
    }
}

type Ctl = HiCacheController<FakeBackend, FakeDeviceAlloc>;

fn controller(others: Vec<HostPoolEntry>, host_pages: usize) -> (Ctl, Arc<FakeBackend>, Arc<FakeDeviceAlloc>) {
    let backend = Arc::new(FakeBackend::default());
    let dev = Arc::new(FakeDeviceAlloc {
        capacity: 64,
        ..Default::default()
    });
    let group = HostPoolGroup::new(entry(PoolName::Kv, Some(host_alloc(host_pages)), 10), others);
    let ctl = HiCacheController::new(
        Arc::clone(&backend),
        Arc::clone(&dev),
        group,
        PAGE,
        2,
        WritePolicy::WriteThroughSelective,
        false,
    );
    (ctl, backend, dev)
}

fn idx(v: &[u32]) -> Tensor {
    Tensor::from_slice(v)
}

fn sidecar_of_kv(id: u16) -> OpPoolTransfer {
    OpPoolTransfer {
        name: PoolName::Sidecar(id),
        indices_from_pool: Some(PoolName::Kv),
        ..Default::default()
    }
}

#[test]
fn queued_writes_merge_into_one_d2h_and_sidecars_ride_the_anchor() {
    let (mut ctl, backend, dev) = controller(vec![entry(PoolName::Sidecar(3), None, 6)], 8);
    let h1 = ctl
        .write(idx(&[10, 11]), None, Some(1), Some(vec![sidecar_of_kv(3)]), false)
        .unwrap()
        .unwrap();
    let h2 = ctl
        .write(idx(&[20, 21]), None, Some(2), Some(vec![sidecar_of_kv(3)]), false)
        .unwrap()
        .unwrap();
    assert_eq!((h1.to_vec(), h2.to_vec()), (vec![0, 1], vec![2, 3]));
    assert!(ctl.has_inflight_device_transfers());
    ctl.start_writing().unwrap();

    let d2h: Vec<String> = backend.log().into_iter().filter(|l| l.starts_with("d2h")).collect();
    assert_eq!(
        d2h,
        vec![
            "d2h Kv host=[0, 1, 2, 3] dev=[10, 11, 20, 21]".to_string(),
            "d2h Sidecar(3) host=[0, 1, 2, 3] dev=[10, 11, 20, 21]".to_string(),
        ]
    );
    assert_eq!(*dev.done_events.lock(), vec![TransferDirection::Write]);
    assert_eq!(ctl.count_ready_write_acks(), 1);
    let ack = ctl.pop_write_ack().unwrap();
    assert_eq!(ack.node_ids, vec![1, 2]);
    assert_eq!(ack.num_tokens, 4);
    // The sidecar rides KV: counted in bytes, not in per-pool tokens.
    assert_eq!(ack.num_tokens_by_pool, vec![(PoolName::Kv, 4)]);
    assert_eq!(ack.num_bytes, 4 * 10 + 4 * 6);
    assert!(!ctl.has_inflight_device_transfers());
}

#[test]
fn d2h_waits_on_a_start_event_from_the_forward_stream() {
    let (mut ctl, backend, _) = controller(vec![], 4);
    ctl.write(idx(&[5, 6]), None, Some(1), None, true).unwrap().unwrap();
    let log = backend.log();
    // start event recorded on fwd, then d2h waits on it before copying.
    let start = log.iter().position(|l| l.ends_with(" fwd")).unwrap();
    let wait = log.iter().position(|l| l.starts_with("wait d2h")).unwrap();
    let copy = log.iter().position(|l| l.starts_with("d2h")).unwrap();
    assert!(start < wait && wait < copy, "{log:?}");
}

#[test]
fn full_host_returns_none_and_side_pool_failure_rolls_back() {
    // Anchor has 2 pages; the independent side pool has 1 page (2 slots).
    let side = host_alloc(1);
    let (mut ctl, _, _) = controller(vec![entry(PoolName::Swa, Some(Arc::clone(&side)), 4)], 2);
    let swa = |dev: &[u32]| OpPoolTransfer {
        name: PoolName::Swa,
        device_indices: Some(idx(dev)),
        ..Default::default()
    };
    // Side pool needs 4 slots but has 2: the anchor allocation is undone.
    assert!(ctl
        .write(idx(&[1, 2]), None, None, Some(vec![swa(&[7, 8, 9, 10])]), false)
        .unwrap()
        .is_none());
    assert_eq!(ctl.host().anchor().allocator.as_ref().unwrap().available_size(), 4);
    assert_eq!(side.available_size(), 2);
    // A fitting side pool gets its own slots.
    assert!(ctl
        .write(idx(&[1, 2]), None, None, Some(vec![swa(&[7, 8])]), false)
        .unwrap()
        .is_some());
    assert_eq!(side.available_size(), 0);
    // Anchor exhausted.
    assert!(ctl.write(idx(&[3, 4]), None, None, None, false).unwrap().is_some());
    assert!(ctl.write(idx(&[5, 6]), None, None, None, false).unwrap().is_none());
}

#[test]
fn host_evict_hook_runs_once_when_the_anchor_is_full() {
    let backend = Arc::new(FakeBackend::default());
    let dev = Arc::new(FakeDeviceAlloc {
        capacity: 64,
        ..Default::default()
    });
    let anchor_alloc = host_alloc(1);
    let calls = Arc::new(AtomicUsize::new(0));
    let mut anchor = entry(PoolName::Kv, Some(Arc::clone(&anchor_alloc)), 10);
    let (a2, c2) = (Arc::clone(&anchor_alloc), Arc::clone(&calls));
    let held: Arc<Mutex<Option<Tensor>>> = Arc::new(Mutex::new(None));
    let h2 = Arc::clone(&held);
    anchor.host_evict = Some(Box::new(move |_n| {
        c2.fetch_add(1, Ordering::SeqCst);
        if let Some(t) = h2.lock().take() {
            a2.free(&t).unwrap();
        }
    }));
    let mut ctl: Ctl = HiCacheController::new(
        backend,
        dev,
        HostPoolGroup::new(anchor, vec![]),
        PAGE,
        2,
        WritePolicy::WriteThrough,
        false,
    );
    let first = ctl.write(idx(&[1, 2]), None, None, None, false).unwrap().unwrap();
    *held.lock() = Some(first);
    assert!(ctl.write(idx(&[3, 4]), None, None, None, false).unwrap().is_some());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn load_runs_layer_major_with_one_event_per_layer() {
    let mut side = entry(PoolName::Sidecar(1), None, 2);
    side.layer_mapper = None;
    let (mut ctl, backend, _) = controller(vec![side], 4);
    let dev = ctl
        .load(idx(&[0, 1]), None, Some(7), Some(vec![sidecar_of_kv(1)]), None, None)
        .unwrap();
    assert_eq!(dev.to_vec(), vec![0, 1]);
    backend.clear_log();
    let producer = ctl.start_loading().unwrap().unwrap();
    assert_eq!(producer, 0);
    // Sidecar holds 1 host layer, so it is skipped at layer 1.
    let copies: Vec<String> = backend.log().into_iter().filter(|l| l.starts_with("h2d")).collect();
    assert_eq!(copies, vec!["h2d Kv L0", "h2d Sidecar(1) L0", "h2d Kv L1"]);
    // Each layer's event is recorded on h2d right after that layer's copies.
    let full = backend.log();
    let l0 = full.iter().position(|l| l == "h2d Sidecar(1) L0").unwrap();
    let l1 = full.iter().position(|l| l == "h2d Kv L1").unwrap();
    assert!(full[l0 + 1].starts_with("record") && full[l0 + 1].ends_with(" h2d"));
    assert!(full[l1 + 1].starts_with("record") && full[l1 + 1].ends_with(" h2d"));
    let ack = ctl.pop_load_ack().unwrap();
    assert_eq!(ack.node_ids, vec![7]);
}

#[test]
fn packed_draft_layers_finish_before_the_last_target_layer() {
    let mut kv = entry(PoolName::Kv, Some(host_alloc(4)), 10);
    // Host layers: target 0,1 then draft depth 0 at host layer 2.
    kv.layer_mapper = Some(Arc::new(|l| (l < 3).then_some(l)));
    kv.packed_draft_depths = 1;
    let backend = Arc::new(FakeBackend::default());
    let dev = Arc::new(FakeDeviceAlloc {
        capacity: 64,
        ..Default::default()
    });
    let mut ctl: Ctl = HiCacheController::new(
        Arc::clone(&backend),
        dev,
        HostPoolGroup::new(kv, vec![]),
        PAGE,
        2,
        WritePolicy::WriteThrough,
        false,
    );
    ctl.load(idx(&[0, 1]), None, None, None, None, None).unwrap();
    backend.clear_log();
    ctl.start_loading().unwrap();
    let copies: Vec<String> = backend.log().into_iter().filter(|l| l.starts_with("h2d")).collect();
    assert_eq!(copies, vec!["h2d Kv L0", "h2d Kv draft0 L2", "h2d Kv L1"]);
}

#[test]
fn producer_sets_rotate_and_reuse_requires_completion() {
    let (mut ctl, backend, _) = controller(vec![], 8);
    backend.hold.store(true, Ordering::SeqCst);
    for expected in 0..3 {
        ctl.load(idx(&[0, 1]), None, None, None, None, None).unwrap();
        assert_eq!(ctl.start_loading().unwrap(), Some(expected));
    }
    assert_eq!(ctl.count_ready_load_acks(), 0);
    backend.release_all();
    assert_eq!(ctl.count_ready_load_acks(), 3);
    ctl.load(idx(&[0, 1]), None, None, None, None, None).unwrap();
    assert_eq!(ctl.start_loading().unwrap(), Some(0));
    assert_eq!(ctl.start_loading().unwrap(), None);
}

#[test]
#[should_panic(expected = "Producer finish event should be ready")]
fn reusing_an_unfinished_producer_set_panics() {
    let (mut ctl, backend, _) = controller(vec![], 8);
    backend.hold.store(true, Ordering::SeqCst);
    for _ in 0..4 {
        ctl.load(idx(&[0, 1]), None, None, None, None, None).unwrap();
        ctl.start_loading().unwrap();
    }
}

#[test]
fn ready_acks_are_counted_as_a_prefix() {
    let (mut ctl, backend, _) = controller(vec![], 8);
    ctl.write(idx(&[1, 2]), None, Some(1), None, true).unwrap();
    backend.hold.store(true, Ordering::SeqCst);
    ctl.write(idx(&[3, 4]), None, Some(2), None, true).unwrap();
    backend.hold.store(false, Ordering::SeqCst);
    ctl.write(idx(&[5, 6]), None, Some(3), None, true).unwrap();
    // The third is done but sits behind a pending one.
    assert_eq!(ctl.count_ready_write_acks(), 1);
    backend.release_all();
    assert_eq!(ctl.count_ready_write_acks(), 3);
}

#[test]
fn load_fence_waits_on_the_forward_stream_first() {
    let (mut ctl, backend, _) = controller(vec![], 4);
    ctl.set_load_fence(true);
    ctl.load(idx(&[0, 1]), None, None, None, None, None).unwrap();
    backend.clear_log();
    ctl.start_loading().unwrap();
    let log = backend.log();
    let fence_wait = log.iter().position(|l| l.starts_with("wait h2d")).unwrap();
    let first_copy = log.iter().position(|l| l.starts_with("h2d")).unwrap();
    assert!(fence_wait < first_copy, "{log:?}");
    // Two waits on h2d: the forward fence and the producer start event.
    assert_eq!(log.iter().filter(|l| l.starts_with("wait h2d")).count(), 2);
}

#[test]
fn failed_side_pool_device_alloc_frees_the_anchor_slots() {
    let mut swa = entry(PoolName::Swa, Some(host_alloc(2)), 4);
    swa.device = Some(DevicePoolHooks {
        alloc: Box::new(|_| None),
        free: Box::new(|_| {}),
        evict: None,
    });
    let (mut ctl, _, dev) = controller(vec![swa], 4);
    let pool = OpPoolTransfer {
        name: PoolName::Swa,
        host_indices: Some(idx(&[0, 1])),
        ..Default::default()
    };
    assert!(ctl.load(idx(&[0, 1]), None, None, Some(vec![pool]), None, None).is_none());
    assert_eq!(*dev.freed.lock(), vec![vec![0, 1]]);
}

#[test]
fn merge_keeps_minimum_priority_and_groups_side_pools() {
    let t = |name, h: &[u32]| OpPoolTransfer {
        name,
        host_indices: Some(idx(h)),
        device_indices: Some(idx(h)),
        ..Default::default()
    };
    let ops = vec![
        CacheOperation::new(0, idx(&[0]), idx(&[9]), Some(1), Some(5), Some(vec![t(PoolName::Swa, &[1])])),
        CacheOperation::new(1, idx(&[1]), idx(&[8]), Some(2), Some(3), Some(vec![t(PoolName::Swa, &[2]), t(PoolName::Indexer, &[3])])),
    ];
    let m = CacheOperation::merge_ops(2, ops);
    assert_eq!(m.priority, 3);
    assert_eq!(m.node_ids, vec![1, 2]);
    let pools = m.pool_transfers.unwrap();
    assert_eq!(pools.len(), 2);
    assert_eq!(pools[0].name, PoolName::Swa);
    assert_eq!(pools[0].host_indices.as_ref().unwrap().to_vec(), vec![1, 2]);
    assert_eq!(pools[1].name, PoolName::Indexer);
}

#[test]
fn logical_anchor_moves_no_bytes_but_anchors_sidecars() {
    let (mut ctl, backend, _) = controller(vec![entry(PoolName::Sidecar(4), None, 6)], 4);
    backend.logical.lock().push(PoolName::Kv);
    ctl.write(idx(&[8, 9]), None, Some(1), Some(vec![sidecar_of_kv(4)]), true)
        .unwrap()
        .unwrap();
    let d2h: Vec<String> = backend.log().into_iter().filter(|l| l.starts_with("d2h")).collect();
    assert_eq!(d2h, vec!["d2h Sidecar(4) host=[0, 1] dev=[8, 9]".to_string()]);

    ctl.load(idx(&[0, 1]), None, Some(2), Some(vec![sidecar_of_kv(4)]), None, None)
        .unwrap();
    backend.clear_log();
    ctl.start_loading().unwrap();
    let log = backend.log();
    let copies: Vec<&String> = log.iter().filter(|l| l.starts_with("h2d")).collect();
    // The sidecar holds one host layer; the anchor none.
    assert_eq!(copies, vec!["h2d Sidecar(4) L0"]);
    // Both transfer layers still record their event.
    assert_eq!(log.iter().filter(|l| l.starts_with("record") && l.ends_with(" h2d")).count(), 2 + 2);
}
