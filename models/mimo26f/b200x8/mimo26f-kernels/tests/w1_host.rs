//! Host-side contract tests for `DeviceBuf`, `Stream` and `Event`.
//!
//! These run without a GPU: they exercise the ownership and bounds invariants,
//! which are exactly the ones that fail silently in production. The byte
//! round-trip through real device memory is a hardware smoke test
//! and is not attempted here - in a `mimo26f_no_cuda` build the CUDA
//! entry points are stubs that fail by design, so an allocation cannot succeed and
//! pretending otherwise would test the stub rather than the contract.
//!
//! Ownership of *handles* is different from ownership of memory: the stubs hand out
//! opaque tokens that this crate never dereferences, so a view-versus-owned drop can
//! be told apart by counting teardown calls. `test_hooks::stub_mode()` reports when
//! those counters are inert (hardware build), and the counter-dependent checks skip
//! loudly there rather than passing vacuously.

use std::ffi::c_void;
use std::sync::{Mutex, MutexGuard, OnceLock};

use mimo26f_kernels::host::{DeviceBuf, Graph, Stream};
use mimo26f_kernels::test_hooks;

/// The teardown and allocation counters behind `test_hooks` are process-global, and `cargo
/// test` runs test functions in threads: a counter read while another test allocates or
/// drops is a flaky failure waiting to happen (measured 2026-09-26 - a run reported the host
/// allocation counter at 1 instead of 0 because a sibling test had allocated pinned memory
/// in between). Every test in this file takes this lock, which costs nothing at this size and
/// removes the whole class of cross-test interference.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// I-B1: every offset API rejects out-of-range access loudly.
#[test]
fn offsets_are_bounds_checked() {
    let _serial = serial();
    let mut b = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 8);
    assert!(std::panic::catch_unwind(move || {
        let _ = b.write(1, &[0u8; 8]);
    })
    .is_err());

    let b = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 8);
    assert!(std::panic::catch_unwind(move || {
        let mut out = [0u8; 9];
        let _ = b.read(0, &mut out);
    })
    .is_err());

    // `ptr_at` is debug-checked by design (hot path; the reference does the same),
    // so this leg is asserted where the check exists. `write`/`read` above use a
    // hard assert and are checked in every build.
    #[cfg(debug_assertions)]
    {
        let b = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 8);
        assert!(std::panic::catch_unwind(move || {
            let _ = b.ptr_at(9);
        })
        .is_err());
    }
}

/// I-B1/I-B2: in-range offsets are accepted, and a view is never pinned.
#[test]
fn in_range_view_reports_its_geometry() {
    let _serial = serial();
    let b = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 32);
    assert_eq!(b.bytes(), 32);
    assert!(!b.is_pinned());
    // The end offset is legal (a zero-length access at the end); one past is not.
    assert!(std::panic::catch_unwind(|| b.ptr_at(32)).is_ok());
    assert_eq!(b.host_f32(1), None, "a VRAM view exposes no host slice");
}

/// I-B3: dropping a non-owning view must not free foreign memory, while dropping
/// an owning buffer must free exactly once. Both directions are observed on the
/// same counter, so neither assertion can pass vacuously.
#[test]
fn memory_ownership_decides_whether_free_runs() {
    let _serial = serial();
    let before = test_hooks::free_calls();
    {
        let _view = DeviceBuf::from_dev_ptr(0x1000 as *mut c_void, 64);
    }
    let after_view = test_hooks::free_calls();
    assert_eq!(
        before, after_view,
        "dropping a non-owning view called the free path: {before:?} -> {after_view:?}"
    );

    if !test_hooks::stub_mode() {
        eprintln!(
            "note: hardware build - the free counters are inert, so only the \
             'a view must not free' direction is checked here"
        );
        return;
    }

    // Owned direction, for real: the stub allocates host memory faithfully, so an
    // owning pinned buffer must free its block exactly once on drop.
    {
        let owned = DeviceBuf::alloc_pinned(256).expect("the stub allocates host memory");
        assert!(owned.is_pinned());
    }
    let after_owned = test_hooks::free_calls();
    assert_eq!(
        after_owned,
        (after_view.0, after_view.1 + 1),
        "an owning pinned buffer must free its host block exactly once: \
         {after_view:?} -> {after_owned:?}"
    );

    // Known-bad control: the counter is live, so the equality above is not vacuous.
    test_hooks::touch_teardown_paths();
    let touched = test_hooks::free_calls();
    assert!(
        touched.0 > after_owned.0 && touched.1 > after_owned.1,
        "free-call counters never move: {after_owned:?} -> {touched:?}"
    );
}

/// I-S4: a non-owning stream view must not destroy the caller's handle, an owned
/// stream must destroy exactly one.
#[test]
fn stream_ownership_decides_whether_destroy_runs() {
    let _serial = serial();
    let (before_s, before_e) = test_hooks::destroy_calls();
    {
        let _view = Stream::from_raw(0x2000 as *mut c_void);
        assert_eq!(_view.as_raw(), 0x2000 as *mut c_void);
    }
    let (after_s, after_e) = test_hooks::destroy_calls();
    assert_eq!(
        (before_s, before_e),
        (after_s, after_e),
        "dropping a non-owning stream view destroyed a handle it does not own"
    );

    if !test_hooks::stub_mode() {
        eprintln!(
            "note: hardware build - the destroy counters are inert; the owned-stream \
             direction is covered by the unit tests instead"
        );
        return;
    }

    // Known-bad control: an owned stream created here must be destroyed on drop.
    {
        let _owned = Stream::new_nonblocking().expect("the stub hands out a handle");
    }
    let (owned_s, _) = test_hooks::destroy_calls();
    assert_eq!(
        owned_s,
        after_s + 1,
        "an owned stream must be destroyed exactly once on drop"
    );
}

/// Graph capture through the public API: capture, replay and release. Replay must not
/// capture again or tear anything down, and a `Graph` is `Send` (it may be handed to
/// another thread) while the buffers its chain references must outlive it (I-G4).
#[test]
fn capture_and_replay_through_the_public_api() {
    let _serial = serial();
    fn assert_send<T: Send>() {}
    assert_send::<Graph>();

    let graph = Graph::capture(|| Ok(())).expect("capture must succeed against the stub");

    if !test_hooks::stub_mode() {
        eprintln!("note: hardware build - the graph counters are inert, skipping them");
        return;
    }
    let (end0, graph_destroy0, exec_destroy0, _) = test_hooks::graph_calls();
    {
        let stream = Stream::new_nonblocking().expect("the stub hands out a handle");
        graph.launch(&stream).expect("replay against the stub succeeds");
    }
    let (end1, graph_destroy1, exec_destroy1, _) = test_hooks::graph_calls();
    assert_eq!(
        (end1, graph_destroy1, exec_destroy1),
        (end0, graph_destroy0, exec_destroy0),
        "replay must neither re-capture nor release the graph"
    );
}

/// I-B4: `DeviceBuf` and `Stream` are `Send` (they may move to another thread) but
/// deliberately not `Sync`. The positive half is a compile-time assertion; the
/// negative half is documented on the types, since asserting a missing trait impl
/// needs a build failure rather than a runtime check.
#[test]
fn handles_are_send() {
    let _serial = serial();
    fn assert_send<T: Send>() {}
    assert_send::<DeviceBuf>();
    assert_send::<Stream>();
    assert_send::<mimo26f_kernels::host::Event>();
}

/// Without a device, VRAM allocation must fail cleanly (an error, not a panic and not
/// a null pointer that later looks valid) while pinned *host* memory works, because
/// host memory is the one thing a stub can provide faithfully.
/// (`expect_err` needs `T: Debug`, and `DeviceBuf` deliberately implements no
/// formatting traits that could print raw device pointers.)
#[test]
fn vram_allocation_fails_but_pinned_host_works() {
    let _serial = serial();
    if !test_hooks::stub_mode() {
        eprintln!("note: hardware build - allocations are expected to succeed, skipping");
        return;
    }
    // Each failing path must have reached its own CUDA entry point, so the counters
    // move by exactly one on the matching axis - a short-circuit inside our own code
    // would leave them still.
    let (dev0, host0) = test_hooks::alloc_calls();
    let e = match DeviceBuf::alloc(4096) {
        Ok(_) => panic!("alloc succeeded without a CUDA device"),
        Err(e) => e,
    };
    let (dev1, host1) = test_hooks::alloc_calls();
    assert_eq!(
        (dev1, host1),
        (dev0 + 1, host0),
        "cudaMalloc was not the failing call: {dev0}/{host0} -> {dev1}/{host1}"
    );
    assert!(
        e.0.contains("cudaMalloc"),
        "unexpected error text: {}",
        e.0
    );
    let pinned = DeviceBuf::alloc_pinned(4096).expect("the stub allocates host memory");
    let (dev2, host2) = test_hooks::alloc_calls();
    assert_eq!(
        (dev2, host2),
        (dev1, host1 + 1),
        "cudaHostAlloc was not the call that produced the pinned buffer: \
         {dev1}/{host1} -> {dev2}/{host2}"
    );
    assert!(pinned.is_pinned());
    assert_eq!(pinned.device(), -1, "pinned host memory has no device (I-B2)");
    assert!(pinned.host_f32(4).is_some(), "a pinned buffer exposes a host view");
    drop(pinned);
}
