use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
use std::time::Duration;

use super::*;

#[derive(Clone, Debug, PartialEq)]
enum Call {
    /// Event, stream (0: the forward stream).
    Record(u32, u32),
    Wait(u32, u32),
    Copy(u32, bool, Vec<(u32, u32)>),
    Drain(u32),
}

/// Logs the calls in the order they reach the device. Copies block while `hold` is set and
/// fail while `broken` is.
#[derive(Default)]
struct Device {
    calls: Mutex<Vec<Call>>,
    next: AtomicU32,
    hold: AtomicBool,
    broken: AtomicBool,
}

struct FakeEvent(u32, AtomicBool);

impl Device {
    fn log(&self, call: Call) -> Result<(), String> {
        lock(&self.calls).push(call);
        Ok(())
    }
    fn calls(&self) -> Vec<Call> {
        lock(&self.calls).clone()
    }
    fn id(&self) -> u32 {
        self.next.fetch_add(1, SeqCst) + 1
    }
}

impl CopyDevice for Device {
    type Stream = u32;
    type Event = FakeEvent;
    fn attach(&self) -> Result<(), String> {
        Ok(())
    }
    fn new_stream(&self) -> Result<u32, String> {
        Ok(self.id())
    }
    fn new_event(&self) -> Result<FakeEvent, String> {
        Ok(FakeEvent(self.id(), AtomicBool::new(false)))
    }
    fn record(&self, event: &FakeEvent, stream: Option<&u32>) -> Result<(), String> {
        event.1.store(true, SeqCst);
        self.log(Call::Record(event.0, stream.copied().unwrap_or(0)))
    }
    fn wait_event(&self, stream: Option<&u32>, event: &FakeEvent) -> Result<(), String> {
        assert!(event.1.load(SeqCst), "a wait for an event nothing recorded");
        self.log(Call::Wait(event.0, stream.copied().unwrap_or(0)))
    }
    fn query(&self, _event: &FakeEvent) -> Result<bool, String> {
        Ok(true)
    }
    fn synchronize_event(&self, event: &FakeEvent) -> Result<(), String> {
        assert!(event.1.load(SeqCst), "the host waits for an event nothing recorded");
        Ok(())
    }
    fn synchronize(&self, stream: &u32) -> Result<(), String> {
        self.log(Call::Drain(*stream))
    }
    fn check(&self, pairs: &[(u32, u32)]) -> Result<(), String> {
        if pairs.iter().any(|p| p.0 > 100) { Err("outside".into()) } else { Ok(()) }
    }
    fn copy_pages(&self, stream: &u32, to_host: bool, pairs: &[(u32, u32)]) -> Result<(), String> {
        while self.hold.load(SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        if self.broken.load(SeqCst) {
            return Err("the copy failed".into());
        }
        self.log(Call::Copy(*stream, to_host, pairs.to_vec()))
    }
}

fn copier() -> (Arc<Device>, ThreadedCopier<Device>) {
    let device = Arc::new(Device::default());
    (Arc::clone(&device), ThreadedCopier::new(device))
}

/// Asking returns while the copy is still being issued; the event is not done until its
/// record was issued; then a wait of the forward stream comes after copy and record.
#[test]
fn the_step_thread_does_not_wait_for_the_issue() {
    let (device, copier) = copier();
    let (stream, event) = (copier.new_stream(), copier.new_event(false));
    assert!(copier.query(&event), "an event nothing recorded is done, as for CUDA");
    device.hold.store(true, SeqCst);
    copier.copy_pages(&stream, false, &[(3, 4)]).unwrap();
    copier.record(&event, Some(&stream));
    assert!(!copier.query(&event));
    assert!(device.calls().is_empty());
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(20));
            assert!(device.calls().is_empty(), "the forward stream waited before the record was issued");
            device.hold.store(false, SeqCst);
        });
        copier.wait_event(None, &event);
    });
    assert!(copier.query(&event));
    assert_eq!(device.calls(), vec![Call::Copy(1, false, vec![(3, 4)]), Call::Record(2, 1), Call::Wait(2, 0)]);
}

/// A stream's wait for another stream's copy is issued after that copy's record, without
/// holding up the step thread; the event is recorded again only after the wait was issued.
#[test]
fn streams_wait_for_each_other_in_the_order_asked() {
    let (device, copier) = copier();
    let (out, back, event) = (copier.new_stream(), copier.new_stream(), copier.new_event(false));
    device.hold.store(true, SeqCst);
    copier.copy_pages(&out, true, &[(1, 1)]).unwrap();
    copier.record(&event, Some(&out));
    copier.wait_event(Some(&back), &event);
    assert!(device.calls().is_empty());
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(20));
            device.hold.store(false, SeqCst);
        });
        copier.record(&event, None);
    });
    let calls = device.calls();
    assert_eq!(calls, vec![Call::Copy(1, true, vec![(1, 1)]), Call::Record(3, 1), Call::Wait(3, 2), Call::Record(3, 0)]);
    copier.synchronize(&back);
    assert_eq!(device.calls().last(), Some(&Call::Drain(2)));
}

/// Pairs outside the pools are refused where they are asked for, and nothing is issued.
#[test]
fn bad_pairs_are_refused_at_once() {
    let (device, copier) = copier();
    let stream = copier.new_stream();
    assert!(copier.copy_pages(&stream, false, &[(101, 0)]).is_err());
    copier.synchronize(&stream);
    assert_eq!(device.calls(), vec![Call::Drain(1)]);
}

/// A failed copy: the forward stream never runs on its bytes, later copies are refused, and
/// nobody is left waiting for the thread.
#[test]
fn a_failed_copy_is_never_silent() {
    let (device, copier) = copier();
    let (stream, event) = (copier.new_stream(), copier.new_event(false));
    device.broken.store(true, SeqCst);
    copier.copy_pages(&stream, false, &[(1, 1)]).unwrap();
    copier.record(&event, Some(&stream));
    let why = catch_unwind(AssertUnwindSafe(|| copier.wait_event(None, &event))).unwrap_err();
    assert!(why.downcast_ref::<String>().unwrap().contains("the copy failed"));
    assert!(catch_unwind(AssertUnwindSafe(|| copier.query(&event))).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| copier.synchronize_event(&event))).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| copier.synchronize(&stream))).is_err());
    assert!(copier.copy_pages(&stream, false, &[(1, 1)]).unwrap_err().contains("the copy failed"));
    drop(stream);
    assert!(device.calls().is_empty(), "nothing reaches the device after a failure: {:?}", device.calls());
}

/// Dropping a stream issues what it was asked for and drains it.
#[test]
fn a_dropped_stream_is_drained() {
    let (device, copier) = copier();
    let stream = copier.new_stream();
    copier.copy_pages(&stream, true, &[(1, 2)]).unwrap();
    drop(stream);
    assert_eq!(device.calls(), vec![Call::Copy(1, true, vec![(1, 2)]), Call::Drain(1)]);
}

#[test]
fn pages_in_a_row_on_both_sides_are_one_run() {
    assert_eq!(runs(&[]), vec![]);
    assert_eq!(runs(&[(5, 9), (3, 7), (4, 8), (7, 10), (8, 12), (9, 13)]), vec![(3, 7, 3), (7, 10, 1), (8, 12, 2)]);
    assert_eq!(runs(&[(1, 5), (2, 4), (3, 3)]), vec![(1, 5, 1), (2, 4, 1), (3, 3, 1)]);
}
