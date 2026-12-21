//! Host-tier page copies issued from threads of their own.
//!
//! A load-back of a long prefix is tens of thousands of copies, and issuing them to the copy
//! engines takes the host as long as the copies run. [`ThreadedCopier`] gives every copy
//! stream a thread that issues the stream's work in the order it was asked for, so the step
//! thread goes on launching steps meanwhile.
//!
//! Ordering is CUDA's, with one addition: an event asked to be recorded on a copy stream
//! counts as pending until its thread has recorded it. [`PageCopier::query`] is false until
//! then, a copy stream's wait happens on its own thread, and a wait of the forward stream (or
//! of the host) first waits for the thread to record the event. Work only ever waits for work
//! asked for earlier, so the threads cannot wait for each other in a circle.
//!
//! A failed copy is never silent: the copier refuses every later copy and panics where the
//! step thread would next rely on one, as a failed CUDA call on the step thread does.

use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use crate::forward_device::capacity_l2::PageCopier;

/// The device calls behind a [`ThreadedCopier`]; every call is issued by one thread at a time
/// per stream.
pub(crate) trait CopyDevice: Send + Sync + 'static {
    type Stream: Send + Sync + 'static;
    type Event: Send + Sync + 'static;
    /// Bind the calling (new) thread to the rank's device.
    fn attach(&self) -> Result<(), String>;
    fn new_stream(&self) -> Result<Self::Stream, String>;
    fn new_event(&self) -> Result<Self::Event, String>;
    /// `None`: the forward stream.
    fn record(&self, event: &Self::Event, stream: Option<&Self::Stream>) -> Result<(), String>;
    /// `None`: the forward stream.
    fn wait_event(&self, stream: Option<&Self::Stream>, event: &Self::Event) -> Result<(), String>;
    fn query(&self, event: &Self::Event) -> Result<bool, String>;
    fn synchronize_event(&self, event: &Self::Event) -> Result<(), String>;
    fn synchronize(&self, stream: &Self::Stream) -> Result<(), String>;
    /// Refuse pairs outside the pools.
    fn check(&self, pairs: &[(u32, u32)]) -> Result<(), String>;
    /// Issue the copies of checked `pairs`.
    fn copy_pages(&self, stream: &Self::Stream, to_host: bool, pairs: &[(u32, u32)]) -> Result<(), String>;
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Default)]
struct Asked {
    /// Records asked of copy threads, and those issued.
    records: u64,
    recorded: u64,
    /// Waits for this event that copy threads have not issued yet.
    waits: u32,
}

struct Cell<E> {
    event: E,
    asked: Mutex<Asked>,
    changed: Condvar,
}

impl<E> Cell<E> {
    /// Until the first `upto` records asked for are issued.
    fn recorded(&self, upto: u64) {
        let mut asked = lock(&self.asked);
        while asked.recorded < upto {
            asked = self.changed.wait(asked).unwrap_or_else(|e| e.into_inner());
        }
    }
    /// Until every record asked for is issued.
    fn settled(&self) {
        let records = lock(&self.asked).records;
        self.recorded(records);
    }
}

pub(crate) struct Event<D: CopyDevice>(Arc<Cell<D::Event>>);

enum Op<D: CopyDevice> {
    Record(Arc<Cell<D::Event>>),
    /// The event, and how many of its records had been asked for.
    Wait(Arc<Cell<D::Event>>, u64),
    Copy(bool, Vec<(u32, u32)>),
    /// Drain the stream, then answer.
    Synchronize(Sender<()>),
}

/// A copy stream and the thread that issues its work.
pub(crate) struct Stream<D: CopyDevice> {
    ops: Option<Mutex<Sender<Op<D>>>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl<D: CopyDevice> Stream<D> {
    fn ask(&self, op: Op<D>) {
        let ops = self.ops.as_ref().expect("a live copy stream");
        lock(ops).send(op).expect("GLM-5.3 host tier: the copy thread is gone");
    }
}

impl<D: CopyDevice> Drop for Stream<D> {
    /// The thread issues what it was asked for, drains the stream and ends.
    fn drop(&mut self) {
        self.ops = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub(crate) struct ThreadedCopier<D> {
    device: Arc<D>,
    /// The first failure of a copy thread.
    failed: Arc<OnceLock<String>>,
}

impl<D: CopyDevice> ThreadedCopier<D> {
    pub(crate) fn new(device: Arc<D>) -> Self {
        Self { device, failed: Arc::new(OnceLock::new()) }
    }

    fn sound(&self) {
        if let Some(why) = self.failed.get() {
            panic!("{why}");
        }
    }

    /// Issue one stream's work, in order. After a failure nothing more reaches the device, but
    /// everyone waiting for this thread is still answered (and then sees the failure).
    fn issue(device: &D, stream: &D::Stream, failed: &OnceLock<String>, ops: Receiver<Op<D>>) {
        let run = |call: &dyn Fn() -> Result<(), String>| {
            if failed.get().is_none() {
                if let Err(why) = call() {
                    eprintln!("HOST_TIER_COPY_FAILED {why}");
                    let _ = failed.set(why);
                }
            }
        };
        run(&|| device.attach());
        for op in ops {
            match op {
                Op::Record(cell) => {
                    run(&|| device.record(&cell.event, Some(stream)));
                    lock(&cell.asked).recorded += 1;
                    cell.changed.notify_all();
                }
                Op::Wait(cell, records) => {
                    cell.recorded(records);
                    run(&|| device.wait_event(Some(stream), &cell.event));
                    lock(&cell.asked).waits -= 1;
                    cell.changed.notify_all();
                }
                Op::Copy(to_host, pairs) => run(&|| device.copy_pages(stream, to_host, &pairs)),
                Op::Synchronize(done) => {
                    run(&|| device.synchronize(stream));
                    let _ = done.send(());
                }
            }
        }
        run(&|| device.synchronize(stream));
    }
}

impl<D: CopyDevice> PageCopier for ThreadedCopier<D> {
    type Stream = Stream<D>;
    type Event = Event<D>;

    fn new_stream(&self) -> Stream<D> {
        let stream = self.device.new_stream().expect("GLM-5.3 host tier: a copy stream");
        let (ops, asked) = channel();
        let (device, failed) = (Arc::clone(&self.device), Arc::clone(&self.failed));
        let thread = std::thread::Builder::new()
            .name("glm53-page-copy".into())
            .spawn(move || Self::issue(&device, &stream, &failed, asked))
            .expect("GLM-5.3 host tier: a copy thread");
        Stream { ops: Some(Mutex::new(ops)), thread: Some(thread) }
    }

    fn new_event(&self, _enable_timing: bool) -> Event<D> {
        let event = self.device.new_event().expect("GLM-5.3 host tier: a copy event");
        Event(Arc::new(Cell { event, asked: Mutex::default(), changed: Condvar::new() }))
    }

    /// `None`: the forward stream, which wrote the KV a backup reads and may still read pages
    /// a load-back reuses.
    fn record(&self, event: &Event<D>, stream: Option<&Stream<D>>) {
        self.sound();
        let Some(stream) = stream else {
            // A copy thread's wait is for the record it was asked to wait for, never for this
            // later one.
            let mut asked = lock(&event.0.asked);
            while asked.waits > 0 || asked.recorded < asked.records {
                asked = event.0.changed.wait(asked).unwrap_or_else(|e| e.into_inner());
            }
            drop(asked);
            return self.device.record(&event.0.event, None).expect("GLM-5.3 host tier: record a copy event");
        };
        lock(&event.0.asked).records += 1;
        stream.ask(Op::Record(Arc::clone(&event.0)));
    }

    fn wait_event(&self, stream: Option<&Stream<D>>, event: &Event<D>) {
        let Some(stream) = stream else {
            event.0.settled();
            self.sound();
            return self.device.wait_event(None, &event.0.event).expect("GLM-5.3 host tier: wait on a copy event");
        };
        self.sound();
        let records = {
            let mut asked = lock(&event.0.asked);
            asked.waits += 1;
            asked.records
        };
        stream.ask(Op::Wait(Arc::clone(&event.0), records));
    }

    fn query(&self, event: &Event<D>) -> bool {
        let issued = {
            let asked = lock(&event.0.asked);
            asked.recorded == asked.records
        };
        self.sound();
        issued && self.device.query(&event.0.event).expect("GLM-5.3 host tier: query a copy event")
    }

    fn synchronize(&self, stream: &Stream<D>) {
        let (done, drained) = channel();
        stream.ask(Op::Synchronize(done));
        drained.recv().expect("GLM-5.3 host tier: the copy thread is gone");
        self.sound();
    }

    fn synchronize_event(&self, event: &Event<D>) {
        event.0.settled();
        self.sound();
        self.device.synchronize_event(&event.0.event).expect("GLM-5.3 host tier: wait for a copy event");
    }

    fn copy_pages(&self, stream: &Stream<D>, to_host: bool, pairs: &[(u32, u32)]) -> Result<(), String> {
        if let Some(why) = self.failed.get() {
            return Err(why.clone());
        }
        self.device.check(pairs)?;
        stream.ask(Op::Copy(to_host, pairs.to_vec()));
        Ok(())
    }
}

/// `pairs` as runs `(device page, host page, pages)` of pages that follow each other on both
/// sides: one copy a run and layer.
pub(crate) fn runs(pairs: &[(u32, u32)]) -> Vec<(u32, u32, u32)> {
    let mut pairs = pairs.to_vec();
    pairs.sort_unstable();
    let mut runs: Vec<(u32, u32, u32)> = Vec::new();
    for (device, host) in pairs {
        match runs.last_mut() {
            Some((d, h, n)) if *d + *n == device && *h + *n == host => *n += 1,
            _ => runs.push((device, host, 1)),
        }
    }
    runs
}

#[cfg(test)]
#[path = "capacity_copy_thread_tests.rs"]
mod tests;
