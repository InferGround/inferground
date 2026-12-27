//! Thread-local CPU counters around existing CUDA calls; no additional GPU work.
use crate::{Error, Result};
use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::rc::Rc;
use std::time::Instant;

pub const OPERATIONS: [&str; 16] = [
    "cudaMalloc", "cudaFree", "cudaHostAlloc", "cudaFreeHost",
    "cudaMemcpy", "cudaMemcpyAsync", "cudaGetDevice", "cudaSetDevice",
    "cudaStreamSynchronize", "cudaEventSynchronize", "cudaStreamWaitEvent",
    "cudaEventRecord", "cudaStreamCreateWithFlags", "cudaStreamDestroy",
    "cudaEventCreateWithFlags", "cudaEventDestroy",
];

#[derive(Clone, Copy)]
#[repr(usize)]
pub enum Operation {
    Malloc, Free, HostAlloc, FreeHost, Memcpy, MemcpyAsync, GetDevice, SetDevice,
    StreamSync, EventSync, StreamWaitEvent, EventRecord, StreamCreate, StreamDestroy,
    EventCreate, EventDestroy,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Entry {
    pub calls: u64,
    pub bytes: u64,
    pub total_ns: u64,
    pub max_ns: u64,
    pub errors: u64,
    pub first_error: i32,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    pub d2d_bytes: u64,
    pub other_copy_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Snapshot {
    entries: [Entry; 16],
    pub overflowed: bool,
    pub nested: bool,
}

impl Snapshot {
    pub fn entries(&self) -> impl Iterator<Item = (&'static str, Entry)> + '_ {
        OPERATIONS.iter().copied().zip(self.entries.iter().copied())
    }
}

#[derive(Default)]
struct State {
    generation: u64,
    depth: u32,
    snapshot: Snapshot,
}

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static STATE: RefCell<State> = RefCell::new(State::default());
}

pub fn explicit_tls_bytes() -> usize {
    std::mem::size_of::<RefCell<State>>() + std::mem::size_of::<Cell<bool>>()
}

fn sum(left: u64, right: u64, overflowed: &mut bool) -> u64 {
    match left.checked_add(right) {
        Some(value) => value,
        None => { *overflowed = true; u64::MAX }
    }
}

/// Forward the original API once and return its exact status, including errors.
pub(super) fn measure_call(op: Operation, bytes: u64, call: impl FnOnce() -> i32) -> i32 {
    measured(op, bytes, None, call)
}

pub(super) fn measure_copy_call(op: Operation, bytes: u64, kind: i32, call: impl FnOnce() -> i32) -> i32 {
    measured(op, bytes, Some(kind), call)
}

fn measured(op: Operation, bytes: u64, copy_kind: Option<i32>, call: impl FnOnce() -> i32) -> i32 {
    if !ENABLED.try_with(Cell::get).unwrap_or(false) {
        return call();
    }
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        state.depth = state.depth.saturating_add(1);
        if state.depth != 1 { state.snapshot.nested = true; }
    });
    let started = Instant::now();
    let status = call();
    let nanos = started.elapsed().as_nanos();
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        let mut overflowed = state.snapshot.overflowed || nanos > u128::from(u64::MAX);
        let elapsed = nanos.min(u128::from(u64::MAX)) as u64;
        let entry = &mut state.snapshot.entries[op as usize];
        entry.calls = sum(entry.calls, 1, &mut overflowed);
        entry.bytes = sum(entry.bytes, bytes, &mut overflowed);
        entry.total_ns = sum(entry.total_ns, elapsed, &mut overflowed);
        entry.max_ns = entry.max_ns.max(elapsed);
        match copy_kind {
            Some(1) => entry.h2d_bytes = sum(entry.h2d_bytes, bytes, &mut overflowed),
            Some(2) => entry.d2h_bytes = sum(entry.d2h_bytes, bytes, &mut overflowed),
            Some(3) => entry.d2d_bytes = sum(entry.d2d_bytes, bytes, &mut overflowed),
            Some(_) => entry.other_copy_bytes = sum(entry.other_copy_bytes, bytes, &mut overflowed),
            None => {},
        }
        if status != 0 {
            entry.errors = sum(entry.errors, 1, &mut overflowed);
            if entry.first_error == 0 { entry.first_error = status; }
        }
        state.snapshot.overflowed = overflowed;
        state.depth = state.depth.saturating_sub(1);
    });
    status
}

/// A CPU-only scope bound to this actual host thread; never a CUDA owner.
pub struct Observation {
    generation: u64,
    finished: bool,
    _not_send: PhantomData<Rc<()>>,
}

impl Observation {
    pub fn begin() -> Result<Self> {
        if ENABLED.with(Cell::get) {
            return Err(Error("CUDA API observation does not permit nested scopes".into()));
        }
        let generation = STATE.with(|state| {
            let mut state = state.borrow_mut();
            let generation = state.generation.checked_add(1)
                .ok_or_else(|| Error("CUDA API observation generation overflow".into()))?;
            *state = State { generation, ..State::default() };
            Ok::<_, Error>(generation)
        })?;
        ENABLED.with(|enabled| enabled.set(true));
        Ok(Self { generation, finished: false, _not_send: PhantomData })
    }

    pub fn finish(mut self) -> Result<Snapshot> {
        let snapshot = STATE.with(|state| {
            let state = state.borrow();
            if !ENABLED.with(Cell::get) || state.generation != self.generation || state.depth != 0 {
                return Err(Error("CUDA API observation scope or active call mismatch".into()));
            }
            Ok(state.snapshot)
        })?;
        ENABLED.with(|enabled| enabled.set(false));
        self.finished = true;
        Ok(snapshot)
    }
}

impl Drop for Observation {
    fn drop(&mut self) {
        if self.finished { return; }
        let _ = ENABLED.try_with(|enabled| enabled.set(false));
        let _ = STATE.try_with(|state| {
            if let Ok(mut state) = state.try_borrow_mut() { state.depth = 0; }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_observation_forwards_mutable_arguments_and_status_once() {
        let mut output = 0;
        let status = measure_call(Operation::Malloc, 128, || { output += 1; -7 });
        assert_eq!(status, -7); assert_eq!(output, 1);
        let scope = Observation::begin().unwrap();
        assert!(scope.finish().unwrap().entries().all(|(_, e)| e.calls == 0));
    }

    #[test]
    fn enabled_observation_retains_exact_status_bytes_and_error_count() {
        let scope = Observation::begin().unwrap(); let mut called = 0;
        assert_eq!(measure_call(Operation::Malloc, 129, || { called += 1; 0 }), 0);
        assert_eq!(measure_call(Operation::Malloc, 17, || { called += 1; 2 }), 2);
        for (bytes,kind) in [(100,1),(20,2),(30,3),(7,9)] {
            assert_eq!(measure_copy_call(Operation::MemcpyAsync,bytes,kind,||0),0);
        }
        let snapshot = scope.finish().unwrap(); let e = snapshot.entries[Operation::Malloc as usize];
        assert_eq!(called, 2); assert_eq!(e.calls, 2); assert_eq!(e.bytes, 146);
        assert_eq!(e.errors, 1); assert_eq!(e.first_error, 2); assert!(e.max_ns <= e.total_ns);
        assert!(!snapshot.overflowed && !snapshot.nested);
        let copy=snapshot.entries[Operation::MemcpyAsync as usize];
        assert_eq!((copy.calls,copy.bytes),(4,157));
        assert_eq!((copy.h2d_bytes,copy.d2h_bytes,copy.d2d_bytes,copy.other_copy_bytes),(100,20,30,7));
    }

    #[test]
    fn nested_scope_is_refused_and_unwind_restores_disabled_state() {
        let scope = Observation::begin().unwrap(); assert!(Observation::begin().is_err()); drop(scope);
        let result = std::panic::catch_unwind(|| {
            let _scope = Observation::begin().unwrap();
            measure_call(Operation::Free, 12, || panic!("typed observer test panic"));
        });
        assert!(result.is_err()); assert!(Observation::begin().unwrap().finish().is_ok());
    }

    #[test]
    fn actual_host_threads_have_independent_counter_scopes() {
        let scope = Observation::begin().unwrap(); measure_call(Operation::Free, 3, || 0);
        let other = std::thread::spawn(|| {
            let scope = Observation::begin().unwrap();
            measure_call(Operation::Free, 4, || 0); measure_call(Operation::Free, 5, || 0);
            scope.finish().unwrap()
        }).join().unwrap();
        assert_eq!(scope.finish().unwrap().entries[Operation::Free as usize].calls, 1);
        assert_eq!(other.entries[Operation::Free as usize].calls, 2);
    }

    #[test]
    fn overflow_and_nested_calls_cannot_look_like_clean_observation() {
        let scope = Observation::begin().unwrap();
        STATE.with(|s| s.borrow_mut().snapshot.entries[Operation::Malloc as usize].calls = u64::MAX);
        measure_call(Operation::Malloc, 1, || measure_call(Operation::Free, 1, || 0));
        let snapshot = scope.finish().unwrap(); assert!(snapshot.overflowed && snapshot.nested);
    }
}
